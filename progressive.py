#
# Progressive 3D Gaussian Splatting Reconstruction Framework
#

import argparse
import os
import numpy as np
import logging
from typing import List, Dict, Any, Set
from datetime import datetime
import tempfile
import shutil
import importlib.util
import torch
import json

# 项目内部模块导入
from scene import Scene, GaussianModel
from scene.cameras import Camera
from utils.progressive_utils import (
    load_config,
    CameraFrustumCalculator,
    CameraAnalysisTools,
    create_model_params,
    save_final_results,
    run_global_validation,
    MemoryGaussianManager,
    compute_adaptive_far_plane,
    compute_camera_lod_probabilities,
    combine_camera_probabilities,
    update_constraint_pool,
    merge_with_constraint_pool,
    set_global_seed
)
from utils.visualization_utils import gaussian_model_to_points, visualize_iteration_open3d

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class ProgressiveReconstructor:
    """渐进式3D高斯分布重建管理器"""

    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        
        # 核心算法组件
        self.frustum_calc = CameraFrustumCalculator()
        self.camera_analysis = CameraAnalysisTools(config)
        
        # 内存-显存管理器
        self.memory_manager = MemoryGaussianManager(config)
        
        # 训练日志
        self.training_log = None

        # 组间连续性状态
        self.last_Si_cameras = []  # 上一组Si相机，用于连续性选择
        # 累计约束相机池（索引集合）
        self.constraint_camera_pool: Set[int] = set()

        self.logger.info("Progressive reconstructor initialized")
    
    def run_reconstruction(self) -> None:
        """执行完整的渐进式3DGS重建流程"""
        self.logger.info("Starting progressive 3DGS reconstruction")
        # 设置全局随机种子与确定性
        set_global_seed(self.config)
        
        os.makedirs(self.config['output_dir'], exist_ok=True)
        
        # 1. 加载场景数据
        model_params = create_model_params(self.config['scene_dir'], self.config['output_dir'], self.config)
        
        # 创建GaussianModel
        global_gaussian_model = GaussianModel(model_params.sh_degree, "default")
        
        # 创建Scene
        scene = Scene(model_params, global_gaussian_model)
        
        # 获取相机列表
        train_cameras = scene.getTrainCameras()
        test_cameras = scene.getTestCameras()

        # 仅使用训练相机参与后续选择与训练；测试相机仅用于最终验证
        cameras = train_cameras

        # 验证高斯模型已正确初始化
        if global_gaussian_model.get_xyz.shape[0] == 0:
            raise RuntimeError("Gaussian model was not properly initialized from BasicPointCloud")

        # 将全局模型保存到内存，释放显存
        self.memory_manager.save_to_memory(global_gaussian_model)

        # 在保存到内存后立即进行初始化修剪，移除"漂浮点"
        self.memory_manager.prune_initial(cameras)

        del global_gaussian_model
        torch.cuda.empty_cache()

        # 2. 初始化状态
        # 只将训练相机加入到剩余相机集合S，测试相机不参与训练
        train_camera_indices = set(range(len(train_cameras)))  # 训练相机的索引
        S = train_camera_indices.copy()  # 全局剩余训练相机集合
        

        # 记录测试相机数量（仅用于日志/最终验证，不参与训练索引）
        self.test_camera_count = len(test_cameras)

        # 重置组间连续性状态
        self.last_Si_cameras = []
        
        self.training_log = {
            "start_time": datetime.now().isoformat(),
            "iterations": []
        }
        
        iteration = 0
        
        # 3. 主循环：严格按照算法步骤
        import time
        while S:
            iteration += 1
            self.logger.info(f"\n--- Iteration {iteration} ---")
            self.logger.info(f"Remaining cameras: {len(S)}")
            iter_start_time = time.time()
            if torch.cuda.is_available():
                try:
                    torch.cuda.reset_peak_memory_stats()
                except Exception:
                    pass
            
            # 步骤1: 从所有图像S中选择一组图像Si
            Si_cameras = self._select_si_cameras(cameras, list(S))
            
            if not Si_cameras:
                self.logger.info("No more cameras to process")
                break
            
            # 检查相机数量是否足够（硬性要求最少相机数用于正常重建）
            min_cameras = self.config.get('camera_selection', {}).get('min_cameras_per_group', 5)
            if len(Si_cameras) < min_cameras:
                self.logger.info(f"Selected cameras ({len(Si_cameras)}) below minimum ({min_cameras}), skipping this iteration")
                S -= set(Si_cameras)  # 移除这些相机，避免无限循环
                continue  # 跳过本次迭代，继续下一轮选择
            
            # 步骤2: 选择扩展相机，组成完整的S0图像组
            S0_cameras, expansion_cameras = self._select_training_cameras(
                cameras, Si_cameras
            )
            
            # 步骤3: 从S0提取局部点集Q（S0视域覆盖的点云）
            local_points_indices = self._extract_local_points(cameras, S0_cameras)
            
            if len(local_points_indices) < self.config.get('min_points_for_training', 1000):
                self.logger.warning(f"Insufficient points ({len(local_points_indices)}), skipping Si")
                S -= set(Si_cameras)
                continue
                
            self.logger.info(f"Local points: {len(local_points_indices)}")
                
            # 3D可视化（可选）
            if self.config.get('enable_3d_visualization', False):
                try:
                    # 临时恢复全局模型到显存进行可视化
                    from arguments import OptimizationParams
                    from argparse import ArgumentParser
                    
                    parser = ArgumentParser()
                    temp_opt = OptimizationParams(parser)
                    
                    temp_global_model = self.memory_manager.restore_to_gpu(temp_opt)
                    global_points = gaussian_model_to_points(temp_global_model)
                    
                    # 验证索引范围
                    max_index = len(global_points) - 1
                    valid_indices = [idx for idx in local_points_indices if 0 <= idx <= max_index]
                    if len(valid_indices) != len(local_points_indices):
                        self.logger.warning(f"Found {len(local_points_indices) - len(valid_indices)} invalid indices out of range")
                    
                    visualize_iteration_open3d(
                        iteration=iteration,
                        cameras=cameras,
                        Si_cameras=Si_cameras,
                        S0_cameras=S0_cameras,
                        global_points=global_points,
                        selected_points=[],
                        selected_indices=valid_indices,
                        new_points=[],
                        training_log=self.training_log,
                        config=self.config,
                        expansion_cameras=expansion_cameras
                    )
                    
                    # 释放临时模型
                    del temp_global_model
                    torch.cuda.empty_cache()
                    
                except Exception as e:
                    self.logger.warning(f"3D visualization failed: {e}")
                
            # 步骤4: 使用S0 + 约束图像池 进行3DGS训练
            if self.config.get('selection_toggles', {}).get('use_constraint_pool', True):
                training_cameras_indices = merge_with_constraint_pool(S0_cameras, self.constraint_camera_pool)
            else:
                training_cameras_indices = S0_cameras
            training_cameras_list = [cameras[i] for i in training_cameras_indices]
            
            training_result = self._run_progressive_training(
                training_cameras_list, local_points_indices, Si_cameras, f"{iteration:03d}"
            )
                
            if not training_result['success']:
                self.logger.error(f"Training failed: {training_result.get('error')}")
                S -= set(Si_cameras)
                continue
                
            # 获取训练结果
            best_validation = training_result.get('best_validation', {})
            
            # 获取PSNR和L1
            current_psnr = 0
            current_l1 = 0
            if best_validation and 'test_results' in best_validation:
                current_psnr = best_validation['test_results'].get('test_psnr', 0)
                current_l1 = best_validation['test_results'].get('test_l1', 0)
            
            # 步骤5: 删除Si视域区域外的点，并将局部点云合并到全局模型
            local_gaussian_model = training_result.get('gaussian_model')
            if local_gaussian_model is not None:
                retention_result = self._process_region_cleanup_and_merge(
                    local_gaussian_model, Si_cameras, cameras
                )
                
                # 清理局部模型
                self.memory_manager.clear_local()
            else:
                retention_result = {}
            
            # 获取合并统计信息
            merge_history = self.memory_manager.get_merge_history()
            latest_merge_stats = merge_history[-1] if merge_history else {}
            
            # 步骤6: 相机删除策略 - 只删除Si相机，保留扩展相机
            S -= set(Si_cameras)  # 只删除Si相机

            # 更新上一组Si相机，用于下一轮的组间连续性
            self.last_Si_cameras = Si_cameras

            # 更新累计约束池（可开关）
            if self.config.get('selection_toggles', {}).get('use_constraint_pool', True):
                self.constraint_camera_pool = update_constraint_pool(self.camera_analysis, cameras, Si_cameras, self.constraint_camera_pool, self.config.get('constraint_images', {}).get('select_ratio', 0.10))
                
            # 记录迭代数据
            peak_mem = 0
            if torch.cuda.is_available():
                try:
                    peak_mem = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
                except Exception:
                    peak_mem = 0
            iter_time_sec = time.time() - iter_start_time

            iteration_data = {
                "iteration": iteration,
                "Si_cameras": sorted(Si_cameras),
                "S0_cameras": sorted(S0_cameras),
                "constraint_pool_size": len(self.constraint_camera_pool),
                "training_cameras_count": len(training_cameras_indices),
                "local_points_count": len(local_points_indices),
                "total_gaussians": self.memory_manager.get_model_info()["gaussians_count"],
                "remaining_S": len(S),
                "training_psnr": current_psnr,
                "training_l1": current_l1,
                "retention_stats": retention_result,
                "merge_stats": latest_merge_stats,
                "peak_memory_mb": peak_mem,
                "iteration_time_sec": float(iter_time_sec)
            }
            self.training_log["iterations"].append(iteration_data)
            
            # 输出简洁的迭代结果
            self.logger.info(f"Result: Gaussians {iteration_data['total_gaussians']}")
                
            # 保存中间结果
            if self.config.get('save_intermediate', True):
                # 直接从内存保存点云，避免恢复模型到显存
                iter_dir = os.path.join(self.config['output_dir'], f"iteration_{iteration:03d}")
                os.makedirs(iter_dir, exist_ok=True)
                
                # 保存点云
                ply_path = os.path.join(iter_dir, "point_cloud.ply")
                self.memory_manager.save_ply_from_memory(ply_path)
                
                # 保存迭代信息
                info_path = os.path.join(iter_dir, "iteration_info.json")
                with open(info_path, 'w') as f:
                    json.dump(iteration_data, f, indent=2)
        
        # 步骤7: 直到所有图像S处理完毕，每次循环的重建结果完成拼接，渐进式三维重建完成
        # 恢复全局模型到显存进行最终处理
        from arguments import OptimizationParams
        from argparse import ArgumentParser
        
        parser = ArgumentParser()
        final_opt = OptimizationParams(parser)
        
        final_gaussians = self.memory_manager.restore_to_gpu(final_opt)
        
        if final_gaussians is None or final_gaussians.get_xyz.shape[0] == 0:
            raise RuntimeError("Failed to create final Gaussian model")
        
        # 全局验证：优先使用独立的验证集，否则使用训练集
        try:
            validation_cameras, validation_type = self._get_validation_cameras(train_cameras, test_cameras, final_gaussians)
            
            if validation_cameras:
                global_validation = run_global_validation(final_gaussians, validation_cameras, self.config)
                if global_validation:
                    print(f"[FINAL] Global Evaluation ({validation_type}): PSNR {global_validation['global_psnr']:.2f} SSIM {global_validation['global_ssim']:.3f} LPIPS {global_validation['global_lpips']:.3f}")
                    self.training_log['final_validation'] = global_validation
                    self.training_log['validation_type'] = validation_type
                    self.training_log['validation_camera_count'] = len(validation_cameras)
                else:
                    self.logger.warning("Global validation failed")
            else:
                self.logger.warning("No validation cameras available")
        except Exception as e:
            self.logger.error(f"Global validation failed: {e}")
            torch.cuda.empty_cache()
        
        # 最终可选全局去重
        dedup_cfg = self.config.get('deduplicate', {})
        if dedup_cfg.get('enabled', False):
            voxel = float(dedup_cfg.get('voxel_size', 0.005))
            try:
                stats = self.memory_manager.deduplicate_global(voxel_size=voxel)
                self.logger.info(f"Global dedup: before {stats['before']}, after {stats['after']}, removed {stats['removed']}")
                if self.training_log is not None:
                    self.training_log['deduplication'] = {"voxel_size": voxel, **stats}
            except Exception as e:
                self.logger.warning(f"Global dedup failed: {e}")

        # 保存最终结果
        save_final_results(self.training_log, iteration, final_gaussians, self.config['output_dir'])
        
        final_gaussians_count = final_gaussians.get_xyz.shape[0]
        self.logger.info(f"Completed: {final_gaussians_count} gaussians from {len(train_cameras)} train cameras in {iteration} iterations")
        
        # 安全地释放最终模型
        try:
            del final_gaussians
            torch.cuda.empty_cache()
        except Exception as e:
            self.logger.warning(f"Error during final cleanup: {e}")
            try:
                torch.cuda.empty_cache()
            except:
                pass
    
    def _select_si_cameras(self, cameras: List[Camera], available_cameras: List[int]) -> List[int]:
        """
        步骤1: 从所有图像S中选择一组图像Si（根据相机朝向以及覆盖热力图最密区域进行选择和划分，相机组保持空间连续）
        """
        if not available_cameras:
            return []

        # 从配置获取参数
        selection_config = self.config.get('camera_selection', {})
        group_size_ratio = selection_config.get('initial_group_ratio', 0.25)
        min_cameras = selection_config.get('min_cameras_per_group', 5)  # 最少5个相机用于正常重建

        # 计算最大组大小（建议的最大值，使用比例设定）
        total_original_cameras = len(cameras)
        max_size = int(group_size_ratio * total_original_cameras)
        max_size = min(max_size, len(available_cameras))

        # 如果剩余相机太少，停止迭代
        if len(available_cameras) < min_cameras:
            return []

        # 估算场景中心
        scene_center = self.camera_analysis.estimate_scene_center(cameras, available_cameras)

        # 获取组间连续性权重
        inter_group_weight = selection_config.get('inter_group_continuity_weight', 0.30)

        selected_cameras = self.camera_analysis.select_camera_cluster(
            cameras=cameras,
            available_cameras=available_cameras,
            scene_center=scene_center,
            max_cluster_size=max_size,
            last_Si_cameras=self.last_Si_cameras if hasattr(self, 'last_Si_cameras') else [],
            inter_group_weight=inter_group_weight
        )

        self.logger.info(f"Selected {len(selected_cameras)} cameras for Si group")

        return sorted(selected_cameras)

    def _select_training_cameras(self, cameras: List[Camera], Si_cameras: List[int]) -> tuple:
        """
        步骤2: 从所有图像中选择与当前Si有视域交叠且靠近的扩展图像，与Si组成S0图像组
        """
        if not Si_cameras:
            return [], []

        # 计算扩展相机的可用范围：所有相机除了Si
        all_camera_indices = list(range(len(cameras)))
        expansion_available = [idx for idx in all_camera_indices if idx not in Si_cameras]

        # 1. 选择扩展相机（与Si有视域交叠且靠近的相机）
        expansion_ratio = self.config.get('camera_selection', {}).get('expansion_ratio', 0.2)
        expansion_cameras = self.camera_analysis.select_expansion_cameras(
            cameras=cameras,
            Si_cameras=Si_cameras,
            available_cameras=expansion_available,  # 所有相机除Si
            expansion_ratio=expansion_ratio
        )

        # 2. 合并Si和扩展相机组成S0图像组
        S0_cameras = Si_cameras + expansion_cameras

        self.logger.info(f"Si: {len(Si_cameras)}, Expansion: {len(expansion_cameras)}, S0 total: {len(S0_cameras)}")

        return S0_cameras, expansion_cameras

    def _extract_local_points(self, cameras: List[Camera], S0_cameras: List[int]) -> List[int]:
        """
        步骤3：使用逐相机LoD策略从内存中的全局高斯模型提取局部点集索引
        
        策略：
        1. 对每个相机计算其可见点的距离分层（近/中/远）
        2. 按层应用不同的概率选择策略（近场100%，中远场指数衰减）
        3. 使用联合概率合并多相机结果，避免重复放大
        4. 应用预算控制，确保选点数量合理
        """
        if not S0_cameras:
            return []
        
        # 直接从内存中的全局模型获取xyz坐标
        xyz_data = self.memory_manager.get_xyz_from_memory()
        
        if len(xyz_data) == 0:
            return []
        
        # 步骤1：粗筛 - 找出所有在S0相机组联合视锥内的点（复用现有逻辑）
        frustum_visible_indices = set()
        batch_size = min(10000, len(xyz_data))
        
        # 计算自适应远裁剪平面（默认启用）
        adaptive_far_planes = {}
        for s0_idx in S0_cameras:
            camera = cameras[s0_idx]
            if self.config.get('selection_toggles', {}).get('use_adaptive_far_plane', True):
                far_plane = compute_adaptive_far_plane(camera, xyz_data, percentile=97.0)
            else:
                far_plane = None
            adaptive_far_planes[s0_idx] = far_plane
        
        for s0_idx in S0_cameras:
            camera = cameras[s0_idx]
            far_plane = adaptive_far_planes[s0_idx]
            
            # 批量处理所有点的视锥检测（自适应远裁剪）
            for start_idx in range(0, len(xyz_data), batch_size):
                end_idx = min(start_idx + batch_size, len(xyz_data))
                batch_points = xyz_data[start_idx:end_idx]
                
                if len(batch_points) > 0:
                    frustum_mask = self.frustum_calc.check_points_in_frustum(
                        batch_points, camera, far_plane=far_plane
                    )
                    frustum_indices = np.where(frustum_mask)[0] + start_idx
                    frustum_visible_indices.update(frustum_indices.tolist())
        
        if not frustum_visible_indices:
            self.logger.warning("No points visible in S0 cameras frustum")
            return []
        
        # 转换为numpy数组
        visible_indices = np.array(sorted(list(frustum_visible_indices)))
        visible_points = xyz_data[visible_indices]
        
        self.logger.info(f"Found {len(visible_indices)} points in S0 frustum")
        
        # 步骤2：逐相机计算LOD概率
        camera_probs_list = []
        for s0_idx in S0_cameras:
            camera = cameras[s0_idx]
            far_plane = adaptive_far_planes[s0_idx]
            
            # 找出该相机可见的点
            camera_mask = self.frustum_calc.check_points_in_frustum(
                visible_points, camera, far_plane=far_plane
            )
            camera_visible_indices = visible_indices[camera_mask]
            camera_visible_points = visible_points[camera_mask]
            
            if len(camera_visible_points) == 0:
                continue
            
            # 计算该相机的LOD概率
            camera_probs = compute_camera_lod_probabilities(
                camera, camera_visible_points, camera_visible_indices, self.config
            )
            camera_probs_list.append(camera_probs)
        
        if not camera_probs_list:
            self.logger.warning("No camera probabilities computed")
            return []
        
        # 步骤3：合并多相机概率（支持模式：union/max/mean）
        prob_mode = self.config.get('point_selection', {}).get('probability_merge_mode', 'union')
        combined_probs = combine_camera_probabilities(camera_probs_list, mode=prob_mode)
        
        if not combined_probs:
            self.logger.warning("No combined probabilities")
            return []
        
        # 步骤4：使用合并后的概率
        protected_probs = combined_probs
        
        # 步骤5：执行概率采样
        selected_indices = []
        for idx, prob in protected_probs.items():
            if np.random.random() <= prob:
                selected_indices.append(idx)
        
        # 确保最少点数
        min_points = self.config.get('min_points_for_training', 1000)
        if len(selected_indices) < min_points:
            # 如果选点不够，按概率排序补充
            remaining_indices = [(idx, prob) for idx, prob in protected_probs.items() 
                               if idx not in selected_indices]
            remaining_indices.sort(key=lambda x: x[1], reverse=True)
            
            need_more = min_points - len(selected_indices)
            for idx, _ in remaining_indices[:need_more]:
                selected_indices.append(idx)
        
        # 统计信息
        expected_points = sum(combined_probs.values())
        selection_ratio = len(selected_indices) / len(visible_indices) if visible_indices.size > 0 else 0
        
        self.logger.info(f"LOD selection result: {len(selected_indices)} points selected from {len(visible_indices)} visible points")
        self.logger.info(f"Selection ratio: {selection_ratio:.3f}, Expected points: {expected_points:.0f}")
        
        # 分层统计
        if self.config.get('verbose_logging', False):
            layer_stats = {"near": 0, "mid": 0, "far": 0}
            for s0_idx in S0_cameras[:1]:  # 只统计第一个相机避免重复
                camera = cameras[s0_idx]
                far_plane = adaptive_far_planes[s0_idx]
                camera_mask = self.frustum_calc.check_points_in_frustum(
                    visible_points, camera, far_plane=far_plane
                )
                if np.any(camera_mask):
                    cam_points = visible_points[camera_mask]
                    from utils.progressive_utils import get_camera_position_and_forward
                    cam_pos, _ = get_camera_position_and_forward(camera)
                    distances = np.linalg.norm(cam_points - cam_pos, axis=1)
                    
                    point_config = self.config.get('point_selection', {})
                    near_percentile = point_config.get('near_percentile', 25.0)
                    mid_percentile = point_config.get('mid_percentile', 65.0)
                    
                    near_threshold = np.percentile(distances, near_percentile)
                    mid_threshold = np.percentile(distances, mid_percentile)
                    
                    layer_stats["near"] = np.sum(distances <= near_threshold)
                    layer_stats["mid"] = np.sum((distances > near_threshold) & (distances <= mid_threshold))
                    layer_stats["far"] = np.sum(distances > mid_threshold)
                    break
            
            self.logger.info(f"Layer distribution (camera 0): Near={layer_stats['near']}, Mid={layer_stats['mid']}, Far={layer_stats['far']}")
        
        return sorted(selected_indices)

    def _run_progressive_training(self, training_cameras: List[Camera], 
                                 local_points_indices: List[int], 
                                 Si_cameras: List[int],
                                 iteration_suffix: str = "") -> Dict[str, Any]:
        """
        步骤4：执行渐进式3DGS训练（使用S0图像组）
        """
        temp_dir = None
        try:
            temp_dir = tempfile.mkdtemp(prefix=f"progressive_{iteration_suffix}_")
            
            # 导入训练模块
            train_spec = importlib.util.spec_from_file_location("train", "train.py")
            if train_spec is None or train_spec.loader is None:
                raise ImportError("Could not load train module")
            train_module = importlib.util.module_from_spec(train_spec)
            train_spec.loader.exec_module(train_module)
            
            # 使用标准配置进行训练
            training_config = self.config.copy()
            
            self.logger.info(f"Training with {len(training_cameras)} cameras")
            
            # 从内存中的全局模型创建局部模型
            # 从当前全局状态构建局部模型进行训练
            local_gaussian_model = self.memory_manager.create_local_model(
                local_points_indices, training_cameras
            )
            
            # 执行统一训练：使用S0图像组+锚定相机进行训练
            result = train_module.train_gaussian_model(
                gaussian_model=local_gaussian_model,  # 使用局部模型
                training_cameras=training_cameras,     # S0图像组+锚定相机
                output_dir=temp_dir,
                config=training_config
            )
            
            if result['success']:
                # 训练成功，返回结果供主循环处理步骤5和步骤6
                return {
                    'success': True,
                    'gaussian_model': local_gaussian_model,  # 返回局部模型供后续处理
                    'stats': result.get('training_statistics', {}),
                    'best_validation': result.get('best_validation')
                }
            else:
                # 训练失败
                return {
                    'success': False,
                    'error': result.get('error', 'Unknown training error'),
                    'gaussian_model': None,
                    'stats': {}
                }
                    
        except Exception as e:
            self.logger.error(f"Progressive training failed: {e}")
            
            return {
                'success': False,
                'error': str(e),
                'gaussian_model': None,
                'stats': {}
            }
        finally:
            if temp_dir and os.path.exists(temp_dir):
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _process_region_cleanup_and_merge(self, local_model: GaussianModel, Si_cameras: List[int],
                                             cameras: List[Camera]) -> Dict[str, Any]:
        """
        步骤5：删除Si视域区域外的点，并将局部模型合并到全局模型
        """
        # 1. 删除Si视域区域外的点，获取保留的旧点全局索引和新点局部索引
        retained_old_global_indices, retained_new_local_indices = self.memory_manager.remove_out_of_region_points(
            local_model, Si_cameras, cameras, self.config
        )

        # 2. 计算保留统计信息
        global_model_info = self.memory_manager.get_model_info()
        retention_result = {
            "success": True,
            "retained_old_points": len(retained_old_global_indices),
            "retained_new_points": len(retained_new_local_indices),
            "total_retained": len(retained_old_global_indices) + len(retained_new_local_indices),
            "original_global_points": global_model_info["gaussians_count"],
            "retention_ratio": (len(retained_old_global_indices) + len(retained_new_local_indices)) / max(1, local_model.get_xyz.shape[0])
        }

        # 3. 将训练后的局部模型合并回内存中的全局模型
        self.memory_manager.merge_local_to_global(local_model, retained_old_global_indices, retained_new_local_indices)

        return retention_result
    
    def _get_validation_cameras(self, training_cameras: List["Camera"], test_cameras: List["Camera"], 
                                final_gaussians: "GaussianModel") -> tuple:
        """
        获取用于最终验证的相机列表
        """
        from utils.progressive_utils import resolve_validation_directory
        # 验证集使用策略
        val_cfg = self.config.get('validation', {})
        require_separate = bool(val_cfg.get('require_separate', False))
        
        # 1. 使用独立的验证集
        val_dir = resolve_validation_directory(self.config)
        if val_dir:
            try:
                # 创建一个临时的Scene来获取验证相机
                from argparse import ArgumentParser
                from arguments import ModelParams
                from scene import Scene, GaussianModel
                
                parser = ArgumentParser()
                val_params = ModelParams(parser)
                val_params.source_path = val_dir
                val_params.model_path = self.config['output_dir']
                val_params.images = "images"
                val_params.depths = ""
                val_params.resolution = -1
                val_params.white_background = self.config.get('white_background', False)
                val_params.train_test_exp = self.config.get('train_test_exp', False)
                val_params.data_device = "cpu"
                val_params.eval = True  # 启用评估模式
                val_params.sh_degree = self.config.get('sh_degree', 3)
                
                # 注意：这里仅为了获取验证相机，必须使用“临时的”GaussianModel，
                # 绝不能把训练好的 final_gaussians 传入 Scene，避免被验证集点云覆盖。
                temp_gaussians_for_val = GaussianModel(val_params.sh_degree, "default")
                val_scene = Scene(val_params, temp_gaussians_for_val)
                val_train_cameras = val_scene.getTrainCameras()
                val_test_cameras = val_scene.getTestCameras()
                validation_cameras = val_train_cameras + val_test_cameras
                
                if validation_cameras:
                    validation_type = f"validation set ({len(validation_cameras)} cameras from {val_dir})"
                    self.logger.info(f"Using independent validation set: {len(validation_cameras)} cameras from {val_dir}")
                    if self.training_log is not None:
                        self.training_log['validation_source'] = 'separate_validation_set'
                        self.training_log['validation_dir'] = val_dir
                    return validation_cameras, validation_type
                    
            except Exception as e:
                self.logger.warning(f"Failed to load validation cameras from {val_dir}: {e}")
        else:
            if require_separate:
                raise ValueError("validation.require_separate=True but no separate validation directory found")
        
        # 2. 使用训练集中的测试相机（如果有）
        if test_cameras:
            validation_type = f"test cameras from training set ({len(test_cameras)} cameras)"
            self.logger.info(f"Using test cameras from training set: {len(test_cameras)} cameras")
            if self.training_log is not None:
                self.training_log['validation_source'] = 'train_set_test_cameras'
            return test_cameras, validation_type
        
        # 3. 使用所有训练相机（向后兼容）
        if training_cameras:
            validation_type = f"all training cameras ({len(training_cameras)} cameras)"
            self.logger.info(f"Using all training cameras for validation: {len(training_cameras)} cameras")
            if self.training_log is not None:
                self.training_log['validation_source'] = 'train_set_all_cameras'
            return training_cameras, validation_type
        
        # 4. 没有可用的验证相机
        self.logger.warning("No validation cameras available")
        if self.training_log is not None:
            self.training_log['validation_source'] = 'none'
        return [], "no cameras"

def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(description="Progressive 3D Gaussian Splatting")
    
    parser.add_argument("--config", "-c", type=str, 
                       default="configs/progressive.yaml", 
                       help="Configuration file")
    parser.add_argument("--scene", "-s", type=str, required=True,
                       help="COLMAP scene directory")
    parser.add_argument("--output", "-o", type=str, 
                       help="Output directory")
    
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    
    # 应用命令行参数
    if args.scene:
        config['scene_dir'] = args.scene
    if args.output:
        config['output_dir'] = args.output
    
    # 验证
    if not config['scene_dir'] or not os.path.exists(config['scene_dir']):
        raise ValueError(f"Scene directory not found: {config['scene_dir']}")
    
    # 执行重建
    reconstructor = ProgressiveReconstructor(config)
    reconstructor.run_reconstruction()

if __name__ == "__main__":
    main() 
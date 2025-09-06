#
# Progressive 3DGS Training Module
#

import os
import torch
import numpy as np
from random import randint, seed as py_seed
from typing import List, Dict, Any
from tqdm import tqdm

# 官方核心模块导入
from scene import Scene as OfficialScene, GaussianModel
from scene.cameras import Camera
from utils.general_utils import safe_state, get_expon_lr_func
from utils.progressive_utils import set_global_seed
from gaussian_renderer import render
from utils.loss_utils import l1_loss, ssim
from utils.image_utils import psnr
from arguments import ModelParams, OptimizationParams, PipelineParams

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_FOUND = True
except ImportError:
    TENSORBOARD_FOUND = False

try:
    from fused_ssim import fused_ssim
    FUSED_SSIM_AVAILABLE = True
except:
    FUSED_SSIM_AVAILABLE = False

try:
    from diff_gaussian_rasterization import SparseGaussianAdam
    SPARSE_ADAM_AVAILABLE = True
except:
    SPARSE_ADAM_AVAILABLE = False

def train_gaussian_model(gaussian_model: GaussianModel, training_cameras: List[Camera],
                        output_dir: str, config: Dict[str, Any]) -> Dict[str, Any]:
    """
    统一的渐进式3DGS训练接口

    策略：将所有相机作为统一训练组，充分利用所有图像信息
    """
    try:
        # 初始化系统状态
        device = config.get('device', 'cuda' if torch.cuda.is_available() else 'cpu')
        quiet = config.get('quiet', False)
        safe_state(quiet)

        # 设置随机种子与确定性
        set_global_seed(config)

        if device == 'cuda' and torch.cuda.is_available():
            torch.cuda.set_device(0)

        os.makedirs(output_dir, exist_ok=True)
        
        # 创建参数对象
        opt = _create_opt_params(config)
        pipe = _create_pipeline_params()
        
        # 创建Scene对象
        scene = _create_scene_for_training(training_cameras, gaussian_model, output_dir)
        
        # 设置训练（如果还没有设置）
        if gaussian_model.optimizer is None:
            gaussian_model.training_setup(opt)
        
        # 执行统一训练主循环
        result = _training_loop(gaussian_model, scene, pipe, opt, config, output_dir, 
                              training_cameras)
        
        return result
        
    except Exception as e:
        return {
            'success': False,
            'error': f'Training failed: {str(e)}',
            'gaussian_model': None,
            'training_statistics': {},
            'best_validation': None
        }

def _create_opt_params(config: Dict[str, Any]):
    """创建官方OptimizationParams对象"""
    from argparse import ArgumentParser

    # 创建虚拟parser和参数
    parser = ArgumentParser()
    opt_params = OptimizationParams(parser)
    
    # 从config更新参数，但保持官方默认值作为基础
    opt_params.iterations = config.get('iterations', 30000)
    opt_params.position_lr_init = config.get('position_lr_init', 0.00016)
    opt_params.position_lr_final = config.get('position_lr_final', 0.0000016)
    opt_params.position_lr_delay_mult = config.get('position_lr_delay_mult', 0.01)
    opt_params.position_lr_max_steps = config.get('position_lr_max_steps', 30000)
    opt_params.feature_lr = config.get('feature_lr', 0.0025)
    opt_params.opacity_lr = config.get('opacity_lr', 0.025)
    opt_params.scaling_lr = config.get('scaling_lr', 0.005)
    opt_params.rotation_lr = config.get('rotation_lr', 0.001)
    opt_params.exposure_lr_init = config.get('exposure_lr_init', 0.01)
    opt_params.exposure_lr_final = config.get('exposure_lr_final', 0.001)
    opt_params.exposure_lr_delay_steps = config.get('exposure_lr_delay_steps', 0)
    opt_params.exposure_lr_delay_mult = config.get('exposure_lr_delay_mult', 0.0)
    opt_params.percent_dense = config.get('percent_dense', 0.01)
    opt_params.densify_from_iter = config.get('densify_from_iter', 500)
    opt_params.densify_until_iter = config.get('densify_until_iter', 15000)
    opt_params.densification_interval = config.get('densification_interval', 100)
    opt_params.opacity_reset_interval = config.get('opacity_reset_interval', 3000)
    opt_params.densify_grad_threshold = config.get('densify_grad_threshold', 0.0002)
    opt_params.depth_l1_weight_init = config.get('depth_l1_weight_init', 1.0)
    opt_params.depth_l1_weight_final = config.get('depth_l1_weight_final', 0.01)
    opt_params.lambda_dssim = config.get('lambda_dssim', 0.2)
    opt_params.random_background = config.get('random_background', False)
    opt_params.optimizer_type = config.get('optimizer_type', 'default')
    
    return opt_params

def _create_pipeline_params():
    """创建官方PipelineParams对象"""
    from argparse import ArgumentParser
    
    # 创建虚拟parser和参数
    parser = ArgumentParser()
    pipe_params = PipelineParams(parser)
    
    return pipe_params

def _create_scene_for_training(training_cameras: List[Camera], gaussian_model: GaussianModel, output_dir: str):
    """创建统一的Scene适配器，避免覆盖官方Scene名称"""
    
    # 计算场景半径（基于现有高斯点的分布）
    xyz_data = gaussian_model.get_xyz.detach().cpu().numpy()
    if xyz_data.size > 0:
        pmin = xyz_data.min(axis=0)
        pmax = xyz_data.max(axis=0)
        bbox_diag = np.linalg.norm(pmax - pmin)
        cameras_extent = float(max(1.0, 0.5 * bbox_diag))
    else:
        cameras_extent = 1.0
    
    print(f"Number of points at initialisation : {len(xyz_data)}")
    
    # 创建统一的Scene对象
    class TrainingSceneAdapter:
        def __init__(self, gaussians, training_cameras, cameras_extent):
            self.gaussians = gaussians
            self.training_cameras = training_cameras
            self.cameras_extent = cameras_extent
        
        def getTrainCameras(self, scale=1.0):
            return self.training_cameras.get(scale, [])
        
        def getTestCameras(self, scale=1.0):
            return self.training_cameras.get(scale, [])  # 测试相机与训练相机相同
    
    # 创建Scene对象
    scene = TrainingSceneAdapter(
        gaussians=gaussian_model,
        training_cameras={1.0: training_cameras},
        cameras_extent=cameras_extent
    )
    
    return scene

def _prepare_output_and_logger(output_dir: str):    
    """准备输出目录和Tensorboard记录器"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 创建配置日志
    with open(os.path.join(output_dir, "cfg_args"), 'w') as cfg_log_f:
        cfg_log_f.write("3DGS Training Configuration")

    # 创建Tensorboard writer
    tb_writer = None
    if TENSORBOARD_FOUND:
        tb_writer = SummaryWriter(output_dir)
    return tb_writer

def _training_report(tb_writer, iteration, Ll1, loss, elapsed, testing_iterations, 
                    scene, renderFunc, renderArgs, train_test_exp):
    """训练报告和验证"""
    if tb_writer:
        tb_writer.add_scalar('train_loss_patches/l1_loss', Ll1.item(), iteration)
        tb_writer.add_scalar('train_loss_patches/total_loss', loss.item(), iteration)
        tb_writer.add_scalar('iter_time', elapsed, iteration)

    # 报告测试和训练样本
    validation_results = None
    if iteration in testing_iterations:
        torch.cuda.empty_cache()
        
        # 获取测试相机，如果没有则使用训练相机
        test_cameras = scene.getTestCameras()
        if not test_cameras:
            test_cameras = scene.getTrainCameras()[:5]  # 使用前5个训练相机
        
        validation_configs = (
            {'name': 'test', 'cameras': test_cameras}, 
            {'name': 'train', 'cameras': [scene.getTrainCameras()[idx % len(scene.getTrainCameras())] for idx in range(5, 30, 5)]}
        )

        for config in validation_configs:
            if config['cameras'] and len(config['cameras']) > 0:
                l1_test = 0.0
                psnr_test = 0.0
                for idx, viewpoint in enumerate(config['cameras']):
                    # 渲染
                    image = torch.clamp(renderFunc(viewpoint, scene.gaussians, *renderArgs)["render"], 0.0, 1.0)
                    gt_image = torch.clamp(viewpoint.original_image.to("cuda"), 0.0, 1.0)
                    
                    # 处理train_test_exp
                    if train_test_exp:
                        image = image[..., image.shape[-1] // 2:]
                        gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                    
                    # Tensorboard可视化
                    if tb_writer and (idx < 5):
                        tb_writer.add_images(config['name'] + "_view_{}/render".format(viewpoint.image_name), 
                                           image[None], global_step=iteration)
                        if iteration == testing_iterations[0]:
                            tb_writer.add_images(config['name'] + "_view_{}/ground_truth".format(viewpoint.image_name), 
                                               gt_image[None], global_step=iteration)
                    
                    # 计算指标
                    l1_test += l1_loss(image, gt_image).mean().double()
                    psnr_test += psnr(image, gt_image).mean().double()
                
                # 平均指标
                psnr_test /= len(config['cameras'])
                l1_test /= len(config['cameras'])
                
                # 添加控制台输出
                if config['name'] == 'test':
                    print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                elif config['name'] == 'train' and config.get('verbose_logging', False):
                    # 只在详细日志模式下显示train组结果
                    print("\n[ITER {}] Evaluating {}: L1 {} PSNR {}".format(iteration, config['name'], l1_test, psnr_test))
                
                # 保存test相机的验证结果
                if config['name'] == 'test':
                    validation_results = {
                        'test_psnr': float(psnr_test),
                        'test_l1': float(l1_test)
                    }
                
                if tb_writer:
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - l1_loss', l1_test, iteration)
                    tb_writer.add_scalar(config['name'] + '/loss_viewpoint - psnr', psnr_test, iteration)

        # 额外的tensorboard记录
        if tb_writer:
            tb_writer.add_histogram("scene/opacity_histogram", scene.gaussians.get_opacity, iteration)
            tb_writer.add_scalar('total_points', scene.gaussians.get_xyz.shape[0], iteration)
        
        torch.cuda.empty_cache()
    
    return validation_results

def _training_loop(gaussians: GaussianModel, scene, pipe: PipelineParams,
                  opt: OptimizationParams, config: Dict[str, Any], output_dir: str, 
                  training_cameras: List[Camera]) -> Dict[str, Any]:
    """统一的训练主循环"""
    
    # 检查sparse adam可用性
    if not SPARSE_ADAM_AVAILABLE and opt.optimizer_type == "sparse_adam":
        return {
            'success': False,
            'error': 'Sparse Adam not available but requested'
        }

    first_iter = 0
    tb_writer = _prepare_output_and_logger(output_dir)
    import time
    train_start_time = time.time()
    if torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    
    # 设置背景色
    bg_color = [1, 1, 1] if config.get('white_background', False) else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    # 计时器
    iter_start = torch.cuda.Event(enable_timing=True)
    iter_end = torch.cuda.Event(enable_timing=True)

    # 训练配置
    use_sparse_adam = opt.optimizer_type == "sparse_adam" and SPARSE_ADAM_AVAILABLE 
    depth_l1_weight = get_expon_lr_func(opt.depth_l1_weight_init, opt.depth_l1_weight_final, max_steps=opt.iterations)

    # 相机栈和统计
    viewpoint_stack = training_cameras.copy()  # 统一训练相机
    viewpoint_indices = list(range(len(viewpoint_stack)))
    ema_loss_for_log = 0.0
    ema_Ll1depth_for_log = 0.0

    # 测试迭代点
    testing_iterations = [opt.iterations]
    
    # 训练统计
    training_statistics = {
        'loss_history': [],
        'psnr_history': [],
        'point_count_history': []
    }
    
    # 验证统计
    best_validation = None
    validation_results = None  # 初始化验证结果变量

    # 主训练循环
    progress_bar = tqdm(range(first_iter, opt.iterations), desc="Training progress", disable=config.get('quiet', False))
    first_iter += 1
    
    for iteration in range(first_iter, opt.iterations + 1):        
        iter_start.record()

        # 更新学习率
        gaussians.update_learning_rate(iteration)

        # 每1000次迭代提升SH度数
        if iteration % 1000 == 0:
            gaussians.oneupSHdegree()

        # 选择随机相机（统一训练相机）
        if not viewpoint_stack:
            viewpoint_stack = training_cameras.copy()
            viewpoint_indices = list(range(len(viewpoint_stack)))
        rand_idx = randint(0, len(viewpoint_indices) - 1)
        viewpoint_cam = viewpoint_stack.pop(rand_idx)
        vind = viewpoint_indices.pop(rand_idx)

        # 背景设置
        bg = torch.rand((3), device="cuda") if opt.random_background else background

        # 渲染
        render_pkg = render(viewpoint_cam, gaussians, pipe, bg, 
                           use_trained_exp=False, 
                           separate_sh=use_sparse_adam)
        image, viewspace_point_tensor, visibility_filter, radii = (
            render_pkg["render"], render_pkg["viewspace_points"], 
            render_pkg["visibility_filter"], render_pkg["radii"]
        )

        # Alpha mask处理
        if viewpoint_cam.alpha_mask is not None:
            alpha_mask = viewpoint_cam.alpha_mask.cuda()
            image *= alpha_mask

        # 损失计算
        gt_image = viewpoint_cam.original_image.cuda()
        Ll1 = l1_loss(image, gt_image)
        if FUSED_SSIM_AVAILABLE:
            ssim_value = fused_ssim(image.unsqueeze(0), gt_image.unsqueeze(0))
        else:
            ssim_value = ssim(image, gt_image)

        loss = (1.0 - opt.lambda_dssim) * Ll1 + opt.lambda_dssim * (1.0 - ssim_value)

        # 深度正则化
        Ll1depth_pure = 0.0
        if depth_l1_weight(iteration) > 0 and viewpoint_cam.depth_reliable:
            invDepth = render_pkg["depth"]
            mono_invdepth = viewpoint_cam.invdepthmap.cuda()
            depth_mask = viewpoint_cam.depth_mask.cuda()

            Ll1depth_pure = torch.abs((invDepth - mono_invdepth) * depth_mask).mean()
            Ll1depth = depth_l1_weight(iteration) * Ll1depth_pure 
            loss += Ll1depth
            Ll1depth = Ll1depth.item()
        else:
            Ll1depth = 0

        # 反向传播
        loss.backward()

        iter_end.record()

        with torch.no_grad():
            # 统计更新
            ema_loss_for_log = 0.4 * loss.item() + 0.6 * ema_loss_for_log
            ema_Ll1depth_for_log = 0.4 * Ll1depth + 0.6 * ema_Ll1depth_for_log

            # 训练统计
            training_statistics['loss_history'].append(loss.item())
            training_statistics['point_count_history'].append(gaussians.get_xyz.shape[0])

            # 进度条更新
            if iteration % 10 == 0:
                progress_bar.set_postfix({
                    "Loss": f"{ema_loss_for_log:.{7}f}", 
                    "Depth Loss": f"{ema_Ll1depth_for_log:.{7}f}",
                })
                progress_bar.update(10)
            if iteration == opt.iterations:
                progress_bar.close()

            # 训练报告和验证
            elapsed_time = iter_start.elapsed_time(iter_end)
            validation_results = _training_report(tb_writer, iteration, Ll1, loss, elapsed_time, testing_iterations, 
                           scene, render, (pipe, background, 1., use_sparse_adam, None, False), False)

            # 密化处理
            if iteration < opt.densify_until_iter:
                # Keep track of max radii in image-space for pruning
                if gaussians.max_radii2D.shape[0] != gaussians.get_xyz.shape[0]:
                    gaussians.max_radii2D = torch.zeros(gaussians.get_xyz.shape[0], device=gaussians.get_xyz.device)
                
                gaussians.max_radii2D[visibility_filter] = torch.max(gaussians.max_radii2D[visibility_filter], radii[visibility_filter])
                gaussians.add_densification_stats(viewspace_point_tensor, visibility_filter)

                if iteration > opt.densify_from_iter and iteration % opt.densification_interval == 0:
                    size_threshold = 20 if iteration > opt.opacity_reset_interval else None
                    # 执行密化
                    # 计算场景范围（基于当前高斯点的分布）
                    xyz_data = gaussians.get_xyz.detach().cpu().numpy()
                    if xyz_data.size > 0:
                        pmin = xyz_data.min(axis=0)
                        pmax = xyz_data.max(axis=0)
                        bbox_diag = np.linalg.norm(pmax - pmin)
                        scene_extent = float(max(1.0, 0.5 * bbox_diag))
                    else:
                        scene_extent = 1.0
                    
                    gaussians.densify_and_prune(opt.densify_grad_threshold, 0.005, scene_extent, size_threshold, radii)
                
                if iteration % opt.opacity_reset_interval == 0 or (config.get('white_background', False) and iteration == opt.densify_from_iter):
                    gaussians.reset_opacity()

            # 优化器步骤
            if iteration < opt.iterations:
                gaussians.exposure_optimizer.step()
                gaussians.exposure_optimizer.zero_grad(set_to_none=True)
                if use_sparse_adam:
                    visible = radii > 0
                    gaussians.optimizer.step(visible, radii.shape[0])
                    gaussians.optimizer.zero_grad(set_to_none=True)
                else:
                    gaussians.optimizer.step()
                    gaussians.optimizer.zero_grad(set_to_none=True)

    # 收集最终验证结果
    if testing_iterations and opt.iterations in testing_iterations and validation_results:
        training_statistics['psnr_history'].append(validation_results['test_psnr'])
        best_validation = {
            'iteration': opt.iterations,
            'test_results': validation_results
        }

    # 训练耗时与显存峰值
    total_time_sec = time.time() - train_start_time
    peak_mem_mb = 0
    if torch.cuda.is_available():
        try:
            peak_mem_mb = int(torch.cuda.max_memory_allocated() // (1024 * 1024))
        except Exception:
            peak_mem_mb = 0
    training_statistics['total_time_sec'] = float(total_time_sec)
    training_statistics['peak_memory_mb'] = peak_mem_mb

    # 关闭tensorboard
    if tb_writer:
        tb_writer.close()
    
    return {
        'success': True,
        'gaussian_model': gaussians,
        'training_statistics': training_statistics,
        'best_validation': best_validation
    }

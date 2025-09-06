#
# Progressive 3DGS Utilities Module
#

import os
import yaml
import json
import numpy as np
import torch
import logging
import random
from typing import List, Dict, Any, Set, TYPE_CHECKING
from datetime import datetime
import torch.nn as nn

if TYPE_CHECKING:
    from scene.cameras import Camera
    from scene.gaussian_model import GaussianModel

class Point3D:
    def __init__(self, xyz, rgb=None, opacity=1.0, scaling=None, rotation=None, sh_features=None):
        self.xyz = xyz.astype(np.float32) if isinstance(xyz, np.ndarray) else np.array(xyz, dtype=np.float32)
        if rgb is None:
            self.rgb = np.array([128, 128, 128], dtype=np.uint8)
        else:
            if isinstance(rgb, np.ndarray) and len(rgb) >= 3:
                self.rgb = rgb[:3].astype(np.uint8)
            else:
                self.rgb = np.array([128, 128, 128], dtype=np.uint8)
        self.opacity = float(opacity)
        self.scaling = scaling if scaling is not None else np.array([1.0, 1.0, 1.0], dtype=np.float32)
        self.rotation = rotation if rotation is not None else np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self.sh_features = sh_features

def set_global_seed(config: Dict[str, Any]) -> None:
    # 设定全局随机种子与确定性（可通过config控制）
    seed = int(config.get('seed', 42))
    deterministic = bool(config.get('deterministic', True))
    try:
        # 为 cuBLAS 确定性要求设置工作区（需在首次使用前设置）
        if deterministic:
            if os.environ.get('CUBLAS_WORKSPACE_CONFIG', '') == '':
                # 两个可选值：":4096:8" 或 ":16:8"
                os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            torch.cuda.reset_peak_memory_stats()
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass
    except Exception as e:
        logging.getLogger(__name__).warning(f"Failed to set global seed: {e}")

def get_camera_world_to_view_matrix(camera: "Camera") -> np.ndarray:
    # 获取相机世界到视图变换矩阵
    from utils.graphics_utils import getWorld2View2
    return getWorld2View2(camera.R, camera.T)

def get_camera_position_and_forward(camera: "Camera") -> tuple:
    # 计算相机位置和前向向量
    W2C = get_camera_world_to_view_matrix(camera)
    C2W = np.linalg.inv(W2C)
    cam_position = C2W[:3, 3]
    cam_forward = C2W[:3, :3] @ np.array([0, 0, -1])
    return cam_position, cam_forward

def load_config(config_path: str) -> Dict[str, Any]:
    # 加载配置文件
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    with open(config_path, 'r', encoding='utf-8') as f:
        config = yaml.safe_load(f)
    required_keys = ['scene_dir', 'output_dir']
    for key in required_keys:
        if key not in config:
            config[key] = "" if key == 'scene_dir' else "./output/progressive/"
    return config

def create_model_params(scene_dir: str, output_dir: str, config: Dict[str, Any]):
    # 创建模型参数对象
    from argparse import ArgumentParser
    from arguments import ModelParams
    parser = ArgumentParser()
    model_params = ModelParams(parser)
    actual_scene_dir = _resolve_training_directory(scene_dir, config)
    model_params.source_path = actual_scene_dir
    model_params.model_path = output_dir
    model_params.images = "images"
    model_params.depths = ""
    model_params.resolution = -1
    model_params.white_background = config.get('white_background', False)
    model_params.train_test_exp = config.get('train_test_exp', True)
    model_params.data_device = "cpu"
    model_params.eval = config.get('eval', False)
    model_params.sh_degree = config.get('sh_degree', 3)
    return model_params

def _resolve_training_directory(scene_dir: str, config: Dict[str, Any]) -> str:
    # 解析训练目录路径
    train_dir = config.get('train_dir', '').strip()
    if train_dir and os.path.exists(train_dir):
        if _is_valid_colmap_directory(train_dir):
            print(f"Using explicit train_dir: {train_dir}")
            return train_dir
        else:
            print(f"Warning: train_dir '{train_dir}' does not contain valid COLMAP data, falling back to auto-detection")
    if scene_dir and os.path.exists(scene_dir):
        potential_train_dir = os.path.join(scene_dir, "train")
        if os.path.exists(potential_train_dir) and _is_valid_colmap_directory(potential_train_dir):
            print(f"Auto-detected train directory: {potential_train_dir}")
            return potential_train_dir
    if scene_dir and os.path.exists(scene_dir):
        if _is_valid_colmap_directory(scene_dir):
            print(f"Using scene_dir as training directory: {scene_dir}")
            return scene_dir
        else:
            print(f"Warning: scene_dir '{scene_dir}' does not contain valid COLMAP data")
    print(f"Warning: No valid COLMAP directory found, using original scene_dir: {scene_dir}")
    return scene_dir

def _is_valid_colmap_directory(directory: str) -> bool:
    # 检查是否为有效的COLMAP目录
    if not os.path.exists(directory):
        return False
    sparse_dirs = [
        os.path.join(directory, "sparse", "0"),
        os.path.join(directory, "sparse")
    ]
    for sparse_dir in sparse_dirs:
        if os.path.exists(sparse_dir):
            required_files = ['images', 'cameras', 'points3D']
            extensions = ['.bin', '.txt']
            all_files_exist = True
            for file_base in required_files:
                file_exists = False
                for ext in extensions:
                    file_path = os.path.join(sparse_dir, file_base + ext)
                    if os.path.exists(file_path):
                        file_exists = True
                        break
                if not file_exists:
                    all_files_exist = False
                    break
            if all_files_exist:
                return True
    return False

def resolve_validation_directory(config: Dict[str, Any]) -> str:
    # 解析验证目录路径
    val_dir = config.get('val_dir', '').strip()
    if val_dir and os.path.exists(val_dir):
        if _is_valid_colmap_directory(val_dir):
            print(f"Using explicit val_dir: {val_dir}")
            return val_dir
        else:
            print(f"Warning: val_dir '{val_dir}' does not contain valid COLMAP data, falling back to auto-detection")
    scene_dir = config.get('scene_dir', '').strip()
    if scene_dir and os.path.exists(scene_dir):
        for subdir_name in ['val', 'test']:
            potential_val_dir = os.path.join(scene_dir, subdir_name)
            if os.path.exists(potential_val_dir) and _is_valid_colmap_directory(potential_val_dir):
                print(f"Auto-detected validation directory: {potential_val_dir}")
                return potential_val_dir
    print("No separate validation directory found, will use training cameras for validation")
    return None

class CameraFrustumCalculator:
    def __init__(self, near_plane: float = 0.01, margin_pixels: int = 5):
        self.near_plane = near_plane
        self.margin_pixels = margin_pixels
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
    
    def check_points_in_frustum(self, points: np.ndarray, camera: "Camera",
                               far_plane: float = None, return_distances: bool = False) -> np.ndarray:
        # 检查点是否在相机视锥内
        if len(points) == 0:
            if return_distances:
                return np.array([], dtype=bool), np.array([])
            return np.array([], dtype=bool)
        W2C = get_camera_world_to_view_matrix(camera)
        points_homo = np.hstack([points, np.ones((len(points), 1))]).astype(np.float32)
        points_cam_homo = points_homo @ W2C.T
        points_cam = points_cam_homo[:, :3]
        depths = points_cam[:, 2]
        depth_mask = depths > self.near_plane
        if far_plane is None:
            valid_depths = depths[depths > self.near_plane]
            if valid_depths.size > 0:
                try:
                    far_plane = float(np.percentile(valid_depths, 97.0))
                except Exception:
                    far_plane = None
            else:
                far_plane = None
        if far_plane is not None:
            far_mask = depths < far_plane
            depth_mask = depth_mask & far_mask
        from utils.graphics_utils import fov2focal
        fx = fov2focal(camera.FoVx, camera.image_width)
        fy = fov2focal(camera.FoVy, camera.image_height)
        cx = camera.image_width / 2.0
        cy = camera.image_height / 2.0
        depths_safe = np.where(depths > 1e-6, depths, 1e-6)
        x_pixel = (points_cam[:, 0] * fx / depths_safe) + cx
        y_pixel = (points_cam[:, 1] * fy / depths_safe) + cy
        image_mask = ((x_pixel >= -self.margin_pixels) &
                (x_pixel <= camera.image_width + self.margin_pixels) &
                (y_pixel >= -self.margin_pixels) &
                (y_pixel <= camera.image_height + self.margin_pixels))
        final_mask = depth_mask & image_mask
        if return_distances:
            return final_mask, depths
        return final_mask

    def check_points_in_cameras_frustum(self, points: np.ndarray, cameras: List["Camera"],
                                           camera_indices: List[int]) -> np.ndarray:
        if len(points) == 0 or not camera_indices:
            return np.array([], dtype=bool)
        combined_mask = np.zeros(len(points), dtype=bool)
        for cam_idx in camera_indices:
            if cam_idx < len(cameras):
                camera = cameras[cam_idx]
                camera_mask = self.check_points_in_frustum(points, camera)
                combined_mask |= camera_mask
        return combined_mask

def compute_adaptive_far_plane(camera: "Camera", points: np.ndarray, percentile: float = 97.0) -> float:
    if points is None or len(points) == 0:
        return 1000.0
    W2C = get_camera_world_to_view_matrix(camera)
    points_homo = np.hstack([points, np.ones((len(points), 1))]).astype(np.float32)
    points_cam = (points_homo @ W2C.T)[:, :3]
    depths = points_cam[:, 2]
    valid_depths = depths[depths > 1e-6]
    if valid_depths.size == 0:
        return 1000.0
    far_plane = float(np.percentile(valid_depths, percentile))
    return float(max(1.0, min(far_plane, 5000.0)))

def compute_camera_lod_probabilities(camera: "Camera", visible_points: np.ndarray,
                                    visible_indices: np.ndarray, config: Dict[str, Any]) -> Dict[int, float]:
    # 计算相机LOD分层概率
    if visible_points is None or len(visible_points) == 0:
        return {}
    from utils.progressive_utils import get_camera_position_and_forward
    cam_pos, _ = get_camera_position_and_forward(camera)
    distances = np.linalg.norm(visible_points - cam_pos, axis=1)
    point_config = config.get('point_selection', {})
    near_percentile = point_config.get('near_percentile', 20.0)
    mid_percentile = point_config.get('mid_percentile', 60.0)
    near_prob = point_config.get('near_probability', 1.0)
    mid_prob = point_config.get('mid_probability', 0.50)
    far_prob = point_config.get('far_probability', 0.25)
    high_density_ratio = point_config.get('high_density_ratio', 0.20)
    min_prob = point_config.get('min_prob', 0.10)
    alpha = point_config.get('exponential_alpha', 3.0)
    near_threshold = np.percentile(distances, near_percentile)
    mid_threshold = np.percentile(distances, mid_percentile)
    max_distance = np.max(distances)
    probabilities = np.zeros(len(distances))
    near_mask = distances <= near_threshold
    probabilities[near_mask] = near_prob
    mid_mask = (distances > near_threshold) & (distances <= mid_threshold)
    if np.any(mid_mask):
        mid_distances = distances[mid_mask]
        normalized_pos = (mid_distances - near_threshold) / max(1e-6, mid_threshold - near_threshold)
        high_density_mask = normalized_pos <= high_density_ratio
        mid_indices = np.where(mid_mask)[0]
        probabilities[mid_indices[high_density_mask]] = mid_prob
        decay_mask = normalized_pos > high_density_ratio
        if np.any(decay_mask):
            decay_positions = normalized_pos[decay_mask]
            decay_ratios = (decay_positions - high_density_ratio) / (1.0 - high_density_ratio)
            decay_factors = np.exp(-alpha * decay_ratios)
            decay_probs = mid_prob * decay_factors + min_prob * (1 - decay_factors)
            decay_indices = mid_indices[decay_mask]
            probabilities[decay_indices] = decay_probs
    far_mask = distances > mid_threshold
    if np.any(far_mask):
        far_distances = distances[far_mask]
        normalized_pos = (far_distances - mid_threshold) / max(1e-6, max_distance - mid_threshold)
        high_density_mask = normalized_pos <= high_density_ratio
        far_indices = np.where(far_mask)[0]
        probabilities[far_indices[high_density_mask]] = far_prob
        decay_mask = normalized_pos > high_density_ratio
        if np.any(decay_mask):
            decay_positions = normalized_pos[decay_mask]
            decay_ratios = (decay_positions - high_density_ratio) / (1.0 - high_density_ratio)
            decay_factors = np.exp(-alpha * decay_ratios)
            decay_probs = far_prob * decay_factors + min_prob * (1 - decay_factors)
            decay_indices = far_indices[decay_mask]
            probabilities[decay_indices] = decay_probs
    probabilities = np.clip(probabilities, min_prob, 1.0)
    return dict(zip(visible_indices.astype(int), probabilities.astype(float)))

def combine_camera_probabilities(camera_probs_list: List[Dict[int, float]], mode: str = 'union') -> Dict[int, float]:
    # 合并多相机概率：支持 'union'（1-Π(1-p)）、'max'、'mean'
    if not camera_probs_list:
        return {}
    all_indices: Set[int] = set()
    for mp in camera_probs_list:
        all_indices.update(mp.keys())
    combined: Dict[int, float] = {}
    mode = (mode or 'union').lower()
    for idx in all_indices:
        vals = [mp[idx] for mp in camera_probs_list if idx in mp]
        if not vals:
            continue
        if mode == 'max':
            combined[idx] = float(max(vals))
        elif mode == 'mean':
            combined[idx] = float(np.mean(vals))
        else:
            prob_not = 1.0
            for v in vals:
                prob_not *= (1.0 - v)
            combined[idx] = 1.0 - prob_not
    return combined

class CameraAnalysisTools:
    def __init__(self, config: Dict[str, Any]):
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.frustum_calculator = CameraFrustumCalculator()
    
    def estimate_scene_center(self, cameras: List["Camera"], camera_indices: List[int]) -> np.ndarray:
        positions = []
        for cam_idx in camera_indices:
            camera = cameras[cam_idx]
            cam_pos, _ = get_camera_position_and_forward(camera)
            positions.append(cam_pos)
        positions = np.array(positions)
        return np.mean(positions, axis=0)
    
    def compute_coverage_heatmap(self, cameras: List["Camera"], camera_indices: List[int],
                               scene_center: np.ndarray, grid_resolution: int = 30) -> tuple:
        if not camera_indices:
            bbox_min = np.array([-1, -1])
            bbox_max = np.array([1, 1])
            return np.zeros((grid_resolution, grid_resolution)), (bbox_min, bbox_max)
        camera_positions = []
        for cam_idx in camera_indices:
            if cam_idx < len(cameras):
                cam_pos, _ = get_camera_position_and_forward(cameras[cam_idx])
                camera_positions.append(cam_pos)
        if not camera_positions:
            bbox_min = np.array([-1, -1])
            bbox_max = np.array([1, 1])
            return np.zeros((grid_resolution, grid_resolution)), (bbox_min, bbox_max)
        camera_positions = np.array(camera_positions)
        bbox_min = np.min(camera_positions[:, [0, 2]], axis=0) - 5.0
        bbox_max = np.max(camera_positions[:, [0, 2]], axis=0) + 5.0
        x_coords = np.linspace(bbox_min[0], bbox_max[0], grid_resolution)
        z_coords = np.linspace(bbox_min[1], bbox_max[1], grid_resolution)
        coverage_heatmap = np.zeros((grid_resolution, grid_resolution))
        X, Z = np.meshgrid(x_coords, z_coords, indexing='ij')
        grid_points = np.stack([X.flatten(), np.zeros_like(X.flatten()), Z.flatten()], axis=1)
        for cam_idx in camera_indices:
            if cam_idx < len(cameras):
                camera = cameras[cam_idx]
                frustum_mask = self.frustum_calculator.check_points_in_frustum(grid_points, camera)
                coverage_heatmap.flat[frustum_mask] += 1
        return coverage_heatmap, (bbox_min, bbox_max)

    def compute_camera_coverage(self, camera: "Camera", cameras: List["Camera"],
                                                  camera_indices: List[int], scene_center: np.ndarray) -> float:
        coverage_heatmap, bbox_info = self.compute_coverage_heatmap(cameras, camera_indices, scene_center)
        coverage_score = self.compute_coverage_score_from_heatmap(camera, coverage_heatmap, bbox_info)
        return coverage_score

    def find_dense_regions(self, coverage_heatmap: np.ndarray, bbox_info: tuple,
                                       grid_resolution: int = 30, density_threshold_percentile: float = 75) -> tuple:
        if coverage_heatmap.size == 0 or np.max(coverage_heatmap) == 0:
            return np.zeros_like(coverage_heatmap, dtype=bool), [], []
        non_zero_values = coverage_heatmap[coverage_heatmap > 0]
        if len(non_zero_values) == 0:
            return np.zeros_like(coverage_heatmap, dtype=bool), [], []
        density_threshold = np.percentile(non_zero_values, density_threshold_percentile)
        dense_regions_mask = coverage_heatmap >= density_threshold
        dense_centers = []
        dense_weights = []
        from scipy import ndimage
        labeled_mask, num_features = ndimage.label(dense_regions_mask)

        for region_id in range(1, num_features + 1):
            region_mask = labeled_mask == region_id
            region_indices = np.where(region_mask)
            if len(region_indices[0]) == 0:
                continue
            center_row = int(np.mean(region_indices[0]))
            center_col = int(np.mean(region_indices[1]))
            region_size = np.sum(region_mask)
            region_density = np.mean(coverage_heatmap[region_mask])
            bbox_min, bbox_max = bbox_info
            x_coords = np.linspace(bbox_min[0], bbox_max[0], grid_resolution)
            z_coords = np.linspace(bbox_min[1], bbox_max[1], grid_resolution)
            center_x = x_coords[center_col]
            center_z = z_coords[center_row]
            center_world = np.array([center_x, 0.0, center_z])
            dense_centers.append(center_world)
            dense_weights.append(region_size * region_density)
        return dense_regions_mask, dense_centers, dense_weights

    def select_camera_cluster(self, cameras: List["Camera"],
                                                   available_cameras: List[int],
                                                   scene_center: np.ndarray,
                                                   max_cluster_size: int,
                                                   last_Si_cameras: List[int] = None,
                                                   inter_group_weight: float = 0.20) -> List[int]:
        # 选择相机聚类（质量优先）
        if not available_cameras:
            return []
        if not available_cameras:
            return []

        # 计算覆盖热力图和密集区域
        coverage_heatmap, bbox_info = self.compute_coverage_heatmap(
            cameras, available_cameras, scene_center
        )
        dense_mask, dense_centers, dense_weights = self.find_dense_regions(
            coverage_heatmap, bbox_info
        )

        # 计算每个相机的基础评分
        camera_candidates = []

        # 计算上一组Si的平均位置和朝向（用于组间连续性）
        last_si_center = None
        last_si_avg_forward = None
        if last_Si_cameras and len(last_Si_cameras) > 0:
            last_si_positions = []
            last_si_forwards = []
            for last_idx in last_Si_cameras:
                if last_idx < len(cameras):
                    last_cam = cameras[last_idx]
                    last_pos, last_forward = get_camera_position_and_forward(last_cam)
                    last_si_positions.append(last_pos)
                    last_si_forwards.append(last_forward)

            if last_si_positions:
                last_si_center = np.mean(last_si_positions, axis=0)
            if last_si_forwards:
                last_si_avg_forward = np.mean(last_si_forwards, axis=0)
                last_si_avg_forward = last_si_avg_forward / np.linalg.norm(last_si_avg_forward)

        camera_info_index = {}
        for cam_idx in available_cameras:
            if cam_idx >= len(cameras):
                continue
            camera = cameras[cam_idx]
            cam_pos, cam_forward = get_camera_position_and_forward(camera)
            camera_info_index[cam_idx] = {
                'position': cam_pos,
                'forward': cam_forward,
                'camera': camera
            }

        for cam_idx in available_cameras:
            if cam_idx >= len(cameras):
                continue
            cam_info = camera_info_index[cam_idx]
            cam_pos = cam_info['position']
            cam_forward = cam_info['forward']
            camera = cam_info['camera']
            to_center_dir = (scene_center - cam_pos)
            to_center_dir = to_center_dir / np.linalg.norm(to_center_dir)
            orientation_score = max(0, np.dot(cam_forward, to_center_dir))
            coverage_score = 0.0
            if dense_centers:
                for center, weight in zip(dense_centers, dense_weights):
                    center_3d = center.reshape(1, -1)
                    frustum_mask = self.frustum_calculator.check_points_in_frustum(center_3d, camera)
                    if frustum_mask[0]:
                        coverage_score += weight
            distance_to_center = np.linalg.norm(cam_pos - scene_center)
            spatial_continuity_score = np.exp(-distance_to_center / 15.0)
            inter_group_continuity_score = 0.0
            if last_si_center is not None and last_si_avg_forward is not None:
                spatial_distance = np.linalg.norm(cam_pos - last_si_center)
                spatial_continuity = np.exp(-spatial_distance / 20.0)
                orientation_similarity = max(0, np.dot(cam_forward, last_si_avg_forward))
                inter_group_continuity_score = spatial_continuity * 0.6 + orientation_similarity * 0.4
                if not last_Si_cameras:
                    inter_group_continuity_score = 1.0
            else:
                inter_group_continuity_score = 1.0
            orientation_weight = 0.35
            coverage_weight = 0.25
            spatial_weight = 0.20
            inter_group_weight_local = inter_group_weight
            total_weight = orientation_weight + coverage_weight + spatial_weight + inter_group_weight_local
            orientation_weight /= total_weight
            coverage_weight /= total_weight
            spatial_weight /= total_weight
            inter_group_weight_local /= total_weight
            base_score = (orientation_score * orientation_weight +
                         coverage_score * coverage_weight +
                         spatial_continuity_score * spatial_weight +
                         inter_group_continuity_score * inter_group_weight_local)

            camera_candidates.append({
                'idx': cam_idx,
                'position': cam_pos,
                'forward': cam_forward,
                'orientation_score': orientation_score,
                'coverage_score': coverage_score,
                'spatial_continuity_score': spatial_continuity_score,
                'inter_group_continuity_score': inter_group_continuity_score,
                'base_score': base_score,
                'selected': False
            })

        selected_cameras = self._select_continuous_cameras(
            camera_candidates, max_size=max_cluster_size
        )
        return sorted(selected_cameras)

    def _select_continuous_cameras(self, camera_candidates: List[Dict],
                                                max_size: int) -> List[int]:
        if not camera_candidates:
            return []

        if len(camera_candidates) <= max_size:
            return [cam['idx'] for cam in camera_candidates]

        camera_candidates.sort(key=lambda x: x['base_score'], reverse=True)
        seed_camera = camera_candidates[0]
        seed_camera['selected'] = True
        selected_cameras = [seed_camera['idx']]
        selected_camera_objects = [seed_camera]
        remaining_candidates = camera_candidates[1:]
        max_orientation_diff_degrees = 120.0
        selected_camera_info = []
        check_counter = 0
        while len(selected_cameras) < max_size and remaining_candidates:
            best_candidate = None
            best_score = -1
            candidates_to_check = sorted(remaining_candidates,
                                       key=lambda x: x['base_score'],
                                       reverse=True)[:500]
            for candidate in candidates_to_check:
                if candidate['selected']:
                    continue
                check_counter += 1
                skip_orientation_check = (check_counter % 3 != 0) and len(selected_cameras) > 5
                if skip_orientation_check or self._check_group_orientation_consistency(
                    candidate, selected_camera_info, max_orientation_diff_degrees):
                    connectivity_score = self._calculate_connectivity_score(
                        candidate, selected_camera_info
                    )
                    combined_score = candidate['base_score'] * 0.6 + connectivity_score * 0.4
                    if combined_score > best_score:
                        best_score = combined_score
                        best_candidate = candidate
            if best_candidate and best_score > 0.15:
                best_candidate['selected'] = True
                selected_cameras.append(best_candidate['idx'])
                selected_camera_objects.append(best_candidate)
                selected_camera_info.append({
                    'position': best_candidate['position'],
                    'forward': best_candidate['forward']
                })
                remaining_candidates.remove(best_candidate)
            else:
                if best_candidate:
                    self.logger.info(f"No more candidates meet quality threshold, stopping selection at {len(selected_cameras)} cameras")
                else:
                    self.logger.info(f"No more candidates found, stopping selection at {len(selected_cameras)} cameras")
                break
        if len(selected_cameras) == 0:
            selected_cameras = [seed_camera['idx']]
            self.logger.warning("Only seed camera selected, this may not be sufficient for reconstruction")
        return selected_cameras

    def _check_group_orientation_consistency(self, candidate: Dict, selected_camera_info: List[Dict],
                                                     max_orientation_diff_degrees: float) -> bool:
        if not selected_camera_info:
            return True
        candidate_forward = candidate['forward']
        selected_forwards = np.array([cam['forward'] for cam in selected_camera_info])
        cos_angles = np.clip(np.dot(selected_forwards, candidate_forward), -1, 1)
        angle_diffs_rad = np.arccos(cos_angles)
        angle_diffs_deg = np.degrees(angle_diffs_rad)
        max_angle_diff = np.max(angle_diffs_deg)
        return max_angle_diff <= max_orientation_diff_degrees

    def _calculate_connectivity_score(self, candidate: Dict, selected_camera_info: List[Dict]) -> float:
        if not selected_camera_info:
            return 1.0
        candidate_pos = candidate['position']
        candidate_forward = candidate['forward']
        selected_positions = np.array([cam['position'] for cam in selected_camera_info])
        selected_forwards = np.array([cam['forward'] for cam in selected_camera_info])
        distances = np.linalg.norm(selected_positions - candidate_pos, axis=1)
        avg_distance = np.mean(distances)
        min_distance = np.min(distances)
        cos_angles = np.clip(np.dot(selected_forwards, candidate_forward), -1, 1)
        angle_diffs_rad = np.arccos(cos_angles)
        angle_diffs_deg = np.degrees(angle_diffs_rad)
        avg_angle_diff = np.mean(angle_diffs_deg)
        max_angle_diff = np.max(angle_diffs_deg)
        spatial_score = np.exp(-avg_distance / 10.0)
        angle_score = np.exp(-avg_angle_diff / 30.0)
        proximity_bonus = 1.5 if min_distance < 3.0 else 1.0
        angle_consistency_bonus = 1.2 if max_angle_diff < 45.0 else 1.0
        connectivity_score = (spatial_score * 0.6 + angle_score * 0.4) * proximity_bonus * angle_consistency_bonus
        return min(1.0, connectivity_score)

    def select_expansion_cameras(self, cameras: List["Camera"],
                                                       Si_cameras: List[int],
                                                       available_cameras: List[int],
                                                       expansion_ratio: float = 0.2) -> List[int]:
        if not Si_cameras or not available_cameras:
            return []
        si_positions = []
        si_forwards = []
        for i in Si_cameras:
            si_pos, si_forward = get_camera_position_and_forward(cameras[i])
            si_positions.append(si_pos)
            si_forwards.append(si_forward)
        si_positions = np.array(si_positions)
        si_forwards = np.array(si_forwards)
        si_center = np.mean(si_positions, axis=0)
        si_avg_forward = np.mean(si_forwards, axis=0)
        si_avg_forward = si_avg_forward / np.linalg.norm(si_avg_forward)
        si_frustum_bounds = self._compute_si_frustum_bounds(cameras, Si_cameras)
        candidate_positions = []
        candidate_forwards = []
        candidate_indices = []
        for cam_idx in available_cameras:
            if cam_idx in Si_cameras:
                continue
            candidate_indices.append(cam_idx)
            cam_pos, cam_forward = get_camera_position_and_forward(cameras[cam_idx])
            candidate_positions.append(cam_pos)
            candidate_forwards.append(cam_forward)
        if not candidate_indices:
            return []
        candidate_positions = np.array(candidate_positions)
        candidate_forwards = np.array(candidate_forwards)

        distances_to_si = np.linalg.norm(candidate_positions - si_center, axis=1)
        orientation_similarities = np.maximum(0, np.dot(candidate_forwards, si_avg_forward))
        frustum_overlaps = []
        for i, cam_idx in enumerate(candidate_indices):
            camera = cameras[cam_idx]
            overlap = self._compute_camera_frustum_overlap(
                camera, si_frustum_bounds
            )
            frustum_overlaps.append(overlap)
        frustum_overlaps = np.array(frustum_overlaps)
        overlap_scores = (frustum_overlaps * 0.5 +
                         orientation_similarities * 0.3 +
                         (1.0 / (1.0 + distances_to_si)) * 0.2)
        expansion_candidates = []
        for i, cam_idx in enumerate(candidate_indices):
            expansion_candidates.append({
                'idx': cam_idx,
                'overlap_score': overlap_scores[i],
                'frustum_overlap': frustum_overlaps[i],
                'distance': distances_to_si[i],
                'orientation_similarity': orientation_similarities[i]
            })
        expansion_candidates.sort(key=lambda x: x['overlap_score'], reverse=True)
        max_expansion = max(1, int(len(Si_cameras) * expansion_ratio))
        selected_expansion = expansion_candidates[:max_expansion]
        final_expansion = [cam for cam in selected_expansion if cam['frustum_overlap'] > 0.1]
        return [cam['idx'] for cam in final_expansion]

    def _compute_si_frustum_bounds(self, cameras: List["Camera"], si_cameras: List[int]) -> Dict[str, np.ndarray]:
        if not si_cameras:
            return {'min_bounds': np.array([-1, -1, -1]), 'max_bounds': np.array([1, 1, 1]), 'center': np.array([0, 0, 0])}
        all_vertices = []
        for cam_idx in si_cameras:
            camera = cameras[cam_idx]
            frustum_vertices = self._get_camera_frustum_vertices(camera)
            all_vertices.extend(frustum_vertices)
        all_vertices = np.array(all_vertices)
        min_bounds = np.min(all_vertices, axis=0)
        max_bounds = np.max(all_vertices, axis=0)
        center = np.mean(all_vertices, axis=0)
        return {
            'min_bounds': min_bounds,
            'max_bounds': max_bounds,
            'center': center
        }

    def _get_camera_frustum_vertices(self, camera: "Camera") -> List[np.ndarray]:
        from utils.graphics_utils import fov2focal
        fx = fov2focal(camera.FoVx, camera.image_width)
        fy = fov2focal(camera.FoVy, camera.image_height)
        cx = camera.image_width / 2.0
        cy = camera.image_height / 2.0
        near = 0.1
        far = 1000.0
        near_corners = np.array([
            [(-cx) * near / fx, (-cy) * near / fy, near],
            [(camera.image_width - cx) * near / fx, (-cy) * near / fy, near],
            [(camera.image_width - cx) * near / fx, (camera.image_height - cy) * near / fy, near],
            [(-cx) * near / fx, (camera.image_height - cy) * near / fy, near]
        ])
        far_corners = np.array([
            [(-cx) * far / fx, (-cy) * far / fy, far],
            [(camera.image_width - cx) * far / fx, (-cy) * far / fy, far],
            [(camera.image_width - cx) * far / fx, (camera.image_height - cy) * far / fy, far],
            [(-cx) * far / fx, (camera.image_height - cy) * far / fy, far]
        ])
        camera_center = np.array([[0, 0, 0]])
        W2C = get_camera_world_to_view_matrix(camera)
        C2W = np.linalg.inv(W2C)
        vertices_cam = np.vstack([camera_center, near_corners, far_corners])
        vertices_homo = np.hstack([vertices_cam, np.ones((len(vertices_cam), 1))])
        vertices_world_homo = vertices_homo @ C2W.T
        vertices_world = vertices_world_homo[:, :3]
        return vertices_world.tolist()

    def _compute_camera_frustum_overlap(self, camera: "Camera",
                                                  si_frustum_bounds: Dict[str, np.ndarray]) -> float:
        candidate_vertices = self._get_camera_frustum_vertices(camera)
        candidate_vertices = np.array(candidate_vertices)
        min_bounds = si_frustum_bounds['min_bounds']
        max_bounds = si_frustum_bounds['max_bounds']
        in_bounds_count = 0
        for vertex in candidate_vertices:
            if np.all(vertex >= min_bounds) and np.all(vertex <= max_bounds):
                in_bounds_count += 1
        overlap_ratio = in_bounds_count / len(candidate_vertices)
        return overlap_ratio

def update_constraint_pool(camera_analysis: "CameraAnalysisTools",
                           cameras: List["Camera"],
                           Si_cameras: List[int],
                           current_pool: Set[int],
                           select_ratio: float = 0.10) -> Set[int]:
    if not Si_cameras:
        return current_pool
    scene_center = camera_analysis.estimate_scene_center(cameras, Si_cameras)
    coverage_scores: Dict[int, float] = {}
    for idx in Si_cameras:
        try:
            coverage_scores[idx] = camera_analysis.compute_camera_coverage(cameras[idx], cameras, Si_cameras, scene_center)
        except Exception:
            coverage_scores[idx] = 0.0
    forwards = []
    for i in Si_cameras:
        _, fwd = get_camera_position_and_forward(cameras[i])
        fwdn = fwd / (np.linalg.norm(fwd) + 1e-8)
        forwards.append(fwdn)
    centroid_forward = np.mean(np.array(forwards), axis=0)
    centroid_forward = centroid_forward / (np.linalg.norm(centroid_forward) + 1e-8)
    orientation_scores: Dict[int, float] = {}
    for idx in Si_cameras:
        _, fwd = get_camera_position_and_forward(cameras[idx])
        fwd = fwd / (np.linalg.norm(fwd) + 1e-8)
        orientation_scores[idx] = max(0.0, float(np.dot(fwd, centroid_forward)))
    diversity_scores: Dict[int, float] = {idx: 1.0 for idx in Si_cameras}
    if current_pool:
        pool_forwards = []
        for j in current_pool:
            if j < len(cameras):
                _, pf = get_camera_position_and_forward(cameras[j])
                pool_forwards.append(pf / (np.linalg.norm(pf) + 1e-8))
        if pool_forwards:
            pool_forwards = np.array(pool_forwards)
            for idx in Si_cameras:
                _, fwd = get_camera_position_and_forward(cameras[idx])
                fwd = fwd / (np.linalg.norm(fwd) + 1e-8)
                cos_sim = np.clip(pool_forwards @ fwd, -1, 1)
                max_sim = float(np.max(cos_sim)) if cos_sim.size > 0 else 0.0
                diversity_scores[idx] = 1.0 - max_sim

    scores: Dict[int, float] = {}
    for idx in Si_cameras:
        scores[idx] = 0.5 * coverage_scores.get(idx, 0.0) + 0.3 * orientation_scores.get(idx, 0.0) + 0.2 * diversity_scores.get(idx, 1.0)
    k = max(1, int(round(float(select_ratio) * len(Si_cameras))))
    top_candidates = sorted(Si_cameras, key=lambda x: scores.get(x, 0.0), reverse=True)[:k]
    updated_pool = set(current_pool)
    updated_pool.update(top_candidates)
    return updated_pool

def merge_with_constraint_pool(S0_cameras: List[int], constraint_pool: Set[int]) -> List[int]:
    if not constraint_pool:
        return S0_cameras
    merged = list(dict.fromkeys(S0_cameras + sorted(list(constraint_pool))))
    return merged

def save_final_results(training_log: Dict, iterations: int,
                      gaussian_model: "GaussianModel", output_dir: str) -> None:
    final_ply = os.path.join(output_dir, "final_reconstruction.ply")
    gaussian_model.save_ply(final_ply)
    final_points_count = gaussian_model.get_xyz.shape[0]
    training_log["end_time"] = datetime.now().isoformat()
    training_log["total_iterations"] = iterations
    training_log["final_points"] = final_points_count
    log_path = os.path.join(output_dir, "training_log.json")
    with open(log_path, 'w') as f:
        json.dump(training_log, f, indent=2)

def run_global_validation(gaussian_model: "GaussianModel", test_cameras: List["Camera"], config: Dict[str, Any]) -> Dict[str, float]:
    logger = logging.getLogger(__name__)
    if gaussian_model.get_xyz.shape[0] == 0:
        logger.warning("Gaussian model has no points, skipping global validation")
        return None
    if gaussian_model.get_xyz.device.type != 'cuda':
        logger.warning("Gaussian model not on GPU, skipping global validation")
        return None
    from utils.loss_utils import l1_loss, ssim
    from utils.image_utils import psnr
    from gaussian_renderer import render
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lpips_logger = logging.getLogger('lpips')
        original_level = lpips_logger.level
        lpips_logger.setLevel(logging.ERROR)
        try:
            import lpips
            lpips_fn = lpips.LPIPS(net='vgg', verbose=False).cuda()
        finally:
            lpips_logger.setLevel(original_level)

    if hasattr(gaussian_model, '_exposure') and gaussian_model._exposure is not None:
        exposure_count = gaussian_model._exposure.shape[0]
        if not hasattr(gaussian_model, 'exposure_mapping') or len(gaussian_model.exposure_mapping) == 0:
            logger.error("Exposure mapping missing - cannot align exposures for validation")
            return None
        if exposure_count < len(set(gaussian_model.exposure_mapping.values())):
            logger.warning("Exposure count < unique mapped cameras, validation may be inconsistent")
    class PipelineParams:
        def __init__(self):
            self.convert_SHs_python = False
            self.compute_cov3D_python = False
            self.debug = False
            self.antialiasing = config.get('antialiasing', True)
    pipe = PipelineParams()
    bg_color = [1, 1, 1] if config.get('white_background', False) else [0, 0, 0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")
    try:
        from diff_gaussian_rasterization import SparseGaussianAdam
        SPARSE_ADAM_AVAILABLE = True
    except:
        SPARSE_ADAM_AVAILABLE = False
    use_sparse_adam = config.get('optimizer_type', 'default') == "sparse_adam" and SPARSE_ADAM_AVAILABLE
    total_l1, total_psnr, total_ssim, total_lpips = 0.0, 0.0, 0.0, 0.0
    valid_count = 0
    with torch.no_grad():
        for idx, viewpoint in enumerate(test_cameras):
            if not hasattr(viewpoint, 'original_image') or viewpoint.original_image is None:
                logger.warning(f"Camera {idx} has no ground truth image, skip.")
                continue
            try:
                if viewpoint.original_image.device.type != 'cuda':
                    gt_image = viewpoint.original_image.cuda()
                else:
                    gt_image = viewpoint.original_image
                render_pkg = render(viewpoint, gaussian_model, pipe, background, 
                                  use_trained_exp=getattr(viewpoint, 'train_test_exp', False),
                                  separate_sh=use_sparse_adam)
                image = render_pkg["render"]

                if getattr(viewpoint, 'train_test_exp', False):
                    image = image[..., image.shape[-1] // 2:]
                    gt_image = gt_image[..., gt_image.shape[-1] // 2:]
                image = torch.clamp(image, 0.0, 1.0)
                gt_image = torch.clamp(gt_image, 0.0, 1.0)
                l1_val = l1_loss(image, gt_image).mean().double()
                psnr_val = psnr(image, gt_image).mean().double()
                ssim_val = ssim(image, gt_image).mean().double()
                lpips_input = image.unsqueeze(0) * 2 - 1
                lpips_gt = gt_image.unsqueeze(0) * 2 - 1
                lpips_val = lpips_fn(lpips_input, lpips_gt).mean().double()
                total_l1 += l1_val.item()
                total_psnr += psnr_val.item()
                total_ssim += ssim_val.item()
                total_lpips += lpips_val.item()
                valid_count += 1

            except Exception as e:
                logger.warning(f"Failed to validate camera {idx}: {e}")
                torch.cuda.empty_cache()
                continue

    if valid_count == 0:
        logger.error("No valid test cameras for validation")
        return None
    avg_l1 = total_l1 / valid_count
    avg_psnr = total_psnr / valid_count
    avg_ssim = total_ssim / valid_count
    avg_lpips = total_lpips / valid_count
    return {
        'global_l1': avg_l1,
        'global_psnr': avg_psnr,
        'global_ssim': avg_ssim,
        'global_lpips': avg_lpips,
        'test_cameras_count': valid_count,
        'total_cameras_count': len(test_cameras)
    }

class MemoryGaussianManager:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.logger = logging.getLogger(f"{__name__}.{self.__class__.__name__}")
        self.global_state = None
        self.merge_history = []

    def save_to_memory(self, gaussian_model: "GaussianModel") -> None:
        if gaussian_model.get_xyz.shape[0] == 0:
            raise RuntimeError("Cannot save empty gaussian model")
        if gaussian_model.optimizer is None:
            from arguments import OptimizationParams
            from argparse import ArgumentParser
            parser = ArgumentParser()
            temp_opt = OptimizationParams(parser)
            gaussian_model.training_setup(temp_opt)
        
        global_state = {
            '_xyz': gaussian_model._xyz.detach().cpu(),
            '_features_dc': gaussian_model._features_dc.detach().cpu(),
            '_features_rest': gaussian_model._features_rest.detach().cpu(),
            '_scaling': gaussian_model._scaling.detach().cpu(),
            '_rotation': gaussian_model._rotation.detach().cpu(),
            '_opacity': gaussian_model._opacity.detach().cpu(),
            'max_radii2D': gaussian_model.max_radii2D.detach().cpu(),
            'xyz_gradient_accum': gaussian_model.xyz_gradient_accum.detach().cpu(),
            'denom': gaussian_model.denom.detach().cpu(),
            'tmp_radii': gaussian_model.tmp_radii.detach().cpu() if hasattr(gaussian_model, 'tmp_radii') and gaussian_model.tmp_radii is not None else None,
            '_exposure': gaussian_model._exposure.detach().cpu() if gaussian_model._exposure is not None else None,
            'exposure_mapping': gaussian_model.exposure_mapping.copy() if hasattr(gaussian_model, 'exposure_mapping') and gaussian_model.exposure_mapping else {},
            'pretrained_exposures': gaussian_model.pretrained_exposures,
            'active_sh_degree': gaussian_model.active_sh_degree,
            'max_sh_degree': gaussian_model.max_sh_degree,
            'optimizer_type': gaussian_model.optimizer_type,
            'percent_dense': gaussian_model.percent_dense,
            'spatial_lr_scale': gaussian_model.spatial_lr_scale,
            'optimizer_state': gaussian_model.optimizer.state_dict() if gaussian_model.optimizer else None,
        }
        
        self.global_state = global_state

    def prune_initial(self, cameras: List["Camera"]) -> None:
        if self.global_state is None:
            raise RuntimeError("Global model not saved to memory")
        original_count = self.global_state['_xyz'].shape[0]
        scaling = torch.exp(self.global_state['_scaling'].clone().detach()).numpy()
        scaling_magnitude = np.linalg.norm(scaling, axis=1)
        xyz_data = self.global_state['_xyz'].numpy()
        if xyz_data.size > 0:
            pmin = xyz_data.min(axis=0)
            pmax = xyz_data.max(axis=0)
            bbox_diag = np.linalg.norm(pmax - pmin)
            scene_extent = float(max(1.0, 0.5 * bbox_diag))
        else:
            scene_extent = 1.0
        scaling_max = 0.01 * scene_extent
        scaling_mask = scaling_magnitude < scaling_max
        if scaling_mask.sum() < original_count:
            mask_tensor = torch.tensor(scaling_mask, dtype=torch.bool)
            self.global_state['_xyz'] = self.global_state['_xyz'][mask_tensor]
            self.global_state['_features_dc'] = self.global_state['_features_dc'][mask_tensor]
            self.global_state['_features_rest'] = self.global_state['_features_rest'][mask_tensor]
            self.global_state['_scaling'] = self.global_state['_scaling'][mask_tensor]
            self.global_state['_rotation'] = self.global_state['_rotation'][mask_tensor]
            self.global_state['_opacity'] = self.global_state['_opacity'][mask_tensor]
            self.global_state['max_radii2D'] = self.global_state['max_radii2D'][mask_tensor]
            self.global_state['xyz_gradient_accum'] = self.global_state['xyz_gradient_accum'][mask_tensor]
            self.global_state['denom'] = self.global_state['denom'][mask_tensor]
            if self.global_state['tmp_radii'] is not None:
                self.global_state['tmp_radii'] = self.global_state['tmp_radii'][mask_tensor]
            pruned_count = scaling_mask.sum()
            removed_count = original_count - pruned_count
            self.logger.info(f"Pruning: {pruned_count}/{original_count} retained ({pruned_count/original_count*100:.1f}%)")

    def create_local_model(self, selected_indices: List[int],
                                     training_cameras: List["Camera"]) -> "GaussianModel":
        # 从内存创建局部模型
        if self.global_state is None:
            raise RuntimeError("Global model not saved to memory")
        
        from scene import GaussianModel
        local_model = GaussianModel(
            self.global_state['max_sh_degree'],
            self.global_state['optimizer_type']
        )
        if len(selected_indices) > 0:
            max_index = self.global_state['_xyz'].shape[0] - 1
            valid_indices = [idx for idx in selected_indices if 0 <= idx <= max_index]
            if len(valid_indices) != len(selected_indices):
                self.logger.warning(f"Removed {len(selected_indices) - len(valid_indices)} invalid indices")
            if len(valid_indices) == 0:
                self._create_empty_local_model(local_model)
                local_model.original_global_indices = torch.empty(0, dtype=torch.long, device="cuda")
            else:
                indices_tensor = torch.tensor(valid_indices, device="cpu")
                local_model._xyz = nn.Parameter(self.global_state['_xyz'][indices_tensor].cuda().requires_grad_(True))
                local_model._features_dc = nn.Parameter(self.global_state['_features_dc'][indices_tensor].cuda().requires_grad_(True))
                local_model._features_rest = nn.Parameter(self.global_state['_features_rest'][indices_tensor].cuda().requires_grad_(True))
                local_model._scaling = nn.Parameter(self.global_state['_scaling'][indices_tensor].cuda().requires_grad_(True))
                local_model._rotation = nn.Parameter(self.global_state['_rotation'][indices_tensor].cuda().requires_grad_(True))
                local_model._opacity = nn.Parameter(self.global_state['_opacity'][indices_tensor].cuda().requires_grad_(True))
                local_model.max_radii2D = self.global_state['max_radii2D'][indices_tensor].cuda()
                local_model.xyz_gradient_accum = self.global_state['xyz_gradient_accum'][indices_tensor].cuda()
                local_model.denom = self.global_state['denom'][indices_tensor].cuda()
                if self.global_state['tmp_radii'] is not None:
                    local_model.tmp_radii = self.global_state['tmp_radii'][indices_tensor].cuda()
                else:
                    local_model.tmp_radii = None
                local_model.original_global_indices = torch.tensor(valid_indices, dtype=torch.long, device="cuda")
        else:
            self._create_empty_local_model(local_model)
            local_model.original_global_indices = torch.empty(0, dtype=torch.long, device="cuda")
        
        local_model.active_sh_degree = self.global_state['active_sh_degree']
        local_model.percent_dense = self.global_state['percent_dense']
        local_model.spatial_lr_scale = self.global_state['spatial_lr_scale']

        self._setup_local_exposure(local_model, training_cameras)

        local_model.setup_functions()

        return local_model

    def _create_empty_local_model(self, local_model: "GaussianModel") -> None:
        local_model._xyz = nn.Parameter(torch.empty(0, 3, device="cuda").requires_grad_(True))
        local_model._features_dc = nn.Parameter(torch.empty(0, 1, 3, device="cuda").requires_grad_(True))
        local_model._features_rest = nn.Parameter(torch.empty(0, 15, 3, device="cuda").requires_grad_(True))
        local_model._scaling = nn.Parameter(torch.empty(0, 3, device="cuda").requires_grad_(True))
        local_model._rotation = nn.Parameter(torch.empty(0, 4, device="cuda").requires_grad_(True))
        local_model._opacity = nn.Parameter(torch.empty(0, 1, device="cuda").requires_grad_(True))
        local_model.max_radii2D = torch.empty(0, device="cuda")
        local_model.xyz_gradient_accum = torch.empty(0, 1, device="cuda")
        local_model.denom = torch.empty(0, 1, device="cuda")
        local_model.tmp_radii = None

    def _setup_local_exposure(self, local_model: "GaussianModel", training_cameras: List["Camera"]) -> None:
        if training_cameras:
            if not hasattr(self, 'global_exposure_mapping'):
                self.global_exposure_mapping = {}
                self.global_exposure_params = None
            local_to_global_mapping = {}
            local_exposure_indices = []
            for local_idx, cam in enumerate(training_cameras):
                if cam.image_name not in self.global_exposure_mapping:
                    global_idx = len(self.global_exposure_mapping)
                    self.global_exposure_mapping[cam.image_name] = global_idx
                else:
                    global_idx = self.global_exposure_mapping[cam.image_name]
                local_to_global_mapping[local_idx] = global_idx
                local_exposure_indices.append(global_idx)
            max_global_idx = max(self.global_exposure_mapping.values()) if self.global_exposure_mapping else -1
            required_size = max_global_idx + 1
            if self.global_exposure_params is None or self.global_exposure_params.shape[0] < required_size:
                new_size = required_size
                new_exposure = torch.eye(3, 4, device="cuda")[None].repeat(new_size, 1, 1)
                if self.global_exposure_params is not None:
                    old_size = self.global_exposure_params.shape[0]
                    new_exposure[:old_size] = self.global_exposure_params[:old_size]
                self.global_exposure_params = new_exposure
            local_exposure = self.global_exposure_params[local_exposure_indices].clone()
            local_model._exposure = nn.Parameter(local_exposure.requires_grad_(True))
            local_model.exposure_mapping = {cam.image_name: local_idx for local_idx, cam in enumerate(training_cameras)}
            local_model.global_exposure_mapping = local_to_global_mapping
            local_model.pretrained_exposures = None
        else:
            local_model._exposure = nn.Parameter(torch.eye(3, 4, device="cuda")[None].requires_grad_(True))
            local_model.exposure_mapping = {}
            local_model.global_exposure_mapping = {}
            local_model.pretrained_exposures = None

    def merge_local_to_global(self, local_model: "GaussianModel",
                                  old_global_indices: List[int], new_local_indices: List[int] = None) -> None:
        # 将局部模型合并到全局模型
        if self.global_state is None:
            raise RuntimeError("Global model not saved to memory")

        local_attributes = self._extract_local_model_attributes(local_model)

        # 处理旧点更新和新点追加
        self._merge_with_densification_support(local_attributes, old_global_indices, new_local_indices or [])

        self._update_global_exposure(local_model)

        self._update_global_training_state(local_model)

    def _extract_local_model_attributes(self, local_model: "GaussianModel") -> Dict[str, torch.Tensor]:
        return {
            '_xyz': local_model._xyz.detach().cpu(),
            '_features_dc': local_model._features_dc.detach().cpu(),
            '_features_rest': local_model._features_rest.detach().cpu(),
            '_scaling': local_model._scaling.detach().cpu(),
            '_rotation': local_model._rotation.detach().cpu(),
            '_opacity': local_model._opacity.detach().cpu(),
            'max_radii2D': local_model.max_radii2D.detach().cpu(),
            'xyz_gradient_accum': local_model.xyz_gradient_accum.detach().cpu(),
            'denom': local_model.denom.detach().cpu(),
            'tmp_radii': local_model.tmp_radii.detach().cpu() if local_model.tmp_radii is not None else None,
        }

    def _merge_with_densification_support(self, local_attributes: Dict[str, torch.Tensor],
                                         old_global_indices: List[int], new_local_indices: List[int]) -> None:
        updated_count = 0
        appended_count = 0
        
        # 1. 更新旧点（原位覆盖）
        if old_global_indices:
            updated_count = self._update_existing_points(local_attributes, old_global_indices)
        
        # 2. 追加新点（密化产生的点）
        if new_local_indices:
            original_local_count = len(old_global_indices)
            appended_count = self._append_new_points(local_attributes, new_local_indices, original_local_count)
        
        # 3. 记录合并统计信息
        merge_stats = {
            'local_points_total': local_attributes['_xyz'].shape[0],
            'updated_old_points': updated_count,
            'appended_new_points': appended_count,
            'total_global_points': self.global_state['_xyz'].shape[0]
        }
        self.merge_history.append(merge_stats)
        
        self.logger.info(f"Merge complete: {updated_count} updated, {appended_count} appended, total {merge_stats['total_global_points']}")

    def _update_existing_points(self, local_attributes: Dict[str, torch.Tensor], 
                               old_global_indices: List[int]) -> int:
        if not old_global_indices:
            return 0
        
        # 获取局部模型中旧点的位置（前N个点，N=len(old_global_indices)）
        old_local_count = len(old_global_indices)
        
        # 创建更新掩码
        update_mask = torch.zeros(self.global_state['_xyz'].shape[0], dtype=torch.bool)
        for idx in old_global_indices:
            if 0 <= idx < len(update_mask):
                update_mask[idx] = True
        
        update_count = update_mask.sum().item()
        
        if update_count > 0:
            self.logger.info(f"Updating {update_count} existing points")

            for attr_name in local_attributes.keys():
                if attr_name in self.global_state and local_attributes[attr_name] is not None:
                    if attr_name == 'tmp_radii' and local_attributes[attr_name] is None:
                        continue

                    global_attr = self.global_state[attr_name]
                    local_attr = local_attributes[attr_name]

                    # 直接覆盖更新（移除巩固与保护性更新逻辑）
                    for i, global_idx in enumerate(old_global_indices):
                        if i < old_local_count and 0 <= global_idx < global_attr.shape[0]:
                            global_attr[global_idx] = local_attr[i]
        
        return update_count

    def _append_new_points(self, local_attributes: Dict[str, torch.Tensor], 
                          new_local_indices: List[int], original_local_count: int) -> int:
        if not new_local_indices:
            return 0
        
        self.logger.info(f"Appending {len(new_local_indices)} new points from densification")
        
        # 追加新点到全局模型
        for attr_name in local_attributes.keys():
            if attr_name in self.global_state and local_attributes[attr_name] is not None:
                if attr_name == 'tmp_radii' and local_attributes[attr_name] is None:
                    # 为新点创建默认的tmp_radii
                    if self.global_state['tmp_radii'] is not None:
                        new_tmp_radii = torch.zeros(len(new_local_indices), device="cpu")
                        self.global_state['tmp_radii'] = torch.cat([self.global_state['tmp_radii'], new_tmp_radii], dim=0)
                    continue

                global_attr = self.global_state[attr_name]
                local_attr = local_attributes[attr_name]
                
                # 提取新点的属性
                # new_local_indices已经是相对于局部模型新点部分的索引
                # 需要转换为局部模型的绝对索引：original_count + new_local_indices
                new_points_attrs = []
                for new_idx in new_local_indices:
                    # 在remove_out_of_region_points中，new_local_indices已经是调整后的
                    # 这里直接使用，但需要加上原始点数量偏移
                    local_abs_idx = original_local_count + new_idx
                    if local_abs_idx < local_attr.shape[0]:
                        new_points_attrs.append(local_attr[local_abs_idx])
                
                if new_points_attrs:
                    # 转换为tensor并拼接到全局属性末尾
                    new_points_tensor = torch.stack(new_points_attrs)
                    self.global_state[attr_name] = torch.cat([global_attr, new_points_tensor], dim=0)
        
        return len(new_local_indices)

    def _update_global_exposure(self, local_model: "GaussianModel") -> None:
        if hasattr(local_model, '_exposure') and local_model._exposure is not None:
            # 使用全局共享曝光映射进行精确更新
            if hasattr(local_model, 'global_exposure_mapping') and local_model.global_exposure_mapping:
                # 将局部训练的曝光参数写回对应的全局位置
                for local_idx, global_idx in local_model.global_exposure_mapping.items():
                    if local_idx < local_model._exposure.shape[0] and global_idx < self.global_exposure_params.shape[0]:
                        self.global_exposure_params[global_idx] = local_model._exposure[local_idx].detach()
                
                # 更新全局状态中的曝光参数
                self.global_state['_exposure'] = self.global_exposure_params.cpu()
                self.global_state['exposure_mapping'] = self.global_exposure_mapping.copy()
                
                # 添加曝光共享验证日志
                self.logger.info(f"Global exposure updated: {len(self.global_exposure_mapping)} cameras, {self.global_exposure_params.shape[0]} exposure params")
            else:
                # 向后兼容：如果没有全局映射，使用原有逻辑
                if self.global_state['_exposure'] is None:
                    self.global_state['_exposure'] = local_model._exposure.detach().cpu()

                # 更新曝光映射
                if hasattr(local_model, 'exposure_mapping') and local_model.exposure_mapping:
                    if self.global_state['exposure_mapping']:
                        self.global_state['exposure_mapping'].update(local_model.exposure_mapping)
                    else:
                        self.global_state['exposure_mapping'] = local_model.exposure_mapping.copy()

    def _update_global_training_state(self, local_model: "GaussianModel") -> None:
        # 更新训练相关的状态
        if hasattr(local_model, 'active_sh_degree'):
            self.global_state['active_sh_degree'] = local_model.active_sh_degree

        # 更新其他训练状态属性
        training_attrs = ['max_sh_degree', 'optimizer_type', 'percent_dense', 'spatial_lr_scale']
        for attr in training_attrs:
            if hasattr(local_model, attr):
                self.global_state[attr] = getattr(local_model, attr)

        # 更新optimizer状态（如果存在）
        if hasattr(local_model, 'optimizer') and local_model.optimizer is not None:
            self.global_state['optimizer_state'] = local_model.optimizer.state_dict()

    def remove_out_of_region_points(self, local_model: "GaussianModel", Si_cameras: List[int],
                                  cameras: List["Camera"], config: Dict[str, Any]) -> tuple:
        # 删除Si区域外的高斯点
        if not Si_cameras:
            return [], []

        xyz = local_model.get_xyz.detach().cpu().numpy()
        if len(xyz) == 0:
            return [], []
        original_count = len(local_model.original_global_indices)
        current_count = len(xyz)
        new_points_count = current_count - original_count
        self.logger.info(f"Processing {current_count} points: {original_count} original + {new_points_count} densified")

        # 使用Si相机组计算视域边界
        frustum_calculator = CameraFrustumCalculator()
        in_si_frustum_mask = frustum_calculator.check_points_in_cameras_frustum(
            xyz, cameras, Si_cameras
        )

        retained_count = in_si_frustum_mask.sum()
        removed_count = current_count - retained_count
        if removed_count > 0:
            self.logger.info(f"Si boundary pruning: {current_count} -> {retained_count} (-{removed_count})")
            retained_local_indices = np.where(in_si_frustum_mask)[0]
            retained_old_local_indices = retained_local_indices[retained_local_indices < original_count]
            retained_new_local_indices = retained_local_indices[retained_local_indices >= original_count] - original_count
            if len(retained_old_local_indices) > 0:
                retained_old_global_indices = local_model.original_global_indices[retained_old_local_indices].cpu().tolist()
            else:
                retained_old_global_indices = []
            mask_tensor = torch.tensor(in_si_frustum_mask, dtype=torch.bool, device=local_model.get_xyz.device)

            local_model._xyz = nn.Parameter(local_model._xyz[mask_tensor])
            local_model._features_dc = nn.Parameter(local_model._features_dc[mask_tensor])
            local_model._features_rest = nn.Parameter(local_model._features_rest[mask_tensor])
            local_model._scaling = nn.Parameter(local_model._scaling[mask_tensor])
            local_model._rotation = nn.Parameter(local_model._rotation[mask_tensor])
            local_model._opacity = nn.Parameter(local_model._opacity[mask_tensor])
            local_model.max_radii2D = local_model.max_radii2D[mask_tensor]
            local_model.xyz_gradient_accum = local_model.xyz_gradient_accum[mask_tensor]
            local_model.denom = local_model.denom[mask_tensor]
            if hasattr(local_model, 'tmp_radii') and local_model.tmp_radii is not None:
                local_model.tmp_radii = local_model.tmp_radii[mask_tensor]
            if len(retained_old_local_indices) > 0:
                local_model.original_global_indices = local_model.original_global_indices[retained_old_local_indices]
            else:
                local_model.original_global_indices = torch.empty(0, dtype=torch.long, device="cuda")
            return retained_old_global_indices, retained_new_local_indices.tolist()
        else:
            self.logger.info("All points are within Si boundary, no pruning needed")
            retained_old_global_indices = local_model.original_global_indices.cpu().tolist()
            retained_new_local_indices = list(range(new_points_count))
            return retained_old_global_indices, retained_new_local_indices
    
    def restore_to_gpu(self, training_args) -> "GaussianModel":
        # 将内存中的全局模型恢复到显存
        if self.global_state is None:
            raise RuntimeError("Global model not saved to memory")
        
        # 创建新的高斯模型
        from scene import GaussianModel
        gaussian_model = GaussianModel(
            self.global_state['max_sh_degree'], 
            self.global_state['optimizer_type']
        )
        
        # 设置核心高斯球属性
        gaussian_model._xyz = nn.Parameter(self.global_state['_xyz'].cuda().requires_grad_(True))
        gaussian_model._features_dc = nn.Parameter(self.global_state['_features_dc'].cuda().requires_grad_(True))
        gaussian_model._features_rest = nn.Parameter(self.global_state['_features_rest'].cuda().requires_grad_(True))
        gaussian_model._scaling = nn.Parameter(self.global_state['_scaling'].cuda().requires_grad_(True))
        gaussian_model._rotation = nn.Parameter(self.global_state['_rotation'].cuda().requires_grad_(True))
        gaussian_model._opacity = nn.Parameter(self.global_state['_opacity'].cuda().requires_grad_(True))
        
        # 设置训练状态
        gaussian_model.max_radii2D = self.global_state['max_radii2D'].cuda()
        gaussian_model.xyz_gradient_accum = self.global_state['xyz_gradient_accum'].cuda()
        gaussian_model.denom = self.global_state['denom'].cuda()
        
        # 设置tmp_radii
        if self.global_state['tmp_radii'] is not None:
            gaussian_model.tmp_radii = self.global_state['tmp_radii'].cuda()
        else:
            gaussian_model.tmp_radii = None
        
        # 设置模型配置属性
        gaussian_model.active_sh_degree = self.global_state['active_sh_degree']
        gaussian_model.percent_dense = self.global_state['percent_dense']
        gaussian_model.spatial_lr_scale = self.global_state['spatial_lr_scale']
        
        # 设置exposure相关属性
        if self.global_state['_exposure'] is not None:
            gaussian_model._exposure = nn.Parameter(self.global_state['_exposure'].cuda().requires_grad_(True))
            gaussian_model.exposure_mapping = self.global_state['exposure_mapping'].copy()
            gaussian_model.pretrained_exposures = self.global_state['pretrained_exposures']
        else:
            gaussian_model._exposure = nn.Parameter(torch.eye(3, 4, device="cuda")[None].requires_grad_(True))
            gaussian_model.exposure_mapping = {}
            gaussian_model.pretrained_exposures = None
        
        # 设置函数
        gaussian_model.setup_functions()
        
        # 设置训练参数（如果需要）
        if training_args and gaussian_model.optimizer is None:
            gaussian_model.training_setup(training_args)
            
            # 恢复optimizer状态（如果存在）
            if self.global_state['optimizer_state'] is not None:
                gaussian_model.optimizer.load_state_dict(self.global_state['optimizer_state'])
        
        # 验证恢复后的模型状态
        if gaussian_model.get_xyz.shape[0] == 0:
            raise RuntimeError("Restored model has no gaussians")
        
        # 确保所有张量都在正确的设备上
        if gaussian_model.get_xyz.device.type != 'cuda':
            raise RuntimeError("Model tensors not on GPU after restore")
        
        return gaussian_model
    
    def clear_local(self) -> None:
        """清理显存中的局部模型"""
        torch.cuda.empty_cache()
    
    def save_ply_from_memory(self, ply_path: str) -> None:
        """直接从内存保存点云为PLY文件，避免恢复模型到显存"""
        if self.global_state is None:
            raise RuntimeError("Global model not saved to memory")
        
        xyz = self.global_state['_xyz'].numpy()
        features_dc = self.global_state['_features_dc'].numpy()
        features_rest = self.global_state['_features_rest'].numpy()
        scaling = self.global_state['_scaling'].numpy()
        rotation = self.global_state['_rotation'].numpy()
        opacity = self.global_state['_opacity'].numpy()
        
        normals = np.zeros_like(xyz)
        
        f_dc = features_dc.transpose(0, 2, 1).reshape(features_dc.shape[0], -1)
        f_rest = features_rest.transpose(0, 2, 1).reshape(features_rest.shape[0], -1)
        
        l = ['x', 'y', 'z', 'nx', 'ny', 'nz']
        for i in range(f_dc.shape[1]):
            l.append(f'f_dc_{i}')
        for i in range(f_rest.shape[1]):
            l.append(f'f_rest_{i}')
        l.append('opacity')
        for i in range(scaling.shape[1]):
            l.append(f'scale_{i}')
        for i in range(rotation.shape[1]):
            l.append(f'rot_{i}')
        
        dtype_full = [(attribute, 'f4') for attribute in l]
        
        attributes = np.concatenate((xyz, normals, f_dc, f_rest, opacity, scaling, rotation), axis=1)
        
        elements = np.empty(xyz.shape[0], dtype=dtype_full)
        elements[:] = list(map(tuple, attributes))
        
        from plyfile import PlyData, PlyElement
        
        el = PlyElement.describe(elements, 'vertex')
        PlyData([el]).write(ply_path)
    
    def get_xyz_from_memory(self) -> np.ndarray:
        """从内存中获取高斯点的xyz数据"""
        if self.global_state is None:
            raise RuntimeError("Global model not saved to memory")
        
        xyz_tensor = self.global_state['_xyz']
        return xyz_tensor.numpy() 
    
    def get_model_info(self) -> Dict[str, Any]:
        """获取全局模型信息"""
        if self.global_state is None:
            return {"gaussians_count": 0}
        
        return {
            "gaussians_count": self.global_state['_xyz'].shape[0],
            "active_sh_degree": self.global_state['active_sh_degree'],
            "spatial_lr_scale": self.global_state['spatial_lr_scale']
        }
    
    def get_merge_history(self) -> List[Dict[str, Any]]:
        """获取合并历史记录"""
        return self.merge_history.copy()

    def deduplicate_global(self, voxel_size: float = 0.005) -> Dict[str, int]:
        """对全局点进行简单体素去重，按第一个出现的点保留属性。
        返回统计信息：{'before':N, 'after':M, 'removed':K}
        """
        if self.global_state is None:
            raise RuntimeError("Global model not saved to memory")
        if voxel_size <= 0:
            return {'before': int(self.global_state['_xyz'].shape[0]), 'after': int(self.global_state['_xyz'].shape[0]), 'removed': 0}

        xyz = self.global_state['_xyz'].numpy()
        if xyz.size == 0:
            return {'before': 0, 'after': 0, 'removed': 0}

        # 体素键
        keys = np.floor(xyz / float(voxel_size)).astype(np.int64)
        # 唯一键索引（保留首次出现）
        # 将三维键转换为可哈希tuple
        tuples = [tuple(row.tolist()) for row in keys]
        first_index = {}
        keep_mask = np.zeros(len(tuples), dtype=bool)
        for i, t in enumerate(tuples):
            if t not in first_index:
                first_index[t] = i
                keep_mask[i] = True

        before = int(len(keep_mask))
        after = int(keep_mask.sum())
        removed = before - after
        if removed <= 0:
            return {'before': before, 'after': after, 'removed': 0}

        # 应用掩码到所有全局属性
        mask_tensor = torch.tensor(keep_mask, dtype=torch.bool)
        for attr in ['_xyz','_features_dc','_features_rest','_scaling','_rotation','_opacity','max_radii2D','xyz_gradient_accum','denom']:
            if self.global_state.get(attr, None) is not None:
                self.global_state[attr] = self.global_state[attr][mask_tensor]
        if self.global_state.get('tmp_radii', None) is not None:
            self.global_state['tmp_radii'] = self.global_state['tmp_radii'][mask_tensor]

        return {'before': before, 'after': after, 'removed': removed}

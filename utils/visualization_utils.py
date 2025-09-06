#
# Progressive 3DGS Visualization Module
#

import os
import numpy as np
from typing import List, Dict, Any, Optional, Tuple
import logging
from dataclasses import dataclass

try:
    import open3d as o3d
    OPEN3D_AVAILABLE = True
except ImportError:
    OPEN3D_AVAILABLE = False
    print("Warning: Open3D not available. Please install with: pip install open3d")

from scene.cameras import Camera
from .progressive_utils import Point3D, get_camera_world_to_view_matrix

logger = logging.getLogger(__name__)

@dataclass
class VisualizationConfig:
    """可视化配置类"""
    window_width: int = 1920
    window_height: int = 1080
    point_size: float = 2.0
    line_width: float = 2.0
    show_camera_frustums: bool = True
    show_popup_window: bool = True
    background_color: Tuple[float, float, float] = (0.05, 0.05, 0.05)
    
    # 颜色方案
    global_points_color: Tuple[float, float, float] = (0.3, 0.3, 0.3)
    selected_points_color: Tuple[float, float, float] = (1.0, 0.0, 0.0)
    si_cameras_color: Tuple[float, float, float] = (1.0, 0.0, 0.0)  # 红色：Si相机组
    expansion_cameras_color: Tuple[float, float, float] = (0.0, 0.5, 1.0)  # 蓝色：扩展相机
    used_cameras_color: Tuple[float, float, float] = (0.0, 0.8, 0.0)  # 绿色：已使用相机
    unused_cameras_color: Tuple[float, float, float] = (0.6, 0.6, 0.6)  # 灰色：未使用相机

class IndexMapper:
    """点云索引映射器 - 确保选中点与原始点云的精确对应"""
    
    def __init__(self, global_points: List[Point3D]):
        self.global_points = global_points
        self.total_points = len(global_points)
    
    def validate_indices(self, selected_indices: Any) -> Tuple[np.ndarray, int]:
        """验证并标准化索引"""
        if selected_indices is None:
            return np.array([], dtype=int), 0
        
        # 转换为numpy数组
        if isinstance(selected_indices, (list, tuple)):
            indices_array = np.array(selected_indices, dtype=int)
        elif isinstance(selected_indices, np.ndarray):
            indices_array = selected_indices.astype(int)
        else:
            logger.error(f"Invalid selected_indices type: {type(selected_indices)}")
            return np.array([], dtype=int), 0
        
        if len(indices_array) == 0:
            return np.array([], dtype=int), 0
        
        # 验证索引范围
        valid_mask = (indices_array >= 0) & (indices_array < self.total_points)
        valid_indices = indices_array[valid_mask]
        invalid_count = len(indices_array) - len(valid_indices)
        
        if invalid_count > 0:
            logger.warning(f"Found {invalid_count} invalid indices out of range")
        
        # 去重
        unique_indices = np.unique(valid_indices)
        
        return unique_indices, len(unique_indices)

class VisualizationManager:
    """可视化管理器 - 统一管理弹窗显示和文件保存"""

    def __init__(self, config: Optional[VisualizationConfig] = None):
        self.config = config or VisualizationConfig()
        
        if not OPEN3D_AVAILABLE:
            raise ImportError("Open3D is required for visualization")
    
    def visualize_iteration(self, iteration: int, cameras: List[Camera],
                           si_cameras: List[int], s0_cameras: List[int],
                           global_points: List[Point3D], selected_points: List[Point3D],
                           selected_indices: Any = None, new_points: Optional[List[Point3D]] = None,
                           training_log: Optional[Dict] = None, output_dir: str = None,
                           expansion_cameras: List[int] = None) -> str:
        """统一的可视化入口 - 弹窗显示并保存完全一致的文件"""
        logger.info(f"Starting visualization for iteration {iteration}")
        
        try:
            # 1. 验证和处理索引
            index_mapper = IndexMapper(global_points)
            valid_indices, selected_count = index_mapper.validate_indices(selected_indices)
            
            # 2. 构建所有几何体
            geometries = self._build_all_geometries(
                global_points, valid_indices, cameras, si_cameras, s0_cameras,
                training_log, iteration, expansion_cameras
            )
            
            # 3. 显示弹窗（如果启用）
            if self.config.show_popup_window:
                self._show_popup(geometries, iteration)
            
            # 4. 保存文件（与弹窗显示完全一致）
            saved_dir = ""
            if output_dir:
                saved_dir = self._save_scene(
                    iteration, geometries, output_dir
                )
            
            return saved_dir
            
        except Exception as e:
            logger.error(f"Visualization failed: {e}")
            raise
    
    def _build_all_geometries(self, global_points: List[Point3D], selected_indices: np.ndarray,
                             cameras: List[Camera], si_cameras: List[int], s0_cameras: List[int],
                             training_log: Optional[Dict], iteration: int,
                             expansion_cameras: List[int] = None) -> List:
        """构建所有几何体"""
        geometries = []
        
        # 计算场景缩放
        scene_scale = self._calculate_scene_scale(global_points)
        
        # 1. 点云
        if global_points:
            pcd = self._build_point_cloud(global_points, selected_indices)
            geometries.append(pcd)
        
        # 2. 相机
        used_cameras = self._extract_used_cameras(training_log, iteration)
        camera_meshes = self._build_cameras(cameras, si_cameras, s0_cameras, used_cameras, scene_scale,
                                          expansion_cameras)
        geometries.extend(camera_meshes)
        
        # 3. 视锥（如果启用）
        if self.config.show_camera_frustums:
            frustums = self._build_frustums(cameras, si_cameras, s0_cameras, scene_scale,
                                          expansion_cameras)
            geometries.extend(frustums)
        
        # 4. 坐标系
        coord_frame = self._build_coordinate_frame(scene_scale)
        geometries.append(coord_frame)
        
        return geometries
    
    def _calculate_scene_scale(self, global_points: List[Point3D]) -> float:
        """计算场景自适应缩放"""
        if not global_points:
            return 1.0
        
        points_array = np.array([p.xyz for p in global_points])
        scene_extent = np.linalg.norm(points_array.max(axis=0) - points_array.min(axis=0))
        scene_scale = max(0.1, scene_extent / 100.0)
        
        return scene_scale
    
    def _build_point_cloud(self, global_points: List[Point3D], 
                          selected_indices: np.ndarray) -> o3d.geometry.PointCloud:
        """构建点云几何体"""
        if not global_points:
            raise ValueError("No global points provided")
        
        # 提取坐标
        points_array = np.array([p.xyz for p in global_points], dtype=np.float64)
        
        # 初始化颜色（灰色）
        colors_array = np.tile(self.config.global_points_color, (len(points_array), 1))
        
        # 标记选中点（红色）
        if len(selected_indices) > 0:
            # 确保索引在有效范围内
            valid_selected = selected_indices[selected_indices < len(points_array)]
            if len(valid_selected) > 0:
                colors_array[valid_selected] = self.config.selected_points_color
        
        # 创建点云
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points_array)
        pcd.colors = o3d.utility.Vector3dVector(colors_array)
        
        return pcd
    
    def _build_cameras(self, cameras: List[Camera], si_cameras: List[int],
                      s0_cameras: List[int], used_cameras: set, scene_scale: float,
                      expansion_cameras: List[int] = None) -> List[o3d.geometry.TriangleMesh]:
        """构建相机几何体"""
        camera_meshes = []

        si_set = set(si_cameras)
        s0_set = set(s0_cameras)
        expansion_set = set(expansion_cameras) if expansion_cameras else set()
        
        for cam_idx, camera in enumerate(cameras):
            # 确定相机类型和颜色
            if cam_idx in si_set:
                # Si相机组：红色，最大尺寸
                color = self.config.si_cameras_color
                scale = scene_scale * 1.2
            elif cam_idx in expansion_set:
                # 扩展相机：蓝色，较大尺寸
                color = self.config.expansion_cameras_color
                scale = scene_scale * 1.1
            elif cam_idx in s0_set and cam_idx not in expansion_set:
                # S0中的其他相机：青色，中等尺寸
                color = (0.0, 0.8, 0.8)  # 青色
                scale = scene_scale * 1.0
            elif cam_idx in used_cameras:
                # 已使用的相机：绿色，较小尺寸
                color = self.config.used_cameras_color
                scale = scene_scale * 0.8
            else:
                # 未使用的相机：灰色，最小尺寸
                color = self.config.unused_cameras_color
                scale = scene_scale * 0.6
            
            # 创建相机mesh
            mesh = self._create_camera_mesh(camera, color, scale)
            if mesh is not None:
                camera_meshes.append(mesh)
        
        return camera_meshes
    
    def _build_frustums(self, cameras: List[Camera], si_cameras: List[int],
                       s0_cameras: List[int], scene_scale: float,
                       expansion_cameras: List[int] = None) -> List[o3d.geometry.LineSet]:
        """构建视锥几何体"""
        frustum_lines = []
        si_set = set(si_cameras)
        s0_set = set(s0_cameras)
        expansion_set = set(expansion_cameras) if expansion_cameras else set()
        
        # 为所有活跃相机创建视锥
        active_cameras = si_set | s0_set
        
        for cam_idx in active_cameras:
            if cam_idx >= len(cameras):
                continue
            
            camera = cameras[cam_idx]
            
            # 确定相机类型和颜色
            if cam_idx in si_set:
                # Si相机：红色视锥
                color = self.config.si_cameras_color
            elif cam_idx in expansion_set:
                # 扩展相机：蓝色视锥
                color = self.config.expansion_cameras_color
            elif cam_idx in s0_set and cam_idx not in expansion_set:
                # S0中的其他相机：青色视锥
                color = (0.0, 0.8, 0.8)  # 青色
            else:
                # 默认：蓝色视锥
                color = self.config.expansion_cameras_color
            
            frustum = self._create_frustum_lines(camera, color, scene_scale)
            
            if frustum is not None:
                frustum_lines.append(frustum)
        
        return frustum_lines
    
    def _build_coordinate_frame(self, scene_scale: float) -> o3d.geometry.TriangleMesh:
        """构建坐标系"""
        size = scene_scale * 0.2
        return o3d.geometry.TriangleMesh.create_coordinate_frame(size=size, origin=[0, 0, 0])
    
    def _create_camera_mesh(self, camera: Camera, color: Tuple[float, float, float], 
                           scale: float) -> Optional[o3d.geometry.TriangleMesh]:
        """创建单个相机mesh"""
        try:
            # 从官方Camera类构建intrinsic和extrinsic矩阵
            from utils.graphics_utils import fov2focal
            fx = fov2focal(camera.FoVx, camera.image_width)
            fy = fov2focal(camera.FoVy, camera.image_height)
            cx = camera.image_width / 2.0
            cy = camera.image_height / 2.0
            
            intrinsic = np.array([[fx, 0, cx],
                                  [0, fy, cy],
                                  [0, 0, 1]], dtype=np.float32)
            
            # 获取正确的外参矩阵（世界->相机），并求相机到世界
            W2C = get_camera_world_to_view_matrix(camera)
            C2W = np.linalg.inv(W2C)
            
            width = camera.image_width
            height = camera.image_height
            
            # 近平面距离
            near = 0.05 * scale
            
            # 近平面四个角点
            near_corners = np.array([
                [(-cx) * near / fx, (-cy) * near / fy, near],
                [(width - cx) * near / fx, (-cy) * near / fy, near],
                [(width - cx) * near / fx, (height - cy) * near / fy, near],
                [(-cx) * near / fx, (height - cy) * near / fy, near]
            ])
            
            # 相机中心
            camera_center = np.array([[0, 0, 0]])
            vertices_cam = np.vstack([camera_center, near_corners])
            
            # 变换到世界坐标系（使用C2W）
            vertices_homo = np.hstack([vertices_cam, np.ones((len(vertices_cam), 1))])
            vertices_world_homo = vertices_homo @ C2W.T
            vertices_world = vertices_world_homo[:, :3]
            
            # 定义四棱锥面
            triangles = np.array([
                [0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 1]
            ])
            
            # 创建mesh
            mesh = o3d.geometry.TriangleMesh()
            mesh.vertices = o3d.utility.Vector3dVector(vertices_world)
            mesh.triangles = o3d.utility.Vector3iVector(triangles)
            mesh.paint_uniform_color(color)
            mesh.compute_vertex_normals()
            
            return mesh
            
        except Exception as e:
            logger.warning(f"Failed to create camera mesh: {e}")
            return None
    
    def _create_frustum_lines(self, camera: Camera, color: Tuple[float, float, float], scene_scale: float) -> Optional[o3d.geometry.LineSet]:
        """创建视锥线框"""
        try:
            # 从官方Camera类构建intrinsic和extrinsic矩阵
            from utils.graphics_utils import fov2focal
            fx = fov2focal(camera.FoVx, camera.image_width)
            fy = fov2focal(camera.FoVy, camera.image_height)
            cx = camera.image_width / 2.0
            cy = camera.image_height / 2.0
            
            intrinsic = np.array([[fx, 0, cx],
                                  [0, fy, cy],
                                  [0, 0, 1]], dtype=np.float32)
            
            # 获取正确的外参（世界->相机）并求相机到世界
            W2C = get_camera_world_to_view_matrix(camera)
            C2W = np.linalg.inv(W2C)
            
            width = camera.image_width
            height = camera.image_height
            
            # 距离设置
            near = 0.05 * scene_scale
            far = 2.5 * scene_scale
            
            # 近平面和远平面角点
            near_corners = np.array([
                [(-cx) * near / fx, (-cy) * near / fy, near],
                [(width - cx) * near / fx, (-cy) * near / fy, near],
                [(width - cx) * near / fx, (height - cy) * near / fy, near],
                [(-cx) * near / fx, (height - cy) * near / fy, near]
            ])
            
            far_corners = np.array([
                [(-cx) * far / fx, (-cy) * far / fy, far],
                [(width - cx) * far / fx, (-cy) * far / fy, far],
                [(width - cx) * far / fx, (height - cy) * far / fy, far],
                [(-cx) * far / fx, (height - cy) * far / fy, far]
            ])
            
            # 相机中心
            camera_center = np.array([[0, 0, 0]])
            vertices_cam = np.vstack([camera_center, near_corners, far_corners])
            
            # 变换到世界坐标系（使用C2W）
            vertices_homo = np.hstack([vertices_cam, np.ones((len(vertices_cam), 1))])
            vertices_world_homo = vertices_homo @ C2W.T
            vertices_world = vertices_world_homo[:, :3]
            
            # 定义连线
            lines = [
                # 从中心到近平面
                [0, 1], [0, 2], [0, 3], [0, 4],
                # 近平面边框
                [1, 2], [2, 3], [3, 4], [4, 1],
                # 远平面边框
                [5, 6], [6, 7], [7, 8], [8, 5],  
                # 连接近远平面
                [1, 5], [2, 6], [3, 7], [4, 8]
            ]
            
            # 创建线集
            line_set = o3d.geometry.LineSet()
            line_set.points = o3d.utility.Vector3dVector(vertices_world)
            line_set.lines = o3d.utility.Vector2iVector(lines)
            
            # 设置颜色
            colors = [color for _ in range(len(lines))]
            line_set.colors = o3d.utility.Vector3dVector(colors)
            
            return line_set
            
        except Exception as e:
            logger.warning(f"Failed to create frustum lines: {e}")
            return None
    
    def _extract_used_cameras(self, training_log: Optional[Dict], current_iteration: int) -> set:
        """提取已使用的相机"""
        used_cameras = set()
        if training_log:
            for iter_data in training_log.get('iterations', []):
                if iter_data.get('iteration', 0) < current_iteration:
                    used_cameras.update(iter_data.get('Si_cameras', []))
        return used_cameras
    
    def _show_popup(self, geometries: List, iteration: int) -> None:
        """显示弹窗"""
        if not geometries:
            logger.warning("No geometries to display")
            return
        
        try:
            vis = o3d.visualization.Visualizer()
            vis.create_window(
                window_name=f"Progressive 3DGS - Iteration {iteration}",
                width=self.config.window_width,
                height=self.config.window_height
            )
            
            # 添加几何体
            for geom in geometries:
                vis.add_geometry(geom)
            
            # 设置渲染选项
            render_option = vis.get_render_option()
            render_option.point_size = self.config.point_size
            render_option.line_width = self.config.line_width
            render_option.background_color = np.array(self.config.background_color)
            
            # 设置视角
            view_control = vis.get_view_control()
            view_control.set_front([0.5, -0.5, -0.5])
            view_control.set_lookat([0, 0, 0])
            view_control.set_up([0, 1, 0])
            view_control.set_zoom(0.8)
            
            vis.run()
            vis.destroy_window()
            
        except Exception as e:
            logger.error(f"Failed to show popup: {e}")
    
    def _save_scene(self, iteration: int, geometries: List, output_dir: str) -> str:
        """保存场景到可视化子目录"""
        
        # 创建迭代目录和可视化子目录
        iter_dir = os.path.join(output_dir, f"iteration_{iteration:03d}")
        vis_dir = os.path.join(iter_dir, "visualization")
        os.makedirs(vis_dir, exist_ok=True)
        
        saved_files = []
        
        # 保存所有几何体
        self._save_geometries(geometries, vis_dir, saved_files)
        
        # 保存重放脚本
        self._save_replay_script(vis_dir, iteration)
        
        logger.info(f"Selected points visualization saved to {vis_dir} with {len(saved_files)} files")
        return vis_dir
    
    def _save_geometries(self, geometries: List, vis_dir: str, saved_files: List) -> None:
        """保存所有几何体"""
        point_clouds = []
        meshes = []
        line_sets = []
        
        # 分类几何体
        for geom in geometries:
            if isinstance(geom, o3d.geometry.PointCloud):
                point_clouds.append(geom)
            elif isinstance(geom, o3d.geometry.TriangleMesh):
                meshes.append(geom)
            elif isinstance(geom, o3d.geometry.LineSet):
                line_sets.append(geom)
        
        # 保存点云
        if point_clouds:
            combined_pcd = self._combine_point_clouds(point_clouds)
            pcd_path = os.path.join(vis_dir, "points.ply")
            o3d.io.write_point_cloud(pcd_path, combined_pcd)
            saved_files.append(("points.ply", len(combined_pcd.points), "点云"))
        
        # 保存相机和坐标系
        if meshes:
            camera_meshes, coord_frames = self._separate_meshes(meshes)
            
            if camera_meshes:
                combined_cameras = self._combine_meshes(camera_meshes)
                cam_path = os.path.join(vis_dir, "cameras.ply")
                o3d.io.write_triangle_mesh(cam_path, combined_cameras)
                saved_files.append(("cameras.ply", len(combined_cameras.vertices), "相机"))
            
            if coord_frames:
                coord_path = os.path.join(vis_dir, "coordinate_frame.ply")
                o3d.io.write_triangle_mesh(coord_path, coord_frames[0])
                saved_files.append(("coordinate_frame.ply", len(coord_frames[0].vertices), "坐标系"))
        
        # 保存视锥线框
        if line_sets:
            combined_lines = self._combine_line_sets(line_sets)
            lines_path = os.path.join(vis_dir, "frustums.ply")
            o3d.io.write_line_set(lines_path, combined_lines)
            saved_files.append(("frustums.ply", len(combined_lines.points), "视锥"))
    
    def _combine_point_clouds(self, point_clouds: List[o3d.geometry.PointCloud]) -> o3d.geometry.PointCloud:
        """合并点云"""
        all_points = []
        all_colors = []
        
        for pcd in point_clouds:
            all_points.append(np.asarray(pcd.points))
            all_colors.append(np.asarray(pcd.colors))
        
        combined = o3d.geometry.PointCloud()
        combined.points = o3d.utility.Vector3dVector(np.vstack(all_points))
        combined.colors = o3d.utility.Vector3dVector(np.vstack(all_colors))
        
        return combined
    
    def _separate_meshes(self, meshes: List[o3d.geometry.TriangleMesh]) -> Tuple[List, List]:
        """分离相机mesh和坐标系mesh"""
        camera_meshes = []
        coord_frames = []
        
        for mesh in meshes:
            vertices = np.asarray(mesh.vertices)
            # 坐标系通常顶点较少且在原点附近
            if len(vertices) <= 20 and np.linalg.norm(vertices.mean(axis=0)) < 1.0:
                coord_frames.append(mesh)
            else:
                camera_meshes.append(mesh)
        
        return camera_meshes, coord_frames
    
    def _combine_meshes(self, meshes: List[o3d.geometry.TriangleMesh]) -> o3d.geometry.TriangleMesh:
        """合并mesh"""
        all_vertices = []
        all_triangles = []
        all_colors = []
        vertex_offset = 0
        
        for mesh in meshes:
            vertices = np.asarray(mesh.vertices)
            triangles = np.asarray(mesh.triangles)
            colors = np.asarray(mesh.vertex_colors)
            
            all_vertices.append(vertices)
            all_triangles.append(triangles + vertex_offset)
            all_colors.append(colors)
            vertex_offset += len(vertices)
        
        combined = o3d.geometry.TriangleMesh()
        combined.vertices = o3d.utility.Vector3dVector(np.vstack(all_vertices))
        combined.triangles = o3d.utility.Vector3iVector(np.vstack(all_triangles))
        combined.vertex_colors = o3d.utility.Vector3dVector(np.vstack(all_colors))
        
        return combined
    
    def _combine_line_sets(self, line_sets: List[o3d.geometry.LineSet]) -> o3d.geometry.LineSet:
        """合并线集"""
        all_points = []
        all_lines = []
        all_colors = []
        point_offset = 0
        
        for line_set in line_sets:
            points = np.asarray(line_set.points)
            lines = np.asarray(line_set.lines)  
            colors = np.asarray(line_set.colors)
            
            all_points.append(points)
            all_lines.append(lines + point_offset)
            all_colors.append(colors)
            point_offset += len(points)
        
        combined = o3d.geometry.LineSet()
        combined.points = o3d.utility.Vector3dVector(np.vstack(all_points))
        combined.lines = o3d.utility.Vector2iVector(np.vstack(all_lines))
        combined.colors = o3d.utility.Vector3dVector(np.vstack(all_colors))
        
        return combined
    
    def _save_replay_script(self, vis_dir: str, iteration: int) -> None:
        """保存重放脚本"""
        script_content = f'''#!/usr/bin/env python3
"""Progressive 3DGS Visualization Replay - Iteration {iteration}"""

import open3d as o3d
import os
import numpy as np

def replay_visualization():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    geometries = []
    
    print(f"=== Progressive 3DGS Visualization - Iteration {iteration} ===")
    print("Camera Color Legend:")
    print("  🔴 Red: Si cameras (main training group)")
    print("  🔵 Blue: Expansion cameras (boundary extension)")
    print("  🟢 Green: Used cameras (from previous iterations)")
    print("  ⚪ Gray: Unused cameras")
    print()
    
    # 加载点云
    pcd_path = os.path.join(current_dir, "points.ply")
    if os.path.exists(pcd_path):
        pcd = o3d.io.read_point_cloud(pcd_path)
        geometries.append(pcd)
        colors = np.asarray(pcd.colors)
        red_count = np.sum(np.all(np.isclose(colors, [1.0, 0.0, 0.0], atol=0.1), axis=1))
        print(f"✓ Point cloud: {{len(pcd.points)}} points ({{red_count}} selected)")
    
    # 加载相机
    cam_path = os.path.join(current_dir, "cameras.ply")
    if os.path.exists(cam_path):
        cameras = o3d.io.read_triangle_mesh(cam_path)
        geometries.append(cameras)
        print(f"✓ Cameras: {{len(cameras.vertices)}} vertices")
        
        # 分析相机颜色分布
        if len(cameras.vertex_colors) > 0:
            colors = np.asarray(cameras.vertex_colors)
            red_cameras = np.sum(np.all(np.isclose(colors, [1.0, 0.0, 0.0], atol=0.1), axis=1))
            blue_cameras = np.sum(np.all(np.isclose(colors, [0.0, 0.5, 1.0], atol=0.1), axis=1))
            green_cameras = np.sum(np.all(np.isclose(colors, [0.0, 0.8, 0.0], atol=0.1), axis=1))
            gray_cameras = np.sum(np.all(np.isclose(colors, [0.6, 0.6, 0.6], atol=0.1), axis=1))

            print(f"  - Si cameras (red): {{red_cameras//20}}")  # 每个相机约20个顶点
            print(f"  - Expansion cameras (blue): {{blue_cameras//20}}")
            print(f"  - Used cameras (green): {{green_cameras//20}}")
            print(f"  - Unused cameras (gray): {{gray_cameras//20}}")
    
    # 加载视锥
    frustum_path = os.path.join(current_dir, "frustums.ply")
    if os.path.exists(frustum_path):
        frustums = o3d.io.read_line_set(frustum_path)
        geometries.append(frustums)
        print(f"✓ Frustums: {{len(frustums.lines)}} lines")
    
    # 加载坐标系
    coord_path = os.path.join(current_dir, "coordinate_frame.ply")
    if os.path.exists(coord_path):
        coord = o3d.io.read_triangle_mesh(coord_path)
        geometries.append(coord)
        print("✓ Coordinate frame loaded")
    
    if not geometries:
        print("No geometry files found!")
        return
    
    print(f"\\nDisplaying {{len(geometries)}} visualization objects...")
    
    # 可视化
    try:
        vis = o3d.visualization.Visualizer()
        vis.create_window(
            window_name="Progressive 3DGS - Iteration {iteration}",
            width=1920,
            height=1080
        )
        
        for geom in geometries:
            vis.add_geometry(geom)
        
        render_option = vis.get_render_option()
        render_option.point_size = 2.0
        render_option.line_width = 2.0
        render_option.background_color = np.array([0.05, 0.05, 0.05])
        
        view_control = vis.get_view_control()
        view_control.set_front([0.5, -0.5, -0.5])
        view_control.set_lookat([0, 0, 0])
        view_control.set_up([0, 1, 0])
        view_control.set_zoom(0.8)
        
        vis.run()
        vis.destroy_window()
        
        print("Visualization completed!")
        
    except Exception as e:
        print(f"Failed to launch viewer: {{e}}")
        # 简单备用
        o3d.visualization.draw_geometries(geometries, window_name="Iteration {iteration}")

if __name__ == "__main__":
    replay_visualization()
'''
        
        script_path = os.path.join(vis_dir, "replay_visualization.py")
        with open(script_path, 'w', encoding='utf-8') as f:
            f.write(script_content)
        
        try:
            os.chmod(script_path, 0o755)
        except:
            pass

# =============================================================================
# 对外接口函数 - 保持向后兼容
# =============================================================================

def gaussian_model_to_points(gaussians) -> List[Point3D]:
    """将高斯模型转换为Point3D列表（仅用于可视化）"""
    if gaussians.get_xyz.shape[0] == 0:
        return []
    
    points = []
    
    # 获取高斯点属性
    xyz_data = gaussians.get_xyz.detach().cpu().numpy()
    opacity_data = gaussians.get_opacity.detach().cpu().numpy().squeeze()
    scaling_data = gaussians.get_scaling.detach().cpu().numpy()
    rotation_data = gaussians.get_rotation.detach().cpu().numpy()
    
    # 获取颜色
    if gaussians.get_features_dc.shape[0] > 0:
        features_dc = gaussians.get_features_dc.detach().cpu().numpy()
        features_dc = features_dc.transpose(0, 2, 1).reshape(features_dc.shape[0], -1)
        
        # DC到RGB转换
        C0 = 0.28209479177387814
        colors_raw = features_dc[:, :3] * C0 + 0.5
        colors = np.clip(colors_raw, 0, 1) * 255
        colors = colors.astype(np.uint8)
    else:
        colors = np.ones((xyz_data.shape[0], 3), dtype=np.uint8) * 128
    
    # 创建Point3D列表
    for i in range(xyz_data.shape[0]):
        points.append(Point3D(
            xyz=xyz_data[i],
            rgb=colors[i],
            opacity=opacity_data[i] if len(opacity_data.shape) > 0 else float(opacity_data),
            scaling=scaling_data[i],
            rotation=rotation_data[i]
        ))
    
    return points

def visualize_iteration_open3d(iteration: int, cameras: list, Si_cameras: list, S0_cameras: list,
                              global_points: list, selected_points: list, selected_indices=None,
                              new_points=None, training_log=None, config=None,
                              expansion_cameras=None):
    """Open3D三维可视化主入口"""
    if not OPEN3D_AVAILABLE:
        logger.warning("Open3D not available, skipping visualization")
        return
    
    # 转换配置
    vis_config = VisualizationConfig()
    if config:
        vis_config.window_width = config.get('window_width', 1920)
        vis_config.window_height = config.get('window_height', 1080)
        vis_config.point_size = config.get('point_size', 2.0)
        vis_config.show_camera_frustums = config.get('show_camera_frustums', True)
        vis_config.show_popup_window = config.get('show_popup_window', True)
        
    # 创建可视化管理器
    manager = VisualizationManager(vis_config)
    
    # 执行可视化
    output_dir = config.get('output_dir', './output/progressive') if config else './output/progressive'
    
    try:
        saved_dir = manager.visualize_iteration(
            iteration=iteration,
            cameras=cameras,
            si_cameras=Si_cameras,
            s0_cameras=S0_cameras,
            global_points=global_points,
            selected_points=selected_points,
            selected_indices=selected_indices,
            new_points=new_points,
            training_log=training_log,
            output_dir=output_dir,
            expansion_cameras=expansion_cameras
        )
        
    except Exception as e:
        logger.error(f"Visualization failed: {e}")
        raise
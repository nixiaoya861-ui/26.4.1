import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from .common import reliable_qos, sensor_qos


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def ros_image_to_bgr(msg: Image) -> Optional[np.ndarray]:
    if msg.height <= 0 or msg.width <= 0:
        return None
    if msg.encoding not in ('bgr8', 'rgb8', 'mono8'):
        return None
    channels = 1 if msg.encoding == 'mono8' else 3
    expected = msg.height * msg.width * channels
    if len(msg.data) < expected:
        return None
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    if channels == 1:
        frame = np.reshape(arr[: msg.height * msg.width], (msg.height, msg.width))
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    frame = np.reshape(arr[:expected], (msg.height, msg.width, channels))
    if msg.encoding == 'rgb8':
        frame = frame[:, :, ::-1]
    return frame.copy()


def bgr_to_ros_image(frame: np.ndarray, stamp, frame_id: str) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(frame.shape[0])
    msg.width = int(frame.shape[1])
    msg.encoding = 'bgr8'
    msg.is_bigendian = False
    msg.step = int(frame.shape[1] * 3)
    msg.data = frame.tobytes()
    return msg


def euler_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


class TraversabilityOverlayNode(Node):
    def __init__(self) -> None:
        super().__init__('traversability_overlay_node')
        self.declare_parameter('image_in', '/camera/color/image_raw')
        self.declare_parameter('image_out', '/camera/color/image_overlay')
        self.declare_parameter('map_in', '/rtabmap/grid_prob_map')
        self.declare_parameter('odom_in', '/odom')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('path_topic', '/planned_path')
        self.declare_parameter('enable_path_overlay', False)
        self.declare_parameter('occupied_thresh', 50)
        self.declare_parameter('local_window_m', 8.0)
        self.declare_parameter('sample_stride_cells', 4)
        self.declare_parameter('marker_radius_px', 3)
        self.declare_parameter('camera_x_m', 0.20)
        self.declare_parameter('camera_y_m', 0.0)
        self.declare_parameter('camera_height_m', 0.35)
        self.declare_parameter('camera_roll_deg', 0.0)
        self.declare_parameter('camera_pitch_deg', 15.0)
        self.declare_parameter('camera_yaw_deg', 0.0)
        self.declare_parameter('fx', 700.0)
        self.declare_parameter('fy', 700.0)
        self.declare_parameter('cx', 640.0)
        self.declare_parameter('cy', 360.0)
        self.declare_parameter('free_bgr', [80, 220, 80])
        self.declare_parameter('path_bgr', [30, 160, 255])
        self.declare_parameter('text_bgr', [255, 255, 255])
        self.declare_parameter('queue_size', 120)

        self.image_in = str(self.get_parameter('image_in').value)
        self.image_out = str(self.get_parameter('image_out').value)
        self.map_in = str(self.get_parameter('map_in').value)
        self.odom_in = str(self.get_parameter('odom_in').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.path_topic = str(self.get_parameter('path_topic').value)
        self.enable_path_overlay = bool(self.get_parameter('enable_path_overlay').value)
        self.occupied_thresh = int(self.get_parameter('occupied_thresh').value)
        self.local_window_m = float(self.get_parameter('local_window_m').value)
        self.sample_stride_cells = max(1, int(self.get_parameter('sample_stride_cells').value))
        self.marker_radius_px = max(1, int(self.get_parameter('marker_radius_px').value))
        self.camera_t = np.array([
            float(self.get_parameter('camera_x_m').value),
            float(self.get_parameter('camera_y_m').value),
            float(self.get_parameter('camera_height_m').value),
        ], dtype=np.float64)
        self.camera_r = euler_matrix(
            math.radians(float(self.get_parameter('camera_roll_deg').value)),
            math.radians(float(self.get_parameter('camera_pitch_deg').value)),
            math.radians(float(self.get_parameter('camera_yaw_deg').value)),
        )
        self.default_intrinsics = (
            float(self.get_parameter('fx').value),
            float(self.get_parameter('fy').value),
            float(self.get_parameter('cx').value),
            float(self.get_parameter('cy').value),
        )
        self.free_color = tuple(int(x) for x in self.get_parameter('free_bgr').value)
        self.path_color = tuple(int(x) for x in self.get_parameter('path_bgr').value)
        self.text_color = tuple(int(x) for x in self.get_parameter('text_bgr').value)
        self.queue_size = max(1, int(self.get_parameter('queue_size').value))

        self.map_msg: Optional[OccupancyGrid] = None
        self.odom_msg: Optional[Odometry] = None
        self.path_msg: Optional[Path] = None
        self.camera_info_msg: Optional[CameraInfo] = None
        self.warned_missing_map = False
        self.warned_missing_odom = False
        self.warned_missing_intrinsics = False
        self.warned_bad_image = False

        self.pub = self.create_publisher(Image, self.image_out, sensor_qos(5))
        self.create_subscription(Image, self.image_in, self.image_cb, sensor_qos(5))
        self.create_subscription(OccupancyGrid, self.map_in, self.map_cb, reliable_qos(20))
        self.create_subscription(Odometry, self.odom_in, self.odom_cb, reliable_qos(50))
        self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_cb, sensor_qos(5))
        self.create_subscription(Path, self.path_topic, self.path_cb, reliable_qos(20))

    def map_cb(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg
        self.warned_missing_map = False

    def odom_cb(self, msg: Odometry) -> None:
        self.odom_msg = msg
        self.warned_missing_odom = False

    def camera_info_cb(self, msg: CameraInfo) -> None:
        self.camera_info_msg = msg
        self.warned_missing_intrinsics = False

    def path_cb(self, msg: Path) -> None:
        self.path_msg = msg

    def intrinsics(self, width: int, height: int) -> Tuple[float, float, float, float]:
        if self.camera_info_msg is not None and len(self.camera_info_msg.k) >= 9:
            return (
                float(self.camera_info_msg.k[0]),
                float(self.camera_info_msg.k[4]),
                float(self.camera_info_msg.k[2]),
                float(self.camera_info_msg.k[5]),
            )
        fx, fy, cx, cy = self.default_intrinsics
        if cx <= 0.0:
            cx = width * 0.5
        if cy <= 0.0:
            cy = height * 0.5
        if not self.warned_missing_intrinsics:
            self.get_logger().warn('CameraInfo not received yet, using intrinsic parameters from node params.')
            self.warned_missing_intrinsics = True
        return fx, fy, cx, cy

    def world_to_grid(self, msg: OccupancyGrid, x: float, y: float) -> Optional[Tuple[int, int]]:
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        gx = int(math.floor((x - ox) / res))
        gy = int(math.floor((y - oy) / res))
        if gx < 0 or gy < 0 or gx >= int(msg.info.width) or gy >= int(msg.info.height):
            return None
        return gx, gy

    def grid_center_world(self, msg: OccupancyGrid, gx: int, gy: int) -> Tuple[float, float]:
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        return ox + (gx + 0.5) * res, oy + (gy + 0.5) * res

    def project_ground_point(
        self,
        world_xy: Tuple[float, float],
        robot_xy: Tuple[float, float],
        robot_yaw: float,
        intrinsics: Tuple[float, float, float, float],
        image_shape: Tuple[int, int, int],
    ) -> Optional[Tuple[int, int]]:
        fx, fy, cx, cy = intrinsics
        dx = world_xy[0] - robot_xy[0]
        dy = world_xy[1] - robot_xy[1]
        cos_yaw = math.cos(robot_yaw)
        sin_yaw = math.sin(robot_yaw)
        point_base = np.array([
            cos_yaw * dx + sin_yaw * dy,
            -sin_yaw * dx + cos_yaw * dy,
            0.0,
        ], dtype=np.float64)
        point_camera_body = self.camera_r.T @ (point_base - self.camera_t)
        x_opt = -point_camera_body[1]
        y_opt = -point_camera_body[2]
        z_opt = point_camera_body[0]
        if z_opt <= 1e-3:
            return None
        u = int(round(fx * (x_opt / z_opt) + cx))
        v = int(round(fy * (y_opt / z_opt) + cy))
        if u < 0 or v < 0 or u >= image_shape[1] or v >= image_shape[0]:
            return None
        return u, v

    def draw_free_cells(self, frame: np.ndarray, intrinsics: Tuple[float, float, float, float]) -> int:
        assert self.map_msg is not None
        assert self.odom_msg is not None
        robot_x = float(self.odom_msg.pose.pose.position.x)
        robot_y = float(self.odom_msg.pose.pose.position.y)
        q = self.odom_msg.pose.pose.orientation
        robot_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        center = self.world_to_grid(self.map_msg, robot_x, robot_y)
        if center is None:
            return 0
        radius_cells = max(1, int(round((self.local_window_m * 0.5) / max(self.map_msg.info.resolution, 1e-6))))
        width = int(self.map_msg.info.width)
        height = int(self.map_msg.info.height)
        overlay = frame.copy()
        count = 0
        for gy in range(max(0, center[1] - radius_cells), min(height, center[1] + radius_cells + 1), self.sample_stride_cells):
            for gx in range(max(0, center[0] - radius_cells), min(width, center[0] + radius_cells + 1), self.sample_stride_cells):
                idx = gy * width + gx
                occ = int(self.map_msg.data[idx])
                if occ < 0 or occ >= self.occupied_thresh:
                    continue
                wx, wy = self.grid_center_world(self.map_msg, gx, gy)
                uv = self.project_ground_point((wx, wy), (robot_x, robot_y), robot_yaw, intrinsics, frame.shape)
                if uv is None:
                    continue
                cv2.circle(overlay, uv, self.marker_radius_px, self.free_color, -1, lineType=cv2.LINE_AA)
                count += 1
        cv2.addWeighted(overlay, 0.45, frame, 0.55, 0.0, dst=frame)
        return count

    def draw_path(self, frame: np.ndarray, intrinsics: Tuple[float, float, float, float]) -> None:
        if not self.enable_path_overlay or self.path_msg is None or self.odom_msg is None:
            return
        robot_x = float(self.odom_msg.pose.pose.position.x)
        robot_y = float(self.odom_msg.pose.pose.position.y)
        q = self.odom_msg.pose.pose.orientation
        robot_yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        projected: List[Tuple[int, int]] = []
        for pose in self.path_msg.poses:
            uv = self.project_ground_point(
                (float(pose.pose.position.x), float(pose.pose.position.y)),
                (robot_x, robot_y),
                robot_yaw,
                intrinsics,
                frame.shape,
            )
            if uv is not None:
                projected.append(uv)
        for i in range(1, len(projected)):
            cv2.line(frame, projected[i - 1], projected[i], self.path_color, 2, cv2.LINE_AA)

    def image_cb(self, msg: Image) -> None:
        frame = ros_image_to_bgr(msg)
        if frame is None:
            if not self.warned_bad_image:
                self.get_logger().warn(f'Unsupported or malformed image on {self.image_in}; expected bgr8/rgb8/mono8.')
                self.warned_bad_image = True
            return
        if self.map_msg is None:
            if not self.warned_missing_map:
                self.get_logger().warn(f'Waiting for map on {self.map_in}.')
                self.warned_missing_map = True
            self.pub.publish(bgr_to_ros_image(frame, msg.header.stamp, msg.header.frame_id))
            return
        if self.odom_msg is None:
            if not self.warned_missing_odom:
                self.get_logger().warn(f'Waiting for odom on {self.odom_in}.')
                self.warned_missing_odom = True
            self.pub.publish(bgr_to_ros_image(frame, msg.header.stamp, msg.header.frame_id))
            return

        intrinsics = self.intrinsics(frame.shape[1], frame.shape[0])
        free_count = self.draw_free_cells(frame, intrinsics)
        self.draw_path(frame, intrinsics)
        cv2.putText(frame, f'Free-grid overlay: {free_count} cells', (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.text_color, 2, cv2.LINE_AA)
        if self.enable_path_overlay:
            cv2.putText(frame, f'Path topic: {self.path_topic}', (18, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, self.text_color, 2, cv2.LINE_AA)
        self.pub.publish(bgr_to_ros_image(frame, msg.header.stamp, msg.header.frame_id))


def main() -> None:
    rclpy.init()
    node = TraversabilityOverlayNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

import json
import math
from collections import deque
from datetime import datetime
from pathlib import Path as FilePath
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from rclpy.node import Node
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import String

from .common import append_csv_row, ensure_dir, reliable_qos, save_json, sensor_qos


class MetricsLoggerNode(Node):
    def __init__(self):
        super().__init__('metrics_logger_node')
        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('map_topic', '/rtabmap/grid_prob_map')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('path_topic', '/a_star_path')
        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('image_timeout_sec', 0.5)
        self.declare_parameter('out_dir', str(FilePath.home() / 'runs' / 'go2_research' / ts))
        self.declare_parameter('episode_timeout_sec', 120.0)
        self.declare_parameter('goal_tolerance_m', 0.2)
        self.declare_parameter('robot_radius_m', 0.25)
        self.declare_parameter('collision_occ_threshold', 50)
        self.declare_parameter('log_hz', 10.0)
        self.declare_parameter('stop_speed_eps', 0.02)
        self.declare_parameter('delay_ms', 0.0)
        self.declare_parameter('jitter_ms', 0.0)
        self.declare_parameter('drop_rate', 0.0)
        self.declare_parameter('fn_rate', 0.0)
        self.declare_parameter('fp_rate', 0.0)
        self.declare_parameter('seed', 0)
        self.declare_parameter('enable_delay', False)
        self.declare_parameter('enable_corruptor', False)
        self.declare_parameter('goals_mode', 'random')
        self.declare_parameter('goals_file', '')
        self.declare_parameter('benchmark_name', '')
        self.declare_parameter('video_path', '/home/xiaoya/scenario.mp4')
        self.declare_parameter('video_fps', 30.0)
        self.declare_parameter('video_loop', True)
        self.declare_parameter('augment_enable', False)
        self.declare_parameter('augment_method', 'classic')
        self.declare_parameter('augment_gamma', 1.0)
        self.declare_parameter('augment_exposure', 1.0)
        self.declare_parameter('augment_clahe', False)
        self.declare_parameter('zero_dce_weights', '')
        self.declare_parameter('zero_dce_device', 'auto')
        self.declare_parameter('zero_dce_scale_factor', 12)
        self.declare_parameter('zero_dce_blend_alpha', 1.0)
        self.declare_parameter('zero_dce_fallback_to_classic', True)
        self.declare_parameter('vision_min_quality', 0.2)
        self.declare_parameter('vision_speed_sensitivity', 0.8)
        self.declare_parameter('vision_yaw_sensitivity', 0.6)
        self.declare_parameter('vision_stop_threshold', 0.12)

        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.map_topic = str(self.get_parameter('map_topic').value)
        self.goal_topic = str(self.get_parameter('goal_topic').value)
        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.path_topic = str(self.get_parameter('path_topic').value)
        self.image_topic = str(self.get_parameter('image_topic').value)
        self.image_timeout_sec = float(self.get_parameter('image_timeout_sec').value)
        self.out_dir = ensure_dir(str(self.get_parameter('out_dir').value))
        self.timeout = float(self.get_parameter('episode_timeout_sec').value)
        self.goal_tolerance = float(self.get_parameter('goal_tolerance_m').value)
        self.robot_radius = float(self.get_parameter('robot_radius_m').value)
        self.collision_threshold = int(self.get_parameter('collision_occ_threshold').value)
        self.log_hz = float(self.get_parameter('log_hz').value)
        self.stop_speed_eps = float(self.get_parameter('stop_speed_eps').value)

        self.metrics_csv = str(FilePath(self.out_dir) / 'metrics.csv')
        self.events_pub = self.create_publisher(String, '/episode_event', 10)

        config_names = [
            'odom_topic', 'map_topic', 'goal_topic', 'cmd_vel_topic', 'path_topic', 'image_topic',
            'out_dir', 'episode_timeout_sec', 'goal_tolerance_m', 'robot_radius_m',
            'collision_occ_threshold', 'log_hz', 'stop_speed_eps', 'delay_ms',
            'jitter_ms', 'drop_rate', 'fn_rate', 'fp_rate', 'seed',
            'enable_delay', 'enable_corruptor', 'goals_mode', 'goals_file', 'benchmark_name',
            'video_path', 'video_fps', 'video_loop', 'augment_enable', 'augment_method',
            'augment_gamma', 'augment_exposure', 'augment_clahe', 'zero_dce_weights',
            'zero_dce_device', 'zero_dce_scale_factor', 'zero_dce_blend_alpha',
            'zero_dce_fallback_to_classic', 'image_timeout_sec', 'vision_min_quality',
            'vision_speed_sensitivity', 'vision_yaw_sensitivity', 'vision_stop_threshold'
        ]
        config = {name: self.get_parameter(name).value for name in config_names}
        save_json(str(FilePath(self.out_dir) / 'config.json'), config)

        self.map_msg: Optional[OccupancyGrid] = None
        self.map_data: List[int] = []
        self.occupied_rectangles: List[Tuple[float, float, float, float]] = []
        self.goal_msg: Optional[PoseStamped] = None
        self.last_odom: Optional[Odometry] = None
        self.last_path: Optional[NavPath] = None
        self.last_image_time: Optional[Time] = None
        self.last_image_brightness = 0.0
        self.last_image_contrast = 0.0
        self.last_vision_quality = 0.0

        self.episode_index = 0
        self.episode_active = False
        self.episode_start_time = None
        self.path_length_m = 0.0
        self.min_clearance_m = float('inf')
        self.collision = False
        self.stop_count = 0
        self.was_stopped = True
        self.speed_samples: List[float] = []
        self.traj_rows: List[Tuple[float, float, float, float, float, float, float, float]] = []
        self.cmd_window: Deque[Tuple[float, float]] = deque(maxlen=5)
        self.image_brightness_samples: List[float] = []
        self.image_contrast_samples: List[float] = []
        self.vision_quality_samples: List[float] = []
        self.image_age_samples: List[float] = []

        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, reliable_qos(20))
        self.create_subscription(OccupancyGrid, self.map_topic, self.map_cb, reliable_qos(5))
        self.create_subscription(PoseStamped, self.goal_topic, self.goal_cb, reliable_qos(10))
        self.create_subscription(Twist, self.cmd_vel_topic, self.cmd_cb, reliable_qos(20))
        self.create_subscription(NavPath, self.path_topic, self.path_cb, reliable_qos(5))
        self.create_subscription(Image, self.image_topic, self.image_cb, sensor_qos(5))
        self.timer = self.create_timer(1.0 / max(self.log_hz, 1.0), self.tick)

    def path_cb(self, msg: NavPath) -> None:
        self.last_path = msg

    def map_cb(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg
        self.map_data = self.normalize_map_data(msg)
        self.occupied_rectangles = self.build_occupied_rectangles(msg)

    def goal_cb(self, msg: PoseStamped) -> None:
        self.goal_msg = msg
        self.start_episode()

    def image_cb(self, msg: Image) -> None:
        frame = self._image_to_bgr(msg)
        if frame is None:
            return
        gray = np.dot(frame[..., :3], [0.114, 0.587, 0.299]).astype(np.float32)
        brightness = float(np.mean(gray) / 255.0)
        contrast = float(min(np.std(gray) / 64.0, 1.0))
        brightness_score = max(0.0, 1.0 - min(abs(brightness - 0.5) / 0.5, 1.0))
        quality = min(1.0, max(0.0, 0.65 * brightness_score + 0.35 * contrast))
        self.last_image_time = self._msg_time_or_now(msg)
        self.last_image_brightness = brightness
        self.last_image_contrast = contrast
        self.last_vision_quality = quality

    def _msg_time_or_now(self, msg: Image) -> Time:
        stamp = msg.header.stamp
        if int(stamp.sec) != 0 or int(stamp.nanosec) != 0:
            return Time.from_msg(stamp, clock_type=self.get_clock().clock_type)
        return self.get_clock().now()

    def _image_to_bgr(self, msg: Image):
        if msg.height == 0 or msg.width == 0:
            return None
        channels = 3 if msg.encoding in ('bgr8', 'rgb8') else 1 if msg.encoding == 'mono8' else None
        if channels is None:
            return None
        expected = msg.height * msg.width * channels
        if len(msg.data) < expected:
            return None
        arr = np.frombuffer(msg.data, dtype=np.uint8)
        if channels == 1:
            frame = np.reshape(arr[: msg.height * msg.width], (msg.height, msg.width))
            return np.stack([frame, frame, frame], axis=-1)
        frame = np.reshape(arr[:expected], (msg.height, msg.width, channels))
        if msg.encoding == 'rgb8':
            frame = frame[:, :, ::-1]
        return frame

    def cmd_cb(self, msg: Twist) -> None:
        speed = math.hypot(msg.linear.x, msg.linear.y)
        yaw = abs(msg.angular.z)
        is_stopped = speed < self.stop_speed_eps and yaw < self.stop_speed_eps
        if self.episode_active and is_stopped and not self.was_stopped:
            self.stop_count += 1
        self.was_stopped = is_stopped
        self.cmd_window.append((speed, yaw))

    def odom_cb(self, msg: Odometry) -> None:
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)

        if self.episode_active and self.last_odom is not None:
            lx = float(self.last_odom.pose.pose.position.x)
            ly = float(self.last_odom.pose.pose.position.y)
            self.path_length_m += math.hypot(x - lx, y - ly)
        if self.episode_active:
            self.sample_environment(x, y)
            self.sample_vision()
            self.traj_rows.append((
                self.elapsed_time(), x, y, self.instant_speed(msg), self.min_clearance_m,
                self.last_image_brightness, self.last_image_contrast, self.last_vision_quality,
            ))
            self.speed_samples.append(self.instant_speed(msg))

        self.last_odom = msg

    def sample_vision(self) -> None:
        self.image_brightness_samples.append(self.last_image_brightness)
        self.image_contrast_samples.append(self.last_image_contrast)
        self.vision_quality_samples.append(self.last_vision_quality)
        if self.last_image_time is None:
            self.image_age_samples.append(self.image_timeout_sec)
            return
        age = max(0.0, (self.get_clock().now() - self.last_image_time).nanoseconds / 1e9)
        self.image_age_samples.append(age)

    def sample_environment(self, x: float, y: float) -> None:
        if self.map_msg is None or not self.occupied_rectangles:
            return
        obstacle_distance = self.distance_to_nearest_obstacle(x, y)
        clearance = max(0.0, obstacle_distance - self.robot_radius)
        self.min_clearance_m = min(self.min_clearance_m, clearance)
        if obstacle_distance <= self.robot_radius:
            self.collision = True

    def start_episode(self) -> None:
        if self.goal_msg is None:
            return
        if self.episode_active:
            self.finish_episode(success=False, timeout=True)
        self.episode_active = True
        self.episode_index += 1
        self.episode_start_time = self.get_clock().now()
        self.path_length_m = 0.0
        self.min_clearance_m = float('inf')
        self.collision = False
        self.stop_count = 0
        self.was_stopped = True
        self.speed_samples = []
        self.traj_rows = []
        self.image_brightness_samples = []
        self.image_contrast_samples = []
        self.vision_quality_samples = []
        self.image_age_samples = []
        self.publish_event({'state': 'started', 'episode': self.episode_index})

    def tick(self) -> None:
        if not self.episode_active or self.goal_msg is None or self.last_odom is None:
            return
        x = float(self.last_odom.pose.pose.position.x)
        y = float(self.last_odom.pose.pose.position.y)
        gx = float(self.goal_msg.pose.position.x)
        gy = float(self.goal_msg.pose.position.y)
        distance = math.hypot(gx - x, gy - y)
        if distance <= self.goal_tolerance:
            self.finish_episode(success=True, timeout=False)
            return
        if self.collision:
            self.finish_episode(success=False, timeout=False)
            return
        if self.elapsed_time() >= self.timeout:
            self.finish_episode(success=False, timeout=True)

    def elapsed_time(self) -> float:
        if self.episode_start_time is None:
            return 0.0
        return (self.get_clock().now() - self.episode_start_time).nanoseconds / 1e9

    def finish_episode(self, success: bool, timeout: bool) -> None:
        if not self.episode_active:
            return
        time_to_goal = self.elapsed_time()
        avg_speed = sum(self.speed_samples) / len(self.speed_samples) if self.speed_samples else 0.0
        min_clearance = self.min_clearance_m if math.isfinite(self.min_clearance_m) else -1.0
        avg_brightness = sum(self.image_brightness_samples) / len(self.image_brightness_samples) if self.image_brightness_samples else 0.0
        avg_contrast = sum(self.image_contrast_samples) / len(self.image_contrast_samples) if self.image_contrast_samples else 0.0
        avg_quality = sum(self.vision_quality_samples) / len(self.vision_quality_samples) if self.vision_quality_samples else 0.0
        avg_image_age = sum(self.image_age_samples) / len(self.image_age_samples) if self.image_age_samples else self.image_timeout_sec
        row = {
            'episode': self.episode_index,
            'success': int(success),
            'collision': int(self.collision),
            'timeout': int(timeout),
            'time_to_goal_sec': f'{time_to_goal:.3f}',
            'path_length_m': f'{self.path_length_m:.3f}',
            'min_clearance_m': f'{min_clearance:.3f}',
            'avg_speed_mps': f'{avg_speed:.3f}',
            'stop_count': self.stop_count,
            'avg_image_brightness': f'{avg_brightness:.3f}',
            'avg_image_contrast': f'{avg_contrast:.3f}',
            'avg_vision_quality': f'{avg_quality:.3f}',
            'avg_image_age_sec': f'{avg_image_age:.3f}',
            'delay_ms': self.get_parameter('delay_ms').value,
            'jitter_ms': self.get_parameter('jitter_ms').value,
            'drop_rate': self.get_parameter('drop_rate').value,
            'fn_rate': self.get_parameter('fn_rate').value,
            'fp_rate': self.get_parameter('fp_rate').value,
            'seed': self.get_parameter('seed').value,
        }
        append_csv_row(self.metrics_csv, row.keys(), row)
        self.write_traj_csv()
        self.publish_event({
            'state': 'completed',
            'episode': self.episode_index,
            'success': int(success),
            'collision': int(self.collision),
            'timeout': int(timeout),
        })
        self.episode_active = False

    def write_traj_csv(self) -> None:
        traj_path = FilePath(self.out_dir) / f'traj_episode_{self.episode_index}.csv'
        with open(traj_path, 'w', encoding='utf-8') as f:
            f.write('t_sec,x,y,speed_mps,min_clearance_m,image_brightness,image_contrast,vision_quality\n')
            for row in self.traj_rows:
                f.write(','.join(f'{value:.4f}' for value in row) + '\n')

    def publish_event(self, payload: Dict) -> None:
        msg = String()
        msg.data = json.dumps(payload, separators=(',', ':'))
        self.events_pub.publish(msg)

    def instant_speed(self, msg: Odometry) -> float:
        return math.hypot(msg.twist.twist.linear.x, msg.twist.twist.linear.y)

    def normalize_map_data(self, msg: OccupancyGrid) -> List[int]:
        expected = msg.info.width * msg.info.height
        data = list(msg.data[:expected])
        if len(data) < expected:
            data.extend([-1] * (expected - len(data)))
        return data

    def build_occupied_rectangles(self, msg: OccupancyGrid) -> List[Tuple[float, float, float, float]]:
        rectangles: List[Tuple[float, float, float, float]] = []
        res = float(msg.info.resolution)
        ox = float(msg.info.origin.position.x)
        oy = float(msg.info.origin.position.y)
        width = int(msg.info.width)
        for idx, value in enumerate(self.map_data):
            if value < self.collision_threshold:
                continue
            gx = idx % width
            gy = idx // width
            xmin = ox + gx * res
            xmax = xmin + res
            ymin = oy + gy * res
            ymax = ymin + res
            rectangles.append((xmin, xmax, ymin, ymax))
        return rectangles

    def distance_to_nearest_obstacle(self, x: float, y: float) -> float:
        if not self.occupied_rectangles:
            return float('inf')
        best_sq = float('inf')
        for xmin, xmax, ymin, ymax in self.occupied_rectangles:
            dx = 0.0
            if x < xmin:
                dx = xmin - x
            elif x > xmax:
                dx = x - xmax
            dy = 0.0
            if y < ymin:
                dy = ymin - y
            elif y > ymax:
                dy = y - ymax
            dist_sq = dx * dx + dy * dy
            if dist_sq < best_sq:
                best_sq = dist_sq
        return math.sqrt(best_sq)


def main() -> None:
    rclpy.init()
    node = MetricsLoggerNode()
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

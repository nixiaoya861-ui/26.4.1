import atexit
import json
import math
import os
import select
import signal
import sys
import termios
import time
from textwrap import dedent
from typing import List, Optional, Tuple

import numpy as np
import rclpy
from geometry_msgs.msg import Point, PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from rclpy.time import Time
from sensor_msgs.msg import Image
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker

from .a_star import AStarOnOccGrid


def log_block(logger, text: str):
    for line in dedent(text).strip("\n").splitlines():
        logger.info(line)


def quat_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def make_qos(
    depth: int,
    *,
    reliable: bool,
    transient_local: bool = False,
    lifespan_sec: Optional[float] = None,
) -> QoSProfile:
    qos = QoSProfile(depth=max(1, int(depth)))
    qos.history = HistoryPolicy.KEEP_LAST
    qos.reliability = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
    qos.durability = DurabilityPolicy.TRANSIENT_LOCAL if transient_local else DurabilityPolicy.VOLATILE
    if lifespan_sec is not None and lifespan_sec > 0.0:
        qos.lifespan = Duration(seconds=float(lifespan_sec))
    return qos


def reliable_qos(
    depth: int = 10,
    *,
    transient_local: bool = False,
    lifespan_sec: Optional[float] = None,
) -> QoSProfile:
    return make_qos(
        depth,
        reliable=True,
        transient_local=transient_local,
        lifespan_sec=lifespan_sec,
    )


def sensor_qos(depth: int = 5, *, lifespan_sec: Optional[float] = None) -> QoSProfile:
    return make_qos(depth, reliable=False, lifespan_sec=lifespan_sec)


class TTYGuard:
    def __init__(self):
        self.fd = None
        self.old = None
        self.enabled = False

    def enable(self) -> bool:
        if not sys.stdin.isatty():
            return False
        self.fd = sys.stdin.fileno()
        self.old = termios.tcgetattr(self.fd)
        new = termios.tcgetattr(self.fd)
        new[0] &= ~(termios.BRKINT | termios.ICRNL | termios.INPCK | termios.ISTRIP | termios.IXON)
        new[3] &= ~(termios.ECHO | termios.ICANON | termios.IEXTEN)
        new[6][termios.VMIN] = 0
        new[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSADRAIN, new)
        self.enabled = True
        return True

    def restore(self):
        if self.enabled and self.fd is not None and self.old is not None:
            termios.tcsetattr(self.fd, termios.TCSADRAIN, self.old)
            self.enabled = False


def read_key_nonblocking(timeout_sec: float = 0.02) -> Optional[str]:
    if not sys.stdin.isatty():
        return None
    fd = sys.stdin.fileno()
    r, _, _ = select.select([fd], [], [], timeout_sec)
    if not r:
        return None

    ch1 = os.read(fd, 1).decode(errors='ignore')
    if not ch1:
        return None
    if ch1 != '\x1b':
        return ch1

    r, _, _ = select.select([fd], [], [], 0.03)
    if not r:
        return ch1
    ch2 = os.read(fd, 1).decode(errors='ignore')

    r, _, _ = select.select([fd], [], [], 0.03)
    if not r:
        return ch1 + ch2
    ch3 = os.read(fd, 1).decode(errors='ignore')

    if ch2 == '[' and ch3 in 'ABCD':
        return f'\x1b[{ch3}'
    if ch2 == 'O' and ch3 in 'ABCD':
        return f'\x1b[{ch3}'
    return ch1 + ch2 + ch3


class AStarNode(Node):
    def __init__(self):
        super().__init__('a_star_node')

        self.declare_parameter('map_topic', '/rtabmap/grid_prob_map')
        self.declare_parameter('odom_topic', '/utlidar/robot_odom')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('replan_period', 0.5)
        self.declare_parameter('occ_threshold', 50)
        self.declare_parameter('inflation_radius', 0.3)
        self.declare_parameter('allow_unknown', True)
        self.declare_parameter('enable_simplify', False)
        self.declare_parameter('control_mode', 'unitree')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('keyboard_enabled', True)
        self.declare_parameter('keyboard_period', 0.05)
        self.declare_parameter('start_mode', 'manual')
        self.declare_parameter('manual_hold_timeout', 0.1)
        self.declare_parameter('manual_speed', 0.4)
        self.declare_parameter('manual_side', 0.3)
        self.declare_parameter('manual_turn', 0.8)
        self.declare_parameter('rgb_topic', '/camera/color/image_raw')
        self.declare_parameter('image_timeout_sec', 0.5)
        self.declare_parameter('odom_timeout_sec', 0.5)
        self.declare_parameter('odom_slowdown_timeout_sec', 0.0)
        self.declare_parameter('vision_min_quality', 0.2)
        self.declare_parameter('vision_speed_sensitivity', 0.8)
        self.declare_parameter('vision_yaw_sensitivity', 0.6)
        self.declare_parameter('vision_stop_threshold', 0.12)
        self.declare_parameter('tracking_lookahead_m', 0.35)

        self.map_topic = self.get_parameter('map_topic').value
        self.odom_topic = self.get_parameter('odom_topic').value
        self.goal_topic = self.get_parameter('goal_topic').value
        self.period = float(self.get_parameter('replan_period').value)
        self.control_mode = str(self.get_parameter('control_mode').value).lower()
        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.kb_enabled = bool(self.get_parameter('keyboard_enabled').value)
        self.kb_period = float(self.get_parameter('keyboard_period').value)
        self.manual_speed = float(self.get_parameter('manual_speed').value)
        self.manual_side = float(self.get_parameter('manual_side').value)
        self.manual_turn = float(self.get_parameter('manual_turn').value)
        self.manual_hold_timeout = float(self.get_parameter('manual_hold_timeout').value)
        self.manual_mode = (str(self.get_parameter('start_mode').value).lower() == 'manual')
        self.rgb_topic = str(self.get_parameter('rgb_topic').value)
        self.image_timeout_sec = float(self.get_parameter('image_timeout_sec').value)
        self.odom_timeout_sec = float(self.get_parameter('odom_timeout_sec').value)
        self.odom_slowdown_timeout_sec = float(self.get_parameter('odom_slowdown_timeout_sec').value)
        if self.odom_timeout_sec <= 0.0:
            self.odom_timeout_sec = 0.5
        if self.odom_slowdown_timeout_sec <= 0.0 or self.odom_slowdown_timeout_sec >= self.odom_timeout_sec:
            self.odom_slowdown_timeout_sec = max(0.05, min(self.odom_timeout_sec * 0.5, self.odom_timeout_sec - 0.05))
        self.vision_min_quality = float(self.get_parameter('vision_min_quality').value)
        self.vision_speed_sensitivity = float(self.get_parameter('vision_speed_sensitivity').value)
        self.vision_yaw_sensitivity = float(self.get_parameter('vision_yaw_sensitivity').value)
        self.vision_stop_threshold = float(self.get_parameter('vision_stop_threshold').value)
        self.tracking_lookahead_m = max(0.05, float(self.get_parameter('tracking_lookahead_m').value))

        self.planner = AStarOnOccGrid(
            occ_threshold=int(self.get_parameter('occ_threshold').value),
            inflation_radius_m=float(self.get_parameter('inflation_radius').value),
            allow_unknown=bool(self.get_parameter('allow_unknown').value),
            enable_simplify=bool(self.get_parameter('enable_simplify').value),
        )

        self.create_subscription(OccupancyGrid, self.map_topic, self.map_cb, reliable_qos(5))
        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, reliable_qos(10))
        self.create_subscription(PoseStamped, self.goal_topic, self.goal_cb, reliable_qos(10))
        self.create_subscription(Image, self.rgb_topic, self.image_cb, sensor_qos(5))

        self.twist_pub = None
        self.control_publisher = None
        self.RequestMsg = None
        if self.control_mode == 'unitree':
            try:
                from unitree_api.msg import Request
            except ImportError as exc:
                raise RuntimeError(
                    'control_mode=unitree requires unitree_api. Build/source the message package first, or run with control_mode:=twist.'
                ) from exc
            self.RequestMsg = Request
            self.control_publisher = self.create_publisher(self.RequestMsg, '/api/sport/request', reliable_qos(10))
            self.get_logger().info('control_mode=unitree -> publish /api/sport/request')
        elif self.control_mode == 'twist':
            self.twist_pub = self.create_publisher(Twist, self.cmd_vel_topic, reliable_qos(10))
            self.get_logger().info(f'control_mode=twist -> publish {self.cmd_vel_topic}')
        else:
            raise RuntimeError(f'Unknown control_mode: {self.control_mode}')

        self.pub_path = self.create_publisher(Path, '/a_star_path', reliable_qos(10))
        self.pub_mkr_path = self.create_publisher(Marker, '/a_star_markers/path', reliable_qos(1))
        self.pub_mkr_start = self.create_publisher(Marker, '/a_star_markers/start', reliable_qos(1))
        self.pub_mkr_goal = self.create_publisher(Marker, '/a_star_markers/goal', reliable_qos(1))

        self.map: Optional[OccupancyGrid] = None
        self.odom: Optional[Odometry] = None
        self.goal: Optional[PoseStamped] = None
        self.goal_reached_logged = False
        self.short_path_fallback_logged = False
        self.last_image_time: Optional[Time] = None
        self.last_odom_time: Optional[Time] = None
        self.last_image_brightness = 0.0
        self.last_image_contrast = 0.0
        self.last_vision_quality = 0.0
        self.image_logged_once = False
        self.image_encoding_warned = False
        self.image_missing_warned = False
        self.image_stale_warned = False
        self.odom_missing_warned = False
        self.odom_slow_warned = False
        self.odom_stale_warned = False
        self.shutting_down = False

        self.kb_cmd = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        self.kb_last_time = 0.0

        self.tty = TTYGuard()
        kb_ok = False
        if self.kb_enabled:
            kb_ok = self.tty.enable()
            atexit.register(self.tty.restore)
        self.get_logger().info(f'STDIN is TTY: {sys.stdin.isatty()}, keyboard_raw_enabled: {kb_ok}')

        self.timer = self.create_timer(self.period, self.timer_cb)
        if self.kb_enabled and kb_ok:
            self.kb_timer = self.create_timer(self.kb_period, self.keyboard_tick)
            self._print_keyboard_help()
        else:
            self.kb_timer = None
            if self.kb_enabled and not kb_ok:
                self.get_logger().warn('键盘读取已启用但未获得 TTY raw 模式。')

        log_block(self.get_logger(), f'''
        A* node started.
        map: {self.map_topic}
        odom: {self.odom_topic}
        goal: {self.goal_topic}
        rgb: {self.rgb_topic}
        period: {self.period}s
        control_mode: {self.control_mode}
        mode: {'manual' if self.manual_mode else 'auto'}
        image_timeout_sec: {self.image_timeout_sec:.2f}
        odom_timeout_sec: {self.odom_timeout_sec:.2f} (slowdown after {self.odom_slowdown_timeout_sec:.2f}s)
        ''')

    def map_cb(self, msg: OccupancyGrid):
        self.map = msg

    def odom_cb(self, msg: Odometry):
        self.odom = msg
        self.last_odom_time = self._msg_time_or_now(msg)
        self.odom_missing_warned = False
        self.odom_slow_warned = False
        self.odom_stale_warned = False

    def goal_cb(self, msg: PoseStamped):
        self.goal = msg
        self.goal_reached_logged = False
        self.short_path_fallback_logged = False

    def image_cb(self, msg: Image):
        frame = self._image_to_bgr(msg)
        if frame is None:
            return
        gray = np.dot(frame[..., :3], [0.114, 0.587, 0.299]).astype(np.float32)
        brightness = float(np.mean(gray) / 255.0)
        contrast_score = float(min(np.std(gray) / 64.0, 1.0))
        brightness_score = max(0.0, 1.0 - min(abs(brightness - 0.5) / 0.5, 1.0))
        quality = max(self.vision_min_quality, 0.65 * brightness_score + 0.35 * contrast_score)

        self.last_image_time = self._msg_time_or_now(msg)
        self.last_image_brightness = brightness
        self.last_image_contrast = contrast_score
        self.last_vision_quality = min(1.0, quality)
        if not self.image_logged_once:
            self.get_logger().info(
                f'Received first image on {self.rgb_topic}: brightness={brightness:.3f}, contrast={contrast_score:.3f}, quality={self.last_vision_quality:.3f}'
            )
            self.image_logged_once = True
        self.image_missing_warned = False
        self.image_stale_warned = False

    def _image_to_bgr(self, msg: Image):
        if msg.height == 0 or msg.width == 0:
            return None
        channels = 3 if msg.encoding in ('bgr8', 'rgb8') else 1 if msg.encoding == 'mono8' else None
        if channels is None:
            if not self.image_encoding_warned:
                self.get_logger().warn(f'Unsupported image encoding {msg.encoding}; expected bgr8/rgb8/mono8.')
                self.image_encoding_warned = True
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

    def keyboard_tick(self):
        for _ in range(4):
            k = read_key_nonblocking(0.005)
            if k is None:
                break
            self._handle_key(k)

        if self.manual_mode and (time.time() - self.kb_last_time > self.manual_hold_timeout):
            if any(abs(v) > 1e-6 for v in self.kb_cmd.values()):
                self._publish_stop()

    def _handle_key(self, k: str):
        k = k.lower()
        if k in ('m', 'q'):
            self.manual_mode = not self.manual_mode
            self._publish_stop()
            self.get_logger().info(f"切换到 {'手动' if self.manual_mode else '自动(A*)'} 模式")
            return
        if not self.manual_mode:
            return

        vx, vy, wz = self.kb_cmd['x'], self.kb_cmd['y'], self.kb_cmd['z']
        if k == ' ':
            vx, vy, wz = 0.0, 0.0, 0.0
        elif k == 'w':
            vx, vy, wz = self.manual_speed, 0.0, 0.0
        elif k == 's':
            vx, vy, wz = -self.manual_speed, 0.0, 0.0
        elif k == 'a':
            vx, vy, wz = 0.0, 0.0, +self.manual_turn
        elif k == 'd':
            vx, vy, wz = 0.0, 0.0, -self.manual_turn
        elif k == 'z':
            vx, vy, wz = 0.0, self.manual_side, 0.0
        elif k == 'c':
            vx, vy, wz = 0.0, -self.manual_side, 0.0
        else:
            return

        self.kb_cmd = {'x': float(vx), 'y': float(vy), 'z': float(wz)}
        self.kb_last_time = time.time()

    def _downsample_path(self, path_xy: List[Tuple[float, float]], step: int = 4) -> List[Tuple[float, float]]:
        if len(path_xy) <= 2 or step <= 1:
            return path_xy
        new_path = [path_xy[0]]
        for i in range(step, len(path_xy) - 1, step):
            new_path.append(path_xy[i])
        new_path.append(path_xy[-1])
        return new_path

    def _select_tracking_point(
        self,
        path_xy: List[Tuple[float, float]],
        sx: float,
        sy: float,
        gx: float,
        gy: float,
    ) -> Tuple[float, float]:
        lookahead = max(0.05, self.tracking_lookahead_m)
        for x, y in path_xy[1:]:
            if math.hypot(float(x) - sx, float(y) - sy) >= lookahead:
                return float(x), float(y)
        return float(gx), float(gy)

    def _msg_time_or_now(self, msg) -> Time:
        stamp = getattr(getattr(msg, 'header', None), 'stamp', None)
        if stamp is not None and (int(stamp.sec) != 0 or int(stamp.nanosec) != 0):
            return Time.from_msg(stamp, clock_type=self.get_clock().clock_type)
        return self.get_clock().now()

    def _message_age_sec(self, msg_time: Optional[Time]) -> Optional[float]:
        if msg_time is None:
            return None
        return max(0.0, (self.get_clock().now() - msg_time).nanoseconds / 1e9)

    def _image_age_sec(self) -> Optional[float]:
        return self._message_age_sec(self.last_image_time)

    def _odom_age_sec(self) -> Optional[float]:
        return self._message_age_sec(self.last_odom_time)

    def _handle_stale_image_guard(self) -> bool:
        age = self._image_age_sec()
        if age is None:
            if not self.image_missing_warned:
                self.get_logger().warn(
                    f'Waiting for first image on {self.rgb_topic} before autonomous motion.'
                )
                self.image_missing_warned = True
            self._publish_stop()
            return True
        if age > self.image_timeout_sec:
            if not self.image_stale_warned:
                self.get_logger().warn(
                    f'Image stream on {self.rgb_topic} is stale ({age:.2f}s > {self.image_timeout_sec:.2f}s); stopping until fresh frames arrive.'
                )
                self.image_stale_warned = True
            self._publish_stop()
            return True
        self.image_missing_warned = False
        self.image_stale_warned = False
        return False

    def _handle_stale_odom_guard(self) -> Optional[float]:
        age = self._odom_age_sec()
        if age is None or self.odom is None:
            if not self.odom_missing_warned:
                self.get_logger().warn(
                    f'Waiting for first odom on {self.odom_topic} before autonomous motion.'
                )
                self.odom_missing_warned = True
            self._publish_stop()
            return None
        if age > self.odom_timeout_sec:
            if not self.odom_stale_warned:
                self.get_logger().warn(
                    f'Odom stream on {self.odom_topic} is stale ({age:.2f}s > {self.odom_timeout_sec:.2f}s); stopping until fresh odom arrives.'
                )
                self.odom_stale_warned = True
            self._publish_stop()
            return None
        self.odom_missing_warned = False
        self.odom_stale_warned = False
        if age <= self.odom_slowdown_timeout_sec:
            self.odom_slow_warned = False
            return 1.0

        window = max(1e-6, self.odom_timeout_sec - self.odom_slowdown_timeout_sec)
        slowdown = max(0.0, 1.0 - ((age - self.odom_slowdown_timeout_sec) / window))
        if not self.odom_slow_warned:
            self.get_logger().warn(
                f'Odom stream on {self.odom_topic} is aging ({age:.2f}s); reducing speed until fresh odom arrives.'
            )
            self.odom_slow_warned = True
        return slowdown

    def timer_cb(self):
        if self.shutting_down:
            return
        if self.manual_mode:
            cmd = dict(self.kb_cmd)
            if any(abs(v) > 1e-6 for v in cmd.values()):
                self._publish_motion(cmd['x'], cmd['y'], cmd['z'])
            return

        if self.map is None or self.goal is None:
            return
        odom_scale = self._handle_stale_odom_guard()
        if odom_scale is None:
            return
        if self._handle_stale_image_guard():
            return

        sx = float(self.odom.pose.pose.position.x)
        sy = float(self.odom.pose.pose.position.y)
        gx = float(self.goal.pose.position.x)
        gy = float(self.goal.pose.position.y)
        goal_dist = math.hypot(gx - sx, gy - sy)

        path_xy: Optional[List[Tuple[float, float]]] = self.planner.plan_on_grid(self.map, (sx, sy), (gx, gy))
        if not path_xy:
            self.get_logger().warn('A*: no path.')
            return

        path_xy = self._downsample_path(path_xy, step=8)
        frame = self.map.header.frame_id or self.goal.header.frame_id or 'map'
        path_msg = Path()
        path_msg.header.frame_id = frame
        path_msg.header.stamp = self.get_clock().now().to_msg()
        for x, y in path_xy:
            ps = PoseStamped()
            ps.header = path_msg.header
            ps.pose.position.x = float(x)
            ps.pose.position.y = float(y)
            ps.pose.orientation.w = 1.0
            path_msg.poses.append(ps)
        self.pub_path.publish(path_msg)
        self.publish_markers(frame, path_xy, (sx, sy), (gx, gy))

        if goal_dist <= 0.2:
            self._publish_stop()
            if not self.goal_reached_logged:
                self.get_logger().info('机器狗已经到达终点')
                self.goal_reached_logged = True
            return
        self.goal_reached_logged = False

        if len(path_xy) < 2:
            if not self.short_path_fallback_logged:
                self.get_logger().info(
                    'A* returned a degenerate short path; falling back to direct goal tracking.'
                )
                self.short_path_fallback_logged = True
        else:
            self.short_path_fallback_logged = False

        x1, y1 = self._select_tracking_point(path_xy, sx, sy, gx, gy)
        q = self.odom.pose.pose.orientation
        yaw = quat_to_yaw(q.x, q.y, q.z, q.w)
        dx, dy = x1 - sx, y1 - sy
        target_yaw = math.atan2(dy, dx)
        yaw_err = math.atan2(math.sin(target_yaw - yaw), math.cos(target_yaw - yaw))
        dist_err = math.hypot(dx, dy)

        vx_body = dx * math.cos(yaw) + dy * math.sin(yaw)
        vy_body = -dx * math.sin(yaw) + dy * math.cos(yaw)

        quality = max(self.vision_min_quality, min(1.0, self.last_vision_quality))
        speed_scale = max(0.1, 1.0 - self.vision_speed_sensitivity * (1.0 - quality))
        yaw_scale = 1.0 + self.vision_yaw_sensitivity * (1.0 - quality)
        speed_scale *= odom_scale
        yaw_scale *= odom_scale

        max_vx, min_vx = 0.3 * speed_scale, 0.15 * speed_scale
        max_vy, max_wz = 0.15 * speed_scale, 0.8 * yaw_scale
        large_yaw_thr = 0.4

        if quality <= self.vision_stop_threshold:
            self.get_logger().warn(
                f'Vision quality too low ({quality:.3f}); stopping until image quality improves.'
            )
            self._publish_stop()
            return

        if abs(yaw_err) > large_yaw_thr:
            vx, vy, wz = 0.0, 0.0, max(-max_wz, min(max_wz, 1.5 * yaw_err))
        else:
            vx = vx_body * 0.8
            vx = max(min_vx, min(max_vx, vx)) if vx > 0 else max(-max_vx, min(-min_vx, vx))
            vy = max(-max_vy, min(max_vy, vy_body * 0.5))
            wz = max(-max_wz, min(max_wz, 1.2 * yaw_err))

        self._publish_motion(float(vx), float(vy), float(wz))

    def publish_markers(self, frame: str, path_xy: List[Tuple[float, float]], start_xy: Tuple[float, float], goal_xy: Tuple[float, float]):
        m_path = Marker()
        m_path.header.frame_id = frame
        m_path.header.stamp = self.get_clock().now().to_msg()
        m_path.ns = 'a_star'
        m_path.id = 1
        m_path.type = Marker.LINE_STRIP
        m_path.action = Marker.ADD
        m_path.scale.x = 0.06
        m_path.color = ColorRGBA(r=0.0, g=1.0, b=0.0, a=1.0)
        m_path.points = [Point(x=float(x), y=float(y), z=0.0) for (x, y) in path_xy]
        self.pub_mkr_path.publish(m_path)

        m_start = Marker()
        m_start.header = m_path.header
        m_start.ns = 'a_star'
        m_start.id = 2
        m_start.type = Marker.SPHERE
        m_start.action = Marker.ADD
        m_start.scale.x = m_start.scale.y = m_start.scale.z = 0.18
        m_start.color = ColorRGBA(r=0.0, g=0.6, b=1.0, a=1.0)
        m_start.pose.position.x = float(start_xy[0])
        m_start.pose.position.y = float(start_xy[1])
        self.pub_mkr_start.publish(m_start)

        m_goal = Marker()
        m_goal.header = m_path.header
        m_goal.ns = 'a_star'
        m_goal.id = 3
        m_goal.type = Marker.SPHERE
        m_goal.action = Marker.ADD
        m_goal.scale.x = m_goal.scale.y = m_goal.scale.z = 0.2
        m_goal.color = ColorRGBA(r=1.0, g=0.2, b=0.2, a=1.0)
        m_goal.pose.position.x = float(goal_xy[0])
        m_goal.pose.position.y = float(goal_xy[1])
        self.pub_mkr_goal.publish(m_goal)

    def publish_twist(self, vx: float, wz: float, vy: float = 0.0):
        if self.twist_pub is None:
            return
        msg = Twist()
        msg.linear.x = float(vx)
        msg.linear.y = float(vy)
        msg.angular.z = float(wz)
        self.twist_pub.publish(msg)

    def _publish_motion(self, vx: float, vy: float, wz: float):
        if self.control_mode == 'unitree':
            req = self.RequestMsg()
            req.header.identity.api_id = 1008
            req.parameter = json.dumps({'x': float(vx), 'y': float(vy), 'z': float(wz)}, separators=(',', ':'))
            self.control_publisher.publish(req)
        else:
            self.publish_twist(vx, wz, vy)

    def _publish_stop(self):
        self.kb_cmd = {'x': 0.0, 'y': 0.0, 'z': 0.0}
        self._publish_motion(0.0, 0.0, 0.0)

    def destroy_node(self) -> bool:
        self.shutting_down = True
        try:
            if self.kb_timer is not None:
                self.kb_timer.cancel()
        except Exception:
            pass
        try:
            self.timer.cancel()
        except Exception:
            pass
        try:
            self._publish_stop()
        except Exception:
            pass
        try:
            self.tty.restore()
        except Exception:
            pass
        return super().destroy_node()

    def _print_keyboard_help(self):
        log_block(self.get_logger(), '''
        === 键盘控制 ===
        m 或 q : 切换 手动 <-> 自动(A*)
        手动模式下：
          W/S        : 前进/后退（固定速度）
          Z/C        : 左/右 侧移
          A/D        : 左/右 转向（角速度）
          Space      : 急停
        ====================
        ''')


def main():
    rclpy.init()
    node = AStarNode()

    shutting_down = False

    def _shutdown_handler(*_):
        nonlocal shutting_down
        if shutting_down:
            return
        shutting_down = True
        try:
            node.get_logger().info('正在停止节点…')
        except Exception:
            pass
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass

    signal.signal(signal.SIGINT, _shutdown_handler)
    signal.signal(signal.SIGTERM, _shutdown_handler)

    try:
        rclpy.spin(node)
    finally:
        _shutdown_handler()


if __name__ == '__main__':
    main()

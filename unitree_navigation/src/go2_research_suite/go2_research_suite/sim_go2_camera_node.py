import csv
import json
import math
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster

from .common import ensure_dir, reliable_qos, sensor_qos, yaw_to_quaternion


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


class SimGo2CameraNode(Node):
    def __init__(self) -> None:
        super().__init__('sim_go2_camera_node')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.declare_parameter('request_topic', '/api/sport/request')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('command_twist_topic', '/sim_go2/command_twist')
        self.declare_parameter('odom_topic', '/utlidar/robot_odom')
        self.declare_parameter('image_topic', '/camera/color/image_raw')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('camera_frame', 'camera_link')
        self.declare_parameter('update_hz', 30.0)
        self.declare_parameter('image_hz', 10.0)
        self.declare_parameter('cmd_timeout_sec', 0.5)
        self.declare_parameter('start_x', 0.0)
        self.declare_parameter('start_y', 0.0)
        self.declare_parameter('start_yaw', 0.0)
        self.declare_parameter('image_width', 1280)
        self.declare_parameter('image_height', 720)
        self.declare_parameter('fov_deg', 90.0)
        self.declare_parameter('linear_scale', 1.0)
        self.declare_parameter('angular_scale', 1.0)
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('image_qos_lifespan_sec', 0.5)
        self.declare_parameter('odom_qos_lifespan_sec', 0.5)
        self.declare_parameter('command_log_csv', str(Path.home() / 'runs' / 'sim_go2' / timestamp / 'command_log.csv'))
        self.declare_parameter('state_log_csv', str(Path.home() / 'runs' / 'sim_go2' / timestamp / 'state_log.csv'))

        self.request_topic = str(self.get_parameter('request_topic').value)
        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.command_twist_topic = str(self.get_parameter('command_twist_topic').value)
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.image_topic = str(self.get_parameter('image_topic').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.camera_frame = str(self.get_parameter('camera_frame').value)
        self.update_hz = float(self.get_parameter('update_hz').value)
        self.image_hz = float(self.get_parameter('image_hz').value)
        self.cmd_timeout_sec = float(self.get_parameter('cmd_timeout_sec').value)
        self.x = float(self.get_parameter('start_x').value)
        self.y = float(self.get_parameter('start_y').value)
        self.yaw = float(self.get_parameter('start_yaw').value)
        self.image_width = int(self.get_parameter('image_width').value)
        self.image_height = int(self.get_parameter('image_height').value)
        self.fov_deg = float(self.get_parameter('fov_deg').value)
        self.linear_scale = float(self.get_parameter('linear_scale').value)
        self.angular_scale = float(self.get_parameter('angular_scale').value)
        self.publish_tf = bool(self.get_parameter('publish_tf').value)
        self.image_qos_lifespan_sec = float(self.get_parameter('image_qos_lifespan_sec').value)
        self.odom_qos_lifespan_sec = float(self.get_parameter('odom_qos_lifespan_sec').value)
        self.command_log_csv = Path(str(self.get_parameter('command_log_csv').value))
        self.state_log_csv = Path(str(self.get_parameter('state_log_csv').value))
        ensure_dir(str(self.command_log_csv.parent))
        ensure_dir(str(self.state_log_csv.parent))

        try:
            from unitree_api.msg import Request
            self.RequestMsg = Request
        except ImportError:
            self.RequestMsg = None
            self.get_logger().warn(
                'unitree_api is not available in the current environment; /api/sport/request subscription is disabled. '
                'The simulator will still react to /cmd_vel.'
            )
        self.active_cmd = Twist()
        self.last_cmd_source = 'init'
        self.last_request_raw = ''
        self.last_api_id = 0
        self.last_time = self.get_clock().now()
        self.last_cmd_time = self.get_clock().now()
        self.start_time = self.get_clock().now()
        self.total_distance_m = 0.0
        self.command_count = 0
        self.waiting_logged = False
        self.command_log_file = None
        self.state_log_file = None
        self.command_log_writer = None
        self.state_log_writer = None

        self._init_csv_logs()
        self.camera_info_template = self._make_camera_info(self.image_width, self.image_height)

        if self.RequestMsg is not None:
            self.create_subscription(self.RequestMsg, self.request_topic, self.request_cb, reliable_qos(50))
        self.create_subscription(Twist, self.cmd_vel_topic, self.cmd_vel_cb, reliable_qos(50))
        self.odom_pub = self.create_publisher(
            Odometry,
            self.odom_topic,
            reliable_qos(50, lifespan_sec=self.odom_qos_lifespan_sec),
        )
        self.image_pub = self.create_publisher(
            Image,
            self.image_topic,
            sensor_qos(5, lifespan_sec=self.image_qos_lifespan_sec),
        )
        self.camera_info_pub = self.create_publisher(
            CameraInfo,
            self.camera_info_topic,
            sensor_qos(5, lifespan_sec=self.image_qos_lifespan_sec),
        )
        self.command_twist_pub = self.create_publisher(Twist, self.command_twist_topic, reliable_qos(20))
        self.tf_pub = TransformBroadcaster(self) if self.publish_tf else None
        self.motion_timer = self.create_timer(1.0 / max(self.update_hz, 1.0), self.motion_tick)
        self.image_timer = self.create_timer(1.0 / max(self.image_hz, 1.0), self.image_tick)

        self.get_logger().info(
            f'Sim Go2 node listening on {self.request_topic}, publishing odom={self.odom_topic}, '
            f'image={self.image_topic}, camera_info={self.camera_info_topic}, '
            f'image_qos_lifespan_sec={self.image_qos_lifespan_sec:.2f}, '
            f'odom_qos_lifespan_sec={self.odom_qos_lifespan_sec:.2f}'
        )

    def _init_csv_logs(self) -> None:
        self.command_log_file = open(self.command_log_csv, 'w', encoding='utf-8', newline='')
        self.state_log_file = open(self.state_log_csv, 'w', encoding='utf-8', newline='')
        self.command_log_writer = csv.writer(self.command_log_file)
        self.state_log_writer = csv.writer(self.state_log_file)
        self.command_log_writer.writerow([
            't_sec', 'source', 'api_id', 'vx', 'vy', 'wz', 'pose_x', 'pose_y', 'pose_yaw', 'raw_parameter'
        ])
        self.state_log_writer.writerow([
            't_sec', 'pose_x', 'pose_y', 'pose_yaw', 'vx', 'vy', 'wz', 'distance_m', 'source'
        ])
        self.command_log_file.flush()
        self.state_log_file.flush()

    def _make_camera_info(self, width: int, height: int) -> CameraInfo:
        fx = 0.5 * width / max(1e-6, math.tan(math.radians(self.fov_deg) * 0.5))
        fy = fx
        cx = width * 0.5
        cy = height * 0.5
        info = CameraInfo()
        info.header.frame_id = self.camera_frame
        info.width = width
        info.height = height
        info.distortion_model = 'plumb_bob'
        info.k = [fx, 0.0, cx, 0.0, fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [fx, 0.0, cx, 0.0, 0.0, fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def elapsed_sec(self) -> float:
        return (self.get_clock().now() - self.start_time).nanoseconds / 1e9

    def set_active_cmd(self, msg: Twist, source: str, api_id: int = 0, raw_parameter: str = '') -> None:
        self.active_cmd = msg
        self.last_cmd_source = source
        self.last_api_id = api_id
        self.last_request_raw = raw_parameter
        self.last_cmd_time = self.get_clock().now()
        self.command_count += 1
        self.command_twist_pub.publish(msg)
        self._append_command_log(source, api_id, msg, raw_parameter)

    def _append_command_log(self, source: str, api_id: int, msg: Twist, raw_parameter: str) -> None:
        assert self.command_log_writer is not None
        assert self.command_log_file is not None
        self.command_log_writer.writerow([
            f'{self.elapsed_sec():.4f}',
            source,
            int(api_id),
            f'{float(msg.linear.x):.4f}',
            f'{float(msg.linear.y):.4f}',
            f'{float(msg.angular.z):.4f}',
            f'{self.x:.4f}',
            f'{self.y:.4f}',
            f'{self.yaw:.4f}',
            raw_parameter,
        ])
        self.command_log_file.flush()

    def _append_state_log(self, active_cmd: Twist) -> None:
        assert self.state_log_writer is not None
        assert self.state_log_file is not None
        self.state_log_writer.writerow([
            f'{self.elapsed_sec():.4f}',
            f'{self.x:.4f}',
            f'{self.y:.4f}',
            f'{self.yaw:.4f}',
            f'{float(active_cmd.linear.x):.4f}',
            f'{float(active_cmd.linear.y):.4f}',
            f'{float(active_cmd.angular.z):.4f}',
            f'{self.total_distance_m:.4f}',
            self.last_cmd_source,
        ])
        self.state_log_file.flush()

    def request_cb(self, msg) -> None:
        api_id = int(msg.header.identity.api_id)
        parameter = msg.parameter or ''
        try:
            payload = json.loads(parameter) if parameter else {}
        except json.JSONDecodeError:
            self.get_logger().warn(f'Invalid JSON in {self.request_topic}: {parameter!r}')
            return

        if api_id != 1008:
            self.get_logger().info(f'Ignoring api_id={api_id}; simulator only reacts to sport move api_id=1008.')
            return

        twist = Twist()
        twist.linear.x = float(payload.get('x', 0.0)) * self.linear_scale
        twist.linear.y = float(payload.get('y', 0.0)) * self.linear_scale
        twist.angular.z = float(payload.get('z', 0.0)) * self.angular_scale
        self.set_active_cmd(twist, source='unitree_request', api_id=api_id, raw_parameter=parameter)

    def cmd_vel_cb(self, msg: Twist) -> None:
        self.set_active_cmd(msg, source='cmd_vel')

    def current_cmd(self) -> Twist:
        age = (self.get_clock().now() - self.last_cmd_time).nanoseconds / 1e9
        if age <= self.cmd_timeout_sec:
            return self.active_cmd
        return Twist()

    def motion_tick(self) -> None:
        now = self.get_clock().now()
        dt = (now - self.last_time).nanoseconds / 1e9
        self.last_time = now
        if dt <= 0.0:
            return

        cmd = self.current_cmd()
        vx = float(cmd.linear.x)
        vy = float(cmd.linear.y)
        wz = float(cmd.angular.z)

        cos_yaw = math.cos(self.yaw)
        sin_yaw = math.sin(self.yaw)
        dx = (vx * cos_yaw - vy * sin_yaw) * dt
        dy = (vx * sin_yaw + vy * cos_yaw) * dt
        self.x += dx
        self.y += dy
        self.yaw += wz * dt
        self.total_distance_m += math.hypot(dx, dy)

        qx, qy, qz, qw = yaw_to_quaternion(self.yaw)
        odom = Odometry()
        odom.header.stamp = now.to_msg()
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.x
        odom.pose.pose.position.y = self.y
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist = cmd
        self.odom_pub.publish(odom)
        self._append_state_log(cmd)

        if self.tf_pub is not None:
            tf = TransformStamped()
            tf.header.stamp = odom.header.stamp
            tf.header.frame_id = self.odom_frame
            tf.child_frame_id = self.base_frame
            tf.transform.translation.x = self.x
            tf.transform.translation.y = self.y
            tf.transform.rotation.x = qx
            tf.transform.rotation.y = qy
            tf.transform.rotation.z = qz
            tf.transform.rotation.w = qw
            self.tf_pub.sendTransform(tf)

    def _render_frame(self) -> np.ndarray:
        w = self.image_width
        h = self.image_height
        frame = np.zeros((h, w, 3), dtype=np.uint8)

        sky_color = np.array([90, 120, 155], dtype=np.float32)
        floor_color = np.array([36, 44, 55], dtype=np.float32)
        for row in range(h):
            alpha = row / max(1, h - 1)
            frame[row, :, :] = np.clip((1.0 - alpha) * sky_color + alpha * floor_color, 0, 255)

        horizon_y = int(h * 0.42)
        frame[horizon_y:, :, :] = np.maximum(frame[horizon_y:, :, :], np.array([42, 50, 62], dtype=np.uint8))
        cv2.line(frame, (0, horizon_y), (w, horizon_y), (180, 190, 205), 2, cv2.LINE_AA)

        motion_phase = self.total_distance_m % 1.0
        for col in np.linspace(-0.8, 0.8, 7):
            x0 = int(w * (0.5 + 0.08 * col))
            x1 = int(w * (0.5 + 0.42 * col))
            cv2.line(frame, (x0, horizon_y), (x1, h - 1), (95, 105, 120), 1, cv2.LINE_AA)
        for idx in range(8):
            frac = ((idx / 8.0) + motion_phase) % 1.0
            y = int(horizon_y + (h - horizon_y - 20) * frac * frac)
            cv2.line(frame, (0, y), (w, y), (75, 82, 95), 1, cv2.LINE_AA)

        center_x = w // 2
        center_y = int(h * 0.72)
        arrow_len = 90
        heading = self.yaw
        tip = (
            int(center_x + arrow_len * math.sin(heading)),
            int(center_y - arrow_len * math.cos(heading)),
        )
        cv2.arrowedLine(frame, (center_x, center_y), tip, (60, 220, 120), 5, cv2.LINE_AA, tipLength=0.25)
        cv2.circle(frame, (center_x, center_y), 12, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(frame, (center_x, center_y), 7, (40, 40, 40), -1, cv2.LINE_AA)

        status_lines = [
            'Simulated Unitree Go2 + Camera',
            f'pose=({self.x:.2f}, {self.y:.2f}, yaw={self.yaw:.2f})',
            f'cmd=({self.current_cmd().linear.x:.2f}, {self.current_cmd().linear.y:.2f}, {self.current_cmd().angular.z:.2f})',
            f'commands={self.command_count}  distance={self.total_distance_m:.2f}m',
            f'source={self.last_cmd_source}  api_id={self.last_api_id}',
        ]
        y = 34
        for line in status_lines:
            cv2.putText(frame, line, (24, y), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (255, 255, 255), 2, cv2.LINE_AA)
            y += 34
        return frame

    def image_tick(self) -> None:
        stamp = self.get_clock().now().to_msg()
        frame = self._render_frame()
        self.image_pub.publish(bgr_to_ros_image(frame, stamp, self.camera_frame))

        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = self.camera_frame
        info.width = self.camera_info_template.width
        info.height = self.camera_info_template.height
        info.distortion_model = self.camera_info_template.distortion_model
        info.k = list(self.camera_info_template.k)
        info.r = list(self.camera_info_template.r)
        info.p = list(self.camera_info_template.p)
        self.camera_info_pub.publish(info)

    def destroy_node(self) -> bool:
        for handle in (self.command_log_file, self.state_log_file):
            try:
                if handle is not None:
                    handle.flush()
                    handle.close()
            except Exception:
                pass
        self.command_log_file = None
        self.state_log_file = None
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = SimGo2CameraNode()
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

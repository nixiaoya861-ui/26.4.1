#!/usr/bin/env python3
import heapq
import random
from typing import Dict, Type

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from .common import reliable_qos, sensor_qos


MSG_TYPES: Dict[str, Type] = {
    'image': Image,
    'camera_info': CameraInfo,
    'odom': Odometry,
    'twist': Twist,
    'occupancy_grid': OccupancyGrid,
    'pose_stamped': PoseStamped,
}


class DelayInjector(Node):
    def __init__(self) -> None:
        super().__init__('delay_injector')
        self.declare_parameter('message_type', 'image')
        self.declare_parameter('input_topic', '/camera/color/image_raw')
        self.declare_parameter('output_topic', '/camera/color/image_delayed')
        self.declare_parameter('delay_ms', 0.0)
        self.declare_parameter('jitter_ms', 0.0)
        self.declare_parameter('drop_rate', 0.0)
        self.declare_parameter('queue_size', 120)
        self.declare_parameter('poll_hz', 200.0)
        self.declare_parameter('image_qos_lifespan_sec', 0.5)
        self.declare_parameter('odom_qos_lifespan_sec', 0.5)

        self.message_type_name = str(self.get_parameter('message_type').value)
        if self.message_type_name not in MSG_TYPES:
            raise RuntimeError(f'unsupported message_type: {self.message_type_name}')
        self.msg_type = MSG_TYPES[self.message_type_name]
        self.input_topic = str(self.get_parameter('input_topic').value)
        self.output_topic = str(self.get_parameter('output_topic').value)
        self.delay_ms = float(self.get_parameter('delay_ms').value)
        self.jitter_ms = float(self.get_parameter('jitter_ms').value)
        self.drop_rate = float(self.get_parameter('drop_rate').value)
        self.queue_size = max(1, int(self.get_parameter('queue_size').value))
        self.poll_hz = max(10.0, float(self.get_parameter('poll_hz').value))
        self.image_qos_lifespan_sec = float(self.get_parameter('image_qos_lifespan_sec').value)
        self.odom_qos_lifespan_sec = float(self.get_parameter('odom_qos_lifespan_sec').value)

        qos = self._topic_qos()
        self.pub = self.create_publisher(self.msg_type, self.output_topic, qos)
        self.sub = self.create_subscription(self.msg_type, self.input_topic, self.input_cb, qos)
        self.timer = self.create_timer(1.0 / self.poll_hz, self.flush_ready)
        self.pending = []
        self.seq = 0
        self.rng = random.Random(0)
        self.get_logger().info(
            f'Delay injector type={self.message_type_name} input={self.input_topic} output={self.output_topic}'
        )

    def _topic_qos(self):
        if self.message_type_name in ('image', 'camera_info'):
            return sensor_qos(5, lifespan_sec=self.image_qos_lifespan_sec)
        if self.message_type_name == 'odom':
            return reliable_qos(50, lifespan_sec=self.odom_qos_lifespan_sec)
        if self.message_type_name == 'twist':
            return reliable_qos(50)
        return reliable_qos(self.queue_size)

    def input_cb(self, msg) -> None:
        if self.drop_rate > 0.0 and self.rng.random() < self.drop_rate:
            return
        delay = self.delay_ms + self.rng.uniform(-self.jitter_ms, self.jitter_ms)
        delay = max(0.0, delay) / 1000.0
        release_time = self.get_clock().now().nanoseconds / 1e9 + delay
        stamp_ns = self.extract_stamp_ns(msg)
        heapq.heappush(self.pending, (stamp_ns, self.seq, release_time, msg))
        self.seq += 1

    def flush_ready(self) -> None:
        now = self.get_clock().now().nanoseconds / 1e9
        while self.pending and self.pending[0][2] <= now:
            _, _, _, msg = heapq.heappop(self.pending)
            self.pub.publish(msg)

    def extract_stamp_ns(self, msg) -> int:
        header = getattr(msg, 'header', None)
        if header is None:
            return self.seq
        stamp = getattr(header, 'stamp', None)
        if stamp is None:
            return self.seq
        sec = int(getattr(stamp, 'sec', 0))
        nanosec = int(getattr(stamp, 'nanosec', 0))
        return sec * 1_000_000_000 + nanosec


def main() -> None:
    rclpy.init()
    node = DelayInjector()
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

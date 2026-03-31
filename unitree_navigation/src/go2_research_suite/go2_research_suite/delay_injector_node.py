import heapq
import random
from typing import List, Tuple

import rclpy
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node

from .common import reliable_qos


class DelayInjectorNode(Node):
    def __init__(self):
        super().__init__('delay_injector_node')
        self.declare_parameter('odom_in', '/odom')
        self.declare_parameter('odom_out', '/odom_delayed')
        self.declare_parameter('delay_ms', 0.0)
        self.declare_parameter('jitter_ms', 0.0)
        self.declare_parameter('drop_rate', 0.0)
        self.declare_parameter('seed', 0)
        self.declare_parameter('use_header_stamp', True)
        self.declare_parameter('odom_qos_lifespan_sec', 0.5)

        self.odom_in = str(self.get_parameter('odom_in').value)
        self.odom_out = str(self.get_parameter('odom_out').value)
        self.delay_ms = float(self.get_parameter('delay_ms').value)
        self.jitter_ms = float(self.get_parameter('jitter_ms').value)
        self.drop_rate = float(self.get_parameter('drop_rate').value)
        self.use_header_stamp = bool(self.get_parameter('use_header_stamp').value)
        self.odom_qos_lifespan_sec = float(self.get_parameter('odom_qos_lifespan_sec').value)
        self.rng = random.Random(int(self.get_parameter('seed').value))

        self.pub = self.create_publisher(
            Odometry,
            self.odom_out,
            reliable_qos(50, lifespan_sec=self.odom_qos_lifespan_sec),
        )
        self.sub = self.create_subscription(Odometry, self.odom_in, self.odom_cb, reliable_qos(50))
        self.timer = self.create_timer(0.005, self.flush_ready)
        self.queue: List[Tuple[int, int, Odometry]] = []
        self.seq = 0

        self.get_logger().info(
            f'delay injector listening on {self.odom_in}, publishing {self.odom_out}, '
            f'delay_ms={self.delay_ms}, jitter_ms={self.jitter_ms}, drop_rate={self.drop_rate}, '
            f'odom_qos_lifespan_sec={self.odom_qos_lifespan_sec:.2f}'
        )

    def odom_cb(self, msg: Odometry) -> None:
        if self.drop_rate > 0.0 and self.rng.random() < self.drop_rate:
            return

        delay_ms = self.delay_ms
        if self.jitter_ms > 0.0:
            delay_ms += self.rng.gauss(0.0, self.jitter_ms)
        delay_ms = max(0.0, delay_ms)

        now = self.get_clock().now()
        if self.use_header_stamp and (msg.header.stamp.sec != 0 or msg.header.stamp.nanosec != 0):
            source_time = rclpy.time.Time.from_msg(msg.header.stamp, clock_type=now.clock_type)
        else:
            source_time = now
        publish_time = source_time + Duration(seconds=delay_ms / 1000.0)
        publish_ns = max(publish_time.nanoseconds, now.nanoseconds)

        self.seq += 1
        heapq.heappush(self.queue, (publish_ns, self.seq, msg))

    def flush_ready(self) -> None:
        now_ns = self.get_clock().now().nanoseconds
        while self.queue and self.queue[0][0] <= now_ns:
            _, _, msg = heapq.heappop(self.queue)
            self.pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = DelayInjectorNode()
    try:
        rclpy.spin(node)
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()

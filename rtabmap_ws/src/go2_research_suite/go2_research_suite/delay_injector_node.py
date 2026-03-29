import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
import random

class DelayInjectorNode(Node):
    def __init__(self):
        super().__init__('delay_injector')
        self.declare_parameter('delay_ms', 0.0)
        self.declare_parameter('jitter_ms', 0.0)
        self.declare_parameter('drop_rate', 0.0)
        self.declare_parameter('seed', 0)
        self.delay = self.get_parameter('delay_ms').value / 1000.0
        self.jitter = self.get_parameter('jitter_ms').value / 1000.0
        self.drop_rate = self.get_parameter('drop_rate').value
        random.seed(self.get_parameter('seed').value)
        self.sub = self.create_subscription(Odometry, '/odom_in', self.callback, 10)
        self.pub = self.create_publisher(Odometry, '/odom_out', 10)

    def callback(self, msg):
        if random.random() < self.drop_rate:
            return
        delay = self.delay + random.gauss(0, self.jitter)
        if delay < 0:
            delay = 0
        self.create_timer(delay, lambda: self.pub.publish(msg), oneshot=True)

def main(args=None):
    rclpy.init(args=args)
    node = DelayInjectorNode()
    rclpy.spin(node)
    rclpy.shutdown()
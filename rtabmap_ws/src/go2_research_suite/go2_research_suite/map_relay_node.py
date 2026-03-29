import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
import math

class MapRelayNode(Node):
    def __init__(self):
        super().__init__('map_relay')
        self.sub = self.create_subscription(OccupancyGrid, '/map', self.callback, 10)
        self.pub = self.create_publisher(OccupancyGrid, '/rtabmap/grid_prob_map', 10)

    def callback(self, msg):
        self.pub.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = MapRelayNode()
    rclpy.spin(node)
    rclpy.shutdown()
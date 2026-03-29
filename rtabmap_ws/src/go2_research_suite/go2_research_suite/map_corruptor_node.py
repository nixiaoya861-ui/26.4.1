import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
import random

class MapCorruptorNode(Node):
    def __init__(self):
        super().__init__('map_corruptor')
        self.declare_parameter('fn_rate', 0.0)
        self.declare_parameter('fp_rate', 0.0)
        self.declare_parameter('region_mask', '')
        self.declare_parameter('occ_value', 100)
        self.declare_parameter('free_value', 0)
        self.declare_parameter('seed', 0)
        random.seed(self.get_parameter('seed').value)
        self.fn_rate = self.get_parameter('fn_rate').value
        self.fp_rate = self.get_parameter('fp_rate').value
        self.region_mask = self.get_parameter('region_mask').value
        self.occ_value = self.get_parameter('occ_value').value
        self.free_value = self.get_parameter('free_value').value
        self.sub = self.create_subscription(OccupancyGrid, '/map_in', self.callback, 10)
        self.pub = self.create_publisher(OccupancyGrid, '/map_out', 10)
        self.region = None
        if self.region_mask:
            parts = self.region_mask.split(',')
            if len(parts) == 4:
                xmin, ymin, xmax, ymax = map(float, parts)
                self.region = (xmin, ymin, xmax, ymax)

    def callback(self, msg):
        new_msg = OccupancyGrid()
        new_msg.header = msg.header
        new_msg.info = msg.info
        new_msg.data = list(msg.data)
        width = msg.info.width
        height = msg.info.height
        resolution = msg.info.resolution
        origin_x = msg.info.origin.position.x
        origin_y = msg.info.origin.position.y
        for i in range(len(new_msg.data)):
            x = (i % width) * resolution + origin_x
            y = (i // width) * resolution + origin_y
            if self.region and not (self.region[0] <= x <= self.region[2] and self.region[1] <= y <= self.region[3]):
                continue
            val = new_msg.data[i]
            if val == -1:
                continue
            if val >= 50:  # occupied
                if random.random() < self.fn_rate:
                    new_msg.data[i] = self.free_value
            else:  # free
                if random.random() < self.fp_rate:
                    new_msg.data[i] = self.occ_value
        self.pub.publish(new_msg)

def main(args=None):
    rclpy.init(args=args)
    node = MapCorruptorNode()
    rclpy.spin(node)
    rclpy.shutdown()
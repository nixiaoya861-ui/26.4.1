import random
from typing import Optional

import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile

from .common import parse_region_mask


class MapCorruptorNode(Node):
    def __init__(self):
        super().__init__('map_corruptor_node')
        self.declare_parameter('map_in', '/rtabmap/grid_prob_map')
        self.declare_parameter('map_out', '/rtabmap/grid_prob_map_corrupt')
        self.declare_parameter('fn_rate', 0.0)
        self.declare_parameter('fp_rate', 0.0)
        self.declare_parameter('region_mask', '')
        self.declare_parameter('occ_value', 100)
        self.declare_parameter('free_value', 0)
        self.declare_parameter('allow_unknown_corrupt', False)
        self.declare_parameter('seed', 0)

        self.map_in = str(self.get_parameter('map_in').value)
        self.map_out = str(self.get_parameter('map_out').value)
        self.fn_rate = float(self.get_parameter('fn_rate').value)
        self.fp_rate = float(self.get_parameter('fp_rate').value)
        self.region_mask = parse_region_mask(str(self.get_parameter('region_mask').value))
        self.occ_value = int(self.get_parameter('occ_value').value)
        self.free_value = int(self.get_parameter('free_value').value)
        self.allow_unknown_corrupt = bool(self.get_parameter('allow_unknown_corrupt').value)
        self.rng = random.Random(int(self.get_parameter('seed').value))

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.sub = self.create_subscription(OccupancyGrid, self.map_in, self.map_cb, qos)
        self.pub = self.create_publisher(OccupancyGrid, self.map_out, qos)

    def in_region(self, msg: OccupancyGrid, x_idx: int, y_idx: int) -> bool:
        if self.region_mask is None:
            return True
        xmin, ymin, xmax, ymax = self.region_mask
        res = msg.info.resolution
        wx = msg.info.origin.position.x + (x_idx + 0.5) * res
        wy = msg.info.origin.position.y + (y_idx + 0.5) * res
        return xmin <= wx <= xmax and ymin <= wy <= ymax

    def map_cb(self, msg: OccupancyGrid) -> None:
        out = OccupancyGrid()
        out.header = msg.header
        out.info = msg.info
        width = msg.info.width
        height = msg.info.height
        data = list(msg.data)

        for y in range(height):
            for x in range(width):
                idx = y * width + x
                value = data[idx]
                if not self.in_region(msg, x, y):
                    continue
                if value == -1 and not self.allow_unknown_corrupt:
                    continue
                if value >= self.occ_value and self.rng.random() < self.fn_rate:
                    data[idx] = self.free_value
                elif value == self.free_value and self.rng.random() < self.fp_rate:
                    data[idx] = self.occ_value
        out.data = data
        self.pub.publish(out)


def main() -> None:
    rclpy.init()
    node = MapCorruptorNode()
    try:
        rclpy.spin(node)
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()

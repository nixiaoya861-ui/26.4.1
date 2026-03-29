#!/usr/bin/env python3
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile


class MapRelayNode(Node):
    def __init__(self) -> None:
        super().__init__('map_relay_node')
        self.declare_parameter('map_in', '/map')
        self.declare_parameter('map_out', '/rtabmap/grid_prob_map')
        self.map_in = str(self.get_parameter('map_in').value)
        self.map_out = str(self.get_parameter('map_out').value)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, self.map_out, qos)
        self.sub = self.create_subscription(OccupancyGrid, self.map_in, self.cb, qos)

    def cb(self, msg: OccupancyGrid) -> None:
        self.pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = MapRelayNode()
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

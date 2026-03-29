import math
from typing import List, Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry, Path
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class GlobalPathMapper(Node):
    def __init__(self) -> None:
        super().__init__('global_path_mapper')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('trail_map_topic', '/global_trail_map')
        self.declare_parameter('path_topic', '/global_path')
        self.declare_parameter('map_size_m', 40.0)
        self.declare_parameter('resolution', 0.05)
        self.declare_parameter('origin_x', -20.0)
        self.declare_parameter('origin_y', -20.0)
        self.declare_parameter('trail_value', 60)
        self.declare_parameter('background_value', 0)
        self.declare_parameter('trail_radius_m', 0.15)
        self.declare_parameter('path_sample_dist_m', 0.05)
        self.declare_parameter('frame_id', 'map')

        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.trail_map_topic = str(self.get_parameter('trail_map_topic').value)
        self.path_topic = str(self.get_parameter('path_topic').value)
        self.map_size_m = float(self.get_parameter('map_size_m').value)
        self.resolution = float(self.get_parameter('resolution').value)
        self.origin_x = float(self.get_parameter('origin_x').value)
        self.origin_y = float(self.get_parameter('origin_y').value)
        self.trail_value = int(self.get_parameter('trail_value').value)
        self.background_value = int(self.get_parameter('background_value').value)
        self.trail_radius_m = float(self.get_parameter('trail_radius_m').value)
        self.path_sample_dist_m = float(self.get_parameter('path_sample_dist_m').value)
        self.frame_id = str(self.get_parameter('frame_id').value)

        self.width = max(1, int(round(self.map_size_m / max(self.resolution, 1e-6))))
        self.height = self.width
        self.trail_radius_cells = max(1, int(round(self.trail_radius_m / max(self.resolution, 1e-6))))
        self.grid: List[int] = [self.background_value] * (self.width * self.height)
        self.path_msg = Path()
        self.path_msg.header.frame_id = self.frame_id
        self.last_xy: Optional[Tuple[float, float]] = None

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map_pub = self.create_publisher(OccupancyGrid, self.trail_map_topic, qos)
        self.path_pub = self.create_publisher(Path, self.path_topic, 10)
        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, 20)

    def world_to_grid(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        if gx < 0 or gy < 0 or gx >= self.width or gy >= self.height:
            return None
        return gx, gy

    def stamp_circle(self, gx: int, gy: int) -> None:
        rr = self.trail_radius_cells * self.trail_radius_cells
        for dy in range(-self.trail_radius_cells, self.trail_radius_cells + 1):
            for dx in range(-self.trail_radius_cells, self.trail_radius_cells + 1):
                if dx * dx + dy * dy > rr:
                    continue
                ix = gx + dx
                iy = gy + dy
                if ix < 0 or iy < 0 or ix >= self.width or iy >= self.height:
                    continue
                self.grid[iy * self.width + ix] = self.trail_value

    def publish_all(self, stamp) -> None:
        occ = OccupancyGrid()
        occ.header.stamp = stamp
        occ.header.frame_id = self.frame_id
        occ.info.width = self.width
        occ.info.height = self.height
        occ.info.resolution = self.resolution
        occ.info.origin.position.x = self.origin_x
        occ.info.origin.position.y = self.origin_y
        occ.info.origin.orientation.w = 1.0
        occ.data = list(self.grid)
        self.map_pub.publish(occ)
        self.path_msg.header.stamp = stamp
        self.path_pub.publish(self.path_msg)

    def odom_cb(self, msg: Odometry) -> None:
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        grid_xy = self.world_to_grid(x, y)
        if grid_xy is None:
            self.get_logger().warn('Robot moved outside global trail map bounds; skipping this sample.', once=True)
            return
        self.stamp_circle(*grid_xy)

        if self.last_xy is None or math.hypot(x - self.last_xy[0], y - self.last_xy[1]) >= self.path_sample_dist_m:
            pose = PoseStamped()
            pose.header.stamp = msg.header.stamp
            pose.header.frame_id = self.frame_id
            pose.pose = msg.pose.pose
            self.path_msg.poses.append(pose)
            self.last_xy = (x, y)

        self.publish_all(msg.header.stamp)


def main() -> None:
    rclpy.init()
    node = GlobalPathMapper()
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

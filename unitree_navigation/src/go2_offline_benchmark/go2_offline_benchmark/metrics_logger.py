#!/usr/bin/env python3
import math
import os
from pathlib import Path
from typing import List, Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import OccupancyGrid, Odometry, Path as NavPath
from rclpy.node import Node

from .common import append_csv_row, reliable_qos, save_json


class MetricsLogger(Node):
    def __init__(self) -> None:
        super().__init__('metrics_logger')
        default_csv = str(Path(os.getcwd()) / 'runs' / 'metrics.csv')
        self.declare_parameter('output_csv', default_csv)
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('map_topic', '/rtabmap/grid_prob_map')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.declare_parameter('path_topic', '/a_star_path')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('goal_tolerance', 0.3)
        self.declare_parameter('timeout_sec', 120.0)
        self.declare_parameter('occupied_thresh', 65)
        self.declare_parameter('clearance_search_radius_cells', 200)
        self.declare_parameter('robot_radius_m', 0.25)
        self.declare_parameter('tick_hz', 10.0)

        self.output_csv = str(Path(str(self.get_parameter('output_csv').value)).expanduser().resolve())
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.map_topic = str(self.get_parameter('map_topic').value)
        self.cmd_vel_topic = str(self.get_parameter('cmd_vel_topic').value)
        self.path_topic = str(self.get_parameter('path_topic').value)
        self.goal_topic = str(self.get_parameter('goal_topic').value)
        self.goal_tolerance = float(self.get_parameter('goal_tolerance').value)
        self.timeout_sec = float(self.get_parameter('timeout_sec').value)
        self.occupied_thresh = int(self.get_parameter('occupied_thresh').value)
        self.clearance_radius_cells = int(self.get_parameter('clearance_search_radius_cells').value)
        self.robot_radius_m = float(self.get_parameter('robot_radius_m').value)
        self.tick_hz = max(1.0, float(self.get_parameter('tick_hz').value))

        self.map_msg: Optional[OccupancyGrid] = None
        self.odom_msg: Optional[Odometry] = None
        self.goal_msg: Optional[PoseStamped] = None
        self.last_cmd: Optional[Twist] = None
        self.last_xy: Optional[Tuple[float, float]] = None
        self.episode_active = False
        self.episode_index = 0
        self.episode_start_time = None
        self.path_length = 0.0
        self.speed_sum = 0.0
        self.speed_samples = 0
        self.min_clearance = float('inf')
        self.replan_count = 0
        self.collision = False

        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, reliable_qos(50))
        self.create_subscription(OccupancyGrid, self.map_topic, self.map_cb, reliable_qos(20))
        self.create_subscription(Twist, self.cmd_vel_topic, self.cmd_cb, reliable_qos(50))
        self.create_subscription(PoseStamped, self.goal_topic, self.goal_cb, reliable_qos(10))
        self.create_subscription(NavPath, self.path_topic, self.path_cb, reliable_qos(20))
        self.timer = self.create_timer(1.0 / self.tick_hz, self.tick)

        save_json(str(Path(self.output_csv).with_suffix('.json')), {
            'odom_topic': self.odom_topic,
            'map_topic': self.map_topic,
            'cmd_vel_topic': self.cmd_vel_topic,
            'path_topic': self.path_topic,
            'goal_topic': self.goal_topic,
            'goal_tolerance': self.goal_tolerance,
            'timeout_sec': self.timeout_sec,
            'occupied_thresh': self.occupied_thresh,
            'clearance_search_radius_cells': self.clearance_radius_cells,
            'robot_radius_m': self.robot_radius_m,
        })
        self.ensure_header()
        self.get_logger().info(
            f'Metrics logger writing to {self.output_csv} using goal topic {self.goal_topic}'
        )

    def fieldnames(self) -> List[str]:
        return [
            'episode',
            'success',
            'collision',
            'timeout',
            'time_to_goal_sec',
            'path_length_m',
            'min_clearance_m',
            'avg_speed_mps',
            'replan_count',
            'goal_x',
            'goal_y',
        ]

    def ensure_header(self) -> None:
        if Path(self.output_csv).exists():
            return
        append_csv_row(self.output_csv, self.fieldnames(), {})

    def reset_episode_stats(self) -> None:
        self.last_xy = None
        self.path_length = 0.0
        self.speed_sum = 0.0
        self.speed_samples = 0
        self.min_clearance = float('inf')
        self.replan_count = 0
        self.collision = False

    def map_cb(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg

    def odom_cb(self, msg: Odometry) -> None:
        self.odom_msg = msg
        if not self.episode_active:
            return
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        if self.last_xy is not None:
            self.path_length += math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.last_xy = (x, y)

        speed = math.hypot(float(msg.twist.twist.linear.x), float(msg.twist.twist.linear.y))
        self.speed_sum += speed
        self.speed_samples += 1

        clearance = self.compute_clearance(x, y)
        if math.isfinite(clearance):
            self.min_clearance = min(self.min_clearance, clearance)
        if self.is_collision(x, y):
            self.collision = True

    def cmd_cb(self, msg: Twist) -> None:
        self.last_cmd = msg

    def path_cb(self, _msg: NavPath) -> None:
        if self.episode_active:
            self.replan_count += 1

    def goal_cb(self, msg: PoseStamped) -> None:
        if self.episode_active:
            self.finish_episode(success=False, timeout=True, reason='goal_replaced')
        self.goal_msg = msg
        self.episode_active = True
        self.episode_index += 1
        self.episode_start_time = self.get_clock().now()
        self.reset_episode_stats()
        self.get_logger().info(
            f'Started episode {self.episode_index} goal=({msg.pose.position.x:.2f}, {msg.pose.position.y:.2f})'
        )

    def tick(self) -> None:
        if not self.episode_active or self.goal_msg is None or self.odom_msg is None:
            return

        x = float(self.odom_msg.pose.pose.position.x)
        y = float(self.odom_msg.pose.pose.position.y)
        gx = float(self.goal_msg.pose.position.x)
        gy = float(self.goal_msg.pose.position.y)

        if math.hypot(gx - x, gy - y) <= self.goal_tolerance:
            self.finish_episode(success=True, timeout=False, reason='goal_reached')
            return
        if self.collision:
            self.finish_episode(success=False, timeout=False, reason='collision')
            return
        if self.elapsed() >= self.timeout_sec:
            self.finish_episode(success=False, timeout=True, reason='timeout')

    def elapsed(self) -> float:
        if self.episode_start_time is None:
            return 0.0
        return (self.get_clock().now() - self.episode_start_time).nanoseconds / 1e9

    def world_to_grid(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        if self.map_msg is None:
            return None
        resolution = float(self.map_msg.info.resolution)
        if resolution <= 0.0:
            return None
        origin_x = float(self.map_msg.info.origin.position.x)
        origin_y = float(self.map_msg.info.origin.position.y)
        grid_x = int(math.floor((x - origin_x) / resolution))
        grid_y = int(math.floor((y - origin_y) / resolution))
        if (
            grid_x < 0
            or grid_y < 0
            or grid_x >= int(self.map_msg.info.width)
            or grid_y >= int(self.map_msg.info.height)
        ):
            return None
        return grid_x, grid_y

    def is_collision(self, x: float, y: float) -> bool:
        if self.map_msg is None:
            return False
        cell = self.world_to_grid(x, y)
        if cell is None:
            return False
        index = cell[1] * int(self.map_msg.info.width) + cell[0]
        value = int(self.map_msg.data[index])
        return value >= self.occupied_thresh

    def compute_clearance(self, x: float, y: float) -> float:
        if self.map_msg is None:
            return float('nan')
        center = self.world_to_grid(x, y)
        if center is None:
            return float('nan')

        width = int(self.map_msg.info.width)
        height = int(self.map_msg.info.height)
        resolution = float(self.map_msg.info.resolution)
        best_sq = float('inf')

        for dy in range(-self.clearance_radius_cells, self.clearance_radius_cells + 1):
            gy = center[1] + dy
            if gy < 0 or gy >= height:
                continue
            for dx in range(-self.clearance_radius_cells, self.clearance_radius_cells + 1):
                gx = center[0] + dx
                if gx < 0 or gx >= width:
                    continue
                index = gy * width + gx
                if int(self.map_msg.data[index]) < self.occupied_thresh:
                    continue
                dist_sq = (dx * resolution) ** 2 + (dy * resolution) ** 2
                if dist_sq < best_sq:
                    best_sq = dist_sq

        if not math.isfinite(best_sq):
            return float('nan')
        return max(0.0, math.sqrt(best_sq) - self.robot_radius_m)

    def finish_episode(self, success: bool, timeout: bool, reason: str) -> None:
        if not self.episode_active:
            return

        row = {
            'episode': self.episode_index,
            'success': int(success),
            'collision': int(self.collision),
            'timeout': int(timeout),
            'time_to_goal_sec': f'{self.elapsed():.3f}',
            'path_length_m': f'{self.path_length:.3f}',
            'min_clearance_m': '' if not math.isfinite(self.min_clearance) else f'{self.min_clearance:.3f}',
            'avg_speed_mps': f'{(self.speed_sum / self.speed_samples) if self.speed_samples else 0.0:.3f}',
            'replan_count': self.replan_count,
            'goal_x': '' if self.goal_msg is None else f'{float(self.goal_msg.pose.position.x):.3f}',
            'goal_y': '' if self.goal_msg is None else f'{float(self.goal_msg.pose.position.y):.3f}',
        }
        append_csv_row(self.output_csv, self.fieldnames(), row)
        self.get_logger().info(
            f'Finished episode {self.episode_index}: reason={reason} success={int(success)} '
            f'collision={int(self.collision)} timeout={int(timeout)} time={self.elapsed():.2f}s'
        )
        self.episode_active = False


def main() -> None:
    rclpy.init()
    node = MetricsLogger()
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

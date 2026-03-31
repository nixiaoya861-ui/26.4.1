import csv
import json
import math
import os
import sys
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path as NavPath
from rclpy.node import Node
from std_msgs.msg import String

from .common import ensure_dir, reliable_qos, save_json, yaw_to_quaternion


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


def path_length_xy(points: Sequence[Tuple[float, float]]) -> float:
    if len(points) < 2:
        return 0.0
    total = 0.0
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        total += math.hypot(bx - ax, by - ay)
    return total


def load_route_csv(path: str) -> List[Tuple[int, float, float, float]]:
    rows: List[Tuple[int, float, float, float]] = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            rows.append((int(float(row[0])), float(row[1]), float(row[2]), float(row[3])))
    rows.sort(key=lambda item: item[0])
    return rows


def select_goal_rows(
    rows: Sequence[Tuple[int, float, float, float]],
    spacing_m: float,
    publish_intermediate_goals: bool,
) -> List[Tuple[int, float, float, float]]:
    if not rows:
        return []
    if len(rows) == 1:
        return [rows[0]]
    if not publish_intermediate_goals:
        return [rows[-1]]

    # Route row 0 is the alignment anchor / start pose, not a useful navigation goal.
    selected: List[Tuple[int, float, float, float]] = []
    last_x = rows[0][1]
    last_y = rows[0][2]
    for row in rows[1:-1]:
        _, x, y, _ = row
        if math.hypot(x - last_x, y - last_y) >= max(0.05, spacing_m):
            selected.append(row)
            last_x = x
            last_y = y
    if not selected or selected[-1][0] != rows[-1][0]:
        selected.append(rows[-1])
    return selected


class TravRouteManagerNode(Node):
    def __init__(self) -> None:
        super().__init__('trav_route_manager_node')
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        self.declare_parameter('traj_csv', '')
        self.declare_parameter('raw_odom_topic', '/utlidar/robot_odom')
        self.declare_parameter('aligned_odom_topic', '/trav_nav/aligned_odom')
        self.declare_parameter('planned_path_topic', '/trav_nav/planned_path')
        self.declare_parameter('actual_path_topic', '/trav_nav/actual_path')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('status_topic', '/trav_nav/status')
        self.declare_parameter('frame_id', 'map')
        self.declare_parameter('publish_period_sec', 0.5)
        self.declare_parameter('goal_republish_sec', 1.0)
        self.declare_parameter('path_sample_dist_m', 0.05)
        self.declare_parameter('waypoint_spacing_m', 0.8)
        self.declare_parameter('waypoint_tolerance_m', 0.35)
        self.declare_parameter('final_goal_tolerance_m', 0.5)
        self.declare_parameter('goal_stall_timeout_sec', 45.0)
        self.declare_parameter('route_timeout_sec', 300.0)
        self.declare_parameter('publish_intermediate_goals', True)
        self.declare_parameter('shutdown_on_completion', True)
        self.declare_parameter('shutdown_delay_sec', 0.5)
        self.declare_parameter('aligned_odom_qos_lifespan_sec', 0.5)
        self.declare_parameter('summary_path', str(Path.home() / 'runs' / 'trav_map_go2' / timestamp / 'mission_summary.json'))
        self.declare_parameter('actual_path_csv', str(Path.home() / 'runs' / 'trav_map_go2' / timestamp / 'actual_path.csv'))

        self.traj_csv = str(self.get_parameter('traj_csv').value)
        if not self.traj_csv:
            raise RuntimeError('traj_csv is required')
        self.raw_odom_topic = str(self.get_parameter('raw_odom_topic').value)
        self.aligned_odom_topic = str(self.get_parameter('aligned_odom_topic').value)
        self.planned_path_topic = str(self.get_parameter('planned_path_topic').value)
        self.actual_path_topic = str(self.get_parameter('actual_path_topic').value)
        self.goal_topic = str(self.get_parameter('goal_topic').value)
        self.status_topic = str(self.get_parameter('status_topic').value)
        self.frame_id = str(self.get_parameter('frame_id').value)
        self.publish_period_sec = float(self.get_parameter('publish_period_sec').value)
        self.goal_republish_sec = float(self.get_parameter('goal_republish_sec').value)
        self.path_sample_dist_m = float(self.get_parameter('path_sample_dist_m').value)
        self.waypoint_spacing_m = float(self.get_parameter('waypoint_spacing_m').value)
        self.waypoint_tolerance_m = float(self.get_parameter('waypoint_tolerance_m').value)
        self.final_goal_tolerance_m = max(
            self.waypoint_tolerance_m,
            float(self.get_parameter('final_goal_tolerance_m').value),
        )
        self.goal_stall_timeout_sec = max(1.0, float(self.get_parameter('goal_stall_timeout_sec').value))
        self.route_timeout_sec = max(self.goal_stall_timeout_sec, float(self.get_parameter('route_timeout_sec').value))
        self.publish_intermediate_goals = bool(self.get_parameter('publish_intermediate_goals').value)
        self.shutdown_on_completion = bool(self.get_parameter('shutdown_on_completion').value)
        self.shutdown_delay_sec = max(0.0, float(self.get_parameter('shutdown_delay_sec').value))
        self.aligned_odom_qos_lifespan_sec = float(self.get_parameter('aligned_odom_qos_lifespan_sec').value)
        self.summary_path = Path(str(self.get_parameter('summary_path').value))
        self.actual_path_csv = Path(str(self.get_parameter('actual_path_csv').value))
        ensure_dir(str(self.summary_path.parent))
        ensure_dir(str(self.actual_path_csv.parent))

        self.route_rows = load_route_csv(self.traj_csv)
        if not self.route_rows:
            raise RuntimeError(f'Route csv is empty: {self.traj_csv}')
        self.goal_rows = select_goal_rows(
            self.route_rows,
            spacing_m=self.waypoint_spacing_m,
            publish_intermediate_goals=self.publish_intermediate_goals,
        )
        self.planned_distance_m = path_length_xy([(row[1], row[2]) for row in self.route_rows])

        latched_qos = reliable_qos(1, transient_local=True)
        self.aligned_odom_pub = self.create_publisher(
            Odometry,
            self.aligned_odom_topic,
            reliable_qos(20, lifespan_sec=self.aligned_odom_qos_lifespan_sec),
        )
        self.planned_path_pub = self.create_publisher(NavPath, self.planned_path_topic, latched_qos)
        self.actual_path_pub = self.create_publisher(NavPath, self.actual_path_topic, latched_qos)
        self.goal_pub = self.create_publisher(PoseStamped, self.goal_topic, reliable_qos(10))
        self.status_pub = self.create_publisher(String, self.status_topic, reliable_qos(10))
        self.create_subscription(Odometry, self.raw_odom_topic, self.odom_cb, reliable_qos(50))
        self.timer = self.create_timer(max(0.1, self.publish_period_sec), self.timer_cb)

        self.planned_path_msg = self._build_planned_path_msg()
        self.actual_path_msg = NavPath()
        self.actual_path_msg.header.frame_id = self.frame_id
        self.actual_distance_m = 0.0
        self.actual_rows: List[Tuple[float, float, float, float, float]] = []

        self.route_started = False
        self.route_completed = False
        self.waypoint_index = 0
        self.last_goal_publish_time = None
        self.last_raw_pose: Optional[Tuple[float, float, float]] = None
        self.last_aligned_pose: Optional[Tuple[float, float, float]] = None
        self.start_time = None
        self.last_goal_error_m: Optional[float] = None

        self.alignment_ready = False
        self.raw_start_pose: Optional[Tuple[float, float, float]] = None
        self.map_start_pose = (self.route_rows[0][1], self.route_rows[0][2], self.route_rows[0][3])
        self.yaw_offset = 0.0
        self.summary_written = False
        self.waiting_for_odom_logged = False
        self.shutdown_requested = False
        self.shutdown_reason = 'running'
        self.shutdown_timer: Optional[threading.Timer] = None
        self.route_start_monotonic: Optional[float] = None
        self.last_goal_progress_monotonic: Optional[float] = None
        self.progress_goal_index: Optional[int] = None
        self.best_goal_error_m = float('inf')

        self.publish_static_outputs()
        self.get_logger().info(
            f'Loaded route {self.traj_csv}: path_points={len(self.route_rows)}, '
            f'goal_points={len(self.goal_rows)}, planned_distance={self.planned_distance_m:.2f}m'
        )

    def _build_planned_path_msg(self) -> NavPath:
        msg = NavPath()
        msg.header.frame_id = self.frame_id
        for _, x, y, yaw in self.route_rows:
            pose = PoseStamped()
            pose.header.frame_id = self.frame_id
            pose.pose.position.x = float(x)
            pose.pose.position.y = float(y)
            qx, qy, qz, qw = yaw_to_quaternion(float(yaw))
            pose.pose.orientation.x = qx
            pose.pose.orientation.y = qy
            pose.pose.orientation.z = qz
            pose.pose.orientation.w = qw
            msg.poses.append(pose)
        return msg

    def publish_static_outputs(self) -> None:
        stamp = self.get_clock().now().to_msg()
        self.planned_path_msg.header.stamp = stamp
        for pose in self.planned_path_msg.poses:
            pose.header.stamp = stamp
        self.planned_path_pub.publish(self.planned_path_msg)

    def initialize_alignment(self, msg: Odometry) -> None:
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        self.raw_start_pose = (x, y, yaw)
        self.yaw_offset = self.map_start_pose[2] - yaw
        self.alignment_ready = True
        self.waiting_for_odom_logged = False
        self.start_time = self.get_clock().now()
        now = time.monotonic()
        self.route_start_monotonic = now
        self.last_goal_progress_monotonic = now
        self.get_logger().info(
            f'Aligned raw odom start ({x:.3f}, {y:.3f}, {yaw:.3f}) '
            f'-> route start ({self.map_start_pose[0]:.3f}, {self.map_start_pose[1]:.3f}, {self.map_start_pose[2]:.3f}), '
            f'yaw_offset={self.yaw_offset:.3f} rad'
        )

    def align_pose(self, x: float, y: float, yaw: float) -> Tuple[float, float, float]:
        assert self.raw_start_pose is not None
        dx = x - self.raw_start_pose[0]
        dy = y - self.raw_start_pose[1]
        cos_yaw = math.cos(self.yaw_offset)
        sin_yaw = math.sin(self.yaw_offset)
        map_x = self.map_start_pose[0] + cos_yaw * dx - sin_yaw * dy
        map_y = self.map_start_pose[1] + sin_yaw * dx + cos_yaw * dy
        map_yaw = yaw + self.yaw_offset
        return map_x, map_y, map_yaw

    def build_aligned_odom(self, msg: Odometry, pose_xy_yaw: Tuple[float, float, float]) -> Odometry:
        aligned = Odometry()
        aligned.header.stamp = msg.header.stamp
        aligned.header.frame_id = self.frame_id
        aligned.child_frame_id = msg.child_frame_id or 'base_link'
        aligned.pose.pose.position.x = float(pose_xy_yaw[0])
        aligned.pose.pose.position.y = float(pose_xy_yaw[1])
        aligned.pose.pose.position.z = float(msg.pose.pose.position.z)
        qx, qy, qz, qw = yaw_to_quaternion(float(pose_xy_yaw[2]))
        aligned.pose.pose.orientation.x = qx
        aligned.pose.pose.orientation.y = qy
        aligned.pose.pose.orientation.z = qz
        aligned.pose.pose.orientation.w = qw
        aligned.pose.covariance = list(msg.pose.covariance)
        aligned.twist = msg.twist
        return aligned

    def append_actual_path(self, stamp, pose_xy_yaw: Tuple[float, float, float]) -> None:
        pose = PoseStamped()
        pose.header.stamp = stamp
        pose.header.frame_id = self.frame_id
        pose.pose.position.x = float(pose_xy_yaw[0])
        pose.pose.position.y = float(pose_xy_yaw[1])
        qx, qy, qz, qw = yaw_to_quaternion(float(pose_xy_yaw[2]))
        pose.pose.orientation.x = qx
        pose.pose.orientation.y = qy
        pose.pose.orientation.z = qz
        pose.pose.orientation.w = qw
        self.actual_path_msg.poses.append(pose)

        if self.start_time is None:
            elapsed = 0.0
        else:
            elapsed = (self.get_clock().now() - self.start_time).nanoseconds / 1e9
        self.actual_rows.append((
            elapsed,
            float(pose_xy_yaw[0]),
            float(pose_xy_yaw[1]),
            float(pose_xy_yaw[2]),
            float(self.actual_distance_m),
        ))

    def distance_to_goal(self, pose_xy_yaw: Tuple[float, float, float], goal_row: Tuple[int, float, float, float]) -> float:
        return math.hypot(goal_row[1] - pose_xy_yaw[0], goal_row[2] - pose_xy_yaw[1])

    def current_goal_row(self) -> Optional[Tuple[int, float, float, float]]:
        if self.route_completed or self.waypoint_index >= len(self.goal_rows):
            return None
        return self.goal_rows[self.waypoint_index]

    def publish_goal(self, row: Tuple[int, float, float, float]) -> None:
        msg = PoseStamped()
        msg.header.frame_id = self.frame_id
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = float(row[1])
        msg.pose.position.y = float(row[2])
        qx, qy, qz, qw = yaw_to_quaternion(float(row[3]))
        msg.pose.orientation.x = qx
        msg.pose.orientation.y = qy
        msg.pose.orientation.z = qz
        msg.pose.orientation.w = qw
        self.goal_pub.publish(msg)
        self.last_goal_publish_time = self.get_clock().now()
        self.get_logger().info(
            f'Published goal {self.waypoint_index + 1}/{len(self.goal_rows)} '
            f'-> ({row[1]:.2f}, {row[2]:.2f}, yaw={row[3]:.2f})'
        )

    def advance_route(self, pose_xy_yaw: Tuple[float, float, float]) -> None:
        changed = False
        while not self.route_completed:
            row = self.current_goal_row()
            if row is None:
                self.route_completed = True
                break
            dist = self.distance_to_goal(pose_xy_yaw, row)
            self.last_goal_error_m = dist
            self._note_goal_progress(dist)
            tolerance = self.goal_tolerance_for_index(self.waypoint_index)
            if dist > tolerance:
                break
            changed = True
            self.waypoint_index += 1
            self.progress_goal_index = None
            self.best_goal_error_m = float('inf')
            self.last_goal_progress_monotonic = time.monotonic()
            if self.waypoint_index >= len(self.goal_rows):
                self.route_completed = True
                self.last_goal_error_m = 0.0
                self.shutdown_reason = 'completed'
                self.get_logger().info(
                    f'Route completed: planned={self.planned_distance_m:.2f}m actual={self.actual_distance_m:.2f}m'
                )
                self.write_outputs()
                self.request_shutdown('completed')
                return

        if not self.route_completed and (changed or not self.route_started):
            self.route_started = True
            self.last_goal_progress_monotonic = time.monotonic()
            row = self.current_goal_row()
            if row is not None:
                self.publish_goal(row)

    def goal_tolerance_for_index(self, goal_index: int) -> float:
        if goal_index >= len(self.goal_rows) - 1:
            return self.final_goal_tolerance_m
        return self.waypoint_tolerance_m

    def _note_goal_progress(self, dist: float) -> None:
        now = time.monotonic()
        if self.progress_goal_index != self.waypoint_index:
            self.progress_goal_index = self.waypoint_index
            self.best_goal_error_m = dist
            self.last_goal_progress_monotonic = now
            return
        if dist + 0.05 < self.best_goal_error_m:
            self.best_goal_error_m = dist
            self.last_goal_progress_monotonic = now

    def _should_abort_for_timeout(self) -> Optional[str]:
        if not self.route_started or self.route_completed:
            return None
        now = time.monotonic()
        if self.route_start_monotonic is not None and (now - self.route_start_monotonic) >= self.route_timeout_sec:
            return 'route_timeout'
        if self.last_goal_progress_monotonic is not None and (now - self.last_goal_progress_monotonic) >= self.goal_stall_timeout_sec:
            return 'goal_stall_timeout'
        return None

    def abort_route(self, reason: str) -> None:
        if self.shutdown_requested:
            return
        self.shutdown_reason = reason
        self.get_logger().warn(
            f'Aborting route with reason={reason}. route_completed={self.route_completed} '
            f'goal_index={self.waypoint_index}/{len(self.goal_rows)} '
            f'goal_error_m={self.last_goal_error_m if self.last_goal_error_m is not None else float("nan"):.3f}'
        )
        self.write_outputs()
        self.request_shutdown(reason)

    def odom_cb(self, msg: Odometry) -> None:
        if not self.alignment_ready:
            self.initialize_alignment(msg)

        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        q = msg.pose.pose.orientation
        yaw = quaternion_to_yaw(q.x, q.y, q.z, q.w)
        aligned_pose = self.align_pose(x, y, yaw)
        aligned_odom = self.build_aligned_odom(msg, aligned_pose)
        self.aligned_odom_pub.publish(aligned_odom)

        if self.last_aligned_pose is not None:
            step = math.hypot(aligned_pose[0] - self.last_aligned_pose[0], aligned_pose[1] - self.last_aligned_pose[1])
            self.actual_distance_m += step
        else:
            step = float('inf')

        if self.last_aligned_pose is None or step >= max(1e-4, self.path_sample_dist_m):
            self.append_actual_path(msg.header.stamp, aligned_pose)
            self.actual_path_msg.header.stamp = msg.header.stamp
            self.actual_path_pub.publish(self.actual_path_msg)

        self.last_raw_pose = (x, y, yaw)
        self.last_aligned_pose = aligned_pose
        self.advance_route(aligned_pose)

    def publish_status(self) -> None:
        payload = {
            'traj_csv': self.traj_csv,
            'alignment_ready': self.alignment_ready,
            'route_started': self.route_started,
            'route_completed': self.route_completed,
            'planned_distance_m': round(self.planned_distance_m, 4),
            'actual_distance_m': round(self.actual_distance_m, 4),
            'goal_index': self.waypoint_index,
            'goal_count': len(self.goal_rows),
            'goal_error_m': None if self.last_goal_error_m is None else round(self.last_goal_error_m, 4),
            'goal_topic': self.goal_topic,
            'aligned_odom_topic': self.aligned_odom_topic,
        }
        if self.last_aligned_pose is not None:
            payload['current_pose'] = {
                'x': round(self.last_aligned_pose[0], 4),
                'y': round(self.last_aligned_pose[1], 4),
                'yaw': round(self.last_aligned_pose[2], 4),
            }
        msg = String()
        msg.data = json.dumps(payload, separators=(',', ':'))
        self.status_pub.publish(msg)

    def timer_cb(self) -> None:
        self.publish_static_outputs()
        self.actual_path_msg.header.stamp = self.get_clock().now().to_msg()
        self.actual_path_pub.publish(self.actual_path_msg)
        self.publish_status()

        if not self.alignment_ready:
            if not self.waiting_for_odom_logged:
                self.get_logger().warn(
                    f'Waiting for odometry on {self.raw_odom_topic} before publishing navigation goals.'
                )
                self.waiting_for_odom_logged = True
            return
        if self.route_completed:
            return
        abort_reason = self._should_abort_for_timeout()
        if abort_reason is not None:
            self.abort_route(abort_reason)
            return
        row = self.current_goal_row()
        if row is None:
            return
        if self.last_goal_publish_time is None:
            self.publish_goal(row)
            return
        elapsed = (self.get_clock().now() - self.last_goal_publish_time).nanoseconds / 1e9
        if elapsed >= max(0.2, self.goal_republish_sec):
            self.publish_goal(row)

    def write_outputs(self) -> None:
        if self.summary_written:
            return

        with open(self.actual_path_csv, 'w', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['t_sec', 'x', 'y', 'yaw', 'cumulative_distance_m'])
            writer.writerows(self.actual_rows)

        final_goal = self.route_rows[-1]
        summary = {
            'traj_csv': self.traj_csv,
            'raw_odom_topic': self.raw_odom_topic,
            'aligned_odom_topic': self.aligned_odom_topic,
            'goal_topic': self.goal_topic,
            'route_completed': self.route_completed,
            'termination_reason': self.shutdown_reason,
            'publish_intermediate_goals': self.publish_intermediate_goals,
            'planned_path_points': len(self.route_rows),
            'goal_points': len(self.goal_rows),
            'planned_distance_m': round(self.planned_distance_m, 4),
            'actual_distance_m': round(self.actual_distance_m, 4),
            'final_goal': {
                'x': round(final_goal[1], 4),
                'y': round(final_goal[2], 4),
                'yaw': round(final_goal[3], 4),
            },
            'last_goal_error_m': None if self.last_goal_error_m is None else round(self.last_goal_error_m, 4),
            'waypoint_tolerance_m': round(self.waypoint_tolerance_m, 4),
            'final_goal_tolerance_m': round(self.final_goal_tolerance_m, 4),
            'actual_path_csv': str(self.actual_path_csv),
        }
        if self.raw_start_pose is not None:
            summary['raw_start_pose'] = {
                'x': round(self.raw_start_pose[0], 4),
                'y': round(self.raw_start_pose[1], 4),
                'yaw': round(self.raw_start_pose[2], 4),
            }
        summary['map_start_pose'] = {
            'x': round(self.map_start_pose[0], 4),
            'y': round(self.map_start_pose[1], 4),
            'yaw': round(self.map_start_pose[2], 4),
        }
        summary['yaw_offset_rad'] = round(self.yaw_offset, 6)
        save_json(str(self.summary_path), summary)
        self.summary_written = True
        self.get_logger().info(
            f'Wrote route outputs: summary={self.summary_path} actual_path={self.actual_path_csv}'
        )

    def request_shutdown(self, reason: str) -> None:
        if not self.shutdown_on_completion or self.shutdown_requested:
            return
        self.shutdown_requested = True
        self.shutdown_reason = reason
        delay = max(0.05, self.shutdown_delay_sec)
        self.shutdown_timer = threading.Timer(delay, self.shutdown_cb)
        self.shutdown_timer.daemon = True
        self.shutdown_timer.start()
        self.get_logger().info(
            f'Route manager scheduled forced exit in {delay:.2f}s with reason={reason}.'
        )

    def shutdown_cb(self) -> None:
        timer = self.shutdown_timer
        self.shutdown_timer = None
        if timer is not None:
            timer.cancel()
        try:
            self.write_outputs()
        except Exception as exc:
            try:
                self.get_logger().warn(f'Failed to finalize outputs before exit: {exc}')
            except Exception:
                pass
        try:
            self.get_logger().info(
                f'trav_route_manager forcing process exit with reason={self.shutdown_reason}'
            )
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        except Exception:
            pass
        os._exit(0)

    def destroy_node(self) -> bool:
        try:
            self.write_outputs()
        except Exception as exc:
            self.get_logger().warn(f'Failed to write route outputs on shutdown: {exc}')
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = TravRouteManagerNode()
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

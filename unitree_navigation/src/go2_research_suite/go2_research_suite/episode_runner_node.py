import json
import math
from pathlib import Path
from typing import List, Optional, Tuple

import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from std_msgs.msg import String

from .common import load_goals_file, random_rng, reliable_qos, resolve_benchmark_file, save_json
from .plot_metrics import main as plot_metrics_main


class EpisodeRunnerNode(Node):
    def __init__(self):
        super().__init__('episode_runner_node')
        self.declare_parameter('num_episodes', 20)
        self.declare_parameter('seed', 0)
        self.declare_parameter('goals_mode', 'random')
        self.declare_parameter('goals_file', '')
        self.declare_parameter('benchmark_name', 'simple_benchmark')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('map_topic', '/rtabmap/grid_prob_map')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('min_goal_dist_m', 1.0)
        self.declare_parameter('goal_clearance_cells', 2)
        self.declare_parameter('out_dir', str(Path.home() / 'runs' / 'go2_research'))
        self.declare_parameter('auto_plot', True)

        self.num_episodes = int(self.get_parameter('num_episodes').value)
        self.seed = int(self.get_parameter('seed').value)
        self.goals_mode = str(self.get_parameter('goals_mode').value)
        self.goals_file = str(self.get_parameter('goals_file').value)
        self.benchmark_name = str(self.get_parameter('benchmark_name').value)
        self.goal_topic = str(self.get_parameter('goal_topic').value)
        self.map_topic = str(self.get_parameter('map_topic').value)
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.goal_min_distance = float(self.get_parameter('min_goal_dist_m').value)
        self.goal_clearance_cells = int(self.get_parameter('goal_clearance_cells').value)
        self.out_dir = str(self.get_parameter('out_dir').value)
        self.auto_plot = bool(self.get_parameter('auto_plot').value)

        self.pub = self.create_publisher(PoseStamped, self.goal_topic, reliable_qos(10))
        self.create_subscription(OccupancyGrid, self.map_topic, self.map_cb, reliable_qos(5))
        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, reliable_qos(10))
        self.create_subscription(String, '/episode_event', self.event_cb, reliable_qos(20))
        self.timer = self.create_timer(1.0, self.tick)
        self.shutdown_timer = None

        self.map_msg: Optional[OccupancyGrid] = None
        self.odom_msg: Optional[Odometry] = None
        self.pending_goals: List[Tuple[float, float]] = []
        self.current_episode = 0
        self.waiting_for_completion = False
        self.finished = False
        self.plots_generated = False
        self.rng = random_rng(self.seed)
        self.prepare_goals()

    def prepare_goals(self) -> None:
        if self.goals_mode == 'file':
            if not self.goals_file:
                raise RuntimeError('goals_mode=file requires goals_file')
            self.pending_goals = load_goals_file(self.goals_file)
        elif self.goals_mode == 'benchmark':
            goals_path = resolve_benchmark_file(self.benchmark_name)
            self.pending_goals = load_goals_file(goals_path)
        else:
            self.pending_goals = []

    def map_cb(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg

    def odom_cb(self, msg: Odometry) -> None:
        self.odom_msg = msg

    def event_cb(self, msg: String) -> None:
        try:
            event = json.loads(msg.data)
        except json.JSONDecodeError:
            return
        if event.get('state') == 'completed':
            self.waiting_for_completion = False
            self.current_episode = int(event.get('episode', self.current_episode))
            if self.current_episode >= self.num_episodes:
                self.finish_run()

    def tick(self) -> None:
        if self.finished or self.waiting_for_completion or self.map_msg is None or self.odom_msg is None:
            return
        if self.current_episode >= self.num_episodes:
            self.finish_run()
            return

        if self.goals_mode == 'random':
            goal = self.sample_random_goal()
        else:
            if not self.pending_goals:
                self.finish_run()
                return
            goal = self.pending_goals[self.current_episode % len(self.pending_goals)]
        if goal is None:
            self.get_logger().warn('failed to sample a valid goal, retrying')
            return

        msg = PoseStamped()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.pose.position.x = float(goal[0])
        msg.pose.position.y = float(goal[1])
        msg.pose.orientation.w = 1.0
        self.pub.publish(msg)
        self.waiting_for_completion = True
        self.get_logger().info(f'published episode {self.current_episode + 1} goal: {goal}')

    def finish_run(self) -> None:
        if self.finished:
            return
        self.finished = True
        save_json(str(Path(self.out_dir) / 'runner_summary.json'), {
            'episodes': self.current_episode,
            'goals_mode': self.goals_mode,
            'benchmark_name': self.benchmark_name,
        })
        if self.auto_plot and not self.plots_generated:
            plot_metrics_main([self.out_dir])
            self.plots_generated = True
        if self.shutdown_timer is None:
            self.shutdown_timer = self.create_timer(0.5, self.request_shutdown)
        self.get_logger().info(f'completed {self.current_episode} episodes')

    def request_shutdown(self) -> None:
        if self.shutdown_timer is not None:
            self.shutdown_timer.cancel()
            self.shutdown_timer = None
        if rclpy.ok():
            self.get_logger().info('episode runner requesting clean shutdown')
            rclpy.shutdown()

    def sample_random_goal(self) -> Optional[Tuple[float, float]]:
        assert self.map_msg is not None
        assert self.odom_msg is not None
        width = self.map_msg.info.width
        height = self.map_msg.info.height
        res = self.map_msg.info.resolution
        ox = self.map_msg.info.origin.position.x
        oy = self.map_msg.info.origin.position.y
        sx = float(self.odom_msg.pose.pose.position.x)
        sy = float(self.odom_msg.pose.pose.position.y)
        for _ in range(500):
            gx = self.rng.randrange(self.goal_clearance_cells, width - self.goal_clearance_cells)
            gy = self.rng.randrange(self.goal_clearance_cells, height - self.goal_clearance_cells)
            idx = gy * width + gx
            if self.map_msg.data[idx] != 0:
                continue
            if not self.neighborhood_free(gx, gy):
                continue
            wx = ox + (gx + 0.5) * res
            wy = oy + (gy + 0.5) * res
            if math.hypot(wx - sx, wy - sy) < self.goal_min_distance:
                continue
            return wx, wy
        return None

    def neighborhood_free(self, gx: int, gy: int) -> bool:
        width = self.map_msg.info.width
        height = self.map_msg.info.height
        for y in range(gy - self.goal_clearance_cells, gy + self.goal_clearance_cells + 1):
            for x in range(gx - self.goal_clearance_cells, gx + self.goal_clearance_cells + 1):
                if x < 0 or y < 0 or x >= width or y >= height:
                    return False
                if self.map_msg.data[y * width + x] != 0:
                    return False
        return True


def main() -> None:
    rclpy.init()
    node = EpisodeRunnerNode()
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

import rclpy
from rclpy.node import Node
from nav_msgs.msg import OccupancyGrid
from geometry_msgs.msg import PoseStamped
from std_msgs.msg import String
import random
import yaml
import math

class EpisodeRunnerNode(Node):
    def __init__(self):
        super().__init__('episode_runner')
        self.declare_parameter('num_episodes', 20)
        self.declare_parameter('seed', 0)
        self.declare_parameter('goals_mode', 'random')
        self.declare_parameter('goals_file', '')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('min_goal_dist_m', 1.0)
        self.num_episodes = self.get_parameter('num_episodes').value
        random.seed(self.get_parameter('seed').value)
        self.goals_mode = self.get_parameter('goals_mode').value
        self.goals_file = self.get_parameter('goals_file').value
        self.goal_topic = self.get_parameter('goal_topic').value
        self.min_dist = self.get_parameter('min_goal_dist_m').value
        self.sub_map = self.create_subscription(OccupancyGrid, '/map', self.map_callback, 10)
        self.sub_end = self.create_subscription(String, '/episode_end', self.end_callback, 10)
        self.pub_goal = self.create_publisher(PoseStamped, self.goal_topic, 10)
        self.map = None
        self.start_pose = None
        self.goals = []
        self.current_episode = 0
        if self.goals_mode == 'file' and self.goals_file:
            with open(self.goals_file, 'r') as f:
                self.goals = yaml.safe_load(f)['goals']
        self.timer = self.create_timer(1.0, self.check_start)

    def map_callback(self, msg):
        self.map = msg

    def check_start(self):
        if self.map and self.current_episode < self.num_episodes:
            self.run_episode()

    def run_episode(self):
        goal = self.sample_goal()
        msg = PoseStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'
        msg.pose.position.x = goal[0]
        msg.pose.position.y = goal[1]
        msg.pose.orientation.w = 1.0
        self.pub_goal.publish(msg)
        self.current_episode += 1

    def sample_goal(self):
        if self.goals_mode == 'file':
            return self.goals[self.current_episode % len(self.goals)]
        width = self.map.info.width
        height = self.map.info.height
        resolution = self.map.info.resolution
        origin_x = self.map.info.origin.position.x
        origin_y = self.map.info.origin.position.y
        free_cells = []
        for i in range(len(self.map.data)):
            if self.map.data[i] < 50 and self.map.data[i] != -1:
                ix = i % width
                iy = i // width
                x = ix * resolution + origin_x
                y = iy * resolution + origin_y
                if ix > 5 and ix < width-5 and iy > 5 and iy < height-5:
                    free_cells.append((x, y))
        if not free_cells:
            return (0, 0)
        goal = random.choice(free_cells)
        if self.start_pose:
            dx = goal[0] - self.start_pose[0]
            dy = goal[1] - self.start_pose[1]
            if math.sqrt(dx**2 + dy**2) < self.min_dist:
                return self.sample_goal()
        return goal

    def end_callback(self, msg):
        self.get_logger().info(f'Episode {self.current_episode} ended: {msg.data}')
        if self.current_episode >= self.num_episodes:
            self.get_logger().info('All episodes done')

def main(args=None):
    rclpy.init(args=args)
    node = EpisodeRunnerNode()
    rclpy.spin(node)
    rclpy.shutdown()
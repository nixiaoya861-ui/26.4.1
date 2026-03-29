import rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry, OccupancyGrid
from geometry_msgs.msg import PoseStamped, Twist
from std_msgs.msg import String
import math
import os
import json
import csv
from datetime import datetime
import numpy as np

class MetricsLoggerNode(Node):
    def __init__(self):
        super().__init__('metrics_logger')
        self.declare_parameter('out_dir', '~/runs/go2_research/' + datetime.now().strftime('%Y%m%d_%H%M%S'))
        self.declare_parameter('episode_timeout_sec', 120.0)
        self.declare_parameter('goal_tolerance_m', 0.2)
        self.declare_parameter('robot_radius_m', 0.25)
        self.declare_parameter('collision_occ_threshold', 50)
        self.declare_parameter('log_hz', 10)
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('goal_topic', '/goal_pose')
        self.declare_parameter('cmd_vel_topic', '/cmd_vel')
        self.out_dir = os.path.expanduser(self.get_parameter('out_dir').value)
        os.makedirs(self.out_dir, exist_ok=True)
        self.timeout = self.get_parameter('episode_timeout_sec').value
        self.tolerance = self.get_parameter('goal_tolerance_m').value
        self.radius = self.get_parameter('robot_radius_m').value
        self.thresh = self.get_parameter('collision_occ_threshold').value
        self.log_hz = self.get_parameter('log_hz').value
        self.sub_odom = self.create_subscription(Odometry, self.get_parameter('odom_topic').value, self.odom_callback, 10)
        self.sub_goal = self.create_subscription(PoseStamped, self.get_parameter('goal_topic').value, self.goal_callback, 10)
        self.sub_map = self.create_subscription(OccupancyGrid, self.get_parameter('map_topic').value, self.map_callback, 10)
        self.sub_cmd = self.create_subscription(Twist, self.get_parameter('cmd_vel_topic').value, self.cmd_callback, 10)
        self.pub_end = self.create_publisher(String, '/episode_end', 10)
        self.map = None
        self.goal = None
        self.episode_active = False
        self.start_time = None
        self.traj = []
        self.vels = []
        self.cmd_vels = []
        self.min_clearance = float('inf')
        self.stop_count = 0
        self.last_pose = None
        self.path_length = 0.0
        self.timer = self.create_timer(1.0 / self.log_hz, self.log_callback)

    def map_callback(self, msg):
        self.map = msg

    def goal_callback(self, msg):
        self.goal = msg.pose
        self.start_episode()

    def odom_callback(self, msg):
        if not self.episode_active:
            return
        pose = msg.pose.pose
        vel = msg.twist.twist.linear.x
        self.vels.append(vel)
        x, y = pose.position.x, pose.position.y
        if self.last_pose:
            dx = x - self.last_pose[0]
            dy = y - self.last_pose[1]
            self.path_length += math.sqrt(dx**2 + dy**2)
        self.last_pose = (x, y)
        yaw = math.atan2(2*pose.orientation.z*pose.orientation.w, 1-2*pose.orientation.z**2)
        self.traj.append((msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, x, y, yaw))
        if self.check_collision(pose):
            self.end_episode('collision')
        if self.check_success(pose):
            self.end_episode('success')
        clearance = self.compute_clearance(pose)
        if clearance < self.min_clearance:
            self.min_clearance = clearance

    def cmd_callback(self, msg):
        if not self.episode_active:
            return
        speed = math.sqrt(msg.linear.x**2 + msg.angular.z**2)
        if speed < 0.01:
            self.stop_count += 1
        self.cmd_vels.append(speed)

    def log_callback(self):
        if self.episode_active and (self.get_clock().now().to_msg().sec - self.start_time) > self.timeout:
            self.end_episode('timeout')

    def start_episode(self):
        self.episode_active = True
        self.start_time = self.get_clock().now().to_msg().sec
        self.traj = []
        self.vels = []
        self.cmd_vels = []
        self.min_clearance = float('inf')
        self.stop_count = 0
        self.last_pose = None
        self.path_length = 0.0

    def end_episode(self, reason):
        if not self.episode_active:
            return
        self.episode_active = False
        time_to_goal = self.get_clock().now().to_msg().sec - self.start_time
        success = 1 if reason == 'success' else 0
        collision = 1 if reason == 'collision' else 0
        avg_speed = np.mean(self.vels) if self.vels else 0
        csv_file = os.path.join(self.out_dir, 'metrics.csv')
        file_exists = os.path.isfile(csv_file)
        with open(csv_file, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow(['success', 'collision', 'time_to_goal_sec', 'path_length_m', 'min_clearance_m', 'avg_speed_mps', 'stop_count'])
            writer.writerow([success, collision, time_to_goal, self.path_length, self.min_clearance, avg_speed, self.stop_count])
        config = {
            'episode_timeout_sec': self.timeout,
            'goal_tolerance_m': self.tolerance,
            'robot_radius_m': self.radius,
            'collision_occ_threshold': self.thresh,
            'log_hz': self.log_hz,
        }
        with open(os.path.join(self.out_dir, 'config.json'), 'w') as f:
            json.dump(config, f)
        with open(os.path.join(self.out_dir, f'traj_episode_{len(self.traj)}.csv'), 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['time', 'x', 'y', 'yaw'])
            writer.writerows(self.traj)
        msg = String()
        msg.data = reason
        self.pub_end.publish(msg)

    def check_collision(self, pose):
        if not self.map:
            return False
        x, y = pose.position.x, pose.position.y
        origin_x = self.map.info.origin.position.x
        origin_y = self.map.info.origin.position.y
        resolution = self.map.info.resolution
        width = self.map.info.width
        height = self.map.info.height
        for dx in np.arange(-self.radius, self.radius, resolution):
            for dy in np.arange(-self.radius, self.radius, resolution):
                if dx**2 + dy**2 > self.radius**2:
                    continue
                px = x + dx
                py = y + dy
                ix = int((px - origin_x) / resolution)
                iy = int((py - origin_y) / resolution)
                if 0 <= ix < width and 0 <= iy < height:
                    idx = iy * width + ix
                    if self.map.data[idx] >= self.thresh:
                        return True
        return False

    def check_success(self, pose):
        if not self.goal:
            return False
        dx = pose.position.x - self.goal.position.x
        dy = pose.position.y - self.goal.position.y
        return math.sqrt(dx**2 + dy**2) < self.tolerance

    def compute_clearance(self, pose):
        if not self.map:
            return float('inf')
        x, y = pose.position.x, pose.position.y
        origin_x = self.map.info.origin.position.x
        origin_y = self.map.info.origin.position.y
        resolution = self.map.info.resolution
        width = self.map.info.width
        height = self.map.info.height
        min_dist = float('inf')
        for i in range(len(self.map.data)):
            if self.map.data[i] >= self.thresh:
                ix = i % width
                iy = i // width
                px = ix * resolution + origin_x
                py = iy * resolution + origin_y
                dist = math.sqrt((px - x)**2 + (py - y)**2)
                if dist < min_dist:
                    min_dist = dist
        return min_dist

def main(args=None):
    rclpy.init(args=args)
    node = MetricsLoggerNode()
    rclpy.spin(node)
    rclpy.shutdown()
import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import OccupancyGrid, Path as NavPath
from rclpy.node import Node
from sensor_msgs.msg import Image

from .common import reliable_qos, sensor_qos


def bgr_to_ros_image(frame: np.ndarray, stamp, frame_id: str) -> Image:
    msg = Image()
    msg.header.stamp = stamp
    msg.header.frame_id = frame_id
    msg.height = int(frame.shape[0])
    msg.width = int(frame.shape[1])
    msg.encoding = 'bgr8'
    msg.is_bigendian = False
    msg.step = int(frame.shape[1] * 3)
    msg.data = frame.tobytes()
    return msg


def path_length(path_msg: Optional[NavPath]) -> float:
    if path_msg is None or len(path_msg.poses) < 2:
        return 0.0
    total = 0.0
    for prev_pose, cur_pose in zip(path_msg.poses, path_msg.poses[1:]):
        total += math.hypot(
            float(cur_pose.pose.position.x) - float(prev_pose.pose.position.x),
            float(cur_pose.pose.position.y) - float(prev_pose.pose.position.y),
        )
    return total


class TravMapOverlayNode(Node):
    def __init__(self) -> None:
        super().__init__('trav_map_overlay_node')
        self.declare_parameter('map_topic', '/rtabmap/grid_prob_map')
        self.declare_parameter('planned_path_topic', '/trav_nav/planned_path')
        self.declare_parameter('actual_path_topic', '/trav_nav/actual_path')
        self.declare_parameter('current_goal_topic', '/goal_pose')
        self.declare_parameter('overlay_image_topic', '/trav_nav/global_map_overlay')
        self.declare_parameter('output_png', '/tmp/trav_map_go2_overlay.png')
        self.declare_parameter('render_period_sec', 1.0)

        self.map_topic = str(self.get_parameter('map_topic').value)
        self.planned_path_topic = str(self.get_parameter('planned_path_topic').value)
        self.actual_path_topic = str(self.get_parameter('actual_path_topic').value)
        self.current_goal_topic = str(self.get_parameter('current_goal_topic').value)
        self.overlay_image_topic = str(self.get_parameter('overlay_image_topic').value)
        self.output_png = Path(str(self.get_parameter('output_png').value))
        self.render_period_sec = float(self.get_parameter('render_period_sec').value)
        self.output_png.parent.mkdir(parents=True, exist_ok=True)

        self.map_msg: Optional[OccupancyGrid] = None
        self.planned_path_msg: Optional[NavPath] = None
        self.actual_path_msg: Optional[NavPath] = None
        self.current_goal_msg: Optional[PoseStamped] = None

        self.image_pub = self.create_publisher(Image, self.overlay_image_topic, sensor_qos(5))
        self.create_subscription(OccupancyGrid, self.map_topic, self.map_cb, reliable_qos(10))
        self.create_subscription(NavPath, self.planned_path_topic, self.planned_cb, reliable_qos(10))
        self.create_subscription(NavPath, self.actual_path_topic, self.actual_cb, reliable_qos(10))
        self.create_subscription(PoseStamped, self.current_goal_topic, self.goal_cb, reliable_qos(10))
        self.timer = self.create_timer(max(0.2, self.render_period_sec), self.timer_cb)

    def map_cb(self, msg: OccupancyGrid) -> None:
        self.map_msg = msg

    def planned_cb(self, msg: NavPath) -> None:
        self.planned_path_msg = msg

    def actual_cb(self, msg: NavPath) -> None:
        self.actual_path_msg = msg

    def goal_cb(self, msg: PoseStamped) -> None:
        self.current_goal_msg = msg

    def world_to_pixel(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        if self.map_msg is None:
            return None
        res = float(self.map_msg.info.resolution)
        ox = float(self.map_msg.info.origin.position.x)
        oy = float(self.map_msg.info.origin.position.y)
        width = int(self.map_msg.info.width)
        height = int(self.map_msg.info.height)
        gx = int(math.floor((x - ox) / res))
        gy = int(math.floor((y - oy) / res))
        if gx < 0 or gy < 0 or gx >= width or gy >= height:
            return None
        return gx, height - 1 - gy

    def colorize_map(self) -> Optional[np.ndarray]:
        if self.map_msg is None:
            return None
        width = int(self.map_msg.info.width)
        height = int(self.map_msg.info.height)
        expected = width * height
        raw = list(self.map_msg.data[:expected])
        if len(raw) < expected:
            raw.extend([-1] * (expected - len(raw)))
        grid = np.asarray(raw, dtype=np.int16).reshape((height, width))
        grid = np.flipud(grid)

        image = np.full((height, width, 3), (50, 50, 50), dtype=np.uint8)
        image[grid == 0] = (236, 239, 243)
        image[grid > 50] = (35, 35, 35)
        return image

    def draw_path(self, image: np.ndarray, path_msg: Optional[NavPath], color: Tuple[int, int, int], thickness: int) -> None:
        if path_msg is None or len(path_msg.poses) < 1:
            return
        points = []
        for pose in path_msg.poses:
            pixel = self.world_to_pixel(float(pose.pose.position.x), float(pose.pose.position.y))
            if pixel is not None:
                points.append(pixel)
        for a, b in zip(points, points[1:]):
            cv2.line(image, a, b, color, thickness, cv2.LINE_AA)
        for point in points[:: max(1, len(points) // 40 or 1)]:
            cv2.circle(image, point, max(1, thickness), color, -1, lineType=cv2.LINE_AA)

    def draw_marker(self, image: np.ndarray, pose: Optional[PoseStamped], color: Tuple[int, int, int], radius: int) -> None:
        if pose is None:
            return
        pixel = self.world_to_pixel(float(pose.pose.position.x), float(pose.pose.position.y))
        if pixel is not None:
            cv2.circle(image, pixel, radius, color, -1, lineType=cv2.LINE_AA)

    def draw_start_goal(self, image: np.ndarray) -> None:
        if self.planned_path_msg is None or not self.planned_path_msg.poses:
            return
        start = self.planned_path_msg.poses[0]
        goal = self.planned_path_msg.poses[-1]
        self.draw_marker(image, start, (60, 200, 90), 5)
        self.draw_marker(image, goal, (50, 70, 230), 5)

    def draw_current_robot(self, image: np.ndarray) -> None:
        if self.actual_path_msg is None or not self.actual_path_msg.poses:
            return
        self.draw_marker(image, self.actual_path_msg.poses[-1], (255, 200, 40), 5)

    def render_overlay(self) -> Optional[np.ndarray]:
        image = self.colorize_map()
        if image is None:
            return None

        self.draw_path(image, self.planned_path_msg, (255, 150, 40), 2)
        self.draw_path(image, self.actual_path_msg, (40, 180, 255), 2)
        self.draw_start_goal(image)
        self.draw_current_robot(image)
        self.draw_marker(image, self.current_goal_msg, (80, 80, 240), 6)

        planned_m = path_length(self.planned_path_msg)
        actual_m = path_length(self.actual_path_msg)
        lines = [
            'trav_mapping global map',
            f'planned={planned_m:.2f}m',
            f'actual={actual_m:.2f}m',
            'orange=planned blue=actual green=start red=goal',
        ]
        y = 26
        for line in lines:
            cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2, cv2.LINE_AA)
            y += 22
        return image

    def timer_cb(self) -> None:
        image = self.render_overlay()
        if image is None:
            return
        cv2.imwrite(str(self.output_png), image)
        stamp = self.get_clock().now().to_msg()
        self.image_pub.publish(bgr_to_ros_image(image, stamp, 'map'))


def main() -> None:
    rclpy.init()
    node = TravMapOverlayNode()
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

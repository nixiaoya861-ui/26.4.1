#!/usr/bin/env python3
import math
from typing import List, Optional, Tuple

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Point, TransformStamped
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from tf2_ros import TransformBroadcaster
from visualization_msgs.msg import Marker, MarkerArray

from .common import reliable_qos, sensor_qos, yaw_to_quaternion


def ros_image_to_bgr(msg: Image) -> Optional[np.ndarray]:
    if msg.height <= 0 or msg.width <= 0:
        return None
    if msg.encoding not in ('bgr8', 'rgb8', 'mono8'):
        return None
    channels = 1 if msg.encoding == 'mono8' else 3
    expected = msg.height * msg.width * channels
    if len(msg.data) < expected:
        return None
    arr = np.frombuffer(msg.data, dtype=np.uint8)
    if channels == 1:
        frame = np.reshape(arr[: msg.height * msg.width], (msg.height, msg.width))
        return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
    frame = np.reshape(arr[:expected], (msg.height, msg.width, channels))
    if msg.encoding == 'rgb8':
        frame = frame[:, :, ::-1]
    return frame.copy()


def quaternion_to_yaw(x: float, y: float, z: float, w: float) -> float:
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(siny_cosp, cosy_cosp)


class VideoMapLocalizer(Node):
    def __init__(self) -> None:
        super().__init__('video_map_localizer')
        self.declare_parameter('image_topic', '/camera/color/image_aug')
        self.declare_parameter('camera_info_topic', '/camera/color/camera_info')
        self.declare_parameter('map_topic', '/rtabmap/grid_prob_map')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('obstacle_marker_topic', '/video_map/obstacle_markers')
        self.declare_parameter('map_size_m', 40.0)
        self.declare_parameter('resolution', 0.1)
        self.declare_parameter('origin_x', -20.0)
        self.declare_parameter('origin_y', -20.0)
        self.declare_parameter('occupied_thresh', 55)
        self.declare_parameter('free_confidence_decay', 0.98)
        self.declare_parameter('occ_confidence_decay', 0.995)
        self.declare_parameter('free_increment', 0.35)
        self.declare_parameter('occ_increment', 0.6)
        self.declare_parameter('odom_frame', 'odom')
        self.declare_parameter('base_frame', 'base_link')
        self.declare_parameter('publish_debug_markers', True)
        self.declare_parameter('default_fx', 700.0)
        self.declare_parameter('default_fy', 700.0)
        self.declare_parameter('default_cx', 0.0)
        self.declare_parameter('default_cy', 0.0)
        self.declare_parameter('ground_patch_ratio', 0.18)
        self.declare_parameter('ground_color_thresh', 28.0)
        self.declare_parameter('edge_dilate_iter', 2)
        self.declare_parameter('lower_crop_ratio', 0.45)
        self.declare_parameter('bev_width_cells', 80)
        self.declare_parameter('bev_height_cells', 100)
        self.declare_parameter('bev_forward_m', 10.0)
        self.declare_parameter('bev_half_width_m', 4.0)
        self.declare_parameter('src_top_y_ratio', 0.58)
        self.declare_parameter('src_top_half_width_ratio', 0.14)
        self.declare_parameter('src_bottom_half_width_ratio', 0.48)
        self.declare_parameter('max_translation_m_per_frame', 0.35)
        self.declare_parameter('max_yaw_per_frame_deg', 10.0)
        self.declare_parameter('min_phase_response', 0.02)
        self.declare_parameter('orb_features', 500)
        self.declare_parameter('min_orb_matches', 20)
        self.declare_parameter('yaw_gain', 0.7)
        self.declare_parameter('initial_x', 1.0)
        self.declare_parameter('initial_y', 1.0)
        self.declare_parameter('initial_yaw', 0.0)
        self.declare_parameter('queue_size', 20)
        self.declare_parameter('image_qos_lifespan_sec', 0.5)
        self.declare_parameter('odom_qos_lifespan_sec', 0.5)

        self.image_topic = str(self.get_parameter('image_topic').value)
        self.camera_info_topic = str(self.get_parameter('camera_info_topic').value)
        self.map_topic = str(self.get_parameter('map_topic').value)
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.obstacle_marker_topic = str(self.get_parameter('obstacle_marker_topic').value)
        self.map_size_m = float(self.get_parameter('map_size_m').value)
        self.resolution = float(self.get_parameter('resolution').value)
        self.origin_x = float(self.get_parameter('origin_x').value)
        self.origin_y = float(self.get_parameter('origin_y').value)
        self.occupied_thresh = int(self.get_parameter('occupied_thresh').value)
        self.free_decay = float(self.get_parameter('free_confidence_decay').value)
        self.occ_decay = float(self.get_parameter('occ_confidence_decay').value)
        self.free_increment = float(self.get_parameter('free_increment').value)
        self.occ_increment = float(self.get_parameter('occ_increment').value)
        self.odom_frame = str(self.get_parameter('odom_frame').value)
        self.base_frame = str(self.get_parameter('base_frame').value)
        self.publish_debug_markers = bool(self.get_parameter('publish_debug_markers').value)
        self.default_fx = float(self.get_parameter('default_fx').value)
        self.default_fy = float(self.get_parameter('default_fy').value)
        self.default_cx = float(self.get_parameter('default_cx').value)
        self.default_cy = float(self.get_parameter('default_cy').value)
        self.ground_patch_ratio = float(self.get_parameter('ground_patch_ratio').value)
        self.ground_color_thresh = float(self.get_parameter('ground_color_thresh').value)
        self.edge_dilate_iter = int(self.get_parameter('edge_dilate_iter').value)
        self.lower_crop_ratio = float(self.get_parameter('lower_crop_ratio').value)
        self.bev_width_cells = max(20, int(self.get_parameter('bev_width_cells').value))
        self.bev_height_cells = max(20, int(self.get_parameter('bev_height_cells').value))
        self.bev_forward_m = float(self.get_parameter('bev_forward_m').value)
        self.bev_half_width_m = float(self.get_parameter('bev_half_width_m').value)
        self.src_top_y_ratio = float(self.get_parameter('src_top_y_ratio').value)
        self.src_top_half_width_ratio = float(self.get_parameter('src_top_half_width_ratio').value)
        self.src_bottom_half_width_ratio = float(self.get_parameter('src_bottom_half_width_ratio').value)
        self.max_translation_m = float(self.get_parameter('max_translation_m_per_frame').value)
        self.max_yaw_per_frame = math.radians(float(self.get_parameter('max_yaw_per_frame_deg').value))
        self.min_phase_response = float(self.get_parameter('min_phase_response').value)
        self.orb_features = int(self.get_parameter('orb_features').value)
        self.min_orb_matches = int(self.get_parameter('min_orb_matches').value)
        self.yaw_gain = float(self.get_parameter('yaw_gain').value)
        self.queue_size = max(1, int(self.get_parameter('queue_size').value))
        self.image_qos_lifespan_sec = float(self.get_parameter('image_qos_lifespan_sec').value)
        self.odom_qos_lifespan_sec = float(self.get_parameter('odom_qos_lifespan_sec').value)

        self.width = max(1, int(round(self.map_size_m / max(self.resolution, 1e-6))))
        self.height = self.width
        self.free_score = np.zeros((self.height, self.width), dtype=np.float32)
        self.occ_score = np.zeros((self.height, self.width), dtype=np.float32)

        self.pose_x = float(self.get_parameter('initial_x').value)
        self.pose_y = float(self.get_parameter('initial_y').value)
        self.pose_yaw = float(self.get_parameter('initial_yaw').value)
        self.last_stamp = None
        self.last_pose_x = self.pose_x
        self.last_pose_y = self.pose_y
        self.last_pose_yaw = self.pose_yaw

        self.camera_info_msg: Optional[CameraInfo] = None
        self.prev_bev: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.prev_stamp = None
        self.orb = cv2.ORB_create(nfeatures=self.orb_features)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

        self.map_pub = self.create_publisher(OccupancyGrid, self.map_topic, reliable_qos(1, transient_local=True))
        self.odom_pub = self.create_publisher(
            Odometry,
            self.odom_topic,
            reliable_qos(20, lifespan_sec=self.odom_qos_lifespan_sec),
        )
        self.marker_pub = self.create_publisher(MarkerArray, self.obstacle_marker_topic, reliable_qos(10))
        self.tf_pub = TransformBroadcaster(self)

        self.create_subscription(Image, self.image_topic, self.image_cb, sensor_qos(5))
        self.create_subscription(CameraInfo, self.camera_info_topic, self.camera_info_cb, sensor_qos(5))
        self.get_logger().info(
            f'Video map localizer listening on {self.image_topic}, publishing {self.map_topic} and {self.odom_topic}, '
            f'image_qos_lifespan_sec={self.image_qos_lifespan_sec:.2f}, '
            f'odom_qos_lifespan_sec={self.odom_qos_lifespan_sec:.2f}'
        )

    def camera_info_cb(self, msg: CameraInfo) -> None:
        self.camera_info_msg = msg

    def intrinsics(self, width: int, height: int) -> Tuple[float, float, float, float]:
        if self.camera_info_msg is not None and len(self.camera_info_msg.k) >= 9:
            return (
                float(self.camera_info_msg.k[0]),
                float(self.camera_info_msg.k[4]),
                float(self.camera_info_msg.k[2]),
                float(self.camera_info_msg.k[5]),
            )
        cx = self.default_cx if self.default_cx > 0.0 else width * 0.5
        cy = self.default_cy if self.default_cy > 0.0 else height * 0.5
        return self.default_fx, self.default_fy, cx, cy

    def build_bev_masks(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        height, width = frame.shape[:2]
        lower_start = int(round(height * self.lower_crop_ratio))
        roi = frame[lower_start:, :]
        if roi.size == 0:
            return np.zeros((self.bev_height_cells, self.bev_width_cells), dtype=np.uint8), np.zeros((self.bev_height_cells, self.bev_width_cells), dtype=np.uint8)

        lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
        patch_h = max(4, int(round(roi.shape[0] * self.ground_patch_ratio)))
        patch_w = max(6, int(round(roi.shape[1] * self.ground_patch_ratio)))
        cx = roi.shape[1] // 2
        patch = lab[max(0, roi.shape[0] - patch_h): roi.shape[0], max(0, cx - patch_w // 2): min(roi.shape[1], cx + patch_w // 2)]
        ground_mean = np.mean(patch.reshape(-1, 3), axis=0)
        dist = np.linalg.norm(lab.astype(np.float32) - ground_mean.astype(np.float32), axis=2)
        floor_mask = (dist < self.ground_color_thresh).astype(np.uint8) * 255
        floor_mask = cv2.medianBlur(floor_mask, 5)
        floor_mask = cv2.morphologyEx(floor_mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 60, 150)
        if self.edge_dilate_iter > 0:
            edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=self.edge_dilate_iter)
        obstacle_mask = cv2.bitwise_and(cv2.bitwise_not(floor_mask), cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)[1])
        obstacle_mask = cv2.bitwise_or(obstacle_mask, edges)
        obstacle_mask = cv2.morphologyEx(obstacle_mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        src_top_y = int(round(height * self.src_top_y_ratio)) - lower_start
        src_top_y = int(np.clip(src_top_y, 0, roi.shape[0] - 2))
        top_half = max(4, int(round(width * self.src_top_half_width_ratio)))
        bottom_half = max(top_half + 2, int(round(width * self.src_bottom_half_width_ratio)))
        src = np.float32([
            [cx - top_half, src_top_y],
            [cx + top_half, src_top_y],
            [cx + bottom_half, roi.shape[0] - 1],
            [cx - bottom_half, roi.shape[0] - 1],
        ])
        dst = np.float32([
            [0, 0],
            [self.bev_width_cells - 1, 0],
            [self.bev_width_cells - 1, self.bev_height_cells - 1],
            [0, self.bev_height_cells - 1],
        ])
        matrix = cv2.getPerspectiveTransform(src, dst)
        bev_floor = cv2.warpPerspective(floor_mask, matrix, (self.bev_width_cells, self.bev_height_cells))
        bev_obstacle = cv2.warpPerspective(obstacle_mask, matrix, (self.bev_width_cells, self.bev_height_cells))
        bev_floor = cv2.threshold(bev_floor, 127, 255, cv2.THRESH_BINARY)[1]
        bev_obstacle = cv2.threshold(bev_obstacle, 127, 255, cv2.THRESH_BINARY)[1]
        bev_obstacle = cv2.bitwise_and(bev_obstacle, cv2.bitwise_not(bev_floor))
        return bev_floor, bev_obstacle

    def estimate_motion(self, prev_bev: np.ndarray, curr_bev: np.ndarray, prev_gray: np.ndarray, curr_gray: np.ndarray) -> Tuple[float, float, float]:
        prev_float = prev_bev.astype(np.float32) / 255.0
        curr_float = curr_bev.astype(np.float32) / 255.0
        (shift_x, shift_y), response = cv2.phaseCorrelate(prev_float, curr_float)
        if response < self.min_phase_response:
            shift_x = 0.0
            shift_y = 0.0
        meters_per_col = (2.0 * self.bev_half_width_m) / max(1, self.bev_width_cells)
        meters_per_row = self.bev_forward_m / max(1, self.bev_height_cells)
        delta_right = -shift_x * meters_per_col
        delta_forward = shift_y * meters_per_row
        delta_forward = float(np.clip(delta_forward, -self.max_translation_m, self.max_translation_m))
        delta_right = float(np.clip(delta_right, -self.max_translation_m, self.max_translation_m))

        yaw_delta = 0.0
        kp1, des1 = self.orb.detectAndCompute(prev_gray, None)
        kp2, des2 = self.orb.detectAndCompute(curr_gray, None)
        if des1 is not None and des2 is not None and len(kp1) >= self.min_orb_matches and len(kp2) >= self.min_orb_matches:
            matches = sorted(self.matcher.match(des1, des2), key=lambda m: m.distance)
            matches = matches[: max(self.min_orb_matches, min(120, len(matches)))]
            if len(matches) >= self.min_orb_matches:
                pts1 = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
                pts2 = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
                affine, _ = cv2.estimateAffinePartial2D(pts1, pts2, method=cv2.RANSAC, ransacReprojThreshold=3.0)
                if affine is not None:
                    yaw_delta = math.atan2(float(affine[1, 0]), float(affine[0, 0])) * self.yaw_gain
                    yaw_delta = float(np.clip(yaw_delta, -self.max_yaw_per_frame, self.max_yaw_per_frame))
        return delta_forward, delta_right, yaw_delta

    def update_pose(self, delta_forward: float, delta_right: float, yaw_delta: float) -> None:
        self.last_pose_x = self.pose_x
        self.last_pose_y = self.pose_y
        self.last_pose_yaw = self.pose_yaw
        cos_yaw = math.cos(self.pose_yaw)
        sin_yaw = math.sin(self.pose_yaw)
        self.pose_x += delta_forward * cos_yaw - delta_right * sin_yaw
        self.pose_y += delta_forward * sin_yaw + delta_right * cos_yaw
        self.pose_yaw += yaw_delta

    def world_to_grid(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        gx = int(math.floor((x - self.origin_x) / self.resolution))
        gy = int(math.floor((y - self.origin_y) / self.resolution))
        if gx < 0 or gy < 0 or gx >= self.width or gy >= self.height:
            return None
        return gx, gy

    def update_global_map(self, bev_floor: np.ndarray, bev_obstacle: np.ndarray) -> List[List[Tuple[float, float]]]:
        self.free_score *= self.free_decay
        self.occ_score *= self.occ_decay
        contour_sets: List[List[Tuple[float, float]]] = []

        obstacle_contours, _ = cv2.findContours(bev_obstacle, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in obstacle_contours[:20]:
            if cv2.contourArea(contour) < 12.0:
                continue
            world_points: List[Tuple[float, float]] = []
            for point in contour[:, 0, :]:
                col = float(point[0])
                row = float(point[1])
                local_x = (self.bev_height_cells - 1 - row + 0.5) * (self.bev_forward_m / max(1, self.bev_height_cells))
                local_y = ((col + 0.5) - self.bev_width_cells * 0.5) * ((2.0 * self.bev_half_width_m) / max(1, self.bev_width_cells))
                wx = self.pose_x + local_x * math.cos(self.pose_yaw) - local_y * math.sin(self.pose_yaw)
                wy = self.pose_y + local_x * math.sin(self.pose_yaw) + local_y * math.cos(self.pose_yaw)
                world_points.append((wx, wy))
            if len(world_points) >= 3:
                contour_sets.append(world_points)

        for row in range(self.bev_height_cells):
            local_x = (self.bev_height_cells - 1 - row + 0.5) * (self.bev_forward_m / max(1, self.bev_height_cells))
            for col in range(self.bev_width_cells):
                if bev_floor[row, col] == 0 and bev_obstacle[row, col] == 0:
                    continue
                local_y = ((col + 0.5) - self.bev_width_cells * 0.5) * ((2.0 * self.bev_half_width_m) / max(1, self.bev_width_cells))
                wx = self.pose_x + local_x * math.cos(self.pose_yaw) - local_y * math.sin(self.pose_yaw)
                wy = self.pose_y + local_x * math.sin(self.pose_yaw) + local_y * math.cos(self.pose_yaw)
                grid_xy = self.world_to_grid(wx, wy)
                if grid_xy is None:
                    continue
                gx, gy = grid_xy
                if bev_floor[row, col] > 0:
                    self.free_score[gy, gx] += self.free_increment
                if bev_obstacle[row, col] > 0:
                    self.occ_score[gy, gx] += self.occ_increment
        return contour_sets

    def publish_map(self, stamp) -> None:
        occ = OccupancyGrid()
        occ.header.stamp = stamp
        occ.header.frame_id = 'map'
        occ.info.width = self.width
        occ.info.height = self.height
        occ.info.resolution = self.resolution
        occ.info.origin.position.x = self.origin_x
        occ.info.origin.position.y = self.origin_y
        occ.info.origin.orientation.w = 1.0

        occ_data = np.full((self.height, self.width), -1, dtype=np.int8)
        free_mask = self.free_score > (self.occ_score + 0.15)
        occ_mask = self.occ_score > (self.free_score + 0.15)
        occ_data[free_mask] = 0
        occ_data[occ_mask] = 100
        occ.data = occ_data.reshape(-1).tolist()
        self.map_pub.publish(occ)

    def publish_odom(self, stamp) -> None:
        qx, qy, qz, qw = yaw_to_quaternion(self.pose_yaw)
        dt = 0.0
        if self.prev_stamp is not None:
            dt = max(1e-3, (stamp.sec - self.prev_stamp.sec) + (stamp.nanosec - self.prev_stamp.nanosec) / 1e9)
        vx = (self.pose_x - self.last_pose_x) / dt if dt > 0.0 else 0.0
        vy = (self.pose_y - self.last_pose_y) / dt if dt > 0.0 else 0.0
        wz = (self.pose_yaw - self.last_pose_yaw) / dt if dt > 0.0 else 0.0

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = self.odom_frame
        odom.child_frame_id = self.base_frame
        odom.pose.pose.position.x = self.pose_x
        odom.pose.pose.position.y = self.pose_y
        odom.pose.pose.orientation.x = qx
        odom.pose.pose.orientation.y = qy
        odom.pose.pose.orientation.z = qz
        odom.pose.pose.orientation.w = qw
        odom.twist.twist.linear.x = vx
        odom.twist.twist.linear.y = vy
        odom.twist.twist.angular.z = wz
        self.odom_pub.publish(odom)

        tf = TransformStamped()
        tf.header = odom.header
        tf.child_frame_id = self.base_frame
        tf.transform.translation.x = self.pose_x
        tf.transform.translation.y = self.pose_y
        tf.transform.rotation.x = qx
        tf.transform.rotation.y = qy
        tf.transform.rotation.z = qz
        tf.transform.rotation.w = qw
        self.tf_pub.sendTransform(tf)

    def publish_markers(self, contour_sets: List[List[Tuple[float, float]]], stamp) -> None:
        if not self.publish_debug_markers:
            return
        msg = MarkerArray()
        delete_all = Marker()
        delete_all.action = Marker.DELETEALL
        msg.markers.append(delete_all)
        for idx, points in enumerate(contour_sets):
            marker = Marker()
            marker.header.stamp = stamp
            marker.header.frame_id = 'map'
            marker.ns = 'video_obstacles'
            marker.id = idx
            marker.type = Marker.LINE_STRIP
            marker.action = Marker.ADD
            marker.scale.x = 0.05
            marker.color.r = 1.0
            marker.color.g = 0.3
            marker.color.b = 0.1
            marker.color.a = 1.0
            for x, y in points:
                marker.points.append(Point(x=float(x), y=float(y), z=0.02))
            if points:
                marker.points.append(Point(x=float(points[0][0]), y=float(points[0][1]), z=0.02))
            msg.markers.append(marker)
        self.marker_pub.publish(msg)

    def image_cb(self, msg: Image) -> None:
        frame = ros_image_to_bgr(msg)
        if frame is None:
            return
        bev_floor, bev_obstacle = self.build_bev_masks(frame)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        if self.prev_bev is not None and self.prev_gray is not None:
            delta_forward, delta_right, yaw_delta = self.estimate_motion(self.prev_bev, bev_floor, self.prev_gray, gray)
            self.update_pose(delta_forward, delta_right, yaw_delta)

        contours = self.update_global_map(bev_floor, bev_obstacle)
        self.publish_map(msg.header.stamp)
        self.publish_odom(msg.header.stamp)
        self.publish_markers(contours, msg.header.stamp)

        self.prev_bev = bev_floor
        self.prev_gray = gray
        self.prev_stamp = msg.header.stamp


def main() -> None:
    rclpy.init()
    node = VideoMapLocalizer()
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

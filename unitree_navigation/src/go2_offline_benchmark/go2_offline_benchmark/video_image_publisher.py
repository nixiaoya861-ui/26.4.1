#!/usr/bin/env python3
import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from .common import sensor_qos


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in ('true', '1', 'yes', 'on')


class VideoImagePublisher(Node):
    def __init__(self) -> None:
        super().__init__('video_image_publisher')
        self.video_path = str(self.declare_parameter('video_path', '/home/xiaoya/scenario.mp4').value)
        self.requested_fps = float(self.declare_parameter('fps', 10.0).value)
        self.loop = _to_bool(self.declare_parameter('loop', True).value)
        self.frame_id = str(self.declare_parameter('frame_id', 'camera_link').value)
        self.image_topic = str(self.declare_parameter('image_topic', '/camera/color/image_raw').value)
        self.camera_info_topic = str(self.declare_parameter('camera_info_topic', '/camera/color/camera_info').value)
        self.encoding = str(self.declare_parameter('encoding', 'bgr8').value)
        self.fx = float(self.declare_parameter('fx', 700.0).value)
        self.fy = float(self.declare_parameter('fy', 700.0).value)
        self.cx = float(self.declare_parameter('cx', 0.0).value)
        self.cy = float(self.declare_parameter('cy', 0.0).value)
        self.queue_size = max(1, int(self.declare_parameter('queue_size', 120).value))
        self.image_qos_lifespan_sec = float(self.declare_parameter('image_qos_lifespan_sec', 0.5).value)

        self.bridge = CvBridge()
        image_qos = sensor_qos(5, lifespan_sec=self.image_qos_lifespan_sec)
        self.image_pub = self.create_publisher(Image, self.image_topic, image_qos)
        self.info_pub = self.create_publisher(CameraInfo, self.camera_info_topic, image_qos)

        self.capture = cv2.VideoCapture(self.video_path)
        if not self.capture.isOpened():
            raise RuntimeError(f'failed to open video: {self.video_path}')

        self.source_fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
        self.publish_fps = self.source_fps if self.requested_fps <= 0.0 else self.requested_fps
        self.timer = None
        self.timer_period = 1.0 / max(self.publish_fps, 1e-6)

        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError(f'no readable frames in video: {self.video_path}')
        self.pending_frame = frame
        self.frame_height, self.frame_width = frame.shape[:2]
        self.camera_info_template = self.make_camera_info(self.frame_width, self.frame_height)
        self.timer = self.create_timer(self.timer_period, self.publish_next)
        self.get_logger().info(
            f'Opened video {self.video_path} size={self.frame_width}x{self.frame_height} '
            f'source_fps={self.source_fps:.2f} publish_fps={self.publish_fps:.2f} '
            f'image_qos_lifespan_sec={self.image_qos_lifespan_sec:.2f}'
        )

    def make_camera_info(self, width: int, height: int) -> CameraInfo:
        info = CameraInfo()
        info.width = width
        info.height = height
        info.distortion_model = 'plumb_bob'
        info.d = [0.0] * 5
        cx = self.cx if self.cx > 0.0 else (width - 1.0) * 0.5
        cy = self.cy if self.cy > 0.0 else (height - 1.0) * 0.5
        info.k = [self.fx, 0.0, cx, 0.0, self.fy, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [self.fx, 0.0, cx, 0.0, 0.0, self.fy, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def read_next_frame(self) -> Optional[Tuple[int, int, object]]:
        ok, frame = self.capture.read()
        if ok and frame is not None:
            return frame.shape[1], frame.shape[0], frame
        if self.loop:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.capture.read()
            if ok and frame is not None:
                return frame.shape[1], frame.shape[0], frame
        return None

    def publish_next(self) -> None:
        frame = self.pending_frame
        if frame is None:
            self.get_logger().info('Video ended, stopping because loop is disabled.')
            self.timer.cancel()
            return
        stamp = self.get_clock().now().to_msg()
        image_msg = self.bridge.cv2_to_imgmsg(frame, encoding=self.encoding)
        image_msg.header.stamp = stamp
        image_msg.header.frame_id = self.frame_id
        self.image_pub.publish(image_msg)

        info_msg = CameraInfo()
        info_msg.header.stamp = stamp
        info_msg.header.frame_id = self.frame_id
        info_msg.width = self.camera_info_template.width
        info_msg.height = self.camera_info_template.height
        info_msg.distortion_model = self.camera_info_template.distortion_model
        info_msg.d = list(self.camera_info_template.d)
        info_msg.k = list(self.camera_info_template.k)
        info_msg.r = list(self.camera_info_template.r)
        info_msg.p = list(self.camera_info_template.p)
        self.info_pub.publish(info_msg)

        nxt = self.read_next_frame()
        if nxt is None:
            self.pending_frame = None
            return
        width, height, frame = nxt
        if width != self.camera_info_template.width or height != self.camera_info_template.height:
            self.camera_info_template = self.make_camera_info(width, height)
        self.pending_frame = frame

    def destroy_node(self) -> bool:
        if hasattr(self, 'capture') and self.capture is not None:
            self.capture.release()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = VideoImagePublisher()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

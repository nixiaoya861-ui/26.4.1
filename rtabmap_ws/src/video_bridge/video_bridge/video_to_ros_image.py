#!/usr/bin/env python3
import math
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.duration import Duration
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from .zero_dce import ZeroDCEEnhancer, resolve_default_weights_path


def _to_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).lower() in ('true', '1', 'yes', 'on')


def make_qos(
    depth: int,
    *,
    reliable: bool,
    lifespan_sec: Optional[float] = None,
) -> QoSProfile:
    qos = QoSProfile(depth=max(1, int(depth)))
    qos.history = HistoryPolicy.KEEP_LAST
    qos.reliability = ReliabilityPolicy.RELIABLE if reliable else ReliabilityPolicy.BEST_EFFORT
    qos.durability = DurabilityPolicy.VOLATILE
    if lifespan_sec is not None and lifespan_sec > 0.0:
        qos.lifespan = Duration(seconds=float(lifespan_sec))
    return qos


def sensor_qos(depth: int = 5, *, lifespan_sec: Optional[float] = None) -> QoSProfile:
    return make_qos(depth, reliable=False, lifespan_sec=lifespan_sec)


class VideoToRosImage(Node):
    def __init__(self) -> None:
        super().__init__('video_to_ros_image')

        self.video_path = self.declare_parameter(
            'video_path', '/home/xiaoya/scenario.mp4'
        ).value
        requested_fps = float(self.declare_parameter('fps', 30.0).value)
        self.loop = _to_bool(self.declare_parameter('loop', True).value)
        self.frame_id = self.declare_parameter('frame_id', 'camera_link').value
        self.image_topic = self.declare_parameter(
            'image_topic', '/camera/color/image_raw'
        ).value
        self.info_topic = self.declare_parameter(
            'info_topic', '/camera/color/camera_info'
        ).value
        self.encoding = self.declare_parameter('encoding', 'bgr8').value
        self.queue_size = max(1, int(self.declare_parameter('queue_size', 120).value))
        self.image_qos_lifespan_sec = float(
            self.declare_parameter('image_qos_lifespan_sec', 0.5).value
        )
        self.start_time_offset = float(
            self.declare_parameter('start_time_offset', 0.0).value
        )
        self.resize_width = int(self.declare_parameter('resize_width', 0).value)
        self.resize_height = int(self.declare_parameter('resize_height', 0).value)
        self.augment_enable = _to_bool(
            self.declare_parameter('augment.enable', False).value
        )
        self.augment_gamma = float(self.declare_parameter('augment.gamma', 1.0).value)
        self.augment_exposure = float(
            self.declare_parameter('augment.exposure', 1.0).value
        )
        self.augment_clahe = _to_bool(
            self.declare_parameter('augment.clahe', False).value
        )
        self.augment_method = str(
            self.declare_parameter('augment.method', 'classic').value
        ).strip().lower()
        self.augment_zero_dce_weights = str(
            self.declare_parameter(
                'augment.zero_dce_weights', resolve_default_weights_path()
            ).value
        )
        self.augment_zero_dce_device = str(
            self.declare_parameter('augment.zero_dce_device', 'auto').value
        )
        self.augment_zero_dce_scale_factor = max(
            1,
            int(self.declare_parameter('augment.zero_dce_scale_factor', 12).value),
        )
        self.augment_zero_dce_blend_alpha = float(
            self.declare_parameter('augment.zero_dce_blend_alpha', 1.0).value
        )
        self.augment_zero_dce_fallback_to_classic = _to_bool(
            self.declare_parameter(
                'augment.zero_dce_fallback_to_classic', True
            ).value
        )

        self.bridge = CvBridge()
        image_qos = sensor_qos(5, lifespan_sec=self.image_qos_lifespan_sec)
        self.image_pub = self.create_publisher(Image, self.image_topic, image_qos)
        self.info_pub = self.create_publisher(CameraInfo, self.info_topic, image_qos)
        self.capture = cv2.VideoCapture(self.video_path)
        if not self.capture.isOpened():
            message = f'Failed to open video file: {self.video_path}'
            self.get_logger().error(message)
            raise RuntimeError(message)

        self.source_fps = float(self.capture.get(cv2.CAP_PROP_FPS) or 0.0)
        if requested_fps <= 0.0:
            self.publish_fps = self.source_fps if self.source_fps > 0.0 else 30.0
        else:
            self.publish_fps = requested_fps
        self.timer_period = 1.0 / self.publish_fps
        self.gamma_lut = self._build_gamma_lut(self.augment_gamma)
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)) if self.augment_clahe else None
        self.zero_dce = None

        if self.augment_method == 'zero_dce' and self.augment_enable:
            self._init_zero_dce()
        elif self.augment_method not in ('classic', 'zero_dce'):
            self.get_logger().warning(
                f'Unknown augment.method={self.augment_method}, falling back to classic.'
            )
            self.augment_method = 'classic'

        self.start_frame_index = self._seek_to_offset(self.start_time_offset)
        frame, frame_size = self._read_frame()
        if frame is None or frame_size is None:
            message = (
                f'Video opened but no readable frames were found: {self.video_path}'
            )
            self.get_logger().error(message)
            raise RuntimeError(message)

        self.frame_width, self.frame_height = frame_size
        self.camera_info_template = self._make_camera_info(
            self.frame_width, self.frame_height
        )
        self.pending_frame = frame
        self.pending_frame_size = frame_size

        self.get_logger().info(
            'Opened video: '
            f'path={self.video_path}, size={self.frame_width}x{self.frame_height}, '
            f'source_fps={self.source_fps:.3f}, publish_fps={self.publish_fps:.3f}, '
            f'image_topic={self.image_topic}, info_topic={self.info_topic}, '
            f'image_qos_lifespan_sec={self.image_qos_lifespan_sec:.2f}'
        )
        self.get_logger().info(
            'Augment config: '
            f'enable={self.augment_enable}, method={self.augment_method}, '
            f'exposure={self.augment_exposure:.3f}, gamma={self.augment_gamma:.3f}, '
            f'clahe={self.augment_clahe}'
        )
        if self.zero_dce is not None:
            self.get_logger().info(f'Zero-DCE++ ready: {self.zero_dce.describe()}')

        self.timer = self.create_timer(self.timer_period, self._publish_next_frame)

    def _init_zero_dce(self) -> None:
        try:
            self.zero_dce = ZeroDCEEnhancer(
                weights_path=self.augment_zero_dce_weights,
                device=self.augment_zero_dce_device,
                scale_factor=self.augment_zero_dce_scale_factor,
                blend_alpha=self.augment_zero_dce_blend_alpha,
            )
        except Exception as exc:
            self.zero_dce = None
            if self.augment_zero_dce_fallback_to_classic:
                self.augment_method = 'classic'
                self.get_logger().warning(
                    'Zero-DCE++ init failed, falling back to classic mode: '
                    f'{exc}'
                )
            else:
                raise RuntimeError(f'Zero-DCE++ init failed: {exc}') from exc

    def _build_gamma_lut(self, gamma: float) -> np.ndarray:
        gamma = max(gamma, 1e-6)
        lut = np.arange(256, dtype=np.float32) / 255.0
        lut = np.power(lut, 1.0 / gamma)
        return np.clip(lut * 255.0, 0.0, 255.0).astype(np.uint8)

    def _seek_to_offset(self, offset_seconds: float) -> int:
        offset_seconds = max(0.0, offset_seconds)
        frame_index = 0
        if self.source_fps > 0.0:
            frame_index = max(0, int(math.floor(offset_seconds * self.source_fps)))
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
        else:
            self.capture.set(cv2.CAP_PROP_POS_MSEC, offset_seconds * 1000.0)
            frame_index = int(self.capture.get(cv2.CAP_PROP_POS_FRAMES) or 0)
        return frame_index

    def _reset_capture(self) -> bool:
        if self.start_frame_index > 0:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, self.start_frame_index)
        else:
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
        frame, frame_size = self._read_frame()
        if frame is None or frame_size is None:
            return False
        self.pending_frame = frame
        self.pending_frame_size = frame_size
        return True

    def _read_frame(self) -> Tuple[Optional[np.ndarray], Optional[Tuple[int, int]]]:
        success, frame = self.capture.read()
        if not success or frame is None:
            return None, None

        if self.resize_width > 0 and self.resize_height > 0:
            frame = cv2.resize(
                frame,
                (self.resize_width, self.resize_height),
                interpolation=cv2.INTER_LINEAR,
            )

        if self.augment_enable:
            frame = self._apply_augmentation(frame)

        height, width = frame.shape[:2]
        return frame, (width, height)

    def _apply_classic_augmentation(self, frame: np.ndarray) -> np.ndarray:
        adjusted = cv2.convertScaleAbs(frame, alpha=self.augment_exposure, beta=0.0)
        adjusted = cv2.LUT(adjusted, self.gamma_lut)

        if self.clahe is not None:
            lab = cv2.cvtColor(adjusted, cv2.COLOR_BGR2LAB)
            l_channel, a_channel, b_channel = cv2.split(lab)
            l_channel = self.clahe.apply(l_channel)
            adjusted = cv2.cvtColor(
                cv2.merge((l_channel, a_channel, b_channel)),
                cv2.COLOR_LAB2BGR,
            )

        return adjusted

    def _apply_augmentation(self, frame: np.ndarray) -> np.ndarray:
        if self.augment_method == 'zero_dce' and self.zero_dce is not None:
            try:
                return self.zero_dce.enhance_bgr(frame)
            except Exception as exc:
                if self.augment_zero_dce_fallback_to_classic:
                    self.augment_method = 'classic'
                    self.zero_dce = None
                    self.get_logger().warning(
                        'Zero-DCE++ inference failed, switching to classic mode: '
                        f'{exc}'
                    )
                else:
                    raise RuntimeError(f'Zero-DCE++ inference failed: {exc}') from exc
        return self._apply_classic_augmentation(frame)

    def _make_camera_info(self, width: int, height: int) -> CameraInfo:
        info = CameraInfo()
        info.width = width
        info.height = height
        info.distortion_model = 'plumb_bob'
        info.d = [0.0] * 5
        cx = (width - 1.0) / 2.0
        cy = (height - 1.0) / 2.0
        info.k = [1.0, 0.0, cx, 0.0, 1.0, cy, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [1.0, 0.0, cx, 0.0, 0.0, 1.0, cy, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def _publish_next_frame(self) -> None:
        if not rclpy.ok():
            return

        frame = self.pending_frame
        frame_size = self.pending_frame_size

        if frame is None or frame_size is None:
            if self.loop and self._reset_capture():
                frame = self.pending_frame
                frame_size = self.pending_frame_size
            else:
                self.get_logger().info(
                    'Reached end of video, stopping publisher because loop is disabled.'
                )
                self.timer.cancel()
                return

        if frame is None or frame_size is None:
            self.get_logger().error(
                f'Unable to read frame from video: {self.video_path}'
            )
            self.timer.cancel()
            return

        width, height = frame_size
        if (
            width != self.camera_info_template.width
            or height != self.camera_info_template.height
        ):
            self.camera_info_template = self._make_camera_info(width, height)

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

        next_frame, next_size = self._read_frame()
        if next_frame is None and self.loop:
            if self._reset_capture():
                next_frame = self.pending_frame
                next_size = self.pending_frame_size
            else:
                self.get_logger().error(
                    f'Looping is enabled but failed to seek video: {self.video_path}'
                )
        self.pending_frame = next_frame
        self.pending_frame_size = next_size

    def destroy_node(self) -> bool:
        if hasattr(self, 'capture') and self.capture is not None:
            self.capture.release()
        return super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = VideoToRosImage()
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

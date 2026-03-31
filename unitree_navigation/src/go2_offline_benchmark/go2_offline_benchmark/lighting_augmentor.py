#!/usr/bin/env python3
import math
import time
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from sensor_msgs.msg import Image

from .common import sensor_qos
from .zero_dce import ZeroDCEEnhancer, resolve_default_weights_path


def ros_image_to_bgr(msg: Image) -> Optional[np.ndarray]:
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


class LightingAugmentor(Node):
    def __init__(self) -> None:
        super().__init__('lighting_augmentor')
        self.declare_parameter('image_topic_in', '/camera/color/image_raw')
        self.declare_parameter('image_topic_out', '/camera/color/image_aug')
        self.declare_parameter('mode', 'classic')
        self.declare_parameter('gamma', 1.0)
        self.declare_parameter('brightness', 0.0)
        self.declare_parameter('contrast', 1.0)
        self.declare_parameter('gaussian_noise_std', 0.0)
        self.declare_parameter('glare_patch_intensity', 0.0)
        self.declare_parameter('glare_patch_size', 0.18)
        self.declare_parameter('glare_patch_x', 0.75)
        self.declare_parameter('glare_patch_y', 0.25)
        self.declare_parameter('flicker_freq', 0.0)
        self.declare_parameter('flicker_amp', 0.0)
        self.declare_parameter('zero_dce_weights', resolve_default_weights_path())
        self.declare_parameter('zero_dce_device', 'auto')
        self.declare_parameter('zero_dce_scale_factor', 12)
        self.declare_parameter('zero_dce_blend_alpha', 1.0)
        self.declare_parameter('zero_dce_fallback_to_classic', True)
        self.declare_parameter('queue_size', 120)
        self.declare_parameter('image_qos_lifespan_sec', 0.5)

        self.image_topic_in = str(self.get_parameter('image_topic_in').value)
        self.image_topic_out = str(self.get_parameter('image_topic_out').value)
        self.mode = str(self.get_parameter('mode').value).strip().lower()
        self.gamma = max(1e-6, float(self.get_parameter('gamma').value))
        self.brightness = float(self.get_parameter('brightness').value)
        self.contrast = float(self.get_parameter('contrast').value)
        self.noise_std = float(self.get_parameter('gaussian_noise_std').value)
        self.glare_intensity = float(self.get_parameter('glare_patch_intensity').value)
        self.glare_size = float(self.get_parameter('glare_patch_size').value)
        self.glare_x = float(self.get_parameter('glare_patch_x').value)
        self.glare_y = float(self.get_parameter('glare_patch_y').value)
        self.flicker_freq = float(self.get_parameter('flicker_freq').value)
        self.flicker_amp = float(self.get_parameter('flicker_amp').value)
        self.zero_dce_weights = str(self.get_parameter('zero_dce_weights').value)
        self.zero_dce_device = str(self.get_parameter('zero_dce_device').value)
        self.zero_dce_scale_factor = max(1, int(self.get_parameter('zero_dce_scale_factor').value))
        self.zero_dce_blend_alpha = float(self.get_parameter('zero_dce_blend_alpha').value)
        self.zero_dce_fallback_to_classic = bool(self.get_parameter('zero_dce_fallback_to_classic').value)
        self.queue_size = max(1, int(self.get_parameter('queue_size').value))
        self.image_qos_lifespan_sec = float(self.get_parameter('image_qos_lifespan_sec').value)

        image_qos = sensor_qos(5, lifespan_sec=self.image_qos_lifespan_sec)
        self.pub = self.create_publisher(Image, self.image_topic_out, image_qos)
        self.create_subscription(Image, self.image_topic_in, self.image_cb, image_qos)
        self.rng = np.random.default_rng(0)
        self.gamma_lut = self.build_gamma_lut(self.gamma)
        self.bridge = CvBridge()
        self.zero_dce: Optional[ZeroDCEEnhancer] = None

        if self.mode == 'zero_dce':
            self._init_zero_dce()
        elif self.mode != 'classic':
            self.get_logger().warning(
                f'Unknown augmentor mode "{self.mode}", falling back to classic.'
            )
            self.mode = 'classic'

        self.get_logger().info(
            f'Lighting augmentor mode={self.mode} in={self.image_topic_in} out={self.image_topic_out} '
            f'image_qos_lifespan_sec={self.image_qos_lifespan_sec:.2f}'
        )

    def _init_zero_dce(self) -> None:
        try:
            self.zero_dce = ZeroDCEEnhancer(
                weights_path=self.zero_dce_weights,
                device=self.zero_dce_device,
                scale_factor=self.zero_dce_scale_factor,
                blend_alpha=self.zero_dce_blend_alpha,
            )
            self.get_logger().info(f'Zero-DCE++ ready: {self.zero_dce.describe()}')
        except Exception as exc:
            self.zero_dce = None
            if self.zero_dce_fallback_to_classic:
                self.mode = 'classic'
                self.get_logger().warning(
                    'Zero-DCE++ init failed, falling back to classic mode: '
                    f'{exc}'
                )
            else:
                raise RuntimeError(f'Zero-DCE++ init failed: {exc}') from exc

    def build_gamma_lut(self, gamma: float) -> np.ndarray:
        lut = np.arange(256, dtype=np.float32) / 255.0
        lut = np.power(lut, 1.0 / gamma)
        return np.clip(lut * 255.0, 0.0, 255.0).astype(np.uint8)

    def add_glare(self, frame: np.ndarray) -> np.ndarray:
        if self.glare_intensity <= 0.0:
            return frame
        h, w = frame.shape[:2]
        radius = max(8, int(min(w, h) * self.glare_size))
        cx = int(self.glare_x * w)
        cy = int(self.glare_y * h)
        y, x = np.ogrid[:h, :w]
        dist = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        glare = np.clip(1.0 - dist / float(radius), 0.0, 1.0)
        glare = (glare ** 2) * (255.0 * self.glare_intensity)
        glare = glare[..., None]
        out = frame.astype(np.float32) + glare
        return np.clip(out, 0.0, 255.0).astype(np.uint8)

    def _apply_classic(self, frame: np.ndarray) -> np.ndarray:
        work = frame.astype(np.float32)
        flicker_scale = 1.0
        if self.flicker_freq > 0.0 and self.flicker_amp > 0.0:
            flicker_scale += self.flicker_amp * math.sin(2.0 * math.pi * self.flicker_freq * time.time())
        work = work * max(0.0, self.contrast * flicker_scale) + self.brightness
        work = np.clip(work, 0.0, 255.0).astype(np.uint8)
        work = cv2.LUT(work, self.gamma_lut)
        work = self.add_glare(work)
        if self.noise_std > 0.0:
            noise = self.rng.normal(0.0, self.noise_std, work.shape).astype(np.float32)
            work = np.clip(work.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)
        return work

    def image_cb(self, msg: Image) -> None:
        frame = ros_image_to_bgr(msg)
        if frame is None:
            return
        if self.mode == 'zero_dce' and self.zero_dce is not None:
            try:
                work = self.zero_dce.enhance_bgr(frame)
            except Exception as exc:
                if self.zero_dce_fallback_to_classic:
                    self.mode = 'classic'
                    self.zero_dce = None
                    self.get_logger().warning(
                        'Zero-DCE++ inference failed, switching to classic mode: '
                        f'{exc}'
                    )
                    work = self._apply_classic(frame)
                else:
                    self.get_logger().error(f'Zero-DCE++ inference failed: {exc}')
                    return
        else:
            work = self._apply_classic(frame)
        out = self.bridge.cv2_to_imgmsg(work, encoding='bgr8')
        out.header = msg.header
        self.pub.publish(out)


def main() -> None:
    rclpy.init()
    node = LightingAugmentor()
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

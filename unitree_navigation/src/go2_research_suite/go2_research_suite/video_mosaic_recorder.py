import math
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.node import Node
from sensor_msgs.msg import Image

from .common import reliable_qos, sensor_qos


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


class VideoMosaicRecorder(Node):
    def __init__(self) -> None:
        super().__init__('video_mosaic_recorder')
        self.declare_parameter('raw_topic', '/camera/color/image_raw')
        self.declare_parameter('overlay_topic', '/camera/color/image_overlay')
        self.declare_parameter('trail_map_topic', '/global_trail_map')
        self.declare_parameter('odom_topic', '/odom')
        self.declare_parameter('output_mp4', '/tmp/go2_overlay_demo.mp4')
        self.declare_parameter('fps', 10.0)
        self.declare_parameter('gamma', 1.0)
        self.declare_parameter('delay_ms', 0.0)
        self.declare_parameter('target_duration_sec', 0.0)
        self.declare_parameter('source_video_path', '')
        self.declare_parameter('shutdown_on_complete', True)
        self.declare_parameter('queue_size', 120)
        self.declare_parameter('hold_last_frame', True)

        self.raw_topic = str(self.get_parameter('raw_topic').value)
        self.overlay_topic = str(self.get_parameter('overlay_topic').value)
        self.trail_map_topic = str(self.get_parameter('trail_map_topic').value)
        self.odom_topic = str(self.get_parameter('odom_topic').value)
        self.output_mp4 = str(self.get_parameter('output_mp4').value)
        self.fps = max(1.0, float(self.get_parameter('fps').value))
        self.gamma = float(self.get_parameter('gamma').value)
        self.delay_ms = float(self.get_parameter('delay_ms').value)
        self.target_duration_sec = max(0.0, float(self.get_parameter('target_duration_sec').value))
        self.source_video_path = str(self.get_parameter('source_video_path').value)
        self.shutdown_on_complete = bool(self.get_parameter('shutdown_on_complete').value)
        self.queue_size = max(1, int(self.get_parameter('queue_size').value))
        self.hold_last_frame = bool(self.get_parameter('hold_last_frame').value)

        self.raw_frame: Optional[np.ndarray] = None
        self.overlay_frame: Optional[np.ndarray] = None
        self.trail_map_msg: Optional[OccupancyGrid] = None
        self.odom_msg: Optional[Odometry] = None
        self.writer = None
        self.last_xy: Optional[Tuple[float, float]] = None
        self.path_length_m = 0.0
        self.frames_written = 0
        self.completed = False
        self.output_path = Path(self.output_mp4)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.target_frame_count = self.resolve_target_frame_count()

        self.create_subscription(Image, self.raw_topic, self.raw_cb, sensor_qos(5))
        self.create_subscription(Image, self.overlay_topic, self.overlay_cb, sensor_qos(5))
        self.create_subscription(OccupancyGrid, self.trail_map_topic, self.trail_map_cb, reliable_qos(20))
        self.create_subscription(Odometry, self.odom_topic, self.odom_cb, reliable_qos(50))

    def resolve_target_frame_count(self) -> int:
        duration = self.target_duration_sec
        if duration <= 0.0 and self.source_video_path:
            cap = cv2.VideoCapture(self.source_video_path)
            if cap.isOpened():
                src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
                cap.release()
                if src_fps > 0.0 and frame_count > 0:
                    duration = frame_count / src_fps
        if duration <= 0.0:
            duration = 20.0
        target_frames = max(1, int(round(duration * self.fps)))
        self.get_logger().info(f'Mosaic recorder target duration={duration:.2f}s, fps={self.fps:.2f}, target_frames={target_frames}')
        return target_frames

    def raw_cb(self, msg: Image) -> None:
        frame = ros_image_to_bgr(msg)
        if frame is not None:
            self.raw_frame = frame

    def trail_map_cb(self, msg: OccupancyGrid) -> None:
        self.trail_map_msg = msg

    def odom_cb(self, msg: Odometry) -> None:
        x = float(msg.pose.pose.position.x)
        y = float(msg.pose.pose.position.y)
        if self.last_xy is not None:
            self.path_length_m += math.hypot(x - self.last_xy[0], y - self.last_xy[1])
        self.last_xy = (x, y)
        self.odom_msg = msg

    def render_trail_map(self, size: Tuple[int, int]) -> np.ndarray:
        width, height = size
        canvas = np.full((height, width, 3), 245, dtype=np.uint8)
        if self.trail_map_msg is None:
            cv2.putText(canvas, 'Waiting for global trail map', (24, height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2, cv2.LINE_AA)
            return canvas
        raw = np.asarray(self.trail_map_msg.data, dtype=np.int16)
        grid = raw.reshape((int(self.trail_map_msg.info.height), int(self.trail_map_msg.info.width)))
        img = np.full((grid.shape[0], grid.shape[1], 3), 235, dtype=np.uint8)
        img[grid > 0] = (60, 120, 220)
        img = cv2.flip(img, 0)
        img = cv2.resize(img, (width, height), interpolation=cv2.INTER_NEAREST)
        if self.odom_msg is not None:
            gx = int((float(self.odom_msg.pose.pose.position.x) - self.trail_map_msg.info.origin.position.x) / self.trail_map_msg.info.resolution)
            gy = int((float(self.odom_msg.pose.pose.position.y) - self.trail_map_msg.info.origin.position.y) / self.trail_map_msg.info.resolution)
            if 0 <= gx < int(self.trail_map_msg.info.width) and 0 <= gy < int(self.trail_map_msg.info.height):
                px = int(round(gx * width / max(1, int(self.trail_map_msg.info.width))))
                py = int(round((int(self.trail_map_msg.info.height) - 1 - gy) * height / max(1, int(self.trail_map_msg.info.height))))
                cv2.circle(img, (px, py), 6, (20, 200, 255), -1, lineType=cv2.LINE_AA)
        return img

    def ensure_writer(self, width: int, height: int) -> None:
        if self.writer is not None:
            return
        self.writer = cv2.VideoWriter(
            str(self.output_path),
            cv2.VideoWriter_fourcc(*'mp4v'),
            self.fps,
            (width, height),
        )
        if not self.writer.isOpened():
            raise RuntimeError(f'Failed to open VideoWriter for {self.output_path}')
        self.get_logger().info(f'Recording mosaic video to {self.output_path}')

    def build_canvas(self, raw: np.ndarray, overlay: np.ndarray) -> np.ndarray:
        out_w, out_h = 1600, 720
        left_w = 960
        right_w = out_w - left_w
        half_h = out_h // 2
        raw_panel = cv2.resize(raw, (left_w, out_h), interpolation=cv2.INTER_AREA)
        overlay_panel = cv2.resize(overlay, (right_w, half_h), interpolation=cv2.INTER_AREA)
        map_panel = self.render_trail_map((right_w, out_h - half_h))
        canvas = np.hstack([raw_panel, np.vstack([overlay_panel, map_panel])])
        cv2.putText(canvas, 'Raw video', (22, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, 'Traversability overlay', (left_w + 18, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(canvas, 'Global trail map', (left_w + 18, half_h + 34), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (40, 40, 40), 2, cv2.LINE_AA)
        info = [
            f'frames={self.frames_written}/{self.target_frame_count}',
            f'distance={self.path_length_m:.2f}m',
            f'gamma={self.gamma:.2f}',
            f'delay_ms={self.delay_ms:.1f}',
        ]
        y = out_h - 98
        for line in info:
            cv2.putText(canvas, line, (22, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            y += 26
        return canvas

    def maybe_finish(self) -> None:
        if self.frames_written >= self.target_frame_count:
            self.finish_recording()

    def overlay_cb(self, msg: Image) -> None:
        if self.completed:
            return
        overlay = ros_image_to_bgr(msg)
        if overlay is None:
            return
        self.overlay_frame = overlay
        if self.raw_frame is None:
            return
        canvas = self.build_canvas(self.raw_frame, self.overlay_frame)
        self.ensure_writer(canvas.shape[1], canvas.shape[0])
        self.writer.write(canvas)
        self.frames_written += 1
        self.maybe_finish()

    def finish_recording(self) -> None:
        if self.completed:
            return
        self.completed = True
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.get_logger().info(f'Wrote {self.frames_written} mosaic frames to {self.output_path}')
        if self.shutdown_on_complete:
            raise SystemExit(0)
        if rclpy.ok():
            rclpy.shutdown()

    def destroy_node(self) -> bool:
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = VideoMosaicRecorder()
    try:
        rclpy.spin(node)
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()

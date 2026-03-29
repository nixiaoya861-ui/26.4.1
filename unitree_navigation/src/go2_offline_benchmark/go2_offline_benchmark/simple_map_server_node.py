#!/usr/bin/env python3
from pathlib import Path
from typing import List, Tuple

import rclpy
from geometry_msgs.msg import Pose
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from yaml import safe_load


def _pgm_tokens(raw: bytes):
    for line in raw.splitlines():
        line = line.split(b'#', 1)[0].strip()
        if not line:
            continue
        for token in line.split():
            yield token


def load_pgm(path: Path) -> Tuple[int, int, List[int]]:
    raw = path.read_bytes()
    tokens = list(_pgm_tokens(raw))
    if len(tokens) < 4:
        raise ValueError(f'PGM header too short in {path}')

    magic = tokens[0]
    if magic not in (b'P2', b'P5'):
        raise ValueError(f'unsupported PGM format: {magic!r}')

    width = int(tokens[1])
    height = int(tokens[2])
    maxval = int(tokens[3])
    if width <= 0 or height <= 0:
        raise ValueError(f'invalid PGM size {width}x{height} in {path}')
    if maxval <= 0:
        raise ValueError(f'invalid maxval {maxval} in {path}')

    expected = width * height
    if magic == b'P2':
        values = [int(token) for token in tokens[4:4 + expected]]
    else:
        header_end = 0
        found = 0
        for idx, byte in enumerate(raw):
            if byte == 10:
                found += 1
                if found >= 3:
                    header_end = idx + 1
                    break
        values = list(raw[header_end:header_end + expected])

    if len(values) != expected:
        raise ValueError(
            f'PGM pixel count mismatch for {path}: got {len(values)}, expected {expected} ({width}x{height})'
        )
    return width, height, values


class SimpleMapServerNode(Node):
    def __init__(self) -> None:
        super().__init__('simple_map_server_node')
        self.declare_parameter('yaml_filename', '')
        self.declare_parameter('map_topic', '/map')
        self.declare_parameter('publish_period_sec', 1.0)
        yaml_filename = str(self.get_parameter('yaml_filename').value)
        if not yaml_filename:
            raise RuntimeError('yaml_filename is required')
        self.map_topic = str(self.get_parameter('map_topic').value)
        period = float(self.get_parameter('publish_period_sec').value)
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.pub = self.create_publisher(OccupancyGrid, self.map_topic, qos)
        self.map_msg = self.load_yaml(Path(yaml_filename))
        self.get_logger().info(
            f'Loaded map {yaml_filename} size={self.map_msg.info.width}x{self.map_msg.info.height} '
            f'resolution={self.map_msg.info.resolution}'
        )
        self.timer = self.create_timer(period, self.publish_once)
        self.publish_once()

    def load_yaml(self, yaml_path: Path) -> OccupancyGrid:
        with open(yaml_path, 'r', encoding='utf-8') as f:
            meta = safe_load(f)
        image_path = (yaml_path.parent / meta['image']).resolve()
        width, height, pixels = load_pgm(image_path)
        occ = OccupancyGrid()
        occ.header.frame_id = 'map'
        occ.info.width = width
        occ.info.height = height
        occ.info.resolution = float(meta.get('resolution', 0.05))
        occ.info.origin = Pose()
        origin = meta.get('origin', [0.0, 0.0, 0.0])
        occ.info.origin.position.x = float(origin[0])
        occ.info.origin.position.y = float(origin[1])
        occ.info.origin.orientation.w = 1.0
        negate = int(meta.get('negate', 0))
        occupied_thresh = float(meta.get('occupied_thresh', 0.65))
        free_thresh = float(meta.get('free_thresh', 0.196))
        data: List[int] = []
        for pix in pixels:
            value = pix / float(max(255, 1))
            occ_prob = value if negate else 1.0 - value
            if occ_prob >= occupied_thresh:
                data.append(100)
            elif occ_prob <= free_thresh:
                data.append(0)
            else:
                data.append(-1)
        if len(data) != width * height:
            raise ValueError(
                f'OccupancyGrid size mismatch for {yaml_path}: got {len(data)}, expected {width * height}'
            )
        occ.data = data
        return occ

    def publish_once(self) -> None:
        self.map_msg.header.stamp = self.get_clock().now().to_msg()
        self.pub.publish(self.map_msg)


def main() -> None:
    rclpy.init()
    node = SimpleMapServerNode()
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

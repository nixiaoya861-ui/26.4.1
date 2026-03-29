from pathlib import Path
from typing import List, Tuple

import rclpy
from geometry_msgs.msg import Pose
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from yaml import safe_load


def load_pgm(path: Path) -> Tuple[int, int, List[int]]:
    with open(path, 'rb') as f:
        magic = f.readline().strip()
        if magic not in (b'P2', b'P5'):
            raise ValueError(f'unsupported PGM format: {magic!r}')

        def next_token() -> bytes:
            token = f.readline()
            while token.startswith(b'#') or not token.strip():
                token = f.readline()
            return token

        dims = next_token().split()
        width, height = int(dims[0]), int(dims[1])
        maxval = int(next_token().strip())
        if magic == b'P2':
            values: List[int] = []
            for line in f:
                if line.startswith(b'#'):
                    continue
                values.extend(int(x) for x in line.split())
        else:
            raw = f.read(width * height)
            values = list(raw)
        if maxval <= 0:
            raise ValueError('invalid maxval in pgm')
        return width, height, values


class SimpleMapServerNode(Node):
    def __init__(self):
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
            value = pix / 255.0
            occ_prob = value if negate else 1.0 - value
            if occ_prob >= occupied_thresh:
                data.append(100)
            elif occ_prob <= free_thresh:
                data.append(0)
            else:
                data.append(-1)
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

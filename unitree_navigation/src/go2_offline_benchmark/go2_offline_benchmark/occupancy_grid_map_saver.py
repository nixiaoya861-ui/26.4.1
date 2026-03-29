#!/usr/bin/env python3
import math
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from yaml import safe_dump


class OccupancyGridMapSaver(Node):
    def __init__(self) -> None:
        super().__init__('occupancy_grid_map_saver')
        self.declare_parameter('map_topic', '/rtabmap/grid_prob_map')
        self.declare_parameter('output_prefix', './runs/generated_video_map')
        self.declare_parameter('occupied_threshold', 50)
        self.declare_parameter('min_known_cells', 200)
        self.declare_parameter('save_once', True)

        self.map_topic = str(self.get_parameter('map_topic').value)
        self.output_prefix = str(Path(str(self.get_parameter('output_prefix').value)).expanduser().resolve())
        self.occupied_threshold = int(self.get_parameter('occupied_threshold').value)
        self.min_known_cells = int(self.get_parameter('min_known_cells').value)
        self.save_once = bool(self.get_parameter('save_once').value)

        self.latest_map: Optional[OccupancyGrid] = None
        self.saved = False
        self.create_subscription(OccupancyGrid, self.map_topic, self.map_cb, 10)
        self.get_logger().info(f'Will save generated map from {self.map_topic} to {self.output_prefix}.pgm/.yaml')

    def map_cb(self, msg: OccupancyGrid) -> None:
        self.latest_map = msg
        known_cells = sum(1 for v in msg.data if int(v) >= 0)
        if known_cells < self.min_known_cells:
            return
        if self.save_once and self.saved:
            return
        self.save_map(msg)
        self.saved = True

    def save_map(self, msg: OccupancyGrid) -> None:
        width = int(msg.info.width)
        height = int(msg.info.height)
        if width <= 0 or height <= 0:
            self.get_logger().warn('Skipping map save because map dimensions are invalid.')
            return
        data = np.asarray(msg.data, dtype=np.int16)
        if data.size != width * height:
            self.get_logger().warn('Skipping map save because data length does not match width*height.')
            return

        image = np.full((height, width), 205, dtype=np.uint8)
        image[data >= 0] = 254
        image[data >= self.occupied_threshold] = 0
        image = np.flipud(image)

        prefix = Path(self.output_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        pgm_path = prefix.with_suffix('.pgm')
        yaml_path = prefix.with_suffix('.yaml')

        with open(pgm_path, 'wb') as f:
            header = f'P5\n{width} {height}\n255\n'.encode('ascii')
            f.write(header)
            f.write(image.tobytes())

        origin_yaw = 0.0
        cfg = {
            'image': pgm_path.name,
            'resolution': float(msg.info.resolution),
            'origin': [float(msg.info.origin.position.x), float(msg.info.origin.position.y), origin_yaw],
            'negate': 0,
            'occupied_thresh': 0.65,
            'free_thresh': 0.196,
        }
        with open(yaml_path, 'w', encoding='utf-8') as f:
            safe_dump(cfg, f, sort_keys=False)
        self.get_logger().info(f'Saved generated map to {yaml_path} and {pgm_path}')

    def destroy_node(self) -> bool:
        if not self.saved and self.latest_map is not None:
            known_cells = sum(1 for v in self.latest_map.data if int(v) >= 0)
            if known_cells >= self.min_known_cells:
                self.save_map(self.latest_map)
        return super().destroy_node()


def main() -> None:
    rclpy.init()
    node = OccupancyGridMapSaver()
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

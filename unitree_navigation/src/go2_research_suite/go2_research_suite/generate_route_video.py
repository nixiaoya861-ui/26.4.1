import argparse
import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from ament_index_python.packages import get_package_share_directory
from yaml import safe_load


SUCCESS_COLOR = (40, 180, 80)
FAIL_COLOR = (40, 70, 220)
TEXT_COLOR = (30, 30, 30)
GRID_COLOR = (210, 210, 210)
PANEL_BG = (245, 247, 250)
START_COLOR = (60, 180, 75)
GOAL_COLOR = (225, 80, 70)
ROBOT_COLOR = (20, 190, 255)
INFO_COLOR = (90, 90, 90)


def load_map(map_yaml_path: Path) -> Tuple[np.ndarray, float, Tuple[float, float]]:
    with open(map_yaml_path, 'r', encoding='utf-8') as f:
        cfg = safe_load(f)
    pgm_path = map_yaml_path.parent / cfg['image']
    image = cv2.imread(str(pgm_path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f'failed to load map image: {pgm_path}')
    resolution = float(cfg['resolution'])
    origin_xy = (float(cfg['origin'][0]), float(cfg['origin'][1]))
    canvas = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return canvas, resolution, origin_xy


def world_to_pixel(
    x: float,
    y: float,
    resolution: float,
    origin_xy: Tuple[float, float],
    image_shape: Tuple[int, int, int],
) -> Tuple[int, int]:
    ox, oy = origin_xy
    px = int(round((x - ox) / resolution))
    py = int(round((y - oy) / resolution))
    py = image_shape[0] - 1 - py
    return px, py


def scale_canvas(image: np.ndarray, width: int, height: int) -> np.ndarray:
    return cv2.resize(image, (width, height), interpolation=cv2.INTER_NEAREST)


def load_metrics(metrics_path: Path) -> Dict[int, Dict[str, str]]:
    if not metrics_path.exists():
        return {}
    with open(metrics_path, 'r', encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    return {int(row['episode']): row for row in rows}


def load_trajectory(path: Path) -> List[Tuple[float, float, float]]:
    points = []
    with open(path, 'r', encoding='utf-8') as f:
        reader = csv.DictReader(f)
        for row in reader:
            x = row.get('x')
            y = row.get('y')
            t_sec = row.get('t_sec')
            if x is None or y is None or t_sec is None:
                continue
            points.append((float(x), float(y), float(t_sec)))
    return points


def pick_episode(metrics: Dict[int, Dict[str, str]], input_dir: Path) -> int:
    successful = sorted(
        (episode for episode, row in metrics.items() if int(row.get('success', '0')) == 1),
        key=lambda episode: float(metrics[episode].get('time_to_goal_sec', 'inf')),
    )
    if successful:
        return successful[0]
    traj_files = sorted(input_dir.glob('traj_episode_*.csv'))
    if not traj_files:
        raise FileNotFoundError(f'no trajectory files found in {input_dir}')
    return int(traj_files[0].stem.rsplit('_', 1)[-1])


def draw_grid(canvas: np.ndarray, step: int = 10) -> None:
    height, width = canvas.shape[:2]
    for x in range(0, width, step):
        cv2.line(canvas, (x, 0), (x, height - 1), GRID_COLOR, 1)
    for y in range(0, height, step):
        cv2.line(canvas, (0, y), (width - 1, y), GRID_COLOR, 1)


def render_map_frame(
    base_map: np.ndarray,
    points: List[Tuple[float, float, float]],
    metrics_row: Dict[str, str],
    episode: int,
    resolution: float,
    origin_xy: Tuple[float, float],
    size: Tuple[int, int],
    progress: float,
) -> np.ndarray:
    color = SUCCESS_COLOR if int(metrics_row.get('success', '0')) else FAIL_COLOR
    panel_w, panel_h = size
    map_with_grid = base_map.copy()
    draw_grid(map_with_grid)
    frame = scale_canvas(map_with_grid, panel_w - 32, panel_h - 140)
    canvas = np.full((panel_h, panel_w, 3), PANEL_BG, dtype=np.uint8)
    canvas[96:96 + frame.shape[0], 16:16 + frame.shape[1]] = frame

    pixel_points = [world_to_pixel(x, y, resolution, origin_xy, base_map.shape) for x, y, _ in points]
    scale_x = (panel_w - 32) / base_map.shape[1]
    scale_y = (panel_h - 140) / base_map.shape[0]
    pixel_points = [
        (16 + int(round(px * scale_x)), 96 + int(round(py * scale_y)))
        for px, py in pixel_points
    ]

    upto = max(1, min(len(pixel_points), int(round(progress * len(pixel_points)))))
    visible = pixel_points[:upto]
    for i in range(1, len(visible)):
        cv2.line(canvas, visible[i - 1], visible[i], color, 3)
    cv2.circle(canvas, pixel_points[0], 7, START_COLOR, -1)
    cv2.circle(canvas, pixel_points[-1], 7, GOAL_COLOR, -1)
    cv2.circle(canvas, visible[-1], 8, ROBOT_COLOR, -1)

    current_idx = min(upto - 1, len(points) - 1)
    current_t = points[current_idx][2]
    cv2.putText(canvas, f'Episode {episode}', (18, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TEXT_COLOR, 2, cv2.LINE_AA)
    cv2.putText(canvas, f'success={metrics_row.get("success", "0")} collision={metrics_row.get("collision", "0")} timeout={metrics_row.get("timeout", "0")}', (18, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.50, TEXT_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, f'route time={current_t:.1f}s', (18, 82), cv2.FONT_HERSHEY_SIMPLEX, 0.58, TEXT_COLOR, 2, cv2.LINE_AA)
    cv2.putText(canvas, 'Start', (pixel_points[0][0] + 10, pixel_points[0][1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, INFO_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, 'Goal', (pixel_points[-1][0] + 10, pixel_points[-1][1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.45, INFO_COLOR, 1, cv2.LINE_AA)
    cv2.putText(canvas, 'Route schematic on map', (18, panel_h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2, cv2.LINE_AA)
    return canvas


def render_video(
    input_video: Path,
    input_dir: Path,
    output_path: Path,
    map_yaml_path: Path,
    episode: int,
    output_fps: int,
    max_duration_sec: Optional[float],
) -> None:
    metrics = load_metrics(input_dir / 'metrics.csv')
    traj_path = input_dir / f'traj_episode_{episode}.csv'
    if not traj_path.exists():
        raise FileNotFoundError(f'missing trajectory file: {traj_path}')
    points = load_trajectory(traj_path)
    if not points:
        raise RuntimeError(f'empty trajectory: {traj_path}')

    base_map, resolution, origin_xy = load_map(map_yaml_path)
    metrics_row = metrics.get(episode, {})

    cap = cv2.VideoCapture(str(input_video))
    if not cap.isOpened():
        raise RuntimeError(f'failed to open video: {input_video}')

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    route_duration = max(points[-1][2], 1e-6)
    source_duration = frame_count / src_fps if frame_count > 0 else route_duration
    duration = min(source_duration, route_duration)
    if max_duration_sec is not None and max_duration_sec > 0:
        duration = min(duration, max_duration_sec)
    target_frame_count = max(1, int(round(duration * output_fps)))

    out_w, out_h = 1600, 720
    left_w = 1040
    right_w = out_w - left_w
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*'mp4v'),
        output_fps,
        (out_w, out_h),
    )
    if not writer.isOpened():
        raise RuntimeError(f'failed to open video writer for {output_path}')

    try:
        for out_idx in range(target_frame_count):
            source_frame_idx = min(frame_count - 1, int(round((out_idx / output_fps) * src_fps))) if frame_count > 0 else out_idx
            if frame_count > 0:
                cap.set(cv2.CAP_PROP_POS_FRAMES, source_frame_idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                break
            current_time = min(duration, out_idx / output_fps)
            progress = min(1.0, current_time / route_duration)

            left = cv2.resize(frame, (left_w, out_h), interpolation=cv2.INTER_AREA)
            right = render_map_frame(
                base_map,
                points,
                metrics_row,
                episode,
                resolution,
                origin_xy,
                (right_w, out_h),
                progress,
            )
            composed = np.hstack([left, right])
            cv2.putText(
                composed,
                'Original video + route overview',
                (26, 36),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.9,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            cv2.putText(
                composed,
                f't={current_time:.1f}s',
                (26, out_h - 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
            writer.write(composed)
    finally:
        cap.release()
        writer.release()


def default_map_yaml() -> Path:
    share = Path(get_package_share_directory('go2_research_suite'))
    return share / 'maps' / 'simple.yaml'


def main(argv=None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('input_dir', help='Directory containing metrics.csv and traj_episode_*.csv')
    parser.add_argument('--video', default='/home/xiaoya/scenario.mp4', help='Source video file')
    parser.add_argument('--output', default='', help='Output mp4 path')
    parser.add_argument('--map-yaml', default=str(default_map_yaml()), help='Map yaml file used for the route panel')
    parser.add_argument('--episode', type=int, default=0, help='Trajectory episode to visualize, 0 means auto-pick')
    parser.add_argument('--fps', type=int, default=30)
    parser.add_argument('--max-duration-sec', type=float, default=0.0, help='Optional cap on output duration, 0 disables the cap')
    args = parser.parse_args(argv)

    input_dir = Path(args.input_dir).resolve()
    metrics = load_metrics(input_dir / 'metrics.csv')
    episode = args.episode if args.episode > 0 else pick_episode(metrics, input_dir)
    output_path = Path(args.output).resolve() if args.output else input_dir / 'plots' / f'route_overlay_episode_{episode}.mp4'
    output_path.parent.mkdir(parents=True, exist_ok=True)
    render_video(
        Path(args.video).resolve(),
        input_dir,
        output_path,
        Path(args.map_yaml).resolve(),
        episode,
        args.fps,
        args.max_duration_sec if args.max_duration_sec > 0 else None,
    )
    print(output_path)


if __name__ == '__main__':
    main()

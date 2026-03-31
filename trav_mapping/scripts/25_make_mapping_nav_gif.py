#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
from PIL import Image


def load_traj_csv(path: str) -> List[Tuple[int, float, float, float]]:
    rows = []
    with open(path, "r") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            rows.append((int(float(row[0])), float(row[1]), float(row[2]), float(row[3])))
    rows.sort(key=lambda item: item[0])
    return rows


def load_map_metadata(yaml_path: str) -> Tuple[float, float, float]:
    resolution = None
    origin = None
    for line in Path(yaml_path).read_text().splitlines():
        line = line.strip()
        if line.startswith("resolution:"):
            resolution = float(line.split(":", 1)[1].strip())
        elif line.startswith("origin:"):
            values = line.split("[", 1)[1].split("]", 1)[0]
            origin = [float(part.strip()) for part in values.split(",")]
    if resolution is None or origin is None:
        raise ValueError(f"Failed to parse map metadata from {yaml_path}")
    return resolution, origin[0], origin[1]


def world_to_grid(x: float, y: float, resolution: float, origin_x: float, origin_y: float, height: int) -> Tuple[int, int]:
    gx = int(round((x - origin_x) / resolution))
    gy = height - 1 - int(round((y - origin_y) / resolution))
    return gx, gy


def load_free_mask(map_pgm: str) -> np.ndarray:
    img = cv2.imread(map_pgm, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise SystemExit(f"Failed to read map image: {map_pgm}")
    return img >= 200


def fit_panel(img: np.ndarray, width: int, height: int, bg=(18, 18, 18)) -> np.ndarray:
    out = np.full((height, width, 3), bg, dtype=np.uint8)
    if img is None or img.size == 0:
        return out
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    scale = min(width / float(img.shape[1]), height / float(img.shape[0]))
    new_w = max(1, int(round(img.shape[1] * scale)))
    new_h = max(1, int(round(img.shape[0] * scale)))
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    x0 = (width - new_w) // 2
    y0 = (height - new_h) // 2
    out[y0:y0 + new_h, x0:x0 + new_w] = resized
    return out


def expand_box_to_aspect(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    img_w: int,
    img_h: int,
    target_aspect: float,
    min_span: float,
) -> Tuple[int, int, int, int]:
    span_w = max(float(min_span), x1 - x0 + 1.0)
    span_h = max(float(min_span), y1 - y0 + 1.0)
    cx = 0.5 * (x0 + x1)
    cy = 0.5 * (y0 + y1)

    if span_w / max(span_h, 1e-6) < target_aspect:
        span_w = span_h * target_aspect
    else:
        span_h = span_w / max(target_aspect, 1e-6)

    span_w = min(span_w, float(img_w))
    span_h = min(span_h, float(img_h))

    left = cx - 0.5 * span_w
    top = cy - 0.5 * span_h
    right = left + span_w
    bottom = top + span_h

    if left < 0.0:
        right -= left
        left = 0.0
    if top < 0.0:
        bottom -= top
        top = 0.0
    if right > img_w:
        left -= right - img_w
        right = float(img_w)
    if bottom > img_h:
        top -= bottom - img_h
        bottom = float(img_h)

    left = max(0, int(math.floor(left)))
    top = max(0, int(math.floor(top)))
    right = min(img_w, int(math.ceil(right)))
    bottom = min(img_h, int(math.ceil(bottom)))
    return left, top, right, bottom


def trail_focus_bbox(
    camera_traj: Sequence[Tuple[int, float, float, float]],
    frame_idx: int,
    resolution: float,
    origin_x: float,
    origin_y: float,
    img_h: int,
    img_w: int,
    target_aspect: float,
    margin_m: float,
    min_span_m: float,
) -> Tuple[int, int, int, int]:
    partial_cells = [
        world_to_grid(x, y, resolution, origin_x, origin_y, img_h)
        for traj_frame, x, y, _ in camera_traj
        if traj_frame <= frame_idx
    ]
    if not partial_cells:
        return 0, 0, img_w, img_h

    xs = np.asarray([cell[0] for cell in partial_cells], dtype=np.float32)
    ys = np.asarray([cell[1] for cell in partial_cells], dtype=np.float32)
    pad_px = max(24.0, float(margin_m) / max(resolution, 1e-6))
    min_span_px = max(80.0, float(min_span_m) / max(resolution, 1e-6))
    return expand_box_to_aspect(
        xs.min() - pad_px,
        ys.min() - pad_px,
        xs.max() + pad_px,
        ys.max() + pad_px,
        img_w=img_w,
        img_h=img_h,
        target_aspect=target_aspect,
        min_span=min_span_px,
    )


def render_mapping_progress_panel(
    progress_img: np.ndarray,
    frame_idx: int,
    camera_traj: Sequence[Tuple[int, float, float, float]],
    resolution: float,
    origin_x: float,
    origin_y: float,
    panel_w: int,
    panel_h: int,
    mapping_view: str,
    mapping_focus_margin_m: float,
    mapping_focus_min_span_m: float,
) -> np.ndarray:
    if mapping_view == "full":
        return fit_panel(progress_img, panel_w, panel_h)

    x0, y0, x1, y1 = trail_focus_bbox(
        camera_traj=camera_traj,
        frame_idx=frame_idx,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
        img_h=progress_img.shape[0],
        img_w=progress_img.shape[1],
        target_aspect=panel_w / float(max(panel_h, 1)),
        margin_m=mapping_focus_margin_m,
        min_span_m=mapping_focus_min_span_m,
    )
    crop = progress_img[y0:y1, x0:x1]
    return fit_panel(crop, panel_w, panel_h)


def make_info_panel(width: int, height: int, title: str, lines: Sequence[str]) -> np.ndarray:
    panel = np.full((height, width, 3), (22, 24, 28), dtype=np.uint8)
    cv2.putText(panel, title, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (245, 245, 245), 2, cv2.LINE_AA)
    y = 82
    for line in lines:
        cv2.putText(panel, line, (20, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (220, 220, 220), 2, cv2.LINE_AA)
        y += 34
    return panel


def compose_canvas(left: np.ndarray, right: np.ndarray, header: str, footer: str) -> np.ndarray:
    panel_h = max(left.shape[0], right.shape[0])
    left = fit_panel(left, left.shape[1], panel_h)
    right = fit_panel(right, right.shape[1], panel_h)
    body = np.hstack([left, right])
    header_h = 72
    canvas = np.full((panel_h + header_h, body.shape[1], 3), (10, 12, 16), dtype=np.uint8)
    canvas[header_h:, :] = body
    cv2.putText(canvas, header, (18, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (250, 250, 250), 2, cv2.LINE_AA)
    cv2.putText(canvas, footer, (18, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1, cv2.LINE_AA)
    return canvas


def read_frame_at(cap: cv2.VideoCapture, frame_idx: int) -> np.ndarray:
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(frame_idx)))
    ok, frame = cap.read()
    if not ok:
        raise RuntimeError(f"Failed to read frame {frame_idx}")
    return frame


def draw_stage_label(frame: np.ndarray, text: str) -> np.ndarray:
    out = frame.copy()
    cv2.rectangle(out, (12, 12), (280, 54), (0, 0, 0), -1)
    cv2.putText(out, text, (22, 41), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
    return out


def render_navigation_map(
    free_mask: np.ndarray,
    camera_traj: Sequence[Tuple[int, float, float, float]],
    route_traj: Sequence[Tuple[int, float, float, float]],
    route_idx: int,
    resolution: float,
    origin_x: float,
    origin_y: float,
) -> np.ndarray:
    img = np.full((free_mask.shape[0], free_mask.shape[1], 3), 26, dtype=np.uint8)
    img[free_mask] = (233, 238, 242)

    camera_cells = [
        world_to_grid(x, y, resolution, origin_x, origin_y, free_mask.shape[0])
        for _, x, y, _ in camera_traj
    ]
    for a, b in zip(camera_cells, camera_cells[1:]):
        cv2.line(img, a, b, (90, 150, 230), 1, cv2.LINE_AA)

    route_cells = [
        world_to_grid(x, y, resolution, origin_x, origin_y, free_mask.shape[0])
        for _, x, y, _ in route_traj
    ]
    for a, b in zip(route_cells, route_cells[1:]):
        cv2.line(img, a, b, (155, 155, 155), 1, cv2.LINE_AA)

    route_idx = max(0, min(route_idx, len(route_cells) - 1))
    progress_cells = route_cells[: route_idx + 1]
    for a, b in zip(progress_cells, progress_cells[1:]):
        cv2.line(img, a, b, (255, 150, 40), 2, cv2.LINE_AA)

    if camera_cells:
        cv2.circle(img, camera_cells[0], 5, (60, 200, 90), -1)
    if route_cells:
        cv2.circle(img, route_cells[-1], 5, (60, 60, 235), -1)
    if progress_cells:
        cv2.circle(img, progress_cells[-1], 5, (0, 0, 255), -1)

    cv2.putText(img, "Navigation rollout on final map", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (245, 245, 245), 2, cv2.LINE_AA)
    return img


def discover_progress_frames(progress_dir: str) -> List[Path]:
    paths = sorted(Path(progress_dir).glob("*.png"))
    if not paths:
        raise SystemExit(f"No progress PNGs found in {progress_dir}")
    return paths


def main():
    ap = argparse.ArgumentParser(description="Create a GIF that shows map building and navigation rollout")
    ap.add_argument("--video", required=True)
    ap.add_argument("--progress_dir", required=True)
    ap.add_argument("--map_pgm", required=True)
    ap.add_argument("--map_yaml", required=True)
    ap.add_argument("--camera_traj", required=True)
    ap.add_argument("--route_traj", required=True)
    ap.add_argument("--gif_out", required=True)
    ap.add_argument("--overlay_video", default="")
    ap.add_argument("--gif_fps", type=float, default=8.0)
    ap.add_argument("--mapping_sample", type=int, default=1)
    ap.add_argument("--nav_sample", type=int, default=1)
    ap.add_argument("--panel_w", type=int, default=480)
    ap.add_argument("--panel_h", type=int, default=320)
    ap.add_argument("--mapping_view", choices=["trail_focus", "full"], default="trail_focus")
    ap.add_argument("--mapping_focus_margin_m", type=float, default=7.5)
    ap.add_argument("--mapping_focus_min_span_m", type=float, default=12.0)
    ap.add_argument("--mapping_only", action="store_true")
    args = ap.parse_args()

    progress_paths = discover_progress_frames(args.progress_dir)
    camera_traj = load_traj_csv(args.camera_traj)
    route_traj = load_traj_csv(args.route_traj)
    free_mask = load_free_mask(args.map_pgm)
    resolution, origin_x, origin_y = load_map_metadata(args.map_yaml)

    video_path = args.overlay_video if args.overlay_video and Path(args.overlay_video).exists() else args.video
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit(f"Failed to open panel video: {video_path}")

    frames: List[Image.Image] = []
    selected_progress = progress_paths[:: max(1, args.mapping_sample)]
    for i, progress_path in enumerate(selected_progress):
        frame_idx = int(progress_path.stem)
        left = read_frame_at(cap, frame_idx)
        left = draw_stage_label(left, "Mapping")
        right = cv2.imread(str(progress_path))
        if right is None:
            continue
        right = render_mapping_progress_panel(
            progress_img=right,
            frame_idx=frame_idx,
            camera_traj=camera_traj,
            resolution=resolution,
            origin_x=origin_x,
            origin_y=origin_y,
            panel_w=args.panel_w,
            panel_h=args.panel_h,
            mapping_view=args.mapping_view,
            mapping_focus_margin_m=args.mapping_focus_margin_m,
            mapping_focus_min_span_m=args.mapping_focus_min_span_m,
        )
        footer = f"frame {frame_idx}  |  map growth {i + 1}/{len(selected_progress)}"
        canvas = compose_canvas(
            fit_panel(left, args.panel_w, args.panel_h),
            right,
            "Stage 1: Global map building from video",
            footer,
        )
        frames.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))

    if not args.mapping_only:
        last_progress_idx = int(progress_paths[-1].stem)
        last_video_frame = read_frame_at(cap, last_progress_idx)

        selected_nav_indices = list(range(0, len(route_traj), max(1, args.nav_sample)))
        if selected_nav_indices[-1] != len(route_traj) - 1:
            selected_nav_indices.append(len(route_traj) - 1)

        for nav_idx in selected_nav_indices:
            left = make_info_panel(
                args.panel_w,
                args.panel_h,
                "Navigation",
                [
                    f"waypoint {nav_idx + 1}/{len(route_traj)}",
                    f"route x={route_traj[nav_idx][1]:.2f} m",
                    f"route y={route_traj[nav_idx][2]:.2f} m",
                    "orange: planned route progress",
                    "red: current navigation position",
                ],
            )
            thumb = draw_stage_label(last_video_frame, "Navigation")
            thumb = fit_panel(thumb, args.panel_w - 40, 140)
            left[-thumb.shape[0] - 18 : -18, 20 : 20 + thumb.shape[1]] = thumb

            right = render_navigation_map(
                free_mask,
                camera_traj,
                route_traj,
                nav_idx,
                resolution,
                origin_x,
                origin_y,
            )
            footer = f"route progress {nav_idx + 1}/{len(route_traj)}"
            canvas = compose_canvas(
                left,
                fit_panel(right, args.panel_w, args.panel_h),
                "Stage 2: Navigation rollout over the final map",
                footer,
            )
            frames.append(Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)))

    cap.release()

    if not frames:
        raise SystemExit("No GIF frames were created")

    out_path = Path(args.gif_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    duration_ms = int(round(1000.0 / max(1e-3, args.gif_fps)))
    frames[0].save(
        out_path,
        save_all=True,
        append_images=frames[1:],
        duration=duration_ms,
        loop=0,
        optimize=False,
        disposal=2,
    )
    print(f"[DONE] gif={out_path} frames={len(frames)} fps={args.gif_fps}")


if __name__ == "__main__":
    main()

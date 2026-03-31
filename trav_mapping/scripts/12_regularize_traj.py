#!/usr/bin/env python3
import argparse
import csv
import math
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


def load_traj_csv(path: Path) -> List[Tuple[int, float, float, float]]:
    rows = []
    with path.open("r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            rows.append((int(float(row[0])), float(row[1]), float(row[2]), float(row[3])))
    rows.sort(key=lambda item: item[0])
    return rows


def moving_average(values: np.ndarray, window: int) -> np.ndarray:
    window = max(1, int(window))
    if window <= 1 or values.size == 0:
        return values.copy()
    if window % 2 == 0:
        window += 1
    pad = window // 2
    padded = np.pad(values, (pad, pad), mode="edge")
    kernel = np.full(window, 1.0 / float(window), dtype=np.float64)
    return np.convolve(padded, kernel, mode="valid")


def project_heading_to_yaw(dx: float, dy: float, fallback: float) -> float:
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return fallback
    return math.atan2(-dx, dy)


def pick_forward_axis(points: np.ndarray, mode: str) -> np.ndarray:
    start = points[0]
    end = points[-1]
    endpoint_axis = end - start
    endpoint_norm = np.linalg.norm(endpoint_axis)

    if mode == "endpoint" and endpoint_norm > 1e-9:
        return endpoint_axis / endpoint_norm

    centered = points - points.mean(axis=0, keepdims=True)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    if endpoint_norm > 1e-9 and np.dot(axis, endpoint_axis) < 0.0:
        axis = -axis
    axis_norm = np.linalg.norm(axis)
    if axis_norm > 1e-9:
        return axis / axis_norm
    if endpoint_norm > 1e-9:
        return endpoint_axis / endpoint_norm
    raise SystemExit("Trajectory has no usable displacement for regularization")


def cumulative_distances(points: np.ndarray) -> np.ndarray:
    if len(points) == 0:
        return np.zeros((0,), dtype=np.float64)
    deltas = points[1:] - points[:-1]
    steps = np.linalg.norm(deltas, axis=1)
    return np.concatenate([np.zeros((1,), dtype=np.float64), np.cumsum(steps)])


def regularize_traj(
    rows: Sequence[Tuple[int, float, float, float]],
    axis_mode: str,
    lateral_scale: float,
    lateral_window: int,
) -> List[Tuple[int, float, float, float]]:
    points = np.asarray([(x, y) for _, x, y, _ in rows], dtype=np.float64)
    start = points[0]
    end = points[-1]
    axis = pick_forward_axis(points, axis_mode)
    normal = np.asarray([-axis[1], axis[0]], dtype=np.float64)

    total_path = cumulative_distances(points)
    endpoint_dist = float(np.linalg.norm(end - start))
    if endpoint_dist < 1e-9:
        endpoint_dist = float(total_path[-1])
    if endpoint_dist < 1e-9:
        endpoint_dist = 1.0

    forward = total_path * (endpoint_dist / max(float(total_path[-1]), 1e-9))
    rel = points - start
    lateral = rel @ normal
    lateral = moving_average(lateral, lateral_window) * float(lateral_scale)

    out = []
    prev_yaw = rows[0][3]
    for idx, (frame, _, _, _) in enumerate(rows):
        xy = start + forward[idx] * axis + lateral[idx] * normal
        if idx + 1 < len(rows):
            next_xy = start + forward[idx + 1] * axis + lateral[idx + 1] * normal
            yaw = project_heading_to_yaw(float(next_xy[0] - xy[0]), float(next_xy[1] - xy[1]), prev_yaw)
            prev_yaw = yaw
        else:
            yaw = prev_yaw
        out.append((frame, float(xy[0]), float(xy[1]), float(yaw)))
    return out


def straightness(points: Sequence[Tuple[float, float]]) -> float:
    if len(points) < 2:
        return 1.0
    length = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(points, points[1:]))
    end_to_end = math.hypot(points[-1][0] - points[0][0], points[-1][1] - points[0][1])
    return end_to_end / max(length, 1e-9)


def save_traj_csv(path: Path, rows: Sequence[Tuple[int, float, float, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x", "y", "yaw"])
        writer.writerows(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description="Regularize a noisy camera trajectory into an almost-straight walk")
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--axis_mode", choices=["auto", "endpoint", "pca"], default="auto")
    ap.add_argument("--lateral_scale", type=float, default=0.06)
    ap.add_argument("--lateral_window", type=int, default=41)
    args = ap.parse_args()

    in_path = Path(args.in_csv)
    out_path = Path(args.out_csv)
    rows = load_traj_csv(in_path)
    if not rows:
        raise SystemExit(f"Empty trajectory: {in_path}")

    axis_mode = "pca" if args.axis_mode == "auto" else args.axis_mode
    regularized = regularize_traj(rows, axis_mode, args.lateral_scale, args.lateral_window)
    save_traj_csv(out_path, regularized)

    old_xy = [(x, y) for _, x, y, _ in rows]
    new_xy = [(x, y) for _, x, y, _ in regularized]
    print(
        f"[DONE] in={in_path} out={out_path} "
        f"straightness_old={straightness(old_xy):.4f} straightness_new={straightness(new_xy):.4f}"
    )


if __name__ == "__main__":
    main()

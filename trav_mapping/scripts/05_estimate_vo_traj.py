#!/usr/bin/env python3
import argparse
import csv
import math
import re
from pathlib import Path

import cv2
import numpy as np


def parse_cam_yaml(path: Path):
    text = path.read_text()

    def grab(name: str, cast=float):
        m = re.search(rf"^{re.escape(name)}:\s+([^\n#]+)", text, flags=re.MULTILINE)
        if not m:
            raise ValueError(f"Missing {name} in {path}")
        return cast(m.group(1).strip().strip('"'))

    fx = grab("Camera1.fx")
    fy = grab("Camera1.fy")
    cx = grab("Camera1.cx")
    cy = grab("Camera1.cy")
    width = grab("Camera.width", int)
    height = grab("Camera.height", int)
    return fx, fy, cx, cy, width, height


def load_timestamps(path: Path):
    values = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            values.append(float(line))
    return values


def project_heading_to_yaw(dx: float, dz: float, fallback: float):
    norm = math.hypot(dx, dz)
    if norm < 1e-9:
        return fallback
    # mp.py treats yaw=0 as "forward along +y" in the 2D map plane.
    return math.atan2(-dx, dz)


def main():
    ap = argparse.ArgumentParser(description="Fallback monocular VO path estimator")
    ap.add_argument("--images_dir", required=True)
    ap.add_argument("--timestamps", required=True)
    ap.add_argument("--cam_yaml", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--work_w", type=int, default=960)
    ap.add_argument("--max_corners", type=int, default=2000)
    ap.add_argument("--min_points", type=int, default=80)
    ap.add_argument("--ransac_thresh", type=float, default=1.0)
    ap.add_argument("--step_scale", type=float, default=0.10,
                    help="Scale per-frame translation step in arbitrary units")
    ap.add_argument("--global_scale", type=float, default=1.0,
                    help="Extra multiplier applied to the final planar trajectory")
    args = ap.parse_args()

    images_dir = Path(args.images_dir)
    image_paths = sorted(images_dir.glob("*.png"))
    if not image_paths:
        raise SystemExit(f"No PNG images found in {images_dir}")

    timestamps = load_timestamps(Path(args.timestamps))
    if len(timestamps) != len(image_paths):
        raise SystemExit(
            f"timestamps/image count mismatch: {len(timestamps)} vs {len(image_paths)}"
        )

    fx, fy, cx, cy, orig_w, orig_h = parse_cam_yaml(Path(args.cam_yaml))
    scale = min(1.0, args.work_w / float(orig_w)) if args.work_w > 0 else 1.0
    K = np.array(
        [[fx * scale, 0.0, cx * scale], [0.0, fy * scale, cy * scale], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    prev = cv2.imread(str(image_paths[0]), cv2.IMREAD_GRAYSCALE)
    if prev is None:
        raise SystemExit(f"Failed to read {image_paths[0]}")
    if scale != 1.0:
        prev = cv2.resize(prev, (int(round(prev.shape[1] * scale)), int(round(prev.shape[0] * scale))))

    R_world = np.eye(3, dtype=np.float64)
    pos_world = np.zeros(3, dtype=np.float64)
    prev_yaw = 0.0

    rows = [(0, 0.0, 0.0, 0.0)]

    lk = dict(
        winSize=(21, 21),
        maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
    )

    for i in range(1, len(image_paths)):
        cur = cv2.imread(str(image_paths[i]), cv2.IMREAD_GRAYSCALE)
        if cur is None:
            rows.append((i, rows[-1][1], rows[-1][2], rows[-1][3]))
            continue
        if scale != 1.0:
            cur = cv2.resize(cur, (prev.shape[1], prev.shape[0]))

        pts_prev = cv2.goodFeaturesToTrack(
            prev,
            maxCorners=args.max_corners,
            qualityLevel=0.01,
            minDistance=8,
            blockSize=7,
        )

        if pts_prev is None or len(pts_prev) < args.min_points:
            rows.append((i, rows[-1][1], rows[-1][2], rows[-1][3]))
            prev = cur
            continue

        pts_cur, status, _ = cv2.calcOpticalFlowPyrLK(prev, cur, pts_prev, None, **lk)
        if pts_cur is None or status is None:
            rows.append((i, rows[-1][1], rows[-1][2], rows[-1][3]))
            prev = cur
            continue

        status = status.reshape(-1).astype(bool)
        p0 = pts_prev.reshape(-1, 2)[status]
        p1 = pts_cur.reshape(-1, 2)[status]

        if len(p0) < args.min_points:
            rows.append((i, rows[-1][1], rows[-1][2], rows[-1][3]))
            prev = cur
            continue

        E, mask = cv2.findEssentialMat(
            p1,
            p0,
            K,
            method=cv2.RANSAC,
            prob=0.999,
            threshold=args.ransac_thresh,
        )
        if E is None:
            rows.append((i, rows[-1][1], rows[-1][2], rows[-1][3]))
            prev = cur
            continue

        _, R, t, mask_pose = cv2.recoverPose(E, p1, p0, K)
        delta_cam = (-R.T @ t).reshape(3)
        planar = np.array([delta_cam[0], delta_cam[2]], dtype=np.float64)
        planar_norm = np.linalg.norm(planar)
        if planar_norm > 1e-9:
            median_flow = float(np.median(np.linalg.norm(p1 - p0, axis=1)))
            step = args.step_scale * max(0.25, min(4.0, median_flow / max(K[0, 0], 1.0)))
            delta_cam *= step / np.linalg.norm(delta_cam)

        pos_world = pos_world + R_world @ delta_cam
        R_world = R_world @ R.T

        dx = float(pos_world[0] - rows[-1][1])
        dz = float(pos_world[2] - rows[-1][2])
        prev_yaw = project_heading_to_yaw(dx, dz, prev_yaw)
        rows.append((i, float(pos_world[0]), float(pos_world[2]), prev_yaw))
        prev = cur

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "yaw"])
        for frame, x, y, yaw in rows:
            w.writerow([frame, args.global_scale * x, args.global_scale * y, yaw])

    print(f"wrote {out_path} frames={len(rows)}")


if __name__ == "__main__":
    main()

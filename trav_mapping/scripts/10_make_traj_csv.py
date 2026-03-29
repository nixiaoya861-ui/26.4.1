#!/usr/bin/env python3
import argparse
import csv
import math


def quat_to_yaw(qx, qy, qz, qw):
    siny = 2.0 * (qw * qz + qx * qy)
    cosy = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny, cosy)


def project_heading_to_yaw(dx, dy, fallback):
    norm = math.hypot(dx, dy)
    if norm < 1e-9:
        return fallback
    # Keep the same map convention as the fallback VO pipeline:
    # yaw=0 means "forward along +y" in the 2D map.
    return math.atan2(-dx, dy)


def load_tum(path, plane_axes):
    traj = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 8:
                continue
            t = float(parts[0])
            tx = float(parts[1])
            ty = float(parts[2])
            tz = float(parts[3])
            qx = float(parts[4])
            qy = float(parts[5])
            qz = float(parts[6])
            qw = float(parts[7])
            if plane_axes == "xy":
                x, y = tx, ty
            elif plane_axes == "yz":
                x, y = ty, tz
            else:
                x, y = tx, tz
            yaw = quat_to_yaw(qx, qy, qz, qw)
            traj.append((t, x, y, yaw))
    traj.sort(key=lambda row: row[0])
    return traj


def load_timestamps(path):
    ts = []
    with open(path, "r") as f:
        for i, line in enumerate(f):
            line = line.strip()
            if not line:
                continue
            ts.append((i, float(line)))
    return ts


def nearest_pose(traj, t):
    lo, hi = 0, len(traj) - 1
    if hi < 0:
        return None
    if t <= traj[0][0]:
        return traj[0]
    if t >= traj[-1][0]:
        return traj[-1]
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if traj[mid][0] <= t:
            lo = mid
        else:
            hi = mid
    a, b = traj[lo], traj[hi]
    return a if abs(a[0] - t) <= abs(b[0] - t) else b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tum", required=True)
    ap.add_argument("--timestamps", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--plane_axes", choices=["xy", "xz", "yz"], default="xz")
    ap.add_argument("--yaw_source", choices=["translation", "quaternion"], default="translation")
    args = ap.parse_args()

    traj = load_tum(args.tum, args.plane_axes)
    ts = load_timestamps(args.timestamps)
    if not traj:
        raise SystemExit(f"No poses found in {args.tum}")

    rows = []
    x0 = traj[0][1]
    y0 = traj[0][2]
    for frame, t in ts:
        pose = nearest_pose(traj, t)
        if pose is None:
            rows.append([frame, 0.0, 0.0, 0.0])
            continue
        _, x, y, yaw_q = pose
        rows.append([frame, args.scale * (x - x0), args.scale * (y - y0), yaw_q])

    if args.yaw_source == "translation":
        prev_yaw = 0.0
        for i, row in enumerate(rows):
            dx = 0.0
            dy = 0.0
            for j in range(i + 1, len(rows)):
                dx = rows[j][1] - row[1]
                dy = rows[j][2] - row[2]
                if math.hypot(dx, dy) > 1e-9:
                    break
            yaw = project_heading_to_yaw(dx, dy, prev_yaw)
            row[3] = yaw
            prev_yaw = yaw

    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame", "x", "y", "yaw"])
        w.writerows(rows)

    print("wrote", args.out, "frames", len(ts), "poses", len(traj), "plane_axes", args.plane_axes)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import csv
import heapq
import math
from pathlib import Path

import cv2
import numpy as np


def load_traj_csv(path):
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


def load_map_metadata(yaml_path):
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


def world_to_grid(x, y, resolution, origin_x, origin_y, height):
    gx = int(round((x - origin_x) / resolution))
    gy = height - 1 - int(round((y - origin_y) / resolution))
    return gx, gy


def grid_to_world(gx, gy, resolution, origin_x, origin_y, height):
    x = origin_x + gx * resolution
    y = origin_y + (height - 1 - gy) * resolution
    return float(x), float(y)


def nearest_free_cell(free_mask, cell):
    x, y = cell
    if 0 <= x < free_mask.shape[1] and 0 <= y < free_mask.shape[0] and free_mask[y, x]:
        return cell
    ys, xs = np.where(free_mask)
    if ys.size == 0:
        raise ValueError("Map has no traversable cells")
    dist2 = (xs - x) ** 2 + (ys - y) ** 2
    idx = int(np.argmin(dist2))
    return int(xs[idx]), int(ys[idx])


def choose_goal_cell(component_mask, start_cell, resolution, min_goal_dist, seed):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    inner = cv2.erode(component_mask.astype(np.uint8), kernel, iterations=1) > 0
    candidates_mask = inner if np.any(inner) else component_mask
    ys, xs = np.where(candidates_mask)
    if ys.size == 0:
        raise ValueError("No traversable candidates available for goal selection")

    start_x, start_y = start_cell
    dists = np.hypot((xs - start_x) * resolution, (ys - start_y) * resolution)
    keep = dists >= float(min_goal_dist)
    if not np.any(keep):
        keep = dists >= max(1.0, float(min_goal_dist) * 0.5)
    if not np.any(keep):
        best = int(np.argmax(dists))
        return int(xs[best]), int(ys[best])

    xs = xs[keep]
    ys = ys[keep]
    dists = dists[keep]
    order = np.argsort(dists)
    tail = order[max(0, int(len(order) * 0.35)) :]
    rng = np.random.default_rng(seed)
    choice = int(rng.choice(tail if tail.size > 0 else order))
    return int(xs[choice]), int(ys[choice])


def astar_path(free_mask, start, goal):
    width = free_mask.shape[1]
    height = free_mask.shape[0]
    moves = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, math.sqrt(2.0)),
        (-1, 1, math.sqrt(2.0)),
        (1, -1, math.sqrt(2.0)),
        (1, 1, math.sqrt(2.0)),
    ]

    heap = [(0.0, start)]
    g_cost = {start: 0.0}
    parent = {start: None}

    def heuristic(cell):
        return math.hypot(goal[0] - cell[0], goal[1] - cell[1])

    while heap:
        _, cell = heapq.heappop(heap)
        if cell == goal:
            break
        for dx, dy, cost in moves:
            nx = cell[0] + dx
            ny = cell[1] + dy
            if nx < 0 or nx >= width or ny < 0 or ny >= height or not free_mask[ny, nx]:
                continue
            new_cost = g_cost[cell] + cost
            nxt = (nx, ny)
            if new_cost >= g_cost.get(nxt, float("inf")):
                continue
            g_cost[nxt] = new_cost
            parent[nxt] = cell
            heapq.heappush(heap, (new_cost + heuristic(nxt), nxt))

    if goal not in parent:
        raise ValueError("Failed to find a route to the sampled goal")

    path = []
    cur = goal
    while cur is not None:
        path.append(cur)
        cur = parent[cur]
    path.reverse()
    return path


def raster_line(a, b):
    x0, y0 = a
    x1, y1 = b
    dx = abs(x1 - x0)
    dy = -abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx + dy
    while True:
        yield x0, y0
        if x0 == x1 and y0 == y1:
            break
        e2 = 2 * err
        if e2 >= dy:
            err += dy
            x0 += sx
        if e2 <= dx:
            err += dx
            y0 += sy


def has_line_of_sight(free_mask, a, b):
    for x, y in raster_line(a, b):
        if not free_mask[y, x]:
            return False
    return True


def simplify_path(free_mask, path):
    if len(path) <= 2:
        return path
    simplified = [path[0]]
    idx = 0
    while idx < len(path) - 1:
        next_idx = idx + 1
        furthest = next_idx
        while next_idx < len(path) and has_line_of_sight(free_mask, simplified[-1], path[next_idx]):
            furthest = next_idx
            next_idx += 1
        simplified.append(path[furthest])
        idx = furthest
    return simplified


def resample_world_path(points, step_m):
    if len(points) <= 1:
        return points
    out = [points[0]]
    for start, end in zip(points, points[1:]):
        dist = math.hypot(end[0] - start[0], end[1] - start[1])
        if dist < 1e-6:
            continue
        steps = max(1, int(math.ceil(dist / max(step_m, 1e-3))))
        for idx in range(1, steps + 1):
            alpha = idx / float(steps)
            x = (1.0 - alpha) * start[0] + alpha * end[0]
            y = (1.0 - alpha) * start[1] + alpha * end[1]
            out.append((x, y))
    return out


def path_with_yaw(points):
    rows = []
    if not points:
        return rows
    for idx, point in enumerate(points):
        if idx + 1 < len(points):
            nxt = points[idx + 1]
            yaw = math.atan2(nxt[1] - point[1], nxt[0] - point[0]) - math.pi / 2.0
        elif rows:
            yaw = rows[-1][3]
        else:
            yaw = 0.0
        rows.append((idx, point[0], point[1], yaw))
    return rows


def save_route_csv(path, rows):
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "x", "y", "yaw"])
        writer.writerows(rows)


def render_global_map(
    out_path,
    free_mask,
    camera_traj,
    route_points,
    start_cell,
    goal_cell,
    resolution,
    origin_x,
    origin_y,
):
    img = np.full((free_mask.shape[0], free_mask.shape[1], 3), 26, dtype=np.uint8)
    img[free_mask] = (233, 238, 242)

    trail = [
        world_to_grid(x, y, resolution, origin_x, origin_y, free_mask.shape[0])
        for _, x, y, _ in camera_traj
    ]
    for a, b in zip(trail, trail[1:]):
        cv2.line(img, a, b, (40, 144, 245), 2, cv2.LINE_AA)

    route_cells = [
        world_to_grid(x, y, resolution, origin_x, origin_y, free_mask.shape[0])
        for x, y in route_points
    ]
    for a, b in zip(route_cells, route_cells[1:]):
        cv2.line(img, a, b, (255, 150, 40), 2, cv2.LINE_AA)

    cv2.circle(img, start_cell, 6, (60, 200, 90), -1)
    cv2.circle(img, goal_cell, 6, (60, 60, 235), -1)
    cv2.putText(
        img,
        "Global map: free space + trail + route",
        (12, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.50,
        (245, 245, 245),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        img,
        "green=start  red=goal  blue=camera trail  orange=traj.csv",
        (12, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), img)


def main():
    ap = argparse.ArgumentParser(description="Plan a random-goal route on the generated traversability map")
    ap.add_argument("--map_pgm", required=True)
    ap.add_argument("--map_yaml", required=True)
    ap.add_argument("--camera_traj", required=True)
    ap.add_argument("--out", required=True, help="planned route csv output")
    ap.add_argument("--vis", required=True, help="global map visualization png")
    ap.add_argument("--goal_seed", type=int, default=7)
    ap.add_argument("--min_goal_dist", type=float, default=4.0)
    ap.add_argument("--route_step_m", type=float, default=0.20)
    args = ap.parse_args()

    map_img = cv2.imread(args.map_pgm, cv2.IMREAD_UNCHANGED)
    if map_img is None:
        raise SystemExit(f"Failed to read map image: {args.map_pgm}")
    free_mask = map_img >= 250
    resolution, origin_x, origin_y = load_map_metadata(args.map_yaml)

    camera_traj = load_traj_csv(args.camera_traj)
    if not camera_traj:
        raise SystemExit("Empty camera trajectory csv")

    start_world = (camera_traj[0][1], camera_traj[0][2])
    start_cell = world_to_grid(start_world[0], start_world[1], resolution, origin_x, origin_y, free_mask.shape[0])
    start_cell = nearest_free_cell(free_mask, start_cell)

    nlabels, labels = cv2.connectedComponents(free_mask.astype(np.uint8), connectivity=8)
    if nlabels <= 1:
        raise SystemExit("Traversability map has no connected free-space component")
    component_id = labels[start_cell[1], start_cell[0]]
    if component_id == 0:
        raise SystemExit("Start pose is not connected to free space")
    component_mask = labels == component_id

    goal_cell = choose_goal_cell(
        component_mask=component_mask,
        start_cell=start_cell,
        resolution=resolution,
        min_goal_dist=args.min_goal_dist,
        seed=args.goal_seed,
    )
    path_pixels = astar_path(component_mask, start_cell, goal_cell)
    path_pixels = simplify_path(component_mask, path_pixels)

    route_points = [
        grid_to_world(gx, gy, resolution, origin_x, origin_y, free_mask.shape[0])
        for gx, gy in path_pixels
    ]
    route_points = resample_world_path(route_points, args.route_step_m)
    rows = path_with_yaw(route_points)
    save_route_csv(args.out, rows)
    render_global_map(
        out_path=args.vis,
        free_mask=component_mask,
        camera_traj=camera_traj,
        route_points=route_points,
        start_cell=start_cell,
        goal_cell=goal_cell,
        resolution=resolution,
        origin_x=origin_x,
        origin_y=origin_y,
    )

    goal_world = grid_to_world(goal_cell[0], goal_cell[1], resolution, origin_x, origin_y, free_mask.shape[0])
    print(
        f"[DONE] route={args.out} waypoints={len(rows)} "
        f"start=({rows[0][1]:.2f},{rows[0][2]:.2f}) goal=({goal_world[0]:.2f},{goal_world[1]:.2f})"
    )


if __name__ == "__main__":
    main()

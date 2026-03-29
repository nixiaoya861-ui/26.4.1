import csv
import json
import math
import os
import random
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple

from ament_index_python.packages import get_package_share_directory
from yaml import safe_load


def ensure_dir(path: str) -> str:
    Path(path).mkdir(parents=True, exist_ok=True)
    return path


def parse_region_mask(mask: str) -> Optional[Tuple[float, float, float, float]]:
    if not mask or not mask.strip():
        return None
    parts = [float(x.strip()) for x in mask.split(',')]
    if len(parts) != 4:
        raise ValueError('region_mask must be "xmin,ymin,xmax,ymax"')
    xmin, ymin, xmax, ymax = parts
    return min(xmin, xmax), min(ymin, ymax), max(xmin, xmax), max(ymin, ymax)


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


def occupancy_to_grid(data: Sequence[int], width: int, height: int) -> List[List[int]]:
    return [list(data[row * width:(row + 1) * width]) for row in range(height)]


def iter_circle_offsets(radius_cells: int) -> Iterable[Tuple[int, int]]:
    rr = radius_cells * radius_cells
    for dy in range(-radius_cells, radius_cells + 1):
        for dx in range(-radius_cells, radius_cells + 1):
            if dx * dx + dy * dy <= rr:
                yield dx, dy


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def save_json(path: str, payload: dict) -> None:
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def append_csv_row(path: str, fieldnames: Sequence[str], row: dict) -> None:
    exists = os.path.exists(path)
    with open(path, 'a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def load_goals_file(path: str) -> List[Tuple[float, float]]:
    goals: List[Tuple[float, float]] = []
    with open(path, 'r', encoding='utf-8') as f:
        raw = f.read()

    try:
        payload = safe_load(raw)
    except Exception:
        payload = None

    if isinstance(payload, list):
        for item in payload:
            if isinstance(item, dict):
                if 'x' not in item or 'y' not in item:
                    raise ValueError(f'invalid goal entry: {item!r}')
                goals.append((float(item['x']), float(item['y'])))
            elif isinstance(item, (list, tuple)) and len(item) >= 2:
                goals.append((float(item[0]), float(item[1])))
            else:
                raise ValueError(f'invalid goal entry: {item!r}')
        return goals

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        parts = [float(x.strip()) for x in line.split(',')]
        if len(parts) != 2:
            raise ValueError(f'invalid goal line: {line}')
        goals.append((parts[0], parts[1]))
    return goals


def resolve_benchmark_file(benchmark_name: str) -> str:
    if not benchmark_name:
        raise ValueError('benchmark_name must not be empty')
    pkg_share = Path(get_package_share_directory('go2_research_suite'))
    candidate = pkg_share / 'benchmark' / benchmark_name
    if candidate.suffix != '.yaml':
        candidate = candidate.with_suffix('.yaml')
    if not candidate.exists():
        raise FileNotFoundError(f'benchmark file not found: {candidate}')
    return str(candidate)


def random_rng(seed: int) -> random.Random:
    return random.Random(int(seed))

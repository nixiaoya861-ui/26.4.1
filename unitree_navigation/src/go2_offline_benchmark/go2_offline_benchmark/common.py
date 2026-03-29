import csv
import json
import math
import os
from pathlib import Path
from typing import List, Tuple

from ament_index_python.packages import get_package_share_directory
from yaml import safe_load


def ensure_parent(path: str) -> str:
    Path(path).expanduser().resolve().parent.mkdir(parents=True, exist_ok=True)
    return path


def append_csv_row(path: str, fieldnames: List[str], row: dict) -> None:
    path = str(Path(path).expanduser().resolve())
    ensure_parent(path)
    exists = Path(path).exists()
    with open(path, 'a', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def save_json(path: str, payload: dict) -> None:
    path = str(Path(path).expanduser().resolve())
    ensure_parent(path)
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, indent=2, sort_keys=True)


def yaw_to_quaternion(yaw: float) -> Tuple[float, float, float, float]:
    half = yaw * 0.5
    return 0.0, 0.0, math.sin(half), math.cos(half)


def load_map_yaml_from_package(package_name: str, map_name: str = 'simple.yaml') -> str:
    share = Path(get_package_share_directory(package_name))
    candidate = share / 'maps' / map_name
    if not candidate.exists():
        raise FileNotFoundError(candidate)
    return str(candidate)


def load_yaml(path: str):
    with open(path, 'r', encoding='utf-8') as f:
        return safe_load(f)

#!/usr/bin/env python3
import csv
import math
import os
from pathlib import Path
from typing import Dict, List, Tuple

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def load_traj_csv(path: Path) -> np.ndarray:
    rows: List[Tuple[float, float, float, float]] = []
    with path.open("r", encoding="utf-8") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) < 4:
                continue
            rows.append((float(row[0]), float(row[1]), float(row[2]), float(row[3])))
    if not rows:
        raise ValueError(f"Empty trajectory file: {path}")
    return np.asarray(rows, dtype=np.float64)


def load_map_metadata(yaml_path: Path) -> Tuple[float, float, float]:
    resolution = None
    origin_x = None
    origin_y = None
    for raw_line in yaml_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line.startswith("resolution:"):
            resolution = float(line.split(":", 1)[1].strip())
        elif line.startswith("origin:"):
            values = line.split("[", 1)[1].split("]", 1)[0]
            parts = [float(item.strip()) for item in values.split(",")]
            origin_x = parts[0]
            origin_y = parts[1]
    if resolution is None or origin_x is None or origin_y is None:
        raise ValueError(f"Failed to parse map metadata from {yaml_path}")
    return resolution, origin_x, origin_y


def cumulative_distance(xy: np.ndarray) -> np.ndarray:
    if len(xy) <= 1:
        return np.zeros((len(xy),), dtype=np.float64)
    steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    return np.concatenate([[0.0], np.cumsum(steps)])


def format_value(value: float, decimals: int = 3) -> str:
    return f"{value:.{decimals}f}"


def compute_stats(name: str, traj: np.ndarray) -> Dict[str, float]:
    xy = traj[:, 1:3]
    yaw = np.unwrap(traj[:, 3])
    steps = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
    yaw_steps = np.rad2deg(np.abs(np.diff(yaw)))
    path_len = float(np.sum(steps))
    displacement = float(np.hypot(xy[-1, 0] - xy[0, 0], xy[-1, 1] - xy[0, 1]))
    bbox_width = float(np.max(xy[:, 0]) - np.min(xy[:, 0]))
    bbox_height = float(np.max(xy[:, 1]) - np.min(xy[:, 1]))
    return {
        "trajectory": name,
        "samples": int(len(traj)),
        "path_length_m": path_len,
        "net_displacement_m": displacement,
        "straightness": 0.0 if path_len <= 1e-9 else displacement / path_len,
        "mean_step_m": float(np.mean(steps)) if len(steps) else 0.0,
        "median_step_m": float(np.median(steps)) if len(steps) else 0.0,
        "max_step_m": float(np.max(steps)) if len(steps) else 0.0,
        "mean_abs_yaw_change_deg": float(np.mean(yaw_steps)) if len(yaw_steps) else 0.0,
        "start_x_m": float(xy[0, 0]),
        "start_y_m": float(xy[0, 1]),
        "end_x_m": float(xy[-1, 0]),
        "end_y_m": float(xy[-1, 1]),
        "bbox_width_m": bbox_width,
        "bbox_height_m": bbox_height,
    }


def write_full_stats_csv(path: Path, rows: List[Dict[str, float]]) -> None:
    fieldnames = [
        "trajectory",
        "samples",
        "path_length_m",
        "net_displacement_m",
        "straightness",
        "mean_step_m",
        "median_step_m",
        "max_step_m",
        "mean_abs_yaw_change_deg",
        "start_x_m",
        "start_y_m",
        "end_x_m",
        "end_y_m",
        "bbox_width_m",
        "bbox_height_m",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            formatted = {}
            for key in fieldnames:
                value = row[key]
                if isinstance(value, (int, np.integer)):
                    formatted[key] = int(value)
                elif isinstance(value, str):
                    formatted[key] = value
                else:
                    formatted[key] = format_value(float(value), 4)
            writer.writerow(formatted)


def build_compact_table_rows(rows: List[Dict[str, float]]) -> Tuple[List[str], List[List[str]]]:
    headers = [
        "Trajectory",
        "Samples",
        "Length (m)",
        "Disp. (m)",
        "Straightness",
        "Mean step (m)",
        "Max step (m)",
        "Mean |Δyaw| (deg)",
    ]
    body = []
    for row in rows:
        body.append([
            row["trajectory"],
            str(int(row["samples"])),
            format_value(row["path_length_m"], 3),
            format_value(row["net_displacement_m"], 3),
            format_value(row["straightness"], 3),
            format_value(row["mean_step_m"], 3),
            format_value(row["max_step_m"], 3),
            format_value(row["mean_abs_yaw_change_deg"], 2),
        ])
    return headers, body


def write_markdown_table(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    sep = ["---"] * len(headers)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(sep) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def latex_escape(text: str) -> str:
    return (
        text.replace("\\", "\\textbackslash{}")
        .replace("&", "\\&")
        .replace("%", "\\%")
        .replace("_", "\\_")
        .replace("#", "\\#")
    )


def write_latex_table(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    align = "l" + "r" * (len(headers) - 1)
    lines = [
        "\\begin{tabular}{" + align + "}",
        "\\hline",
        " & ".join(latex_escape(header) for header in headers) + " \\\\",
        "\\hline",
    ]
    for row in rows:
        lines.append(" & ".join(latex_escape(cell) for cell in row) + " \\\\")
    lines.extend(["\\hline", "\\end{tabular}", ""])
    path.write_text("\n".join(lines), encoding="utf-8")


def save_table_preview(path: Path, headers: List[str], rows: List[List[str]]) -> None:
    fig, ax = plt.subplots(figsize=(11.0, 1.8 + 0.45 * len(rows)))
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    table.scale(1.0, 1.4)
    for (row, col), cell in table.get_celld().items():
        if row == 0:
            cell.set_text_props(weight="bold", color="black")
            cell.set_facecolor("#E9EEF5")
        else:
            cell.set_facecolor("#FFFFFF" if row % 2 else "#F6F8FB")
        cell.set_edgecolor("#AAB7C4")
    fig.tight_layout()
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Times"],
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#D7DEE8",
            "grid.linewidth": 0.8,
            "grid.alpha": 0.9,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 10,
        }
    )


def save_figure_all(fig: plt.Figure, prefix: Path) -> None:
    fig.savefig(prefix.with_suffix(".png"), dpi=400, bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(prefix.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)


def plot_route_map(
    out_prefix: Path,
    map_img: np.ndarray,
    extent: Tuple[float, float, float, float],
    camera_traj: np.ndarray,
    planned_traj: np.ndarray,
    stats_camera: Dict[str, float],
    stats_plan: Dict[str, float],
) -> None:
    fig, ax = plt.subplots(figsize=(8.4, 6.6))
    ax.imshow(map_img, cmap="gray", extent=extent, origin="upper", vmin=0, vmax=255)

    ax.plot(
        camera_traj[:, 1],
        camera_traj[:, 2],
        color="#1F77B4",
        linewidth=2.0,
        alpha=0.92,
        label=f"Camera trajectory ({stats_camera['path_length_m']:.2f} m)",
    )
    ax.plot(
        planned_traj[:, 1],
        planned_traj[:, 2],
        color="#E67E22",
        linewidth=2.6,
        alpha=0.98,
        label=f"Planned route ({stats_plan['path_length_m']:.2f} m)",
    )

    ax.scatter(
        [planned_traj[0, 1]],
        [planned_traj[0, 2]],
        s=65,
        c="#2CA25F",
        edgecolors="white",
        linewidths=1.0,
        zorder=5,
        label="Start",
    )
    ax.scatter(
        [planned_traj[-1, 1]],
        [planned_traj[-1, 2]],
        s=75,
        c="#C0392B",
        edgecolors="white",
        linewidths=1.0,
        zorder=5,
        label="Planned goal",
    )
    ax.scatter(
        [camera_traj[-1, 1]],
        [camera_traj[-1, 2]],
        s=55,
        c="#34495E",
        edgecolors="white",
        linewidths=0.8,
        zorder=5,
        label="Camera end",
    )

    ax.set_title("Traversability Map with Camera Trajectory and Planned Route")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper right", frameon=True, facecolor="white", framealpha=0.96)

    note = (
        f"Samples: camera={int(stats_camera['samples'])}, planned={int(stats_plan['samples'])}\n"
        f"Length ratio (planned/camera) = {stats_plan['path_length_m'] / max(stats_camera['path_length_m'], 1e-9):.3f}"
    )
    ax.text(
        0.015,
        0.02,
        note,
        transform=ax.transAxes,
        fontsize=9.5,
        bbox={"facecolor": "white", "edgecolor": "#C7D0D9", "alpha": 0.92, "boxstyle": "round,pad=0.3"},
    )
    fig.tight_layout()
    save_figure_all(fig, out_prefix)


def plot_profiles(
    out_prefix: Path,
    camera_traj: np.ndarray,
    planned_traj: np.ndarray,
) -> None:
    camera_xy = camera_traj[:, 1:3]
    planned_xy = planned_traj[:, 1:3]
    camera_steps = np.hypot(np.diff(camera_xy[:, 0]), np.diff(camera_xy[:, 1]))
    planned_steps = np.hypot(np.diff(planned_xy[:, 0]), np.diff(planned_xy[:, 1]))
    camera_cum = cumulative_distance(camera_xy)
    planned_cum = cumulative_distance(planned_xy)
    camera_yaw_deg = np.rad2deg(np.unwrap(camera_traj[:, 3]))
    planned_yaw_deg = np.rad2deg(np.unwrap(planned_traj[:, 3]))
    camera_yaw_change = np.rad2deg(np.abs(np.diff(np.unwrap(camera_traj[:, 3]))))
    planned_yaw_change = np.rad2deg(np.abs(np.diff(np.unwrap(planned_traj[:, 3]))))

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))
    ax = axes[0, 0]
    ax.plot(np.arange(len(camera_cum)), camera_cum, color="#1F77B4", linewidth=2.0, label="Camera trajectory")
    ax.plot(np.arange(len(planned_cum)), planned_cum, color="#E67E22", linewidth=2.2, label="Planned route")
    ax.set_title("Cumulative Path Length")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Distance (m)")
    ax.legend(loc="upper left", frameon=True, facecolor="white")

    ax = axes[0, 1]
    ax.plot(np.arange(1, len(camera_steps) + 1), camera_steps, color="#1F77B4", linewidth=1.6, label="Camera step")
    ax.plot(np.arange(1, len(planned_steps) + 1), planned_steps, color="#E67E22", linewidth=1.9, label="Planned step")
    ax.set_title("Per-step Translation")
    ax.set_xlabel("Step index")
    ax.set_ylabel("Step length (m)")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    ax = axes[1, 0]
    ax.plot(np.arange(len(camera_yaw_deg)), camera_yaw_deg, color="#1F77B4", linewidth=1.8, label="Camera yaw")
    ax.plot(np.arange(len(planned_yaw_deg)), planned_yaw_deg, color="#E67E22", linewidth=2.0, label="Planned yaw")
    ax.set_title("Yaw Profile")
    ax.set_xlabel("Sample index")
    ax.set_ylabel("Yaw (deg)")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    ax = axes[1, 1]
    ax.plot(np.arange(1, len(camera_yaw_change) + 1), camera_yaw_change, color="#1F77B4", linewidth=1.6, label="Camera |Δyaw|")
    ax.plot(np.arange(1, len(planned_yaw_change) + 1), planned_yaw_change, color="#E67E22", linewidth=1.9, label="Planned |Δyaw|")
    ax.set_title("Absolute Yaw Change per Step")
    ax.set_xlabel("Step index")
    ax.set_ylabel("|Δyaw| (deg)")
    ax.legend(loc="upper right", frameon=True, facecolor="white")

    for ax in axes.flat:
        ax.xaxis.set_major_locator(plt.MaxNLocator(6))
        ax.yaxis.set_major_locator(plt.MaxNLocator(6))
    fig.suptitle("Trajectory Profiles for Paper-ready Quantitative Visualization", y=0.98)
    fig.tight_layout()
    save_figure_all(fig, out_prefix)


def write_summary(path: Path, camera_stats: Dict[str, float], planned_stats: Dict[str, float]) -> None:
    length_ratio = planned_stats["path_length_m"] / max(camera_stats["path_length_m"], 1e-9)
    end_distance = math.hypot(
        planned_stats["end_x_m"] - camera_stats["end_x_m"],
        planned_stats["end_y_m"] - camera_stats["end_y_m"],
    )
    lines = [
        "Paper figure summary",
        f"Camera trajectory length: {camera_stats['path_length_m']:.3f} m",
        f"Planned route length: {planned_stats['path_length_m']:.3f} m",
        f"Length ratio (planned/camera): {length_ratio:.3f}",
        f"Camera net displacement: {camera_stats['net_displacement_m']:.3f} m",
        f"Planned net displacement: {planned_stats['net_displacement_m']:.3f} m",
        f"Endpoint distance between trajectories: {end_distance:.3f} m",
        f"Camera samples: {int(camera_stats['samples'])}",
        f"Planned samples: {int(planned_stats['samples'])}",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    output_dir = root / "outputs"
    paper_dir = output_dir / "paper_figures"
    paper_dir.mkdir(parents=True, exist_ok=True)

    configure_style()

    camera_traj = load_traj_csv(output_dir / "camera_traj.csv")
    planned_traj = load_traj_csv(output_dir / "traj.csv")
    resolution, origin_x, origin_y = load_map_metadata(output_dir / "trav_map.yaml")
    map_img = cv2.imread(str(output_dir / "trav_map.pgm"), cv2.IMREAD_GRAYSCALE)
    if map_img is None:
        raise RuntimeError("Failed to read trav_map.pgm")

    height, width = map_img.shape[:2]
    extent = (
        origin_x,
        origin_x + width * resolution,
        origin_y,
        origin_y + height * resolution,
    )

    camera_stats = compute_stats("Camera VO trajectory", camera_traj)
    planned_stats = compute_stats("Planned route", planned_traj)
    stats_rows = [camera_stats, planned_stats]

    write_full_stats_csv(paper_dir / "trajectory_statistics.csv", stats_rows)
    headers, body = build_compact_table_rows(stats_rows)
    write_markdown_table(paper_dir / "trajectory_statistics.md", headers, body)
    write_latex_table(paper_dir / "trajectory_statistics.tex", headers, body)
    save_table_preview(paper_dir / "trajectory_statistics_table.png", headers, body)

    plot_route_map(
        paper_dir / "figure_route_map",
        map_img,
        extent,
        camera_traj,
        planned_traj,
        camera_stats,
        planned_stats,
    )
    plot_profiles(paper_dir / "figure_trajectory_profiles", camera_traj, planned_traj)
    write_summary(paper_dir / "trajectory_summary.txt", camera_stats, planned_stats)

    print("[DONE] wrote paper-ready assets:")
    for path in sorted(paper_dir.iterdir()):
        if path.is_file():
            print(" -", path)


if __name__ == "__main__":
    main()

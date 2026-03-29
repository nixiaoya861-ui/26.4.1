import argparse
import csv
import json
from pathlib import Path
from statistics import mean, median
from typing import Dict, List

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

plt.rcParams.update({
    'figure.figsize': (7.2, 4.4),
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.18,
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 11,
    'legend.frameon': False,
    'savefig.dpi': 180,
})

PRIMARY = '#1f4e79'
ACCENT = '#c56a1a'
DANGER = '#9c2f2f'
NEUTRAL = '#6b7280'


def safe_float(value: str, default: float = 0.0) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def load_config(run_dir: Path) -> Dict:
    cfg_path = run_dir / 'config.json'
    if not cfg_path.exists():
        return {}
    with open(cfg_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def summarize_run(run_dir: Path, rows: List[Dict]) -> Dict:
    config = load_config(run_dir)
    success_rate = sum(int(row['success']) for row in rows) / len(rows)
    collision_rate = sum(int(row['collision']) for row in rows) / len(rows)
    timeout_rate = sum(int(row.get('timeout', 0)) for row in rows) / len(rows)
    min_clearances = [safe_float(row['min_clearance_m']) for row in rows]
    times = [safe_float(row['time_to_goal_sec']) for row in rows]
    path_lengths = [safe_float(row['path_length_m']) for row in rows]
    speeds = [safe_float(row['avg_speed_mps']) for row in rows]
    stops = [safe_float(row['stop_count']) for row in rows]
    brightness = [safe_float(row.get('avg_image_brightness', 0.0)) for row in rows]
    contrast = [safe_float(row.get('avg_image_contrast', 0.0)) for row in rows]
    quality = [safe_float(row.get('avg_vision_quality', 0.0)) for row in rows]
    image_age = [safe_float(row.get('avg_image_age_sec', 0.0)) for row in rows]
    summary = {
        'run_dir': run_dir,
        'rows': rows,
        'config': config,
        'num_episodes': len(rows),
        'delay_ms': safe_float(config.get('delay_ms', rows[0].get('delay_ms', 0.0))),
        'jitter_ms': safe_float(config.get('jitter_ms', rows[0].get('jitter_ms', 0.0))),
        'drop_rate': safe_float(config.get('drop_rate', rows[0].get('drop_rate', 0.0))),
        'fn_rate': safe_float(config.get('fn_rate', rows[0].get('fn_rate', 0.0))),
        'fp_rate': safe_float(config.get('fp_rate', rows[0].get('fp_rate', 0.0))),
        'seed': config.get('seed', rows[0].get('seed', 0)),
        'goals_mode': config.get('goals_mode', ''),
        'benchmark_name': config.get('benchmark_name', ''),
        'success_rate': success_rate,
        'collision_rate': collision_rate,
        'timeout_rate': timeout_rate,
        'min_clearances': min_clearances,
        'time_to_goal': times,
        'path_lengths': path_lengths,
        'speeds': speeds,
        'stops': stops,
        'brightness': brightness,
        'contrast': contrast,
        'quality': quality,
        'image_age': image_age,
        'avg_time_to_goal_sec': mean(times),
        'median_time_to_goal_sec': median(times),
        'avg_path_length_m': mean(path_lengths),
        'avg_speed_mps': mean(speeds),
        'avg_stop_count': mean(stops),
        'mean_min_clearance_m': mean(min_clearances),
        'min_min_clearance_m': min(min_clearances),
        'avg_image_brightness': mean(brightness),
        'avg_image_contrast': mean(contrast),
        'avg_vision_quality': mean(quality),
        'avg_image_age_sec': mean(image_age),
    }
    return summary


def load_runs(root: Path) -> List[Dict]:
    if (root / 'metrics.csv').exists():
        run_dirs = [root]
    else:
        run_dirs = sorted(path for path in root.iterdir() if path.is_dir() and (path / 'metrics.csv').exists())

    runs: List[Dict] = []
    for run_dir in run_dirs:
        with open(run_dir / 'metrics.csv', 'r', encoding='utf-8') as f:
            rows = list(csv.DictReader(f))
        if rows:
            runs.append(summarize_run(run_dir, rows))
    return runs


def ensure_plot_dir(root: Path) -> Path:
    out_dir = root / 'plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def write_summary_csv(root: Path, runs: List[Dict]) -> None:
    fields = [
        'run_name', 'num_episodes', 'success_rate', 'collision_rate', 'timeout_rate',
        'avg_time_to_goal_sec', 'median_time_to_goal_sec', 'avg_path_length_m',
        'avg_speed_mps', 'avg_stop_count', 'mean_min_clearance_m', 'min_min_clearance_m',
        'avg_image_brightness', 'avg_image_contrast', 'avg_vision_quality', 'avg_image_age_sec',
        'delay_ms', 'jitter_ms', 'drop_rate', 'fn_rate', 'fp_rate', 'seed',
        'goals_mode', 'benchmark_name'
    ]
    with open(root / 'summary.csv', 'w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for run in runs:
            writer.writerow({
                'run_name': run['run_dir'].name,
                'num_episodes': run['num_episodes'],
                'success_rate': f"{run['success_rate']:.4f}",
                'collision_rate': f"{run['collision_rate']:.4f}",
                'timeout_rate': f"{run['timeout_rate']:.4f}",
                'avg_time_to_goal_sec': f"{run['avg_time_to_goal_sec']:.4f}",
                'median_time_to_goal_sec': f"{run['median_time_to_goal_sec']:.4f}",
                'avg_path_length_m': f"{run['avg_path_length_m']:.4f}",
                'avg_speed_mps': f"{run['avg_speed_mps']:.4f}",
                'avg_stop_count': f"{run['avg_stop_count']:.4f}",
                'mean_min_clearance_m': f"{run['mean_min_clearance_m']:.4f}",
                'min_min_clearance_m': f"{run['min_min_clearance_m']:.4f}",
                'avg_image_brightness': f"{run['avg_image_brightness']:.4f}",
                'avg_image_contrast': f"{run['avg_image_contrast']:.4f}",
                'avg_vision_quality': f"{run['avg_vision_quality']:.4f}",
                'avg_image_age_sec': f"{run['avg_image_age_sec']:.4f}",
                'delay_ms': f"{run['delay_ms']:.4f}",
                'jitter_ms': f"{run['jitter_ms']:.4f}",
                'drop_rate': f"{run['drop_rate']:.4f}",
                'fn_rate': f"{run['fn_rate']:.4f}",
                'fp_rate': f"{run['fp_rate']:.4f}",
                'seed': run['seed'],
                'goals_mode': run['goals_mode'],
                'benchmark_name': run['benchmark_name'],
            })


def annotate_bars(values: List[float]) -> None:
    for idx, value in enumerate(values):
        plt.text(idx, value + 0.01, f'{value:.2f}', ha='center', va='bottom', fontsize=9, color=NEUTRAL)


def plot_summary_bar(runs: List[Dict], out_dir: Path, key: str, title: str, filename: str, color: str) -> None:
    labels = [run['run_dir'].name for run in runs]
    values = [run[key] for run in runs]
    plt.figure(figsize=(max(7.2, len(labels) * 0.95), 4.8))
    plt.bar(range(len(values)), values, color=color, edgecolor='black', linewidth=0.6)
    plt.xticks(range(len(labels)), labels, rotation=28, ha='right')
    plt.ylabel(title)
    plt.ylim(0.0, max(1.0, max(values) * 1.18 if values else 1.0))
    plt.title(title)
    annotate_bars(values)
    plt.tight_layout()
    plt.savefig(out_dir / filename, bbox_inches='tight')
    plt.close()


def plot_latency(runs: List[Dict], out_dir: Path) -> None:
    runs = sorted(runs, key=lambda item: item['delay_ms'])
    x = [run['delay_ms'] for run in runs]
    y = [run['collision_rate'] for run in runs]
    plt.figure()
    plt.plot(x, y, color=DANGER, marker='o', linewidth=2.2, markersize=6)
    plt.xlabel('Injected latency (ms)')
    plt.ylabel('Collision rate')
    plt.title('Collision Rate vs Latency')
    plt.tight_layout()
    plt.savefig(out_dir / 'collision_vs_latency.png', bbox_inches='tight')
    plt.close()


def plot_corruption(runs: List[Dict], out_dir: Path) -> None:
    runs = sorted(runs, key=lambda item: (item['fn_rate'], item['fp_rate']))
    labels = [f"fn={run['fn_rate']:.2f}\nfp={run['fp_rate']:.2f}" for run in runs]
    values = [run['collision_rate'] for run in runs]
    plt.figure(figsize=(max(7.2, len(labels) * 1.0), 4.8))
    plt.bar(range(len(values)), values, color=ACCENT, edgecolor='black', linewidth=0.6)
    plt.xticks(range(len(labels)), labels)
    plt.ylabel('Collision rate')
    plt.title('Collision Rate vs Corruption')
    annotate_bars(values)
    plt.tight_layout()
    plt.savefig(out_dir / 'collision_vs_corruption.png', bbox_inches='tight')
    plt.close()


def plot_box(runs: List[Dict], out_dir: Path, key: str, title: str, filename: str) -> None:
    labels = [run['run_dir'].name for run in runs]
    data = [run[key] for run in runs]
    plt.figure(figsize=(max(7.2, len(labels) * 0.95), 4.8))
    box = plt.boxplot(data, labels=labels, patch_artist=True)
    for patch in box['boxes']:
        patch.set(facecolor='#dbeafe', edgecolor=PRIMARY, linewidth=1.1)
    for median_line in box['medians']:
        median_line.set(color=DANGER, linewidth=1.4)
    plt.xticks(rotation=28, ha='right')
    plt.ylabel(title)
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_dir / filename, bbox_inches='tight')
    plt.close()


def main(argv: List[str] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('input', nargs='?', default='.', help='Run directory or parent directory containing multiple runs')
    args = parser.parse_args(argv)

    root = Path(args.input).resolve()
    runs = load_runs(root)
    if not runs:
        raise SystemExit(f'No metrics.csv found under {root}')

    out_dir = ensure_plot_dir(root)
    write_summary_csv(root, runs)
    plot_summary_bar(runs, out_dir, 'success_rate', 'Success Rate', 'success_rate.png', PRIMARY)
    plot_summary_bar(runs, out_dir, 'collision_rate', 'Collision Rate', 'collision_rate.png', DANGER)
    plot_box(runs, out_dir, 'min_clearances', 'Minimum Clearance (m)', 'min_clearance_boxplot.png')

    distinct_delays = {run['delay_ms'] for run in runs}
    distinct_corruption = {(run['fn_rate'], run['fp_rate']) for run in runs}
    if len(runs) > 1 and len(distinct_delays) > 1:
        plot_latency(runs, out_dir)
    if len(runs) > 1 and len(distinct_corruption) > 1:
        plot_corruption(runs, out_dir)


if __name__ == '__main__':
    main()

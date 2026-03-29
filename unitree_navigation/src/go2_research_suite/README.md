# go2_research_suite

Offline ROS 2 benchmarking package for Go2 navigation experiments with RViz2 visualization, latency injection, map corruption, CSV metrics, automatic plots, benchmark goal libraries, and batch goal execution.

`trav_mapping` 与 Go2 实机导航的整合说明见 `docs/TRAV_MAPPING_GO2.md`。

## Build

```bash
cd /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation
source /opt/ros/$ROS_DISTRO/setup.bash
colcon build --symlink-install --packages-select vision_obstacle_detection go2_research_suite
source install/setup.bash
```

## Baseline

```bash
ros2 launch go2_research_suite offline_research.launch.py \
  out_dir:=$HOME/runs/go2_research/baseline \
  num_episodes:=20
```

## Benchmark Goals

```bash
ros2 launch go2_research_suite offline_research.launch.py \
  goals_mode:=benchmark \
  benchmark_name:=simple_benchmark \
  out_dir:=$HOME/runs/go2_research/benchmark_simple
```

## Custom Goals YAML

```bash
ros2 launch go2_research_suite offline_research.launch.py \
  goals_mode:=file \
  goals_file:=$(ros2 pkg prefix go2_research_suite)/share/go2_research_suite/benchmark/goals_template.yaml \
  out_dir:=$HOME/runs/go2_research/custom_goals
```

## Latency Sweep

```bash
for d in 0 50 100 200 400; do
  ros2 launch go2_research_suite offline_research.launch.py \
    enable_delay:=true \
    delay_ms:=$d \
    rviz:=false \
    out_dir:=$HOME/runs/go2_research/latency_${d}ms
done
ros2 run go2_research_suite plot_metrics $HOME/runs/go2_research
```

## Corruption Sweep

```bash
for fn in 0.0 0.05 0.1; do
  for fp in 0.0 0.02 0.05; do
    ros2 launch go2_research_suite offline_research.launch.py \
      enable_corruptor:=true \
      fn_rate:=$fn \
      fp_rate:=$fp \
      rviz:=false \
      out_dir:=$HOME/runs/go2_research/fn_${fn}_fp_${fp}
  done
done
ros2 run go2_research_suite plot_metrics $HOME/runs/go2_research
```

## Outputs

- `metrics.csv`: one line per episode.
- `summary.csv`: per-run summary table. When plotting a parent experiment directory, this becomes a multi-run summary table.
- `traj_episode_i.csv`: time-stamped trajectory samples for each episode.
- `config.json`: run configuration snapshot.
- `plots/success_rate.png`
- `plots/collision_rate.png`
- `plots/min_clearance_boxplot.png`
- `plots/collision_vs_latency.png` or `plots/collision_vs_corruption.png` for sweeps.

## Metrics

- `success`: reached goal within `goal_tolerance_m`.
- `collision`: robot body radius intersected any occupied grid cell using exact point-to-cell distance.
- `time_to_goal_sec`: elapsed time for episode completion.
- `path_length_m`: integrated traveled distance from odometry.
- `min_clearance_m`: minimum obstacle clearance after subtracting robot radius.
- `avg_speed_mps`: mean speed from odometry.
- `stop_count`: count of transitions into near-zero command velocity.

# Offline Research Suite for Go2 Navigation

## Baseline Run

ros2 launch go2_research_suite offline_research.launch.py

## Delay Sweep

for delay in 0 50 100 200 400; do
  ros2 launch go2_research_suite offline_research.launch.py enable_delay:=true delay_ms:=$delay out_dir:=~/runs/delay_$delay
done

## Corruption Sweep

for fn in 0.0 0.1 0.2; do
  for fp in 0.0 0.1 0.2; do
    ros2 launch go2_research_suite offline_research.launch.py enable_corruptor:=true fn_rate:=$fn fp_rate:=$fp out_dir:=~/runs/corrupt_fn${fn}_fp${fp}
  done
done

## Metrics Explanation

- success: 1 if reached goal within tolerance, 0 otherwise
- collision: 1 if robot footprint overlapped with occupied cells > threshold
- time_to_goal_sec: time taken to reach goal or timeout
- path_length_m: total distance traveled
- min_clearance_m: minimum distance to nearest obstacle during episode
- avg_speed_mps: average linear speed from odom
- stop_count: number of times cmd_vel was near zero

After running the launch, the runs directory will have metrics.csv, config.json, traj files.

Then run ros2 run go2_research_suite plot_metrics <out_dir> to generate plots.
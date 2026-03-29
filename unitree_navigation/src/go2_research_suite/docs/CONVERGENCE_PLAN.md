# Converged Navigation Plan

This repository currently contains three different families of workflows:

- `RealSense + Go2 odom + RTAB-Map` for real-time mapping and navigation.
- `trav_mapping` for offline monocular video to traversability-map / route generation.
- `go2_offline_benchmark` for fault injection, metrics, and video-driven analysis.

The most realistic convergence is **not** to force these into one algorithmic path.
Instead, we converge them on one runtime contract and one recommended progression:

1. `sim_trav`: self-contained closed-loop validation using `sim_go2_camera_node`.
2. `real_rtabmap`: real robot runtime with external `RTAB-Map` and a map-frame odom adapter.
3. `trav_real`: optional execution of an offline `trav_mapping` prior map/route on the real robot.
4. `offline_video_analysis`: open-loop monocular-video analysis only, not command-closed-loop control.

## Runtime contract

All runtime-capable presets converge on the same navigation interface:

- map: `/rtabmap/grid_prob_map`
- navigation odom in map frame: `/nav/odom_in_map` or `/trav_nav/aligned_odom`
- goal: `/goal_pose`
- commands: `/cmd_vel` or `/api/sport/request`

This keeps the planner/controller stable while allowing mapper frontends to vary.

## Why this is the realistic path

- `RTAB-Map` is the only path in this repo with loop-closure-grade SLAM.
- `trav_mapping` is useful as an offline prior generator, but it depends on monocular scale tuning and is not synchronized runtime SLAM.
- `video_map_localizer` is useful for analysis and rapid experiments, but a prerecorded video cannot form a true command-closed-loop system.

## Implemented entry point

Use:

```bash
ros2 launch go2_research_suite converged_stack.launch.py preset:=sim_trav
```

Available presets:

- `preset:=sim_trav`
  - Best self-contained closed loop in this repo today.
- `preset:=real_rtabmap`
  - Assumes camera sync and RTAB-Map are already running externally.
  - Adds `tf_odom_adapter_node` so the controller consumes odom in the `map` frame.
- `preset:=trav_real`
  - Runs `trav_mapping` outputs on the real robot as a prior-map / prior-route executor.
- `preset:=offline_video_analysis`
  - Reuses `go2_offline_benchmark` with `use_video_mapping:=true`.
  - This is analysis / map-building from video, not a command-closed-loop control benchmark.

## Practical rule

If the goal is **real robot online mapping and navigation**, the converged mainline is:

`Go2 odom + camera -> RTAB-Map -> tf_odom_adapter_node -> vision_obstacle_detection_node`

If the goal is **generic monocular video research**, keep it explicitly in the analysis lane and do not treat it as equivalent to the real-time RTAB-Map lane.

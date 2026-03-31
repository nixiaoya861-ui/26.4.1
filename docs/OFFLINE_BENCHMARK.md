# Offline Benchmark for ROS 2 Humble

## Overview

`go2_offline_benchmark` lets this repository run an offline navigation evaluation loop without a real Unitree Go2 or a RealSense camera.
A local video file is published as `/camera/color/image_raw`, optional lighting perturbations and delay/drop faults are injected, a static map is relayed onto `/rtabmap/grid_prob_map`, `vision_obstacle_detection_node` consumes the image/map/odom topics, and `metrics_logger` writes CSV metrics for each goal episode.

`lighting_augmentor` now also supports an optional `Zero-DCE++` low-light enhancement mode for underexposed video frames.

The package lives at `unitree_navigation/src/go2_offline_benchmark` and is implemented as an `ament_python` ROS 2 package.

## Dependencies

On Ubuntu 22.04 + ROS 2 Humble, install the runtime pieces first:

```bash
sudo apt update
sudo apt install -y   ros-humble-cv-bridge   ros-humble-nav2-map-server   ros-humble-nav2-lifecycle-manager   ros-humble-rviz2   python3-opencv   python3-numpy   python3-yaml
```

If `nav2_map_server` is unavailable, the launch file automatically falls back to the built-in `simple_map_server_node`.

## Build

This package is in the `unitree_navigation` workspace:

```bash
cd ~/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select vision_obstacle_detection go2_offline_benchmark
source install/setup.bash
```

## Run

Basic offline run:

```bash
cd ~/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch go2_offline_benchmark offline_video_benchmark.launch.py   video_path:=/absolute/path/to/your_video.mp4
```

Useful variations:

```bash
# Disable lighting augmentation and use the raw image topic directly
ros2 launch go2_offline_benchmark offline_video_benchmark.launch.py   video_path:=/absolute/path/to/your_video.mp4   enable_augmentor:=false

# Enable image delay, jitter and drop
ros2 launch go2_offline_benchmark offline_video_benchmark.launch.py   video_path:=/absolute/path/to/your_video.mp4   enable_delay:=true   delay_target:=image   delay_ms:=120.0   jitter_ms:=40.0   drop_rate:=0.10

# Change the final image topic used by vision_obstacle_detection_node
ros2 launch go2_offline_benchmark offline_video_benchmark.launch.py   video_path:=/absolute/path/to/your_video.mp4   vision_image_topic:=/camera/color/image_aug

# Use the RViz GUI and a different goal topic
ros2 launch go2_offline_benchmark offline_video_benchmark.launch.py   video_path:=/absolute/path/to/your_video.mp4   rviz:=true   goal_topic:=/move_base_simple/goal

# Use Zero-DCE++ for low-light / underexposed enhancement
ros2 launch go2_offline_benchmark offline_video_benchmark.launch.py   video_path:=/absolute/path/to/your_video.mp4   augmentor_mode:=zero_dce   zero_dce_weights:=/absolute/path/to/Epoch99.pth
```

## Launch Graph

`offline_video_benchmark.launch.py` starts this chain:

1. `nav2_map_server` publishing `/map` if available, otherwise `simple_map_server_node`
2. `map_relay_node` forwarding `/map -> /rtabmap/grid_prob_map`
3. `video_image_publisher` publishing video frames and camera info
4. `lighting_augmentor` when `enable_augmentor:=true`
5. `delay_injector` when `enable_delay:=true`
6. `fake_base_node` publishing `/odom` and `odom -> base_link`
7. `vision_obstacle_detection_node`
8. `metrics_logger`
9. `rviz2` when `rviz:=true`

## Key Parameters

### Video source

- `video_path`: local video file path
- `video_fps`: publish rate; set `<= 0` to use the video FPS
- `video_loop`: replay from the beginning when the file ends
- `image_topic`: source image topic, default `/camera/color/image_raw`
- `camera_info_topic`: source camera info topic, default `/camera/color/camera_info`
- `frame_id`: camera frame id, default `camera_link`

### Lighting perturbation

- `enable_augmentor`: enable or disable `lighting_augmentor`
- `augmentor_mode`: `classic` or `zero_dce`
- `gamma`: gamma correction factor
- `brightness`: additive brightness bias in pixel values
- `contrast`: multiplicative contrast scale
- `gaussian_noise_std`: Gaussian noise sigma
- `glare_patch_intensity`: glare strength from `0.0`
- `glare_patch_size`: glare radius as a fraction of the image size
- `glare_patch_x`, `glare_patch_y`: glare center in normalized image coordinates
- `flicker_freq`: sinusoidal flicker frequency in Hz
- `flicker_amp`: flicker amplitude multiplier
- `zero_dce_weights`: path to the upstream `Epoch99.pth` checkpoint
- `zero_dce_device`: `auto`, `cpu`, or `cuda`
- `zero_dce_scale_factor`: downsample factor used by the Zero-DCE++ backbone, default `12`
- `zero_dce_blend_alpha`: blend ratio between enhanced frame and original frame
- `zero_dce_fallback_to_classic`: fall back to the classic gamma/brightness pipeline if Zero-DCE++ init fails

### Delay and frame drop

- `enable_delay`: enable or disable `delay_injector`
- `delay_target`: one of `image`, `odom`, `cmd_vel`
- `delay_ms`: fixed delay in milliseconds
- `jitter_ms`: uniform random jitter in milliseconds
- `drop_rate`: probability in `[0, 1]` of dropping an incoming message
- `queue_size`: queue depth used by the benchmark nodes

### Goal and metrics

- `goal_topic`: default `/goal_pose`; can be changed to `/move_base_simple/goal`
- `goal_tolerance`: goal success radius in meters
- `timeout_sec`: episode timeout
- `occupied_thresh`: occupancy value at or above this threshold counts as occupied
- `output_csv`: CSV output path, default `./runs/metrics.csv`

## CSV Fields

Each new goal starts an episode. The logger writes one row when the episode ends due to success, collision, timeout, or goal replacement.

- `episode`: 1-based episode index
- `success`: `1` if the robot reached the goal within `goal_tolerance`, else `0`
- `collision`: `1` if the robot pose falls in an occupied cell, else `0`
- `timeout`: `1` if the episode exceeded `timeout_sec`, else `0`
- `time_to_goal_sec`: elapsed time until termination
- `path_length_m`: integrated traveled distance from odometry
- `min_clearance_m`: minimum estimated Euclidean distance to the nearest occupied grid cell
- `avg_speed_mps`: average planar speed from odometry
- `replan_count`: number of `/a_star_path` updates during the episode
- `goal_x`, `goal_y`: goal coordinates in the map frame

Example row:

```csv
episode,success,collision,timeout,time_to_goal_sec,path_length_m,min_clearance_m,avg_speed_mps,replan_count,goal_x,goal_y
1,1,0,0,12.834,3.912,0.418,0.305,24,3.500,2.100
```

## Expected Topics

After launch, the most important topics should include:

```bash
/map
/rtabmap/grid_prob_map
/camera/color/image_raw
/camera/color/camera_info
/cmd_vel
/odom
/goal_pose
/a_star_path
/tf
/tf_static
```

If augmentation or delay is enabled, you should also see topics such as `/camera/color/image_aug`, `/camera/color/image_delayed`, `/odom_delayed`, or `/cmd_vel_delayed`.

## Replacing the Video

Only `video_path` needs to change. Any OpenCV-readable local video file can be used:

```bash
ros2 launch go2_offline_benchmark offline_video_benchmark.launch.py   video_path:=/data/benchmarks/factory_run_01.mp4
```

## Notes

- The static map defaults to `unitree_navigation/src/go2_offline_benchmark/maps/simple.yaml`.
- `metrics_logger` also writes a sidecar JSON config file next to the CSV.
- `vision_obstacle_detection_node` is launched in `control_mode:=twist` and consumes the offline image/map/odom topics directly.
- Zero-DCE++ weights are not redistributed here. Put `Epoch99.pth` under `unitree_navigation/src/go2_offline_benchmark/models/zerodce/` or pass `zero_dce_weights:=...` explicitly.
- The upstream Zero-DCE_extension README labels the pretrained model for academic / non-commercial use.

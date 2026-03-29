# Offline Overlay Demo

## What It Does

`offline_video_overlay.launch.py` runs a fully offline ROS 2 Humble demo using `/home/xiaoya/scenario.mp4` and exports an MP4 mosaic containing:

- raw video
- traversability grid overlay projected onto the image
- global trail map built from `/odom`

No Unitree hardware or RealSense is required.

## Build

```bash
cd /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/rtabmap_ws
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select video_bridge

cd /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select go2_research_suite
```

## Run

```bash
source /opt/ros/humble/setup.bash
source /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/rtabmap_ws/install/setup.bash
source /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation/install/setup.bash

ros2 launch go2_research_suite offline_video_overlay.launch.py   video_path:=/home/xiaoya/scenario.mp4   output_mp4:=/tmp/go2_overlay_demo.mp4
```

The launch exits automatically after the recorder writes enough frames to match the source video duration. Set `record_duration_sec` only if you want to override that target duration manually.

## Output

By default the MP4 is written to:

```bash
/tmp/go2_overlay_demo.mp4
```

## Tuning Grid Alignment

The image projection assumes a flat ground plane and a fixed camera pose relative to `base_link`.
If the traversability dots appear too high or too low in the image, tune:

- `camera_height_m`
- `camera_pitch_deg`
- `camera_roll_deg`
- `camera_yaw_deg`
- `fx`, `fy`, `cx`, `cy`
- `sample_stride_cells`

Example:

```bash
ros2 launch go2_research_suite offline_video_overlay.launch.py   video_path:=/home/xiaoya/scenario.mp4   output_mp4:=/tmp/go2_overlay_demo.mp4   camera_height_m:=0.42   camera_pitch_deg:=18.0 \
  sample_stride_cells:=3
```

## Optional Path Overlay

Enable path projection onto the image with:

```bash
ros2 launch go2_research_suite offline_video_overlay.launch.py   enable_path_overlay:=true   path_topic:=/global_path
```

If the specified path topic is absent, the node keeps running and only draws the traversability grid.

# video_bridge

Minimal run commands:

```bash
ros2 run video_bridge video_to_ros_image --ros-args -p video_path:=/home/xiaoya/scenario.mp4
```

```bash
ros2 topic echo /camera/color/image_raw --once
```

Offline camera launch:

```bash
ros2 launch go2_camera_bringup offline_video_camera.launch.py video_path:=/home/xiaoya/scenario.mp4
```

Notes:

- If `fps:=0`, the node publishes at the source video FPS when available, otherwise it falls back to `30.0`.
- If the video cannot be opened, the node logs the full `video_path` and exits with an error.
- If `augment.enable:=true` and `augment.method:=zero_dce`, the node runs Zero-DCE++ low-light enhancement before publishing.
- Zero-DCE++ weights are not redistributed here. Put `Epoch99.pth` under `rtabmap_ws/src/video_bridge/models/zerodce/` or pass `augment.zero_dce_weights:=/abs/path/Epoch99.pth`.
- The upstream Zero-DCE_extension README marks the model/code for academic or non-commercial use.
- If `python3-opencv`, `ros-humble-cv-bridge`, or `ros-humble-camera-info-manager` is missing, the node will fail at startup due to missing runtime modules.
- `odom_time_sync` and `odom_to_tf` are allowed to stay idle when no odometry is available; image publication is independent.
- Install runtime dependencies first:

```bash
sudo apt update
sudo apt install -y python3-opencv ros-humble-cv-bridge ros-humble-camera-info-manager
```

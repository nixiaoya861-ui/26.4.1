# trav_mapping + Unitree Go2 导航集成

这套链路把 `trav_mapping` 生成的可通行全局地图与路线 `traj.csv` 直接接到 Go2 导航控制里，并额外生成三份结果：

- `global_map_go2.png`：障碍/不可通行区域 + 预计路线 + 实际行走轨迹
- `go2_actual_path.csv`：机器狗实际轨迹与累计行走距离
- `go2_mission_summary.json`：规划距离、实际距离、终点误差等摘要

## 1. 先生成 trav_mapping 地图与路线

在仓库根目录运行：

```bash
python3 trav_mapping/scripts/20_build_route_from_video.py \
  --video /home/xiaoya/scenario.mp4 \
  --with_overlay
```

输出文件默认在：

```bash
trav_mapping/outputs/trav_map.yaml
trav_mapping/outputs/traj.csv
trav_mapping/outputs/global_map.png
```

## 2. 编译导航工作区

```bash
cd /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select vision_obstacle_detection go2_research_suite
source install/setup.bash
```

## 3. 启动 Go2 相机与里程计同步

```bash
cd /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/rtabmap_ws
source /opt/ros/humble/setup.bash
source install/setup.bash
ros2 launch go2_camera_bringup camera_odom_tf.launch.py
```

这里需要确保以下话题已经存在：

```bash
/camera/color/image_raw
/utlidar/robot_odom
```

## 4. 直接用 trav_mapping 结果驱动 Go2 自动导航

新开终端：

```bash
source /opt/ros/humble/setup.bash
source /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation/install/setup.bash

ros2 launch go2_research_suite trav_mapping_go2.launch.py \
  map_yaml:=/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/trav_map.yaml \
  traj_csv:=/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/traj.csv \
  raw_odom_topic:=/utlidar/robot_odom \
  image_topic:=/camera/color/image_raw \
  control_mode:=unitree \
  publish_intermediate_goals:=true \
  waypoint_spacing_m:=0.8 \
  waypoint_tolerance_m:=0.35 \
  overlay_png:=/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/global_map_go2.png \
  actual_path_csv:=/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/go2_actual_path.csv \
  summary_path:=/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/go2_mission_summary.json
```

说明：

- `trav_route_manager_node` 会把 `/utlidar/robot_odom` 自动对齐到 `traj.csv` 的起点坐标系。
- `vision_obstacle_detection_node` 会在 `/api/sport/request` 持续发布运动指令。
- 路线按 `traj.csv` 稀疏成若干子目标逐段跟随，使实际轨迹更贴近 `trav_mapping` 规划路线。

## 5. 关键结果话题

```bash
/trav_nav/aligned_odom
/trav_nav/planned_path
/trav_nav/actual_path
/trav_nav/status
/trav_nav/global_map_overlay
/goal_pose
/a_star_path
/api/sport/request
```

## 6. 最终产物

运行后会持续更新：

```bash
/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/global_map_go2.png
/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/go2_actual_path.csv
/home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/trav_mapping/outputs/go2_mission_summary.json
```

其中 `global_map_go2.png` 包含：

- 深色区域：不可通行/未知区域
- 浅色区域：可通行区域
- 橙色：`trav_mapping` 预计路线
- 蓝色：机器狗实际行走轨迹
- 绿色：起点
- 红色：终点

## 7. 手工话题指令

### 7.1 手工发布终点

```bash
ros2 topic pub --once /goal_pose geometry_msgs/msg/PoseStamped \
"{header: {frame_id: map}, pose: {position: {x: 0.03, y: -5.91, z: 0.0}, orientation: {z: -1.0, w: 0.0042}}}"
```

上面坐标可以替换成 `traj.csv` 最后一行的 `x/y/yaw` 对应四元数。

### 7.2 直接给 Go2 发速度指令

前进：

```bash
ros2 topic pub /api/sport/request unitree_api/msg/Request \
"{header: {identity: {api_id: 1008}}, parameter: '{\"x\":0.20,\"y\":0.00,\"z\":0.00}'}"
```

左转：

```bash
ros2 topic pub /api/sport/request unitree_api/msg/Request \
"{header: {identity: {api_id: 1008}}, parameter: '{\"x\":0.00,\"y\":0.00,\"z\":0.40}'}"
```

急停：

```bash
ros2 topic pub --once /api/sport/request unitree_api/msg/Request \
"{header: {identity: {api_id: 1008}}, parameter: '{\"x\":0.00,\"y\":0.00,\"z\":0.00}'}"
```

## 8. 建议检查项

如果机器人没有按图走，优先检查：

- `trav_mapping` 视频起点是否和机器人真实起点一致
- `/utlidar/robot_odom` 是否连续发布
- `/camera/color/image_raw` 是否实时发布
- `global_map_go2.png` 里的蓝线起点是否贴近橙线起点
- 如蓝线整体偏转，调机器人起始朝向后重新开始任务

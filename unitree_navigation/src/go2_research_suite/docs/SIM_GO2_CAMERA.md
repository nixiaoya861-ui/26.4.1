# Simulated Go2 + Camera

这个模式不接真狗、不接相机，直接在本项目里模拟：

- `/api/sport/request` 指令接收
- `/cmd_vel` 指令接收
- `/utlidar/robot_odom` 里程计发布
- `/camera/color/image_raw` 图像发布
- `/camera/color/camera_info` 相机内参发布

同时自动把收到的运动指令和模拟状态写成 CSV，方便后处理。

## 启动整套闭环

```bash
cd /home/xiaoya/Unitree-Go2-Mapping-and-Navigation-Using-Intel-RealSense-D435i-and-RTAB-Map/unitree_navigation
source /opt/ros/humble/setup.bash
colcon build --symlink-install --packages-select go2_research_suite
source install/setup.bash

ros2 launch go2_research_suite simulated_trav_mapping_go2.launch.py
```

默认使用 `control_mode:=twist`，这样即使当前环境没有 `unitree_api` 的 Python 消息，也能直接闭环跑起来。

如果你后面 source 了带 `unitree_api` 的 Unitree 工作区，再切回项目里真实使用的格式：

```bash
ros2 launch go2_research_suite simulated_trav_mapping_go2.launch.py \
  control_mode:=unitree
```

## 关键话题

```bash
/api/sport/request
/utlidar/robot_odom
/camera/color/image_raw
/camera/color/camera_info
/sim_go2/command_twist
```

## 输出文件

默认写到：

```bash
trav_mapping/outputs/sim_go2_command_log.csv
trav_mapping/outputs/sim_go2_state_log.csv
trav_mapping/outputs/global_map_sim_go2.png
trav_mapping/outputs/sim_go2_actual_path.csv
trav_mapping/outputs/sim_go2_mission_summary.json
```

其中：

- `sim_go2_command_log.csv`：每次收到 `/api/sport/request` 或 `/cmd_vel` 的一条记录
- `sim_go2_state_log.csv`：模拟机器人每个周期的位置与当前执行速度

## 项目内采用的 Unitree 指令格式

这里直接复用了项目里已经在用的定义：

- topic：`/api/sport/request`
- msg：`unitree_api/msg/Request`
- 运动控制 `api_id`：`1008`
- `parameter`：JSON 字符串，例如 `{"x":0.2,"y":0.0,"z":0.0}`

如果当前环境缺少 `unitree_api`，模拟器会自动退化为只监听 `/cmd_vel`，但日志输出和相机/里程计发布仍然保留。

项目内对应实现可见：

- `vision_obstacle_detection_node.py` 中的 `/api/sport/request` 发布逻辑
- `unitree_api/msg/Request.msg`
- `unitree_api/msg/RequestHeader.msg`
- `unitree_api/msg/RequestIdentity.msg`

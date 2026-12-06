#!/bin/bash
if [ "${HY_DIAG_WRAPPED_SCRIPT:-}" != "$0" ]; then
  export HY_DIAG_WRAPPED_SCRIPT="$0"
  exec /usr/bin/python3 /home/orangepi/Desktop/DM_DeviceSDK/diagnostics/run_logged.py --component imu_launcher -- /bin/bash "$0" "$@"
fi
source /home/orangepi/Desktop/DM_DeviceSDK/ros_env_newboard.sh || exit 1

# ------------------------------
# 说明：
# 1. 挨个启动 ROS2 节点或 Python 脚本
# 2. 每个节点在后台运行（&），日志输出到对应文件
# 3. 使用 sleep 保证节点有启动缓冲
# ------------------------------



# sudo chmod 777 /dev/ttyUSB0
# 设置 ROS2 环境
# source /opt/ros/humble/setup.bash
# # 设置工作区环境
# source /home/mei/Mei_RL/Hipunc/examples/ROS2/hipnuc_ws/install/setup.bash

# ros2 launch /home/mei/Mei_RL/Hipunc/examples/ROS2/hipnuc_ws/src/hipnuc_imu/launch/imu_spec_msg.launch.py

# sleep 2  # 等待节点启动


#!/bin/bash
# 加载 ROS2 基础环境
source /opt/ros/humble/setup.bash

# 加载你的工作区环境
source /home/orangepi/Desktop/DM_DeviceSDK/IMU/examples/ROS2/hipnuc_ws/install_newboard/setup.bash

# 启动 IMU 节点
ros2 launch hipnuc_imu imu_spec_msg.launch.py

sleep 2  # 等待节点启动






# python3 /home/mei/Mei_RL/mei_main.py
# sleep 1


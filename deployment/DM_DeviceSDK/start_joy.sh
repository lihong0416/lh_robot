#!/bin/bash
if [ "${HY_DIAG_WRAPPED_SCRIPT:-}" != "$0" ]; then
  export HY_DIAG_WRAPPED_SCRIPT="$0"
  exec /usr/bin/python3 /home/orangepi/Desktop/DM_DeviceSDK/diagnostics/run_logged.py --component joy_launcher -- /bin/bash "$0" "$@"
fi
source /home/orangepi/Desktop/DM_DeviceSDK/ros_env_newboard.sh || exit 1

# 启动ROS2 joy节点的脚本

set -e
if pgrep -x joy_node >/dev/null; then
  echo "joy_node is already running; not starting a second /joy publisher."
  exit 1
fi
exec ros2 run joy joy_node --ros-args \
  -p device_name:="BEITONG BTP-KP20D BFM DONGLE" \
  -p deadzone:=0.05 \
  -p autorepeat_rate:=20.0 \
  -p sticky_buttons:=false



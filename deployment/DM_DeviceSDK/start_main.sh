#!/bin/bash
if [ "${HY_DIAG_WRAPPED_SCRIPT:-}" != "$0" ]; then
  export HY_DIAG_WRAPPED_SCRIPT="$0"
  exec /usr/bin/python3 /home/orangepi/Desktop/DM_DeviceSDK/diagnostics/run_logged.py --component main_launcher -- /bin/bash "$0" "$@"
fi
source /home/orangepi/Desktop/DM_DeviceSDK/ros_env_newboard.sh || exit 1
set -e

source /opt/ros/humble/setup.bash
source /home/orangepi/Desktop/DM_DeviceSDK/Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/setup.bash

export RMW_IMPLEMENTATION=rmw_fastrtps_cpp
export LD_LIBRARY_PATH=/home/orangepi/Desktop/DM_DeviceSDK/Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/lib:$LD_LIBRARY_PATH
export AMENT_PREFIX_PATH=/home/orangepi/Desktop/DM_DeviceSDK/Zhishen_Motor_USB/zhishen_motor_usb/install_newboard:$AMENT_PREFIX_PATH
export CMAKE_PREFIX_PATH=/home/orangepi/Desktop/DM_DeviceSDK/Zhishen_Motor_USB/zhishen_motor_usb/install_newboard:$CMAKE_PREFIX_PATH

HY_GUARD_BUILD=/home/orangepi/Desktop/DM_DeviceSDK/Main/Huakai/build_newboard
# Prevent duplicate launches, including the old Main which does not hold this lock.
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/hy_robot_main.lock"
flock -n 9 || { echo "Main launcher already running; not starting another."; exit 1; }
if pgrep -x robot_main >/dev/null; then
  echo "robot_main is already running. Nothing was stopped or restarted."
  exit 1
fi
"$HY_GUARD_BUILD/joy_startup_check"
if pgrep -x robot_main >/dev/null; then
  echo "robot_main appeared during preflight; refusing a duplicate."
  exit 1
fi
exec "$HY_GUARD_BUILD/robot_main"

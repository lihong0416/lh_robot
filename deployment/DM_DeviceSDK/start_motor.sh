#!/bin/bash
if [ "${HY_DIAG_WRAPPED_SCRIPT:-}" != "$0" ]; then
  export HY_DIAG_WRAPPED_SCRIPT="$0"
  exec /usr/bin/python3 /home/orangepi/Desktop/DM_DeviceSDK/diagnostics/run_logged.py --component motor_launcher -- /bin/bash "$0" "$@"
fi
source /home/orangepi/Desktop/DM_DeviceSDK/ros_env_newboard.sh || exit 1
set -e

# Only the exact CAN setup commands are passwordless. Never wait at a password prompt.
for i in 0 1 2 3; do
  sudo -n /usr/sbin/ip link set can${i} down
  sudo -n /usr/sbin/ip link set can${i} type can bitrate 1000000 dbitrate 5000000 fd on sample-point 0.75
  sudo -n /usr/sbin/ip link set can${i} up
done

sleep 2

cd /home/orangepi/Desktop/DM_DeviceSDK/Zhishen_Motor_USB/zhishen_motor_usb

source /opt/ros/humble/setup.bash
source install_newboard/setup.bash

ros2 launch zhishen_motor_usb zhishen_motor_usb.launch.py

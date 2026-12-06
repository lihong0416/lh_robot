#!/bin/bash
# Build only the new-board motor workspace. Do not reconfigure or open CAN.
set -eo pipefail

case "${1:-}" in
  --help|-h) echo "用法：bash motor_build.sh [--check]；新板增量编译，默认单线程，不启动电机。"; exit 0 ;;
  ""|--check) ;;
  *) echo "未知参数：$1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2

HY_SDK=/home/orangepi/Desktop/DM_DeviceSDK
HY_MOTOR_WS="$HY_SDK/Zhishen_Motor_USB/zhishen_motor_usb"
source "$HY_SDK/ros_env_newboard.sh"
for HY_TOOL in colcon flock; do command -v "$HY_TOOL" >/dev/null; done
test -r "$HY_MOTOR_WS/package.xml"
test -r "$HY_MOTOR_WS/CMakeLists.txt"

printf 'Motor 构建目录：%s\nMotor 安装目录：%s\n' \
  "$HY_MOTOR_WS/build_newboard" "$HY_MOTOR_WS/install_newboard"
if [[ "${1:-}" == --check ]]; then
  echo "检查通过；未编译、未配置 CAN、未启动节点。"
  exit 0
fi

HY_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
test -d "$HY_RUNTIME_DIR"
exec 8>"$HY_RUNTIME_DIR/hy_robot_build.lock"
flock -n 8 || { echo "其他编译或启动操作正在进行，退出。" >&2; exit 1; }
if pgrep -u "$(id -u)" -f '(^|[/[:space:]])(robot_main|joy_startup_check|zhishen_motor_usb_node|start_main\.sh|start_motor\.sh)([[:space:]]|$)' >/dev/null; then
  echo "请先停止 Main、Motor 及其启动检查，再重新编译；本脚本不会停止它们。" >&2
  exit 1
fi

cd "$HY_MOTOR_WS"
export CMAKE_BUILD_PARALLEL_LEVEL=1
colcon --log-base "$HY_MOTOR_WS/log_newboard" build \
  --paths "$HY_MOTOR_WS" \
  --build-base "$HY_MOTOR_WS/build_newboard" \
  --install-base "$HY_MOTOR_WS/install_newboard" \
  --merge-install --packages-select zhishen_motor_usb --executor sequential
echo "Motor 编译完成；启动入口仍为 start_motor.sh，本次未运行电机。"
echo "如修改了电机消息或接口，请随后执行 main_build.sh 重新编译 Main。"

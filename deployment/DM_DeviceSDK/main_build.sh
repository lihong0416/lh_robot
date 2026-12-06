#!/bin/bash
# Build the Main binaries actually used by start_main.sh. Never start the robot.
set -eo pipefail

case "${1:-}" in
  --help|-h) echo "用法：bash main_build.sh [--check]；新板增量编译，默认单线程，不启动节点。"; exit 0 ;;
  ""|--check) ;;
  *) echo "未知参数：$1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2

HY_SDK=/home/orangepi/Desktop/DM_DeviceSDK
HY_MAIN_SOURCE="$HY_SDK/Main/Huakai"
HY_MAIN_BUILD="$HY_MAIN_SOURCE/build_newboard"
HY_MOTOR_PREFIX="$HY_SDK/Zhishen_Motor_USB/zhishen_motor_usb/install_newboard"
export ONNXRUNTIME_ROOT=/opt/onnxruntime

source "$HY_SDK/ros_env_newboard.sh"
source "$HY_MOTOR_PREFIX/setup.bash"
for HY_TOOL in cmake flock sudo setcap getcap; do command -v "$HY_TOOL" >/dev/null; done
test -r "$HY_MAIN_SOURCE/CMakeLists.txt"
test -r "$HY_MOTOR_PREFIX/share/zhishen_motor_usb/cmake/zhishen_motor_usbConfig.cmake"
test -r "$ONNXRUNTIME_ROOT/include/onnxruntime_cxx_api.h"
test -r "$ONNXRUNTIME_ROOT/lib/libonnxruntime.so"
test "$(ros2 pkg prefix zhishen_motor_usb)" = "$HY_MOTOR_PREFIX"

printf 'Main 构建目录：%s\n电机依赖目录：%s\n' "$HY_MAIN_BUILD" "$HY_MOTOR_PREFIX"
if [[ "${1:-}" == --check ]]; then
  echo "检查通过；未编译、未修改权限、未启动节点。"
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

cmake -S "$HY_MAIN_SOURCE" -B "$HY_MAIN_BUILD" \
  -Dzhishen_motor_usb_DIR="$HY_MOTOR_PREFIX/share/zhishen_motor_usb/cmake"
cmake --build "$HY_MAIN_BUILD" --target robot_main joy_startup_check --parallel 1

# Relinking can remove file capabilities. Apply only to the new Main binary.
sudo setcap cap_sys_nice=ep "$HY_MAIN_BUILD/robot_main"
getcap "$HY_MAIN_BUILD/robot_main"
echo "Main 编译完成；启动入口仍为 start_main.sh，本次未运行机器人。"

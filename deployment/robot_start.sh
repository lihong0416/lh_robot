#!/bin/bash
# Manual GUI launcher only: no login/autostart installation.
# Preserve the old sequence and the existing start_main.sh Joy guard.
set -eo pipefail

case "${1:-}" in
  --help|-h) echo "用法：在新板桌面终端执行 bash ~/Desktop/robot_start.sh [--check]。"; exit 0 ;;
  ""|--check) ;;
  *) echo "未知参数：$1" >&2; exit 2 ;;
esac
[[ $# -le 1 ]] || exit 2

HY_SDK=/home/orangepi/Desktop/DM_DeviceSDK
source "$HY_SDK/ros_env_newboard.sh"
command -v xfce4-terminal >/dev/null
command -v flock >/dev/null
command -v setsid >/dev/null
for HY_SCRIPT in start_imu.sh start_motor.sh start_joy.sh start_main.sh; do
  test -r "$HY_SDK/$HY_SCRIPT"
  bash -n "$HY_SDK/$HY_SCRIPT"
done
for HY_BINARY in \
  Main/Huakai/build_newboard/robot_main \
  Main/Huakai/build_newboard/joy_startup_check \
  Zhishen_Motor_USB/zhishen_motor_usb/install_newboard/lib/zhishen_motor_usb/zhishen_motor_usb_node \
  IMU/examples/ROS2/hipnuc_ws/install_newboard/lib/hipnuc_imu/talker \
  IMU/examples/ROS2/hipnuc_ws/install_newboard/lib/hipnuc_imu/listener; do
  test -x "$HY_SDK/$HY_BINARY"
done
test -r "$HY_SDK/model.onnx"

# Fail before opening any windows if the one-time CAN sudo policy is missing.
HY_CAN_POLICY=/etc/sudoers.d/hy-canfd-newboard
if [[ ! -f "$HY_CAN_POLICY" ]] || \
   [[ "$(stat -c '%u:%g:%a' "$HY_CAN_POLICY" 2>/dev/null)" != "0:0:440" ]]; then
  echo "CAN 专用免密权限尚未安装；本次不启动任何节点。" >&2
  echo "请先执行：sudo bash $HY_SDK/install_can_sudo_newboard.sh" >&2
  exit 1
fi

if [[ "${1:-}" == --check ]]; then
  echo "检查通过：IMU → 等待3秒 → Motor → 等待3秒 → Joy → Main零速度启动检查。"
  echo "只检查了文件、命令和环境；没有打开窗口或运行节点，也未验证实时传感器状态。"
  exit 0
fi

if [[ -z "${DISPLAY:-}" && -z "${WAYLAND_DISPLAY:-}" ]]; then
  echo "请在新板显示器上的桌面终端运行；普通 SSH 会话不启动图形窗口。" >&2
  exit 1
fi
HY_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
test -d "$HY_RUNTIME_DIR"
exec 8>"$HY_RUNTIME_DIR/hy_robot_build.lock"
flock -n 8 || { echo "编译或启动操作正在进行，退出。" >&2; exit 1; }
exec 9>"$HY_RUNTIME_DIR/hy_robot_start.lock"
flock -n 9 || { echo "总启动脚本已在运行，退出。" >&2; exit 1; }
if pgrep -u "$(id -u)" -f '(^|[/[:space:]])(robot_main|joy_startup_check|zhishen_motor_usb_node|joy_node|talker|listener|start_main\.sh|start_motor\.sh|start_imu\.sh|start_joy\.sh)([[:space:]]|$)' >/dev/null; then
  echo "检测到相关节点或启动脚本已运行，拒绝重复启动；不会重配 CAN 或停止已有进程。" >&2
  exit 1
fi

echo "请先开启遥控器并连接。此操作将启动 Motor 和 Main；Main 仍执行原有零速度检查。"
echo "CAN 配置使用专用免密权限，Motor 不再交互询问 sudo 密码。"
hy_open_window() {
  # Each window stays open to display errors. Do not leak launcher locks to children.
  setsid xfce4-terminal --disable-server --title="$1" --hold \
    --execute /bin/bash "$HY_SDK/$2" 8>&- 9>&- &
}
hy_open_window IMU start_imu.sh
sleep 3
hy_open_window Motor start_motor.sh
sleep 3
hy_open_window Joy start_joy.sh
hy_open_window Main start_main.sh
echo "已请求打开四个窗口。是否启动成功请查看各窗口日志，不代表整机验收已通过。"

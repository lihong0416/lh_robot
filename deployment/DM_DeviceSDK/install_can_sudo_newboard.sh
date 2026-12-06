#!/bin/bash
# One-time administrative setup only. Does not execute ip or start robot nodes.
set -euo pipefail

HY_SDK=/home/orangepi/Desktop/DM_DeviceSDK
HY_SOURCE="$HY_SDK/sudoers_canfd_newboard"
HY_TARGET=/etc/sudoers.d/hy-canfd-newboard
HY_EXPECTED_SHA=bf6131dafdc8c841bafe0caa53411a0b196500a2e84c56dfa31dda82e843365b

case "${1:-}" in
  --help|-h) echo "用法：sudo bash install_can_sudo_newboard.sh；--check 仅校验候选规则，无需 sudo。"; exit 0 ;;
  --check)
    printf '%s  %s\n' "$HY_EXPECTED_SHA" "$HY_SOURCE" | sha256sum -c -
    /usr/sbin/visudo -cf "$HY_SOURCE"
    echo "候选规则校验通过；尚未安装权限，没有操作 CAN。"
    exit 0 ;;
  "") ;;
  *) echo "未知参数：$1" >&2; exit 2 ;;
esac
[[ $# -eq 0 ]] || exit 2
if [[ $EUID -ne 0 ]]; then
  echo "这一步只需执行一次：sudo bash $HY_SDK/install_can_sudo_newboard.sh" >&2
  exit 1
fi
if pgrep -u orangepi -f '(^|[/[:space:]])(robot_main|joy_startup_check|zhishen_motor_usb_node|start_main\.sh|start_motor\.sh)([[:space:]]|$)' >/dev/null; then
  echo "请先停止 Main、Motor 及其启动脚本，再安装权限；本脚本不会停止程序。" >&2
  exit 1
fi
if [[ -L "$HY_TARGET" ]] || [[ -e "$HY_TARGET" && ! -f "$HY_TARGET" ]]; then
  echo "目标不是普通文件，停止：$HY_TARGET" >&2
  exit 1
fi
/usr/sbin/visudo -c

HY_BACKUP="$(mktemp -d /var/backups/hy-canfd-newboard.XXXXXX)"
HY_TEMP="$(mktemp /etc/sudoers.d/.hy-canfd-newboard.XXXXXX)"
trap 'if [[ -f "$HY_TEMP" ]]; then mv -- "$HY_TEMP" "$HY_BACKUP/uninstalled_rule"; fi' EXIT
install -o root -g root -m 0440 "$HY_SOURCE" "$HY_TEMP"
# Validate the root-owned copy, not a mutable user-owned file.
printf '%s  %s\n' "$HY_EXPECTED_SHA" "$HY_TEMP" | sha256sum -c -
/usr/sbin/visudo -cf "$HY_TEMP"
if [[ -f "$HY_TARGET" ]]; then cp -a "$HY_TARGET" "$HY_BACKUP/previous_rule"; fi
mv -- "$HY_TEMP" "$HY_TARGET"
if ! /usr/sbin/visudo -c; then
  mv -- "$HY_TARGET" "$HY_BACKUP/rejected_rule"
  if [[ -f "$HY_BACKUP/previous_rule" ]]; then
    install -o root -g root -m 0440 "$HY_BACKUP/previous_rule" "$HY_TARGET"
  fi
  echo "全局校验失败，已恢复原状态；记录在 $HY_BACKUP。" >&2
  exit 1
fi
stat -c '%U:%G %a %n' "$HY_TARGET"
echo "安装完成：仅四路 CAN 的 12 条配置命令免密；没有打开 CAN、使能电机或启动程序。"
echo "备份目录：$HY_BACKUP"

#!/usr/bin/env bash
# 一键关闭实机部署全栈 (手柄 -> RL 策略 -> armcontrol -> IMU)。
# ⚠️ 安全: armcontrol 退出可能让电机失力, 关闭前请先扶稳 / 挂好机器人!
#
# 用法: ./stop_real.sh

# 迁移时可能仍有安装服务前启动的终端节点，因此服务停止后也检查旧节点。
if [[ -f "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/nlegs-real.service" ]]; then
  export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
  systemctl --user stop nlegs-real.service || exit 1
  if ! pgrep -u "$(id -u)" -f '(^|/)(game_controller_node|rl_real_common|arm_control_node|wit_ros2_imu|start_motor_gate.sh)([[:space:]]|$)' >/dev/null; then
    echo "开机控制服务已停止。"
    exit 0
  fi
fi

kill_pat() {  # $1=名称 $2=匹配模式; 先 SIGINT 优雅退出
  local pids
  pids=$(pgrep -u "$(id -u)" -f "$2")
  if [ -n "$pids" ]; then
    echo "  关闭 $1 (PID: $pids)"
    kill -INT $pids 2>/dev/null
  else
    echo "  $1 未在运行"
  fi
}

# 同时匹配实际节点和 ros2 启动器；锚定命令开头，避免匹配仅提及节点的终端脚本。
GAMEPAD_PATTERN='^(/opt/ros/humble/lib/joy/game_controller_node|(/usr/bin/python3[[:space:]]+)?/opt/ros/humble/bin/ros2[[:space:]]+run[[:space:]]+joy[[:space:]]+game_controller_node)([[:space:]]|$)'
echo "=== 0. 先停手柄输入 ==="
kill_pat "手柄" "$GAMEPAD_PATTERN"

echo "=== 1. 先停 RL 策略 (停止下发 /dog_joint_pos 指令) ==="
kill_pat "RL 策略 common" "rl_real_py rl_real_common"
sleep 1

echo "=== 2. 停 armcontrol (电机驱动) ==="
MOTOR_PATTERN='armcontrol arm_control_node|(^|/)(arm_control_node|start_motor_gate\.sh)([[:space:]]|$)'
kill_pat "armcontrol" "$MOTOR_PATTERN"
sleep 1

echo "=== 3. 停 IMU ==="
kill_pat "IMU 驱动" "wit_ros2_imu"
sleep 1

# 兜底: 仍存活的强杀
echo "=== 4. 兜底强杀残留 ==="
for pat in "$GAMEPAD_PATTERN" "rl_real_py rl_real_common" "$MOTOR_PATTERN" "wit_ros2_imu"; do
  pkill -9 -u "$(id -u)" -f "$pat" 2>/dev/null && echo "  强杀: $pat"
done

echo "全部已关闭。(各窗口若停在 '回车关闭' 提示, 直接关掉即可)"

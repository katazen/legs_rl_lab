#!/usr/bin/env bash
# 有开机服务时由服务管理进程；未安装服务时保留原来的终端入口。
# 注: 不在脚本里 build, 编译自行处理; 各节点只 source + 启动。
#
# 关闭全栈: 先支撑机器人，再执行 stop_real.sh。

set -e
export PATH="/usr/bin:$PATH"
ROS=/opt/ros/humble/setup.bash
H1="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"   # deploy 目录(脚本所在)
RL_NODE=rl_real_common
CONFIG_FILE="$H1/rl_real_py/configs/common.yaml"
CHECK_ONLY=false
SERVICE=false
CUSTOM_CONFIG=false
UNIT=nlegs-real.service
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
RUNTIME="$XDG_RUNTIME_DIR/nlegs-real"
while (($#)); do
  case "$1" in
    --config)
      [[ $# -ge 2 ]] || { echo "错误: --config 缺少路径" >&2; exit 2; }
      CONFIG_FILE="$2"; CUSTOM_CONFIG=true; shift 2 ;;
    --check-only) CHECK_ONLY=true; shift ;;
    --service) SERVICE=true; shift ;;
    -h|--help)
      echo "用法: $0 [--config YAML] [--check-only]"
      echo "按 common.yaml 加载策略；安装开机服务后由手柄操作。"
      echo "--check-only: 仅检查配置/策略/PD，不启动驱动、不修改 PD 文件。"
      exit 0 ;;
    *) echo "错误: 未知参数 $1" >&2; exit 2 ;;
  esac
done
if $SERVICE && [[ -z "${NOTIFY_SOCKET:-}" ]]; then
  echo "后台入口由 nlegs-real.service 管理；请运行 start_real.sh。" >&2
  exit 2
fi
if ! $CHECK_ONLY && ! $SERVICE && [[ -f "${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$UNIT" ]]; then
  mkdir -p -m 700 "$RUNTIME"
  exec 9>"$RUNTIME/start-request.lock"
  flock -x 9
  state=$(systemctl --user show "$UNIT" -p ActiveState --value)
  if [[ "$state" == active || "$state" == activating ]]; then
    if $CUSTOM_CONFIG; then echo "服务已运行，请先支撑机器人并停止服务，再切换配置。" >&2; exit 1; fi
    echo "开机控制服务已运行；日志：journalctl --user -u $UNIT -f"
    exit 0
  fi
  config=$(realpath -e -- "$CONFIG_FILE")
  printf '%s\n' "$config" > "$RUNTIME/next-config.tmp"
  mv -- "$RUNTIME/next-config.tmp" "$RUNTIME/next-config"
  if ! systemctl --user start "$UNIT"; then rm -f -- "$RUNTIME/next-config"; exit 1; fi
  echo "已启动控制服务，实际关节就绪状态见 journalctl --user -u $UNIT -f"
  exit 0
fi
if $SERVICE && [[ -f "$RUNTIME/next-config" ]]; then
  IFS= read -r CONFIG_FILE < "$RUNTIME/next-config"
  rm -- "$RUNTIME/next-config"
fi
CONFIG_FILE="$(readlink -f -- "$CONFIG_FILE")"
RL_ARGS=(--ros-args -p "config_file:=$CONFIG_FILE")

# 必须先确认安装版支持无输出预检，避免旧 main 忽略参数后直接启动控制。
echo "[preflight] 检查安装版、所选模型与配置 ..."
if ! (source "$ROS" && source "$H1/rl_real_py/install/setup.bash" &&
      python3 - "${RL_ARGS[@]}" -p preflight_only:=true <<'PY'
from rl_real_py.rl_real_common import RL_real, main
from rl_real_py.multi_task import MultiTaskController
if (getattr(RL_real, "joint_target_limits", None) is not False
        or not hasattr(RL_real, "_on_motor_gate")
        or not hasattr(MultiTaskController, "hardware_fault")):
    raise SystemExit("请先重新编译含关节接管门控的 rl_real_py")
main()
PY
); then
  echo "错误: 预检失败，未启动电机驱动；请检查模型/配置，并重新编译 rl_real_py。" >&2
  exit 1
fi
python3 "$H1/sync_pd.py" --config "$CONFIG_FILE" --check-only
# 旧程序可能忽略未知参数。实际调用前核对无输出预检和上电门控均已编译。
(source "$ROS"; source "$H1/control_ws/install/setup.bash";
 python3 - <<'PY'
from pathlib import Path
from ament_index_python.packages import get_package_prefix
file = Path(get_package_prefix("armcontrol")) / "lib/armcontrol/arm_control_node"
data = file.read_bytes()
if not all(s in data for s in (b"Motor configuration PASS; no ports, publishers or motor enable",
                               b"boot_rearm_marker", b"policy_gate", b"/motor_gate")):
    raise SystemExit("请先重新编译含上电门控的 armcontrol")
PY
 ros2 run armcontrol arm_control_node --ros-args -p preflight_only:=true \
   -p "motor_config_file:=$H1/control_ws/src/armcontrol/config/motors.yaml")

if $CHECK_ONLY; then exit 0; fi
mkdir -p -m 700 "$RUNTIME"
exec 8>"$RUNTIME/start.lock"
flock -n 8 || { echo "另一个部署入口正在运行" >&2; exit 1; }
if pgrep -u "$(id -u)" -f '(^|/)(arm_control_node|rl_real_common)([[:space:]]|$)' >/dev/null; then
  echo "错误: 电机驱动或 RL 策略仍在运行；请先支撑机器人并执行 stop_real.sh，再启动，避免重复控制或混用旧 PD。" >&2
  exit 1
fi
if ! $SERVICE; then command -v gnome-terminal >/dev/null || { echo "错误: 未找到 gnome-terminal"; exit 1; }; fi
GAMEPAD_EXE=/opt/ros/humble/lib/joy/game_controller_node
[[ -x "$GAMEPAD_EXE" ]] || { echo "错误: 缺少手柄节点，请先执行 sudo apt install ros-humble-joy" >&2; exit 1; }
mapfile -t GAMEPAD_PIDS < <(pgrep -u "$(id -u)" -f "^$GAMEPAD_EXE([[:space:]]|$)" || true)
if ((${#GAMEPAD_PIDS[@]} > 1)); then
  echo "错误: 已有多个手柄节点；请先执行 stop_real.sh，再启动。" >&2
  exit 1
elif ((${#GAMEPAD_PIDS[@]} == 1)); then
  if $SERVICE; then echo "已有独立的手柄节点。请先关闭旧部署，再启动服务。" >&2; exit 1; fi
  if ! grep -zFxq -e 'joy:=/gamepad' -e '/joy:=/gamepad' "/proc/${GAMEPAD_PIDS[0]}/cmdline"; then
    echo "错误: 已有手柄节点未映射到 /gamepad；请先执行 stop_real.sh，再启动。" >&2
    exit 1
  fi
fi

# 同步失败必须退出，不能用旧 PD 启动另一份策略。
python3 "$H1/sync_pd.py" --config "$CONFIG_FILE"
if $SERVICE; then
  # 整个进程组由 systemd 负责停止；任一节点意外退出都结束本次控制会话。
  source "$ROS"
  for ws in imu_ws control_ws rl_real_py; do source "$H1/$ws/install/local_setup.bash"; done
  bash "$H1/start_gamepad.sh" 8>&- &
  "$H1/imu_ws/install/wit_ros2_imu/lib/wit_ros2_imu/wit_ros2_imu" --ros-args -r __node:=imu 8>&- &
  bash "$H1/start_motor_gate.sh" 8>&- &
  "$H1/rl_real_py/install/rl_real_py/lib/rl_real_py/$RL_NODE" "${RL_ARGS[@]}" -p headless:=true 8>&- &
  systemd-notify --ready --status="控制进程已启动；关节、IMU 与手柄接管状态见日志。"
  wait -n || true
  echo "控制会话有节点退出；结束服务，等候人工重新启动。" >&2
  exit 1
fi
printf -v RL_ARGS_TEXT '%q ' "${RL_ARGS[@]}"

# ---- 手柄 ----
if ((${#GAMEPAD_PIDS[@]} == 0)); then
  echo "[Gamepad] 启动 ..."
  gnome-terminal --title="Gamepad" -- bash "$H1/start_gamepad.sh"
else
  echo "[Gamepad] 复用已运行的 /gamepad 节点 (PID: ${GAMEPAD_PIDS[0]})"
fi

# ---- IMU ----
echo "[IMU] 启动 ..."
gnome-terminal --title="IMU" -- bash -c \
  "source $ROS; source $H1/imu_ws/install/setup.bash; \
   ros2 launch wit_ros2_imu rviz_and_imu.launch.py; \
   echo; echo '[IMU 已退出, 回车关闭]'; read"
sleep 3

# ---- armcontrol (电机驱动) ----
echo "[armcontrol] 启动 ..."
gnome-terminal --title="armcontrol" -- bash -c \
  "source $ROS; source $H1/control_ws/install/setup.bash; \
   bash '$H1/start_motor_gate.sh'; \
   echo; echo '[armcontrol 已退出, 回车关闭]'; read"
sleep 3

# ---- RL 策略 (真终端, 键盘控制) ----
echo "[RL] 启动 ($RL_NODE) ..."
gnome-terminal --title="RL policy ($RL_NODE)" -- bash -c \
  "source $ROS; source $H1/rl_real_py/install/setup.bash; \
   ros2 run rl_real_py $RL_NODE $RL_ARGS_TEXT; \
   echo; echo '[RL 已退出, 回车关闭]'; read"

echo "1/LB+A：从起步姿态启动所选策略；关节、IMU 和起步条件见控制窗口。"
echo "0/Start 立即停止走路策略并回准备站姿；摇杆模式 B 无功能；方向键行走时 B 清零、非行走时 B 中断并保持目标，R/Back 解锁。"
echo "RB 切换左摇杆/方向键按次调速（每按一次±0.1m/s）；切换后先回中/松开，右摇杆始终控制转向。"
echo "4/LB+Start：保持状态下慢回准备站姿；完成后按 1/LB+A 走路。执行动作中无效，须先扶稳/吊起。"
echo "初次上电就绪后保持当前姿态；掉线后需重新确认。手柄 B 不切断电机电源。"

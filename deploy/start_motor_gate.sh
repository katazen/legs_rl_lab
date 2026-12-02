#!/usr/bin/env bash
# 服务与交互入口均通过此脚本启动驱动。boot_rearm_marker 由驱动在首次使能前原子写入。
set -e
deploy_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
driver="$deploy_dir/control_ws/install/armcontrol/lib/armcontrol/arm_control_node"
runtime="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}/nlegs-real"
mkdir -p -m 700 "$runtime"
exec 9>"$runtime/driver.lock"
flock -n 9 || { echo "另一个入口已占用电机驱动。" >&2; exit 1; }
grep -Fqa boot_rearm_marker "$driver" || { echo "需重新编译含上电门控的驱动。" >&2; exit 1; }

exec "$driver" --ros-args -p policy_gate:=true -p "boot_rearm_marker:=$runtime/was-armed"

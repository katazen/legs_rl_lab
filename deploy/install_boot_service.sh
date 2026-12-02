#!/usr/bin/env bash
# 安装为当前部署用户的开机服务。只为后续开机启用，不启动/重启当前会话。
set -e
if [[ $(id -u) == 0 ]]; then echo "请以运行部署的普通用户执行。" >&2; exit 1; fi
deploy_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/run/user/$(id -u)}"
config_home=${XDG_CONFIG_HOME:-"$HOME/.config"}
settings="$config_home/nlegs-real"
unit_dir="$config_home/systemd/user"
mkdir -p "$settings" "$unit_dir"
bash "$deploy_dir/start_real.sh" --check-only
if [[ $(loginctl show-user "$(id -un)" -p Linger --value) != yes ]]; then
  sudo loginctl enable-linger "$(id -un)"
fi
ln -sfnT "$deploy_dir" "$settings/deploy"
install -m 0644 "$deploy_dir/nlegs-real.service" "$unit_dir/nlegs-real.service"
# 桌面终端的 ROS 域/中间件变量不会自动出现在未登录的 user manager 中。
# 首次安装保存当前设置；后续安装保留现场已配置的文件。
if [[ ! -f "$settings/ros.env" ]]; then
  /usr/bin/python3 - "$settings/ros.env" <<'PY'
import os
import sys

names = ("ROS_DOMAIN_ID", "ROS_LOCALHOST_ONLY", "RMW_IMPLEMENTATION",
         "CYCLONEDDS_URI", "FASTRTPS_DEFAULT_PROFILES_FILE", "FASTDDS_DEFAULT_PROFILES_FILE")
with open(sys.argv[1], "x") as out:
    for name in names:
        if name in os.environ:
            value = os.environ[name].replace("\\", "\\\\").replace('"', '\\"')
            out.write(f'{name}="{value}"\n')
PY
fi
systemctl --user daemon-reload
systemctl --user enable nlegs-real.service
echo "已设置为下次开机启动；当前控制程序保留原状态。"
echo "状态：systemctl --user status nlegs-real.service  日志：journalctl --user -u nlegs-real.service -b"

# 双腿机器人最小实机部署（V3 全 M01 同电机）

`deploy` 分支只保留实机部署代码和指定走路策略。它是独立的 orphan 分支，不包含训练分支的提交历史；可单独克隆或复制到机器人电脑。

唯一策略：`logs/rsl_rl/nlegs_body_flat_v3_push/2026-12-02_w1196_flat_v3_push_student1`（12 关节全 M01 `large`，`kp=300, kd=5`）。策略推理 **50 Hz**，目标指令发布 **200 Hz**；下蹲和起身策略均已禁用。

## 环境与编译

目标环境：**Ubuntu 22.04、x86_64、ROS 2 Humble、系统 Python 3.10**。需要 ROS 的 `rclcpp`、`rclpy`、`std_msgs`、`sensor_msgs`、`ament_index_cpp`、`ament_index_python`、`launch_ros`、`ros-humble-joy`，以及 colcon、C++17 编译工具、`libyaml-cpp-dev`。

在已安装 ROS 2 Humble 的机器人电脑上执行：

```bash
cd /home/woan/workspace/legs_rl_lab_deploy
/usr/bin/python3 -m pip install --user -r requirements.txt
bash deploy/build.sh
bash deploy/start_real.sh --check-only
```

使用系统 Python，避免激活 Conda 后混用 ROS 环境。`build.sh` 编译电机驱动、IMU、RL 三个 ROS 包（USB-CAN 串口后端 `SERIAL`，关闭构建测试）。`--check-only` 校验配置、模型输入输出、PD 和电机参数，不打开串口、不使能电机。

## 串口与配置

| 设备 | 串口别名 | 波特率 |
|---|---|---:|
| 左腿 USB-CAN | `/dev/ttyCANL` | 921600 |
| 右腿 USB-CAN | `/dev/ttyCANR` | 921600 |
| IMU | `/dev/tty_imu` | 115200 |

启动前确认别名存在、左右对应正确，且当前用户有读写权限。两块 USB-CAN 若序列号相同，必须按机器人电脑的实际 USB 端口路径（`KERNELS`）绑定 udev，不要依赖会变化的 `ttyACM0/1`。IMU 需配置为 `115200 / 100 Hz / 6 轴` 并保存。

- `deploy/rl_real_py/configs/common.yaml`：策略路径、速度范围、手柄映射和动作过渡。
- `deploy/control_ws/src/armcontrol/config/motors.yaml`：电机型号（全 12 路 `large`）、CAN ID、方向和协议量程。
- 策略目录的 `params/deploy.yaml`：观测、动作、PD 和策略周期；启动时由 `sync_pd.py` 同步 PD 到驱动。

## 启动、开机自启与停止

**普通启动 / 开机自启会使能电机。** 单电源开关上电后电脑自动开机并同步给 12 关节上电；安装开机服务后自动拉起驱动、IMU、手柄与 RL 节点，等待完整反馈并锁定当前实测姿态：

```bash
# 安装开机自启服务（nlegs-real.service）
bash deploy/install_boot_service.sh

# 查看开机服务日志
journalctl --user -u nlegs-real.service -b -f

# 手动启动 / 停止（安装服务后统一管理同一个后台服务）
bash deploy/start_real.sh
bash deploy/stop_real.sh
```

## 控制逻辑（手柄 / 键盘）

| 操作 | 键盘 | 标准 SDL 手柄 |
|---|---|---|
| 开始走路（需姿态误差 ≤ 0.25 rad 且倾角 ≤ 12°） | `1` | `LB+A` |
| 退出控制并保持当前实测姿态（不再下发新目标） | `0` | `Back` |
| 保持状态下慢回准备站姿（须扶稳/吊起） | `4` | `LB+Start` |
| 故障解锁，重新验收当前姿态（不自动启动走路） | `R` | `Back`（故障态） |
| 切换左摇杆 / 方向键按住移动（恒定 0.3 m/s） | — | `RB`（右肩键） |

- **默认速度输入**：启动后默认为**左摇杆**按比例控制前后/左右线速度，右摇杆横轴按比例控制转向（松手回零）。
- **方向键模式**：单按 `RB` 切换（再按切回）；切换时手柄速度清零，需先松开摇杆和方向键后生效。方向键为**按住移动、松开归零**：按住上/下输出恒定 `vx = ±0.3 m/s`，按住左/右输出恒定 `vy = ±0.3 m/s`（受模型训练范围裁剪），松开立即归零（走 `command_gate_stop_time` 平滑收步）；右摇杆仍控制转向。
- **`B` 键**：已取消，全状态无功能。
- **控制中单按 `Back`（键盘 `0`，单按 `Start` 无功能）**：行走或慢回插值过程中随时按下，立即停止策略/插值、清零速度、关闭日志，并锁定**当前实测关节角**保持，不再下发新目标，也不会猛然跳回初始姿态。

## 文件范围

仅包含三个 ROS 包的部署源码、启动/停止/编译/开机自启脚本、udev 规则、配置和当前 V3 策略的 `policy.onnx`、`deploy.yaml`、`agent.yaml`。运行使用 ONNXRuntime，无需 PyTorch、Isaac 或 MuJoCo。

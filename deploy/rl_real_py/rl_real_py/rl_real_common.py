"""走路 / 下蹲 / 起身共用的实机节点：模型推理、ROS 通信与日志。

切换由 multi_task.py 管理；上电只保持当前姿态，不自动回站立。
obs_raw: [0:3]=角速度, [3:7]=WXYZ, [7:19]=关节位置, [19:31]=关节速度（实机序）。
"""
import os
import sys
import time
import csv
import datetime
import queue
import threading
import termios
import tty
import fcntl
from pathlib import Path

import numpy as np
import yaml
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import Float64MultiArray, MultiArrayDimension, String
from sensor_msgs.msg import JointState, Imu, Joy
from ament_index_python.packages import get_package_share_directory

from .deployment_config import load_settings
from .motion_reference import MotionReference


def gravity_from_quat(q):
    """投影重力(机体系), q = [w, x, y, z]。"""
    w, x, y, z = q
    return np.array([2 * (-z * x + w * y),
                     -2 * (z * y + w * x),
                     1 - 2 * (w * w + z * z)], dtype=np.float32)


def _t4_wait_parameters(params, period):
    """Keep saved wait-mode clocks while allowing explicit immediate command gates."""
    mode = params.get("stand_mode")
    standing_phase_zero = params.get("standing_phase_zero", False)
    if type(standing_phase_zero) is not bool:
        raise ValueError("gait_phase.standing_phase_zero must be a bool")
    if standing_phase_zero and mode not in ("t4_wait", "command_gate"):
        raise ValueError("gait_phase.standing_phase_zero requires a supported stand_mode")
    if mode is None:
        return None
    if mode not in ("t4_wait", "command_gate") or not params.get("gate_by_cmd", False):
        raise ValueError("gait_phase.stand_mode requires t4_wait/command_gate with gate_by_cmd=True")
    threshold = float(params.get("command_threshold", 0.1))
    if mode == "command_gate":
        if not np.isfinite([threshold, period]).all() or threshold < 0.0 or period <= 0.0:
            raise ValueError("Command gate needs finite threshold>=0 and period>0")
        return threshold, 0.0, 0.05
    wait = float(params.get("stop_wait_time", 1.0))
    tolerance = float(params.get("stop_phase_tolerance", 0.05))
    if (not np.isfinite([threshold, wait, tolerance, period]).all()
            or threshold < 0.0 or wait < 0.0 or not 0.0 < tolerance <= 0.05 or period <= 0.0):
        raise ValueError("T4 gate needs finite threshold>=0, wait>=0, 0<tolerance<=0.05 and period>0")
    return threshold, wait, tolerance


def _t4_wait_phase(state, command, step, step_dt, period, parameters, history, *, immediate=False,
                   fade_time=0.0, hold_active=False):
    """Advance once per step, retaining the clock through an optional command-gate fade."""
    threshold, wait, tolerance = parameters
    moving = bool(np.linalg.norm(command) >= np.float32(threshold))
    if state is None or step < state["step"] or history is not state["history"]:
        state = {"phase": 0.0, "standing": not moving,
                 "low_since_step": None if moving else step, "step": step, "history": history}
    else:
        # A restart from standing begins at the held boundary; no elapsed standing time is added.
        if not state["standing"]:
            state["phase"] = (state["phase"] + (step - state["step"]) * step_dt / period) % 1.0
        state["step"] = step
        if moving:
            state["standing"] = False
            state["low_since_step"] = None
        elif hold_active and not state["standing"]:
            # Body is still tilted/rocking after walk->stop; pause phase fade until upright.
            state["low_since_step"] = None
        elif immediate:
            if state["low_since_step"] is None:
                state["low_since_step"] = step
            if (state["standing"] or fade_time == 0.0
                    or (step - state["low_since_step"]) * step_dt >= fade_time):
                state["phase"], state["standing"] = 0.0, True
        elif not state["standing"]:
            if state["low_since_step"] is None:
                state["low_since_step"] = step
            if (step - state["low_since_step"]) * step_dt >= wait:
                if state["phase"] < tolerance:
                    state["phase"], state["standing"] = 0.0, True
                elif abs(state["phase"] - 0.5) < tolerance:
                    state["phase"], state["standing"] = 0.5, True
    return state, state["phase"], moving


class TermGroupedHistory:
    """IsaacLab term-grouped 历史: 每 term 各拼 N 帧, 再把所有 term 拼接。"""

    def __init__(self, term_dims, hist_len):
        self.buffers = [np.zeros((hist_len, d), np.float32) for d in term_dims]
        self.ready = False

    def update(self, terms):
        for buf, obs in zip(self.buffers, terms):
            if not self.ready:
                buf[:] = obs           # 首帧: 用当前观测填满历史
            else:
                buf[:-1] = buf[1:]
                buf[-1] = obs
        self.ready = True
        return np.concatenate([b.flatten() for b in self.buffers])


class Policy:
    """一份模型及其独立观测历史；无 ROS 输出。"""
    motion = None

    def __init__(self, cfg, run_dir, repo):
        # ---------- 读训练导出的 deploy.yaml (所有模型参数) ----------
        with open(os.path.join(run_dir, "params", "deploy.yaml")) as f:
            dep = yaml.safe_load(f)
        with open(os.path.join(run_dir, "params", "agent.yaml")) as f:
            agent = yaml.safe_load(f)
        if dep.get("task_type") == "reference_motion_tracking":
            self.motion = MotionReference(dep, repo)
        elif dep.get("real_deployment_supported") is False:
            raise ValueError("此任务未实现实机部署")

        self.default_sim = np.array(dep["default_joint_pos"], np.float32)   # 策略序
        self.num_actions = len(self.default_sim)
        self.action_scale = np.asarray(dep["actions"]["JointPositionAction"]["scale"], np.float32)
        self.action_offset = np.asarray(dep["actions"]["JointPositionAction"].get("offset", self.default_sim), np.float32)
        for values in (self.default_sim, self.action_scale, self.action_offset):
            if values.shape != (12,) or not np.isfinite(values).all():
                raise ValueError("模型动作参数必须为 12 个有限数")
        self.action_clip = dep.get("policy_action_clip", agent.get("clip_actions"))
        self.gait_period = float(dep["gait_period"]) if "gait_phase" in dep["observations"] else 1.0
        step_dt = float(dep["step_dt"])
        self.step_dt = step_dt
        command_names = ("lin_vel_x", "lin_vel_y", "ang_vel_z")
        command_ranges = ({name: [0., 0.] for name in command_names} if self.motion is not None
                          else dep["commands"]["base_velocity"]["ranges"])
        self.cmd_min = np.array([command_ranges[name][0] for name in command_names], np.float32)
        self.cmd_max = np.array([command_ranges[name][1] for name in command_names], np.float32)
        if self.motion is None and "velocity_command_limits" in cfg:
            limits = cfg["velocity_command_limits"]
            configured = np.asarray([limits[name] for name in command_names], np.float32)
            if (configured.shape != (3, 2) or not np.isfinite(configured).all()
                    or np.any(configured[:, 0] > 0) or np.any(configured[:, 1] < 0)
                    or np.any(configured[:, 0] < self.cmd_min) or np.any(configured[:, 1] > self.cmd_max)):
                raise ValueError("速度指令截断范围须为有限的 [最小, 最大]，包含零且不能超出训练范围")
            self.cmd_min, self.cmd_max = configured[:, 0], configured[:, 1]

        # 观测项: 顺序 / scale / history 全来自 deploy.yaml
        obs = dep["observations"]
        self.obs_names = list(obs.keys())                                   # 训练时的 obs 顺序
        self.term_scales = [np.array(obs[n]["scale"], np.float32) for n in self.obs_names]
        self.term_dims = [len(s) for s in self.term_scales]
        self.num_obs = sum(self.term_dims)
        self.num_history = int(obs[self.obs_names[0]]["history_length"])
        self.term_clips = [obs[n].get("clip") for n in self.obs_names]
        self.num_commands = 0 if self.motion is not None else len(obs["velocity_commands"]["scale"])
        # legs_static 等"零速静止"策略: gait 相位在零速命令时归零。
        # 直接从 deploy.yaml 的 gait_phase obs 参数自动读 -> 门控策略自动门控, 非门控策略不动。
        gait_params = obs.get("gait_phase", {}).get("params", {})
        self.gait_t4_parameters = _t4_wait_parameters(gait_params, self.gait_period)
        self.gait_standing_phase_zero = gait_params.get("standing_phase_zero", False)
        self.gait_command_gate = gait_params.get("stand_mode") == "command_gate"
        stop_transition_time = float(cfg.get("command_gate_stop_time", 0.0))
        if not np.isfinite(stop_transition_time) or stop_transition_time < 0.0:
            raise ValueError("command_gate_stop_time 必须是有限非负数")
        self.command_gate_stop_time = (stop_transition_time
                                      if self.gait_command_gate and self.gait_standing_phase_zero else 0.0)
        hold_tilt = float(cfg.get("command_gate_hold_tilt_deg", 0.0))
        hold_w = float(cfg.get("command_gate_hold_ang_vel", 0.0))
        if not np.isfinite([hold_tilt, hold_w]).all() or hold_tilt < 0.0 or hold_w < 0.0:
            raise ValueError("command_gate_hold_tilt_deg / command_gate_hold_ang_vel 必须为有限非负数")
        self.command_gate_hold_tilt_deg = hold_tilt if self.gait_command_gate else 0.0
        self.command_gate_hold_ang_vel = hold_w if self.gait_command_gate else 0.0
        slew_raw = cfg.get("command_slew_rate", None)
        if slew_raw is not None:
            slew = np.asarray(slew_raw, np.float32)
            if slew.shape != (3,) or not np.isfinite(slew).all() or np.any(slew <= 0.0):
                raise ValueError("command_slew_rate 必须为 3 个有限正数 [ax, ay, awz]")
            self.cmd_slew_rate = slew
        else:
            self.cmd_slew_rate = None
        self._t4_gait_state = None
        self.gait_gate_by_cmd = bool(gait_params.get("gate_by_cmd", False))
        self.gait_command_threshold = float(gait_params.get("command_threshold", 0.1))
        self.gait_yaw_command_threshold = gait_params.get("yaw_command_threshold")
        if self.gait_yaw_command_threshold is not None:
            self.gait_yaw_command_threshold = float(self.gait_yaw_command_threshold)
            if not np.isfinite(self.gait_yaw_command_threshold) or self.gait_yaw_command_threshold < 0.0:
                raise ValueError("gait_phase.yaw_command_threshold 必须为有限非负数")
        self.gait_stop_transition_time = float(gait_params.get("stop_transition_time", 0.0))
        if not np.isfinite(self.gait_stop_transition_time) or self.gait_stop_transition_time < 0.0:
            raise ValueError("gait_phase.stop_transition_time 必须为有限非负数")

        # ---------- 时序 ----------
        self.pub_dt = 1.0 / float(cfg.get("publish_rate", 200))
        self.decimation = max(1, round(step_dt / self.pub_dt))              # 每几次发布跑一次策略
        if not np.isfinite(step_dt) or step_dt <= 0 or not np.isclose(self.decimation * self.pub_dt, step_dt):
            raise ValueError("策略周期必须是发布周期的正整数倍")

        # ---------- 关节序映射 (按名, 硬件事实) ----------
        real = cfg["joint_index_in_real"]
        self.real_joint_names = real
        sim = ([n.removeprefix("joint_") for n in self.motion.joint_names] if self.motion is not None
               else [dep["joint_names"][i].removeprefix("joint_") for i in dep["joint_ids_map"]])
        self.real2sim = [real.index(n) for n in sim]                        # x_sim = x_real[real2sim]
        self.sim2real = [sim.index(n) for n in real]                        # x_real = x_sim[sim2real]
        self.default_real = self.default_sim[self.sim2real].astype(np.float32)
        self.deploy, self.run_dir = dep, Path(run_dir)
        self.obs_raw = np.zeros(31, np.float32)
        self.cmd = np.zeros(3, np.float32)
        self.last_action = np.zeros(self.num_actions, np.float32)
        self.hist = TermGroupedHistory(self.term_dims, self.num_history)
        self.run_t0 = None
        self.policy_step = 0
        self._gait_last_motion_time = -np.inf
        self._gait_last_step = -1
        self._gait_history = self.hist
        self._load_policy(os.path.join(run_dir, "exported"))

    # ------------------------------------------------------------------ 策略
    def _load_policy(self, exported):
        onnx_p = os.path.join(exported, "policy.onnx")
        pt_p = os.path.join(exported, "policy.pt")
        if os.path.exists(onnx_p):
            import onnxruntime as ort
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            self._sess = ort.InferenceSession(onnx_p, sess_options=options, providers=["CPUExecutionProvider"])
            self._in = self._sess.get_inputs()[0].name
            self._out = self._sess.get_outputs()[0].name
            self._infer = self._infer_onnx
            print(f"policy(onnx): {onnx_p}")
        elif os.path.exists(pt_p):
            import torch
            self._torch = torch
            torch.set_num_threads(1)
            self._net = torch.jit.load(pt_p, map_location="cpu")
            self._net.eval()
            self._infer = self._infer_pt
            print(f"policy(pt): {pt_p}")
        else:
            raise FileNotFoundError(f"{exported} 下没有 policy.onnx / policy.pt")

    def _infer_onnx(self, x):
        out = self._sess.run([self._out], {self._in: x[None].astype(np.float32)})[0]
        return np.array(out).squeeze().astype(np.float32)

    def _infer_pt(self, x):
        with self._torch.no_grad():
            out = self._net(self._torch.tensor(x, dtype=self._torch.float32)).cpu().numpy()
        return np.array(out).squeeze().astype(np.float32)

    # ------------------------------------------------------------------ 观测
    def _build_terms(self):
        """按 deploy.yaml 的 obs 顺序逐项构造观测 (仿真序), 每项乘该项 scale。"""
        q_sim = self.obs_raw[7:19][self.real2sim]
        qd_sim = self.obs_raw[19:31][self.real2sim]
        phase = 0.0 if self.motion is not None else (self.policy_step * self.step_dt / self.gait_period) % 1.0
        # 收步动作仍由策略决定；新任务将低于双门限的命令按训练语义归零。
        gait_flag = 1.0
        command = self.cmd[:self.num_commands]
        if getattr(self, "gait_t4_parameters", None) is not None:
            fade_time = getattr(self, "command_gate_stop_time", 0.0)
            hold_tilt = getattr(self, "command_gate_hold_tilt_deg", 0.0)
            hold_w = getattr(self, "command_gate_hold_ang_vel", 0.0)
            hold_active = False
            if hold_tilt > 0.0 or hold_w > 0.0:
                g_body = gravity_from_quat(self.obs_raw[3:7])
                tilt_deg = float(np.degrees(np.arccos(np.clip(-g_body[2], -1.0, 1.0))))
                w_xy = float(np.hypot(self.obs_raw[0], self.obs_raw[1]))
                hold_active = ((hold_tilt > 0.0 and tilt_deg > hold_tilt)
                               or (hold_w > 0.0 and w_xy > hold_w))
            self._t4_gait_state, phase, moving = _t4_wait_phase(
                self._t4_gait_state, command, self.policy_step, self.step_dt,
                self.gait_period, self.gait_t4_parameters, self.hist,
                immediate=getattr(self, "gait_command_gate", False), fade_time=fade_time,
                hold_active=hold_active)
            if not moving:
                command = np.zeros_like(command)
            if self.gait_standing_phase_zero and self._t4_gait_state["standing"]:
                gait_flag = 0.0
            elif not moving and self.gait_command_gate and fade_time > 0.0:
                low_since = self._t4_gait_state["low_since_step"]
                if low_since is None:
                    gait_flag = 1.0
                else:
                    elapsed = (self.policy_step - low_since) * self.step_dt
                    gait_flag = np.clip(1.0 - elapsed / fade_time, 0.0, 1.0)
        elif self.gait_gate_by_cmd:
            if self.gait_yaw_command_threshold is None:
                moving = np.linalg.norm(command) >= np.float32(self.gait_command_threshold)
            else:
                moving = (np.linalg.norm(command[:2]) >= np.float32(self.gait_command_threshold)
                          or abs(command[2]) >= np.float32(self.gait_yaw_command_threshold))
                if not moving:
                    command = np.zeros_like(command)
            if self.gait_stop_transition_time > 0.0:
                # multi_task 重启时替换历史，步计数回退也视作新一轮。
                if self.hist is not self._gait_history or self.policy_step < self._gait_last_step:
                    self._gait_last_motion_time = -np.inf
                self._gait_history = self.hist
                self._gait_last_step = self.policy_step
                now = self.policy_step * self.step_dt
                if moving:
                    self._gait_last_motion_time = now
                gait_flag = np.clip(1.0 - (now - self._gait_last_motion_time)
                                    / self.gait_stop_transition_time, 0.0, 1.0)
            else:
                gait_flag = float(moving)
        feats = {
            "base_ang_vel": self.obs_raw[0:3],
            "projected_gravity": gravity_from_quat(self.obs_raw[3:7]),
            "velocity_commands": command,
            "joint_pos_rel": q_sim - self.default_sim,
            "joint_vel_rel": qd_sim,
            "last_action": self.last_action,
            "gait_phase": np.array([np.sin(2 * np.pi * phase) * gait_flag,
                                    np.cos(2 * np.pi * phase) * gait_flag], np.float32),
        }
        if self.motion is not None:
            feats.update(self.motion.features(self.obs_raw[3:7]))
        return [(np.clip(feats[n], *clip) if clip is not None else feats[n]).astype(np.float32) * scale
                for n, scale, clip in zip(self.obs_names, self.term_scales, self.term_clips)]

    def _target_from_action(self, action):
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (self.num_actions,) or not np.isfinite(action).all():
            raise ValueError("策略输出维度错误或包含 NaN/Inf")
        if self.action_clip is not None:
            action = np.clip(action, -self.action_clip, self.action_clip)
        target = self.action_offset + action * self.action_scale
        self.last_action = action
        return target[self.sim2real].astype(np.float32)

    def _check_policy(self):
        x = self.hist.update(self._build_terms())
        for _ in range(3):
            self._target_from_action(self._infer(x))
        durations = []
        for _ in range(5):
            begin = time.monotonic()
            self._target_from_action(self._infer(x))
            durations.append(time.monotonic() - begin)
        self.last_action[:] = 0.
        self.hist = TermGroupedHistory(self.term_dims, self.num_history)
        print(f"[policy-check] {x.size}D → {self.num_actions}D；策略 {1/self.step_dt:g}Hz；"
              f"预热后推理最慢 {max(durations)*1000:.2f}ms；"
              f"停步相位渐弱 {self.command_gate_stop_time:g}s")


class RL_real(Node, Policy):
    motion = None
    multi = None
    joint_target_limits = False
    feedback_timeout = 0.15  # s, steady-clock age of joint/IMU samples
    gate_timeout = 0.25      # s, 20 Hz motor-gate heartbeat

    def __init__(self):
        super().__init__("rl_real")
        self.preflight_only = self.declare_parameter("preflight_only", False).value
        self.headless = self.declare_parameter("headless", False).value

        # ---------- 读部署配置 (硬件相关) ----------
        pkg = get_package_share_directory("rl_real_py")
        source_config = Path(__file__).resolve().parents[1] / "configs/common.yaml"
        default_config = source_config if source_config.is_file() else Path(pkg) / "configs/common.yaml"
        config_file = self.declare_parameter("config_file", str(default_config)).value
        cfg, run_dir, repo = load_settings(config_file)

        Policy.__init__(self, cfg, run_dir, repo)

        # ---------- 速度来源 / 交互 ----------
        # 手柄消息超时后归零；键盘指令由空格清零。
        self.ctrl_timeout = float(cfg.get("ctrl_timeout", 0.4))
        self.deadzone = float(cfg.get("deadzone", 0.12))
        kb = cfg.get("keyboard", {})
        self.kb_step = float(kb.get("step", 0.1))

        # ---------- 运行状态 ----------
        self.target_real = self.default_real.copy()
        self.target_pub = self.default_real.copy()
        self.tick = 0

        self._motor_vel = np.zeros(12, np.float32)   # 驱动转换后的关节速度 msg.velocity (实机序, 始终记录)
        self._motor_tau = np.zeros(12, np.float32)   # 驱动 effort msg.effort（电流相关、未标定输出力矩） (实机序, 始终记录)
        self._joint_rx = self._imu_rx = self._gate_rx = -np.inf
        self._gate_since = -np.inf
        self.motor_state, self.gate_token = "WAITING", ""
        self._rearm_token = None
        self._joy_needs_release = True
        self._prev_buttons = []
        # 指令源由统一状态机合成。
        self._joy_cmd = np.zeros(3, np.float32)
        self._last_joy_rx = -1e9
        self._kb_cmd = np.zeros(3, np.float32)          # 键盘累加指令(空格清零)
        self._log_queue = self._log_path = None
        self._log_threads = []

        from .multi_task import MultiTaskController
        self.multi = MultiTaskController(self, cfg, repo)
        print(f"[config] {config_file}\n[run] {run_dir}")
        if self.preflight_only:
            print("[preflight] PASS：配置/模型/观测/参考检查完成；未创建控制话题、未使能电机。")
            return

        # ---------- 通信 ----------
        # 反馈只取最新一帧；等待旧帧重传会让新鲜度保护误触发。
        live_feedback = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(JointState, "/left_joint_states", self._on_joint, live_feedback)
        self.create_subscription(Imu, "/imu", self._on_imu, live_feedback)
        # 标准化输入与原始 /joy 隔离，避免 joy_node 的设备相关编号混入控制。
        self.create_subscription(Joy, "/gamepad", self._on_joy, 1)
        self.create_subscription(String, "/motor_gate", self._on_motor_gate, 1)
        self.rearm_pub = self.create_publisher(String, "/motor_rearm", 1)
        self.create_subscription(String, "/motor_warn", self._on_motor_warn, 20)
        self.pub = self.create_publisher(Float64MultiArray, "/dog_joint_pos", QoSProfile(depth=1))
        self.create_timer(self.pub_dt, self._tick)

        self.get_logger().info(
            f"walk={run_dir.name}  obs={self.num_obs}x{self.num_history}  "
            f"pub={1/self.pub_dt:.0f}Hz  policy={1/(self.pub_dt*self.decimation):.0f}Hz  "
            f"period={self.gait_period}s")

    def _current_state_ready(self):
        now = time.monotonic()
        return (self.motor_state == "READY" and now - self._gate_rx <= self.gate_timeout
                and self._joint_rx >= self._gate_since and self._imu_rx >= self._gate_since
                and now - min(self._joint_rx, self._imu_rx) <= self.feedback_timeout)

    def _feedback_fault_detail(self):
        now = time.monotonic()
        details = [f"驱动状态={self.motor_state}"]
        for topic, stamp, limit in (
                ("/motor_gate", self._gate_rx, self.gate_timeout),
                ("/left_joint_states", self._joint_rx, self.feedback_timeout),
                ("/imu", self._imu_rx, self.feedback_timeout)):
            if not np.isfinite(stamp):
                details.append(f"{topic}=无有效样本")
                continue
            age = now - stamp
            value = f"{topic}={age * 1000:.1f} ms"
            if age > limit:
                value += f"（超过 {limit * 1000:.0f} ms）"
            if topic != "/motor_gate" and stamp < self._gate_since:
                value += "（早于本轮接管）"
            details.append(value)
        return "，".join(details)

    def _capture_current_target(self):
        if not self._current_state_ready():
            return False
        self.target_real = self.obs_raw[7:19].copy()
        self.target_pub = self.target_real.copy()
        return True

    # ------------------------------------------------------------------ 主循环
    def _tick(self):
        self.tick += 1
        if self.multi.has_target and not self._current_state_ready():
            self.multi.hardware_fault("接管反馈失效，" + self._feedback_fault_detail())
        if not self.headless:
            self._read_keys()
        self.multi.tick()

    def _publish_target(self):
        if not self.multi.has_target or not self._current_state_ready():
            return
        if self.target_pub.shape != (12,) or not np.isfinite(self.target_pub).all():
            self.get_logger().warn("下发目标维度错误或含 NaN/Inf，拒绝发布")
            return
        m = Float64MultiArray()
        m.layout.dim = [MultiArrayDimension(label=self.gate_token, size=12, stride=12)]
        m.data = self.target_pub.tolist()
        self.pub.publish(m)

    def _clear_cmd_sources(self):
        """清空手柄/键盘残留 + self.cmd。"""
        self.cmd[:] = 0.0
        self._kb_cmd[:] = 0.0
        self._joy_cmd[:] = 0.0

    # ------------------------------------------------------------------ 回调
    def _on_motor_warn(self, msg):
        """Human-readable diagnostics. The driver's token gates every target."""
        self.get_logger().error(f"/motor_warn: {msg.data}")

    def _on_motor_gate(self, msg):
        state, _, token = msg.data.partition(":")
        if state not in ("WAITING", "ENABLING", "READY", "FAULT") or not token:
            self._gate_rx = -np.inf
            return
        self._gate_rx = time.monotonic()
        if (state, token) == (self.motor_state, self.gate_token):
            return
        previous_state, previous_token = self.motor_state, self.gate_token
        self.motor_state, self.gate_token = state, token
        self._gate_since = self._gate_rx
        if state == "FAULT" or self.multi.has_target:
            self.multi.hardware_fault(f"电机驱动进入 {state}，已撤销旧目标")
        if self.multi.state == "hardware_fault" and state != "FAULT":
            if previous_state == "FAULT" and self._rearm_token == previous_token:
                self.multi.change("wait_current", "重新验收实测姿态")
        self._rearm_token = None

    def _request_rearm(self):
        if time.monotonic() - self._gate_rx > self.gate_timeout:
            return self.multi.reject("驱动心跳超时；等故障排除后再按 Back")
        if self.motor_state == "FAULT":
            msg = String(data=self.gate_token)
            self.rearm_pub.publish(msg)
            self._rearm_token = self.gate_token
            print("[恢复] 已向驱动请求重新验收；故障尚未排除时，请排除后再按 Back。", flush=True)
            return True
        if not self._current_state_ready():
            return self.multi.reject("仍在等待有效的电机及 IMU 反馈")
        self.multi.change("wait_current", "人工确认重新接管")
        return True

    def _sample_time(self, header):
        # Reject queued ROS messages from before takeover, including after executor stalls.
        stamp = header.stamp
        age = (self.get_clock().now().nanoseconds - (stamp.sec * 10**9 + stamp.nanosec)) * 1e-9
        return time.monotonic() - max(0., age) if -0.02 <= age <= self.feedback_timeout else -np.inf

    def _on_joint(self, msg):
        if (list(msg.name) != self.real_joint_names or len(msg.position) != 12
                or len(msg.velocity) != 12 or not np.isfinite([msg.position, msg.velocity]).all()):
            self._joint_rx = -np.inf
            self.get_logger().warn("关节名称、顺序或位置/速度无效", throttle_duration_sec=1.0)
            return
        self.obs_raw[7:19] = np.asarray(msg.position[:12], np.float32)
        self._motor_vel = np.asarray(msg.velocity[:12], np.float32)
        self.obs_raw[19:31] = self._motor_vel
        # effort 只记录；驱动已经转换为关节方向。
        if len(msg.effort) >= 12:
            self._motor_tau = np.asarray(msg.effort[:12], np.float32)
        self._joint_rx = self._sample_time(msg.header)

    def _on_imu(self, msg):
        # IMU 相对机体绕前进方向 x 轴旋转 180°: x 不变, y/z 反向。
        self.obs_raw[0:3] = [msg.angular_velocity.x, -msg.angular_velocity.y, -msg.angular_velocity.z]
        w, x, y, z = msg.orientation.w, msg.orientation.x, msg.orientation.y, msg.orientation.z
        self.obs_raw[3:7] = [x, -w, -z, y]  # q_body = q_imu ⊗ q_x(-180°)
        valid = np.isfinite(self.obs_raw[:7]).all() and abs(np.linalg.norm(self.obs_raw[3:7]) - 1.) <= 0.1
        self._imu_rx = self._sample_time(msg.header) if valid else -np.inf

    def _on_joy(self, msg):
        axes = np.asarray(msg.axes, np.float32)
        if axes.shape != (6,) or len(msg.buttons) < 15 or not np.isfinite(axes).all():
            self.get_logger().warn("忽略格式错误的 /gamepad 消息", throttle_duration_sec=1.0)
            return
        now = time.monotonic()
        if now - self._last_joy_rx >= self.ctrl_timeout:
            self._joy_needs_release = True
            self._joy_cmd[:] = 0.
            if self.multi.joy_move_mode == "dpad":
                self.multi.joy_wait_neutral = True
        self._last_joy_rx = now
        if self.multi.state == "wait_current":
            self._joy_needs_release = True
            self._prev_buttons = list(msg.buttons)
            return
        if self._joy_needs_release:
            self._prev_buttons = list(msg.buttons)
            if not any(msg.buttons) and np.all(np.abs(axes[:4]) <= self.deadzone):
                self._joy_needs_release = False
                self.multi.joy_wait_neutral = False
            return
        if self.multi.state == "hardware_fault":
            back = self.multi.buttons["back"]
            if back < len(msg.buttons) and msg.buttons[back] and (
                    back >= len(self._prev_buttons) or not self._prev_buttons[back]):
                self._request_rearm()
            self._prev_buttons = list(msg.buttons)
            return
        # Stick inputs are proportional; D-pad holds constant 0.3 m/s and returns to 0 on release.
        self._joy_cmd[:] = self.multi.movement_command(axes, msg.buttons)
        self.multi.joy(msg)

    def _read_keys(self):
        try:
            # 非阻塞文本流空读会在解码器内抛 TypeError；控制键均为 ASCII。
            chars = os.read(sys.stdin.fileno(), 4096).decode("ascii", errors="ignore")
        except (IOError, OSError):
            chars = ""
        self.multi.keys(chars)

    # ------------------------------------------------------------------ 记录
    @staticmethod
    def _write_log(path, header, rows):
        with open(path, "w", newline="") as log_f:
            writer = csv.writer(log_f)
            writer.writerow(header)
            for i, row in enumerate(iter(rows.get, None), 1):
                writer.writerow(row)
                if i % 50 == 0:
                    log_f.flush()

    def _open_log(self, p):
        directory = p.run_dir / "sim2real"
        os.makedirs(directory, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        self._log_path = os.path.join(directory, f"{ts}.csv")
        header = (["t", "cmd_vx", "cmd_vy", "cmd_yaw", "wx", "wy", "wz",
                   "qw", "qx", "qy", "qz", "gx", "gy", "gz"]
            + [f"q{i}" for i in range(12)]                     # 关节位置(实机序)
            + [f"qd{i}" for i in range(12)]                    # obs 使用驱动关节速度(实机序)
            + [f"mvel{i}" for i in range(12)]                  # 驱动转换后的关节速度 msg.velocity(实机序)
            + [f"tau{i}" for i in range(12)]                   # 驱动 effort msg.effort（电流相关、未标定输出力矩）(实机序; 与 q/mvel 同关节帧)
            + [f"obs{i}" for i in range(p.num_obs)]         # 单帧观测(仿真序)
            + [f"act{i}" for i in range(p.num_actions)]     # 策略动作(仿真序)
            + [f"cmd{i}" for i in range(p.num_actions)])    # 下发目标角(实机序)
        header += ["motion_frame", "reference_time", "policy_ms"] + [f"pub{i}" for i in range(12)]
        header += ["task", "state"]
        # ponytail: 不设上限，保证控制线程绝不等待磁盘；持续数小时部署时再改成有界丢行队列。
        self._log_queue = queue.SimpleQueue()
        thread = threading.Thread(
            target=self._write_log, args=(self._log_path, header, self._log_queue), daemon=True)
        self._log_threads.append(thread)
        thread.start()
        print(f"\n记录 -> {self._log_path}")

    def _log_row(self, terms, p):
        if self._log_queue is None:
            return
        g = gravity_from_quat(self.obs_raw[3:7])
        row = ([time.monotonic() - p.run_t0, *self.cmd,
                *self.obs_raw[0:3], *self.obs_raw[3:7], *g,
                *self.obs_raw[7:19], *self.obs_raw[19:31],
                *self._motor_vel, *self._motor_tau,
                *np.concatenate(terms), *p.last_action, *self.target_real])
        row += [p.motion.frame if p.motion else -1, p.motion.frame / p.motion.fps if p.motion else 0.,
                self.multi.policy_ms, *self.target_pub]
        row = [round(float(v), 6) for v in row]
        row += [self.multi.active, self.multi.state]
        self._log_queue.put(row)

    def _close_log(self):
        if self._log_queue is not None:
            self._log_queue.put(None)
            print(f"\n已保存 -> {self._log_path}")
            self._log_queue = self._log_path = None

    def _join_logs(self):
        for thread in self._log_threads:
            thread.join(timeout=2.0)


def main(args=None):
    rclpy.init(args=args)
    node = None
    fd = None
    try:
        node = RL_real()
        if node.preflight_only:
            return
        if node.headless:
            rclpy.spin(node)
            return
        if not sys.stdin.isatty():
            raise RuntimeError("实机控制需要交互终端；仅离线预检可使用 preflight_only:=true")
        fd = sys.stdin.fileno()
        old_term = termios.tcgetattr(fd)
        old_flags = fcntl.fcntl(fd, fcntl.F_GETFL)
        tty.setcbreak(fd)
        fcntl.fcntl(fd, fcntl.F_SETFL, old_flags | os.O_NONBLOCK)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node._close_log()
            node._join_logs()
            node.destroy_node()
        if fd is not None:
            termios.tcsetattr(fd, termios.TCSADRAIN, old_term)
            fcntl.fcntl(fd, fcntl.F_SETFL, old_flags)
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()

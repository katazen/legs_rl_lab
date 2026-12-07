"""nlegs_body_flat_v2_push：V2 实机 DR + 双模式抗推拉课程（瞬态猛推 + 持续推拉）与失衡初速事件。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math
import torch

from isaaclab.envs import mdp as isaac_mdp
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_from_euler_xyz, quat_mul

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_W1196_FOOT_HEIGHT_OFFSET = 0.0475
_W1196_SOLE_CORNERS_XY = (
    (-0.0618, -0.0108),
    (-0.0618, 0.0108),
    (-0.0501, -0.0305),
    (-0.0501, 0.0305),
    (-0.0182, -0.0455),
    (-0.0182, 0.0455),
    (0.1005, -0.0455),
    (0.1005, 0.0455),
    (0.1324, -0.0305),
    (0.1324, 0.0305),
    (0.1441, -0.0108),
    (0.1441, 0.0108),
)


def randomize_joint_zero_bias(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    bias_range: tuple[float, float] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bias_ranges: dict[str, tuple[float, float]] | None = None,
) -> None:
    """给每个环境抽一组"标0偏置":模拟实机编码器零位标定误差。"""
    asset = env.scene[asset_cfg.name]
    n = asset.data.joint_pos.shape[1]
    if (not hasattr(env, "_joint_zero_bias")) or env._joint_zero_bias.shape != (env.num_envs, n):
        env._joint_zero_bias = torch.zeros(env.num_envs, n, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device)
    else:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    env._joint_zero_bias[env_ids] = 0.0
    if bias_ranges is not None:
        for pattern, (lo, hi) in bias_ranges.items():
            ids, _ = asset.find_joints(pattern)
            if not ids:
                raise ValueError(f"randomize_joint_zero_bias 未匹配到关节: {pattern}")
            joint_ids = torch.as_tensor(ids, dtype=torch.long, device=env.device)
            env._joint_zero_bias[env_ids[:, None], joint_ids[None, :]] = torch.empty(
                len(env_ids), len(joint_ids), device=env.device
            ).uniform_(float(lo), float(hi))
        return
    if bias_range is None:
        raise ValueError("randomize_joint_zero_bias requires bias_range or bias_ranges")
    joint_ids = torch.arange(n, device=env.device)[asset_cfg.joint_ids]
    lo, hi = float(bias_range[0]), float(bias_range[1])
    env._joint_zero_bias[env_ids[:, None], joint_ids[None, :]] = torch.empty(
        len(env_ids), len(joint_ids), device=env.device
    ).uniform_(lo, hi)


def randomize_joint_dynamics(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    armature_range: tuple[float, float] | None = None,
    static_friction_range: tuple[float, float] | None = None,
    dynamic_friction_range: tuple[float, float] | None = None,
    viscous_friction_range: tuple[float, float] | None = None,
) -> None:
    """独立按绝对区间随机化关节 armature、静摩擦、动摩擦与粘滞阻尼（推荐 startup 模式）。"""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=asset.device)
    else:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=asset.device)
    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
        n_joints = asset.num_joints
    else:
        joint_ids = torch.as_tensor(asset_cfg.joint_ids, dtype=torch.long, device=asset.device)
        n_joints = len(joint_ids)
    shape = (len(env_ids), n_joints)

    def _sample(bounds: tuple[float, float]) -> torch.Tensor:
        lo, hi = float(bounds[0]), float(bounds[1])
        if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < lo:
            raise ValueError(f"无效的关节动力学随机区间: {bounds}")
        return torch.empty(shape, dtype=torch.float32, device=asset.device).uniform_(lo, hi)

    if armature_range is not None:
        asset.write_joint_armature_to_sim(_sample(armature_range), joint_ids=joint_ids, env_ids=env_ids)

    if any(r is not None for r in (static_friction_range, dynamic_friction_range, viscous_friction_range)):
        if static_friction_range is not None:
            static_f = _sample(static_friction_range)
        else:
            env_slice = env_ids[:, None] if joint_ids != slice(None) else env_ids
            static_f = asset.data.default_joint_friction_coeff[env_slice, joint_ids].clone()

        if dynamic_friction_range is not None:
            dynamic_f = torch.minimum(_sample(dynamic_friction_range), static_f)
        else:
            dynamic_f = None

        viscous_f = _sample(viscous_friction_range) if viscous_friction_range is not None else None
        asset.write_joint_friction_coefficient_to_sim(
            joint_friction_coeff=static_f,
            joint_dynamic_friction_coeff=dynamic_f,
            joint_viscous_friction_coeff=viscous_f,
            joint_ids=joint_ids,
            env_ids=env_ids,
        )


def randomize_dc_motor_limits(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    actuator_name: str = "legs",
    velocity_limit_range: tuple[float, float] = (5.0, 6.0),
    effort_limit_range: tuple[float, float] = (23.0, 26.5),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """随机化 DelayedDCMotor 的空载峰值转速与力矩平台（对齐实机 48V 电池压降与电机离散度，startup 模式）。"""
    asset = env.scene[asset_cfg.name]
    actuator = asset.actuators.get(actuator_name)
    if actuator is None:
        raise ValueError(f"randomize_dc_motor_limits 未找到执行器组: {actuator_name}")
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=asset.device)
    else:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=asset.device)

    v_lo, v_hi = float(velocity_limit_range[0]), float(velocity_limit_range[1])
    e_lo, e_hi = float(effort_limit_range[0]), float(effort_limit_range[1])
    if not (0.0 < v_lo <= v_hi) or not (0.0 < e_lo <= e_hi):
        raise ValueError(f"无效的 DC 电机限幅随机区间: v={velocity_limit_range}, e={effort_limit_range}")

    if hasattr(actuator, "velocity_limit") and isinstance(actuator.velocity_limit, torch.Tensor):
        n_j = actuator.velocity_limit.shape[1]
        v_sample = torch.empty((len(env_ids), n_j), dtype=actuator.velocity_limit.dtype, device=actuator.velocity_limit.device).uniform_(v_lo, v_hi)
        actuator.velocity_limit[env_ids] = v_sample
    if hasattr(actuator, "effort_limit") and isinstance(actuator.effort_limit, torch.Tensor):
        n_j = actuator.effort_limit.shape[1]
        e_sample = torch.empty((len(env_ids), n_j), dtype=actuator.effort_limit.dtype, device=actuator.effort_limit.device).uniform_(e_lo, e_hi)
        actuator.effort_limit[env_ids] = e_sample
    if hasattr(actuator, "_saturation_effort") and hasattr(actuator, "_vel_at_effort_lim"):
        actuator._vel_at_effort_lim = actuator.velocity_limit * (1.0 + actuator.effort_limit / actuator._saturation_effort)


def randomize_joint_vel_lpf(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    tau_range: tuple[float, float] = (0.012, 0.020),
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """为策略关节速度观测采样一阶低通时间常数 tau（对齐实机电机固件 16 ms 速度滤波）并重置滤波状态。"""
    asset = env.scene[asset_cfg.name]
    n_joints = asset.data.joint_vel.shape[1]
    if (not hasattr(env, "_joint_vel_lpf")) or env._joint_vel_lpf.shape != (env.num_envs, n_joints):
        env._joint_vel_lpf = asset.data.joint_vel.clone()
    if (not hasattr(env, "_joint_vel_lpf_tau")) or env._joint_vel_lpf_tau.shape != (env.num_envs, 1):
        env._joint_vel_lpf_tau = torch.zeros(env.num_envs, 1, dtype=torch.float32, device=env.device)
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
    else:
        env_ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    lo, hi = float(tau_range[0]), float(tau_range[1])
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo < 0.0 or hi < lo:
        raise ValueError(f"无效的速度滤波时间常数区间: {tau_range}")
    env._joint_vel_lpf_tau[env_ids] = torch.empty(len(env_ids), 1, device=env.device).uniform_(lo, hi)
    env._joint_vel_lpf[env_ids] = asset.data.joint_vel[env_ids]


def push_moving_robots_by_velocity(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    command_threshold: float = 0.1,
) -> None:
    """仅对当前处于行走命令的环境施加突发速度扰动，与站立推拉课程完全解耦。"""
    if len(env_ids) == 0:
        return
    cmd = env.command_manager.get_command("base_velocity")
    moving_mask = cmd[env_ids].norm(dim=1) > float(command_threshold)
    moving_ids = env_ids[moving_mask]
    if len(moving_ids) == 0:
        return
    isaac_mdp.push_by_setting_velocity(env, moving_ids, velocity_range=velocity_range, asset_cfg=asset_cfg)


def apply_standing_stumble_reset(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | list[int],
    stumble_prob: float = 0.25,
    vx_range: tuple[float, float] = (-0.75, 0.75),
    vy_range: tuple[float, float] = (-0.65, 0.65),
    tilt_range: tuple[float, float] = (-0.07, 0.07),
    z_drop_offset: float = -0.032,
    grace_s: float = 1.5,
    command_threshold: float = 0.1,
) -> None:
    """在 episode reset 且 command_manager 已完成重采样之后，对部分零速站立环境注入初始水平冲击速度。

    目的：从第 1 轮开始就在 gait_phase=[0,0] 下高密度提供“带失衡初速必须迈步刹停”样本，
    跨越 0 速冻结相位的探索势垒；同时设置 _stumble_grace_steps 窗口通知步态塑形项允许激活单脚跨步引导。
    """
    ids = torch.as_tensor(env_ids, dtype=torch.long, device=env.device)
    if (not hasattr(env, "_stumble_grace_steps")) or env._stumble_grace_steps.shape != (env.num_envs,):
        env._stumble_grace_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    if len(ids) == 0:
        return
    env._stumble_grace_steps[ids] = 0
    if stumble_prob <= 0.0:
        return

    cmd = env.command_manager.get_command("base_velocity")
    standing = cmd[ids].norm(dim=1) <= float(command_threshold)
    pick = standing & (torch.rand(len(ids), device=env.device) < float(stumble_prob))
    stumble_ids = ids[pick]
    if len(stumble_ids) == 0:
        return

    asset = env.scene["robot"]
    # 轻微贴地放置，避免 3.8 cm 下落浮空期间白漂移，直接从触地迈步接管开始。
    root_pose = asset.data.root_pose_w[stumble_ids].clone()
    root_pose[:, 2] = root_pose[:, 2] + float(z_drop_offset)
    roll = torch.empty(len(stumble_ids), device=env.device).uniform_(*tilt_range)
    pitch = torch.empty(len(stumble_ids), device=env.device).uniform_(*tilt_range)
    zero = torch.zeros_like(roll)
    tilt_quat = quat_from_euler_xyz(roll, pitch, zero)
    root_pose[:, 3:7] = quat_mul(root_pose[:, 3:7], tilt_quat)
    asset.write_root_pose_to_sim(root_pose, env_ids=stumble_ids)

    root_vel = asset.data.root_vel_w[stumble_ids].clone()
    root_vel[:, 0] = torch.empty(len(stumble_ids), device=env.device).uniform_(*vx_range)
    root_vel[:, 1] = torch.empty(len(stumble_ids), device=env.device).uniform_(*vy_range)
    asset.write_root_velocity_to_sim(root_vel, env_ids=stumble_ids)

    env._stumble_grace_steps[stumble_ids] = max(1, int(round(float(grace_s) / float(env.step_dt))))


class StandingPushController:
    """零速站立期双模式推拉扰动控制器：瞬态猛推/拉（Impulse） + 持续推拉拖拽（Sustained）。

    - 使用 GPU 缓存质量，避免每次触发时 CPU<->GPU 同步。
    - 每步更新包络力与等效倾覆力矩，并通过 permanent_wrench_composer 施加到躯干上方。
    - 对外暴露 is_push_active / in_push_grace / in_recovery_window，供奖励层精确解耦。
    """

    def __init__(self, env: ManagerBasedRLEnv):
        self.env, self.cfg = env, env.cfg.push_recovery
        self.asset = env.scene["robot"]
        self.dt = float(env.step_dt)
        self.level_count = int(self.cfg.curriculum_levels)
        self._validate()

        ids, _ = self.asset.find_bodies("base", preserve_order=True)
        if len(ids) != 1:
            raise ValueError("standing pushes require exactly one base body")
        self.body_ids = ids

        foot_ids, _ = self.asset.find_bodies(["Link_R6", "Link_L6"], preserve_order=True)
        if len(foot_ids) != 2:
            raise ValueError("standing pushes require [Link_R6, Link_L6] foot bodies")
        self.foot_body_ids = foot_ids

        sensor = self.env.scene.sensors["contact_forces"]
        sensor_foot_ids, _ = sensor.find_bodies(["Link_R6", "Link_L6"], preserve_order=True)
        if len(sensor_foot_ids) != 2:
            raise ValueError("standing pushes require [Link_R6, Link_L6] in contact_forces sensor")
        self.sensor_foot_ids = sensor_foot_ids
        self.contact_sensor = sensor
        self.sole_pts_local = torch.tensor(
            [(x, y, -_W1196_FOOT_HEIGHT_OFFSET) for x, y in _W1196_SOLE_CORNERS_XY],
            device=env.device,
            dtype=torch.float32,
        )

        # 仅在 add_base_mass 为 startup 时永久缓存全身总质量，避免循环内 GPU<->CPU 同步。
        mass_term = getattr(getattr(getattr(env, "cfg", None), "events", None), "add_base_mass", None)
        self._static_masses = mass_term is None or getattr(mass_term, "mode", None) == "startup"
        masses = self.asset.root_physx_view.get_masses().to(device=env.device, dtype=torch.float32)
        self._cached_total_mass = masses.sum(dim=1) if self._static_masses else None

        n, device = env.num_envs, env.device
        self.level = torch.zeros(n, dtype=torch.long, device=device)
        self.fail_streak = torch.zeros(n, dtype=torch.long, device=device)
        self.total_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.remaining_steps = torch.zeros_like(self.level)
        self.pending = torch.zeros(n, dtype=torch.bool, device=device)
        self.applied = torch.zeros_like(self.pending)
        self.push_grace_timer = torch.zeros(n, device=device)
        self.countdown = torch.zeros(n, device=device)
        self.standing_time = torch.zeros_like(self.countdown)
        self.recovery_time = torch.zeros_like(self.countdown)
        self.settled_time = torch.zeros_like(self.countdown)

        # 峰值标称力/力矩与当前步实时施加力/力矩（及 1 步因果延迟外力供 Stage 1 教师观测）
        self.peak_force = torch.zeros(n, 1, 3, device=device)
        self.peak_torque = torch.zeros_like(self.peak_force)
        self.force = torch.zeros(n, 1, 3, device=device)
        self.torque = torch.zeros_like(self.force)
        self.applied_height = torch.zeros(n, device=device)
        self.ramp_in_s = torch.full((n,), max(self.dt, float(self.cfg.sustained_ramp_s)), device=device)
        self.prev_force = torch.zeros(n, 1, 3, device=device)
        self.prev_height = torch.zeros(n, device=device)
        self.prev_active = torch.zeros(n, dtype=torch.bool, device=device)

        self.trial_mode = torch.zeros(n, dtype=torch.long, device=device)  # 0=impulse, 1=sustained
        self.trial_had_step = torch.zeros(n, dtype=torch.bool, device=device)
        self.trial_had_double_flight = torch.zeros(n, dtype=torch.bool, device=device)
        self.prev_foot_airborne = torch.zeros(n, 2, dtype=torch.bool, device=device)
        self.trial_post_push_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.last_success_steps = torch.zeros(n, dtype=torch.long, device=device)
        self.last_success_mode = torch.zeros(n, dtype=torch.long, device=device)
        self.just_succeeded = torch.zeros(n, dtype=torch.bool, device=device)

        self.actual_delta_v = torch.zeros_like(self.countdown)
        self.actual_duration = torch.zeros_like(self.countdown)
        self.started = torch.zeros_like(self.countdown)
        self.successes = torch.zeros_like(self.countdown)
        self.failures = torch.zeros_like(self.countdown)
        self.cancellations = torch.zeros_like(self.countdown)
        self.impulse_successes = torch.zeros_like(self.countdown)
        self.impulse_failures = torch.zeros_like(self.countdown)
        self.impulse_success_steps_sum = torch.zeros_like(self.countdown)
        self.sustained_successes = torch.zeros_like(self.countdown)
        self.sustained_failures = torch.zeros_like(self.countdown)
        self.step_taken_trials = torch.zeros_like(self.countdown)
        self.double_flight_trials = torch.zeros_like(self.countdown)
        self.completed_trials_with_diag = torch.zeros_like(self.countdown)
        self.schedule_diagnostics: dict[str, torch.Tensor] = {}
        self._schedule(torch.arange(n, device=device))

    @property
    def is_push_active(self) -> torch.Tensor:
        return self.remaining_steps > 0

    @property
    def in_push_grace(self) -> torch.Tensor:
        return (self.remaining_steps > 0) | (self.push_grace_timer > 0.0)

    @property
    def in_recovery_window(self) -> torch.Tensor:
        return (self.remaining_steps > 0) | self.pending

    def _validate(self):
        cfg = self.cfg
        if not math.isfinite(self.dt) or self.dt <= 0 or self.level_count < 2:
            raise ValueError("push controller requires positive dt and at least two curriculum levels")
        for name in (
            "force_interval_s",
            "force_duration_s",
            "initial_impulse_velocity_range",
            "maximum_impulse_velocity_range",
            "initial_sustained_duration_s",
            "maximum_sustained_duration_s",
            "initial_sustained_accel_range",
            "maximum_sustained_accel_range",
            "force_height_range",
        ):
            bounds = getattr(cfg, name)
            if (
                len(bounds) != 2
                or not all(math.isfinite(float(x)) for x in bounds)
                or bounds[0] < 0
                or bounds[1] < bounds[0]
            ):
                raise ValueError(f"invalid standing push range: {name}")
        for name in (
            "force_max_acceleration",
            "sustained_ramp_s",
            "recovery_timeout_s",
            "recovery_stable_s",
            "recovery_grace_s",
            "recovery_quiet_threshold",
        ):
            value = float(getattr(cfg, name))
            if not math.isfinite(value) or value < 0:
                raise ValueError(f"invalid standing push setting: {name}")
        if not 0.0 <= float(cfg.sustained_prob) <= 1.0:
            raise ValueError("sustained_prob must be in [0, 1]")
        if not 0.0 <= float(cfg.mild_impulse_prob) <= 1.0:
            raise ValueError("mild_impulse_prob must be in [0, 1]")

    def _total_mass(self, ids: torch.Tensor) -> torch.Tensor:
        if self._cached_total_mass is not None:
            return self._cached_total_mass[ids]
        masses = self.asset.root_physx_view.get_masses().to(device=self.env.device, dtype=torch.float32)
        return masses.sum(dim=1)[ids]

    def _schedule(self, ids: torch.Tensor):
        self.countdown[ids] = torch.empty(len(ids), device=self.env.device).uniform_(*self.cfg.force_interval_s)

    def _moving(self) -> torch.Tensor:
        return self.env.command_manager.get_command("base_velocity").norm(dim=1) > self.env.cfg.gait.command_threshold

    def _quiet_value(self) -> torch.Tensor:
        from .rewards import recovery_stability

        return recovery_stability(self.env)["quiet"]

    def _recovery_settled(self) -> torch.Tensor:
        """训练期低噪声物理恢复判定：以 CoM 速度、机身倾角、CP 捕获与未双脚腾空判定恢复，避免探索期角速度毛刺锁死课程。"""
        from .rewards import recovery_stability

        st = recovery_stability(self.env)
        cfg = self.cfg
        return (
            (st["speed"] <= float(getattr(cfg, "recovery_settle_speed", 0.15)))
            & (st["tilt"] <= float(getattr(cfg, "recovery_settle_tilt", 0.12)))
            & (st["d_cp_grounded"] <= float(getattr(cfg, "recovery_settle_cp", 0.025)))
            & (~st["double_flight"])
        )

    def _refresh_instant_wrench(self):
        active = self.remaining_steps > 0
        if not active.any():
            self.force.zero_()
            self.torque.zero_()
            return
        scale = torch.zeros(self.env.num_envs, device=self.env.device, dtype=torch.float32)
        # 瞬态猛推保持方波；持续推拉采用平滑线性加/卸载包络（避免阶跃剪切）
        imp = active & (self.trial_mode == 0)
        sus = active & (self.trial_mode == 1)
        scale[imp] = 1.0
        if sus.any():
            ramp_in_t = self.ramp_in_s[sus].clamp_min(self.dt)
            ramp_out_t = max(self.dt, float(getattr(self.cfg, "sustained_ramp_out_s", self.cfg.sustained_ramp_s)))
            elapsed = (self.total_steps[sus] - self.remaining_steps[sus] + 1).float() * self.dt
            remain = self.remaining_steps[sus].float() * self.dt
            ramp_in = (elapsed / ramp_in_t).clamp(0.0, 1.0)
            ramp_out = (remain / ramp_out_t).clamp(0.0, 1.0)
            scale[sus] = torch.minimum(ramp_in, ramp_out)
        scale_v = scale.view(-1, 1, 1)
        self.force = self.peak_force * scale_v
        self.torque = self.peak_torque * scale_v

    def _write(self, ids: torch.Tensor | None = None):
        force = self.force if ids is None else self.force[ids]
        torque = self.torque if ids is None else self.torque[ids]
        quat = self.asset.data.body_link_quat_w[:, self.body_ids]
        if ids is not None:
            quat = quat[ids]
        force = quat_apply_inverse(quat, force)
        torque = quat_apply_inverse(quat, torque)
        self.asset.permanent_wrench_composer.set_forces_and_torques(
            forces=force, torques=torque, body_ids=self.body_ids, env_ids=ids, is_global=False
        )

    def _finish(self, ids: torch.Tensor, outcome: str):
        if outcome in ("success", "failure"):
            imp = self.trial_mode[ids] == 0
            sus = self.trial_mode[ids] == 1
            step_f = self.trial_had_step[ids].float()
            df_f = self.trial_had_double_flight[ids].float()
            self.step_taken_trials[ids] += step_f
            self.double_flight_trials[ids] += df_f
            self.completed_trials_with_diag[ids] += 1.0
            if outcome == "success":
                self.successes[ids] += 1
                self.impulse_successes[ids[imp]] += 1
                self.impulse_success_steps_sum[ids[imp]] += self.trial_post_push_steps[ids[imp]].float()
                self.sustained_successes[ids[sus]] += 1
                self.fail_streak[ids] = 0
                self.level[ids] = (self.level[ids] + 1).clamp_max(self.level_count - 1)
            else:
                self.failures[ids] += 1
                self.impulse_failures[ids[imp]] += 1
                self.sustained_failures[ids[sus]] += 1
                # 连续失败 2 次才降 1 级，避免早期 p=0.35~0.49 时马尔可夫稳态将课程锁死在 Level 0-1
                self.fail_streak[ids] += 1
                demote = self.fail_streak[ids] >= 2
                if demote.any():
                    d_ids = ids[demote]
                    self.level[d_ids] = (self.level[d_ids] - 1).clamp_min(0)
                    self.fail_streak[d_ids] = 0
        else:
            self.cancellations[ids] += 1
            self.push_grace_timer[ids] = 0.0

        self.total_steps[ids] = 0
        self.remaining_steps[ids] = 0
        self.pending[ids] = False
        self.applied[ids] = False
        self.recovery_time[ids] = 0
        self.settled_time[ids] = 0
        self.trial_had_step[ids] = False
        self.trial_had_double_flight[ids] = False
        self.trial_post_push_steps[ids] = 0
        self.prev_foot_airborne[ids] = False
        self.peak_force[ids] = 0
        self.peak_torque[ids] = 0
        self.force[ids] = 0
        self.torque[ids] = 0
        self.applied_height[ids] = 0.0
        self._schedule(ids)

    def _start(self, ids: torch.Tensor):
        cfg = self.cfg
        device = self.env.device
        n_sel = len(ids)
        is_sus = torch.rand(n_sel, device=device) < float(cfg.sustained_prob)
        mode = is_sus.long()
        # 25% 试验注入跨级高强度探测（+1~+3 级），确保早期就能持续接触必须迈步才能抗住的 35-55 N 推力
        eff_level = self.level[ids].clone()
        probe = torch.rand(n_sel, device=device) < float(getattr(cfg, "high_level_probe_prob", 0.25))
        if probe.any():
            boost = torch.randint(1, 4, (int(probe.sum().item()),), device=device)
            eff_level[probe] = (eff_level[probe] + boost).clamp_max(self.level_count - 1)
        fraction = eff_level.float() / (self.level_count - 1)
        total_mass = self._total_mass(ids)

        # 采样持续时间与加速度幅度
        duration = torch.empty(n_sel, device=device)
        acceleration = torch.empty(n_sel, device=device)

        imp_mask = ~is_sus
        if imp_mask.any():
            m = int(imp_mask.sum().item())
            d_imp = torch.empty(m, device=device).uniform_(*cfg.force_duration_s)
            init_v, max_v = cfg.initial_impulse_velocity_range, cfg.maximum_impulse_velocity_range
            f_imp = fraction[imp_mask]
            lo = init_v[0] + f_imp * (max_v[0] - init_v[0])
            hi = init_v[1] + f_imp * (max_v[1] - init_v[1])
            dv = lo + torch.rand(m, device=device) * (hi - lo)
            # 保留轻推样本（5-16 N），训练“极轻碰平稳缓冲、轻推成比例柔顺消力、绝不反冲爆发”的人类反应
            mild = torch.rand(m, device=device) < float(cfg.mild_impulse_prob)
            if mild.any():
                dv[mild] = torch.empty(int(mild.sum().item()), device=device).uniform_(0.08, 0.22)
            acc_imp = (dv / d_imp).clamp_max(float(cfg.force_max_acceleration))
            duration[imp_mask] = d_imp
            acceleration[imp_mask] = acc_imp

        if is_sus.any():
            m = int(is_sus.sum().item())
            f_sus = fraction[is_sus]
            init_d, max_d = cfg.initial_sustained_duration_s, cfg.maximum_sustained_duration_s
            lo_d = init_d[0] + f_sus * (max_d[0] - init_d[0])
            hi_d = init_d[1] + f_sus * (max_d[1] - init_d[1])
            d_sus = lo_d + torch.rand(m, device=device) * (hi_d - lo_d)
            init_a, max_a = cfg.initial_sustained_accel_range, cfg.maximum_sustained_accel_range
            lo_a = init_a[0] + f_sus * (max_a[0] - init_a[0])
            hi_a = init_a[1] + f_sus * (max_a[1] - init_a[1])
            acc_sus = (lo_a + torch.rand(m, device=device) * (hi_a - lo_a)).clamp_max(float(cfg.force_max_acceleration))
            # Gen 3.2：按比例混合快斜坡与慢斜坡持续推，确保慢斜坡有足够平台保持时间
            slow_prob = float(getattr(cfg, "sustained_slow_prob", 0.0))
            slow_rng = getattr(cfg, "sustained_slow_ramp_range_s", (0.40, 1.10))
            fast_rng = getattr(cfg, "sustained_fast_ramp_range_s", (float(cfg.sustained_ramp_s), float(cfg.sustained_ramp_s)))
            is_slow = torch.rand(m, device=device) < slow_prob
            ramp_slow = torch.empty(m, device=device).uniform_(float(slow_rng[0]), float(slow_rng[1]))
            ramp_fast = torch.empty(m, device=device).uniform_(float(fast_rng[0]), float(fast_rng[1]))
            ramp_in_sel = torch.where(is_slow, ramp_slow, ramp_fast)
            hold_min = ramp_in_sel + torch.empty(m, device=device).uniform_(0.50, 0.95)
            d_sus = torch.where(is_slow, torch.maximum(d_sus, hold_min), d_sus)
            self.ramp_in_s[ids[is_sus]] = ramp_in_sel
            duration[is_sus] = d_sus
            acceleration[is_sus] = acc_sus
        if imp_mask.any():
            self.ramp_in_s[ids[imp_mask]] = self.dt

        steps = torch.round(duration / self.dt).long().clamp_min(1)
        duration = steps.float() * self.dt
        # 均衡覆盖后向（-4cm 短后跟难区）+ 前向（+15.4cm 长前掌慢推易死蹲区）+ 全向均匀
        angle = 2.0 * math.pi * torch.rand(n_sel, device=device)
        bwd_prob = float(getattr(cfg, "backward_focus_prob", 0.30))
        fwd_prob = float(getattr(cfg, "forward_focus_prob", 0.0))
        if bwd_prob > 0.0 or fwd_prob > 0.0:
            u_dir = torch.rand(n_sel, device=device)
            bwd_pick = u_dir < bwd_prob
            fwd_pick = (u_dir >= bwd_prob) & (u_dir < (bwd_prob + fwd_prob))
            focus_mask = bwd_pick | fwd_pick
            if focus_mask.any():
                x_u = torch.tensor([[1.0, 0.0, 0.0]], device=device, dtype=torch.float32).expand(int(focus_mask.sum().item()), 3)
                fwd_sel = quat_apply(self.asset.data.root_link_quat_w[ids[focus_mask]], x_u)
                base_yaw = torch.atan2(fwd_sel[:, 1], fwd_sel[:, 0])
                jitter = torch.empty(int(focus_mask.sum().item()), device=device).uniform_(-0.75, 0.75)
                is_bwd_f = bwd_pick[focus_mask]
                angle[focus_mask] = base_yaw + torch.where(is_bwd_f, math.pi, 0.0) + jitter
        magnitude = total_mass * acceleration
        force = torch.stack((magnitude * angle.cos(), magnitude * angle.sin(), torch.zeros_like(angle)), dim=1)
        height = torch.empty(n_sel, device=device).uniform_(*cfg.force_height_range)
        offset = torch.stack((torch.zeros_like(height), torch.zeros_like(height), height), dim=1)

        self.trial_mode[ids] = mode
        self.trial_had_step[ids] = False
        self.trial_had_double_flight[ids] = False
        self.trial_post_push_steps[ids] = 0
        self.prev_foot_airborne[ids] = False
        self.peak_force[ids, 0] = force
        self.peak_torque[ids, 0] = torch.linalg.cross(offset, force, dim=1)
        self.applied_height[ids] = height
        self.total_steps[ids] = steps
        self.remaining_steps[ids] = steps
        self.push_grace_timer[ids] = 0.0
        self.actual_duration[ids] = duration
        self.actual_delta_v[ids] = acceleration * duration
        self.started[ids] += 1

    def before_step(self):
        # 缓存上一步（20 ms 因果延迟）外力，供 Stage 1 教师 Actor 使用，确保 100% 因果可蒸馏给 705D 学生
        self.prev_force.copy_(self.force)
        self.prev_height.copy_(self.applied_height)
        self.prev_active.copy_(self.remaining_steps > 0)

        moving = self._moving()
        quiet = self._quiet_value()
        quiet_standing = ~moving & (quiet >= float(self.cfg.force_start_quiet))
        self.standing_time = torch.where(~moving, self.standing_time + self.dt, 0.0)
        trial = (self.remaining_steps > 0) | self.pending
        cancel = (trial & moving).nonzero(as_tuple=False).flatten()
        if len(cancel):
            self._finish(cancel, "cancel")
        idle = (self.remaining_steps == 0) & ~self.pending
        stumble_steps = getattr(self.env, "_stumble_grace_steps", None)
        no_stumble = (stumble_steps == 0) if stumble_steps is not None else torch.ones_like(idle)
        post_spawn = self.env.episode_length_buf > 20
        eligible = idle & ~moving & no_stumble & post_spawn
        self.countdown -= eligible.float() * self.dt
        due = eligible & (self.countdown <= 1e-6)
        # 纯外生计时触发（绝不按策略姿态 quiet 门控），从根本上消除“故意前倾躲避外推”的奖励漏洞
        settled = self.standing_time + 1e-6 >= float(self.cfg.minimum_standing_s)
        self.schedule_diagnostics = {
            "PushRecovery/zero_command_fraction": (~moving).float().mean(),
            "PushRecovery/quiet_zero_fraction": quiet_standing.sum() / (~moving).sum().clamp_min(1),
            "PushRecovery/due_waiting_for_stability_fraction": (due & ~settled).float().mean(),
        }
        start = (due & settled).nonzero(as_tuple=False).flatten()
        if len(start):
            self._start(start)
            self.env._recovery_stability_cache = None
        self.applied = self.remaining_steps > 0
        self._refresh_instant_wrench()
        self._write()

    def _update_step_telemetry(self):
        active_or_pending = (self.applied | self.pending) & ~self._moving()
        if not active_or_pending.any():
            return
        fz_hist = self.contact_sensor.data.net_forces_w_history[:, :, self.sensor_foot_ids, 2].amax(dim=1)
        in_contact = fz_hist > 5.0
        single_support = in_contact.sum(dim=1) == 1

        foot_pos = self.asset.data.body_pos_w[:, self.foot_body_ids, :]
        foot_quat = self.asset.data.body_quat_w[:, self.foot_body_ids, :]
        n_e, n_f = foot_pos.shape[:2]
        n_p = self.sole_pts_local.shape[0]
        world_off = quat_apply(
            foot_quat.unsqueeze(2).expand(n_e, n_f, n_p, 4),
            self.sole_pts_local.view(1, 1, n_p, 3).expand(n_e, n_f, n_p, 3),
        )
        sole_min_z = (foot_pos[:, :, 2:3] + world_off[..., 2]).amin(dim=-1)  # (N, 2)
        double_flight = (fz_hist < 2.0).all(dim=1) & (sole_min_z > 0.008).all(dim=1)
        swing_lift = (~in_contact) & (sole_min_z > 0.015)
        took_step = active_or_pending & single_support & swing_lift.any(dim=1)
        self.trial_had_step |= took_step
        self.trial_had_double_flight |= (active_or_pending & double_flight)

        # 统计撤力后（pending 且非施力期）的真实物理抬脚次数（每条腿由着地->离地上升沿计 1 步），
        # 用于精准约束“瞬推 2-3 步干脆停稳、不拖沓碎步”，持续推在施力期间不计数。
        post_push = self.pending & (~self.applied) & (~self._moving())
        new_lifts = (swing_lift & (~self.prev_foot_airborne)).sum(dim=1)
        self.trial_post_push_steps += torch.where(post_push, new_lifts, torch.zeros_like(new_lifts))
        self.prev_foot_airborne = torch.where(active_or_pending.unsqueeze(1), swing_lift, torch.zeros_like(swing_lift))

    def after_step(self):
        self.just_succeeded[:] = False
        moving = self._moving()
        self.push_grace_timer = torch.where(
            moving,
            torch.zeros_like(self.push_grace_timer),
            (self.push_grace_timer - self.dt).clamp_min(0.0),
        )
        cancel = (((self.remaining_steps > 0) | self.pending) & moving).nonzero(as_tuple=False).flatten()
        if len(cancel):
            self._finish(cancel, "cancel")

        self._update_step_telemetry()

        previously_pending = self.pending.clone()
        self.remaining_steps[self.applied] -= 1
        ended = self.applied & (self.remaining_steps == 0)
        self.pending |= ended
        self.push_grace_timer[ended] = float(self.cfg.recovery_grace_s)
        ended_ids = ended.nonzero(as_tuple=False).flatten()
        if len(ended_ids):
            self.peak_force[ended_ids] = 0
            self.peak_torque[ended_ids] = 0
            self.force[ended_ids] = 0
            self.torque[ended_ids] = 0
            self.applied_height[ended_ids] = 0.0
            self._write(ended_ids)
        if len(ended_ids) or len(cancel):
            self.env._recovery_stability_cache = None
        self.applied[:] = False

        self.recovery_time[previously_pending] += self.dt
        settled_now = self._recovery_settled()
        # 漏桶式累计稳定时长（+dt / -dt），容忍单帧物理数值抖动，同时严卡真实持续稳态（0.30 s）
        self.settled_time = torch.where(
            previously_pending,
            torch.where(settled_now, self.settled_time + self.dt, (self.settled_time - self.dt).clamp_min(0.0)),
            torch.zeros_like(self.settled_time),
        )
        success = (
            previously_pending
            & (self.settled_time >= float(self.cfg.recovery_stable_s))
            & (self.recovery_time <= float(self.cfg.recovery_timeout_s) + 1e-6)
        )
        failed = previously_pending & ~success & (self.recovery_time >= float(self.cfg.recovery_timeout_s))
        success_ids = success.nonzero(as_tuple=False).flatten()
        failed_ids = failed.nonzero(as_tuple=False).flatten()
        if len(success_ids):
            self.last_success_steps[success_ids] = self.trial_post_push_steps[success_ids]
            self.last_success_mode[success_ids] = self.trial_mode[success_ids]
            self._finish(success_ids, "success")
            self.just_succeeded[success_ids] = True
        if len(failed_ids):
            self._finish(failed_ids, "failure")
        if len(cancel):
            self._write(cancel)

    def reset(self, env_ids, failed=None):
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.env.device)
        trial = (self.remaining_steps[ids] > 0) | self.pending[ids]
        if failed is None:
            failed = torch.zeros(len(ids), dtype=torch.bool, device=self.env.device)
        failed = torch.as_tensor(failed, dtype=torch.bool, device=self.env.device)
        failure_ids, cancel_ids = ids[trial & failed], ids[trial & ~failed]
        if len(failure_ids):
            self._finish(failure_ids, "failure")
        if len(cancel_ids):
            self._finish(cancel_ids, "cancel")
        self.total_steps[ids] = 0
        self.remaining_steps[ids] = 0
        self.pending[ids] = False
        self.applied[ids] = False
        self.push_grace_timer[ids] = 0.0
        self.standing_time[ids] = 0
        self.recovery_time[ids] = 0
        self.settled_time[ids] = 0
        self.trial_had_step[ids] = False
        self.trial_had_double_flight[ids] = False
        self.trial_post_push_steps[ids] = 0
        self.prev_foot_airborne[ids] = False
        self.last_success_steps[ids] = 0
        self.last_success_mode[ids] = 0
        self.just_succeeded[ids] = False
        self.peak_force[ids] = 0
        self.peak_torque[ids] = 0
        self.force[ids] = 0
        self.torque[ids] = 0
        self.applied_height[ids] = 0.0
        self.prev_force[ids] = 0
        self.prev_height[ids] = 0.0
        self.prev_active[ids] = False
        self._schedule(ids)
        self._write(ids)

    def diagnostics(self) -> dict[str, torch.Tensor]:
        completed = self.successes.sum() + self.failures.sum()
        imp_comp = self.impulse_successes.sum() + self.impulse_failures.sum()
        sus_comp = self.sustained_successes.sum() + self.sustained_failures.sum()
        diag_comp = self.completed_trials_with_diag.sum().clamp_min(1)
        return {
            **self.schedule_diagnostics,
            "PushRecovery/level_mean": self.level.float().mean(),
            "PushRecovery/active_fraction": (self.remaining_steps > 0).float().mean(),
            "PushRecovery/pending_fraction": self.pending.float().mean(),
            "PushRecovery/started_total": self.started.sum(),
            "PushRecovery/success_total": self.successes.sum(),
            "PushRecovery/failure_total": self.failures.sum(),
            "PushRecovery/cancelled_total": self.cancellations.sum(),
            "PushRecovery/completed_success_fraction": self.successes.sum() / completed.clamp_min(1),
            "PushRecovery/impulse_success_fraction": self.impulse_successes.sum() / imp_comp.clamp_min(1),
            "PushRecovery/impulse_success_steps_mean": self.impulse_success_steps_sum.sum() / self.impulse_successes.sum().clamp_min(1),
            "PushRecovery/sustained_success_fraction": self.sustained_successes.sum() / sus_comp.clamp_min(1),
            "PushRecovery/step_taken_fraction": self.step_taken_trials.sum() / diag_comp,
            "PushRecovery/double_flight_fraction": self.double_flight_trials.sum() / diag_comp,
            "PushRecovery/last_impulse_delta_v_mean": self.actual_delta_v.mean(),
            "PushRecovery/last_duration_mean": self.actual_duration.mean(),
        }

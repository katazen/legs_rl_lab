"""nlegs_body_flat：与 2026-11-03 W1196 rough 基准一致的 events 实现。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import math
import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def randomize_joint_zero_bias(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    bias_range: tuple[float, float] | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    bias_ranges: dict[str, tuple[float, float]] | None = None,
) -> None:
    """给每个环境抽一组"标0偏置":模拟实机编码器零位标定误差。

    支持单区间 ``bias_range``（配合 ``asset_cfg``）或分关节正则字典 ``bias_ranges``
    （如 ``{".*5": (-0.04, 0.04), ".*2": (-0.015, 0.015), ".*6": (-0.015, 0.015)}``）；
    未选中的关节保持为零；reset 时采样、整幕不变。
    写入 env._joint_zero_bias 缓冲: joint_pos_rel_biased 给策略观测加 b,
    ZeroBiasJointPositionAction 将编码器目标减 b 后送入仿真电机。
    使用普通 JointPositionAction 的任务仍只有观测偏置。critic 保持物理真值。

    对称范围(mean=0)是有意为之: 目的是让策略对任意方向的恒定零偏都鲁棒,
    而不是去拟合当前实机那个特定偏置(重标0后偏置就变了)。
    """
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
    """独立按绝对区间随机化关节 armature、静摩擦、动摩擦与粘滞阻尼（推荐 startup 模式）。

    IsaacLab 内置 randomize_joint_parameters 会用同一个区间同时覆盖 static/dynamic/viscous，
    导致近零的粘滞阻尼被干摩擦区间错误拉高；本函数将各物理项完全解耦。
    """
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


class StandingPushController:
    """Finite torso pushes during quiet zero-command standing, with outcome curriculum.

    This owns only the base body's permanent wrench. The force is refreshed before
    every control step, then PhysX applies it on every decimated physics step.
    It never changes commands, observations, gait state, or joint targets.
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
        n, device = env.num_envs, env.device
        self.level = torch.zeros(n, dtype=torch.long, device=device)
        self.remaining_steps = torch.zeros_like(self.level)
        self.pending = torch.zeros(n, dtype=torch.bool, device=device)
        self.applied = torch.zeros_like(self.pending)
        self.countdown = torch.zeros(n, device=device)
        self.standing_time = torch.zeros_like(self.countdown)
        self.recovery_time = torch.zeros_like(self.countdown)
        self.settled_time = torch.zeros_like(self.countdown)
        self.force = torch.zeros(n, 1, 3, device=device)
        self.torque = torch.zeros_like(self.force)
        self.actual_delta_v = torch.zeros_like(self.countdown)
        self.actual_duration = torch.zeros_like(self.countdown)
        self.started = torch.zeros_like(self.countdown)
        self.successes = torch.zeros_like(self.countdown)
        self.failures = torch.zeros_like(self.countdown)
        self.cancellations = torch.zeros_like(self.countdown)
        self.schedule_diagnostics = {}
        self._schedule(torch.arange(n, device=device))

    def _validate(self):
        cfg = self.cfg
        if not math.isfinite(self.dt) or self.dt <= 0 or self.level_count < 2:
            raise ValueError("push controller requires positive dt and at least two curriculum levels")
        for name in ("force_interval_s", "force_duration_s", "initial_impulse_velocity_range",
                     "maximum_impulse_velocity_range", "force_height_range"):
            bounds = getattr(cfg, name)
            if (len(bounds) != 2 or not all(math.isfinite(float(x)) for x in bounds)
                    or bounds[0] < 0 or bounds[1] < bounds[0]):
                raise ValueError(f"invalid standing push range: {name}")
        for name in ("force_max_acceleration", "recovery_timeout_s", "recovery_stable_s"):
            value = float(getattr(cfg, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"invalid standing push setting: {name}")
        if cfg.force_duration_s[0] <= 0 or cfg.force_interval_s[0] <= 0:
            raise ValueError("standing push duration and interval must be positive")
        if (not math.isfinite(float(cfg.minimum_standing_s)) or cfg.minimum_standing_s < 0
                or not 0 < cfg.force_start_quiet <= 1
                or cfg.recovery_stable_s > cfg.recovery_timeout_s):
            raise ValueError("invalid standing push recovery timing")
        if any(a > b for a, b in zip(cfg.initial_impulse_velocity_range,
                                     cfg.maximum_impulse_velocity_range)):
            raise ValueError("push curriculum must not reduce impulse bounds")

    def _schedule(self, ids):
        self.countdown[ids] = torch.empty(len(ids), device=self.env.device).uniform_(
            *self.cfg.force_interval_s)

    def _moving(self):
        return self.env.command_manager.get_command("base_velocity").norm(dim=1) > self.env.cfg.gait.command_threshold

    def _quiet(self):
        # Reward-only balance information is also used to schedule training forces.
        from .rewards import recovery_stability
        return recovery_stability(self.env)["quiet"] >= self.cfg.force_start_quiet

    def _write(self, ids=None):
        force = self.force if ids is None else self.force[ids]
        torque = self.torque if ids is None else self.torque[ids]
        quat = self.asset.data.body_link_quat_w[:, self.body_ids]
        if ids is not None:
            quat = quat[ids]
        # Permanent composer caches global transforms until reset. Rotate using
        # current link poses explicitly, without clearing any other body wrench.
        force = quat_apply_inverse(quat, force)
        torque = quat_apply_inverse(quat, torque)
        self.asset.permanent_wrench_composer.set_forces_and_torques(
            forces=force, torques=torque, body_ids=self.body_ids, env_ids=ids, is_global=False)

    def _finish(self, ids, outcome):
        if outcome == "success":
            self.successes[ids] += 1
            self.level[ids] = (self.level[ids] + 1).clamp_max(self.level_count - 1)
        elif outcome == "failure":
            self.failures[ids] += 1
            self.level[ids] = (self.level[ids] - 1).clamp_min(0)
        else:
            self.cancellations[ids] += 1
        self.remaining_steps[ids] = 0
        self.pending[ids] = False
        self.applied[ids] = False
        self.recovery_time[ids] = 0
        self.settled_time[ids] = 0
        self.force[ids] = 0
        self.torque[ids] = 0
        self._schedule(ids)

    def _start(self, ids):
        cfg = self.cfg
        duration = torch.empty(len(ids), device=self.env.device).uniform_(*cfg.force_duration_s)
        steps = torch.round(duration / self.dt).long().clamp_min(1)
        duration = steps * self.dt
        fraction = self.level[ids].float() / (self.level_count - 1)
        initial, maximum = cfg.initial_impulse_velocity_range, cfg.maximum_impulse_velocity_range
        lo = initial[0] + fraction * (maximum[0] - initial[0])
        hi = initial[1] + fraction * (maximum[1] - initial[1])
        delta_v = lo + torch.rand(len(ids), device=self.env.device) * (hi - lo)
        acceleration = (delta_v / duration).clamp_max(cfg.force_max_acceleration)
        # Reset-time mass randomization makes nominal/default masses unsuitable.
        masses = self.asset.root_physx_view.get_masses().to(self.env.device)
        total_mass = masses.sum(dim=1)[ids]
        angle = 2.0 * math.pi * torch.rand(len(ids), device=self.env.device)
        magnitude = total_mass * acceleration
        force = torch.stack((magnitude * angle.cos(), magnitude * angle.sin(), torch.zeros_like(angle)), dim=1)
        height = torch.empty(len(ids), device=self.env.device).uniform_(*cfg.force_height_range)
        offset = torch.stack((torch.zeros_like(height), torch.zeros_like(height), height), dim=1)
        self.force[ids, 0] = force
        self.torque[ids, 0] = torch.linalg.cross(offset, force, dim=1)
        self.remaining_steps[ids] = steps
        self.actual_duration[ids] = duration
        self.actual_delta_v[ids] = acceleration * duration
        self.started[ids] += 1

    def before_step(self):
        moving = self._moving()
        quiet_standing = ~moving & self._quiet()
        # Debounce return to a zero command, without requiring consecutive quiet samples.
        self.standing_time = torch.where(~moving, self.standing_time + self.dt, 0.0)
        trial = (self.remaining_steps > 0) | self.pending
        cancel = (trial & moving).nonzero(as_tuple=False).flatten()
        if len(cancel):
            self._finish(cancel, "cancel")
        idle = (self.remaining_steps == 0) & ~self.pending
        eligible = idle & ~moving
        # Count zero-command time even while settling; require quietness only at release.
        self.countdown -= eligible.float() * self.dt
        due = eligible & (self.countdown <= 1e-6)
        settled = quiet_standing & (self.standing_time + 1e-6 >= self.cfg.minimum_standing_s)
        self.schedule_diagnostics = {
            "PushRecovery/zero_command_fraction": (~moving).float().mean(),
            "PushRecovery/quiet_zero_fraction": quiet_standing.sum() / (~moving).sum().clamp_min(1),
            "PushRecovery/due_waiting_for_stability_fraction": (due & ~settled).float().mean(),
            "PushRecovery/idle_zero_countdown_mean_s": (self.countdown.clamp_min(0) * eligible).sum()
            / eligible.sum().clamp_min(1),
        }
        start = (due & settled).nonzero(as_tuple=False).flatten()
        if len(start):
            self._start(start)
        self.applied = self.remaining_steps > 0
        self._write()

    def after_step(self):
        # Automatic resets have already cleared their applied/pending masks.
        moving = self._moving()
        cancel = (((self.remaining_steps > 0) | self.pending) & moving).nonzero(as_tuple=False).flatten()
        if len(cancel):
            self._finish(cancel, "cancel")
        previously_pending = self.pending.clone()
        self.remaining_steps[self.applied] -= 1
        ended = self.applied & (self.remaining_steps == 0)
        self.pending |= ended
        ended_ids = ended.nonzero(as_tuple=False).flatten()
        if len(ended_ids):
            self.force[ended_ids] = 0
            self.torque[ended_ids] = 0
            self._write(ended_ids)
        self.applied[:] = False
        self.recovery_time[previously_pending] += self.dt
        quiet = self._quiet()
        self.settled_time = torch.where(previously_pending & quiet, self.settled_time + self.dt, 0.0)
        success = (previously_pending & (self.settled_time >= self.cfg.recovery_stable_s)
                   & (self.recovery_time <= self.cfg.recovery_timeout_s + 1e-6))
        failed = previously_pending & ~success & (self.recovery_time >= self.cfg.recovery_timeout_s)
        success_ids, failed_ids = success.nonzero(as_tuple=False).flatten(), failed.nonzero(as_tuple=False).flatten()
        if len(success_ids):
            self._finish(success_ids, "success")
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
        self.remaining_steps[ids] = 0
        self.pending[ids] = False
        self.applied[ids] = False
        self.standing_time[ids] = 0
        self.recovery_time[ids] = 0
        self.settled_time[ids] = 0
        self.force[ids] = 0
        self.torque[ids] = 0
        self._schedule(ids)
        self._write(ids)

    def diagnostics(self):
        completed = self.successes.sum() + self.failures.sum()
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
            "PushRecovery/last_impulse_delta_v_mean": self.actual_delta_v.mean(),
            "PushRecovery/last_duration_mean": self.actual_duration.mean(),
        }

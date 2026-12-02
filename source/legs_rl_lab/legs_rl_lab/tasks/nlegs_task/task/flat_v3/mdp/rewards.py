"""nlegs_body_flat：rough 行走奖励与统一门控的静止目标。"""

from __future__ import annotations

from typing import TYPE_CHECKING

import hashlib
import io
import math
from pathlib import Path

import torch

from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.rewards import base_height_l2 as isaac_base_height_l2
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_apply

from .gait import gait_motion_weight, get_phase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class MotionReferenceCost(ManagerTermBase):
    """Bounded action cost against a frozen reference on the retained actor input.

    Rewards run before reset/command/observation updates, so ``obs_buf`` still
    holds the noisy, scaled history that generated ``action_manager.action``.
    A history containing stationary zero-phase frames is outside this walking
    reference's domain. This term never recomputes observations or gait state.
    """

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._reference_path = str(cfg.params["reference_path"])
        self._reference_sha256 = cfg.params["reference_sha256"]
        self._error_scale = float(cfg.params.get("error_scale", 0.05))
        if not math.isfinite(self._error_scale) or self._error_scale <= 0.0:
            raise ValueError("motion reference error_scale must be finite and positive")
        if (not isinstance(self._reference_sha256, str) or len(self._reference_sha256) != 64
                or any(c not in "0123456789abcdef" for c in self._reference_sha256)):
            raise ValueError("motion reference requires a lowercase SHA256 digest")

        manager = env.observation_manager
        names = ["base_ang_vel", "projected_gravity", "velocity_commands", "joint_pos_rel",
                 "joint_vel_rel", "last_action", "gait_phase"]
        widths = [45, 45, 45, 180, 180, 180, 30]
        policy_cfg = env.cfg.observations.policy
        if (manager.active_terms["policy"] != names
                or [tuple(d) for d in manager.group_obs_term_dim["policy"]] != [(w,) for w in widths]
                or not manager.group_obs_concatenate["policy"]
                or policy_cfg.history_length != 15 or not policy_cfg.flatten_history_dim):
            raise ValueError("motion reference requires the saved 705D term-grouped 15-frame policy layout")
        if (env.cfg.gait.stand_mode != "command_gate"
                or env.cfg.gait.command_threshold != 0.1
                or not env.cfg.gait.standing_phase_zero):
            raise ValueError("motion reference requires the existing 0.1 command gate and zero standing phase")
        self._phase_start, self._phase_width = sum(widths[:-1]), widths[-1]

        # Verify the bytes even when a second RewardManager reuses the cache.
        data = Path(self._reference_path).read_bytes()
        if hashlib.sha256(data).hexdigest() != self._reference_sha256:
            raise ValueError("motion reference SHA256 mismatch")
        cache = getattr(env, "_motion_reference_cache", None)
        if cache is None:
            cache = env._motion_reference_cache = {}
        key = (self._reference_sha256, str(env.device))
        if key not in cache:
            teacher = torch.jit.load(io.BytesIO(data), map_location=env.device).eval()
            for parameter in teacher.parameters():
                parameter.requires_grad_(False)
            with torch.no_grad():
                output = teacher(torch.zeros(2, 705, device=env.device))
            if output.shape != (2, 12) or not torch.isfinite(output).all() or (output.abs() > 5.0).any():
                raise ValueError("motion reference must map 705 inputs to 12 finite clipped actions")
            cache[key] = teacher
        self._teacher = cache[key]

    @torch.no_grad()
    def __call__(
        self, env: ManagerBasedRLEnv, reference_path: str, reference_sha256: str,
        error_scale: float = 0.05,
    ) -> torch.Tensor:
        if (str(reference_path) != self._reference_path or reference_sha256 != self._reference_sha256
                or error_scale != self._error_scale):
            raise ValueError("motion reference parameters changed after initialization")
        obs = env.obs_buf["policy"]
        action = env.action_manager.action
        if obs.shape != (env.num_envs, 705) or action.shape != (env.num_envs, 12):
            raise ValueError("motion reference actor input/action shape mismatch")
        if not torch.isfinite(action).all() or (action.abs() > 5.0).any():
            raise ValueError("motion reference requires finite post-wrapper clipped actions")
        phase = obs[:, self._phase_start:self._phase_start + self._phase_width].reshape(-1, 15, 2)
        valid_history = ((phase.square().sum(dim=-1) - 1.0).abs() <= 1e-4).all(dim=1)
        moving = env.command_manager.get_command("base_velocity").norm(dim=1) > env.cfg.gait.command_threshold
        eligible = moving & valid_history
        cost = action.new_zeros(env.num_envs)
        if eligible.any():
            actor_input = obs[eligible]
            if not torch.isfinite(actor_input).all():
                raise ValueError("motion reference actor input is not finite")
            reference = self._teacher(actor_input)
            if (reference.shape != action[eligible].shape or not torch.isfinite(reference).all()
                    or (reference.abs() > 5.0).any()):
                raise ValueError("motion reference produced invalid actions")
            mse = (action[eligible] - reference).square().mean(dim=1)
            cost[eligible] = mse / (mse + self._error_scale)
        return cost


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sharpness: float = 4.0,
    no_lat_cmd_y_scale: float = 1.0,
    lat_cmd_threshold: float = 0.1,
) -> torch.Tensor:
    if not math.isfinite(sharpness) or sharpness <= 0.0:
        raise ValueError("lin vel tracking sharpness must be finite and positive")
    if not math.isfinite(no_lat_cmd_y_scale) or no_lat_cmd_y_scale <= 0.0:
        raise ValueError("lin vel tracking no_lat_cmd_y_scale must be finite and positive")
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command("base_velocity")
    err_sq = torch.square(cmd[:, :2] - asset.data.root_lin_vel_b[:, :2])
    if no_lat_cmd_y_scale == 1.0:
        lin_vel_error = torch.sum(err_sq, dim=1)
    else:
        y_scale = torch.where(cmd[:, 1].abs() < lat_cmd_threshold, float(no_lat_cmd_y_scale), 1.0)
        lin_vel_error = err_sq[:, 0] + y_scale * err_sq[:, 1]
    return torch.exp(-sharpness * lin_vel_error)


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    moving_scale: float = 1.0,
    sharpness: float = 4.0,
) -> torch.Tensor:
    """Optionally strengthen body-z rate tracking only through the existing motion gate."""
    if not math.isfinite(moving_scale) or moving_scale <= 0.0:
        raise ValueError("yaw tracking moving_scale must be finite and positive")
    if not math.isfinite(sharpness) or sharpness <= 0.0:
        raise ValueError("yaw tracking sharpness must be finite and positive")
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command("base_velocity")
    ang_vel_error = torch.square(cmd[:, 2] - asset.data.root_ang_vel_b[:, 2])
    reward = torch.exp(-sharpness * ang_vel_error)
    if moving_scale == 1.0:  # Old runs need neither a gait config nor a gait-state read.
        return reward
    return reward * (1.0 + (moving_scale - 1.0) * gait_motion_weight(env))


def is_alive(env: ManagerBasedRLEnv) -> torch.Tensor:
    return (~env.termination_manager.terminated).float()


def lin_vel_z_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.square(asset.data.root_lin_vel_b[:, 2])


def ang_vel_xy_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.root_ang_vel_b[:, :2]), dim=1)


def joint_vel_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_vel[:, asset_cfg.joint_ids]), dim=1)


def joint_acc_l2(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.square(asset.data.joint_acc[:, asset_cfg.joint_ids]), dim=1)


def action_rate_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    diff = torch.clamp(env.action_manager.action - env.action_manager.prev_action, -1.0, 1.0)
    return torch.sum(torch.square(diff), dim=1)


def joint_action_rate_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """按指定关节子集惩罚一阶动作变化率（如专门抑制 .*6 踝横滚高频指令抖动）。"""
    diff = torch.clamp(
        env.action_manager.action[:, asset_cfg.joint_ids]
        - env.action_manager.prev_action[:, asset_cfg.joint_ids],
        -1.0,
        1.0,
    )
    return torch.sum(torch.square(diff), dim=1)


def _action_second_diff(env: ManagerBasedRLEnv) -> torch.Tensor:
    """每策略步至多更新一次 a_{t-2} 缓冲，供全局与分关节二阶平滑奖励安全共享。"""
    act = env.action_manager.action
    prev = env.action_manager.prev_action
    step = int(getattr(env, "common_step_counter", -1))
    if (
        getattr(env, "_action_acc_step", None) != step
        or (not hasattr(env, "_action_acc_buf"))
        or env._action_acc_buf.shape != act.shape
    ):
        if (not hasattr(env, "_prev_prev_action")) or env._prev_prev_action.shape != act.shape:
            env._prev_prev_action = prev.clone()
        else:
            # 新幕首步重置 a_{t-2}，避免跨幕伪加速度尖峰。
            ep_len = getattr(env, "episode_length_buf", None)
            if ep_len is not None:
                fresh = ep_len <= 1
                if fresh.any():
                    env._prev_prev_action[fresh] = prev[fresh]
        env._action_acc_buf = torch.clamp(act - 2.0 * prev + env._prev_prev_action, -2.0, 2.0)
        env._prev_prev_action = prev.clone()
        env._action_acc_step = step
    return env._action_acc_buf


def action_acc_l2(env: ManagerBasedRLEnv) -> torch.Tensor:
    """二阶动作平滑(动作"加速度")= a_t - 2·a_{t-1} + a_{t-2}, 专治高频颤动(方向反复)。
    a_{t-2} 通过 _action_second_diff 每步仅更新一次，避免多处调用时被重复覆写。"""
    return torch.sum(torch.square(_action_second_diff(env)), dim=1)


def joint_action_acc_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """按指定关节子集惩罚二阶动作加速度（专治 .*6 摆动期 10 Hz 往返指令抖动）。"""
    acc = _action_second_diff(env)[:, asset_cfg.joint_ids]
    return torch.sum(torch.square(acc), dim=1)


def joint_pos_limits(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    out_of_limits = -(
            asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 0]
    ).clip(max=0.0)
    out_of_limits += (
            asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.soft_joint_pos_limits[:, asset_cfg.joint_ids, 1]
    ).clip(min=0.0)
    return torch.sum(out_of_limits, dim=1)


def joint_min_pos_l2(
    env: ManagerBasedRLEnv,
    min_angle: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    moving_only: bool = True,
) -> torch.Tensor:
    """单边惩罚低于下限角的关节（如行走时禁止膝关节锁直打到 0.06 rad 奇异区，大于 min_angle 零惩罚）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    shortfall = torch.clamp(float(min_angle) - asset.data.joint_pos[:, asset_cfg.joint_ids], min=0.0)
    cost = torch.sum(torch.square(shortfall), dim=1)
    return cost * gait_motion_weight(env) if moving_only else cost


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    qvel = asset.data.joint_vel[:, asset_cfg.joint_ids]
    qfrc = asset.data.applied_torque[:, asset_cfg.joint_ids]
    return torch.sum(torch.abs(qvel) * torch.abs(qfrc), dim=-1)


def ankle_action(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, moving_only: bool = False,
) -> torch.Tensor:
    """惩罚踝关节的动作量，让踝被动、脚触地时自然贴合（移植自 TienKung）。"""
    cost = torch.sum(torch.abs(env.action_manager.action[:, asset_cfg.joint_ids]), dim=1)
    return cost * gait_motion_weight(env) if moving_only else cost


def ankle_torque(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, moving_only: bool = False,
    torque_threshold: float = 0.0,
) -> torch.Tensor:
    """惩罚踝关节输出力矩，使踝柔顺、不主动扭地面；设 torque_threshold > 0 时仅罚超阈部分。"""
    if not math.isfinite(torque_threshold) or torque_threshold < 0.0:
        raise ValueError("ankle_torque torque_threshold must be finite and non-negative")
    asset: Articulation = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    if torque_threshold > 0.0:
        tau = (tau.abs() - float(torque_threshold)).clamp_min(0.0)
    cost = torch.sum(torch.square(tau), dim=1)
    return cost * gait_motion_weight(env) if moving_only else cost


def base_height_l2(
    env: ManagerBasedRLEnv, target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None, moving_only: bool = False,
) -> torch.Tensor:
    """Keep Isaac's terrain-relative height cost, optionally only while moving."""
    cost = isaac_base_height_l2(env, target_height, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg)
    return cost * gait_motion_weight(env) if moving_only else cost


def joint_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    no_yaw_cmd_only: bool = False,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    cost = torch.sum(torch.abs(angle), dim=1)
    if no_yaw_cmd_only:
        yaw_cmd = env.command_manager.get_command("base_velocity")[:, 2]
        cost = cost * (yaw_cmd.abs() < 0.1).float()
    return cost


def standing_joint_pos_l1(
    env: ManagerBasedRLEnv, command_threshold: float = 0.1, yaw_command_threshold: float | None = None,
    stop_transition_time: float = 0.0, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Only during stopping/standing, return physical joints to the asset default pose."""
    weight = 1.0 - gait_motion_weight(env, command_threshold, stop_transition_time,
                                      yaw_command_threshold=yaw_command_threshold)
    return joint_deviation_l1(env, asset_cfg) * weight


def standing_pose_reward(
    env: ManagerBasedRLEnv, error_scale: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    recovery: bool = False,
) -> torch.Tensor:
    """Reward proximity to the physical default pose while the standing gate is active.

    Mean absolute error keeps ``error_scale`` in radians per selected joint.
    Failure receives no bonus; a time-limit truncation still does. The optional
    recovery path relaxes pose preference during imbalance without changing the
    command or phase gate. Old checkpoints retain the original formula.
    """
    if not math.isfinite(error_scale) or error_scale <= 0.0:
        raise ValueError("standing pose error_scale must be finite and positive")
    asset: Articulation = env.scene[asset_cfg.name]
    error = (
        asset.data.joint_pos[:, asset_cfg.joint_ids]
        - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    ).abs().mean(dim=1)
    standing = gait_motion_weight(env) == 0.0
    enabled = standing & ~env.termination_manager.terminated
    reward = (1.0 / (1.0 + error / error_scale)) * enabled
    if recovery and _push_recovery_enabled(env):
        reward *= recovery_stability(env, asset_cfg)["quiet"]
    return reward


def _push_recovery_enabled(env: ManagerBasedRLEnv) -> bool:
    """Old saved configurations opt out without requiring new state or fields."""
    return getattr(getattr(env.cfg, "push_recovery", None), "enabled", False)


def recovery_stability(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    """Training-only balance measurements; never advance clocks or alter commands.

    Whole-body COM velocity uses current masses, including reset randomization.
    The minimum of smooth quietness factors releases pose preferences when any
    one of translation, tilt, or angular motion indicates imbalance. This is a
    reward shaping signal, not a proof that the support region is recoverable.
    """
    cfg = getattr(env.cfg, "push_recovery", None)
    if cfg is None:
        raise ValueError("push recovery stability requires push_recovery configuration")
    bounds = []
    scales = []
    for name in ("speed", "tilt", "ang_vel"):
        quiet, release = float(getattr(cfg, "quiet_" + name)), float(getattr(cfg, "release_" + name))
        scale = float(getattr(cfg, "balance_" + name + "_scale"))
        if (not all(math.isfinite(x) for x in (quiet, release, scale))
                or quiet < 0.0 or release <= quiet or scale <= 0.0):
            raise ValueError("push recovery requires finite 0 <= quiet < release and positive balance scales")
        if name == "tilt" and release > math.pi:
            raise ValueError("push recovery tilt thresholds must not exceed pi radians")
        bounds.append((quiet, release))
        scales.append(scale)

    step = getattr(env, "common_step_counter", None)
    if step is not None:
        cached = getattr(env, "_recovery_stability_cache", None)
        if cached is not None and cached[0] == (step, asset_cfg.name):
            return cached[1]

    asset: Articulation = env.scene[asset_cfg.name]
    body_velocity = asset.data.body_com_lin_vel_w
    # When base mass DR is startup-only, body masses never change across steps; cache on GPU
    # to avoid 5x/step CPU<->GPU PhysX view queries. Reset-mode mass DR still queries fresh masses.
    mass_term = getattr(getattr(getattr(env, "cfg", None), "events", None), "add_base_mass", None)
    static_masses = (step is not None) and (mass_term is None or getattr(mass_term, "mode", None) == "startup")
    masses = getattr(env, "_recovery_cached_masses", None) if static_masses else None
    if masses is None or masses.shape != body_velocity.shape[:2] or masses.device != body_velocity.device:
        masses = asset.root_physx_view.get_masses().to(device=body_velocity.device, dtype=body_velocity.dtype)
        if masses.shape != body_velocity.shape[:2]:
            raise ValueError("push recovery requires one current mass per articulated body and environment")
        if static_masses:
            env._recovery_cached_masses = masses
    com_velocity = (masses.unsqueeze(-1) * body_velocity).sum(dim=1) / masses.sum(dim=1, keepdim=True)
    gravity = asset.data.projected_gravity_b
    metrics = (
        com_velocity[:, :2].norm(dim=1),
        torch.atan2(gravity[:, :2].norm(dim=1), -gravity[:, 2]),
        asset.data.root_ang_vel_b[:, :2].norm(dim=1),
    )
    quiet_factors = []
    for value, (quiet, release) in zip(metrics, bounds):
        t = ((value - quiet) / (release - quiet)).clamp(0.0, 1.0)
        quiet_factors.append(1.0 - t.square() * (3.0 - 2.0 * t))
    balance_error = sum((value / scale).square() for value, scale in zip(metrics, scales))
    result = {
        "quiet": torch.stack(quiet_factors, dim=1).amin(dim=1),
        "balance": 1.0 / (1.0 + balance_error),
        "speed": metrics[0], "tilt": metrics[1], "ang_vel": metrics[2],
    }
    if step is not None:
        env._recovery_stability_cache = ((step, asset_cfg.name), result)
    return result


def standing_balance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Reward settled zero-command balance, independent of the recovery step pose."""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    standing = gait_motion_weight(env) == 0.0
    enabled = standing & ~env.termination_manager.terminated
    balance = recovery_stability(env, asset_cfg)["balance"]
    return torch.where(enabled, balance, 0.0)


def standing_joint_vel_l2(
    env: ManagerBasedRLEnv, command_threshold: float, yaw_command_threshold: float,
    stop_transition_time: float, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    weight = 1.0 - gait_motion_weight(env, command_threshold, stop_transition_time,
                                      yaw_command_threshold=yaw_command_threshold)
    return joint_vel_l2(env, asset_cfg) * weight


def standing_feet_contact(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, command_threshold: float,
    yaw_command_threshold: float, stop_transition_time: float,
) -> torch.Tensor:
    """Both feet must have measured upward contact force; phase alone is insufficient."""
    force_z = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    weight = 1.0 - gait_motion_weight(env, command_threshold, stop_transition_time,
                                      yaw_command_threshold=yaw_command_threshold)
    return (force_z > 1.0).all(dim=1).float() * weight


def feet_x_distance(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg, recovery: bool = False,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    leftfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :] - asset.data.root_link_pos_w[:, :]
    rightfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :] - asset.data.root_link_pos_w[:, :]
    leftfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), leftfoot)
    rightfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), rightfoot)
    x_distance_b = torch.abs(leftfoot_b[:, 0] - rightfoot_b[:, 0])
    x_vel_flag = torch.abs(env.command_manager.get_command("base_velocity")[:, 0]) < 0.1
    cost = x_distance_b * x_vel_flag
    if recovery and _push_recovery_enabled(env):
        quiet = recovery_stability(env, asset_cfg)["quiet"]
        standing = gait_motion_weight(env) == 0.0
        cost *= torch.where(standing, 0.1 + 0.9 * quiet, 1.0)
    return cost


def feet_y_distance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    threshold: float = 0.36,
    recovery: bool = False,
    narrow_scale: float = 1.0,
    quad_scale: float = 0.0,
    sensor_cfg: SceneEntityCfg | None = None,
    double_support_scale: float = 1.0,
    contact_force_threshold: float = 5.0,
) -> torch.Tensor:
    """Prefer nominal width; recovery permits widening, not narrowing or crossing.

    Recovery and shaped spacing require the configured body order [right foot, left foot].
    Its signed-gap envelope preserves the original narrow-stance cost and avoids
    treating crossed feet as a harmless positive separation. Legacy configurations
    (narrow_scale=1, quad_scale=0, sensor_cfg=None) keep their exact original expression.
    """
    asset = env.scene[asset_cfg.name]
    leftfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :] - asset.data.root_link_pos_w[:, :]
    rightfoot = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :] - asset.data.root_link_pos_w[:, :]
    leftfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), leftfoot)
    rightfoot_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), rightfoot)
    y_vel_flag = torch.abs(env.command_manager.get_command("base_velocity")[:, 1]) < 0.1
    # Existing variable names predate the actual configured [R, L] order:
    # body_ids[1] is left foot (+y), body_ids[0] is right foot (-y).
    signed_gap = rightfoot_b[:, 1] - leftfoot_b[:, 1]
    use_shaped = (narrow_scale != 1.0) or (quad_scale != 0.0)
    if use_shaped:
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("shaped foot spacing requires a finite positive nominal width")
        if not math.isfinite(narrow_scale) or narrow_scale <= 0.0:
            raise ValueError("feet_y_distance narrow_scale must be finite and positive")
        if not math.isfinite(quad_scale) or quad_scale < 0.0:
            raise ValueError("feet_y_distance quad_scale must be finite and non-negative")
        narrow = (threshold - signed_gap).clamp_min(0.0)
        wide = (signed_gap - threshold).clamp_min(0.0)
        narrow_cost = narrow_scale * (narrow + quad_scale * narrow.square())
        wide_cost = wide + quad_scale * wide.square()
        y_distance_b = narrow_cost + wide_cost
    else:
        y_distance_b = torch.abs(torch.abs(leftfoot_b[:, 1] - rightfoot_b[:, 1]) - threshold)
    cost = y_distance_b * y_vel_flag
    if recovery and _push_recovery_enabled(env):
        if not math.isfinite(threshold) or threshold <= 0.0:
            raise ValueError("recovery foot spacing requires a finite positive nominal width")
        quiet = recovery_stability(env, asset_cfg)["quiet"]
        standing = gait_motion_weight(env) == 0.0
        if use_shaped:
            relaxed = ((0.1 + 0.9 * quiet) * wide_cost + narrow_cost) * y_vel_flag
        else:
            narrow_or_crossed = (threshold - signed_gap).clamp_min(0.0)
            relaxed = torch.maximum((0.1 + 0.9 * quiet) * y_distance_b, narrow_or_crossed) * y_vel_flag
        cost = torch.where(standing, relaxed, cost)
    if sensor_cfg is not None and double_support_scale != 1.0:
        if not math.isfinite(double_support_scale) or double_support_scale <= 0.0:
            raise ValueError("feet_y_distance double_support_scale must be finite and positive")
        sensor = env.scene.sensors[sensor_cfg.name]
        fz = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
        both_contact = (fz > contact_force_threshold).all(dim=1)
        cost = cost * torch.where(both_contact, float(double_support_scale), 1.0)
    return cost


def flat_orientation_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    standing_scale: float = 1.0, moving_pitch_scale: float = 1.0,
) -> torch.Tensor:
    """Scale standing tilt and moving pitch through the existing motion gate."""
    if not math.isfinite(standing_scale) or standing_scale <= 0.0:
        raise ValueError("standing orientation scale must be finite and positive")
    if not math.isfinite(moving_pitch_scale) or moving_pitch_scale <= 0.0:
        raise ValueError("moving pitch scale must be finite and positive")
    asset: RigidObject = env.scene[asset_cfg.name]
    cost = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    if standing_scale == 1.0 and moving_pitch_scale == 1.0:
        return cost
    motion = gait_motion_weight(env)
    cost = cost * (1.0 + (standing_scale - 1.0) * (1.0 - motion))
    if moving_pitch_scale == 1.0:  # Preserve the old standing-only formula exactly.
        return cost
    pitch_cost = torch.square(asset.data.projected_gravity_b[:, 0])
    return cost + (moving_pitch_scale - 1.0) * pitch_cost * motion


def _get_leg_phases(env: ManagerBasedRLEnv):
    cycle_phase = get_phase(env)
    off_tensor = torch.tensor(env.cfg.gait.feet_offset, device=env.device).unsqueeze(0)
    leg_phases = (cycle_phase + off_tensor) % 1.0
    return leg_phases


def feet_gait(
    env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, moving_only: bool = False, command_threshold: float = 0.1,
    stop_transition_time: float = 0.0, yaw_command_threshold: float | None = None,
) -> torch.Tensor:
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    leg_phases = _get_leg_phases(env)
    should_be_stance = leg_phases < env.cfg.gait.stance_ratio
    match = (should_be_stance == is_contact)
    reward = torch.mean(torch.where(match, 1.0, -0.5), dim=1)
    if moving_only:  # 速度开关: 零速命令时不奖励踏步(用于静止站立任务)
        reward = reward * gait_motion_weight(env, command_threshold, stop_transition_time,
                                            yaw_command_threshold=yaw_command_threshold)
    return reward


def feet_slide(env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.1,
    moving_only: bool = False,
    sensor_cfg: SceneEntityCfg | None = None,
    command_threshold: float = 0.1,
    foot_height_offset: float = 0.0135,
    stop_transition_time: float = 0.0,
    yaw_command_threshold: float | None = None,
    sigma_sq: float = 0.005,
    swing_only: bool = False,
    use_sole_min_z: bool = False,
    sole_points_xy: tuple[tuple[float, float], ...] = (
        (-0.040, 0.0),
        (0.154, 0.0),
        (0.055, 0.039),
        (0.055, -0.039),
    ),
) -> torch.Tensor:
    """Reward swing clearance using foot origin or true lowest sole point (heel/toe/edges)."""
    asset = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    if use_sole_min_z:
        # 计算脚底前后左右 4 个边界点在世界系下的最低 z，直接堵死“抬脚踝+脚尖下垂擦地”偷懒。
        foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]  # (N, F, 4)
        pts_key = tuple((float(x), float(y)) for x, y in sole_points_xy)
        cache_key = (pts_key, float(foot_height_offset), str(feet_pos.device), feet_pos.dtype)
        cache = getattr(env, "_sole_pts_cache", None)
        if cache is None:
            cache = env._sole_pts_cache = {}
        local_pts = cache.get(cache_key)
        if local_pts is None:
            local_pts = torch.tensor(
                [(x, y, -float(foot_height_offset)) for x, y in sole_points_xy],
                device=feet_pos.device,
                dtype=feet_pos.dtype,
            )  # (P, 3)
            cache[cache_key] = local_pts
        n_envs, n_feet = feet_pos.shape[0], feet_pos.shape[1]
        n_pts = local_pts.shape[0]
        q_exp = foot_quat.unsqueeze(2).expand(n_envs, n_feet, n_pts, 4)
        p_exp = local_pts.view(1, 1, n_pts, 3).expand(n_envs, n_feet, n_pts, 3)
        world_offsets = quat_apply(q_exp, p_exp)  # (N, F, P, 3)
        feet_pos_z = (feet_pos[:, :, 2:3] + world_offsets[:, :, :, 2]).amin(dim=-1)  # (N, F)
    else:
        feet_pos_z = feet_pos[:, :, 2] - foot_height_offset
    if sensor_cfg is not None:
        # 地形相对化: 每只脚取 height_scanner 中水平距离最近的命中点作为脚下地面高度(rough 用)
        ray_hits = env.scene.sensors[sensor_cfg.name].data.ray_hits_w  # (N, R, 3), 未命中为 inf
        dist = torch.cdist(feet_pos[:, :, :2], ray_hits[:, :, :2])  # (N, feet, R), inf 命中点不会被选中
        ground_z = torch.gather(ray_hits[:, :, 2], 1, dist.argmin(dim=-1))
        feet_pos_z = feet_pos_z - torch.nan_to_num(ground_z, nan=0.0, posinf=0.0, neginf=0.0)
    leg_phases = _get_leg_phases(env)
    swing_duration = 1.0 - env.cfg.gait.stance_ratio
    in_swing = leg_phases > env.cfg.gait.stance_ratio
    swing_progress = torch.zeros_like(leg_phases)
    swing_progress[in_swing] = (leg_phases[in_swing] - env.cfg.gait.stance_ratio) / swing_duration
    if swing_only:
        # 仅在摆动相按 sin(π·s) 目标抬脚弧线计分（无支撑相白给 1.0），堵死平地擦地白嫖。
        desired_z = target_height * torch.sin(swing_progress * torch.pi)
        shortfall = torch.clamp(desired_z - feet_pos_z, min=0.0)
        reward = (torch.exp(-(shortfall ** 2) / sigma_sq) * in_swing.float()).sum(dim=1)
    else:
        weight = torch.sin(swing_progress * torch.pi) ** 2
        shortfall = torch.clamp(target_height - feet_pos_z, min=0.0)
        error = weight * shortfall ** 2
        reward = torch.exp(-error / sigma_sq).mean(dim=1)
    if moving_only:  # 速度开关: 零速命令时不奖励抬脚(用于静止站立任务)
        reward = reward * gait_motion_weight(env, command_threshold, stop_transition_time,
                                            yaw_command_threshold=yaw_command_threshold)
    return reward


def contact_forces(env: ManagerBasedRLEnv, threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    net_contact_forces = contact_sensor.data.net_forces_w_history
    violation = torch.max(torch.norm(net_contact_forces[:, :, sensor_cfg.body_ids], dim=-1), dim=1)[0] - threshold
    return torch.sum(violation.clip(min=0.0), dim=1)


def feet_flat(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    pitch_scale: float = 0.1,
    sensor_cfg: SceneEntityCfg | None = None,
    contact_pitch_scale: float | None = None,
    contact_force_threshold: float = 5.0,
) -> torch.Tensor:
    """罚脚底板偏离水平：把重力方向转到脚坐标系，其水平分量即 sin(倾角)。

    pitch_scale 单独缩放摆动/通用俯仰项；若提供 sensor_cfg 与 contact_pitch_scale，
    则在脚底触地承重时施加更强的俯仰水平约束，避免脚跟先着地翘脚尖导致绕后跟打滑。
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    gravity_dir_w = torch.tensor([0.0, 0.0, -1.0], device=env.device)
    gravity_dir_w = gravity_dir_w.repeat(env.num_envs, 2, 1)
    gravity_b = quat_apply_inverse(foot_quat, gravity_dir_w)
    roll_error = torch.square(gravity_b[:, :, 1])
    pitch_error = torch.square(gravity_b[:, :, 0])
    if sensor_cfg is not None and contact_pitch_scale is not None:
        if not math.isfinite(contact_pitch_scale) or contact_pitch_scale < 0.0:
            raise ValueError("feet_flat contact_pitch_scale must be finite and non-negative")
        sensor = env.scene.sensors[sensor_cfg.name]
        in_contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > contact_force_threshold
        p_scale = torch.where(in_contact, float(contact_pitch_scale), float(pitch_scale))
        return torch.sum(roll_error + p_scale * pitch_error, dim=1)
    return torch.sum(roll_error + pitch_scale * pitch_error, dim=1)


def feet_stumble(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces_z = torch.abs(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2])
    forces_xy = torch.linalg.norm(contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :2], dim=2)
    reward = torch.any(forces_xy > 4 * forces_z, dim=1).float()
    return reward


def base_yaw_no_command_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_rate: float | None = None,
) -> torch.Tensor:
    """Penalize body-z angular speed squared when abs(yaw command) < 0.1 rad/s.

    Angular speed is in rad/s. Translation commands do not disable this cost;
    yaw commands at or above the magnitude threshold do. This does not constrain absolute heading.
    Optional max_rate caps outlier tumbling spikes without softening normal walking gradients.
    """
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("base_velocity")
    wz = asset.data.root_ang_vel_b[:, 2]
    if max_rate is not None:
        if not math.isfinite(max_rate) or max_rate <= 0.0:
            raise ValueError("base_yaw max_rate must be finite and positive")
        wz = wz.clamp(-float(max_rate), float(max_rate))
    return wz.square() * (command[:, 2].abs() < 0.1)


def feet_contact_yaw_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    sensor_cfg: SceneEntityCfg,
    min_force: float = 5.0,
    full_force: float = 20.0,
    no_yaw_cmd_scale: float = 1.0,
    yaw_cmd_threshold: float = 0.1,
    max_rate: float | None = None,
) -> torch.Tensor:
    """Penalize foot spin about the resultant contact normal, gated by vertical load.

    Forces are in N and angular velocities in rad/s. Asset and sensor selectors
    must resolve to the same foot order. Unloaded swing feet are unconstrained.
    Isaac's net_forces_w contains normal forces only, excluding friction forces.
    """
    if not 0.0 <= min_force < full_force:
        raise ValueError("feet contact yaw requires 0 <= min_force < full_force")
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    normal_force = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    vertical_force = normal_force[..., 2]
    contact_weight = ((vertical_force - min_force) / (full_force - min_force)).clamp(0.0, 1.0)
    # shortcut: non-coplanar contacts use a resultant normal; resolve per-contact normals if needed.
    normal = normal_force / torch.linalg.vector_norm(normal_force, dim=-1, keepdim=True).clamp_min(1e-6)
    yaw_rate = (asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :] * normal).sum(dim=-1)
    if max_rate is not None:
        if not math.isfinite(max_rate) or max_rate <= 0.0:
            raise ValueError("feet_contact_yaw max_rate must be finite and positive")
        yaw_rate = yaw_rate.clamp(-float(max_rate), float(max_rate))
    cost = (contact_weight * yaw_rate.square()).sum(dim=1)
    if no_yaw_cmd_scale != 1.0:
        if not math.isfinite(no_yaw_cmd_scale) or no_yaw_cmd_scale <= 0.0:
            raise ValueError("feet_contact_yaw no_yaw_cmd_scale must be finite and positive")
        yaw_cmd = env.command_manager.get_command("base_velocity")[:, 2]
        scale = torch.where(yaw_cmd.abs() < yaw_cmd_threshold, float(no_yaw_cmd_scale), 1.0)
        cost = cost * scale
    return cost

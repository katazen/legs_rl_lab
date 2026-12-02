from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

from .gait import gait_motion_weight, get_phase, t4_gait_state


def joint_pos_rel_biased(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """joint_pos - default_joint_pos, 外加每环境恒定的"标0偏置"(模拟编码器零位标定误差)。

    偏置由 events.randomize_joint_zero_bias 在 reset 时写入 env._joint_zero_bias。
    策略读 q_phys + b - default_joint_pos；critic 用无偏的 mdp.joint_pos_rel。
    rough 同时用 ZeroBiasJointPositionAction 换算目标；是否减少实机漂移需重新训练验证。
    """
    asset = env.scene[asset_cfg.name]
    rel = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    bias = getattr(env, "_joint_zero_bias", None)
    if bias is not None:
        rel = rel + bias[:, asset_cfg.joint_ids]
    return rel


def joint_vel_rel_filtered(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """经物理子步一阶低通滤波后的关节相对速度（对齐实机固件 ~16 ms 速度回传滤波）。

    滤波状态 env._joint_vel_lpf 在 FlatBodyEnv 每个物理子步更新、reset 时由 events.randomize_joint_vel_lpf 重置；
    critic 仍使用无滤波真值 isaac_mdp.joint_vel_rel。
    """
    asset = env.scene[asset_cfg.name]
    vel = getattr(env, "_joint_vel_lpf", None)
    if vel is None:
        vel = asset.data.joint_vel
    return vel[:, asset_cfg.joint_ids] - asset.data.default_joint_vel[:, asset_cfg.joint_ids]


def gait_phase_obs(
    env: ManagerBasedRLEnv, gate_by_cmd: bool = False, command_threshold: float = 0.1,
    stop_transition_time: float = 0.0, yaw_command_threshold: float | None = None,
    stand_mode: str | None = None, stop_wait_time: float = 1.0, stop_phase_tolerance: float = 0.05,
    standing_phase_zero: bool = False,
    expose_rec_gait_phase: bool = False,
) -> torch.Tensor:
    if not isinstance(standing_phase_zero, bool):
        raise ValueError("standing_phase_zero must be a bool")
    if standing_phase_zero and stand_mode not in ("t4_wait", "command_gate"):
        raise ValueError("standing_phase_zero requires stand_mode=t4_wait or command_gate")
    if stand_mode is not None:
        if stand_mode not in ("t4_wait", "command_gate") or not gate_by_cmd:
            raise ValueError("stand_mode must be t4_wait or command_gate with gate_by_cmd enabled")
        expected = dict(stand_mode=stand_mode, command_threshold=command_threshold)
        if stand_mode == "t4_wait":
            expected.update(stop_wait_time=stop_wait_time, stop_phase_tolerance=stop_phase_tolerance)
        if any(getattr(env.cfg.gait, name, None) != value for name, value in expected.items()):
            raise ValueError("Command phase observation metadata must match env.cfg.gait")
        if getattr(env.cfg.gait, "standing_phase_zero", False) != standing_phase_zero:
            raise ValueError("standing_phase_zero metadata must match env.cfg.gait")
        if yaw_command_threshold is not None or stop_transition_time != 0.0:
            raise ValueError("Command phase gating cannot also use legacy yaw/fade parameters")
        state = t4_gait_state(env, update_state=True)
        # 在计算本步末端观测（供下一步动作使用）前同步推进一次闭环补步状态机，保证 Teacher/Student 与奖励严格同相
        if hasattr(env, "_advance_recovery_gait_clock_once"):
            env._advance_recovery_gait_clock_once()
        angle = state["phase"] * (2 * torch.pi)
        phase_obs = torch.stack((angle.sin(), angle.cos()), dim=1).to(dtype=torch.float32)
        if standing_phase_zero:
            phase_obs = torch.where(state["standing"].unsqueeze(1), 0.0, phase_obs)
        # 仅 Stage 1 特权教师开启：零速受推激活闭环补步钟时暴露与 V2 行走相位同构的 [sin, cos]；
        # Stage 2 学生与最终路线 A 部署版恒为 expose_rec_gait_phase=False（零速严格输出 [0, 0]）。
        if expose_rec_gait_phase and hasattr(env, "_rec_gait_active"):
            rec_mask = state["standing"] & env._rec_gait_active
            if rec_mask.any():
                step_dur = float(getattr(getattr(env.cfg, "push_recovery", None), "rec_gait_step_dur_s", 0.25))
                step_frac = (env._rec_step_timer / max(1e-4, step_dur)).clamp(0.0, 0.999)
                # 对齐 V2 feet_offset=[0.0, 0.5], stance_ratio=0.55：
                # swing_leg==0(右摆) -> [0.50, 1.00)，swing_leg==1(左摆) -> [0.00, 0.50)
                phi_rec = torch.where(env._rec_swing_leg == 0, 0.50 + 0.50 * step_frac, 0.50 * step_frac)
                rec_angle = phi_rec * (2.0 * torch.pi)
                rec_obs = torch.stack((rec_angle.sin(), rec_angle.cos()), dim=1).to(dtype=torch.float32)
                phase_obs = torch.where(rec_mask.unsqueeze(1), rec_obs, phase_obs)
        return phase_obs
    phase_linear = get_phase(env)
    phase_obs = torch.zeros(env.num_envs, 2, device=env.device)
    phase_obs[:, 0] = torch.sin(phase_linear.squeeze(1) * 2 * torch.pi)
    phase_obs[:, 1] = torch.cos(phase_linear.squeeze(1) * 2 * torch.pi)
    if gate_by_cmd:
        weight = gait_motion_weight(
            env, command_threshold, stop_transition_time, yaw_command_threshold, update_state=True,
        )
        phase_obs = phase_obs * weight.unsqueeze(1)
    return phase_obs


def ext_force_obs(
    env: ManagerBasedRLEnv,
    delayed: bool = False,
    accel_scale: float = 0.2,
    height_scale: float = 5.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """特权外力矢量观测（5D：[ax_b, ay_b, az_b, h_app, is_push]），仅用于 Critic（无延迟）与 Stage 1 教师（20ms 因果延迟）。

    - 外力在机身坐标系下的比加速度 (F / m) * accel_scale，直接表征外力方向与大小；
    - h_app * height_scale 表征施力点相对骨盆高度；
    - is_push ∈ {0, 1} 区分“正在受力（顺势消力）”与“已撤力（2-3 步干脆刹停）”；
    - Stage 2 蒸馏为纯路线 A 705D 学生时完全裁去，实机部署零改动。
    """
    out = torch.zeros(env.num_envs, 5, dtype=torch.float32, device=env.device)
    ctrl = getattr(env, "_standing_push", None)
    if ctrl is None:
        return out
    force_w = ctrl.prev_force[:, 0, :] if delayed else ctrl.force[:, 0, :]
    height = ctrl.prev_height if delayed else ctrl.applied_height
    active = ctrl.prev_active if delayed else ctrl.is_push_active
    if not active.any():
        return out
    asset = env.scene[asset_cfg.name]
    masses = ctrl._cached_total_mass
    if masses is None:
        masses = ctrl._total_mass(torch.arange(env.num_envs, device=env.device))
    f_b = quat_apply_inverse(asset.data.root_link_quat_w, force_w)
    acc_b = f_b / masses.clamp_min(1.0).unsqueeze(-1)
    act_f = active.float()
    out[:, :3] = (acc_b * float(accel_scale)).clamp(-3.0, 3.0) * act_f.unsqueeze(-1)
    out[:, 3] = (height * float(height_scale)).clamp(0.0, 2.0) * act_f
    out[:, 4] = act_f
    return out

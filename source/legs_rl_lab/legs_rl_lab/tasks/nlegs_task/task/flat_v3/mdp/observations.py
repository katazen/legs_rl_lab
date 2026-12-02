from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg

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
        angle = state["phase"] * (2 * torch.pi)
        phase_obs = torch.stack((angle.sin(), angle.cos()), dim=1).to(dtype=torch.float32)
        if standing_phase_zero:
            phase_obs = torch.where(state["standing"].unsqueeze(1), 0.0, phase_obs)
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

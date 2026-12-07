from __future__ import annotations

import torch
import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def command_is_moving(
    env: ManagerBasedRLEnv, command_threshold: float = 0.1,
    yaw_command_threshold: float | None = None,
) -> torch.Tensor:
    """按完整速度命令判断；原地转向也属于运动，不按实际速度切换。"""
    command = env.command_manager.get_command("base_velocity")
    if yaw_command_threshold is None:
        return torch.norm(command, dim=1) >= command_threshold
    return (torch.norm(command[:, :2], dim=1) >= command_threshold) | (
        command[:, 2].abs() >= yaw_command_threshold
    )


def t4_gait_state(env: ManagerBasedRLEnv, *, update_state: bool = False) -> dict[str, torch.Tensor]:
    """Preview this control step; observations alone commit the per-environment clock.

    ``command_gate`` stops and resets the phase as soon as the command is low.
    Legacy ``t4_wait`` checkpoints retain their wait and phase-window behavior.
    """
    cfg = env.cfg.gait
    period, threshold = float(cfg.period), float(cfg.command_threshold)
    mode = getattr(cfg, "stand_mode", "t4_wait")
    if (mode not in ("t4_wait", "command_gate")
            or not all(math.isfinite(v) for v in (period, threshold, env.step_dt))
            or period <= 0 or env.step_dt <= 0 or threshold < 0):
        raise ValueError("Command gait requires a supported mode, positive period/dt and non-negative threshold")
    if mode == "t4_wait":
        wait, tolerance = float(cfg.stop_wait_time), float(cfg.stop_phase_tolerance)
        if not math.isfinite(wait) or not math.isfinite(tolerance) or wait < 0 or not 0 < tolerance <= 0.05:
            raise ValueError("T4 gait requires non-negative wait and 0<tolerance<=0.05")
    steps = env.episode_length_buf
    step_f64 = steps.to(dtype=torch.float64)
    moving = env.command_manager.get_command("base_velocity").norm(dim=1) > threshold
    inf = torch.full_like(step_f64, float("inf"))
    previous = getattr(env, "_t4_gait_state", None)
    if previous is None:
        phase = torch.zeros_like(step_f64)
        standing = ~moving
        low_since_step = torch.where(moving, inf, step_f64)
    else:
        reset = (steps < previous["previous_steps"]) | (steps == 0)
        delta = (steps - previous["previous_steps"]).clamp_min(0).to(dtype=torch.float64)
        # A newly moving command cannot advance a clock that was frozen last step.
        advance = torch.where(previous["standing"], torch.zeros_like(delta), delta)
        phase = (previous["phase"] + advance * (env.step_dt / period)) % 1.0
        low_since_step = torch.where(
            moving, inf,
            torch.where(torch.isinf(previous["low_since_step"]), step_f64, previous["low_since_step"]),
        )
        if mode == "command_gate":
            standing = ~moving
            phase = torch.where(standing, 0.0, phase)
        else:
            waited = (step_f64 - low_since_step) * env.step_dt >= wait
            near_zero = phase < tolerance
            near_half = (phase - 0.5).abs() < tolerance
            lock = ~moving & ~previous["standing"] & waited & (near_zero | near_half)
            phase = torch.where(lock, torch.where(near_zero, 0.0, 0.5), phase)
            standing = (~moving & previous["standing"]) | lock
        phase = torch.where(reset, 0.0, phase)
        standing = torch.where(reset, ~moving, standing)
        low_since_step = torch.where(reset, torch.where(moving, inf, step_f64), low_since_step)
    state = {"phase": phase, "previous_steps": steps.clone(), "standing": standing,
             "low_since_step": low_since_step, "low_since": low_since_step * env.step_dt}
    if update_state:
        env._t4_gait_state = state
    return state


def gait_motion_weight(
    env: ManagerBasedRLEnv, command_threshold: float = 0.1, stop_transition_time: float = 0.0,
    yaw_command_threshold: float | None = None, *, update_state: bool = False,
) -> torch.Tensor:
    """Gate walking objectives according to the saved mode; never override actions.

    Only observations record movement: Isaac evaluates rewards with the old
    command before resampling the next observation's command. Reward reads must
    not extend that observation's stop transition by one control step.
    """
    if getattr(env.cfg.gait, "stand_mode", None) in ("t4_wait", "command_gate"):
        return (~t4_gait_state(env, update_state=update_state)["standing"]).float()
    if not math.isfinite(stop_transition_time) or stop_transition_time < 0.0:
        raise ValueError("stop_transition_time must be finite and non-negative")
    moving = command_is_moving(env, command_threshold, yaw_command_threshold)
    if stop_transition_time == 0.0:
        return moving.float()
    steps = env.episode_length_buf
    now = steps.float() * env.step_dt
    state = getattr(env, "_gait_motion_state", None)
    if state is None:
        last_motion = torch.full_like(now, -float("inf"))
    else:
        previous_steps, last_motion = state
        # Zero catches same-length reset episodes, not only backwards clocks.
        reset = (steps < previous_steps) | (steps == 0)
        last_motion = torch.where(reset, -float("inf"), last_motion)
    if update_state:
        # shortcut: recorder observations before command resampling need a separate timing audit.
        last_motion = torch.where(moving, now, last_motion)
        env._gait_motion_state = (steps.clone(), last_motion)
    fading = (1.0 - (now - last_motion) / stop_transition_time).clamp(0.0, 1.0)
    return torch.where(moving, 1.0, fading)


def get_phase(env: ManagerBasedRLEnv) -> torch.Tensor:
    """当前步态相位 in [0, 1)，形状 (num_envs, 1)。

    命令门控模式使用可重置的每环境时钟，旧版无门控模式使用 episode 时间。
    参数来自 env.cfg.gait（GaitCfg），会被 dump 到 env.yaml、可复现。
    """
    if getattr(env.cfg.gait, "stand_mode", None) in ("t4_wait", "command_gate"):
        return t4_gait_state(env)["phase"].to(dtype=torch.float32).unsqueeze(1)
    current_time = env.episode_length_buf * env.step_dt
    phase = (current_time / env.cfg.gait.period) % 1.0
    return phase.unsqueeze(1)

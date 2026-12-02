from __future__ import annotations

from dataclasses import MISSING
import math

import torch

from isaaclab.envs.mdp import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.utils import configclass


class UniformLevelVelocityCommand(UniformVelocityCommand):
    """Keep Isaac sampling, add optional pure single-axis command modes, and expose one effective command."""

    def _sample_outside_deadband(self, count: int, lo: float, hi: float, deadband: float) -> torch.Tensor:
        """Sample in [lo, -deadband] U [deadband, hi]; when both sides exist, split 50/50 for balanced BWD/FWD."""
        neg_hi = min(hi, -deadband)
        pos_lo = max(lo, deadband)
        neg_len = max(0.0, neg_hi - lo)
        pos_len = max(0.0, hi - pos_lo)
        if neg_len > 1e-6 and pos_len > 1e-6:
            choose_neg = torch.rand(count, device=self.device) < 0.5
            neg_val = torch.empty(count, device=self.device).uniform_(lo, neg_hi)
            pos_val = torch.empty(count, device=self.device).uniform_(pos_lo, hi)
            return torch.where(choose_neg, neg_val, pos_val)
        if neg_len > 1e-6:
            return torch.empty(count, device=self.device).uniform_(lo, neg_hi)
        if pos_len > 1e-6:
            return torch.empty(count, device=self.device).uniform_(pos_lo, hi)
        return torch.empty(count, device=self.device).uniform_(lo, hi)

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        pure_x = float(getattr(self.cfg, "pure_x_ratio", 0.0))
        pure_y = float(getattr(self.cfg, "pure_y_ratio", 0.0))
        pure_yaw = float(getattr(self.cfg, "pure_yaw_ratio", 0.0))
        if pure_x + pure_y + pure_yaw > 0.0 and len(env_ids) > 0:
            moving_frac = max(1e-6, 1.0 - float(self.cfg.rel_standing_envs))
            if pure_x + pure_y + pure_yaw > moving_frac + 1e-6:
                raise ValueError(
                    f"pure_x_ratio + pure_y_ratio + pure_yaw_ratio ({pure_x + pure_y + pure_yaw}) "
                    f"must not exceed 1 - rel_standing_envs ({moving_frac})"
                )
            moving_mask = ~self.is_standing_env[env_ids]
            moving_ids = env_ids[moving_mask]
            if len(moving_ids) > 0:
                p_x = pure_x / moving_frac
                p_y = pure_y / moving_frac
                p_z = pure_yaw / moving_frac
                u = torch.rand(len(moving_ids), device=self.device)
                thr = float(self.cfg.command_threshold or 0.1) + 0.02
                m_x = u < p_x
                m_y = (u >= p_x) & (u < p_x + p_y)
                m_z = (u >= p_x + p_y) & (u < p_x + p_y + p_z)
                if m_x.any():
                    ids = moving_ids[m_x]
                    self.vel_command_b[ids, 0] = self._sample_outside_deadband(
                        len(ids), self.cfg.ranges.lin_vel_x[0], self.cfg.ranges.lin_vel_x[1], thr
                    )
                    self.vel_command_b[ids, 1] = 0.0
                    self.vel_command_b[ids, 2] = 0.0
                if m_y.any():
                    ids = moving_ids[m_y]
                    self.vel_command_b[ids, 0] = 0.0
                    self.vel_command_b[ids, 1] = self._sample_outside_deadband(
                        len(ids), self.cfg.ranges.lin_vel_y[0], self.cfg.ranges.lin_vel_y[1], thr
                    )
                    self.vel_command_b[ids, 2] = 0.0
                if m_z.any():
                    ids = moving_ids[m_z]
                    self.vel_command_b[ids, 0] = 0.0
                    self.vel_command_b[ids, 1] = 0.0
                    self.vel_command_b[ids, 2] = self._sample_outside_deadband(
                        len(ids), self.cfg.ranges.ang_vel_z[0], self.cfg.ranges.ang_vel_z[1], thr + 0.03
                    )
        # Episode reset resamples before observations without calling compute().
        self._update_command()

    def _update_command(self):
        super()._update_command()
        mode = getattr(self.cfg, "stand_mode", None)
        if mode is not None:
            threshold = self.cfg.command_threshold
            if mode not in ("t4_wait", "command_gate") or threshold is None or not math.isfinite(threshold) or threshold < 0:
                raise ValueError("Command gate mode requires a finite non-negative command_threshold")
            standing = self.vel_command_b.norm(dim=1) <= threshold
            self.vel_command_b[standing] = 0.0
            return
        linear, yaw = self.cfg.command_threshold, self.cfg.yaw_command_threshold
        if linear is None and yaw is None:
            return
        if linear is None or yaw is None or any(not math.isfinite(v) or v < 0 for v in (linear, yaw)):
            raise ValueError("Linear and yaw command thresholds must both be finite and non-negative")
        standing = (self.vel_command_b[:, :2].norm(dim=1) < linear) & (
            self.vel_command_b[:, 2].abs() < yaw
        )
        self.vel_command_b[standing] = 0.0


@configclass
class UniformLevelVelocityCommandCfg(UniformVelocityCommandCfg):
    class_type: type = UniformLevelVelocityCommand
    limit_ranges: UniformVelocityCommandCfg.Ranges = MISSING
    command_threshold: float | None = None
    yaw_command_threshold: float | None = None
    stand_mode: str | None = None
    pure_x_ratio: float = 0.0
    pure_y_ratio: float = 0.0
    pure_yaw_ratio: float = 0.0

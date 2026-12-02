"""Clip the ordinary reward sum while retaining Isaac's signed term logs."""

import torch
from isaaclab.managers import RewardManager


class PositiveRewardManager(RewardManager):
    """Clip ordinary terms, then add standing pose/balance and termination.

    The optional standing terms retain feedback even when a strong push clips ordinary rewards.
    Individual step rewards and episode sums keep their original signed values.
    """

    def compute(self, dt: float) -> torch.Tensor:
        reward = super().compute(dt)
        protected = ("standing_pose", "standing_balance", "termination", "termination_penalty")
        post_clip = [i for i, name in enumerate(self._term_names) if name in protected]
        if post_clip:
            ordinary = [i for i, name in enumerate(self._term_names) if name not in protected]
            # Reconstruct from signed term rates so a large ordinary cost cannot
            # round away the separate standing term before clipping.
            reward.copy_(self._step_reward[:, ordinary].sum(dim=1) * dt)
        cfg = getattr(getattr(self._env, "cfg", None), "push_recovery", None)
        if cfg is not None and cfg.enabled:
            # These diagnostics are copied after resets by FlatBodyEnv.step, not into ephemeral reset logs.
            from .rewards import recovery_stability
            state = recovery_stability(self._env)
            zero = self._env.command_manager.get_command("base_velocity").norm(dim=1) <= self._env.cfg.gait.command_threshold
            disturbed = zero & (state["quiet"] < 0.95)
            clipped = reward < 0.0
            self.recovery_diagnostics = {}
            for name, mask in (("zero", zero), ("disturbed", disturbed)):
                self.recovery_diagnostics[f"Recovery/ordinary_clip_fraction_{name}"] = (
                    (clipped & mask).float().sum() / mask.sum().clamp_min(1)
                )
            self.recovery_diagnostics["Recovery/zero_fraction"] = zero.float().mean()
            self.recovery_diagnostics["Recovery/disturbed_fraction"] = disturbed.float().mean()
            for name in ("standing_pose", "standing_balance"):
                if name in self._term_names:
                    rate = self._step_reward[:, self._term_names.index(name)]
                    self.recovery_diagnostics[f"Recovery/{name}_rate_zero"] = (
                        (rate * zero).sum() / zero.sum().clamp_min(1)
                    )
        reward.clamp_(min=0.0)
        for index in post_clip:
            reward.add_(self._step_reward[:, index] * dt)
        return reward


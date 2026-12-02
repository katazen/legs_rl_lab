"""Environment entry point for the body-flat reward aggregation rule."""

import torch
from isaaclab.envs import ManagerBasedRLEnv

from .mdp.events import StandingPushController
from .mdp.reward_manager import PositiveRewardManager


class FlatBodyEnv(ManagerBasedRLEnv):
    def load_managers(self):
        super().load_managers()
        if getattr(self.cfg, "use_positive_reward_clipping", False):
            self.reward_manager = PositiveRewardManager(self.cfg.rewards, self)
        recovery = getattr(self.cfg, "push_recovery", None)
        standing_push_enabled = (
            recovery is not None
            and recovery.enabled
            and getattr(recovery, "standing_push_enabled", True)
        )
        self._standing_push = StandingPushController(self) if standing_push_enabled else None
        # Wrap scene.update so the joint velocity LPF advances at every physics substep (e.g. 500 Hz).
        if not getattr(self, "_scene_update_wrapped", False):
            base_scene_update = self.scene.update

            def _scene_update_with_vel_lpf(dt: float):
                base_scene_update(dt)
                self._update_joint_vel_lpf(dt)

            self.scene.update = _scene_update_with_vel_lpf
            self._scene_update_wrapped = True

    def _update_joint_vel_lpf(self, dt: float):
        tau = getattr(self, "_joint_vel_lpf_tau", None)
        buf = getattr(self, "_joint_vel_lpf", None)
        if tau is None or buf is None or dt <= 0.0:
            return
        vel = self.scene["robot"].data.joint_vel
        alpha = torch.where(
            tau > 0.0,
            1.0 - torch.exp(-dt / tau.clamp_min(1e-6)),
            torch.ones_like(tau),
        )
        buf.add_(alpha * (vel - buf))

    def step(self, action):
        controller = getattr(self, "_standing_push", None)
        if controller is not None:
            controller.before_step()
        result = super().step(action)
        if controller is not None:
            controller.after_step()
            # Episode resets replace extras['log']; append only after they finish.
            # RSL-RL stores each log dict by reference until the PPO update.
            log = dict(result[-1].get("log", {}))
            log.update(controller.diagnostics())
            log.update(getattr(self.reward_manager, "recovery_diagnostics", {}))
            result[-1]["log"] = log
        return result

    def _reset_idx(self, env_ids):
        controller = getattr(self, "_standing_push", None)
        if controller is not None:
            controller.reset(env_ids, self.termination_manager.terminated[env_ids])
        super()._reset_idx(env_ids)


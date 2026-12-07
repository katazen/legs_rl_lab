"""Environment entry point for nlegs_body_flat_v2_push."""

import torch
from isaaclab.envs import ManagerBasedRLEnv

from .mdp.events import StandingPushController, apply_standing_stumble_reset
from .mdp.reward_manager import PositiveRewardManager
from .mdp.rewards import recovery_stability


class FlatBodyPushEnv(ManagerBasedRLEnv):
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
        self._stumble_grace_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # 训练期特权闭环补步状态机（落地即切换另一腿、永不失步；撤力后最多 3 步即强制收步刹停）
        self._rec_gait_active = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._rec_step_timer = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self._rec_swing_leg = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)  # 0=Right, 1=Left
        self._rec_post_push_clock_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._rec_clock_step = -1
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

    def _update_recovery_gait_clock(self, advance_dt: float = 0.0):
        """更新训练期闭环恢复补步状态机（仅在零速受扰恢复窗内激活，静站恒关，落地自动翻腿）。"""
        cfg = getattr(self.cfg, "push_recovery", None)
        if cfg is None or not cfg.enabled or not hasattr(self, "_rec_gait_active"):
            return
        cmd_norm = self.command_manager.get_command("base_velocity").norm(dim=1)
        standing = cmd_norm <= float(self.cfg.gait.command_threshold)
        st = recovery_stability(self)
        in_window = standing & st["in_recovery_window"]

        controller = getattr(self, "_standing_push", None)
        if controller is not None:
            is_push = controller.is_push_active
            masses = controller._cached_total_mass
            if masses is None:
                masses = controller._total_mass(torch.arange(self.num_envs, device=self.device))
            # Gen 3.2：使用实时外力 controller.force（非未来峰值 peak_force），确保慢斜坡推力严格因果、无提前泄漏
            push_accel = controller.force[:, 0, :2].norm(dim=-1) / masses.clamp_min(1.0)
            post_push_expired = (~is_push) & controller.pending & (
                controller.recovery_time > float(getattr(cfg, "rec_gait_post_push_max_s", 0.85))
            )
        else:
            is_push = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            push_accel = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            post_push_expired = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

        stumble_steps = getattr(self, "_stumble_grace_steps", None)
        in_stumble = (stumble_steps > 0) if stumble_steps is not None else torch.zeros_like(is_push)
        allow_rec_gait = in_window & (~post_push_expired | in_stumble)

        # 正在受外力期间（含持续推拉）或离开恢复窗时清零“撤力后补步计数”，保证持续推拉可连贯随力迈步
        reset_budget = is_push | (~in_window)
        if reset_budget.any():
            self._rec_post_push_clock_steps[reset_budget] = 0

        max_post_steps = int(getattr(cfg, "rec_gait_max_post_push_steps", 3))
        budget_exhausted = (~is_push) & (self._rec_post_push_clock_steps >= max_post_steps)

        trig_cp = float(getattr(cfg, "rec_gait_trigger_cp", 0.010))
        trig_speed = float(getattr(cfg, "rec_gait_trigger_speed", 0.16))
        trig_tilt = float(getattr(cfg, "rec_gait_trigger_tilt", 0.065))
        trig_accel = float(getattr(cfg, "rec_gait_trigger_accel", 1.05))
        quiet_rel_acc = float(getattr(cfg, "rec_gait_quiet_release_accel", 0.85))
        d_cp_trig = st.get("d_cp_trigger_all_feet", st["d_cp_all_feet"])

        need_step = allow_rec_gait & (~budget_exhausted) & (
            (d_cp_trig > trig_cp)
            | (st["speed"] > trig_speed)
            | (st["tilt"] > trig_tilt)
            | (is_push & (push_accel > trig_accel))
        )
        both_grounded = st["in_contact"].all(dim=1)
        settled_stop = (
            (~is_push)
            & both_grounded
            & (st["d_cp_grounded"] < float(getattr(cfg, "rec_gait_stop_cp", 0.015)))
            & (st["speed"] < float(getattr(cfg, "rec_gait_stop_speed", 0.13)))
            & (st["tilt"] < float(getattr(cfg, "rec_gait_stop_tilt", 0.09)))
        )

        prev_active = self._rec_gait_active.clone()
        # 离开零速/恢复窗、撤力超时、撤力步数已满且双脚触地、或已撤力且稳态捕获 -> 立即关闭补步钟，切回静站刹停
        turn_off = prev_active & ((~allow_rec_gait) | settled_stop | (budget_exhausted & both_grounded))
        if turn_off.any():
            self._rec_gait_active[turn_off] = False
            self._rec_step_timer[turn_off] = 0.0

        # 新进入补步状态：明显侧推/侧倾迈同侧腿；纯前/纯后对称走廊内统一先迈右腿，消除 Stage 2 蒸馏左右均值死蹲
        turn_on = (~self._rec_gait_active) & need_step
        if turn_on.any():
            foot_c = st["foot_center_local"]
            mid_y = 0.5 * (foot_c[:, 0, 1] + foot_c[:, 1, 1])
            cp_dy = st["xi_local"][:, 1] - mid_y
            cp_left = cp_dy > 0.025
            lat_deadband = float(getattr(cfg, "rec_gait_lat_deadband_n", 4.0))
            roll_deadband = float(getattr(cfg, "rec_gait_roll_deadband", 0.018))
            g_y = self.scene["robot"].data.projected_gravity_b[:, 1]  # g_y > 0 表示向左倾
            sagittal_left = g_y > roll_deadband
            cp_choice = torch.where(cp_dy.abs() > 0.025, cp_left, sagittal_left)
            if controller is not None:
                f_w = controller.force[:, 0, :2]
                cos_y, sin_y = st["base_yaw_cs"][:, 0], st["base_yaw_cs"][:, 1]
                f_y_local = -sin_y * f_w[:, 0] + cos_y * f_w[:, 1]
                push_choice = torch.where(
                    f_y_local > lat_deadband,
                    torch.ones_like(is_push),
                    torch.where(f_y_local < -lat_deadband, torch.zeros_like(is_push), sagittal_left),
                )
                choose_left = torch.where(is_push, push_choice, cp_choice)
            else:
                choose_left = cp_choice
            self._rec_gait_active[turn_on] = True
            self._rec_step_timer[turn_on] = 0.0
            self._rec_swing_leg[turn_on] = choose_left[turn_on].long()

        # 推进当前步计时器，并在摆动腿触地（>= min_step_s）或到达 max_step_s 时闭环换腿或停步
        if advance_dt > 0.0:
            still_active = self._rec_gait_active & prev_active
            if still_active.any():
                self._rec_step_timer[still_active] += float(advance_dt)
                min_s = float(getattr(cfg, "rec_gait_min_step_s", 0.19))
                max_s = float(getattr(cfg, "rec_gait_max_step_s", 0.26))
                ar = torch.arange(self.num_envs, device=self.device)
                swing_landed = st["in_contact"][ar, self._rec_swing_leg]
                step_done = still_active & (
                    ((self._rec_step_timer >= min_s) & swing_landed) | (self._rec_step_timer >= max_s)
                )
                if step_done.any():
                    post_push_done = step_done & (~is_push)
                    if post_push_done.any():
                        self._rec_post_push_clock_steps[post_push_done] += 1
                    within_budget = is_push | (self._rec_post_push_clock_steps < max_post_steps)
                    keep_going = step_done & within_budget & (
                        (is_push & ((push_accel > quiet_rel_acc) | (st["tilt"] > trig_tilt) | (d_cp_trig > trig_cp)))
                        | (st["d_cp_all_feet"] > float(getattr(cfg, "rec_gait_stop_cp", 0.015)))
                        | (st["speed"] > float(getattr(cfg, "rec_gait_stop_speed", 0.13)))
                        | (st["tilt"] > float(getattr(cfg, "rec_gait_stop_tilt", 0.09)))
                    )
                    stop_now = step_done & (~keep_going)
                    if keep_going.any():
                        self._rec_swing_leg[keep_going] = 1 - self._rec_swing_leg[keep_going]
                        self._rec_step_timer[keep_going] = 0.0
                    if stop_now.any():
                        self._rec_gait_active[stop_now] = False
                        self._rec_step_timer[stop_now] = 0.0

        self._recovery_stability_cache = None

    def _advance_recovery_gait_clock_once(self):
        """每个 common_step_counter 仅在 observation_manager.compute() 前推进一次，保证观测相位与下一步奖励零延迟对齐。"""
        step = int(getattr(self, "common_step_counter", -1))
        if step == getattr(self, "_rec_clock_step", -2):
            return
        self._rec_clock_step = step
        self._update_recovery_gait_clock(advance_dt=float(self.step_dt) if step > 0 else 0.0)

    def step(self, action):
        controller = getattr(self, "_standing_push", None)
        if controller is not None:
            controller.before_step()
        result = super().step(action)
        if hasattr(self, "_stumble_grace_steps"):
            self._stumble_grace_steps = (self._stumble_grace_steps - 1).clamp_min(0)
        if controller is not None:
            controller.after_step()
            log = dict(result[-1].get("log", {}))
            log.update(controller.diagnostics())
            # 附加实时平衡与单/双脚支撑诊断指标（不受正回报截断开关限制）
            st = recovery_stability(self)
            zero = self.command_manager.get_command("base_velocity").norm(dim=1) <= self.cfg.gait.command_threshold
            z_cnt = zero.sum().clamp_min(1)
            dist = zero & (st["quiet"] < 0.85)
            d_cnt = dist.sum().clamp_min(1)
            log["Recovery/zero_fraction"] = zero.float().mean()
            log["Recovery/disturbed_zero_fraction"] = (dist.float().sum() / z_cnt)
            log["Recovery/cp_escape_disturbed_mean"] = (st["d_cp_margin_grounded"] * dist).sum() / d_cnt
            log["Recovery/single_support_disturbed_frac"] = (st["single_support"] & dist).float().sum() / d_cnt
            log["Recovery/double_flight_zero_frac"] = (st["double_flight"] & zero).float().sum() / z_cnt
            log["Recovery/rec_gait_active_zero_frac"] = (self._rec_gait_active & zero).float().sum() / z_cnt
            if not hasattr(self, "_big_motor_ids"):
                b_ids, _ = self.scene["robot"].find_joints([".*1", ".*2", ".*3", ".*4", ".*5", ".*6"])
                self._big_motor_ids = torch.as_tensor(b_ids, dtype=torch.long, device=self.device)
            qd_big_max_per_env = self.scene["robot"].data.joint_vel[:, self._big_motor_ids].abs().amax(dim=1)
            rec_envs = zero & st["in_recovery_window"]
            if rec_envs.any():
                rec_qd = qd_big_max_per_env[rec_envs]
                log["Recovery/rec_qd_big_p95"] = torch.quantile(rec_qd, 0.95)
                log["Recovery/rec_qd_big_gt5_frac"] = (rec_qd > 5.0).float().mean()
            else:
                log["Recovery/rec_qd_big_p95"] = torch.tensor(0.0, device=self.device)
                log["Recovery/rec_qd_big_gt5_frac"] = torch.tensor(0.0, device=self.device)
            log.update(getattr(self.reward_manager, "recovery_diagnostics", {}))
            result[-1]["log"] = log
        return result

    def _reset_idx(self, env_ids):
        controller = getattr(self, "_standing_push", None)
        if controller is not None:
            controller.reset(env_ids, self.termination_manager.terminated[env_ids])
        if hasattr(self, "_rec_gait_active"):
            self._rec_gait_active[env_ids] = False
            self._rec_step_timer[env_ids] = 0.0
            self._rec_swing_leg[env_ids] = 0
            self._rec_post_push_clock_steps[env_ids] = 0
        super()._reset_idx(env_ids)
        # 在 command_manager.reset() 完成重采样后再对零速站立环境按比例注入失衡初速
        recovery = getattr(self.cfg, "push_recovery", None)
        if recovery is not None and recovery.enabled and float(getattr(recovery, "stumble_reset_prob", 0.0)) > 0.0:
            apply_standing_stumble_reset(
                self,
                env_ids,
                stumble_prob=float(recovery.stumble_reset_prob),
                vx_range=tuple(recovery.stumble_vx_range),
                vy_range=tuple(recovery.stumble_vy_range),
                tilt_range=tuple(recovery.stumble_tilt_range),
                z_drop_offset=float(recovery.stumble_z_offset),
                grace_s=float(recovery.stumble_grace_s),
                command_threshold=float(self.cfg.gait.command_threshold),
            )
        self._recovery_stability_cache = None

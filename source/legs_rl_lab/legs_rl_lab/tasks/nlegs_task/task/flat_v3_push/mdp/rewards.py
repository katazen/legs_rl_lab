"""nlegs_body_flat_v2_push：V2 行走奖励 + Capture Point 解耦站立抗推补步奖励。"""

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
from isaaclab.utils.math import quat_apply, quat_apply_inverse, quat_conjugate, yaw_quat

from .gait import gait_motion_weight, get_phase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_SOLE_HULL_XY = (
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
_FOOT_HEIGHT_OFFSET = 0.0475


class MotionReferenceCost(ManagerTermBase):
    """Bounded action cost against a frozen reference on the retained actor input."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._reference_path = str(cfg.params["reference_path"])
        self._reference_sha256 = cfg.params["reference_sha256"]
        self._error_scale = float(cfg.params.get("error_scale", 0.05))
        if not math.isfinite(self._error_scale) or self._error_scale <= 0.0:
            raise ValueError("motion reference error_scale must be finite and positive")
        if (
            not isinstance(self._reference_sha256, str)
            or len(self._reference_sha256) != 64
            or any(c not in "0123456789abcdef" for c in self._reference_sha256)
        ):
            raise ValueError("motion reference requires a lowercase SHA256 digest")

        manager = env.observation_manager
        names = [
            "base_ang_vel",
            "projected_gravity",
            "velocity_commands",
            "joint_pos_rel",
            "joint_vel_rel",
            "last_action",
            "gait_phase",
        ]
        widths = [45, 45, 45, 180, 180, 180, 30]
        policy_cfg = env.cfg.observations.policy
        if (
            manager.active_terms["policy"] != names
            or [tuple(d) for d in manager.group_obs_term_dim["policy"]] != [(w,) for w in widths]
            or not manager.group_obs_concatenate["policy"]
            or policy_cfg.history_length != 15
            or not policy_cfg.flatten_history_dim
        ):
            raise ValueError("motion reference requires the saved 705D term-grouped 15-frame policy layout")
        if (
            env.cfg.gait.stand_mode != "command_gate"
            or env.cfg.gait.command_threshold != 0.1
            or not env.cfg.gait.standing_phase_zero
        ):
            raise ValueError("motion reference requires the existing 0.1 command gate and zero standing phase")
        self._phase_start, self._phase_width = sum(widths[:-1]), widths[-1]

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
        self,
        env: ManagerBasedRLEnv,
        reference_path: str,
        reference_sha256: str,
        error_scale: float = 0.05,
    ) -> torch.Tensor:
        if (
            str(reference_path) != self._reference_path
            or reference_sha256 != self._reference_sha256
            or error_scale != self._error_scale
        ):
            raise ValueError("motion reference parameters changed after initialization")
        obs = env.obs_buf["policy"]
        action = env.action_manager.action
        if obs.shape != (env.num_envs, 705) or action.shape != (env.num_envs, 12):
            raise ValueError("motion reference actor input/action shape mismatch")
        phase = obs[:, self._phase_start : self._phase_start + self._phase_width].reshape(-1, 15, 2)
        valid_history = ((phase.square().sum(dim=-1) - 1.0).abs() <= 1e-4).all(dim=1)
        moving = env.command_manager.get_command("base_velocity").norm(dim=1) > env.cfg.gait.command_threshold
        eligible = moving & valid_history
        cost = action.new_zeros(env.num_envs)
        if eligible.any():
            reference = self._teacher(obs[eligible])
            mse = (action[eligible] - reference).square().mean(dim=1)
            cost[eligible] = mse / (mse + self._error_scale)
        return cost


def _push_recovery_enabled(env: ManagerBasedRLEnv) -> bool:
    return getattr(getattr(env.cfg, "push_recovery", None), "enabled", False)


def _get_recovery_ids(env: ManagerBasedRLEnv, asset_name: str, sensor_name: str = "contact_forces"):
    cache = getattr(env, "_recovery_id_cache", None)
    if cache is None:
        cache = env._recovery_id_cache = {}
    key = (asset_name, sensor_name)
    if key not in cache:
        asset: Articulation = env.scene[asset_name]
        sensor: ContactSensor = env.scene.sensors[sensor_name]
        foot_ids, _ = asset.find_bodies(["Link_R6", "Link_L6"], preserve_order=True)
        sensor_foot_ids, _ = sensor.find_bodies(["Link_R6", "Link_L6"], preserve_order=True)
        if len(foot_ids) != 2 or len(sensor_foot_ids) != 2:
            raise ValueError("recovery_stability requires [Link_R6, Link_L6] in robot and contact_forces")
        cache[key] = (foot_ids, sensor_foot_ids)
    return cache[key]


def recovery_stability(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> dict[str, torch.Tensor]:
    """仅训练期特权平衡度与 2D Capture Point (DCM) 越界测量，从不改动观测或步态时钟。"""
    cfg = getattr(env.cfg, "push_recovery", None)
    if cfg is None:
        raise ValueError("push recovery stability requires push_recovery configuration")

    step = getattr(env, "common_step_counter", None)
    if step is not None:
        cached = getattr(env, "_recovery_stability_cache", None)
        if cached is not None and cached[0] == (step, asset_cfg.name):
            return cached[1]

    asset: Articulation = env.scene[asset_cfg.name]
    foot_ids, sensor_foot_ids = _get_recovery_ids(env, asset_cfg.name)
    sensor: ContactSensor = env.scene.sensors["contact_forces"]

    body_velocity = asset.data.body_com_lin_vel_w
    body_pos = asset.data.body_com_pos_w
    mass_term = getattr(getattr(getattr(env, "cfg", None), "events", None), "add_base_mass", None)
    static_masses = (step is not None) and (mass_term is None or getattr(mass_term, "mode", None) == "startup")
    masses = getattr(env, "_recovery_cached_masses", None) if static_masses else None
    if masses is None or masses.shape != body_velocity.shape[:2] or masses.device != body_velocity.device:
        masses = asset.root_physx_view.get_masses().to(device=body_velocity.device, dtype=body_velocity.dtype)
        if masses.shape != body_velocity.shape[:2]:
            raise ValueError("push recovery requires one current mass per articulated body and environment")
        if static_masses:
            env._recovery_cached_masses = masses
    total_mass = masses.sum(dim=1, keepdim=True)
    com_pos_w = (masses.unsqueeze(-1) * body_pos).sum(dim=1) / total_mass
    com_vel_w = (masses.unsqueeze(-1) * body_velocity).sum(dim=1) / total_mass

    # 8 顶点足底轮廓变换到世界系 + base-yaw 水平系
    foot_pos_w = asset.data.body_pos_w[:, foot_ids, :]   # (N, 2, 3) [R, L]
    foot_quat_w = asset.data.body_quat_w[:, foot_ids, :] # (N, 2, 4)
    n_e, n_f = foot_pos_w.shape[0], foot_pos_w.shape[1]
    pts_key = (str(foot_pos_w.device), str(foot_pos_w.dtype))
    pts_cache = getattr(env, "_recovery_sole_hull_cache", None)
    if pts_cache is None:
        pts_cache = env._recovery_sole_hull_cache = {}
    local_pts = pts_cache.get(pts_key)
    if local_pts is None:
        local_pts = torch.tensor(
            [(x, y, -_FOOT_HEIGHT_OFFSET) for x, y in _SOLE_HULL_XY],
            device=foot_pos_w.device,
            dtype=foot_pos_w.dtype,
        )
        pts_cache[pts_key] = local_pts
    n_p = local_pts.shape[0]
    world_off = quat_apply(
        foot_quat_w.unsqueeze(2).expand(n_e, n_f, n_p, 4),
        local_pts.view(1, 1, n_p, 3).expand(n_e, n_f, n_p, 3),
    )
    sole_pts_w = foot_pos_w.unsqueeze(2) + world_off  # (N, 2, P, 3)
    sole_min_z = sole_pts_w[..., 2].amin(dim=-1)      # (N, 2)
    foot_center_w_xy = sole_pts_w[..., :2].mean(dim=2)  # (N, 2, 2)
    foot_vel_w_xy = asset.data.body_lin_vel_w[:, foot_ids, :2]

    # 线性倒立摆 Capture Point (DCM): xi = p_com_xy + v_com_xy / sqrt(g / h)
    mean_sole_z = sole_min_z.mean(dim=1)
    h_com = (com_pos_w[:, 2] - mean_sole_z).clamp(0.25, 0.70)
    omega0 = torch.sqrt(9.81 / h_com)
    xi_w = com_pos_w[:, :2] + com_vel_w[:, :2] / omega0.unsqueeze(1)

    # 旋至 base-yaw 水平系，使 AABB 与足底长/宽对齐（即使机身 yaw 偏转也能准确度量前后/左右）
    x_unit = torch.tensor([[1.0, 0.0, 0.0]], device=foot_pos_w.device, dtype=foot_pos_w.dtype).expand(n_e, 3)
    fwd_w = quat_apply(yaw_quat(asset.data.root_link_quat_w), x_unit)
    norm_xy = fwd_w[:, :2].norm(dim=1, keepdim=True).clamp_min(1e-6)
    cos_y = fwd_w[:, 0] / norm_xy[:, 0]
    sin_y = fwd_w[:, 1] / norm_xy[:, 0]

    pts_x = cos_y[:, None, None] * sole_pts_w[..., 0] + sin_y[:, None, None] * sole_pts_w[..., 1]
    pts_y = -sin_y[:, None, None] * sole_pts_w[..., 0] + cos_y[:, None, None] * sole_pts_w[..., 1]
    xi_x = cos_y * xi_w[:, 0] + sin_y * xi_w[:, 1]
    xi_y = -sin_y * xi_w[:, 0] + cos_y * xi_w[:, 1]

    # 使用 16 ms 历史窗口峰值（8 个 500 Hz 子步）消除刚体平面 2 ms 单帧接触抖动，
    # 且仅当双脚同时无接触且双脚底最低点均离地 > 8 mm 才判为真双脚腾空（避免站立/触地瞬间误罚）。
    contact_fz_hist = sensor.data.net_forces_w_history[:, :, sensor_foot_ids, 2].amax(dim=1)
    in_contact = contact_fz_hist > 5.0
    any_contact = in_contact.any(dim=1)
    double_flight = (contact_fz_hist < 2.0).all(dim=1) & (sole_min_z > 0.008).all(dim=1)
    single_support = in_contact.sum(dim=1) == 1

    # 1) 支撑足 AABB（双脚腾空时退化为双脚包络）
    mask_g = torch.where(any_contact.unsqueeze(1), in_contact, torch.ones_like(in_contact))
    big = torch.tensor(1e6, device=pts_x.device, dtype=pts_x.dtype)
    m3 = mask_g.unsqueeze(-1)
    x_min_g = torch.where(m3, pts_x, big).amin(dim=(1, 2))
    x_max_g = torch.where(m3, pts_x, -big).amax(dim=(1, 2))
    y_min_g = torch.where(m3, pts_y, big).amin(dim=(1, 2))
    y_max_g = torch.where(m3, pts_y, -big).amax(dim=(1, 2))

    dx_g = torch.maximum((x_min_g - xi_x).clamp_min(0.0), (xi_x - x_max_g).clamp_min(0.0))
    dy_g = torch.maximum((y_min_g - xi_y).clamp_min(0.0), (xi_y - y_max_g).clamp_min(0.0))
    d_cp_grounded = torch.hypot(dx_g, dy_g)

    margin = float(getattr(cfg, "cp_support_margin", 0.02))
    hx = 0.5 * (x_max_g - x_min_g)
    hy = 0.5 * (y_max_g - y_min_g)
    mx = torch.minimum(torch.full_like(hx, margin), 0.45 * hx)
    my = torch.minimum(torch.full_like(hy, margin), 0.45 * hy)
    dx_m = torch.maximum(((x_min_g + mx) - xi_x).clamp_min(0.0), (xi_x - (x_max_g - mx)).clamp_min(0.0))
    dy_m = torch.maximum(((y_min_g + my) - xi_y).clamp_min(0.0), (xi_y - (y_max_g - my)).clamp_min(0.0))
    d_cp_margin_grounded = torch.hypot(dx_m, dy_m)

    # 2) 全双足 AABB（含正在摆动伸出的脚 -> 在空中就能立即获得跨步捕获梯度的核心设计）
    x_min_all = pts_x.amin(dim=(1, 2))
    x_max_all = pts_x.amax(dim=(1, 2))
    y_min_all = pts_y.amin(dim=(1, 2))
    y_max_all = pts_y.amax(dim=(1, 2))
    hx_a = 0.5 * (x_max_all - x_min_all)
    hy_a = 0.5 * (y_max_all - y_min_all)
    mx_a = torch.minimum(torch.full_like(hx_a, margin), 0.45 * hx_a)
    my_a = torch.minimum(torch.full_like(hy_a, margin), 0.45 * hy_a)
    dx_a = torch.maximum(((x_min_all + mx_a) - xi_x).clamp_min(0.0), (xi_x - (x_max_all - mx_a)).clamp_min(0.0))
    dy_a = torch.maximum(((y_min_all + my_a) - xi_y).clamp_min(0.0), (xi_y - (y_max_all - my_a)).clamp_min(0.0))
    d_cp_all_feet = torch.hypot(dx_a, dy_a)

    # 2b) 带足底安全内缩裕度的早触发 CP 距离（仅用于补步触发判据，避免前掌 15.4 cm 慢推拖到脚尖才出脚）
    trig_margin = float(getattr(cfg, "rec_gait_cp_margin", 0.030))
    mx_t = torch.minimum(torch.full_like(hx_a, trig_margin), 0.45 * hx_a)
    my_t = torch.minimum(torch.full_like(hy_a, trig_margin), 0.45 * hy_a)
    dx_t = torch.maximum(((x_min_all + mx_t) - xi_x).clamp_min(0.0), (xi_x - (x_max_all - mx_t)).clamp_min(0.0))
    dy_t = torch.maximum(((y_min_all + my_t) - xi_y).clamp_min(0.0), (xi_y - (y_max_all - my_t)).clamp_min(0.0))
    d_cp_trigger_all_feet = torch.hypot(dx_t, dy_t)

    gravity = asset.data.projected_gravity_b
    speed_m = com_vel_w[:, :2].norm(dim=1)
    tilt_m = torch.atan2(gravity[:, :2].norm(dim=1), -gravity[:, 2])
    ang_vel_m = asset.data.root_ang_vel_b[:, :2].norm(dim=1)

    bounds = (
        (float(cfg.quiet_speed), float(cfg.release_speed)),
        (float(cfg.quiet_tilt), float(cfg.release_tilt)),
        (float(cfg.quiet_ang_vel), float(cfg.release_ang_vel)),
    )
    metrics_for_quiet = (speed_m, tilt_m, ang_vel_m)
    quiet_factors = []
    for val, (q_lo, r_hi) in zip(metrics_for_quiet, bounds):
        t = ((val - q_lo) / max(1e-6, r_hi - q_lo)).clamp(0.0, 1.0)
        quiet_factors.append(1.0 - t.square() * (3.0 - 2.0 * t))
    quiet = torch.stack(quiet_factors, dim=1).amin(dim=1)

    controller = getattr(env, "_standing_push", None)
    zero_b = torch.zeros(n_e, dtype=torch.bool, device=foot_pos_w.device)
    is_push_active = controller.is_push_active if controller is not None else zero_b
    in_push_grace = controller.in_push_grace if controller is not None else zero_b
    ctrl_recovery = controller.in_recovery_window if controller is not None else zero_b

    stumble_steps = getattr(env, "_stumble_grace_steps", None)
    in_stumble = (stumble_steps > 0) if stumble_steps is not None else zero_b
    in_recovery_window = ctrl_recovery | in_stumble
    rec_gait_active = getattr(env, "_rec_gait_active", None)
    rec_gait_active = (rec_gait_active & in_recovery_window) if rec_gait_active is not None else zero_b

    # 3) 成比例超前刹停捕获点 xi_brake：仅在实际动量明显时按速度比例叠加超前量（低速 0 cm，高速平滑增至 3-4 cm），
    #    避免对 8-15 N 轻推强行注入大超前目标引发过激弹射，同时保证 25-50 N 中大推 2-3 步干脆刹死。
    vel_dir = com_vel_w[:, :2] / speed_m.clamp_min(1e-6).unsqueeze(1)
    if controller is not None:
        f_xy = controller.force[:, 0, :2]
        f_norm = f_xy.norm(dim=1, keepdim=True)
        push_dir = f_xy / f_norm.clamp_min(1e-6)
        push_acc_m = f_norm[:, 0] / total_mass[:, 0].clamp_min(1.0)
        use_f_dir = is_push_active & (push_acc_m > 1.0)
        step_dir = torch.where(use_f_dir.unsqueeze(1), push_dir, vel_dir)
    else:
        push_acc_m = torch.zeros_like(speed_m)
        use_f_dir = zero_b
        step_dir = vel_dir
    brake_lead = float(getattr(cfg, "cp_brake_overshoot_m", 0.040))
    push_lead = float(getattr(cfg, "cp_push_overshoot_m", 0.030))
    push_frac = ((speed_m - 0.14) / 0.30).clamp(0.0, 1.0)
    brake_frac = ((speed_m - 0.16) / 0.30).clamp(0.0, 1.0)
    lead_dist = torch.where(
        is_push_active,
        torch.where(use_f_dir, push_lead * push_frac, torch.zeros_like(speed_m)),
        brake_lead * brake_frac,
    )
    xi_brake_w = xi_w + lead_dist.unsqueeze(1) * step_dir
    xi_bx = cos_y * xi_brake_w[:, 0] + sin_y * xi_brake_w[:, 1]
    xi_by = -sin_y * xi_brake_w[:, 0] + cos_y * xi_brake_w[:, 1]
    dx_b = torch.maximum(((x_min_all + mx_a) - xi_bx).clamp_min(0.0), (xi_bx - (x_max_all - mx_a)).clamp_min(0.0))
    dy_b = torch.maximum(((y_min_all + my_a) - xi_by).clamp_min(0.0), (xi_by - (y_max_all - my_a)).clamp_min(0.0))
    d_cp_braking_all_feet = torch.hypot(dx_b, dy_b)

    # 仅在实时外力超过可感知阈值或闭环补步钟激活期间将 quiet 上限压至 0.10（保证慢斜坡严格因果、不提前松绑站姿）
    effective_push = is_push_active & (push_acc_m > float(getattr(cfg, "rec_gait_quiet_release_accel", 0.85)))
    quiet = torch.where(effective_push | rec_gait_active, torch.minimum(quiet, torch.full_like(quiet, 0.10)), quiet)
    # 关键防作弊门控：仅在真实受外力/失衡恢复窗内允许柔性松绑惩罚墙，无外力静站一律保持满额 1.0 锁直站姿
    relax_quiet = torch.where(in_recovery_window, quiet, torch.ones_like(quiet))

    # 恢复窗内平衡项改用 d_cp_all_feet，避免单脚抬起跨步瞬间因单足支撑面缩小而遭遇反梯度惩罚
    d_cp_for_balance = torch.where(in_recovery_window, d_cp_all_feet, d_cp_margin_grounded)
    balance_error = (
        (speed_m / float(cfg.balance_speed_scale)).square()
        + (tilt_m / float(cfg.balance_tilt_scale)).square()
        + (ang_vel_m / float(cfg.balance_ang_vel_scale)).square()
        + (d_cp_for_balance / float(getattr(cfg, "balance_cp_scale", 0.05))).square()
    )

    result = {
        "quiet": quiet,
        "relax_quiet": relax_quiet,
        "u": 1.0 - quiet,
        "balance": 1.0 / (1.0 + balance_error),
        "speed": speed_m,
        "tilt": tilt_m,
        "ang_vel": ang_vel_m,
        "d_cp_grounded": d_cp_grounded,
        "d_cp_margin_grounded": d_cp_margin_grounded,
        "d_cp_all_feet": d_cp_all_feet,
        "d_cp_trigger_all_feet": d_cp_trigger_all_feet,
        "d_cp_braking_all_feet": d_cp_braking_all_feet,
        "xi_w": xi_w,
        "xi_brake_w": xi_brake_w,
        "xi_local": torch.stack((xi_x, xi_y), dim=-1),
        "base_yaw_cs": torch.stack((cos_y, sin_y), dim=-1),
        "foot_center_local": torch.stack((pts_x.mean(dim=2), pts_y.mean(dim=2)), dim=-1),  # (N, 2, 2) [R, L]
        "sole_min_z": sole_min_z,
        "foot_center_w_xy": foot_center_w_xy,
        "foot_vel_w_xy": foot_vel_w_xy,
        "contact_fz": contact_fz_hist,
        "in_contact": in_contact,
        "single_support": single_support,
        "double_flight": double_flight,
        "is_push_active": is_push_active,
        "push_grace": in_push_grace | in_stumble | rec_gait_active,
        "in_recovery_window": in_recovery_window,
        "rec_gait_active": rec_gait_active,
    }
    if step is not None:
        env._recovery_stability_cache = ((step, asset_cfg.name), result)
    return result


def track_lin_vel_xy_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sharpness: float = 4.0,
    no_lat_cmd_y_scale: float = 1.0,
    lat_cmd_threshold: float = 0.1,
    recovery_push_scale: float = 1.0,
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
    rew = torch.exp(-sharpness * lin_vel_error)
    if recovery_push_scale != 1.0 and _push_recovery_enabled(env):
        st = recovery_stability(env)
        standing = gait_motion_weight(env) == 0.0
        # 仅当真实强外力（> 1.0 m/s² ≈ 12 N）或补步激活时才彻底松开速度阻尼；极轻碰保留 0.40 柔顺阻尼防过冲
        ctrl = getattr(env, "_standing_push", None)
        if ctrl is not None:
            masses = ctrl._cached_total_mass
            if masses is None:
                masses = ctrl._total_mass(torch.arange(env.num_envs, device=env.device))
            strong_push = st["is_push_active"] & ((ctrl.force[:, 0, :2].norm(dim=-1) / masses.clamp_min(1.0)) > 1.0)
        else:
            strong_push = st["is_push_active"]
        scale = torch.where(
            standing & (strong_push | st["rec_gait_active"]),
            torch.zeros_like(rew),
            torch.where(
                standing & st["is_push_active"],
                torch.full_like(rew, 0.40),
                torch.where(standing & st["push_grace"], torch.full_like(rew, float(recovery_push_scale)), torch.ones_like(rew)),
            ),
        )
        rew = rew * scale
    return rew


def track_ang_vel_z_exp(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    moving_scale: float = 1.0,
    sharpness: float = 4.0,
) -> torch.Tensor:
    if not math.isfinite(moving_scale) or moving_scale <= 0.0:
        raise ValueError("yaw tracking moving_scale must be finite and positive")
    if not math.isfinite(sharpness) or sharpness <= 0.0:
        raise ValueError("yaw tracking sharpness must be finite and positive")
    asset: RigidObject = env.scene[asset_cfg.name]
    cmd = env.command_manager.get_command("base_velocity")
    ang_vel_error = torch.square(cmd[:, 2] - asset.data.root_ang_vel_b[:, 2])
    reward = torch.exp(-sharpness * ang_vel_error)
    if moving_scale == 1.0:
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
    diff = torch.clamp(
        env.action_manager.action[:, asset_cfg.joint_ids] - env.action_manager.prev_action[:, asset_cfg.joint_ids],
        -1.0,
        1.0,
    )
    return torch.sum(torch.square(diff), dim=1)


def _action_second_diff(env: ManagerBasedRLEnv) -> torch.Tensor:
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
    return torch.sum(torch.square(_action_second_diff(env)), dim=1)


def joint_action_acc_l2(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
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
    cost = torch.sum(torch.abs(env.action_manager.action[:, asset_cfg.joint_ids]), dim=1)
    return cost * gait_motion_weight(env) if moving_only else cost


def ankle_torque(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    moving_only: bool = False,
    torque_threshold: float = 0.0,
) -> torch.Tensor:
    if not math.isfinite(torque_threshold) or torque_threshold < 0.0:
        raise ValueError("ankle_torque torque_threshold must be finite and non-negative")
    asset: Articulation = env.scene[asset_cfg.name]
    tau = asset.data.applied_torque[:, asset_cfg.joint_ids]
    if torque_threshold > 0.0:
        tau = (tau.abs() - float(torque_threshold)).clamp_min(0.0)
    cost = torch.sum(torch.square(tau), dim=1)
    return cost * gait_motion_weight(env) if moving_only else cost


def base_height_l2(
    env: ManagerBasedRLEnv,
    target_height: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg | None = None,
    moving_only: bool = False,
) -> torch.Tensor:
    cost = isaac_base_height_l2(env, target_height, asset_cfg=asset_cfg, sensor_cfg=sensor_cfg)
    return cost * gait_motion_weight(env) if moving_only else cost


def joint_deviation_l1(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    no_yaw_cmd_only: bool = False,
    recovery: bool = False,
    recovery_min_scale: float = 1.0,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    cost = torch.sum(torch.abs(angle), dim=1)
    if no_yaw_cmd_only:
        yaw_cmd = env.command_manager.get_command("base_velocity")[:, 2]
        cost = cost * (yaw_cmd.abs() < 0.1).float()
    if recovery and recovery_min_scale != 1.0 and _push_recovery_enabled(env):
        quiet = recovery_stability(env)["relax_quiet"]
        standing = gait_motion_weight(env) == 0.0
        scale = float(recovery_min_scale) + (1.0 - float(recovery_min_scale)) * quiet
        cost = torch.where(standing, cost * scale, cost)
    return cost


def standing_joint_pos_l1(
    env: ManagerBasedRLEnv,
    command_threshold: float = 0.1,
    yaw_command_threshold: float | None = None,
    stop_transition_time: float = 0.0,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    weight = 1.0 - gait_motion_weight(
        env, command_threshold, stop_transition_time, yaw_command_threshold=yaw_command_threshold
    )
    return joint_deviation_l1(env, asset_cfg) * weight


def standing_pose_reward(
    env: ManagerBasedRLEnv,
    error_scale: float = 0.1,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    recovery: bool = False,
) -> torch.Tensor:
    if not math.isfinite(error_scale) or error_scale <= 0.0:
        raise ValueError("standing pose error_scale must be finite and positive")
    asset: Articulation = env.scene[asset_cfg.name]
    error = (
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    ).abs().mean(dim=1)
    standing = gait_motion_weight(env) == 0.0
    enabled = standing & ~env.termination_manager.terminated
    reward = (1.0 / (1.0 + error / error_scale)) * enabled
    if recovery and _push_recovery_enabled(env):
        reward *= recovery_stability(env, asset_cfg)["relax_quiet"]
    return reward


def standing_balance_reward(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    standing = gait_motion_weight(env) == 0.0
    enabled = standing & ~env.termination_manager.terminated
    balance = recovery_stability(env, asset_cfg)["balance"]
    return torch.where(enabled, balance, 0.0)


def standing_joint_vel_l2(
    env: ManagerBasedRLEnv,
    command_threshold: float,
    yaw_command_threshold: float,
    stop_transition_time: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    weight = 1.0 - gait_motion_weight(
        env, command_threshold, stop_transition_time, yaw_command_threshold=yaw_command_threshold
    )
    return joint_vel_l2(env, asset_cfg) * weight


def standing_feet_contact(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    command_threshold: float,
    yaw_command_threshold: float,
    stop_transition_time: float,
) -> torch.Tensor:
    force_z = env.scene.sensors[sensor_cfg.name].data.net_forces_w[:, sensor_cfg.body_ids, 2]
    weight = 1.0 - gait_motion_weight(
        env, command_threshold, stop_transition_time, yaw_command_threshold=yaw_command_threshold
    )
    return (force_z > 1.0).all(dim=1).float() * weight


def feet_x_distance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    recovery: bool = False,
    recovery_min_scale: float = 0.08,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    foot0 = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :] - asset.data.root_link_pos_w[:, :]
    foot1 = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :] - asset.data.root_link_pos_w[:, :]
    foot0_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), foot0)
    foot1_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), foot1)
    x_distance_b = torch.abs(foot0_b[:, 0] - foot1_b[:, 0])
    x_vel_flag = torch.abs(env.command_manager.get_command("base_velocity")[:, 0]) < 0.1
    cost = x_distance_b * x_vel_flag
    if recovery and _push_recovery_enabled(env):
        quiet = recovery_stability(env, asset_cfg)["relax_quiet"]
        standing = gait_motion_weight(env) == 0.0
        ms = float(recovery_min_scale)
        cost *= torch.where(standing, ms + (1.0 - ms) * quiet, 1.0)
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
    recovery_min_gap: float = 0.12,
    recovery_min_scale: float = 0.10,
) -> torch.Tensor:
    """稳态站立与直行保持宽站距；零速受扰期允许迈出侧跨与安全收步，但严禁双脚交叉/碰撞 (<12 cm)。"""
    asset = env.scene[asset_cfg.name]
    foot0 = asset.data.body_pos_w[:, asset_cfg.body_ids[0], :] - asset.data.root_link_pos_w[:, :]
    foot1 = asset.data.body_pos_w[:, asset_cfg.body_ids[1], :] - asset.data.root_link_pos_w[:, :]
    foot0_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), foot0)
    foot1_b = quat_apply(quat_conjugate(asset.data.root_link_quat_w[:, :]), foot1)
    y_vel_flag = torch.abs(env.command_manager.get_command("base_velocity")[:, 1]) < 0.1
    # body_ids=[R6, L6]: L6 (+y) minus R6 (-y) equals signed lateral separation; keep V2 sign check consistent:
    # foot0_b is R6 (-y), foot1_b is L6 (+y) -> foot1_b[:, 1] - foot0_b[:, 1] > 0!
    signed_gap = foot1_b[:, 1] - foot0_b[:, 1]
    use_shaped = (narrow_scale != 1.0) or (quad_scale != 0.0)
    if use_shaped:
        narrow = (threshold - signed_gap).clamp_min(0.0)
        wide = (signed_gap - threshold).clamp_min(0.0)
        narrow_cost = narrow_scale * (narrow + quad_scale * narrow.square())
        wide_cost = wide + quad_scale * wide.square()
        y_distance_b = narrow_cost + wide_cost
    else:
        y_distance_b = torch.abs(torch.abs(foot0_b[:, 1] - foot1_b[:, 1]) - threshold)
    cost = y_distance_b * y_vel_flag
    standing = gait_motion_weight(env) == 0.0
    quiet = None
    if recovery and _push_recovery_enabled(env):
        quiet = recovery_stability(env, asset_cfg)["relax_quiet"]
        ms = float(recovery_min_scale)
        relax = ms + (1.0 - ms) * quiet
        if use_shaped:
            # 将“安全区间内的收窄 [min_gap, threshold]”一同随 quiet 放宽；低于 min_gap 的碰撞交叉仍保留严罚
            safe_narrow = (threshold - signed_gap.clamp_min(float(recovery_min_gap))).clamp_min(0.0)
            cross_narrow = (float(recovery_min_gap) - signed_gap).clamp_min(0.0)
            safe_narrow_cost = narrow_scale * (safe_narrow + quad_scale * safe_narrow.square())
            cross_cost = narrow_scale * (cross_narrow + quad_scale * cross_narrow.square()) * 2.0
            relaxed = (relax * (wide_cost + safe_narrow_cost) + cross_cost) * y_vel_flag
        else:
            narrow_or_crossed = (float(recovery_min_gap) - signed_gap).clamp_min(0.0)
            relaxed = torch.maximum(relax * y_distance_b, narrow_or_crossed) * y_vel_flag
        cost = torch.where(standing, relaxed, cost)
    if sensor_cfg is not None and double_support_scale != 1.0:
        sensor = env.scene.sensors[sensor_cfg.name]
        fz = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2]
        both_contact = (fz > contact_force_threshold).all(dim=1)
        if recovery and quiet is not None:
            eff_ds = torch.where(standing, 1.0 + (float(double_support_scale) - 1.0) * quiet, float(double_support_scale))
        else:
            eff_ds = float(double_support_scale)
        cost = cost * torch.where(both_contact, eff_ds, 1.0)
    return cost


def flat_orientation_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    standing_scale: float = 1.0,
    moving_pitch_scale: float = 1.0,
    recovery: bool = False,
    recovery_min_scale: float = 0.5,
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    cost = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    if standing_scale == 1.0 and moving_pitch_scale == 1.0 and not recovery:
        return cost
    motion = gait_motion_weight(env)
    if recovery and _push_recovery_enabled(env):
        quiet = recovery_stability(env, asset_cfg)["relax_quiet"]
        eff_stand_scale = float(recovery_min_scale) + (float(standing_scale) - float(recovery_min_scale)) * quiet
    else:
        eff_stand_scale = float(standing_scale)
    cost = cost * (motion + eff_stand_scale * (1.0 - motion))
    if moving_pitch_scale == 1.0:
        return cost
    pitch_cost = torch.square(asset.data.projected_gravity_b[:, 0])
    return cost + (float(moving_pitch_scale) - 1.0) * pitch_cost * motion


def _get_leg_phases(env: ManagerBasedRLEnv):
    cycle_phase = get_phase(env)
    off_tensor = torch.tensor(env.cfg.gait.feet_offset, device=env.device).unsqueeze(0)
    return (cycle_phase + off_tensor) % 1.0


def feet_gait(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    moving_only: bool = False,
    command_threshold: float = 0.1,
    stop_transition_time: float = 0.0,
    yaw_command_threshold: float | None = None,
) -> torch.Tensor:
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    is_contact = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0
    leg_phases = _get_leg_phases(env)
    should_be_stance = leg_phases < env.cfg.gait.stance_ratio
    match = should_be_stance == is_contact
    reward = torch.mean(torch.where(match, 1.0, -0.5), dim=1)
    if moving_only:
        reward = reward * gait_motion_weight(
            env, command_threshold, stop_transition_time, yaw_command_threshold=yaw_command_threshold
        )
    return reward


def feet_slide(
    env, sensor_cfg: SceneEntityCfg, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0] > 1.0
    asset = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    return torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)


def feet_clearance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    target_height: float = 0.1,
    moving_only: bool = False,
    sensor_cfg: SceneEntityCfg | None = None,
    command_threshold: float = 0.1,
    foot_height_offset: float = 0.0475,
    stop_transition_time: float = 0.0,
    yaw_command_threshold: float | None = None,
    sigma_sq: float = 0.005,
    swing_only: bool = False,
    use_sole_min_z: bool = False,
    sole_points_xy: tuple[tuple[float, float], ...] = (
        (-0.0618, 0.0),
        (0.1441, 0.0),
        (0.041, 0.0455),
        (0.041, -0.0455),
    ),
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    feet_pos = asset.data.body_pos_w[:, asset_cfg.body_ids, :]
    if use_sole_min_z:
        foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
        cache_key = (sole_points_xy, float(foot_height_offset), str(feet_pos.device), feet_pos.dtype)
        cache = getattr(env, "_sole_pts_cache", None)
        if cache is None:
            cache = env._sole_pts_cache = {}
        local_pts = cache.get(cache_key)
        if local_pts is None:
            local_pts = torch.tensor(
                [(x, y, -float(foot_height_offset)) for x, y in sole_points_xy],
                device=feet_pos.device,
                dtype=feet_pos.dtype,
            )
            cache[cache_key] = local_pts
        n_envs, n_feet = feet_pos.shape[0], feet_pos.shape[1]
        n_pts = local_pts.shape[0]
        world_offsets = quat_apply(
            foot_quat.unsqueeze(2).expand(n_envs, n_feet, n_pts, 4),
            local_pts.view(1, 1, n_pts, 3).expand(n_envs, n_feet, n_pts, 3),
        )
        feet_pos_z = (feet_pos[:, :, 2:3] + world_offsets[:, :, :, 2]).amin(dim=-1)
    else:
        feet_pos_z = feet_pos[:, :, 2] - foot_height_offset
    if sensor_cfg is not None:
        ray_hits = env.scene.sensors[sensor_cfg.name].data.ray_hits_w
        dist = torch.cdist(feet_pos[:, :, :2], ray_hits[:, :, :2])
        ground_z = torch.gather(ray_hits[:, :, 2], 1, dist.argmin(dim=-1))
        feet_pos_z = feet_pos_z - torch.nan_to_num(ground_z, nan=0.0, posinf=0.0, neginf=0.0)
    leg_phases = _get_leg_phases(env)
    swing_duration = 1.0 - env.cfg.gait.stance_ratio
    in_swing = leg_phases > env.cfg.gait.stance_ratio
    swing_progress = torch.zeros_like(leg_phases)
    swing_progress[in_swing] = (leg_phases[in_swing] - env.cfg.gait.stance_ratio) / swing_duration
    if swing_only:
        desired_z = target_height * torch.sin(swing_progress * torch.pi)
        shortfall = torch.clamp(desired_z - feet_pos_z, min=0.0)
        reward = (torch.exp(-(shortfall ** 2) / sigma_sq) * in_swing.float()).sum(dim=1)
    else:
        weight = torch.sin(swing_progress * torch.pi) ** 2
        shortfall = torch.clamp(target_height - feet_pos_z, min=0.0)
        reward = torch.exp(-weight * (shortfall ** 2) / sigma_sq).mean(dim=1)
    if moving_only:
        reward = reward * gait_motion_weight(
            env, command_threshold, stop_transition_time, yaw_command_threshold=yaw_command_threshold
        )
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
    recovery: bool = False,
    recovery_contact_pitch_scale: float | None = None,
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    foot_quat = asset.data.body_quat_w[:, asset_cfg.body_ids, :]
    gravity_dir_w = torch.tensor([0.0, 0.0, -1.0], device=env.device).repeat(env.num_envs, 2, 1)
    gravity_b = quat_apply_inverse(foot_quat, gravity_dir_w)
    roll_error = torch.square(gravity_b[:, :, 1])
    pitch_error = torch.square(gravity_b[:, :, 0])
    if sensor_cfg is not None and contact_pitch_scale is not None:
        sensor = env.scene.sensors[sensor_cfg.name]
        in_contact = sensor.data.net_forces_w[:, sensor_cfg.body_ids, 2] > contact_force_threshold
        if recovery and recovery_contact_pitch_scale is not None and _push_recovery_enabled(env):
            quiet = recovery_stability(env)["relax_quiet"]
            standing = gait_motion_weight(env) == 0.0
            eff_contact_pitch = torch.where(
                standing,
                float(recovery_contact_pitch_scale)
                + (float(contact_pitch_scale) - float(recovery_contact_pitch_scale)) * quiet,
                float(contact_pitch_scale),
            ).unsqueeze(1)
        else:
            eff_contact_pitch = float(contact_pitch_scale)
        p_scale = torch.where(in_contact, eff_contact_pitch, float(pitch_scale))
        return torch.sum(roll_error + p_scale * pitch_error, dim=1)
    return torch.sum(roll_error + pitch_scale * pitch_error, dim=1)


def base_yaw_no_command_l2(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_rate: float | None = None,
    recovery: bool = False,
    recovery_min_scale: float = 1.0,
) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    command = env.command_manager.get_command("base_velocity")
    wz = asset.data.root_ang_vel_b[:, 2]
    if max_rate is not None:
        wz = wz.clamp(-float(max_rate), float(max_rate))
    cost = wz.square() * (command[:, 2].abs() < 0.1)
    if recovery and recovery_min_scale != 1.0 and _push_recovery_enabled(env):
        quiet = recovery_stability(env)["relax_quiet"]
        standing = gait_motion_weight(env) == 0.0
        scale = float(recovery_min_scale) + (1.0 - float(recovery_min_scale)) * quiet
        cost = torch.where(standing, cost * scale, cost)
    return cost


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
    asset = env.scene[asset_cfg.name]
    sensor = env.scene.sensors[sensor_cfg.name]
    normal_force = sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    vertical_force = normal_force[..., 2]
    contact_weight = ((vertical_force - min_force) / (full_force - min_force)).clamp(0.0, 1.0)
    normal = normal_force / torch.linalg.vector_norm(normal_force, dim=-1, keepdim=True).clamp_min(1e-6)
    yaw_rate = (asset.data.body_ang_vel_w[:, asset_cfg.body_ids, :] * normal).sum(dim=-1)
    if max_rate is not None:
        yaw_rate = yaw_rate.clamp(-float(max_rate), float(max_rate))
    cost = (contact_weight * yaw_rate.square()).sum(dim=1)
    if no_yaw_cmd_scale != 1.0:
        yaw_cmd = env.command_manager.get_command("base_velocity")[:, 2]
        scale = torch.where(yaw_cmd.abs() < yaw_cmd_threshold, float(no_yaw_cmd_scale), 1.0)
        cost = cost * scale
    return cost


# ==================== 新增 3 项零速抗推补步核心奖励（仅 0 速起效） ====================


def recovery_cp_capture_cost(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """仅 0 速且处于外推/失衡恢复窗内起效：惩罚人类超前刹停捕获点 xi_brake 越出全双足包络的距离。

    - 引导摆动脚不仅追上 CP，而且顺势多跨 3.5-4.5 cm 产生干脆制动冲量，2-3 步内彻底消力停稳；
    - 无外力静站时 in_recovery_window=False -> 恒为 0，绝不引诱静站重心偏置。
    """
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env, asset_cfg)
    active = ((gait_motion_weight(env) == 0.0) & st["in_recovery_window"]).float()
    d_b = st["d_cp_braking_all_feet"]
    cost = d_b + 6.0 * d_b.square()
    return cost * active


def recovery_gait_contact(
    env: ManagerBasedRLEnv,
    swing_start_s: float = 0.02,
    swing_end_s: float = 0.19,
    max_post_push_steps: int = 3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """训练期闭环特权补步接触节拍（撤力后超过 max_post_push_steps 步立即关闭正激励，防碎步拖沓）。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env, asset_cfg)
    ctrl = getattr(env, "_standing_push", None)
    over_budget = (
        (~st["is_push_active"]) & (ctrl.trial_post_push_steps >= int(max_post_push_steps))
        if ctrl is not None
        else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    )
    active = (gait_motion_weight(env) == 0.0) & (~env.termination_manager.terminated) & st["rec_gait_active"] & (~over_budget)
    if not active.any():
        return torch.zeros(env.num_envs, device=env.device)

    timer = env._rec_step_timer
    swing_leg = env._rec_swing_leg  # 0=R, 1=L
    in_swing_win = (timer >= float(swing_start_s)) & (timer <= float(swing_end_s))
    should_be_stance = torch.ones((env.num_envs, 2), dtype=torch.bool, device=env.device)
    ar = torch.arange(env.num_envs, device=env.device)
    should_be_stance[ar, swing_leg] = ~in_swing_win

    match = should_be_stance == st["in_contact"]
    rew = torch.where(match, 1.0, -0.5).mean(dim=1)
    return torch.where(active, rew, 0.0)


def recovery_step_clearance(
    env: ManagerBasedRLEnv,
    target_height: float = 0.036,
    overshoot_height: float = 0.052,
    sigma_sq: float = 0.0004,
    swing_start_s: float = 0.02,
    swing_end_s: float = 0.19,
    max_post_push_steps: int = 3,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """训练期闭环特权补步抬脚弧线与超前刹停点 xi_brake 方向引导（撤力超过步数预算立即静音）。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env, asset_cfg)
    timer = getattr(env, "_rec_step_timer", None)
    swing_leg = getattr(env, "_rec_swing_leg", None)
    if timer is None or swing_leg is None:
        return torch.zeros(env.num_envs, device=env.device)
    ctrl = getattr(env, "_standing_push", None)
    over_budget = (
        (~st["is_push_active"]) & (ctrl.trial_post_push_steps >= int(max_post_push_steps))
        if ctrl is not None
        else torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    )
    in_swing_win = (timer >= float(swing_start_s)) & (timer <= float(swing_end_s))
    active = (
        (gait_motion_weight(env) == 0.0)
        & (~env.termination_manager.terminated)
        & st["rec_gait_active"]
        & (~over_budget)
        & in_swing_win
    )
    if not active.any():
        return torch.zeros(env.num_envs, device=env.device)

    ar = torch.arange(env.num_envs, device=env.device)
    swing_prog = ((timer - float(swing_start_s)) / max(1e-4, float(swing_end_s) - float(swing_start_s))).clamp(0.0, 1.0)
    desired_z = float(target_height) * torch.sin(swing_prog * math.pi)
    swing_z = st["sole_min_z"][ar, swing_leg]
    # 双向约束抬脚高度：防拖地（shortfall），同时抑制过高高抬腿（overshoot）
    shortfall = (desired_z - swing_z).clamp_min(0.0)
    overshoot = (swing_z - float(overshoot_height)).clamp_min(0.0)
    lift_score = torch.exp(-(shortfall.square() + 1.0 * overshoot.square()) / float(sigma_sq))

    to_xi = st["xi_brake_w"] - st["foot_center_w_xy"][ar, swing_leg]
    to_xi_dir = to_xi / to_xi.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    dir_vel = (st["foot_vel_w_xy"][ar, swing_leg] * to_xi_dir).sum(dim=-1)
    # 若超前刹停点仍在脚外则强引导朝外力/运动方向果断跨大步；已覆盖则平稳落脚
    cp_far = (st["d_cp_braking_all_feet"] > 0.012).float()
    dir_factor = torch.where(cp_far > 0.5, 0.25 + 0.75 * (dir_vel / 0.7).clamp(0.0, 1.0), torch.ones_like(dir_vel))
    return torch.where(active, lift_score * dir_factor, 0.0)


def recovery_success_bonus(env: ManagerBasedRLEnv) -> torch.Tensor:
    """按补步效率分级的一次性抗推成功奖励：瞬推 <=2 步给 1.6x 大奖、3 步 1.0x、>=4 步仅 0.25x；持续推给 1.2x。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    controller = getattr(env, "_standing_push", None)
    if controller is None or not hasattr(controller, "just_succeeded"):
        return torch.zeros(env.num_envs, device=env.device)
    ok = controller.just_succeeded & (~env.termination_manager.terminated)
    if not ok.any():
        return torch.zeros(env.num_envs, device=env.device)
    steps = controller.last_success_steps
    is_sus = controller.last_success_mode == 1
    imp_mult = torch.where(
        steps <= 2,
        torch.full((env.num_envs,), 1.6, device=env.device),
        torch.where(steps == 3, torch.ones(env.num_envs, device=env.device), torch.full((env.num_envs,), 0.25, device=env.device)),
    )
    mult = torch.where(is_sus, torch.full((env.num_envs,), 1.2, device=env.device), imp_mult)
    return ok.float() * mult


def recovery_extra_steps_penalty(
    env: ManagerBasedRLEnv, max_post_push_steps: int = 3,
) -> torch.Tensor:
    """撤力后多余碎步惩罚：瞬推/松手后允许 1-3 步干脆停稳（0 惩罚），第 4 步起按超出步数惩罚，杜绝原地倒腾。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    ctrl = getattr(env, "_standing_push", None)
    if ctrl is None or not hasattr(ctrl, "trial_post_push_steps"):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env)
    active = (gait_motion_weight(env) == 0.0) & st["in_recovery_window"] & (~st["is_push_active"])
    excess = (ctrl.trial_post_push_steps - int(max_post_push_steps)).clamp(0, 4).float()
    return excess * active.float()


def recovery_excess_speed_l2(
    env: ManagerBasedRLEnv,
    speed_cap: float = 0.55,
    push_speed_cap: float | None = None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """持续推拉软限速阻尼：施力期允许顺势连走泄力（<=push_speed_cap），撤力后迅速收紧至 speed_cap 刹停。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env, asset_cfg)
    active = ((gait_motion_weight(env) == 0.0) & st["in_recovery_window"]).float()
    if push_speed_cap is not None:
        cap = torch.where(
            st["is_push_active"],
            torch.full_like(st["speed"], float(push_speed_cap)),
            torch.full_like(st["speed"], float(speed_cap)),
        )
    else:
        cap = float(speed_cap)
    excess = (st["speed"] - cap).clamp_min(0.0)
    return excess.square() * active


def recovery_double_flight_penalty(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """仅 0 速起效：惩罚零速站立受推时的双脚同时腾空，忽略 reset 首 8 步从空落地的正常滞空。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env, asset_cfg)
    standing = gait_motion_weight(env) == 0.0
    settled_spawn = env.episode_length_buf > 8
    return (standing & settled_spawn & st["double_flight"]).float()


def recovery_joint_vel_excess_l2(
    env: ManagerBasedRLEnv,
    vel_limit: float = 4.2,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=[".*1", ".*2", ".*3", ".*4", ".*5"]),
) -> torch.Tensor:
    """仅 0 速受推恢复窗内起效：惩罚大电机转速超过实机反电动势安全裕度（4.2 rad/s），防止撞 5.5-5.97 rad/s 转速墙。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env)
    active = ((gait_motion_weight(env) == 0.0) & st["in_recovery_window"]).float()
    asset: Articulation = env.scene[asset_cfg.name]
    excess = (asset.data.joint_vel[:, asset_cfg.joint_ids].abs() - float(vel_limit)).clamp_min(0.0)
    return torch.sum(excess.square(), dim=1) * active


def recovery_knee_max_pos_l2(
    env: ManagerBasedRLEnv,
    max_angle: float = 0.82,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", joint_names=[".*4"]),
) -> torch.Tensor:
    """仅 0 速受推恢复窗内起效：限制补步最大屈膝角（<=0.82 rad），杜绝 1.0-1.3 rad 暴力高抬腿触发自激震荡。"""
    if not _push_recovery_enabled(env):
        return torch.zeros(env.num_envs, device=env.device)
    st = recovery_stability(env)
    active = ((gait_motion_weight(env) == 0.0) & st["in_recovery_window"]).float()
    asset: Articulation = env.scene[asset_cfg.name]
    excess = (asset.data.joint_pos[:, asset_cfg.joint_ids] - float(max_angle)).clamp_min(0.0)
    return torch.sum(excess.square(), dim=1) * active

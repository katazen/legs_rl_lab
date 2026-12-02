"""Left-right symmetry augmentation for W1196 V2 push-recovery policy.

Walk and quiet-standing samples retain full sagittal symmetry augmentation and mirror
loss (`mirror_loss_coeff=4.0`). During disturbed zero-command standing (push / stumble /
mid-step asymmetry), symmetry breaking is permitted by substituting identity rows for
the augmented slot so PPO neither suppresses directional stepping nor creates mirror-loss
conflicting gradients.
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

__all__ = ["compute_symmetric_states"]

_HISTORY = 10

_JOINT_SIGN_1_6 = [1.0, -1.0, -1.0, 1.0, 1.0, -1.0]
_J_PERM = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]
_J_SIGN = [s for s in _JOINT_SIGN_1_6 for _ in range(2)]

_ANG = ([0, 1, 2], [-1.0, 1.0, -1.0])
_GRAV = ([0, 1, 2], [1.0, -1.0, 1.0])
_LIN = ([0, 1, 2], [1.0, -1.0, 1.0])
_CMD = ([0, 1, 2], [1.0, -1.0, -1.0])
_JNT = (_J_PERM, _J_SIGN)
_GAIT = ([0, 1], [-1.0, -1.0])
_EXTF = ([0, 1, 2, 3, 4], [1.0, -1.0, 1.0, 1.0, 1.0])  # [ax_b, ay_b, az_b, h_app, is_push] -> flip ay_b

_TERMS = {
    "policy": [
        (3, *_ANG),    # base_ang_vel (scale 0.2)
        (3, *_GRAV),   # projected_gravity
        (3, *_CMD),    # velocity_commands
        (12, *_JNT),   # joint_pos_rel
        (12, *_JNT),   # joint_vel_rel (scale 0.05)
        (12, *_JNT),   # last_action
        (2, *_GAIT),   # gait_phase
    ],
    "critic": [
        (3, *_LIN),    # base_lin_vel (scale 1.0)
        (3, *_ANG),    # base_ang_vel (scale 0.2)
        (3, *_GRAV),   # projected_gravity
        (3, *_CMD),    # velocity_commands
        (12, *_JNT),   # joint_pos_rel
        (12, *_JNT),   # joint_vel_rel (scale 0.05)
        (12, *_JNT),   # joint_effort (scale 0.01)
        (12, *_JNT),   # last_action
        (2, *_GAIT),   # gait_phase
    ],
}

_CACHE: dict = {}
_TENSOR_CACHE: dict = {}
# 缓存最近一次 obs 调用生成的站立受扰掩码，供紧随其后的 mirror_loss(obs=None, actions=...) 使用
_LAST_SKIP_MASK: torch.Tensor | None = None


def _term_history(term) -> int:
    return term[3] if len(term) > 3 else _HISTORY


def _mirror_maps(obs_type: str, obs_dim: int, device: torch.device):
    key = (obs_type, obs_dim, device)
    if key in _CACHE:
        return _CACHE[key]
    base_terms = _TERMS[obs_type]
    body_terms_flat = [(*term, 15) for term in base_terms]
    body_terms_with_extf = [(*term, 15) for term in (*base_terms, (5, *_EXTF))]
    candidates = [base_terms, body_terms_flat, body_terms_with_extf]
    expected = [sum(t[0] * _term_history(t) for t in terms) for terms in candidates]
    if obs_dim not in expected:
        raise ValueError(
            f"symmetry: {obs_type} obs dim {obs_dim} not in expected {expected}. "
            f"Observation layout changed; update flat_v2_push/mdp/symmetry.py."
        )
    terms = candidates[expected.index(obs_dim)]
    perm, sign = [], []
    off = 0
    for term in terms:
        d, p, s = term[0], term[1], term[2]
        history = _term_history(term)
        for f in range(history):
            base = off + f * d
            perm.extend(base + p[j] for j in range(d))
            sign.extend(s)
        off += d * history
    perm_t = torch.tensor(perm, dtype=torch.long, device=device)
    sign_t = torch.tensor(sign, dtype=torch.float, device=device)
    _CACHE[key] = (perm_t, sign_t)
    return perm_t, sign_t


def _joint_mirror_consts(device: torch.device):
    if device not in _TENSOR_CACHE:
        _TENSOR_CACHE[device] = (
            torch.tensor(_J_PERM, dtype=torch.long, device=device),
            torch.tensor(_J_SIGN, dtype=torch.float, device=device),
        )
    return _TENSOR_CACHE[device]


def _standing_disturbed_mask(obs) -> torch.Tensor | None:
    """从 critic (无噪声真值) 或 policy 最新帧识别『零速指令且正在受扰/跨步』样本。"""
    if "critic" in obs.keys() and obs["critic"].shape[1] in (930, 1005):
        # critic 930D/1005D: 前 930D 布局完全一致，每个 term 为 15 帧展平 [frame0(最老) .. frame14(最新)]
        c = obs["critic"]
        lin_vel_xy = c[:, 42:44]
        ang_vel_xy = c[:, 87:89] * 5.0
        grav_xy = c[:, 132:134]
        cmd = c[:, 177:180]
        q_rel = c[:, 348:360]

        j_perm, j_sign = _joint_mirror_consts(c.device)
        q_mir = q_rel[:, j_perm] * j_sign
        lr_asym = (q_rel - q_mir).abs().amax(dim=-1)

        standing = cmd.norm(dim=-1) <= 0.05
        disturbed = (
            (lin_vel_xy.norm(dim=-1) > 0.03)
            | (grav_xy.norm(dim=-1) > 0.025)
            | (ang_vel_xy.norm(dim=-1) > 0.10)
            | (lr_asym > 0.04)
        )
        return standing & disturbed

    if "policy" in obs.keys() and obs["policy"].shape[1] in (705, 780):
        # policy 705D/780D 回退路径: 前 705D 布局完全一致
        p = obs["policy"]
        ang_vel_xy = p[:, 42:44] * 5.0
        grav_xy = p[:, 87:89]
        cmd = p[:, 132:135]
        q_rel = p[:, 303:315]

        j_perm, j_sign = _joint_mirror_consts(p.device)
        q_mir = q_rel[:, j_perm] * j_sign
        lr_asym = (q_rel - q_mir).abs().amax(dim=-1)

        standing = cmd.norm(dim=-1) <= 0.05
        disturbed = (
            (grav_xy.norm(dim=-1) > 0.09)
            | (ang_vel_xy.norm(dim=-1) > 0.35)
            | (lr_asym > 0.12)
        )
        return standing & disturbed

    return None


@torch.no_grad()
def compute_symmetric_states(
    env: "ManagerBasedRLEnv" = None,
    obs=None,
    actions: torch.Tensor | None = None,
):
    """Append left-right mirror sample (2x batch), skipping mirror when standing & disturbed."""
    global _LAST_SKIP_MASK

    skip_enabled = True
    if env is not None:
        pr = getattr(getattr(env, "cfg", None), "push_recovery", None)
        if pr is not None:
            skip_enabled = bool(getattr(pr, "symmetry_skip_disturbed", True))

    skip_mask = None
    if not skip_enabled:
        _LAST_SKIP_MASK = None
    elif obs is not None:
        skip_mask = _standing_disturbed_mask(obs)
        _LAST_SKIP_MASK = skip_mask
    elif actions is not None and _LAST_SKIP_MASK is not None:
        if _LAST_SKIP_MASK.shape == (actions.shape[0],) and _LAST_SKIP_MASK.device == actions.device:
            skip_mask = _LAST_SKIP_MASK

    obs_aug = None
    if obs is not None:
        batch = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            if group not in _TERMS:
                continue
            g = obs[group]
            perm, sign = _mirror_maps(group, g.shape[1], g.device)
            mirrored = g[:, perm] * sign
            if skip_mask is not None and skip_mask.any():
                mirrored = torch.where(skip_mask.unsqueeze(-1), g, mirrored)
            obs_aug[group][:batch] = g
            obs_aug[group][batch : 2 * batch] = mirrored

    act_aug = None
    if actions is not None:
        j_perm, j_sign = _joint_mirror_consts(actions.device)
        act_mirror = actions[:, j_perm] * j_sign
        if skip_mask is not None and skip_mask.shape == (actions.shape[0],) and skip_mask.any():
            act_mirror = torch.where(skip_mask.unsqueeze(-1), actions, act_mirror)
        act_aug = torch.cat([actions, act_mirror], dim=0)

    return obs_aug, act_aug

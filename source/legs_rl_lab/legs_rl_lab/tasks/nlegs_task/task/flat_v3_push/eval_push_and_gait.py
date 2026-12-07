"""Comprehensive headless MuJoCo benchmark for W1196 walking + push/pull recovery stepping.

Reuses the exact physics, PD, actuator delay, joint-vel LPF, and command_gate logic from
sim2sim_body.py and evaluates 6 suites:
  1. Quiet Standing (20 s, 0 N)
  2. 8-Direction Impulse Push (15, 25, 35, 50, 65 N x 0.20 s at base + [0, 0, 0.12] m)
  3. 4-Direction Sustained Push/Pull Drag (20, 30, 40 N x 1.20 s + 3.0 s release)
  4. Walking Regression Suite (fwd, bwd, lat, yaw, diag, stop-and-go)
  5. Mid-Walk Push Disturbance (vx=+0.40 m/s hit by 35 N x 0.20 s fwd/bwd/left/right)
  6. Sim2Real DR Stress Check (±1.5 deg J5/J6 bias + ±1.5 cm base CoM shift)

Usage:
  /home/woan/miniconda3/envs/unitree_lab/bin/python .../eval_push_and_gait.py \
      --run logs/rsl_rl/nlegs_body_flat_v2_push/<run_name> \
      --baseline logs/rsl_rl/nlegs_body_flat/2026-11-26_08-20-33_w1196_flat_v2_scratch \
      --out outputs/push_v2_eval.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np
import torch

_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

import sim2sim_body as sb  # noqa: E402


_SOLE_HULL_LOCAL = np.array(
    [
        [-0.0618, -0.0108, -0.0475],
        [-0.0618, 0.0108, -0.0475],
        [-0.0501, -0.0305, -0.0475],
        [-0.0501, 0.0305, -0.0475],
        [-0.0182, -0.0455, -0.0475],
        [-0.0182, 0.0455, -0.0475],
        [0.1005, -0.0455, -0.0475],
        [0.1005, 0.0455, -0.0475],
        [0.1324, -0.0305, -0.0475],
        [0.1324, 0.0305, -0.0475],
        [0.1441, -0.0108, -0.0475],
        [0.1441, 0.0108, -0.0475],
    ],
    dtype=np.float64,
)

_DIR_VECTORS = {
    "fwd": (1.0, 0.0),
    "bwd": (-1.0, 0.0),
    "left": (0.0, 1.0),
    "right": (0.0, -1.0),
    "fwd_left": (math.sqrt(0.5), math.sqrt(0.5)),
    "fwd_right": (math.sqrt(0.5), -math.sqrt(0.5)),
    "bwd_left": (-math.sqrt(0.5), math.sqrt(0.5)),
    "bwd_right": (-math.sqrt(0.5), -math.sqrt(0.5)),
}


def resolve_run_dir(spec: str) -> str:
    p = Path(spec).expanduser()
    if p.is_dir():
        return str(p.resolve())
    p2 = Path(sb._REPO_ROOT) / spec
    if p2.is_dir():
        return str(p2.resolve())
    p3 = Path(sb.LOGS_ROOT) / spec
    if p3.is_dir():
        return str(p3.resolve())
    raise FileNotFoundError(f"找不到 run 目录: {spec}")


_RUNNER_CACHE: dict = {}


def make_runner(run_dir: str, seed: int = 0, zero_offset: dict | None = None, com_offset_xy: tuple[float, float] = (0.0, 0.0)):
    torch.set_num_threads(1)
    np.random.seed(seed)
    if run_dir not in _RUNNER_CACHE:
        cfg = sb.load_config(run_dir)
        runner = sb.BodyFlatRunner(
            cfg,
            show_viewer=False,
            save_data=False,
            stop_transition_time=0.5,
            vel_lpf_tau=0.016,
        )
        runner._base_body_ipos = runner.model.body_ipos[runner.base_body_id].copy()
        runner.foot_ids = [
            mujoco.mj_name2id(runner.model, mujoco.mjtObj.mjOBJ_BODY, n)
            for n in ("Link_R6", "Link_L6")
        ]
        runner.j6_sdk_ids = [cfg.short_joint_names.index("R6"), cfg.short_joint_names.index("L6")]
        runner.j3_sdk_ids = [cfg.short_joint_names.index("R3"), cfg.short_joint_names.index("L3")]
        _RUNNER_CACHE[run_dir] = runner
    else:
        runner = _RUNNER_CACHE[run_dir]
        cfg = runner.cfg

    runner.model.body_ipos[runner.base_body_id] = runner._base_body_ipos.copy()
    if com_offset_xy != (0.0, 0.0):
        runner.model.body_ipos[runner.base_body_id, 0] += com_offset_xy[0]
        runner.model.body_ipos[runner.base_body_id, 1] += com_offset_xy[1]

    mujoco.mj_resetData(runner.model, runner.data)
    runner.data.qpos[runner.base_qpos_adr : runner.base_qpos_adr + 3] = cfg.base_pos
    runner.data.qpos[runner.base_qpos_adr + 3 : runner.base_qpos_adr + 7] = cfg.base_quat
    runner.data.qpos[runner.qpos_adr] = cfg.default_sdk
    runner.data.qfrc_applied[:] = 0.0
    mujoco.mj_forward(runner.model, runner.data)

    if zero_offset:
        runner.zero_offset = np.array(
            [zero_offset.get(name, 0.0) for name in cfg.short_joint_names],
            dtype=np.float32,
        )
    else:
        runner.zero_offset = np.zeros(len(cfg.joint_names), dtype=np.float32)

    runner.latency = sb.ActuatorLatency(cfg.actuators, len(cfg.joint_names), announce=False)
    runner.history = sb.TermGroupedHistory(cfg.observations)
    runner.last_action[:] = 0.0
    runner.command[:] = 0.0
    runner.episode_step = 0
    runner._gait_last_motion_time = -np.inf
    runner._gait_last_step = -1
    runner._t4_gait_state = None
    runner.last_torque[:] = 0.0
    runner._qd_filt[:] = runner.data.qvel[runner.dof_adr].astype(np.float32)
    return runner


def read_feet_state(runner):
    """返回 fz [R, L], sole_min_z [R, L], foot_xy (2, 2)."""
    fz = np.zeros(2, dtype=np.float64)
    buf = np.zeros(6, dtype=np.float64)
    for ci in range(runner.data.ncon):
        con = runner.data.contact[ci]
        b1 = runner.model.geom_bodyid[con.geom1]
        b2 = runner.model.geom_bodyid[con.geom2]
        for k, b in enumerate(runner.foot_ids):
            if b1 == b or b2 == b:
                mujoco.mj_contactForce(runner.model, runner.data, ci, buf)
                wforce = con.frame.reshape(3, 3).T @ buf[0:3]
                sign = 1.0 if b2 == b else -1.0
                fz[k] += float(sign * wforce[2])
                break
    sole_min_z = np.zeros(2, dtype=np.float64)
    foot_xy = np.zeros((2, 2), dtype=np.float64)
    for k, b in enumerate(runner.foot_ids):
        xpos = runner.data.xpos[b]
        xmat = runner.data.xmat[b].reshape(3, 3)
        pts_w = xpos[None, :] + _SOLE_HULL_LOCAL @ xmat.T
        sole_min_z[k] = float(pts_w[:, 2].min())
        foot_xy[k] = pts_w[:, :2].mean(axis=0)
    return fz, sole_min_z, foot_xy


def read_rpy_vel(runner):
    quat = runner.data.qpos[runner.base_qpos_adr + 3 : runner.base_qpos_adr + 7]
    g = sb.gravity_from_quat(quat)
    roll = float(math.atan2(-g[1], -g[2]))
    pitch = float(math.asin(np.clip(g[0], -1.0, 1.0)))
    yaw = sb.yaw_from_quat(quat)
    base_pos = runner.data.xpos[runner.base_body_id].copy()
    v_w = runner.data.qvel[runner.base_dof_adr : runner.base_dof_adr + 3].copy()
    w_w = runner.data.qvel[runner.base_dof_adr + 3 : runner.base_dof_adr + 6].copy()
    cy, sy = math.cos(yaw), math.sin(yaw)
    vx_b = cy * v_w[0] + sy * v_w[1]
    vy_b = -sy * v_w[0] + cy * v_w[1]
    wz = float(w_w[2])
    return roll, pitch, yaw, base_pos, np.array([vx_b, vy_b, wz], dtype=np.float64), v_w


def rollout_episode(
    run_dir: str,
    duration_s: float,
    cmd_fn,
    force_fn=None,
    seed: int = 0,
    zero_offset: dict | None = None,
    com_offset_xy: tuple[float, float] = (0.0, 0.0),
    force_height_m: float = 0.12,
    dc_vlim_override: float | None = None,
    friction_override: float | None = None,
):
    runner = make_runner(run_dir, seed=seed, zero_offset=zero_offset, com_offset_xy=com_offset_xy)
    if friction_override is not None:
        runner.model.geom_friction[:, 0] = float(friction_override)
    if dc_vlim_override is not None:
        # Override legs actuator to DC motor back-EMF envelope at specified no-load speed (e.g. 5.0 rad/s weak battery)
        for group in runner.cfg.actuators:
            if group.name == "legs":
                group.torque_model = "dc_motor"
                group.velocity_limit = np.full_like(group.velocity_limit, float(dc_vlim_override))
                if group.saturation_effort is None:
                    group.saturation_effort = np.full_like(group.effort_limit, 55.0)
    n_steps = int(round(duration_s / runner.cfg.step_dt))
    fell = False
    fall_t = None

    rolls, pitches, heights = [], [], []
    cmd_hist, vel_b_hist, v_w_hist = [], [], []
    base_xy_hist = []
    fz_hist, sole_z_hist, foot_xy_hist = [], [], []
    q_hist, qd_hist, target_hist, tau_hist = [], [], [], []

    # Settle first 0.5 s gently if standing? Caller handles exact timing via cmd_fn(t) / force_fn(t)
    for step in range(n_steps):
        t = step * runner.cfg.step_dt
        runner.command[:] = np.asarray(cmd_fn(t), dtype=np.float32)
        action = runner._infer()
        target_sdk = runner._target_sdk(action)

        f_w = np.zeros(3, dtype=np.float64) if force_fn is None else np.asarray(force_fn(t), dtype=np.float64)
        has_force = np.any(f_w != 0.0)
        z_tau = np.zeros(3, dtype=np.float64)

        for _ in range(runner.cfg.decimation):
            delayed_target = runner.latency.process(target_sdk)
            runner.last_torque[:] = runner._torque(delayed_target)
            runner.data.ctrl[runner.actuator_ids] = runner.last_torque
            runner.data.qfrc_applied[:] = 0.0
            if has_force:
                pt = runner.data.xpos[runner.base_body_id] + np.array([0.0, 0.0, force_height_m])
                mujoco.mj_applyFT(runner.model, runner.data, f_w, z_tau, pt, runner.base_body_id, runner.data.qfrc_applied)
            mujoco.mj_step(runner.model, runner.data)
            qd_phys = runner.data.qvel[runner.dof_adr].astype(np.float32)
            runner._qd_filt += runner._qd_lpf_alpha * (qd_phys - runner._qd_filt)

        runner.episode_step += 1
        roll, pitch, yaw, base_pos, vel_b, v_w = read_rpy_vel(runner)
        fz, sole_z, foot_xy = read_feet_state(runner)
        min_foot_z = min(runner.data.xpos[b][2] for b in runner.foot_ids)
        if abs(roll) > 0.9 or abs(pitch) > 0.9 or (base_pos[2] - min_foot_z) < 0.16:
            fell = True
            fall_t = t
            break

        rolls.append(roll)
        pitches.append(pitch)
        heights.append(base_pos[2])
        base_xy_hist.append(base_pos[:2])
        cmd_hist.append(runner.command.copy())
        vel_b_hist.append(vel_b)
        v_w_hist.append(v_w[:2])
        fz_hist.append(fz)
        sole_z_hist.append(sole_z)
        foot_xy_hist.append(foot_xy)
        q_hist.append(runner.data.qpos[runner.qpos_adr].copy())
        qd_hist.append(runner.data.qvel[runner.dof_adr].copy())
        target_hist.append(target_sdk.copy())
        tau_hist.append(runner.last_torque.copy())

    runner.data.qfrc_applied[:] = 0.0
    return {
        "runner": runner,
        "dt": runner.cfg.step_dt,
        "fell": fell,
        "fall_t": fall_t,
        "rolls": np.asarray(rolls),
        "pitches": np.asarray(pitches),
        "heights": np.asarray(heights),
        "base_xy": np.asarray(base_xy_hist),
        "cmd": np.asarray(cmd_hist),
        "vel_b": np.asarray(vel_b_hist),
        "v_w": np.asarray(v_w_hist),
        "fz": np.asarray(fz_hist),
        "sole_z": np.asarray(sole_z_hist),
        "foot_xy": np.asarray(foot_xy_hist),
        "q": np.asarray(q_hist),
        "qd": np.asarray(qd_hist),
        "target": np.asarray(target_hist),
        "tau": np.asarray(tau_hist),
    }


def analyze_steps(res, t_start: float, t_end: float | None = None):
    """Detect airborne swing steps & double-flight duration inside [t_start, t_end]."""
    dt = res["dt"]
    fz = res["fz"]
    sole_z = res["sole_z"]
    foot_xy = res["foot_xy"]
    n = len(fz)
    i0 = max(0, int(round(t_start / dt)))
    i1 = n if t_end is None else min(n, int(round(t_end / dt)))
    if i1 <= i0:
        return {"events": [], "steps_15_6": 0, "steps_20_8": 0, "max_clear_mm": 0.0, "max_disp_cm": 0.0,
                "double_flight_s": 0.0, "max_double_flight_s": 0.0}

    df_mask = (fz[i0:i1, 0] < 2.0) & (fz[i0:i1, 1] < 2.0)
    df_total_s = float(df_mask.sum() * dt)
    max_df = 0
    cur = 0
    for v in df_mask:
        cur = cur + 1 if v else 0
        if cur > max_df:
            max_df = cur
    max_df_s = float(max_df * dt)

    events = []
    for k, side in enumerate(("R", "L")):
        in_c = fz[i0:i1, k] > 5.0
        swing = False
        s_idx = 0
        for j in range(len(in_c)):
            if not in_c[j] and not swing:
                swing = True
                s_idx = j
            elif (in_c[j] or j == len(in_c) - 1) and swing:
                swing = False
                e_idx = j
                g0 = i0 + max(0, s_idx - 1)
                g1 = i0 + e_idx
                clr_mm = float(sole_z[i0 + s_idx : i0 + e_idx + 1, k].max() * 1000.0)
                disp_cm = float(np.linalg.norm(foot_xy[g1, k] - foot_xy[g0, k]) * 100.0)
                events.append({"side": side, "dur_s": float((e_idx - s_idx) * dt), "clear_mm": clr_mm, "disp_cm": disp_cm})

    steps_15_6 = sum(1 for e in events if e["clear_mm"] >= 15.0 and e["disp_cm"] >= 6.0)
    steps_20_8 = sum(1 for e in events if e["clear_mm"] >= 20.0 and e["disp_cm"] >= 8.0)
    max_clr = max((e["clear_mm"] for e in events), default=0.0)
    max_disp = max((e["disp_cm"] for e in events), default=0.0)
    return {
        "events": events,
        "steps_15_6": steps_15_6,
        "steps_20_8": steps_20_8,
        "max_clear_mm": max_clr,
        "max_disp_cm": max_disp,
        "double_flight_s": df_total_s,
        "max_double_flight_s": max_df_s,
    }


def eval_quiet_stand(run_dir: str, duration_s: float = 20.0, zero_offset=None, com_offset_xy=(0.0, 0.0)):
    res = rollout_episode(
        run_dir, duration_s, cmd_fn=lambda t: [0.0, 0.0, 0.0],
        seed=0, zero_offset=zero_offset, com_offset_xy=com_offset_xy,
    )
    if res["fell"] or len(res["rolls"]) < 10:
        return {"survived": False, "fall_t": res["fall_t"]}
    i0 = int(round(1.0 / res["dt"]))  # skip initial 1 s settle
    st = analyze_steps(res, 1.0, duration_s)
    false_lifts_10mm = int(((res["sole_z"][i0:] > 0.010).any(axis=1)).sum())
    drift_m = float(np.linalg.norm(res["base_xy"][-1] - res["base_xy"][i0]))
    return {
        "survived": True,
        "false_lift_frames_gt10mm": false_lifts_10mm,
        "false_steps_15_6": st["steps_15_6"],
        "max_roll_deg": float(np.degrees(np.abs(res["rolls"][i0:]).max())),
        "max_pitch_deg": float(np.degrees(np.abs(res["pitches"][i0:]).max())),
        "drift_m": drift_m,
        "speed_rms": float(np.sqrt(np.mean(np.sum(res["v_w"][i0:] ** 2, axis=1)))),
    }


def eval_impulse_suite(
    run_dir: str,
    forces=(15, 25, 35, 50, 65),
    dirs=("fwd", "bwd", "left", "right", "fwd_left", "fwd_right", "bwd_left", "bwd_right"),
    seed: int = 0,
    zero_offset: dict | None = None,
    com_offset_xy: tuple[float, float] = (0.0, 0.0),
    dc_vlim_override: float | None = None,
    friction_override: float | None = None,
):
    t_push, dur_push, total_dur = 1.5, 0.20, 4.5
    results = []
    for dname in dirs:
        ux, uy = _DIR_VECTORS[dname]
        for fN in forces:
            def f_fn(t, ux=ux, uy=uy, fN=fN):
                return [fN * ux, fN * uy, 0.0] if (t_push <= t < t_push + dur_push) else [0.0, 0.0, 0.0]
            res = rollout_episode(
                run_dir, total_dur, cmd_fn=lambda t: [0.0, 0.0, 0.0], force_fn=f_fn, seed=seed,
                zero_offset=zero_offset, com_offset_xy=com_offset_xy,
                dc_vlim_override=dc_vlim_override, friction_override=friction_override,
            )
            survived = not res["fell"]
            st = analyze_steps(res, t_push, total_dur)
            settle_s = None
            if survived:
                i_end = int(round((t_push + dur_push) / res["dt"]))
                spd = np.linalg.norm(res["v_w"], axis=1)
                win = int(round(0.30 / res["dt"]))
                for j in range(i_end, len(spd) - win):
                    if (spd[j : j + win] < 0.08).all():
                        settle_s = float((j - i_end) * res["dt"])
                        break
            r = res["runner"]
            max_j6_tau = float(np.abs(res["tau"][:, r.j6_sdk_ids]).max()) if len(res["tau"]) else 0.0
            big_ids = list(range(len(r.cfg.joint_names)))
            j4_ids = [i for i, n in enumerate(r.cfg.joint_names) if n.endswith("4")]
            max_qd_big = float(np.abs(res["qd"][:, big_ids]).max()) if len(res["qd"]) else 0.0
            max_err_j4 = float(np.abs(res["target"][:, j4_ids] - res["q"][:, j4_ids]).max()) if len(res["q"]) else 0.0
            max_cmd_j4 = float(res["target"][:, j4_ids].max()) if len(res["target"]) else 0.0
            results.append({
                "dir": dname,
                "force_N": fN,
                "survived": survived,
                "fall_t": res["fall_t"],
                "steps_15_6": st["steps_15_6"],
                "steps_20_8": st["steps_20_8"],
                "max_clear_mm": round(st["max_clear_mm"], 1),
                "max_disp_cm": round(st["max_disp_cm"], 1),
                "double_flight_s": round(st["double_flight_s"], 3),
                "max_double_flight_s": round(st["max_double_flight_s"], 3),
                "settle_s": None if settle_s is None else round(settle_s, 2),
                "max_roll_deg": round(float(np.degrees(np.abs(res["rolls"]).max())), 2) if len(res["rolls"]) else 99.0,
                "max_pitch_deg": round(float(np.degrees(np.abs(res["pitches"]).max())), 2) if len(res["pitches"]) else 99.0,
                "max_j6_tau": round(max_j6_tau, 2),
                "max_qd_big": round(max_qd_big, 2),
                "max_err_j4": round(max_err_j4, 2),
                "max_cmd_j4": round(max_cmd_j4, 2),
            })
    return results


def eval_sustained_suite(run_dir: str, forces=(20, 30, 40), dirs=("fwd", "bwd", "left", "right"), seed: int = 0):
    t_push, dur_push, total_dur = 1.5, 1.20, 5.2
    results = []
    for dname in dirs:
        ux, uy = _DIR_VECTORS[dname]
        for fN in forces:
            def f_fn(t, ux=ux, uy=uy, fN=fN):
                if t < t_push or t >= t_push + dur_push:
                    return [0.0, 0.0, 0.0]
                ramp = min(1.0, (t - t_push) / 0.06, (t_push + dur_push - t) / 0.06)
                return [fN * ramp * ux, fN * ramp * uy, 0.0]
            res = rollout_episode(run_dir, total_dur, cmd_fn=lambda t: [0.0, 0.0, 0.0], force_fn=f_fn, seed=seed)
            survived = not res["fell"]
            st = analyze_steps(res, t_push, total_dur)
            settle_s = None
            if survived:
                i_end = int(round((t_push + dur_push) / res["dt"]))
                spd = np.linalg.norm(res["v_w"], axis=1)
                win = int(round(0.30 / res["dt"]))
                for j in range(i_end, len(spd) - win):
                    if (spd[j : j + win] < 0.08).all():
                        settle_s = float((j - i_end) * res["dt"])
                        break
            results.append({
                "dir": dname,
                "force_N": fN,
                "survived": survived,
                "fall_t": res["fall_t"],
                "steps_15_6": st["steps_15_6"],
                "steps_20_8": st["steps_20_8"],
                "max_clear_mm": round(st["max_clear_mm"], 1),
                "max_disp_cm": round(st["max_disp_cm"], 1),
                "max_double_flight_s": round(st["max_double_flight_s"], 3),
                "settle_s": None if settle_s is None else round(settle_s, 2),
            })
    return results


def eval_walking_suite(run_dir: str, seed: int = 0, zero_offset=None, com_offset_xy=(0.0, 0.0)):
    cases = [
        ("fwd_0.45", 6.0, lambda t: [0.45, 0.0, 0.0] if t >= 0.8 else [0.0, 0.0, 0.0], 2.0),
        ("bwd_-0.25", 6.0, lambda t: [-0.25, 0.0, 0.0] if t >= 0.8 else [0.0, 0.0, 0.0], 2.0),
        ("lat_0.25", 6.0, lambda t: [0.0, 0.25, 0.0] if t >= 0.8 else [0.0, 0.0, 0.0], 2.0),
        ("yaw_0.80", 6.0, lambda t: [0.0, 0.0, 0.80] if t >= 0.8 else [0.0, 0.0, 0.0], 2.0),
        ("diag", 6.0, lambda t: [0.35, 0.20, 0.50] if t >= 0.8 else [0.0, 0.0, 0.0], 2.0),
        ("stop_and_go", 10.0, lambda t: (
            [0.45, 0.0, 0.0] if 1.0 <= t < 4.0 else (
                [-0.25, 0.0, 0.0] if 6.0 <= t < 8.5 else [0.0, 0.0, 0.0]
            )
        ), 1.0),
    ]
    out = {}
    for name, dur, cmd_fn, eval_from in cases:
        res = rollout_episode(run_dir, dur, cmd_fn=cmd_fn, seed=seed, zero_offset=zero_offset, com_offset_xy=com_offset_xy)
        if res["fell"] or len(res["rolls"]) < 10:
            out[name] = {"survived": False, "fall_t": res["fall_t"]}
            continue
        i0 = int(round(eval_from / res["dt"]))
        err = res["cmd"][i0:] - res["vel_b"][i0:]
        rmse_vx = float(np.sqrt(np.mean(err[:, 0] ** 2)))
        rmse_vy = float(np.sqrt(np.mean(err[:, 1] ** 2)))
        rmse_wz = float(np.sqrt(np.mean(err[:, 2] ** 2)))
        roll_rms = float(np.degrees(np.sqrt(np.mean(res["rolls"][i0:] ** 2))))
        pitch_rms = float(np.degrees(np.sqrt(np.mean(res["pitches"][i0:] ** 2))))
        r = res["runner"]
        j6_peak = float(np.abs(res["tau"][i0:, r.j6_sdk_ids]).max())
        j3_abs_mean = float(np.degrees(np.abs(res["q"][i0:, r.j3_sdk_ids]).mean()))
        foot_y_sep = float(np.abs(res["foot_xy"][i0:, 1, 1] - res["foot_xy"][i0:, 0, 1]).mean())
        st = analyze_steps(res, eval_from, dur)
        out[name] = {
            "survived": True,
            "rmse_vx": round(rmse_vx, 3),
            "rmse_vy": round(rmse_vy, 3),
            "rmse_wz": round(rmse_wz, 3),
            "roll_rms_deg": round(roll_rms, 2),
            "pitch_rms_deg": round(pitch_rms, 2),
            "max_roll_deg": round(float(np.degrees(np.abs(res["rolls"][i0:]).max())), 2),
            "max_pitch_deg": round(float(np.degrees(np.abs(res["pitches"][i0:]).max())), 2),
            "j6_peak_tau": round(j6_peak, 2),
            "j3_abs_mean_deg": round(j3_abs_mean, 2),
            "foot_y_sep_m": round(foot_y_sep, 4),
            "max_clear_mm": round(st["max_clear_mm"], 1),
        }
    return out


def eval_midwalk_push(run_dir: str, force_N: float = 35.0, seed: int = 0):
    t_push, dur_push, total_dur = 2.5, 0.20, 5.5
    results = []
    for dname in ("fwd", "bwd", "left", "right"):
        ux, uy = _DIR_VECTORS[dname]
        def f_fn(t, ux=ux, uy=uy):
            return [force_N * ux, force_N * uy, 0.0] if (t_push <= t < t_push + dur_push) else [0.0, 0.0, 0.0]
        res = rollout_episode(
            run_dir, total_dur,
            cmd_fn=lambda t: [0.40, 0.0, 0.0] if t >= 0.8 else [0.0, 0.0, 0.0],
            force_fn=f_fn, seed=seed,
        )
        i_rec = int(round((t_push + 1.0) / res["dt"]))
        vx_err = float(np.sqrt(np.mean((res["cmd"][i_rec:, 0] - res["vel_b"][i_rec:, 0]) ** 2))) if (not res["fell"] and len(res["cmd"]) > i_rec + 5) else None
        results.append({
            "dir": dname,
            "force_N": force_N,
            "survived": not res["fell"],
            "fall_t": res["fall_t"],
            "post_recovery_vx_rmse": None if vx_err is None else round(vx_err, 3),
        })
    return results


def eval_real_hw_double_push(run_dir: str, seed: int = 0):
    """Weak-battery (5.0 rad/s) + low-friction (mu=0.50) double-push suite replicating 10.8.71.112 Runs 1 & 2."""
    cases = [
        ("fwd_then_fwd",  (1.5, 0.20, 30.0, "fwd"),  (4.0, 0.20, 35.0, "fwd")),
        ("fwd_then_bwd",  (1.5, 0.20, 30.0, "fwd"),  (4.0, 0.20, 30.0, "bwd")),
        ("left_then_rgt", (1.5, 0.20, 35.0, "left"), (4.0, 0.20, 35.0, "right")),
        ("bwd_then_bwd",  (1.5, 0.20, 25.0, "bwd"),  (4.0, 0.20, 35.0, "bwd")),
    ]
    results = []
    for name, p1, p2 in cases:
        t1, d1, f1, dir1 = p1
        t2, d2, f2, dir2 = p2
        u1, u2 = _DIR_VECTORS[dir1], _DIR_VECTORS[dir2]
        def f_fn(t, t1=t1, d1=d1, f1=f1, u1=u1, t2=t2, d2=d2, f2=f2, u2=u2):
            if t1 <= t < t1 + d1:
                return [f1 * u1[0], f1 * u1[1], 0.0]
            if t2 <= t < t2 + d2:
                return [f2 * u2[0], f2 * u2[1], 0.0]
            return [0.0, 0.0, 0.0]
        res = rollout_episode(
            run_dir, 7.0, cmd_fn=lambda t: [0.0, 0.0, 0.0], force_fn=f_fn, seed=seed,
            dc_vlim_override=5.0, friction_override=0.50,
        )
        r = res["runner"]
        big_ids = list(range(len(r.cfg.joint_names)))
        j4_ids = [i for i, n in enumerate(r.cfg.joint_names) if n.endswith("4")]
        results.append({
            "case": name,
            "survived": not res["fell"],
            "fall_t": res["fall_t"],
            "max_qd_big": round(float(np.abs(res["qd"][:, big_ids]).max()), 2) if len(res["qd"]) else 0.0,
            "max_err_j4": round(float(np.abs(res["target"][:, j4_ids] - res["q"][:, j4_ids]).max()), 2) if len(res["q"]) else 0.0,
            "max_cmd_j4": round(float(res["target"][:, j4_ids].max()), 2) if len(res["target"]) else 0.0,
            "max_roll_deg": round(float(np.degrees(np.abs(res["rolls"]).max())), 2) if len(res["rolls"]) else 99.0,
        })
    return results


def eval_gentle_nudge_gate(run_dir: str, forces=(8, 10, 12, 15), dirs=("fwd", "bwd", "left", "right"), seed: int = 0):
    """Suite 8: Gentle-nudge non-recoil safety gate (0.15 s taps) ensuring proportional calm compliance without self-catapult."""
    results = []
    for fN in forces:
        for dname in dirs:
            ux, uy = _DIR_VECTORS[dname]
            def f_fn(t, ux=ux, uy=uy, fN=fN):
                return [fN * ux, fN * uy, 0.0] if (1.0 <= t < 1.15) else [0.0, 0.0, 0.0]
            res = rollout_episode(run_dir, 3.5, cmd_fn=lambda t: [0.0, 0.0, 0.0], force_fn=f_fn, seed=seed)
            i0 = int(round(1.0 / res["dt"]))
            r = res["runner"]
            big_ids = list(range(len(r.cfg.joint_names)))
            st = analyze_steps(res, 1.0, 3.5)
            max_wz = float(np.abs(res["vel_b"][i0:, 2]).max()) if len(res["vel_b"]) > i0 else 0.0
            results.append({
                "force_N": fN,
                "dir": dname,
                "survived": not res["fell"],
                "steps_15_6": st["steps_15_6"],
                "max_disp_cm": round(st["max_disp_cm"], 1),
                "max_roll_deg": round(float(np.degrees(np.abs(res["rolls"][i0:]).max())), 2) if len(res["rolls"]) > i0 else 99.0,
                "max_pitch_deg": round(float(np.degrees(np.abs(res["pitches"][i0:]).max())), 2) if len(res["pitches"]) > i0 else 99.0,
                "max_wz": round(max_wz, 2),
                "max_qd_big": round(float(np.abs(res["qd"][i0:, big_ids]).max()), 2) if len(res["qd"]) > i0 else 0.0,
                "max_tau_big": round(float(np.abs(res["tau"][i0:, big_ids]).max()), 1) if len(res["tau"]) > i0 else 0.0,
            })
    return results


def eval_slow_ramp_suite(
    run_dir: str,
    ramps=(0.50, 0.90),
    forces=(18, 25, 32),
    dirs=("fwd", "bwd", "left", "right"),
    seed: int = 0,
):
    """Suite 9: Slow-ramp quasi-static sustained push gate (replicating real-robot slow forward/omni push)."""
    results = []
    for ramp_s in ramps:
        t_push = 1.5
        dur_push = max(1.3, ramp_s + 0.65)
        total_dur = t_push + dur_push + 2.5
        for fN in forces:
            for dname in dirs:
                ux, uy = _DIR_VECTORS[dname]
                def f_fn(t, ux=ux, uy=uy, fN=fN, ramp_s=ramp_s, t_push=t_push, dur_push=dur_push):
                    if t < t_push or t >= t_push + dur_push:
                        return [0.0, 0.0, 0.0]
                    r_in = min(1.0, (t - t_push) / ramp_s)
                    r_out = min(1.0, (t_push + dur_push - t) / 0.10)
                    r = min(r_in, r_out)
                    return [fN * r * ux, fN * r * uy, 0.0]
                res = rollout_episode(run_dir, total_dur, cmd_fn=lambda t: [0.0, 0.0, 0.0], force_fn=f_fn, seed=seed)
                survived = not res["fell"]
                st = analyze_steps(res, t_push, total_dur)
                i0 = int(round(t_push / res["dt"]))
                fz, sz = res["fz"], res["sole_z"]
                lift_idx = None
                for j in range(i0, len(fz)):
                    if ((fz[j] < 5.0) & (sz[j] > 0.015)).any():
                        lift_idx = j
                        break
                dt_1st = None if lift_idx is None else round(float((lift_idx - i0) * res["dt"]), 2)
                tilt_1st = None if lift_idx is None else round(
                    float(np.degrees(np.hypot(res["pitches"][lift_idx], res["rolls"][lift_idx]))), 1
                )
                r_obj = res["runner"]
                j4_ids = [i for i, n in enumerate(r_obj.cfg.joint_names) if n.endswith("4")]
                end_pre = lift_idx if lift_idx is not None else len(res["q"])
                max_knee_pre = round(float(res["q"][i0:end_pre, j4_ids].max()), 3) if end_pre > i0 else 0.0
                results.append({
                    "ramp_s": ramp_s,
                    "force_N": fN,
                    "dir": dname,
                    "survived": survived,
                    "fall_t": None if res["fall_t"] is None else round(float(res["fall_t"]), 2),
                    "steps_15_6": st["steps_15_6"],
                    "first_step_dt_s": dt_1st,
                    "tilt_at_first_step_deg": tilt_1st,
                    "max_knee_pre_step": max_knee_pre,
                    "max_pitch_deg": round(float(np.degrees(np.abs(res["pitches"][i0:]).max())), 1) if len(res["pitches"]) > i0 else 99.0,
                    "max_roll_deg": round(float(np.degrees(np.abs(res["rolls"][i0:]).max())), 1) if len(res["rolls"]) > i0 else 99.0,
                })
    return results


def eval_all(run_dir: str):
    quiet = eval_quiet_stand(run_dir)
    impulse = eval_impulse_suite(run_dir)
    sustained = eval_sustained_suite(run_dir)
    walking = eval_walking_suite(run_dir)
    midwalk = eval_midwalk_push(run_dir)

    dr_bias = {"R5": 0.026, "L5": -0.026, "R6": 0.026, "L6": 0.026}  # +-1.5 deg bias
    dr_quiet = eval_quiet_stand(run_dir, duration_s=10.0, zero_offset=dr_bias, com_offset_xy=(0.015, -0.010))
    dr_imp = eval_impulse_suite(
        run_dir, forces=(35,), dirs=("fwd", "bwd", "left", "right"), seed=1,
        zero_offset=dr_bias, com_offset_xy=(0.015, -0.010),
    )
    hw_stress = eval_real_hw_double_push(run_dir, seed=0)
    gentle = eval_gentle_nudge_gate(run_dir, seed=0)
    slow_ramp = eval_slow_ramp_suite(run_dir, seed=0)

    return {
        "run_dir": run_dir,
        "quiet_stand": quiet,
        "impulse": impulse,
        "sustained": sustained,
        "walking": walking,
        "midwalk_push": midwalk,
        "dr_stress": {"quiet_stand": dr_quiet, "impulse_35N": dr_imp},
        "real_hw_stress": hw_stress,
        "gentle_nudge": gentle,
        "slow_ramp": slow_ramp,
    }


def print_summary(tag: str, rep: dict):
    print(f"\n==================== {tag}: {rep['run_dir']} ====================")
    q = rep["quiet_stand"]
    print(f"[1. Quiet Stand 20s] survived={q['survived']} " +
          (f"false_lifts(>10mm)={q['false_lift_frames_gt10mm']} false_steps={q['false_steps_15_6']} "
           f"maxR={q['max_roll_deg']:.2f}° maxP={q['max_pitch_deg']:.2f}° drift={q['drift_m']:.3f}m"
           if q["survived"] else f"fall_t={q['fall_t']}"))

    imp = rep["impulse"]
    by_f = {}
    for row in imp:
        by_f.setdefault(row["force_N"], []).append(row)
    print("[2. 8-Dir Impulse 0.2s]")
    for fN, rows in sorted(by_f.items()):
        surv = sum(r["survived"] for r in rows)
        stepped = sum(1 for r in rows if r["survived"] and r["steps_15_6"] > 0)
        max_df = max(r["max_double_flight_s"] for r in rows)
        fails = [r["dir"] for r in rows if not r["survived"]]
        clrs = [r["max_clear_mm"] for r in rows if r["survived"]]
        st_list = [r["steps_15_6"] for r in rows if r["survived"]]
        disp_list = [r["max_disp_cm"] for r in rows if r["survived"]]
        stl_list = [r["settle_s"] for r in rows if r["survived"] and r["settle_s"] is not None]
        qds = [r.get("max_qd_big", 0.0) for r in rows if r["survived"]]
        errs = [r.get("max_err_j4", 0.0) for r in rows if r["survived"]]
        avg_st = (sum(st_list) / len(st_list)) if st_list else 0.0
        max_st = max(st_list) if st_list else 0
        avg_disp = (sum(disp_list) / len(disp_list)) if disp_list else 0.0
        mean_stl = (sum(stl_list) / len(stl_list)) if stl_list else 9.99
        print(f"  {fN:2d}N: surv={surv}/{len(rows)} step={stepped}/{surv if surv else 0} "
              f"avg/max_st={avg_st:.1f}/{max_st} stride={avg_disp:.1f}cm stl={len(stl_list)}/{surv}({mean_stl:.2f}s) "
              f"df={max_df:.3f}s clr={(min(clrs) if clrs else 0):.0f}..{(max(clrs) if clrs else 0):.0f}mm "
              f"qd={(max(qds) if qds else 0):.2f} e4={(max(errs) if errs else 0):.2f} fails={fails}")

    print("[3. 4-Dir Sustained 1.2s]")
    by_fs = {}
    for row in rep["sustained"]:
        by_fs.setdefault(row["force_N"], []).append(row)
    for fN, rows in sorted(by_fs.items()):
        surv = sum(r["survived"] for r in rows)
        steps = [r["steps_15_6"] for r in rows if r["survived"]]
        fails = [r["dir"] for r in rows if not r["survived"]]
        print(f"  {fN:2d}N: survived={surv}/{len(rows)} steps={steps} fails={fails}")

    print("[4. Walking Regression]")
    for k, v in rep["walking"].items():
        if v["survived"]:
            print(f"  {k:12s}: OK vx_err={v['rmse_vx']:.3f} vy_err={v['rmse_vy']:.3f} wz_err={v['rmse_wz']:.3f} "
                  f"R/P_rms={v['roll_rms_deg']:.2f}/{v['pitch_rms_deg']:.2f}° J3={v['j3_abs_mean_deg']:.2f}° "
                  f"width={v['foot_y_sep_m']:.3f}m J6_pk={v['j6_peak_tau']:.1f}Nm clr={v['max_clear_mm']:.0f}mm")
        else:
            print(f"  {k:12s}: FELL t={v['fall_t']}")

    mw = rep["midwalk_push"]
    print(f"[5. Mid-Walk Push 35N] survived={sum(r['survived'] for r in mw)}/{len(mw)} fails={[r['dir'] for r in mw if not r['survived']]}")
    drq = rep["dr_stress"]["quiet_stand"]
    dri = rep["dr_stress"]["impulse_35N"]
    print(f"[6. DR Stress (±1.5° bias, +1.5cm CoM)] quiet_ok={drq['survived']} " +
          (f"false_lifts={drq.get('false_lift_frames_gt10mm')} " if drq["survived"] else "") +
          f"35N_surv={sum(r['survived'] for r in dri)}/{len(dri)}")
    if "real_hw_stress" in rep:
        hws = rep["real_hw_stress"]
        parts = []
        for r in hws:
            status = "OK" if r["survived"] else f"FALL@{r['fall_t']:.2f}"
            parts.append(f"{r['case']}:{status}(qd={r['max_qd_big']},e4={r['max_err_j4']},c4={r['max_cmd_j4']})")
        print(f"[7. Real-HW Double-Push (v_lim=5.0, mu=0.50)] survived={sum(r['survived'] for r in hws)}/{len(hws)} | " + ", ".join(parts))
    if "gentle_nudge" in rep:
        print("[8. Gentle-Nudge Non-Recoil Gate (0.15s, 4 dirs)]")
        by_fg = {}
        for row in rep["gentle_nudge"]:
            by_fg.setdefault(row["force_N"], []).append(row)
        for fN, rows in sorted(by_fg.items()):
            pk_tau = max(r["max_tau_big"] for r in rows)
            pk_qd = max(r["max_qd_big"] for r in rows)
            pk_wz = max(r["max_wz"] for r in rows)
            pk_rp = max(max(r["max_roll_deg"], r["max_pitch_deg"]) for r in rows)
            sts = [r["steps_15_6"] for r in rows]
            print(f"  {fN:2d}N(0.15s): steps={sts} pk_tau={pk_tau:4.1f}Nm pk_qd={pk_qd:.2f} pk_wz={pk_wz:.2f} pk_R/P={pk_rp:.1f}°")
    if "slow_ramp" in rep:
        print("[9. Slow-Ramp Push Gate (0.5s & 0.9s ramp, 4 dirs)]")
        by_rf = {}
        for row in rep["slow_ramp"]:
            by_rf.setdefault((row["ramp_s"], row["force_N"]), []).append(row)
        for (ramp_s, fN), rows in sorted(by_rf.items()):
            surv = sum(r["survived"] for r in rows)
            fails = [r["dir"] for r in rows if not r["survived"]]
            t1s = [f"{r['dir']}:{r['tilt_at_first_step_deg']}°({r['steps_15_6']}st)" for r in rows if r["tilt_at_first_step_deg"] is not None]
            print(f"  ramp={ramp_s:.2f}s {fN:2d}N: surv={surv}/{len(rows)} fails={fails} | 1st_tilt=[{', '.join(t1s)}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--baseline", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    rep = eval_all(resolve_run_dir(args.run))
    print_summary("CANDIDATE", rep)
    payload = {"candidate": rep}
    if args.baseline:
        bp = Path(args.baseline)
        if bp.is_file() and bp.suffix == ".json":
            raw = json.loads(bp.read_text())
            base = raw.get("candidate", raw)
        else:
            base = eval_all(resolve_run_dir(args.baseline))
        print_summary("BASELINE_V2", base)
        payload["baseline"] = base
    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(payload, indent=2, default=str))
        print(f"\nSaved report JSON -> {out_p}")


if __name__ == "__main__":
    main()

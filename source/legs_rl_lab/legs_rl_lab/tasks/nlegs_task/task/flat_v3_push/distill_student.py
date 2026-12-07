"""Stage 2 Online DAgger distillation: Privileged-Phase Push Teacher -> Pure Route-A 705D Student.

The Student uses the EXACT 705D V2 actor layout with gait_phase=[0, 0] whenever ||cmd|| <= 0.1
(100% compatible with existing deploy/rl_real_py/ and deploy.yaml).

Usage (on GPU training server with Isaac Sim conda env active):
    python distill_student.py \
        --teacher-ckpt /path/to/teacher/model_1000.pt \
        --out-dir /path/to/student_run \
        --iters 300 \
        --num-envs 4096
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
import time
from pathlib import Path

from isaaclab.app import AppLauncher


def parse_args():
    ap = argparse.ArgumentParser(description="Online DAgger distillation to pure Route-A 705D student")
    ap.add_argument("--teacher-ckpt", required=True, help="Path to Stage 1 Push-Recovery Teacher checkpoint (.pt)")
    ap.add_argument("--v2-ckpt", default=None, help="Optional V2 baseline policy/checkpoint for quiet-stand & clean walking supervision")
    ap.add_argument("--deploy-yaml", default=None, help="Optional clean Route-A deploy.yaml to install into out-dir/params/")
    ap.add_argument("--out-dir", required=True, help="Output run directory (saves model_*.pt, exported/, params/)")
    ap.add_argument("--student-init", default=None, help="Optional init ckpt for student (defaults to --teacher-ckpt)")
    ap.add_argument("--iters", type=int, default=320, help="Number of DAgger iterations (each = 24 * num_envs steps)")
    ap.add_argument("--steps-per-iter", type=int, default=24)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--mini-batches", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5.0e-4)
    ap.add_argument("--min-lr", type=float, default=3.0e-5)
    ap.add_argument("--beta-start", type=float, default=0.50)
    ap.add_argument("--beta-decay-iters", type=int, default=60)
    ap.add_argument("--save-interval", type=int, default=40)
    ap.add_argument("--recovery-weight", type=float, default=6.0)
    ap.add_argument("--settle-weight", type=float, default=4.0)
    ap.add_argument("--quiet-weight", type=float, default=1.5)
    ap.add_argument("--walk-weight", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    AppLauncher.add_app_launcher_args(ap)
    return ap.parse_args()


def main():
    args = parse_args()
    args.headless = True
    app_launcher = AppLauncher(args)
    simulation_app = app_launcher.app

    try:
        import gymnasium as gym
        import torch
        import torch.nn.functional as F
        from tensordict import TensorDict
        from rsl_rl.models import MLPModel

        import legs_rl_lab.tasks  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg
        from legs_rl_lab.tasks.nlegs_task.task.flat_v3_push.export_checkpoint import export_ckpt
        from legs_rl_lab.tasks.nlegs_task.task.flat_v3_push.mdp.rewards import recovery_stability

        torch.manual_seed(args.seed)
        device = torch.device("cuda:0")

        out_dir = Path(args.out_dir).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)

        # Copy params/ from teacher run and sanitize deploy.yaml to pure Route-A + clean nominal DC motor specs
        teacher_ckpt_path = Path(args.teacher_ckpt).expanduser().resolve()
        teacher_params = teacher_ckpt_path.parent / "params"
        if teacher_params.is_dir():
            shutil.copytree(teacher_params, out_dir / "params", dirs_exist_ok=True)
        if args.deploy_yaml:
            (out_dir / "params").mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(args.deploy_yaml).expanduser().resolve(), out_dir / "params" / "deploy.yaml")
        else:
            dep_path = out_dir / "params" / "deploy.yaml"
            if dep_path.is_file():
                import yaml

                dep = yaml.safe_load(dep_path.read_text(encoding="utf-8"))
                obs_cfg = dep.get("observations", {})
                if isinstance(obs_cfg, dict):
                    obs_cfg.pop("ext_force", None)
                    gp = obs_cfg.get("gait_phase", {}).get("params", {})
                    if isinstance(gp, dict) and "expose_rec_gait_phase" in gp:
                        gp.pop("expose_rec_gait_phase", None)
                legs_act = dep.get("actuators", {}).get("legs", {})
                if isinstance(legs_act, dict) and legs_act.get("torque_model") == "dc_motor":
                    n_legs = len(legs_act.get("joint_ids", [])) or len(legs_act.get("joint_names", [])) or 12
                    legs_act["effort_limit"] = [26.0] * n_legs
                    legs_act["effort_limit_sim"] = [26.0] * n_legs
                    legs_act["velocity_limit"] = [5.5] * n_legs
                    legs_act["velocity_limit_sim"] = [6.5] * n_legs
                    legs_act["saturation_effort"] = 55.0
                dep_path.write_text(yaml.safe_dump(dep, sort_keys=False), encoding="utf-8")

        # Build Teacher env (4096 envs, expose_rec_gait_phase=True, privileged ext_force=75D -> 780D)
        # Keep balanced standing vs walking & 70/30 impulse/sustained ratio matching human push-recovery curriculum.
        env_cfg = parse_env_cfg("nlegs_body_flat_v3_push_teacher", device="cuda:0", num_envs=args.num_envs)
        env_cfg.seed = args.seed
        env_cfg.commands.base_velocity.rel_standing_envs = 0.55
        env_cfg.commands.base_velocity.pure_x_ratio = 0.16
        env_cfg.commands.base_velocity.pure_y_ratio = 0.10
        env_cfg.commands.base_velocity.pure_yaw_ratio = 0.10
        env_cfg.push_recovery.high_level_probe_prob = 0.35
        env_cfg.push_recovery.backward_focus_prob = 0.35
        env_cfg.push_recovery.forward_focus_prob = 0.25
        env_cfg.push_recovery.sustained_prob = 0.45
        env_cfg.push_recovery.sustained_slow_prob = 0.60
        env_cfg.push_recovery.mild_impulse_prob = 0.25
        env_cfg.events.push_robot_moving.interval_range_s = (3.0, 6.0)
        env_cfg.events.push_robot_moving.params["velocity_range"] = {"x": (-0.60, 0.60), "y": (-0.55, 0.55)}
        env = gym.make("nlegs_body_flat_v3_push_teacher", cfg=env_cfg)
        raw_env = env.unwrapped

        # Load Push-Recovery Teacher, optional V2 Quiet/Walk Expert, and initialize Student MLPModel
        teacher_ckpt = torch.load(teacher_ckpt_path, map_location="cpu", weights_only=False)
        student_init_path = Path(args.student_init).expanduser().resolve() if args.student_init else teacher_ckpt_path
        student_ckpt = torch.load(student_init_path, map_location="cpu", weights_only=False)

        def build_mlp(sd: dict) -> MLPModel:
            obs_dim = int(sd["mlp.0.weight"].shape[1])
            hidden_dims, i = [], 0
            while f"mlp.{i}.weight" in sd:
                w = sd[f"mlp.{i}.weight"]
                if f"mlp.{i + 2}.weight" in sd:
                    hidden_dims.append(int(w.shape[0]))
                else:
                    out_dim = int(w.shape[0])
                i += 2
            dummy_td = TensorDict({"policy": torch.zeros(1, obs_dim)}, batch_size=[1])
            m = MLPModel(
                obs=dummy_td,
                obs_groups={"actor": ["policy"]},
                obs_set="actor",
                output_dim=out_dim,
                hidden_dims=hidden_dims,
                activation="elu",
                obs_normalization=False,
                distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.05},
            )
            m.load_state_dict(sd, strict=True)
            return m.to(device)

        teacher = build_mlp(teacher_ckpt["actor_state_dict"]).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

        v2_expert_fn = None
        if args.v2_ckpt:
            v2_path = Path(args.v2_ckpt).expanduser().resolve()
            try:
                v2_jit = torch.jit.load(str(v2_path), map_location=device).eval()
                v2_expert_fn = lambda x: v2_jit(x).clamp(-5.0, 5.0)
                print(f"[DAgger] Loaded V2 JIT expert from {v2_path}", flush=True)
            except Exception:
                v2_ckpt = torch.load(v2_path, map_location="cpu", weights_only=False)
                v2_m = build_mlp(v2_ckpt["actor_state_dict"]).eval()
                for p in v2_m.parameters():
                    p.requires_grad_(False)
                v2_expert_fn = lambda x: v2_m.mlp(x).clamp(-5.0, 5.0)
                print(f"[DAgger] Loaded V2 checkpoint expert from {v2_path}", flush=True)

        student_sd = {k: v.clone() for k, v in student_ckpt["actor_state_dict"].items()}
        if student_sd["mlp.0.weight"].shape[1] > 705:
            student_sd["mlp.0.weight"] = student_sd["mlp.0.weight"][:, :705].clone()
        student = build_mlp(student_sd).train()
        # Only optimize MLP weights (keep std param fixed small for clean checkpoint format)
        opt_params = [p for n, p in student.named_parameters() if n.startswith("mlp.")]
        optimizer = torch.optim.AdamW(opt_params, lr=args.lr, weight_decay=1e-5)

        cmd_thresh = float(raw_env.cfg.gait.command_threshold)

        def to_student_obs(obs_t: torch.Tensor) -> torch.Tensor:
            """Strip privileged ext_force (705:) & zero gait_phase (675:705) on every standing history frame."""
            obs_s = obs_t[:, :705].clone()
            cmd_hist = obs_s[:, 90:135].view(-1, 15, 3)
            standing_hist = cmd_hist.norm(dim=-1) <= cmd_thresh
            gp = obs_s[:, 675:705].view(-1, 15, 2)
            gp[standing_hist] = 0.0
            return obs_s

        # Verify obs layout once
        obs_dict, _ = env.reset()
        obs_t = obs_dict["policy"]
        assert obs_t.shape[0] == args.num_envs and obs_t.shape[1] in (705, 780), (
            f"Unexpected policy obs shape: {obs_t.shape}"
        )

        # Pre-allocate rollout buffers on GPU
        T, N = args.steps_per_iter, args.num_envs
        buf_obs_s = torch.empty((T, N, 705), dtype=torch.float32, device=device)
        buf_act_t = torch.empty((T, N, 12), dtype=torch.float32, device=device)
        buf_w = torch.empty((T, N), dtype=torch.float32, device=device)
        buf_cat = torch.empty((T, N), dtype=torch.int8, device=device)  # 0=walk, 1=quiet, 2=recovery

        ep_len_acc = torch.zeros(N, dtype=torch.float32, device=device)
        completed_lens: list[float] = []
        completed_timeouts: list[float] = []
        t0 = time.time()

        print(
            f"[DAgger] Teacher={teacher_ckpt_path.name}, out={out_dir}, "
            f"iters={args.iters}, envs={N}, steps/iter={T}, lr={args.lr}->{args.min_lr}",
            flush=True,
        )

        for it in range(1, args.iters + 1):
            it_start = time.time()
            # Cosine LR
            frac = (it - 1) / max(1, args.iters - 1)
            lr_now = args.min_lr + 0.5 * (args.lr - args.min_lr) * (1.0 + math.cos(math.pi * frac))
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            beta = (
                max(0.0, args.beta_start * (1.0 - (it - 1) / max(1, args.beta_decay_iters)))
                if args.beta_decay_iters > 0
                else 0.0
            )

            student.eval()
            with torch.no_grad():
                for step_i in range(T):
                    obs_s = to_student_obs(obs_t)
                    a_t = teacher.mlp(obs_t).clamp(-5.0, 5.0)
                    a_s = student.mlp(obs_s).clamp(-5.0, 5.0)

                    # Categorize transitions for dual-expert routing & balanced loss weighting:
                    # - Active push or recovery stepping clock ON -> Push-Recovery Teacher T2
                    # - Once push ends & stepping clock shuts OFF -> immediate handoff to Production V2 Expert
                    #   for crisp <1.0 s braking & rock-solid 0.0°/0.3° upright stand!
                    # - Normal walking -> Production V2 Expert; mid-walk push (>0.30 m/s vel error) -> Teacher T2
                    cmd_now = raw_env.command_manager.get_command("base_velocity")
                    standing = cmd_now.norm(dim=-1) <= cmd_thresh
                    st = recovery_stability(raw_env)
                    ctrl = getattr(raw_env, "_standing_push", None)
                    if ctrl is not None:
                        masses = ctrl._cached_total_mass
                        if masses is None:
                            masses = ctrl._total_mass(torch.arange(N, device=device))
                        push_acc = ctrl.force[:, 0, :2].norm(dim=-1) / masses.clamp_min(1.0)
                        strong_push = ctrl.is_push_active & (push_acc > 0.95)
                    else:
                        strong_push = torch.zeros_like(standing)
                    still_braking = st["in_recovery_window"] & (
                        (st["speed"] > 0.16)
                        | (st["d_cp_grounded"] > 0.022)
                        | (st["tilt"] > 0.060)
                    )
                    is_rec = standing & (st["rec_gait_active"] | strong_push | still_braking)
                    is_settle = standing & (~is_rec) & st["in_recovery_window"]
                    is_quiet = standing & (~is_rec) & (~is_settle)

                    if v2_expert_fn is not None:
                        a_v2 = v2_expert_fn(obs_s)
                        vel_b = raw_env.scene["robot"].data.root_lin_vel_b[:, :2]
                        midwalk_disturbed = (~standing) & ((cmd_now[:, :2] - vel_b).norm(dim=-1) > 0.30)
                        use_push_expert = is_rec | midwalk_disturbed
                        a_target = torch.where(use_push_expert.unsqueeze(-1), a_t, a_v2)
                    else:
                        a_target = a_t

                    w = torch.full((N,), float(args.walk_weight), dtype=torch.float32, device=device)
                    w = torch.where(is_quiet, float(args.quiet_weight), w)
                    w = torch.where(is_settle, float(args.settle_weight), w)
                    w = torch.where(is_rec, float(args.recovery_weight), w)
                    cat = torch.zeros(N, dtype=torch.int8, device=device)
                    cat = torch.where(is_quiet | is_settle, torch.tensor(1, dtype=torch.int8, device=device), cat)
                    cat = torch.where(is_rec, torch.tensor(2, dtype=torch.int8, device=device), cat)

                    buf_obs_s[step_i] = obs_s
                    buf_act_t[step_i] = a_target
                    buf_w[step_i] = w
                    buf_cat[step_i] = cat

                    if beta > 0.0:
                        use_t = (torch.rand(N, device=device) < beta).unsqueeze(-1)
                        env_act = torch.where(use_t, a_target, a_s)
                    else:
                        env_act = a_s

                    obs_dict, _, terminated, truncated, extras = env.step(env_act)
                    obs_t = obs_dict["policy"]
                    ep_len_acc += 1.0
                    done = terminated | truncated
                    if done.any():
                        done_ids = done.nonzero(as_tuple=False).flatten()
                        completed_lens.extend(ep_len_acc[done_ids].cpu().tolist())
                        completed_timeouts.extend(truncated[done_ids].float().cpu().tolist())
                        ep_len_acc[done_ids] = 0.0
                        if len(completed_lens) > 4096:
                            completed_lens = completed_lens[-4096:]
                            completed_timeouts = completed_timeouts[-4096:]

            # Supervised DAgger update
            student.train()
            flat_obs = buf_obs_s.reshape(-1, 705)
            flat_act = buf_act_t.reshape(-1, 12)
            flat_w = buf_w.reshape(-1)
            flat_cat = buf_cat.reshape(-1)
            total_n = flat_obs.shape[0]
            mb_size = total_n // args.mini_batches

            loss_sum = 0.0
            n_updates = 0
            for _ in range(args.epochs):
                perm = torch.randperm(total_n, device=device)
                for mb in range(args.mini_batches):
                    idx = perm[mb * mb_size : (mb + 1) * mb_size]
                    pred = student.mlp(flat_obs[idx])
                    tgt = flat_act[idx]
                    per_sample = 0.5 * (pred - tgt).square().mean(dim=-1) + 0.5 * F.smooth_l1_loss(
                        pred, tgt, beta=0.1, reduction="none"
                    ).mean(dim=-1)
                    loss = (per_sample * flat_w[idx]).sum() / flat_w[idx].sum().clamp_min(1.0)
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                    optimizer.step()
                    loss_sum += float(loss.item())
                    n_updates += 1

            # Per-category MSE diagnostic
            student.eval()
            with torch.no_grad():
                pred_all = student.mlp(flat_obs)
                mse_all = (pred_all - flat_act).square().mean(dim=-1)
                mse_walk = float(mse_all[flat_cat == 0].mean().item()) if (flat_cat == 0).any() else 0.0
                mse_quiet = float(mse_all[flat_cat == 1].mean().item()) if (flat_cat == 1).any() else 0.0
                mse_rec = float(mse_all[flat_cat == 2].mean().item()) if (flat_cat == 2).any() else 0.0

            if it == 1 or it % 10 == 0 or it == args.iters:
                log = extras.get("log", {})
                lv = float(log.get("PushRecovery/level_mean", 0.0))
                succ_all = float(log.get("PushRecovery/completed_success_fraction", 0.0))
                succ_imp = float(log.get("PushRecovery/impulse_success_fraction", 0.0))
                imp_st = float(log.get("PushRecovery/impulse_success_steps_mean", 0.0))
                succ_sus = float(log.get("PushRecovery/sustained_success_fraction", 0.0))
                step_fr = float(log.get("PushRecovery/step_taken_fraction", 0.0))
                qd95 = float(log.get("Recovery/rec_qd_big_p95", 0.0))
                qd_gt5 = float(log.get("Recovery/rec_qd_big_gt5_frac", 0.0))
                mean_len = sum(completed_lens[-512:]) / max(1, len(completed_lens[-512:]))
                to_rate = sum(completed_timeouts[-512:]) / max(1, len(completed_timeouts[-512:]))
                dt_it = time.time() - it_start
                print(
                    f"[DAgger {it:3d}/{args.iters}] beta={beta:.2f} lr={lr_now:.1e} loss={loss_sum/n_updates:.4f} "
                    f"mse(walk/quiet/rec)={mse_walk:.4f}/{mse_quiet:.4f}/{mse_rec:.4f} | "
                    f"ep_len={mean_len:5.1f} to={to_rate:.2f} lvl={lv:.2f} "
                    f"succ(all/imp/sus)={succ_all:.2f}/{succ_imp:.2f}/{succ_sus:.2f} imp_st={imp_st:.2f} step={step_fr:.2f} "
                    f"qd95={qd95:.2f}(>5:{qd_gt5:.2f}) ({dt_it:.2f}s/it, elapsed={(time.time()-t0)/60:.1f}m)",
                    flush=True,
                )

            if it % args.save_interval == 0 or it == args.iters:
                ckpt_out = out_dir / f"model_{it}.pt"
                payload = {
                    "actor_state_dict": {k: v.cpu() for k, v in student.state_dict().items()},
                    "critic_state_dict": teacher_ckpt.get("critic_state_dict", {}),
                    "optimizer_state_dict": None,
                    "iter": it,
                    "infos": {
                        "teacher_ckpt": str(teacher_ckpt_path),
                        "mse_walk": mse_walk,
                        "mse_quiet": mse_quiet,
                        "mse_rec": mse_rec,
                    },
                }
                torch.save(payload, ckpt_out)
                export_ckpt(ckpt_out, out_dir / "exported")

        env.close()
    finally:
        simulation_app.close()


if __name__ == "__main__":
    main()

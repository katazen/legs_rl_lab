"""CPU regression tests for flat_v2_push Gen 3.2 recovery shaping (no Isaac/Kit dependency)."""

import ast
import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
MDP = ROOT / "source/legs_rl_lab/legs_rl_lab/tasks/nlegs_task/task/flat_v2_push/mdp"


def selector(name, **kwargs):
    return SimpleNamespace(
        name=name,
        joint_ids=kwargs.get("joint_ids", slice(None)),
        body_ids=kwargs.get("body_ids", slice(None)),
    )


def quat_conjugate(q):
    result = q.clone()
    result[..., 1:] *= -1
    return result


def quat_apply(q, v):
    t = 2.0 * torch.cross(q[..., 1:], v, dim=-1)
    return v + q[..., :1] * t + torch.cross(q[..., 1:], t, dim=-1)


def yaw_quat(q):
    out = q.clone()
    out[..., 1] = 0.0
    out[..., 2] = 0.0
    norm = out.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    return out / norm


def load_definitions(*names, **extra):
    definitions = {}
    constants = {}
    for path in MDP.glob("*.py"):
        for node in ast.parse(path.read_text()).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                definitions[node.name] = node
            elif (
                isinstance(node, ast.Assign)
                and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in {"_SOLE_HULL_XY", "_FOOT_HEIGHT_OFFSET"}
            ):
                constants[node.targets[0].id] = node
    namespace = {
        "torch": torch,
        "math": math,
        "SceneEntityCfg": selector,
        "JointPositionAction": object,
        "quat_conjugate": quat_conjugate,
        "quat_apply": quat_apply,
        "yaw_quat": yaw_quat,
        **extra,
    }
    module = ast.Module(
        body=[
            ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0),
            *constants.values(),
            *(definitions[name] for name in names),
        ],
        type_ignores=[],
    )
    exec(compile(ast.fix_missing_locations(module), str(MDP), "exec"), namespace)
    return namespace


def functions():
    return load_definitions(
        "command_is_moving",
        "t4_gait_state",
        "gait_motion_weight",
        "_push_recovery_enabled",
        "_get_recovery_ids",
        "recovery_stability",
        "standing_pose_reward",
        "standing_balance_reward",
        "recovery_excess_speed_l2",
        "feet_x_distance",
        "feet_y_distance",
    )


class _MockScene(dict):
    def __init__(self, robot, contact_forces):
        super().__init__(robot=robot)
        self.sensors = {"contact_forces": contact_forces}


def make_env(commands):
    n = len(commands)
    command = torch.tensor(commands, dtype=torch.float32)
    env = SimpleNamespace(
        episode_length_buf=torch.full((n,), 10, dtype=torch.long),
        step_dt=0.02,
        num_envs=n,
        device="cpu",
        command_manager=SimpleNamespace(get_command=lambda _: command),
        cfg=SimpleNamespace(
            gait=SimpleNamespace(
                period=0.6,
                stance_ratio=0.55,
                feet_offset=[0.0, 0.5],
                stand_mode="command_gate",
                command_threshold=0.1,
            ),
            push_recovery=SimpleNamespace(
                enabled=True,
                quiet_speed=0.05,
                release_speed=0.30,
                quiet_tilt=0.0523598776,
                release_tilt=0.20943951,
                quiet_ang_vel=0.15,
                release_ang_vel=1.0,
                balance_speed_scale=0.3,
                balance_tilt_scale=0.2,
                balance_ang_vel_scale=1.0,
                balance_cp_scale=0.05,
                cp_support_margin=0.02,
                rec_gait_cp_margin=0.030,
                rec_gait_quiet_release_accel=0.85,
            ),
        ),
    )
    # Two mock bodies [R, L] matching Link_R6 / Link_L6 foot order.
    data = SimpleNamespace(
        body_com_lin_vel_w=torch.zeros(n, 2, 3),
        body_com_pos_w=torch.tensor([[0.05, -0.10, 0.45], [0.05, 0.10, 0.45]]).repeat(n, 1, 1),
        projected_gravity_b=torch.tensor([0.0, 0.0, -1.0]).repeat(n, 1),
        root_ang_vel_b=torch.zeros(n, 3),
        root_lin_vel_b=torch.zeros(n, 3),
        joint_pos=torch.full((n, 12), 0.03),
        default_joint_pos=torch.zeros(n, 12),
        body_pos_w=torch.tensor([[0.0, -0.12, 0.015], [0.0, 0.12, 0.015]]).repeat(n, 1, 1),
        body_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]]).repeat(n, 1, 1),
        body_lin_vel_w=torch.zeros(n, 2, 3),
        root_link_pos_w=torch.zeros(n, 3),
        root_link_quat_w=torch.tensor([1.0, 0.0, 0.0, 0.0]).repeat(n, 1),
    )
    masses = torch.tensor([6.0, 4.0]).repeat(n, 1)  # total = 10 kg
    robot = SimpleNamespace(
        data=data,
        root_physx_view=SimpleNamespace(get_masses=lambda: masses),
        find_bodies=lambda names, preserve_order=True: ([0, 1], list(names)),
    )
    sensor_data = SimpleNamespace(
        net_forces_w_history=torch.tensor([0.0, 0.0, 50.0]).view(1, 1, 1, 3).repeat(n, 8, 2, 1),
    )
    contact_forces = SimpleNamespace(
        data=sensor_data,
        find_bodies=lambda names, preserve_order=True: ([0, 1], list(names)),
    )
    env.scene = _MockScene(robot, contact_forces)
    env.termination_manager = SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool))
    return env, data, masses, command


def test_quiet_pose_and_disabled_path():
    ns = functions()
    env, data, _, _ = make_env([[0.0, 0.0, 0.0]])
    old = ns["standing_pose_reward"](env)
    torch.testing.assert_close(ns["standing_pose_reward"](env, recovery=True), old, rtol=0, atol=0)
    state = ns["recovery_stability"](env)
    torch.testing.assert_close(state["quiet"], torch.ones(1), rtol=0, atol=0)
    torch.testing.assert_close(state["relax_quiet"], torch.ones(1), rtol=0, atol=0)
    torch.testing.assert_close(state["d_cp_all_feet"], torch.zeros(1), rtol=0, atol=1e-6)
    torch.testing.assert_close(state["d_cp_trigger_all_feet"], torch.zeros(1), rtol=0, atol=1e-6)

    env.cfg.push_recovery.enabled = False
    del data.body_com_lin_vel_w
    torch.testing.assert_close(ns["standing_pose_reward"](env, recovery=True), old, rtol=0, atol=0)
    torch.testing.assert_close(ns["standing_balance_reward"](env), torch.zeros(1))


def test_cp_trigger_margin_detects_forward_drift_earlier_than_outer_hull():
    ns = functions()
    env, data, _, _ = make_env([[0.0, 0.0, 0.0]])
    # Sole x spans [-0.040, +0.154]: outer margin=0.02 -> 0.134; trigger margin=0.030 -> 0.124.
    # Place COM at x=0.130 (zero velocity): inside outer margin (d_cp_all_feet=0), outside trigger margin (0.006)!
    data.body_com_pos_w[:, :, 0] = 0.130
    state = ns["recovery_stability"](env)
    torch.testing.assert_close(state["d_cp_all_feet"], torch.zeros(1), atol=1e-6, rtol=0)
    assert state["d_cp_trigger_all_feet"].item() == pytest.approx(0.006, abs=1e-5)


def test_causal_effective_push_releases_quiet_only_above_threshold():
    ns = functions()
    env, _, _, _ = make_env([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    # Total mass = 10 kg. Env 0: 5 N (0.5 m/s^2 <= 0.85) stays quiet; Env 1: 12 N (1.2 m/s^2 > 0.85) releases to <= 0.10.
    force = torch.zeros(2, 1, 3)
    force[0, 0, 0] = 5.0
    force[1, 0, 0] = 12.0
    env._standing_push = SimpleNamespace(
        force=force,
        is_push_active=torch.tensor([True, True]),
        in_push_grace=torch.tensor([True, True]),
        in_recovery_window=torch.tensor([True, True]),
    )
    state = ns["recovery_stability"](env)
    torch.testing.assert_close(state["quiet"], torch.tensor([1.0, 0.10]), atol=1e-6, rtol=0)
    torch.testing.assert_close(state["relax_quiet"], torch.tensor([1.0, 0.10]), atol=1e-6, rtol=0)

    # Outside recovery window, relax_quiet stays locked at 1.0.
    env._standing_push.in_recovery_window = torch.tensor([False, False])
    state2 = ns["recovery_stability"](env)
    torch.testing.assert_close(state2["relax_quiet"], torch.ones(2), atol=1e-6, rtol=0)


def test_recovery_excess_speed_uses_push_speed_cap_during_active_push():
    ns = functions()
    env, data, _, _ = make_env([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    data.body_com_lin_vel_w[:, :, 0] = 0.60  # between speed_cap=0.55 and push_speed_cap=0.65
    env._standing_push = SimpleNamespace(
        force=torch.zeros(2, 1, 3),
        is_push_active=torch.tensor([False, True]),
        in_push_grace=torch.tensor([True, True]),
        in_recovery_window=torch.tensor([True, True]),
    )
    pen = ns["recovery_excess_speed_l2"](env, speed_cap=0.55, push_speed_cap=0.65)
    assert pen[0].item() == pytest.approx((0.60 - 0.55) ** 2, abs=1e-6)
    assert pen[1].item() == pytest.approx(0.0, abs=1e-6)


def test_balance_reward_zero_for_motion_and_failure_but_active_for_standing():
    ns = functions()
    env, _, _, _ = make_env([[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.0, 0.2], [0.0, 0.0, 0.0]])
    env.termination_manager.terminated[3] = True
    env.termination_manager.time_outs = torch.tensor([True, False, False, False])
    torch.testing.assert_close(ns["standing_balance_reward"](env), torch.tensor([1.0, 0.0, 0.0, 0.0]))
    pose = ns["standing_pose_reward"](env, recovery=True)
    assert pose[0] > 0
    torch.testing.assert_close(pose[1:], torch.zeros(3))


def test_rewards_never_mutate_commands_or_gait_clock_and_validate_masses():
    ns = functions()
    env, data, _, command = make_env([[0.2, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ns["t4_gait_state"](env, update_state=True)
    env.episode_length_buf += 1
    before = {k: v.clone() for k, v in env._t4_gait_state.items()}
    command_before = command.clone()
    data.body_com_lin_vel_w.fill_(0.4)
    ns["standing_pose_reward"](env, recovery=True)
    ns["standing_balance_reward"](env)
    feet = selector("robot", body_ids=[0, 1])
    ns["feet_x_distance"](env, feet, recovery=True)
    ns["feet_y_distance"](env, feet, recovery=True)
    for k, v in before.items():
        torch.testing.assert_close(env._t4_gait_state[k], v, rtol=0, atol=0)
    torch.testing.assert_close(command, command_before, rtol=0, atol=0)

    env2, _, _, _ = make_env([[0.0, 0.0, 0.0]])
    env2.scene["robot"].root_physx_view.get_masses = lambda: torch.ones(1, 3)
    with pytest.raises(ValueError, match="one current mass"):
        ns["recovery_stability"](env2)

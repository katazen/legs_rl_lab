"""CPU checks for zero-command recovery shaping; no Isaac/Kit dependency."""

from types import SimpleNamespace

import pytest
import torch

from test_flat_command_deadband import env_at, load_definitions, selector, set_commands


def quat_conjugate(q):
    result = q.clone()
    result[:, 1:] *= -1
    return result


def quat_apply(q, v):
    t = 2 * torch.cross(q[:, 1:], v, dim=-1)
    return v + q[:, :1] * t + torch.cross(q[:, 1:], t, dim=-1)


def functions():
    return load_definitions(
        "command_is_moving", "t4_gait_state", "gait_motion_weight",
        "_push_recovery_enabled", "recovery_stability", "standing_pose_reward",
        "standing_balance_reward", "feet_x_distance", "feet_y_distance",
        quat_conjugate=quat_conjugate, quat_apply=quat_apply,
    )


def make_env(commands):
    n = len(commands)
    env = env_at([10] * n)
    env.cfg.gait.stand_mode = "command_gate"
    env.cfg.gait.command_threshold = .1
    env.cfg.push_recovery = SimpleNamespace(
        enabled=True, quiet_speed=.05, release_speed=.30,
        quiet_tilt=.0523598776, release_tilt=.20943951,
        quiet_ang_vel=.15, release_ang_vel=1.,
        balance_speed_scale=.3, balance_tilt_scale=.2, balance_ang_vel_scale=1.,
    )
    command = set_commands(env, commands)
    # The body order is [R, L], matching the production feet selectors.
    data = SimpleNamespace(
        body_com_lin_vel_w=torch.zeros(n, 2, 3),
        projected_gravity_b=torch.tensor([0., 0., -1.]).repeat(n, 1),
        root_ang_vel_b=torch.zeros(n, 3),
        root_lin_vel_b=torch.zeros(n, 3),
        joint_pos=torch.full((n, 12), .03),
        default_joint_pos=torch.zeros(n, 12),
        body_pos_w=torch.tensor([[0., -.12, 0.], [0., .12, 0.]]).repeat(n, 1, 1),
        root_link_pos_w=torch.zeros(n, 3),
        root_link_quat_w=torch.tensor([1., 0., 0., 0.]).repeat(n, 1),
    )
    masses = torch.tensor([3., 1.]).repeat(n, 1)
    env.scene = {"robot": SimpleNamespace(
        data=data, root_physx_view=SimpleNamespace(get_masses=lambda: masses),
    )}
    env.termination_manager = SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool))
    return env, data, masses, command


def test_quiet_pose_is_original_and_disabled_path_needs_no_new_measurements():
    ns = functions()
    env, data, _, _ = make_env([[0., 0., 0.]])
    old = ns["standing_pose_reward"](env)
    torch.testing.assert_close(ns["standing_pose_reward"](env, recovery=True), old, rtol=0, atol=0)
    torch.testing.assert_close(ns["recovery_stability"](env)["quiet"], torch.ones(1), rtol=0, atol=0)
    env.cfg.push_recovery.enabled = False
    del data.body_com_lin_vel_w
    torch.testing.assert_close(ns["standing_pose_reward"](env, recovery=True), old, rtol=0, atol=0)
    torch.testing.assert_close(ns["standing_balance_reward"](env), torch.zeros(1))
    del env.cfg.push_recovery
    torch.testing.assert_close(ns["standing_pose_reward"](env, recovery=True), old, rtol=0, atol=0)
    torch.testing.assert_close(ns["standing_balance_reward"](env), torch.zeros(1))


def test_translation_detected_before_tilt_uses_current_whole_body_masses():
    ns = functions()
    env, data, masses, _ = make_env([[0., 0., 0.]])
    data.body_com_lin_vel_w[:, 1, 0] = .4
    data.root_lin_vel_b.fill_(100.)  # Must not stand in for whole-body COM velocity.
    state = ns["recovery_stability"](env)
    torch.testing.assert_close(state["speed"], torch.tensor([.1]))
    torch.testing.assert_close(state["tilt"], torch.zeros(1))
    assert 0 < state["quiet"].item() < 1
    masses[:] = torch.tensor([1., 3.])  # A reset may change masses without replacing the articulation.
    state = ns["recovery_stability"](env)
    torch.testing.assert_close(state["speed"], torch.tensor([.3]))
    torch.testing.assert_close(state["quiet"], torch.zeros(1), atol=1e-6, rtol=0)
    torch.testing.assert_close(ns["standing_pose_reward"](env, recovery=True), torch.zeros(1), atol=1e-6, rtol=0)
    assert ns["standing_balance_reward"](env).item() == pytest.approx(.5)


def test_quietness_releases_for_each_signal_and_balance_rewards_actual_recovery():
    ns = functions()
    env, data, _, _ = make_env([[0., 0., 0.]] * 4)
    data.body_com_lin_vel_w[1, :, 0] = .3
    angle = torch.tensor(.3)
    data.projected_gravity_b[2] = torch.tensor([angle.sin(), 0., -angle.cos()])
    data.root_ang_vel_b[3, 1] = 1.
    state = ns["recovery_stability"](env)
    torch.testing.assert_close(state["quiet"], torch.tensor([1., 0., 0., 0.]), atol=1e-6, rtol=0)
    expected = torch.tensor([1., .5, 1 / (1 + (.3 / .2) ** 2), .5])
    torch.testing.assert_close(state["balance"], expected)
    assert ((state["balance"] > 0) & (state["balance"] <= 1)).all()


def test_balance_addition_is_zero_for_motion_and_failure_but_not_timeout():
    ns = functions()
    env, _, _, _ = make_env([[0., 0., 0.], [.2, 0., 0.], [0., 0., .2], [0., 0., 0.]])
    env.termination_manager.terminated[3] = True
    env.termination_manager.time_outs = torch.tensor([True, False, False, False])
    torch.testing.assert_close(ns["standing_balance_reward"](env), torch.tensor([1., 0., 0., 0.]))
    pose = ns["standing_pose_reward"](env, recovery=True)
    assert pose[0] > 0
    torch.testing.assert_close(pose[1:], torch.zeros(3))


def test_spacing_relaxes_only_at_zero_and_preserves_narrow_crossed_safety():
    ns = functions()
    env, data, _, _ = make_env([[0., 0., 0.]] * 4 + [[0., 0., .2]])
    feet = selector("robot", body_ids=[0, 1])
    # Wide, narrow, crossed, nominal, and moving+wide respectively.
    gaps = torch.tensor([.40, .10, -.24, .24, .40])
    data.body_pos_w[:, 0, 1] = -gaps / 2
    data.body_pos_w[:, 1, 1] = gaps / 2
    data.body_pos_w[:, 1, 0] = .20
    data.body_com_lin_vel_w[:, :, 0] = .3
    old_x = ns["feet_x_distance"](env, feet)
    new_x = ns["feet_x_distance"](env, feet, recovery=True)
    torch.testing.assert_close(new_x, torch.tensor([.02, .02, .02, .02, .20]))
    old_y = ns["feet_y_distance"](env, feet, threshold=.24)
    new_y = ns["feet_y_distance"](env, feet, threshold=.24, recovery=True)
    torch.testing.assert_close(new_y, torch.tensor([.016, .14, .48, 0., .16]), atol=1e-6, rtol=0)
    assert new_y[1] >= old_y[1] and new_y[2] > old_y[2]
    torch.testing.assert_close(new_x[-1], old_x[-1], atol=0, rtol=0)
    torch.testing.assert_close(new_y[-1], old_y[-1], atol=0, rtol=0)
    # Quiet uncrossed configurations keep their original formulas exactly.
    data.body_com_lin_vel_w.zero_()
    torch.testing.assert_close(ns["feet_x_distance"](env, feet, recovery=True), old_x, atol=0, rtol=0)
    torch.testing.assert_close(ns["feet_y_distance"](env, feet, threshold=.24, recovery=True)[[0, 1, 3, 4]],
                               old_y[[0, 1, 3, 4]], atol=0, rtol=0)


def test_rewards_never_mutate_commands_or_gait_clock():
    ns = functions()
    env, data, _, command = make_env([[.2, 0., 0.], [0., 0., 0.]])
    ns["t4_gait_state"](env, update_state=True)
    env.episode_length_buf += 1
    before = {k: v.clone() for k, v in env._t4_gait_state.items()}
    command_before = command.clone()
    data.body_com_lin_vel_w.fill_(.4)
    ns["standing_pose_reward"](env, recovery=True)
    ns["standing_balance_reward"](env)
    feet = selector("robot", body_ids=[0, 1])
    ns["feet_x_distance"](env, feet, recovery=True)
    ns["feet_y_distance"](env, feet, recovery=True)
    for k, v in before.items():
        torch.testing.assert_close(env._t4_gait_state[k], v, rtol=0, atol=0)
    torch.testing.assert_close(command, command_before, rtol=0, atol=0)


@pytest.mark.parametrize("field,value", [
    ("quiet_speed", -.1), ("release_speed", .05), ("quiet_tilt", float("nan")),
    ("release_tilt", 4.), ("quiet_ang_vel", float("inf")), ("release_ang_vel", .15),
    ("balance_speed_scale", 0.), ("balance_tilt_scale", -1.),
    ("balance_ang_vel_scale", float("nan")),
])
def test_reject_invalid_recovery_configuration(field, value):
    env, _, _, _ = make_env([[0., 0., 0.]])
    setattr(env.cfg.push_recovery, field, value)
    with pytest.raises(ValueError, match="push recovery"):
        functions()["recovery_stability"](env)


def test_reject_body_mass_shape_mismatch_and_invalid_width():
    ns = functions()
    env, _, _, _ = make_env([[0., 0., 0.]])
    env.scene["robot"].root_physx_view.get_masses = lambda: torch.ones(1, 3)
    with pytest.raises(ValueError, match="one current mass"):
        ns["recovery_stability"](env)
    env, _, _, _ = make_env([[0., 0., 0.]])
    with pytest.raises(ValueError, match="nominal width"):
        ns["feet_y_distance"](env, selector("robot", body_ids=[0, 1]), threshold=float("nan"), recovery=True)

"""nlegs_body_flat_v2_push：W1196 平地行走与强抗推补步版本（基于 V2 从零训练，Actor 保持 705D 完全兼容实机）。

核心升级（相比 V2）：
1. 100% 保留 V2 行走观测（705D）、Critic 观测（930D）、command_gate（零速相位冻结）与全部实机 DR。
2. 新增双模式站立推拉课程（60% 瞬态猛推 0.12-0.28s、Δv 最高 0.95 m/s + 40% 持续推拉 0.45-1.35s、1.8-4.2 m/s²），
   并配合 25% 零速失衡初速重置，彻底打破“零速=双脚焊地”探索势垒。
3. 基于 2D Capture Point (DCM) 越界距离构建无滞后失衡解耦门控：静站零干扰 100% 保持 V2 稳态；一旦受推，自动松绑
   flat_orientation / track_lin_vel_xy / feet_y_distance / feet_flat 惩罚墙。
4. 新增 3 项零速专享补步引导奖励：recovery_cp_capture_cost (-6.0)、recovery_step_clearance (+1.5)、
   recovery_double_flight (-8.0)，禁止双脚蹦跳、鼓励清晰单脚大步跨出接住重心。
5. 修正对称性模块：行走和静稳站立保留满额 mirror_loss=4.0，仅在站立受扰/不对称恢复期间放行方向选择性的左右破缺。
"""

import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg
from isaaclab.envs import ManagerBasedRLEnvCfg, mdp as isaac_mdp
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sensors import ContactSensorCfg
from isaaclab.terrains import TerrainImporterCfg
from isaaclab.utils import configclass
from isaaclab.utils.assets import ISAAC_NUCLEUS_DIR
from isaaclab.utils.noise import AdditiveUniformNoiseCfg as Unoise
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg, RslRlSymmetryCfg

from legs_rl_lab.actuators import DelayedDCMotorCfg
from legs_rl_lab.assets.nlegs_v2.nlegs_v2 import (
    W1196_FEET_WIDTH,
    W1196_FOOT_HEIGHT_OFFSET,
    W1196_PD_CFG,
)
from .mdp import actions, commands, events, observations, rewards, symmetry, terminations


# 2026-12-01 实机 10.8.71.112 日志实测拟合的 48V 大电机反电动势外特性（空载 57 rpm ≈ 5.5-5.97 rad/s）：
# 在 |qd| <= 2.9 rad/s 保持 26 Nm 平台，4.25 rad/s 滚降至 ~12.5 Nm，5.5 rad/s 归零并进入再生制动，
# 与两份实机高速跟踪数据在全部速度分箱误差 < 2 Nm，彻底消除仿真 9-13 rad/s 超人转速导致的 Sim2Real 失配。
W1196_PUSH_DC_CFG = W1196_PD_CFG.replace(
    actuators={
        "legs": DelayedDCMotorCfg(
            joint_names_expr=[".*1", ".*2", ".*3", ".*4", ".*5"],
            effort_limit=26.0,
            effort_limit_sim=26.0,
            saturation_effort=55.0,
            velocity_limit=5.5,
            velocity_limit_sim=6.5,
            stiffness={".*1": 300.0, ".*2": 300.0, ".*3": 300.0, ".*4": 300.0, ".*5": 300.0},
            damping={".*1": 5.0, ".*2": 5.0, ".*3": 5.0, ".*4": 5.0, ".*5": 5.0},
            armature=0.048,
            friction=0.45,
            dynamic_friction=0.45,
            viscous_friction=0.0,
            min_delay=2,
            max_delay=6,
        ),
        "ankle_roll": W1196_PD_CFG.actuators["ankle_roll"],
    },
)


STAND_GATE_PARAMS = dict(
    stand_mode="command_gate",
    command_threshold=0.1,
    standing_phase_zero=True,
)


@configclass
class FlatBodyV2PushGaitCfg:
    """步态时钟参数（导出至 deploy.yaml，与 V2 实机部署 100% 对齐）。"""

    period: float = 0.6
    stance_ratio: float = 0.55
    feet_offset: list = [0.0, 0.5]
    stand_mode: str = STAND_GATE_PARAMS["stand_mode"]
    command_threshold: float = STAND_GATE_PARAMS["command_threshold"]
    standing_phase_zero: bool = STAND_GATE_PARAMS["standing_phase_zero"]


@configclass
class FlatBodyV2PushRecoveryCfg:
    """双模式推拉课程与 Capture Point 平衡度阈值配置。"""

    enabled: bool = True
    standing_push_enabled: bool = True

    # 平衡度平滑阈值（仅用于训练奖励门控与课程恢复判定，不进网络观测，与 V2 噪声容限对齐）
    quiet_speed: float = 0.06
    release_speed: float = 0.30
    quiet_tilt: float = 0.05235987755982989   # 3 deg
    release_tilt: float = 0.20943951023931956  # 12 deg
    quiet_ang_vel: float = 0.20
    release_ang_vel: float = 1.00
    quiet_cp: float = 0.0
    release_cp: float = 0.04
    cp_support_margin: float = 0.0

    balance_speed_scale: float = 0.30
    balance_tilt_scale: float = 0.20
    balance_ang_vel_scale: float = 1.00
    balance_cp_scale: float = 0.05

    # 双模式外力课程（6 级）：纯外生计时触发，高样本密度 + 跨级探测
    curriculum_levels: int = 6
    force_interval_s: tuple[float, float] = (0.7, 1.5)
    minimum_standing_s: float = 0.45
    force_start_quiet: float = 0.60
    force_height_range: tuple[float, float] = (0.04, 0.20)
    force_max_acceleration: float = 9.0

    # 55% 瞬态推/拉：Level 0 (0.10~0.34) -> Level 5 (0.42~0.96) m/s（覆盖 6 N 极轻碰到 54 N 强冲量）
    force_duration_s: tuple[float, float] = (0.12, 0.28)
    initial_impulse_velocity_range: tuple[float, float] = (0.10, 0.34)
    maximum_impulse_velocity_range: tuple[float, float] = (0.42, 0.96)
    mild_impulse_prob: float = 0.25

    # 45% 持续推拉拖拽（Gen 3.2：40% 快斜坡 0.06-0.18s + 60% 慢斜坡 0.40-1.10s，专治持续慢推死蹲不迈步）
    sustained_prob: float = 0.45
    initial_sustained_duration_s: tuple[float, float] = (0.55, 1.00)
    maximum_sustained_duration_s: tuple[float, float] = (0.85, 1.45)
    sustained_ramp_s: float = 0.06
    sustained_slow_prob: float = 0.60
    sustained_slow_ramp_range_s: tuple[float, float] = (0.40, 1.10)
    sustained_fast_ramp_range_s: tuple[float, float] = (0.06, 0.18)
    sustained_ramp_out_s: float = 0.10
    initial_sustained_accel_range: tuple[float, float] = (1.0, 1.5)
    maximum_sustained_accel_range: tuple[float, float] = (1.1, 2.5)

    recovery_grace_s: float = 0.35
    recovery_timeout_s: float = 2.6
    recovery_stable_s: float = 0.30
    recovery_quiet_threshold: float = 0.60
    recovery_settle_speed: float = 0.15
    recovery_settle_tilt: float = 0.12  # ~6.9 deg
    recovery_settle_cp: float = 0.025
    high_level_probe_prob: float = 0.30

    # Gen 3.2 慢推早感知 + 成比例柔顺 2-3 步补步参数（基于 10.8.71.112 实机慢推死蹲分析调优）：
    # - 实时力触发（非峰值力）+ 新增倾角判据 3.7°（0.065 rad）+ 足底内缩 3.0 cm 触发裕度：慢推前倾不等越过 15.4 cm 脚尖即果断出脚；
    # - 保留 1.05 m/s² 加速阈值与静站门控，极轻碰不爆力矩、静站 0 误步；
    # - 确定性破对称死区（|f_y|<=4 N & |roll|<=1° 统一先迈右腿），消除 Stage 2 纯前/纯后慢推的左右均值死蹲；
    # - 撤力后严格保持最多 3 步 / 0.80 s 预算，2-3 步干脆停稳不原地倒腾。
    cp_brake_overshoot_m: float = 0.040
    cp_push_overshoot_m: float = 0.030
    rec_gait_cp_margin: float = 0.030
    rec_gait_trigger_cp: float = 0.010
    rec_gait_trigger_speed: float = 0.16
    rec_gait_trigger_tilt: float = 0.065   # ~3.7 deg
    rec_gait_trigger_accel: float = 1.05
    rec_gait_quiet_release_accel: float = 0.85
    rec_gait_lat_deadband_n: float = 4.0
    rec_gait_roll_deadband: float = 0.018  # ~1.0 deg
    rec_gait_stop_cp: float = 0.015
    rec_gait_stop_speed: float = 0.13
    rec_gait_stop_tilt: float = 0.09
    rec_gait_step_dur_s: float = 0.24
    rec_gait_min_step_s: float = 0.19
    rec_gait_max_step_s: float = 0.26
    rec_gait_post_push_max_s: float = 0.80
    rec_gait_max_post_push_steps: int = 3
    backward_focus_prob: float = 0.35
    forward_focus_prob: float = 0.25
    symmetry_skip_disturbed: bool = True

    # 零速初速失衡重置（22% 零速环境带初速开局，兼顾全向跨步训练与高回合存活率）
    stumble_reset_prob: float = 0.22
    stumble_vx_range: tuple[float, float] = (-0.70, 0.70)
    stumble_vy_range: tuple[float, float] = (-0.60, 0.60)
    stumble_tilt_range: tuple[float, float] = (-0.06, 0.06)
    stumble_z_offset: float = -0.020
    stumble_grace_s: float = 1.5


@configclass
class FlatBodyV2PushSceneCfg(InteractiveSceneCfg):
    """W1196 对称机器人（带实测 48V DC 电机反电动势限速） + 解析纯平地。"""

    terrain = TerrainImporterCfg(
        prim_path="/World/ground",
        terrain_type="plane",
        collision_group=-1,
        physics_material=sim_utils.RigidBodyMaterialCfg(
            friction_combine_mode="multiply",
            restitution_combine_mode="multiply",
            static_friction=1.0,
            dynamic_friction=1.0,
        ),
        debug_vis=False,
    )
    robot: ArticulationCfg = W1196_PUSH_DC_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base/.*", history_length=8, track_air_time=True)
    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class FlatBodyV2PushEventCfg:
    """V2 实机 DR + 解耦后的行走突发扰动。"""

    physics_material = EventTerm(
        func=isaac_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.35, 1.25),
            "dynamic_friction_range": (0.30, 1.20),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    legs_joint_dynamics = EventTerm(
        func=events.randomize_joint_dynamics,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*1", ".*2", ".*3", ".*4", ".*5"]),
            "armature_range": (0.038, 0.060),
            "static_friction_range": (0.30, 0.70),
            "dynamic_friction_range": (0.25, 0.60),
            "viscous_friction_range": (0.0, 0.05),
        },
    )

    ankle_roll_joint_dynamics = EventTerm(
        func=events.randomize_joint_dynamics,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*6"]),
            "armature_range": (0.0014, 0.0030),
            "static_friction_range": (0.03, 0.16),
            "dynamic_friction_range": (0.02, 0.14),
            "viscous_friction_range": (0.0, 0.02),
        },
    )

    add_base_mass = EventTerm(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "mass_distribution_params": (-0.9, 0.9),
            "operation": "add",
        },
    )

    base_com_offset = EventTerm(
        func=isaac_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.020, 0.020), "z": (-0.020, 0.020)},
        },
    )

    actuator_gains = EventTerm(
        func=isaac_mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "stiffness_distribution_params": (0.90, 1.10),
            "damping_distribution_params": (0.85, 1.15),
            "operation": "scale",
            "distribution": "uniform",
        },
    )

    dc_motor_limits = EventTerm(
        func=events.randomize_dc_motor_limits,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "actuator_name": "legs",
            "velocity_limit_range": (5.0, 6.0),
            "effort_limit_range": (23.0, 26.5),
        },
    )

    reset_base = EventTerm(
        func=isaac_mdp.reset_root_state_uniform,
        mode="reset",
        params={
            "pose_range": {"x": (-0.5, 0.5), "y": (-0.5, 0.5), "yaw": (-3.14, 3.14)},
            "velocity_range": {
                "x": (0.0, 0.0),
                "y": (0.0, 0.0),
                "z": (0.0, 0.0),
                "roll": (0.0, 0.0),
                "pitch": (0.0, 0.0),
                "yaw": (0.0, 0.0),
            },
        },
    )

    reset_robot_joints = EventTerm(
        func=isaac_mdp.reset_joints_by_offset,
        mode="reset",
        params={
            "position_range": (0.0, 0.0),
            "velocity_range": (0.0, 0.0),
        },
    )

    joint_zero_bias = EventTerm(
        func=events.randomize_joint_zero_bias,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "bias_ranges": {
                ".*5": (-0.04, 0.04),
                ".*2": (-0.015, 0.015),
                ".*6": (-0.015, 0.015),
            },
        },
    )

    joint_vel_lpf = EventTerm(
        func=events.randomize_joint_vel_lpf,
        mode="reset",
        params={
            "tau_range": (0.012, 0.020),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # 仅在行走状态叠加突推（站立环境由 StandingPushController 统一提供更真实的双模式外力与力矩）
    push_robot_moving = EventTerm(
        func=events.push_moving_robots_by_velocity,
        mode="interval",
        interval_range_s=(5.0, 8.0),
        params={
            "velocity_range": {"x": (-0.50, 0.50), "y": (-0.45, 0.45)},
            "command_threshold": STAND_GATE_PARAMS["command_threshold"],
        },
    )


@configclass
class FlatBodyV2PushCommandsCfg:
    """速度命令：35% 零速站立抗推 + 65% 全向/纯轴行走（保留起停与全向行走均衡覆盖）。"""

    base_velocity = commands.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        stand_mode=STAND_GATE_PARAMS["stand_mode"],
        command_threshold=STAND_GATE_PARAMS["command_threshold"],
        resampling_time_range=(4.0, 6.0),
        rel_standing_envs=0.45,
        pure_x_ratio=0.20,
        pure_y_ratio=0.12,
        pure_yaw_ratio=0.12,
        rel_heading_envs=0.0,
        heading_command=False,
        debug_vis=True,
        ranges=commands.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.5), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0)
        ),
        limit_ranges=commands.UniformLevelVelocityCommandCfg.Ranges(
            lin_vel_x=(-0.3, 0.5), lin_vel_y=(-0.3, 0.3), ang_vel_z=(-1.0, 1.0)
        ),
    )


@configclass
class FlatBodyV2PushActionsCfg:
    """Action specifications (100% 保持与实机部署一致)."""

    JointPositionAction = isaac_mdp.JointPositionActionCfg(
        class_type=actions.ZeroBiasJointPositionAction,
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class FlatBodyV2PushObservationsCfg:
    """Student Actor 保持纯 705D（100% 兼容实机部署）；Stage 1 教师 Policy 扩展 75D 延迟特权外力矢量（780D）；Critic 扩展 75D 实时外力矢量（1005D）。"""

    @configclass
    class PolicyCfg(ObsGroup):
        base_ang_vel = ObsTerm(func=isaac_mdp.base_ang_vel, scale=0.2, noise=Unoise(n_min=-0.2, n_max=0.2))
        projected_gravity = ObsTerm(func=isaac_mdp.projected_gravity, noise=Unoise(n_min=-0.05, n_max=0.05))
        velocity_commands = ObsTerm(func=isaac_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=observations.joint_pos_rel_biased, noise=Unoise(n_min=-0.01, n_max=0.01))
        joint_vel_rel = ObsTerm(func=observations.joint_vel_rel_filtered, scale=0.05, noise=Unoise(n_min=-1.5, n_max=1.5))
        last_action = ObsTerm(func=isaac_mdp.last_action)
        gait_phase = ObsTerm(func=observations.gait_phase_obs, params={"gate_by_cmd": True, **STAND_GATE_PARAMS})

        def __post_init__(self):
            self.history_length = 15
            self.enable_corruption = True
            self.concatenate_terms = True

    @configclass
    class TeacherPolicyCfg(PolicyCfg):
        ext_force = ObsTerm(func=observations.ext_force_obs, params={"delayed": True})

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        base_lin_vel = ObsTerm(func=isaac_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=isaac_mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=isaac_mdp.projected_gravity)
        velocity_commands = ObsTerm(func=isaac_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=isaac_mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=isaac_mdp.joint_vel_rel, scale=0.05)
        joint_effort = ObsTerm(func=isaac_mdp.joint_effort, scale=0.01)
        last_action = ObsTerm(func=isaac_mdp.last_action)
        gait_phase = ObsTerm(func=observations.gait_phase_obs, params={"gate_by_cmd": True, **STAND_GATE_PARAMS})
        ext_force = ObsTerm(func=observations.ext_force_obs, params={"delayed": False})

        def __post_init__(self):
            self.history_length = 15

    critic: CriticCfg = CriticCfg()


@configclass
class FlatBodyV2PushRewardsCfg:
    """V2 行走奖励（100% 保留） + 受扰 Capture Point 解耦门控与补步引导。"""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=rewards.track_lin_vel_xy_exp,
        weight=3.0,
        # 仅在 0 速且受外力/恢复宽限期内放宽水平速度盯死（0.15x），允许顺势迈步泄力；撤力后迅速拉回満锐度停稳
        params={"sharpness": 8.0, "no_lat_cmd_y_scale": 0.20, "recovery_push_scale": 0.15},
    )
    track_ang_vel_z = RewTerm(
        func=rewards.track_ang_vel_z_exp,
        weight=1.5,
        params={"sharpness": 6.0},
    )
    alive = RewTerm(func=rewards.is_alive, weight=1.5)
    termination_penalty = RewTerm(func=isaac_mdp.is_terminated, weight=-250.0)

    # -- standing & push-recovery stepping
    # 数学防刷分不等式：静站总收益 (+9.50/s) > 补步态总收益 (+8.05/s)，再叠撤力后 0.85s 封顶与 +2.5 通关奖，
    # 逼出“受推果断大步捕获 -> 撤力立刻干脆刹停锁直”的人类反射。
    standing_pose = RewTerm(
        func=rewards.standing_pose_reward,
        weight=2.0,
        params={"error_scale": 0.06, "recovery": True},
    )
    standing_balance = RewTerm(func=rewards.standing_balance_reward, weight=1.5)
    recovery_cp_capture = RewTerm(func=rewards.recovery_cp_capture_cost, weight=-16.0)
    recovery_gait_contact = RewTerm(
        func=rewards.recovery_gait_contact,
        weight=2.0,
        params={"swing_start_s": 0.02, "swing_end_s": 0.19, "max_post_push_steps": 3},
    )
    recovery_step_clearance = RewTerm(
        func=rewards.recovery_step_clearance,
        weight=2.0,
        params={
            "target_height": 0.036,
            "overshoot_height": 0.052,
            "sigma_sq": 0.0004,
            "swing_start_s": 0.02,
            "swing_end_s": 0.19,
            "max_post_push_steps": 3,
        },
    )
    recovery_extra_steps = RewTerm(
        func=rewards.recovery_extra_steps_penalty,
        weight=-3.0,
        params={"max_post_push_steps": 3},
    )
    recovery_excess_speed = RewTerm(
        func=rewards.recovery_excess_speed_l2,
        weight=-2.5,
        params={"speed_cap": 0.55, "push_speed_cap": 0.65},
    )
    recovery_joint_vel_excess = RewTerm(
        func=rewards.recovery_joint_vel_excess_l2,
        weight=-2.5,
        params={
            "vel_limit": 4.2,
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*1", ".*2", ".*3", ".*4", ".*5"]),
        },
    )
    recovery_knee_max_pos = RewTerm(
        func=rewards.recovery_knee_max_pos_l2,
        weight=-10.0,
        params={
            "max_angle": 0.82,
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*4"]),
        },
    )
    recovery_success_bonus = RewTerm(func=rewards.recovery_success_bonus, weight=125.0)
    recovery_double_flight = RewTerm(func=rewards.recovery_double_flight_penalty, weight=-8.0)

    # -- base posture & stability
    flat_orientation = RewTerm(
        func=rewards.flat_orientation_l2,
        weight=-35.0,
        # 静站=-70，受扰补步期间平滑降至=-7.0（既放开 30 cm 级大步幅捕获 50 N，又抑制剧烈反冲），行走保持=-35
        params={"standing_scale": 2.0, "moving_pitch_scale": 1.0, "recovery": True, "recovery_min_scale": 0.20},
    )
    base_height = RewTerm(
        func=rewards.base_height_l2,
        weight=-20.0,
        params={"target_height": 0.503, "sensor_cfg": None, "moving_only": True},
    )
    knee_min_bend = RewTerm(
        func=rewards.joint_min_pos_l2,
        weight=-8.0,
        params={
            "min_angle": 0.28,
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*4"]),
            "moving_only": True,
        },
    )
    base_linear_velocity = RewTerm(func=rewards.lin_vel_z_l2, weight=-0.5)
    base_angular = RewTerm(func=rewards.ang_vel_xy_l2, weight=-0.18)
    base_yaw = RewTerm(
        func=rewards.base_yaw_no_command_l2,
        weight=-8.0,
        params={"max_rate": 2.0, "recovery": True, "recovery_min_scale": 0.50},
    )

    # -- action smoothness & actuator protection
    action_rate = RewTerm(func=rewards.action_rate_l2, weight=-0.15)
    action_acc = RewTerm(func=rewards.action_acc_l2, weight=-0.06)
    ankle_roll_action_rate = RewTerm(
        func=rewards.joint_action_rate_l2,
        weight=-0.35,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*6"])},
    )
    ankle_roll_action_acc = RewTerm(
        func=rewards.joint_action_acc_l2,
        weight=-0.18,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*6"])},
    )
    joint_acc = RewTerm(func=rewards.joint_acc_l2, weight=-2.5e-7)
    energy = RewTerm(func=rewards.energy, weight=-3e-5)
    dof_pos_limits = RewTerm(func=rewards.joint_pos_limits, weight=-5.0)
    ankle_torque = RewTerm(
        func=rewards.ankle_torque,
        weight=-0.0005,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*5", ".*6"]), "moving_only": True},
    )
    ankle_roll_torque = RewTerm(
        func=rewards.ankle_torque,
        weight=-0.04,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*6"]),
            "moving_only": False,
            "torque_threshold": 3.2,
        },
    )

    # -- joint posture
    joint_deviation_legs = RewTerm(
        func=rewards.joint_deviation_l1,
        weight=-0.4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*2", ".*6"]), "recovery": True, "recovery_min_scale": 0.08},
    )
    joint_deviation_hip_yaw = RewTerm(
        func=rewards.joint_deviation_l1,
        weight=-3.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*3"]),
            "no_yaw_cmd_only": True,
            "recovery": True,
            "recovery_min_scale": 0.25,
        },
    )

    # -- feet & gait
    gait = RewTerm(
        func=rewards.feet_gait,
        weight=1.5,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "moving_only": True,
        },
    )
    feet_clearance = RewTerm(
        func=rewards.feet_clearance,
        weight=1.0,
        params={
            "target_height": 0.036,
            "foot_height_offset": W1196_FOOT_HEIGHT_OFFSET,
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "sensor_cfg": None,
            "moving_only": True,
            "sigma_sq": 0.0004,
            "swing_only": True,
            "use_sole_min_z": True,
        },
    )
    feet_y_distance = RewTerm(
        func=rewards.feet_y_distance,
        weight=-10.0,
        params={
            "threshold": W1196_FEET_WIDTH,
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "recovery": True,
            "narrow_scale": 1.5,
            "quad_scale": 10.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "double_support_scale": 2.0,
            "recovery_min_gap": 0.14,
            "recovery_min_scale": 0.04,
        },
    )
    feet_x_distance = RewTerm(
        func=rewards.feet_x_distance,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "recovery": True,
            "recovery_min_scale": 0.0,
        },
    )
    feet_slide = RewTerm(
        func=rewards.feet_slide,
        weight=-0.35,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
        },
    )
    feet_contact_yaw = RewTerm(
        func=rewards.feet_contact_yaw_l2,
        weight=-0.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "min_force": 5.0,
            "full_force": 20.0,
            "no_yaw_cmd_scale": 5.0,
            "max_rate": 2.0,
        },
    )
    feet_contact_forces = RewTerm(
        func=rewards.contact_forces,
        weight=-0.0010,
        params={
            "threshold": 190.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
        },
    )
    feet_flat = RewTerm(
        func=rewards.feet_flat,
        weight=-2.5,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "pitch_scale": 1.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "contact_pitch_scale": 8.0,
            "recovery": True,
            "recovery_contact_pitch_scale": 1.5,
        },
    )


@configclass
class FlatBodyV2PushTerminationsCfg:
    time_out = DoneTerm(func=isaac_mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(func=isaac_mdp.bad_orientation, params={"limit_angle": 1.0})
    base_height = DoneTerm(
        func=terminations.base_height_below_feet,
        params={
            "minimum_height": 0.14,
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
        },
    )


@configclass
class FlatBodyV2PushCurriculumCfg:
    pass


@configclass
class FlatBodyV2PushEnvCfg(ManagerBasedRLEnvCfg):
    scene: FlatBodyV2PushSceneCfg = FlatBodyV2PushSceneCfg(num_envs=4096, env_spacing=2.5)
    observations: FlatBodyV2PushObservationsCfg = FlatBodyV2PushObservationsCfg()
    actions: FlatBodyV2PushActionsCfg = FlatBodyV2PushActionsCfg()
    commands: FlatBodyV2PushCommandsCfg = FlatBodyV2PushCommandsCfg()
    rewards: FlatBodyV2PushRewardsCfg = FlatBodyV2PushRewardsCfg()
    terminations: FlatBodyV2PushTerminationsCfg = FlatBodyV2PushTerminationsCfg()
    events: FlatBodyV2PushEventCfg = FlatBodyV2PushEventCfg()
    curriculum: FlatBodyV2PushCurriculumCfg = FlatBodyV2PushCurriculumCfg()
    gait: FlatBodyV2PushGaitCfg = FlatBodyV2PushGaitCfg()
    push_recovery: FlatBodyV2PushRecoveryCfg = FlatBodyV2PushRecoveryCfg()
    use_positive_reward_clipping: bool = False

    def __post_init__(self):
        self.decimation = 10
        self.episode_length_s = 20.0
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class FlatBodyV2PushPlayEnvCfg(FlatBodyV2PushEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32
        self.push_recovery.standing_push_enabled = False
        self.push_recovery.stumble_reset_prob = 0.0


@configclass
class FlatBodyV2PushTeacherEnvCfg(FlatBodyV2PushEnvCfg):
    """Stage 1 非对称 Actor-Critic 特权相位教师环境（Gen 3.1）：
    - Critic 吃完整实时 5D 外力矢量 ext_force（1005D），提供无偏低方差价值估计；
    - 教师 Actor 保持纯因果本体观测 + 闭环补步相位（705D，不偷看外力矢量），彻底杜绝“提前看外力答案 ->
      蒸馏学生面对 0.3° 轻碰误判成 40 N 猛推并爆发反冲”的 Sim2Real 幻觉；
    - Stage 2 双教师在线 DAgger 去除特权相位，无损蒸馏回纯 705D 路线 A 学生（零改动实机部署）。"""

    def __post_init__(self):
        super().__post_init__()
        self.observations.policy.gait_phase.params["expose_rec_gait_phase"] = True
        self.observations.critic.gait_phase.params["expose_rec_gait_phase"] = True
        # 教师暴露了左右对称的 [sin, cos] 补步相位，全状态保留满额 mirror_loss=4.0 与 2x 镜像增广！
        self.push_recovery.symmetry_skip_disturbed = False
        # 教师专注强抗推（70% 零速双模式推拉 + 30% 带突推行走），静站与精细行走将在 Stage 2 由 V2 原生专家协同护航
        self.commands.base_velocity.rel_standing_envs = 0.70
        self.commands.base_velocity.pure_x_ratio = 0.10
        self.commands.base_velocity.pure_y_ratio = 0.06
        self.commands.base_velocity.pure_yaw_ratio = 0.06


@configclass
class FlatBodyV2PushMLPActorCfg:
    class_name: str = "MLPModel"
    hidden_dims: list = None
    activation: str = "elu"
    obs_normalization: bool = False
    distribution_cfg: dict = None


@configclass
class FlatBodyV2PushMLPCriticCfg:
    class_name: str = "MLPModel"
    hidden_dims: list = None
    activation: str = "elu"
    obs_normalization: bool = False


@configclass
class FlatBodyV2PushPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    class_name = "OnPolicyRunner"
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 4000
    save_interval = 200
    clip_actions = 5.0
    check_for_nan = True
    experiment_name = "nlegs_body_flat_v2_push"
    run_name = "w1196_flat_v2_push_teacher_human4"
    logger = "tensorboard"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    actor = FlatBodyV2PushMLPActorCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.45},
    )
    critic = FlatBodyV2PushMLPCriticCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        symmetry_cfg=RslRlSymmetryCfg(
            use_data_augmentation=True,
            use_mirror_loss=True,
            mirror_loss_coeff=4.0,
            data_augmentation_func=symmetry.compute_symmetric_states,
        ),
    )

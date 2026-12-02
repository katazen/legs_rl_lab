"""nlegs_body_flat_v3：W1196-SZ V3（全 12 关节同款 M01 电机，kp=300, kd=5）平地行走与静止站立任务。

沿用经实机验证的 V2 最终版（宽站距、抗扭腰、零内八、低振颤、精确镜像对称）平地框架，
并按 V3 硬件结构与电机规格精确校准：
1. 资产层：使用 assets/nlegs_v3 对称 USD/XML（10.729 kg，J6 上移至 J5 下 18 mm，脚板增宽至 210×92 mm，
   Link_6 含 M01 外壳 0.754 kg，J6 限位 ±30°）。
2. 全 12 关节统一 M01 执行器参数：kp=300, kd=5, effort=26 Nm, armature=0.048, friction=0.45，
   关节动力学 DR 统一覆盖全部 .*1..*6 关节。
3. 足底几何校准：feet_clearance 使用 V3 实测 foot_height_offset=0.0475 m 及 V3 胶囊边界点 sole_points_xy；
   feet_y_distance 锁定 V3 初始宽距 0.251789 m；ankle_roll_torque 针对 M01 26 Nm 电机与 4.55 cm 半足宽
   调整死区至 6.0 Nm (-0.01)，兼顾支撑稳定与防撬脚边。
4. 从零训练开启 PositiveRewardManager（保护 standing_pose/standing_balance/termination_penalty），
   彻底杜绝重成形奖励下的前期早死停滞，收敛后常规正回报区间零截断保留全部精确梯度。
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

from legs_rl_lab.assets.nlegs_v3.nlegs_v3 import (
    W1196_V3_FEET_WIDTH,
    W1196_V3_FOOT_HEIGHT_OFFSET,
    W1196_V3_PD_CFG,
    W1196_V3_SOLE_POINTS_XY,
)
from .mdp import actions, commands, events, observations, rewards, symmetry, terminations


STAND_GATE_PARAMS = dict(
    stand_mode="command_gate",
    command_threshold=0.1,
    standing_phase_zero=True,
)


@configclass
class FlatBodyV3GaitCfg:
    """步态时钟参数（导出至 deploy.yaml，与实机部署完全对齐）。"""

    period: float = 0.6             # 完整周期(s)：支撑 0.33、摆动 0.27、每次双支撑 0.03
    stance_ratio: float = 0.55      # 支撑相占比
    feet_offset: list = [0.0, 0.5]  # 右腿、左腿相位偏移，与足部实体顺序一致
    stand_mode: str = STAND_GATE_PARAMS["stand_mode"]
    command_threshold: float = STAND_GATE_PARAMS["command_threshold"]
    standing_phase_zero: bool = STAND_GATE_PARAMS["standing_phase_zero"]


@configclass
class FlatBodyV3PushRecoveryCfg:
    """站立受扰时的奖励柔性放松参数（仅用于 standing_pose / standing_balance / feet_x/y）。"""

    enabled: bool = True
    standing_push_enabled: bool = False
    quiet_speed: float = 0.05
    release_speed: float = 0.30
    quiet_tilt: float = 0.05235987755982989   # 3 deg
    release_tilt: float = 0.20943951023931956  # 12 deg
    quiet_ang_vel: float = 0.15
    release_ang_vel: float = 1.0
    balance_speed_scale: float = 0.30
    balance_tilt_scale: float = 0.20
    balance_ang_vel_scale: float = 1.0


@configclass
class FlatBodyV3SceneCfg(InteractiveSceneCfg):
    """W1196-SZ V3 机器人 + 解析纯平地。"""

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
    robot: ArticulationCfg = W1196_V3_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

    # dt=0.002s 下 history_length=8 保持 16 ms 触地窗口。
    contact_forces = ContactSensorCfg(prim_path="{ENV_REGEX_NS}/Robot/base/.*", history_length=8, track_air_time=True)

    sky_light = AssetBaseCfg(
        prim_path="/World/skyLight",
        spawn=sim_utils.DomeLightCfg(
            intensity=750.0,
            texture_file=f"{ISAAC_NUCLEUS_DIR}/Materials/Textures/Skies/PolyHaven/kloofendal_43d_clear_puresky_4k.hdr",
        ),
    )


@configclass
class FlatBodyV3EventCfg:
    """面向实机 Sim2Real 的高信噪比域随机化配置（全 12 关节统一 M01 动力学 DR）。"""

    # --- startup ---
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

    # 全 12 关节（J1–J6 均为同款 M01 电机）统一动力学 DR。
    legs_joint_dynamics = EventTerm(
        func=events.randomize_joint_dynamics,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*1", ".*2", ".*3", ".*4", ".*5", ".*6"]),
            "armature_range": (0.038, 0.060),
            "static_friction_range": (0.30, 0.70),
            "dynamic_friction_range": (0.25, 0.60),
            "viscous_friction_range": (0.0, 0.05),
        },
    )

    add_base_mass = EventTerm(
        func=isaac_mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            # V3 新电池待复称，保留 ±0.9 kg 宽质量随机化覆盖电池质量浮动。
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

    # --- reset ---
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

    # --- interval ---
    push_robot = EventTerm(
        func=isaac_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(6.0, 10.0),
        params={"velocity_range": {"x": (-0.30, 0.30), "y": (-0.30, 0.30)}},
    )


@configclass
class FlatBodyV3CommandsCfg:
    """速度命令：20% 站立 + 25% 纯前后 + 15% 纯横移 + 15% 纯原地转向 + 25% 全向混合。"""

    base_velocity = commands.UniformLevelVelocityCommandCfg(
        asset_name="robot",
        stand_mode=STAND_GATE_PARAMS["stand_mode"],
        command_threshold=STAND_GATE_PARAMS["command_threshold"],
        resampling_time_range=(4.0, 6.0),
        rel_standing_envs=0.20,
        pure_x_ratio=0.25,
        pure_y_ratio=0.15,
        pure_yaw_ratio=0.15,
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
class FlatBodyV3ActionsCfg:
    """Action specifications (100% 保持与实机部署一致)."""

    JointPositionAction = isaac_mdp.JointPositionActionCfg(
        class_type=actions.ZeroBiasJointPositionAction,
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class FlatBodyV3ObservationsCfg:
    """Actor 保持 705D（100% 兼容实机部署）；Critic 930D。"""

    @configclass
    class PolicyCfg(ObsGroup):
        """Observations for policy group (47 × 15 = 705D)."""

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

    policy: PolicyCfg = PolicyCfg()

    @configclass
    class CriticCfg(ObsGroup):
        """Observations for critic group (62 × 15 = 930D)."""

        base_lin_vel = ObsTerm(func=isaac_mdp.base_lin_vel)
        base_ang_vel = ObsTerm(func=isaac_mdp.base_ang_vel, scale=0.2)
        projected_gravity = ObsTerm(func=isaac_mdp.projected_gravity)
        velocity_commands = ObsTerm(func=isaac_mdp.generated_commands, params={"command_name": "base_velocity"})
        joint_pos_rel = ObsTerm(func=isaac_mdp.joint_pos_rel)
        joint_vel_rel = ObsTerm(func=isaac_mdp.joint_vel_rel, scale=0.05)
        joint_effort = ObsTerm(func=isaac_mdp.joint_effort, scale=0.01)
        last_action = ObsTerm(func=isaac_mdp.last_action)
        gait_phase = ObsTerm(func=observations.gait_phase_obs, params={"gate_by_cmd": True, **STAND_GATE_PARAMS})

        def __post_init__(self):
            self.history_length = 15

    critic: CriticCfg = CriticCfg()


@configclass
class FlatBodyV3RewardsCfg:
    """V3 平地行走奖励（继承 V2 最终实机验证配方，按 V3 足底几何与 M01 踝滚电机校准）。"""

    # -- task
    track_lin_vel_xy = RewTerm(
        func=rewards.track_lin_vel_xy_exp,
        weight=3.0,
        params={"sharpness": 8.0, "no_lat_cmd_y_scale": 0.20},
    )
    track_ang_vel_z = RewTerm(
        func=rewards.track_ang_vel_z_exp,
        weight=1.5,
        params={"sharpness": 6.0},
    )
    alive = RewTerm(func=rewards.is_alive, weight=1.5)
    termination_penalty = RewTerm(func=isaac_mdp.is_terminated, weight=-250.0)

    # -- standing
    standing_pose = RewTerm(
        func=rewards.standing_pose_reward,
        weight=2.0,
        params={"error_scale": 0.06, "recovery": True},
    )
    standing_balance = RewTerm(func=rewards.standing_balance_reward, weight=1.0)

    # -- base posture & stability
    flat_orientation = RewTerm(
        func=rewards.flat_orientation_l2,
        weight=-35.0,
        params={"standing_scale": 2.0, "moving_pitch_scale": 1.0},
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
    base_yaw = RewTerm(func=rewards.base_yaw_no_command_l2, weight=-8.0, params={"max_rate": 2.0})

    # -- action smoothness & actuator protection
    action_rate = RewTerm(func=rewards.action_rate_l2, weight=-0.15)
    action_acc = RewTerm(func=rewards.action_acc_l2, weight=-0.06)
    # V3 踝滚换装 M01 (kp=300, kd=5)，保留专门的 .*6 一/二阶动作平滑避免刚性踝高频抖动。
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
    # V3 J6 为 26 Nm M01 电机，且脚板半宽 4.55 cm（满载翻边力矩 ~4.8 Nm），死区放宽至 6.0 Nm (-0.01)，
    # 允许充足支撑控滚与 kd=5 落地阻尼，同时避免大刚度电机暴力撬脚边。
    ankle_roll_torque = RewTerm(
        func=rewards.ankle_torque,
        weight=-0.01,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*6"]),
            "moving_only": True,
            "torque_threshold": 6.0,
        },
    )

    # -- joint posture
    joint_deviation_legs = RewTerm(
        func=rewards.joint_deviation_l1,
        weight=-0.4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*2", ".*6"])},
    )
    # 直行/站立时强锁脚尖正前（根治内八）；转向 (|cmd_yaw|>=0.1) 时自动释放。
    joint_deviation_hip_yaw = RewTerm(
        func=rewards.joint_deviation_l1,
        weight=-3.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*3"]), "no_yaw_cmd_only": True},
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
            # 按 V3 新脚板几何校准：Link_6 下方 47.5 mm 处为胶囊底面，4 边界点对齐 210×92 mm 脚底板。
            "target_height": 0.036,
            "foot_height_offset": W1196_V3_FOOT_HEIGHT_OFFSET,
            "sole_points_xy": W1196_V3_SOLE_POINTS_XY,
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
            "threshold": W1196_V3_FEET_WIDTH,
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "recovery": True,
            "narrow_scale": 1.5,
            "quad_scale": 10.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "double_support_scale": 2.0,
        },
    )
    feet_x_distance = RewTerm(
        func=rewards.feet_x_distance,
        weight=-2.0,
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Link_R6", "Link_L6"], preserve_order=True),
            "recovery": True,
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
        },
    )


@configclass
class FlatBodyV3TerminationsCfg:
    """Termination terms for the MDP."""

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
class FlatBodyV3CurriculumCfg:
    """平地速度范围直接全量采样。"""


@configclass
class FlatBodyV3EnvCfg(ManagerBasedRLEnvCfg):
    """独立平地任务 V3：W1196-SZ V3 全 M01 电机（kp=300, kd=5）。"""

    scene: FlatBodyV3SceneCfg = FlatBodyV3SceneCfg(num_envs=4096, env_spacing=2.5)
    observations: FlatBodyV3ObservationsCfg = FlatBodyV3ObservationsCfg()
    actions: FlatBodyV3ActionsCfg = FlatBodyV3ActionsCfg()
    commands: FlatBodyV3CommandsCfg = FlatBodyV3CommandsCfg()
    rewards: FlatBodyV3RewardsCfg = FlatBodyV3RewardsCfg()
    terminations: FlatBodyV3TerminationsCfg = FlatBodyV3TerminationsCfg()
    events: FlatBodyV3EventCfg = FlatBodyV3EventCfg()
    curriculum: FlatBodyV3CurriculumCfg = FlatBodyV3CurriculumCfg()
    gait: FlatBodyV3GaitCfg = FlatBodyV3GaitCfg()
    push_recovery: FlatBodyV3PushRecoveryCfg = FlatBodyV3PushRecoveryCfg()
    # 关闭正回报截断，保留全部符号梯度（由 termination_penalty=-250 防早死）；
    # 首次启动采用从 V2 m1400 缩 J6 增益后的平滑热启动，直接跳过随机探索早期负回报陷阱。
    use_positive_reward_clipping: bool = False

    def __post_init__(self):
        """Post initialization."""
        self.decimation = 10
        self.episode_length_s = 20.0
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class FlatBodyV3PlayEnvCfg(FlatBodyV3EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32


@configclass
class FlatBodyV3MLPActorCfg:
    """Only the fields that rsl-rl 5.x MLPModel.__init__ accepts."""

    class_name: str = "MLPModel"
    hidden_dims: list = None
    activation: str = "elu"
    obs_normalization: bool = False
    distribution_cfg: dict = None


@configclass
class FlatBodyV3MLPCriticCfg:
    class_name: str = "MLPModel"
    hidden_dims: list = None
    activation: str = "elu"
    obs_normalization: bool = False


@configclass
class FlatBodyV3PPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """V3 平地从零训练 PPO 配置（强镜像约束 mirror_loss_coeff=4.0）。"""

    class_name = "OnPolicyRunner"
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 8000
    save_interval = 200
    clip_actions = 5.0
    check_for_nan = True
    experiment_name = "nlegs_body_flat_v3"
    run_name = "w1196_flat_v3_scratch"
    logger = "tensorboard"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    actor = FlatBodyV3MLPActorCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.45},
    )
    critic = FlatBodyV3MLPCriticCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        class_name="PPO",
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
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

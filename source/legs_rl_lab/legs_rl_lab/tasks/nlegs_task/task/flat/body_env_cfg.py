"""nlegs_body_flat：W1196 平地行走与静止站立 V2 精简重构版本（从零重训）。

核心改进：
1. 资产层：使用严格左右镜像对称的 W1196 USD/XML/URDF（消除 base -7.3 mm 偏心与左腿 +0.158° 偏航误差）。
2. 场景与观测精简：平地直接使用解析平面 terrain_type="plane"，移除 187 点 RayCaster height_scanner 与
   critic height_scan（critic 输入从 3735D 降为 930D，actor 保持 705D 100% 兼容实机部署）。
3. 冗余事件/课程清理：移除空跑的速度课程、移除重叠的 StandingPushController（保留轻量化缓存的
   standing_balance/recovery_stability 机制，避免每步 5 次 CPU<->GPU get_masses 同步），
   将 add_base_mass 移至 startup 并校准单一 push_robot 扰动；移除平地恒 0 的 feet_stumble 及冗余项。
4. 实机 6 项问题定向优化：
   - 高速前倾/猛点头 & 倒退摇晃：开启 flat_orientation moving_pitch_scale=6.0（行走俯仰 -12）、增强 base_angular (-0.12)
   - 深蹲 & 跺脚 & 动作毛刺：加强 base_height (-40, target=0.512)、修正 feet_contact_forces 阈值 300N->150N (-0.003)、
     增强 action_acc (-0.10) 与 energy (-3e-5)
   - 刹停前倾鞠躬 & 扭腰：缩短 resampling_time_range=(4.0, 6.0) 强化起停/换向练习、增强 base_yaw (-1.5)
   - 实机物理质心偏心（右横移/倒退/高速不均）：新增 startup 3D base COM 随机化 (x±2.5cm, y±2.0cm, z±2.0cm)、
     ±10% 电机 PD 增益随机化、.*5/.*2/.*6 零偏随机化，并将 mirror_loss_coeff 提至 4.0
   - 原地转向偏慢/顿挫：转向时自动释放 joint_deviation_hip_yaw，增强 track_ang_vel_z (weight=1.5, sharpness=6.0)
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

from legs_rl_lab.assets.nlegs_v2.nlegs_v2 import (
    W1196_FEET_WIDTH,
    W1196_FOOT_HEIGHT_OFFSET,
    W1196_PD_CFG,
)
from .mdp import actions, commands, events, observations, rewards, symmetry, terminations


STAND_GATE_PARAMS = dict(
    stand_mode="command_gate",
    command_threshold=0.1,
    standing_phase_zero=True,
)


@configclass
class FlatBodyGaitCfg:
    """步态时钟参数（导出至 deploy.yaml，与实机部署完全对齐）。"""

    period: float = 0.6             # 完整周期(s)：支撑 0.33、摆动 0.27、每次双支撑 0.03
    stance_ratio: float = 0.55      # 支撑相占比
    feet_offset: list = [0.0, 0.5]  # 右腿、左腿相位偏移，与足部实体顺序一致
    stand_mode: str = STAND_GATE_PARAMS["stand_mode"]
    command_threshold: float = STAND_GATE_PARAMS["command_threshold"]
    standing_phase_zero: bool = STAND_GATE_PARAMS["standing_phase_zero"]


@configclass
class FlatBodyPushRecoveryCfg:
    """站立受扰时的奖励柔性放松参数（仅用于 standing_pose / standing_balance / feet_x/y）。

    关闭重复的 StandingPushController 外力课程，统一由 FlatBodyEventCfg.push_robot 施加扰动。
    """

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
class FlatBodySceneCfg(InteractiveSceneCfg):
    """W1196 对称机器人 + 解析纯平地（无冗余 RayCaster 与网格地形）。"""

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
    robot: ArticulationCfg = W1196_PD_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")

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
class FlatBodyEventCfg:
    """面向实机 Sim2Real 的高信噪比域随机化配置。"""

    # --- startup（仅初始化执行一次，零每步/每幕 CPU-GPU 同步开销） ---
    physics_material = EventTerm(
        func=isaac_mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            # 覆盖室内真实地面摩擦（瓷砖/地胶/水泥/木地板），避免 mu=0.1 冰面逼出深蹲碎步。
            "static_friction_range": (0.35, 1.25),
            "dynamic_friction_range": (0.30, 1.20),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
        },
    )

    # 2026-11-24 W1196 悬空辨识关节动力学 DR（静/动/粘滞摩擦独立随机化）。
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

    # 关键 Sim2Real DR：覆盖实机 ±2.5 cm 前后重心误差与 6–10 mm 侧向质心偏心（必须用 startup，因底层为累加）。
    base_com_offset = EventTerm(
        func=isaac_mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="base"),
            "com_range": {"x": (-0.025, 0.025), "y": (-0.020, 0.020), "z": (-0.020, 0.020)},
        },
    )

    # 轻度电机 PD 闭环刚度/阻尼离散，覆盖实机左右腿执行器个体差异。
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

    # 编码器标零偏置 DR：重点覆盖踝俯仰 (.*5) 及轻度滚转轴 (.*2/.*6) 零偏。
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

    # 策略关节速度观测一阶低通滤波 DR（实机全机固件实测 tau=16.0 ms / fc=9.9 Hz）。
    joint_vel_lpf = EventTerm(
        func=events.randomize_joint_vel_lpf,
        mode="reset",
        params={
            "tau_range": (0.012, 0.020),
            "asset_cfg": SceneEntityCfg("robot"),
        },
    )

    # --- interval（统一外推扰动，适中幅值与频率，保证抗推同时不逼出防御性深蹲） ---
    push_robot = EventTerm(
        func=isaac_mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(6.0, 10.0),
        params={"velocity_range": {"x": (-0.30, 0.30), "y": (-0.30, 0.30)}},
    )


@configclass
class FlatBodyCommandsCfg:
    """速度命令：缩短重采样间隔至 4~6 s，并保证纯直行/纯横移/纯转向与混合指令均衡覆盖。

    总采样占比：20% 静止站立 + 25% 纯前后 + 15% 纯横移 + 15% 纯原地转向 + 25% 全向混合。
    """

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
class FlatBodyActionsCfg:
    """Action specifications (100% 保持与实机部署一致)."""

    JointPositionAction = isaac_mdp.JointPositionActionCfg(
        class_type=actions.ZeroBiasJointPositionAction,
        asset_name="robot",
        joint_names=[".*"],
        scale=0.25,
        use_default_offset=True,
    )


@configclass
class FlatBodyObservationsCfg:
    """Actor 保持 705D（100% 兼容实机部署）；Critic 去掉平地冗余高程图降至 930D（4× 轻量化）。"""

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
        """Observations for critic group (62 × 15 = 930D, 无冗余 height_scan)."""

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
class FlatBodyRewardsCfg:
    """精简重构后的平地奖励（删去平地死项 feet_stumble 与冗余 ankle_action / joint_vel）。"""

    # -- task（无零截断，保留从零训练全区梯度；alive + termination_penalty 仅影响是否摔倒，收敛后对步态零偏置）
    track_lin_vel_xy = RewTerm(
        func=rewards.track_lin_vel_xy_exp,
        weight=3.0,
        # 直行 (|cmd_y|<0.1) 时 vx 保持满锐度 k=8.0，横向瞬时速度项放宽至 0.20× (k=1.6, 有效权重 4.8 对齐 131300)，
        # 彻底避免策略为压 vy 靠歪身子企鹅摆或夹窄步距作弊；主动横移恢复满锐度 k=8.0。
        params={"sharpness": 8.0, "no_lat_cmd_y_scale": 0.20},
    )
    track_ang_vel_z = RewTerm(
        func=rewards.track_ang_vel_z_exp,
        weight=1.5,
        params={"sharpness": 6.0},
    )
    alive = RewTerm(func=rewards.is_alive, weight=1.5)
    # 仅在非超时摔倒（bad_orientation / base_height）触发：-250 * dt(0.02) = -5.0 一次性重罚，杜绝 10 步秒倒。
    termination_penalty = RewTerm(func=isaac_mdp.is_terminated, weight=-250.0)

    # -- standing（确保起停/受扰恢复梯度清晰）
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
        # 站立 roll/pitch = -70.0；行走 roll/pitch = -35.0，强压宽步距行走时的机身横滚摇摆 (企鹅摆)。
        params={"standing_scale": 2.0, "moving_pitch_scale": 1.0},
    )
    base_height = RewTerm(
        func=rewards.base_height_l2,
        weight=-20.0,
        # 平地 z=0 直接解析求高；0.503 m 对应自然微屈膝步态 (J4≈0.50)，既防深蹲又不把腿逼直。
        params={"target_height": 0.503, "sensor_cfg": None, "moving_only": True},
    )
    # 防止平地行走时支撑膝锁死到 0.06 rad 奇异区（撑杆跳导致高横滚、落地 ±78°/s 扭腰与踝滚抖动）；
    # 仅在行走且膝角 < 0.28 rad (~16°) 时单边起罚，不影响站立姿态且不强迫深蹲。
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
    # 针对 5.8 Nm 踝滚电机设 3.2 Nm 安全死区：允许宽步距正常支撑力矩 (2.5-3.2 Nm) 稳住躯干不歪，
    # 仅对 > 3.2 Nm 的过载风险施加二次硬墙 (-0.04) 防止横移/转向接近饱和。
    ankle_roll_torque = RewTerm(
        func=rewards.ankle_torque,
        weight=-0.04,
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*6"]),
            "moving_only": True,
            "torque_threshold": 3.2,
        },
    )

    # -- joint posture
    joint_deviation_legs = RewTerm(
        func=rewards.joint_deviation_l1,
        weight=-0.4,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*2", ".*6"])},
    )
    # 直行/站立时强锁脚尖正前（从 -0.40 提至 -3.0，根治实机 ±3.2° 内八字）；收到转向指令 (|cmd_yaw|>=0.1) 时自动释放。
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
            # 考核脚底 4 边界点最低真实离地高度 (3.6 cm，高于 131300 且避免摆动末期延迟落地与翘脚尖)。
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
    # 强锁直行/站立两脚横向初始距离 W1196_FEET_WIDTH (0.2518 m)，内缩侧 1.5× + 二次项 + 双脚触地/落地期 2.0×；
    # 收到横移指令 (|cmd_y|>=0.1) 时自动释放，站立抗推外扩仍柔性放松。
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
    # 直行 (|cmd_yaw|<0.1) 5× 加严至 -2.5 根治落地脚跟打滑旋转；主动转向维持 -0.5 不拖慢原地转。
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
    # 针对 10.83 kg (106 N) 整机校准：190 N (~1.8 BW) 起罚，允许干脆全掌平落 (175-195 N) 同时防重跺脚。
    feet_contact_forces = RewTerm(
        func=rewards.contact_forces,
        weight=-0.0010,
        params={
            "threshold": 190.0,
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Link_R6", "Link_L6"], preserve_order=True),
        },
    )
    # 强约束全掌水平落地与支撑（触地期俯仰 -20.0，摆动期 -2.5），彻底消除脚跟线触地打滑甩腰。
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
class FlatBodyTerminationsCfg:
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
class FlatBodyCurriculumCfg:
    """平地速度范围直接全量采样，无空跑课程项。"""


@configclass
class FlatBodyEnvCfg(ManagerBasedRLEnvCfg):
    """独立平地任务 V2：解析平地、无高程图 critic、对称资产 + 3D 质心 DR。"""

    scene: FlatBodySceneCfg = FlatBodySceneCfg(num_envs=4096, env_spacing=2.5)
    observations: FlatBodyObservationsCfg = FlatBodyObservationsCfg()
    actions: FlatBodyActionsCfg = FlatBodyActionsCfg()
    commands: FlatBodyCommandsCfg = FlatBodyCommandsCfg()
    rewards: FlatBodyRewardsCfg = FlatBodyRewardsCfg()
    terminations: FlatBodyTerminationsCfg = FlatBodyTerminationsCfg()
    events: FlatBodyEventCfg = FlatBodyEventCfg()
    curriculum: FlatBodyCurriculumCfg = FlatBodyCurriculumCfg()
    gait: FlatBodyGaitCfg = FlatBodyGaitCfg()
    push_recovery: FlatBodyPushRecoveryCfg = FlatBodyPushRecoveryCfg()
    # 从零训练关闭 clamp(min=0.0)，保留负半区梯度，由 termination_penalty 防止早死摆烂。
    use_positive_reward_clipping: bool = False

    def __post_init__(self):
        """Post initialization."""
        # dt=0.002s (500 Hz 物理) + decimation=10 -> 50 Hz 策略步长，显式 PD 在 .*6 上数值稳定。
        self.decimation = 10
        self.episode_length_s = 20.0
        self.sim.dt = 0.002
        self.sim.render_interval = self.decimation
        self.sim.physics_material = self.scene.terrain.physics_material
        self.sim.physx.gpu_max_rigid_patch_count = 10 * 2**15
        self.scene.contact_forces.update_period = self.sim.dt


@configclass
class FlatBodyPlayEnvCfg(FlatBodyEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 32


@configclass
class FlatBodyMLPActorCfg:
    """Only the fields that rsl-rl 5.x MLPModel.__init__ accepts."""

    class_name: str = "MLPModel"
    hidden_dims: list = None
    activation: str = "elu"
    obs_normalization: bool = False
    distribution_cfg: dict = None


@configclass
class FlatBodyMLPCriticCfg:
    class_name: str = "MLPModel"
    hidden_dims: list = None
    activation: str = "elu"
    obs_normalization: bool = False


@configclass
class FlatBodyPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """平地从零训练 PPO 配置：critic 无高程图 (930D)，强镜像约束 (mirror_loss_coeff=4.0)。"""

    class_name = "OnPolicyRunner"
    seed = 42
    device = "cuda:0"
    num_steps_per_env = 24
    max_iterations = 15000
    save_interval = 200
    clip_actions = 5.0
    check_for_nan = True
    experiment_name = "nlegs_body_flat"
    run_name = "w1196_flat_v2_scratch"
    logger = "tensorboard"
    obs_groups = {"actor": ["policy"], "critic": ["critic"]}
    resume = False
    load_run = ".*"
    load_checkpoint = "model_.*.pt"

    actor = FlatBodyMLPActorCfg(
        hidden_dims=[512, 256, 128],
        activation="elu",
        obs_normalization=False,
        # 0.45 * scale(0.25) ≈ ±6.5° 初始探索，避免 init_std=1.0 在 Kp=300 下随机猛甩导致前期白耗 800 轮降噪声。
        distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.45},
    )
    critic = FlatBodyMLPCriticCfg(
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

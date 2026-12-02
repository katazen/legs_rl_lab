"""W1196-SZ v3 asset configuration (all 12 joints use M01 motor, kp=300, kd=5)."""

from pathlib import Path

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass

from legs_rl_lab.actuators import DelayedDCMotorCfg


_ASSET_DIR = Path(__file__).resolve().parent
# CAD geometry at J1/J4/J5 = -0.1/0.2/-0.1 rad, with capsule soles on a plane (z = -0.044 - 0.0035 = -0.0475 below Link_6).
W1196_V3_NOMINAL_BASE_HEIGHT = 0.51772
W1196_V3_FEET_WIDTH = 0.251789
W1196_V3_FOOT_HEIGHT_OFFSET = 0.0475
# Capsule sole boundary points in Link_R6/L6 local frame (heel, toe, outer/inner edges).
W1196_V3_SOLE_POINTS_XY = (
    (-0.0618, 0.0),
    (0.1441, 0.0),
    (0.041, 0.0455),
    (0.041, -0.0455),
)


@configclass
class W1196V3ArticulationCfg(ArticulationCfg):
    joint_sdk_names: list[str] | None = None
    soft_joint_pos_limit_factor = 0.95


W1196_V3_CFG = W1196V3ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=str(_ASSET_DIR / "w1196" / "w1196.usd"),
        activate_contact_sensors=True,
        rigid_props=sim_utils.RigidBodyPropertiesCfg(
            disable_gravity=False,
            retain_accelerations=False,
            linear_damping=0.0,
            angular_damping=0.0,
            max_linear_velocity=1000.0,
            max_angular_velocity=1000.0,
            max_depenetration_velocity=1.0,
        ),
        articulation_props=sim_utils.ArticulationRootPropertiesCfg(
            enabled_self_collisions=True,
            solver_position_iteration_count=8,
            solver_velocity_iteration_count=4,
        ),
    ),
    articulation_root_prim_path="/base/base",
    init_state=ArticulationCfg.InitialStateCfg(
        # Nominal sole clearance is about 3.7 cm; all values are metres/radians.
        pos=(0.0, 0.0, 0.555),
        joint_pos={".*1": -0.1, ".*4": 0.2, ".*5": -0.1},
        joint_vel={".*": 0.0},
    ),
    # All 12 joints (J1–J6) use the same M01 actuator with kp=300, kd=5.
    actuators={
        "legs": DelayedDCMotorCfg(
            joint_names_expr=[".*1", ".*2", ".*3", ".*4", ".*5", ".*6"],
            effort_limit=26.0,
            effort_limit_sim=26.0,
            saturation_effort=26.0,
            velocity_limit=6.0,
            velocity_limit_sim=6.0,
            stiffness={".*": 300.0},
            damping={".*": 5.0},
            armature=0.0509,
            friction=0.5,
            dynamic_friction=0.5,
            min_delay=1,
            max_delay=5,
        ),
    },
    joint_sdk_names=[
        "joint_R1", "joint_R2", "joint_R3", "joint_R4", "joint_R5", "joint_R6",
        "joint_L1", "joint_L2", "joint_L3", "joint_L4", "joint_L5", "joint_L6",
    ],
)


# W1196-SZ v3 纯 DelayedPD 资产配置（全 12 关节同款 M01 电机，kp=300, kd=5，配合 sim.dt=0.002s, decimation=10）。
W1196_V3_PD_CFG = W1196_V3_CFG.replace(
    actuators={
        "legs": DelayedPDActuatorCfg(
            joint_names_expr=[".*1", ".*2", ".*3", ".*4", ".*5", ".*6"],
            effort_limit=26.0,
            effort_limit_sim=26.0,
            velocity_limit=12.0,
            velocity_limit_sim=12.0,
            stiffness={".*": 300.0},
            damping={".*": 5.0},
            armature=0.048,
            friction=0.45,
            dynamic_friction=0.45,
            viscous_friction=0.0,
            min_delay=2,
            max_delay=6,
        ),
    },
)

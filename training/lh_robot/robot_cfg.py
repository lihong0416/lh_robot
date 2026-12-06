# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause

"""HY asset configuration mapped onto the official DeepRobotics M20 training strategy.

Only HY-specific facts differ:
- USD path / joint names / body names
- verified initial pose
- measured standing root height
- HY actuator effort / velocity limits

The M20 actuator gains and delay model are preserved:
legs Kp/Kd=80/2, wheels Kp/Kd=0/0.6, min_delay=0, max_delay=1.
"""

import os

import isaaclab.sim as sim_utils
from isaaclab.actuators import DelayedPDActuatorCfg
from isaaclab.assets import ArticulationCfg


HY_USD_PATH = os.environ.get(
    "HY_USD_PATH",
    "/home/lh/hrzp_pro/rl_ws/urdf_to_mujoco_isaaclab/HY/usd/HY-25-100 中狗-URDF.usd",
)

# Native USD order, verified from IsaacLab.
HY_LEG_JOINT_NAMES = [
    "LF_hip_joint", "LH_hip_joint", "RF_hip_joint", "RH_hip_joint",
    "LF_thigh_joint", "LH_thigh_joint", "RF_thigh_joint", "RH_thigh_joint",
    "LF_calf_joint", "LH_calf_joint", "RF_calf_joint", "RH_calf_joint",
]
HY_WHEEL_JOINT_NAMES = [
    "LF_foot_joint", "LH_foot_joint", "RF_foot", "RH_foot_joint",
]
HY_POLICY_JOINT_NAMES = HY_LEG_JOINT_NAMES + HY_WHEEL_JOINT_NAMES

HY_WHEEL_BODY_NAMES = ["LF_foot", "LH_foot", "RF_foot", "RH_foot"]

# Measured in IsaacLab/PhysX with the verified pose.
HY_SPAWN_BASE_HEIGHT = 0.42
HY_STANDING_BASE_HEIGHT = 0.42

HY_CFG = ArticulationCfg(
    spawn=sim_utils.UsdFileCfg(
        usd_path=HY_USD_PATH,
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
            enabled_self_collisions=False,
            solver_position_iteration_count=4,
            solver_velocity_iteration_count=1,
        ),
    ),
    init_state=ArticulationCfg.InitialStateCfg(
        pos=(0.0, 0.0, HY_SPAWN_BASE_HEIGHT),
        joint_pos={
            ".*_hip_joint": 0.0,
            "(LF|RF)_thigh_joint": 0.70,
            "(LH|RH)_thigh_joint": -0.70,
            "(LF|RF)_calf_joint": -1.30,
            "(LH|RH)_calf_joint": 1.30,
            "(LF_foot_joint|LH_foot_joint|RF_foot|RH_foot_joint)": 0.0,
        },
        joint_vel={".*": 0.0},
    ),
    soft_joint_pos_limit_factor=0.9,
    actuators={
        "joint": DelayedPDActuatorCfg(
            joint_names_expr=[
                ".*_hip_joint",
                ".*_thigh_joint",
                ".*_calf_joint",
            ],
            # HY source-URDF limits.
            effort_limit=140.0,
            velocity_limit=15.18,
            # Official M20 PD and delay.
            stiffness=80.0,
            damping=2.0,
            friction=0.0,
            armature=0.01,
            min_delay=0,
            max_delay=1,
        ),
        "wheel": DelayedPDActuatorCfg(
            joint_names_expr=[
                "LF_foot_joint",
                "LH_foot_joint",
                "RF_foot",
                "RH_foot_joint",
            ],
            # HY source-URDF limits.
            effort_limit=28.68,
            velocity_limit=99.0,
            # Official M20 wheel PD and delay.
            stiffness=0.0,
            damping=0.6,
            friction=0.0,
            armature=0.001,
            min_delay=0,
            max_delay=1,
        ),
    },
)

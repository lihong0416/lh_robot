# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause

"""DeepRobotics M20 strategy mapped to HY and optimized for flat-to-rough transfer.

Robot-specific mappings retain the HY USD, names, initial pose, measured height
and actuator limits.  Two deliberate terrain adaptations are added on top of
the public M20 baseline: 30% flat rehearsal during rough training and a
height-scan-gated orientation penalty that permits terrain-required body tilt.
"""

import copy
import math

import numpy as np
import trimesh

import isaaclab.envs.mdp as mdp
import isaaclab.terrains as terrain_gen
from isaaclab.terrains.height_field import hf_terrains
from isaaclab.terrains.height_field.utils import height_field_to_mesh
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass
from .scene_cfg import (
    ActionsCfg as BaseActionsCfg,
    CurriculumCfg as BaseCurriculumCfg,
    EventCfg as BaseEventCfg,
    LocomotionVelocityRoughEnvCfg,
    ObservationsCfg as BaseObservationsCfg,
    RewardsCfg as BaseRewardsCfg,
    TerminationsCfg as BaseTerminationsCfg,
)

from . import base_mdp as hy_mdp
from .robot_cfg import (
    HY_CFG,
    HY_LEG_JOINT_NAMES,
    HY_POLICY_JOINT_NAMES,
    HY_WHEEL_BODY_NAMES,
    HY_WHEEL_JOINT_NAMES,
    HY_STANDING_BASE_HEIGHT,
)

HIPX_JOINT_NAMES = [name for name in HY_LEG_JOINT_NAMES if "_hip_joint" in name]
HIPY_JOINT_NAMES = [name for name in HY_LEG_JOINT_NAMES if "_thigh_joint" in name]
KNEE_JOINT_NAMES = [name for name in HY_LEG_JOINT_NAMES if "_calf_joint" in name]

LEG_ACTION_SCALE = {
    ".*_hip_joint": 0.125,
    "^(?!.*_hip_joint).*": 0.25,
}
WHEEL_ACTION_SCALE = 5.0

# Seven-stage curriculum:
#   levels 0--5: original rough terrains, scaled to difficulty 0.0--0.90;
#   level 6:     one finite platform, 0.20--0.35 m high.
ROUGH_CURRICULUM_LEVELS = 6
TOTAL_TERRAIN_LEVELS = 7
ROUGH_DIFFICULTY_MAX = 0.90
ROUGH_DIFFICULTY_BOUNDARY = ROUGH_CURRICULUM_LEVELS / TOTAL_TERRAIN_LEVELS
PLATFORM_MIN_HEIGHT = 0.20
PLATFORM_MAX_HEIGHT = 0.35
PLATFORM_START_X = 3.0
PLATFORM_LENGTH = 2.0
PLATFORM_FLOOR_THICKNESS = 0.10
PLATFORM_SPAWN_X = 1.0


def _box(extents, center):
    return trimesh.creation.box(
        extents=tuple(float(value) for value in extents),
        transform=trimesh.transformations.translation_matrix(
            tuple(float(value) for value in center
        )),
    )


def _single_platform_terrain(difficulty, cfg):
    """One raised platform with lower ground before and after it."""
    size_x, size_y = map(float, cfg.size)
    platform_end_x = PLATFORM_START_X + PLATFORM_LENGTH
    if size_x <= platform_end_x + 1.0 or size_y < 2.0:
        raise ValueError(f"HY single-platform terrain requires a larger tile, got {cfg.size}")

    progress = np.clip(
        (float(difficulty) - ROUGH_DIFFICULTY_BOUNDARY)
        / (1.0 - ROUGH_DIFFICULTY_BOUNDARY),
        0.0,
        1.0,
    )
    height = PLATFORM_MIN_HEIGHT + progress * (
        PLATFORM_MAX_HEIGHT - PLATFORM_MIN_HEIGHT
    )
    floor = _box(
        (size_x, size_y, PLATFORM_FLOOR_THICKNESS),
        (size_x / 2.0, size_y / 2.0, -PLATFORM_FLOOR_THICKNESS / 2.0),
    )
    platform = _box(
        (PLATFORM_LENGTH, size_y, height),
        (PLATFORM_START_X + PLATFORM_LENGTH / 2.0, size_y / 2.0, height / 2.0),
    )
    origin = np.asarray((PLATFORM_SPAWN_X, size_y / 2.0, 0.0), dtype=np.float32)
    return [floor, platform], origin


def _level_aware_terrain(difficulty, cfg):
    """Use original terrain in levels 0--5 and one platform in level 6."""
    if float(difficulty) >= ROUGH_DIFFICULTY_BOUNDARY:
        return _single_platform_terrain(difficulty, cfg)
    if cfg.base_terrain is None:
        raise RuntimeError("Level-aware terrain is missing its original terrain config")
    base_cfg = copy.deepcopy(cfg.base_terrain)
    base_cfg.size = cfg.size
    rough_difficulty = np.clip(
        float(difficulty) / ROUGH_DIFFICULTY_BOUNDARY * ROUGH_DIFFICULTY_MAX,
        0.0,
        ROUGH_DIFFICULTY_MAX,
    )
    return base_cfg.function(float(rough_difficulty), base_cfg)


@configclass
class HYLevelAwareTerrainCfg(terrain_gen.SubTerrainBaseCfg):
    function = _level_aware_terrain
    base_terrain: object = None


def _enable_platform_curriculum(generator) -> None:
    """Keep 30% flat replay in every row and platform-wrap other columns."""
    wrapped = {}
    for name, cfg in generator.sub_terrains.items():
        if name == "flat":
            wrapped[name] = copy.deepcopy(cfg)
        else:
            wrapped[name] = HYLevelAwareTerrainCfg(
                proportion=float(cfg.proportion),
                base_terrain=copy.deepcopy(cfg),
            )
    generator.sub_terrains = wrapped


@height_field_to_mesh
def _random_rough_with_flat_spawn(difficulty, cfg):
    """Generate random rough terrain with a flat 2 m square at its center."""
    height_field = hf_terrains.random_uniform_terrain.__wrapped__(difficulty, cfg)
    half_width = int(1.0 / cfg.horizontal_scale)
    center_x = height_field.shape[0] // 2
    center_y = height_field.shape[1] // 2
    height_field[
        center_x - half_width : center_x + half_width + 1,
        center_y - half_width : center_y + half_width + 1,
    ] = 0
    return height_field


@configclass
class HYActionsCfg(BaseActionsCfg):
    joint_pos = hy_mdp.JointPositionActionCfg(
        asset_name="robot",
        joint_names=HY_LEG_JOINT_NAMES,
        scale=LEG_ACTION_SCALE,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )
    wheel_vel = hy_mdp.JointVelocityActionCfg(
        asset_name="robot",
        joint_names=HY_WHEEL_JOINT_NAMES,
        scale=WHEEL_ACTION_SCALE,
        use_default_offset=True,
        clip={".*": (-100.0, 100.0)},
        preserve_order=True,
    )


@configclass
class HYObservationsCfg(BaseObservationsCfg):
    critic: object = None


@configclass
class BaseEventsCfgHY(BaseEventCfg):
    base_com: EventTerm | None = None
    actuator_gains: EventTerm | None = None


@configclass
class HYCurriculumCfg(BaseCurriculumCfg):
    terrain_levels = CurrTerm(func=hy_mdp.terrain_levels_vel)


@configclass
class HYTerminationsCfg(BaseTerminationsCfg):
    bad_orientation_2 = DoneTerm(
        func=hy_mdp.bad_orientation,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "max_abs_projected_gravity_xy": 0.82,
        },
    )


@configclass
class BaseRewardsCfgHY(BaseRewardsCfg):
    feet_air_time: RewTerm | None = None
    feet_slide: RewTerm | None = None

    leg_joint_torques_l2: RewTerm | None = None
    leg_joint_acc_l2: RewTerm | None = None
    wheel_joint_acc_l2: RewTerm | None = None
    hipx_joint_pos_penalty: RewTerm | None = None
    hipy_joint_pos_penalty: RewTerm | None = None
    knee_joint_pos_penalty: RewTerm | None = None
    joint_mirror: RewTerm | None = None
    action_smooth_l2: RewTerm | None = None
    contact_forces_hy: RewTerm | None = None
    feet_air_time_ang_z_hy: RewTerm | None = None
    feet_slide_ang_z_cmd: RewTerm | None = None
    rotation_gait_status: RewTerm | None = None
    rotation_gait_symmetry: RewTerm | None = None
    bad_orientation_penalty: RewTerm | None = None
    platform_front_stall: RewTerm | None = None


def _disable_zero_weight_rewards(cfg) -> None:
    for name in cfg.rewards.__dict__:
        term = getattr(cfg.rewards, name)
        if term is not None and hasattr(term, "weight") and term.weight == 0:
            setattr(cfg.rewards, name, None)


def _set_flat_rehearsal_proportion(generator, flat_proportion: float = 0.30) -> None:
    """Reserve an exact terrain-generator share for flat-ground rehearsal.

    Terrain curriculum changes the difficulty row but not the terrain-type
    column.  Consequently the environments assigned to this plane terrain stay
    flat throughout rough training, while all rewards and commands still come
    from :class:`BaseLocomotionEnvCfg`.
    """
    flat_proportion = float(flat_proportion)
    if not 0.0 < flat_proportion < 1.0:
        raise ValueError("flat_proportion must be strictly between 0 and 1")

    sub_terrains = generator.sub_terrains
    rough_terrains = {
        name: cfg for name, cfg in sub_terrains.items() if name != "flat"
    }
    rough_total = sum(float(cfg.proportion) for cfg in rough_terrains.values())
    if rough_total <= 0.0:
        raise ValueError("rough terrain proportions must have a positive sum")

    rough_share = 1.0 - flat_proportion
    for cfg in rough_terrains.values():
        cfg.proportion = rough_share * float(cfg.proportion) / rough_total

    flat_cfg = sub_terrains.get("flat")
    if flat_cfg is None:
        flat_cfg = terrain_gen.MeshPlaneTerrainCfg(proportion=flat_proportion)
    else:
        flat_cfg.proportion = flat_proportion

    # Keep the flat type explicit and deterministic in the generated layout.
    generator.sub_terrains = {"flat": flat_cfg, **rough_terrains}


@configclass
class BaseLocomotionEnvCfg(LocomotionVelocityRoughEnvCfg):
    actions: HYActionsCfg = HYActionsCfg()
    curriculum: HYCurriculumCfg = HYCurriculumCfg()
    observations: HYObservationsCfg = HYObservationsCfg()
    events: BaseEventsCfgHY = BaseEventsCfgHY()
    rewards: BaseRewardsCfgHY = BaseRewardsCfgHY()
    terminations: HYTerminationsCfg = HYTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()

        self.scene.robot = HY_CFG.replace(prim_path="{ENV_REGEX_NS}/Robot")
        self.scene.height_scanner.prim_path = "{ENV_REGEX_NS}/Robot/base"

        # M20 timing used by the mapped IsaacLab task.
        self.sim.dt = 0.005
        self.decimation = 4
        self.sim.render_interval = self.decimation
        self.episode_length_s = 20.0

        # ---------------- Observations: official M20 ----------------
        self.observations.critic = copy.deepcopy(self.observations.policy)
        self.observations.critic.enable_corruption = False

        self.observations.policy.base_lin_vel = None
        self.observations.policy.height_scan = None

        for group in (self.observations.policy, self.observations.critic):
            group.base_ang_vel.scale = 0.25
            group.joint_pos.scale = 1.0
            group.joint_vel.scale = 0.05

            group.joint_pos.func = hy_mdp.joint_pos_rel_without_wheel
            group.joint_pos.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=HY_POLICY_JOINT_NAMES, preserve_order=True
            )
            group.joint_pos.params["wheel_asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=HY_WHEEL_JOINT_NAMES, preserve_order=True
            )
            group.joint_vel.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=HY_POLICY_JOINT_NAMES, preserve_order=True
            )

        # ---------------- Actions: exact official M20 scales ----------------
        # leg hipx = 0.125; all other leg joints = 0.25; wheel velocity = 5.0

        # ---------------- Commands: official M20 ----------------
        self.commands.base_velocity.class_type = hy_mdp.HYVelocityCommand
        self.commands.base_velocity.rel_standing_envs = 0.0
        self.commands.base_velocity.resampling_time_range = (10.0, 10.0)
        self.commands.base_velocity.ranges.lin_vel_x = (-2.0, 2.0)
        self.commands.base_velocity.ranges.lin_vel_y = (-1.0, 1.0)
        self.commands.base_velocity.ranges.ang_vel_z = (-1.0, 1.0)

        # Official fixed-proportion samples are implemented in HYVelocityCommand:
        # zero=15%, pure-y=2%, pure-x=2%, pure-yaw=20%.
        # Level 6 keeps this same full random speed and yaw distribution. Its
        # active planar command is transformed into the robot body frame so its
        # current world-X component points toward the platform crossing target;
        # robot heading, speed, lateral variation and yaw rate stay randomized.

        for name in ("command_levels", "command_x_levels", "command_y_levels", "command_z_levels"):
            if hasattr(self.curriculum, name):
                setattr(self.curriculum, name, None)

        # ---------------- Terrain curriculum ----------------
        # Start at levels 0--2; levels 0--5 are rough and level 6 is platform.
        self.scene.terrain.max_init_terrain_level = 2

        generator = self.scene.terrain.terrain_generator
        if generator is not None:
            generator.num_rows = TOTAL_TERRAIN_LEVELS
            generator.difficulty_range = (0.0, 1.0)

            # 30% of rough-training environments always rehearse on a plane.
            # They use this same rough MDP/reward strategy; there is no second
            # flat policy or flat reward set after the transfer.
            _set_flat_rehearsal_proportion(generator, flat_proportion=0.30)

            if "boxes" in generator.sub_terrains:
                generator.sub_terrains["boxes"].grid_height_range = (0.025, 0.16)
            if "random_rough" in generator.sub_terrains:
                generator.sub_terrains["random_rough"].noise_range = (0.01, 0.16)
                generator.sub_terrains["random_rough"].noise_step = 0.01
                # Unlike the other rough terrain types, random-uniform terrain
                # has no built-in center platform. Add one only for spawning;
                # the surrounding terrain remains random rough terrain.
                generator.sub_terrains["random_rough"].function = _random_rough_with_flat_spawn

            # Preserve 30% flat columns at every level. Remaining columns use
            # original rough terrain at levels 0--5 and one platform at level 6.
            _enable_platform_curriculum(generator)

        # ---------------- Randomization: official M20 ranges ----------------
        if getattr(self.events, "physics_material", None) is not None:
            term = self.events.physics_material
            term.params["asset_cfg"].body_names = ".*"
            term.params["static_friction_range"] = (0.35, 1.50)
            term.params["dynamic_friction_range"] = (0.35, 1.50)
            term.params["restitution_range"] = (0.0, 0.70)

        if getattr(self.events, "add_base_mass", None) is not None:
            self.events.add_base_mass.params["asset_cfg"].body_names = "base"

        self.events.base_com = EventTerm(
            func=mdp.randomize_rigid_body_com,
            mode="startup",
            params={
                "asset_cfg": SceneEntityCfg("robot", body_names="base"),
                "com_range": {
                    "x": (-0.03, 0.03),
                    "y": (-0.03, 0.03),
                    "z": (-0.02, 0.02),
                },
            },
        )

        if getattr(self.events, "base_external_force_torque", None) is not None:
            self.events.base_external_force_torque.params["asset_cfg"].body_names = "base"

        if getattr(self.events, "reset_base", None) is not None:
            self.events.reset_base.func = hy_mdp.reset_root_state_level_aware
            # Use the same random position, attitude and velocity reset on
            # every terrain level, including Level 6.
            self.events.reset_base.params = {
                "pose_range": {
                    "x": (-0.5, 0.5),
                    "y": (-0.5, 0.5),
                    "z": (0.0, 0.0),
                    "roll": (-0.3, 0.3),
                    "pitch": (-0.3, 0.3),
                    "yaw": (-3.14, 3.14),
                },
                "velocity_range": {
                    "x": (-0.2, 0.2),
                    "y": (-0.2, 0.2),
                    "z": (-0.2, 0.2),
                    "roll": (-0.05, 0.05),
                    "pitch": (-0.05, 0.05),
                    "yaw": (0.0, 0.0),
                },
                "asset_cfg": SceneEntityCfg("robot"),
                "platform_start_level": ROUGH_CURRICULUM_LEVELS,
            }

        # ---------------- Rewards: official M20 values ----------------
        self.rewards.is_terminated = None

        self.rewards.lin_vel_z_l2.weight = -2.0
        self.rewards.ang_vel_xy_l2.weight = -0.02
        # Binary terrain-type switch: keep the original -50 regularizer on the
        # 30% plane rehearsal terrain and use exactly -1 on every complex type.
        # There is no intermediate height-span interpolation.
        self.rewards.flat_orientation_l2.func = (
            hy_mdp.terrain_type_flat_orientation_l2
        )
        self.rewards.flat_orientation_l2.weight = -50.0
        self.rewards.flat_orientation_l2.params = {
            "asset_cfg": SceneEntityCfg("robot"),
            "complex_scale": 0.04,
        }

        if getattr(self.rewards, "base_height_l2", None) is not None:
            # Official M20 weight is zero. HY target is mapped to measured 0.42 m.
            self.rewards.base_height_l2.weight = 0.0
            self.rewards.base_height_l2.params["target_height"] = HY_STANDING_BASE_HEIGHT
            self.rewards.base_height_l2.params["asset_cfg"].body_names = ["base"]

        self.rewards.dof_torques_l2 = None
        self.rewards.dof_acc_l2 = None
        self.rewards.dof_pos_limits = None

        self.rewards.leg_joint_torques_l2 = RewTerm(
            func=hy_mdp.joint_torques_l2,
            weight=-2.5e-5,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=HY_LEG_JOINT_NAMES)},
        )
        self.rewards.leg_joint_acc_l2 = RewTerm(
            func=mdp.joint_acc_l2,
            weight=-2.0e-7,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=HY_LEG_JOINT_NAMES)},
        )
        self.rewards.wheel_joint_acc_l2 = RewTerm(
            func=mdp.joint_acc_l2,
            weight=-1.0e-7,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=HY_WHEEL_JOINT_NAMES)},
        )

        if getattr(self.rewards, "stand_still", None) is not None:
            self.rewards.stand_still.weight = -1.0
            self.rewards.stand_still.params["asset_cfg"].joint_names = HY_LEG_JOINT_NAMES
            self.rewards.stand_still.params["command_threshold"] = 0.1

        common_joint_penalty = {
            "command_name": "base_velocity",
            "stand_still_scale": 5.0,
            "velocity_threshold": 0.5,
            "command_threshold": 0.1,
        }

        self.rewards.hipx_joint_pos_penalty = RewTerm(
            func=hy_mdp.joint_pos_penalty,
            weight=-3.0,
            params={
                **common_joint_penalty,
                "asset_cfg": SceneEntityCfg("robot", joint_names=HIPX_JOINT_NAMES),
                # Normal flat-ground forward motion uses 50% of the standing
                # posture penalty: 2.5x here versus the 5.0x standing scale.
                "flat_forward_penalty_scale": 2.5,
            },
        )

        conditional = {
            **common_joint_penalty,
            "ang_cmd_threshold": 0.1,
            "y_cmd_threshold": 0.1,
            "xy_norm_max": 0.1,
            "xz_norm_max": 0.1,
            "sensor_cfg": SceneEntityCfg("height_scanner"),
            "terrain_height_threshold": 0.06,
            "high_terrain_penalty_scale": 0.1,
            # Normal flat-ground forward motion uses 50% of the standing
            # posture penalty. Pure yaw/lateral motion still keeps 20%.
            "flat_forward_penalty_scale": 2.5,
            "turn_side_penalty_scale": 0.2,
        }

        self.rewards.hipy_joint_pos_penalty = RewTerm(
            func=hy_mdp.joint_pos_penalty_except_turn_side_cmd,
            weight=-1.5,
            params={
                **conditional,
                "asset_cfg": SceneEntityCfg("robot", joint_names=HIPY_JOINT_NAMES),
            },
        )

        self.rewards.knee_joint_pos_penalty = RewTerm(
            func=hy_mdp.joint_pos_penalty_except_turn_side_cmd,
            weight=-0.75,
            params={
                **conditional,
                "asset_cfg": SceneEntityCfg("robot", joint_names=KNEE_JOINT_NAMES),
            },
        )

        self.rewards.joint_mirror = RewTerm(
            func=hy_mdp.joint_mirror,
            weight=-0.03,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "mirror_joints": [
                    [
                        "(LF|RF)_(hip|thigh|calf)_joint",
                        "(RH|LH)_(hip|thigh|calf)_joint",
                    ],
                ],
            },
        )

        self.rewards.action_rate_l2.func = hy_mdp.action_rate_l2
        self.rewards.action_rate_l2.weight = -0.01
        self.rewards.action_smooth_l2 = RewTerm(
            func=hy_mdp.action_smooth_l2,
            weight=-0.025,
        )

        if getattr(self.rewards, "undesired_contacts", None) is not None:
            self.rewards.undesired_contacts.weight = -1.0
            self.rewards.undesired_contacts.params["sensor_cfg"].body_names = [
                "^(?!LF_foot$|LH_foot$|RF_foot$|RH_foot$).*"
            ]

        self.rewards.contact_forces_hy = RewTerm(
            func=hy_mdp.contact_forces,
            weight=-1.5e-4,
            params={
                "threshold": 100.0,
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=HY_WHEEL_BODY_NAMES,
                ),
            },
        )

        self.rewards.platform_front_stall = RewTerm(
            func=hy_mdp.platform_front_stall_penalty,
            weight=-5.0,
            params={
                "command_name": "base_velocity",
                "asset_cfg": SceneEntityCfg("robot"),
                "platform_start_level": ROUGH_CURRICULUM_LEVELS,
                "front_x_range": (0.5, 2.0),
                "command_threshold": 0.1,
                "speed_threshold": 0.1,
                "grace_time": 1.0,
                "max_excess_time": 3.0,
            },
        )

        self.rewards.track_lin_vel_xy_exp.func = hy_mdp.track_lin_vel_xy_exp
        self.rewards.track_lin_vel_xy_exp.weight = 5.0
        self.rewards.track_lin_vel_xy_exp.params["std"] = math.sqrt(0.5)

        self.rewards.track_ang_vel_z_exp.func = hy_mdp.track_ang_vel_z_exp
        self.rewards.track_ang_vel_z_exp.weight = 3.0
        self.rewards.track_ang_vel_z_exp.params["std"] = math.sqrt(0.5)

        # Official M20 explicitly rewards yaw-triggered wheel air-time.
        self.rewards.feet_air_time_ang_z_hy = RewTerm(
            func=hy_mdp.feet_air_time_ang_z_cmd_hy,
            weight=5.0,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=HY_WHEEL_BODY_NAMES,
                ),
                "threshold": 0.2,
                "cmd_threshold": 0.5,
                "foot_height_threshold": 0.0,
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=HY_WHEEL_BODY_NAMES,
                ),
            },
        )

        self.rewards.feet_slide_ang_z_cmd = RewTerm(
            func=hy_mdp.feet_slide_ang_z_cmd,
            weight=-2.0,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg(
                    "contact_forces",
                    body_names=HY_WHEEL_BODY_NAMES,
                ),
                "asset_cfg": SceneEntityCfg(
                    "robot",
                    body_names=HY_WHEEL_BODY_NAMES,
                ),
            },
        )

        self.rewards.rotation_gait_status = RewTerm(
            func=hy_mdp.rotation_gait_status,
            weight=0.5,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces"),
                "asset_cfg": SceneEntityCfg("robot"),
                "group_a_body_names": ["LF_foot", "RH_foot"],
                "group_b_body_names": ["RF_foot", "LH_foot"],
                "target_height": 0.05,
                "lin_vel_threshold": 0.1,
                "ang_vel_threshold": 0.5,
            },
        )

        self.rewards.rotation_gait_symmetry = RewTerm(
            func=hy_mdp.RotationGaitSymmetry,
            weight=2.0,
            params={
                "command_name": "base_velocity",
                "sensor_cfg": SceneEntityCfg("contact_forces"),
                "group_a_body_names": ["LF_foot", "RH_foot"],
                "group_b_body_names": ["RF_foot", "LH_foot"],
                "target_duty": 0.5,
                "std": 0.2,
                "lin_vel_threshold": 0.1,
                "ang_vel_threshold": 0.5,
            },
        )

        self.rewards.bad_orientation_penalty = RewTerm(
            func=hy_mdp.bad_orientation_penalty,
            weight=-1000.0,
            params={
                "asset_cfg": SceneEntityCfg("robot"),
                "max_abs_projected_gravity_xy": 0.82,
            },
        )

        if hasattr(self.terminations, "base_contact"):
            self.terminations.base_contact = None
        if hasattr(self.terminations, "illegal_contact"):
            self.terminations.illegal_contact = None

        if self.__class__.__name__ == "BaseLocomotionEnvCfg":
            _disable_zero_weight_rewards(self)

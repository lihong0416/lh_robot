"""HY_1021 environment: robot I/O, history MLP and terrain-adaptive shaping.

Shared scene/reward defaults live in local modules; this class applies the
effective HY_1021 training settings without inheriting another task branch.
"""
import copy
from dataclasses import fields
import isaaclab.envs.mdp as base_mdp
import isaaclab.terrains as terrain_gen
from isaaclab.managers import EventTermCfg, ObservationGroupCfg, ObservationTermCfg, RewardTermCfg, SceneEntityCfg
from isaaclab.managers import CurriculumTermCfg
from isaaclab.utils import configclass

from .base_env_cfg import BaseLocomotionEnvCfg, BaseEventsCfgHY
from .reward_cfg import StationaryRewardsCfg
from .robot_cfg import HY_LEG_JOINT_NAMES, HY_WHEEL_JOINT_NAMES, HY_WHEEL_BODY_NAMES
from .actions import DeploymentActionCfg
from . import base_mdp as hy_mdp, rewards as hy_np3o_mdp
from .mdp import DeploymentObservation, CriticObservation, cache_physics, reference_body_force
from .actuators import StrengthRandomizedPDActuator, randomize_motor_strength
from .terrain_rewards import (
    terrain_coordinated_leg_posture, terrain_coordinated_joint_mirror, ExcessSwingClearance,
    high_obstacle_orientation, high_obstacle_torques_l2, flat_rolling_leg_motion,
    insufficient_wheel_support, terrain_relative_body_height,
)
from .contract import FOOT_NAMES, LEG_KP, LEG_KD, WHEEL_KP, WHEEL_KD, JOINT_NAMES, DEFAULT_Q, LIN_X_RANGE, LIN_Y_RANGE, YAW_RANGE
from .commands import HY1021VelocityCommand, HY1021VelocityCommandCfg
from .terrains import configure_course
from .course_mdp import terrain_levels_vel, platform_front_stall_penalty, terrain_progress_metrics
from .collision_audit import audit_body_collisions


@configclass
class HY1021EventsCfg(BaseEventsCfgHY):
    full_body_collision_audit = EventTermCfg(func=audit_body_collisions, mode="startup")
    motor_strength = EventTermCfg(
        func=randomize_motor_strength, mode="startup", params={"strength_range": (0.9, 1.1)},
    )
    reference_disturbance = EventTermCfg(
        func=reference_body_force, mode="interval", interval_range_s=(.16, .16), is_global_time=True,
        params={"asset_cfg": SceneEntityCfg("robot", body_names="base"), "force_range": (-30., 30.)},
    )
    # Must remain after ALL startup randomizers: Critic sees actual properties.
    hy1021_cache_physics = EventTermCfg(func=cache_physics, mode="startup")


@configclass
class ActionsCfg:
    joints = DeploymentActionCfg()


@configclass
class PolicyObsCfg(ObservationGroupCfg):
    deployment = ObservationTermCfg(func=DeploymentObservation)
    enable_corruption = True
    concatenate_terms = True


@configclass
class CriticObsCfg(ObservationGroupCfg):
    privileged = ObservationTermCfg(func=CriticObservation)
    enable_corruption = False
    concatenate_terms = True


@configclass
class HY1021RewardsCfg(StationaryRewardsCfg):
    excess_swing_clearance: RewardTermCfg | None = None
    flat_rolling_leg_motion: RewardTermCfg | None = None
    insufficient_wheel_support: RewardTermCfg | None = None
    terrain_relative_body_height: RewardTermCfg | None = None


@configclass
class HY1021RoughEnvCfg(BaseLocomotionEnvCfg):
    rewards: HY1021RewardsCfg = HY1021RewardsCfg()
    events: HY1021EventsCfg = HY1021EventsCfg()

    def __post_init__(self):
        super().__post_init__()
        # Track commands without prescribing a diagonal 50%-duty airborne gait.
        # Wheel-center lateral velocity is not wheel/ground slip; its old penalty
        # also rewarded avoiding contact during turns. Keep velocity tracking,
        # action smoothing, torque, orientation and contact-force terms intact.
        self.rewards.feet_air_time_ang_z_hy = None
        self.rewards.rotation_gait_status = None
        self.rewards.rotation_gait_symmetry = None
        self.rewards.feet_slide_ang_z_cmd = None

        for name in ("hipy_joint_pos_penalty", "knee_joint_pos_penalty"):
            term = getattr(self.rewards, name)
            asset_cfg = term.params["asset_cfg"]
            term.func = hy_np3o_mdp.terrain_aware_leg_posture
            term.params = {
                "command_name": "base_velocity", "asset_cfg": asset_cfg,
                "sensor_cfg": SceneEntityCfg("height_scanner"),
                "turn_side_penalty_scale": 0.5, "rough_penalty_scale": 0.2,
            }

        self.rewards.quiet_wheel_velocity = RewardTermCfg(
            func=hy_np3o_mdp.quiet_joint_velocity, weight=-0.02,
            params={"command_name": "base_velocity",
                    "asset_cfg": SceneEntityCfg("robot", joint_names=HY_WHEEL_JOINT_NAMES)},
        )
        self.rewards.quiet_leg_velocity = RewardTermCfg(
            func=hy_np3o_mdp.quiet_joint_velocity, weight=-0.05,
            params={"command_name": "base_velocity",
                    "asset_cfg": SceneEntityCfg("robot", joint_names=HY_LEG_JOINT_NAMES)},
        )
        self.rewards.wheel_long_air = RewardTermCfg(
            func=hy_mdp.wheel_long_air_time_penalty, weight=-2.0,
            params={"sensor_cfg": SceneEntityCfg("contact_forces", body_names=HY_WHEEL_BODY_NAMES),
                    "max_air_time": 0.35, "max_excess_time": 0.65},
        )
        self.rewards.airborne_wheel_spin = RewardTermCfg(
            func=hy_np3o_mdp.airborne_wheel_spin, weight=-0.002,
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=HY_WHEEL_JOINT_NAMES, preserve_order=True),
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=HY_WHEEL_BODY_NAMES, preserve_order=True),
                    "grace_time": 0.35},
        )
        self.rewards.low_relief_upward_velocity = RewardTermCfg(
            func=hy_np3o_mdp.low_relief_upward_velocity, weight=-2.0,
            params={"asset_cfg": SceneEntityCfg("robot"), "sensor_cfg": SceneEntityCfg("height_scanner")},
        )

        configure_course(self.scene.terrain.terrain_generator)
        self.curriculum.terrain_levels.func = terrain_levels_vel
        self.curriculum.terrain_progress = CurriculumTermCfg(func=terrain_progress_metrics)
        self.rewards.platform_front_stall.func = platform_front_stall_penalty
        # The source USD already has enabled, instanced convex hulls on every
        # link; audit the composed stage at startup (don't try to author
        # overrides into read-only instance proxies). This is
        # environment collision, not self-collision between adjacent links.
        # Keep baseline heading control for translation and half of pure turns;
        # the other half rehearses sustained joystick yaw without changing ABI.
        command = self.commands.base_velocity
        heading = (command.heading_command, command.rel_heading_envs, command.ranges.heading)
        self.scene.robot.init_state.pos = (0., 0., .55)
        self.scene.robot.init_state.joint_pos = dict(zip(JOINT_NAMES, DEFAULT_Q))
        self.actions = ActionsCfg()
        command.ranges.lin_vel_x = LIN_X_RANGE
        command.ranges.lin_vel_y = LIN_Y_RANGE
        command.ranges.ang_vel_z = YAW_RANGE
        self.scene.robot.actuators["joint"].stiffness = LEG_KP
        self.scene.robot.actuators["joint"].damping = LEG_KD
        self.scene.robot.actuators["wheel"].stiffness = WHEEL_KP
        self.scene.robot.actuators["wheel"].damping = WHEEL_KD
        # Reference leg target lag: 0/1/2 physics steps = 0/5/10 ms.
        # Wheel target delay is intentionally unchanged (0/1 steps).
        self.scene.robot.actuators["joint"].min_delay = 0
        self.scene.robot.actuators["joint"].max_delay = 2
        command.heading_command, command.rel_heading_envs, command.ranges.heading = heading
        # Copy typed nested configs (not serialized dictionaries into MISSING).
        command_fields = {f.name: copy.deepcopy(getattr(command, f.name)) for f in fields(command) if f.init}
        command_fields["class_type"] = HY1021VelocityCommand
        self.commands.base_velocity = HY1021VelocityCommandCfg(**command_fields)
        self.observations.policy = PolicyObsCfg()
        self.observations.critic = CriticObsCfg()
        self.events.add_base_mass.params["mass_distribution_params"] = (-1., 15.)
        self.events.physics_material.params["static_friction_range"] = (0.25, 1.25)
        self.events.physics_material.params["dynamic_friction_range"] = (0.25, 1.25)
        self.events.base_com.params["com_range"] = {axis: (-.05, .05) for axis in ("x", "y", "z")}
        self.events.push_robot.params["velocity_range"] = {axis: (-1., 1.) for axis in ("x", "y")}
        # DOG.py applies a local force pulse every 8 control steps, NOT 8 s.
        disturbance_interval = 8 * self.decimation * self.sim.dt
        self.events.reference_disturbance.interval_range_s = (disturbance_interval, disturbance_interval)
        self.events.actuator_gains = EventTermCfg(
            func=base_mdp.randomize_actuator_gains, mode="startup",
            params={"asset_cfg": SceneEntityCfg("robot", joint_names=".*"),
                    "stiffness_distribution_params": (0.9, 1.1),
                    "damping_distribution_params": (0.9, 1.1),
                    "operation": "scale", "distribution": "uniform"},
        )
        for name, actuator_cfg in self.scene.robot.actuators.items():
            self.scene.robot.actuators[name] = actuator_cfg.replace(class_type=StrengthRandomizedPDActuator)

        # The supplied reference enables terrain/command-conditioned posture,
        # NOT a minimum lift, touchdown payment or 50% diagonal duty cycle.
        # Preserve yaw tracking and let the policy choose whether/how to step.
        for name in ("feet_air_time_ang_z_hy", "rotation_gait_status", "rotation_gait_symmetry"):
            setattr(self.rewards, name, None)
        for name in ("hipy_joint_pos_penalty", "knee_joint_pos_penalty"):
            term = getattr(self.rewards, name)
            term.func = terrain_coordinated_leg_posture
            joint = "thigh" if name == "hipy_joint_pos_penalty" else "calf"
            # Explicit same-leg order for joint deviation and local terrain.
            term.params["asset_cfg"] = SceneEntityCfg(
                "robot", joint_names=[f"{body[:-5]}_{joint}_joint" for body in FOOT_NAMES], preserve_order=True)
            term.params.update({
                "foot_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
                "turn_penalty_scale": .2, "adaptive_turn_scale": .5, "moving_deadband": .08,
                "patch_radius": .18, "lookahead": .15,
                "relief_start": .06, "relief_end": .25, "rolling_scale": 2.5,
                "contact_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
                "support_penalty_scale": .6, "support_deadband": .14,
                "coordination_relief_end": .20,
                "high_relief_start": .18, "high_relief_end": .30,
                "high_support_penalty_scale": .35, "high_support_deadband": .20,
            })
        # Reference foot_mirror_up leaves 25% of the symmetry regularizer near
        # obstacles. Preserve the original cost elsewhere, especially at stand/turn.
        self.rewards.joint_mirror.func = terrain_coordinated_joint_mirror
        self.rewards.joint_mirror.params.update({
            "command_name": "base_velocity",
            "foot_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
            "contact_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
            "obstacle_scale": .25, "patch_radius": .18, "lookahead": .15,
            "relief_start": .06, "relief_end": .20,
            "high_obstacle_scale": .15, "high_relief_start": .18, "high_relief_end": .30,
        })
        # The current student does not saturate the 140 Nm leg limit on the
        # tested 25 cm stairs / 35 cm platform. Keep physical limits and KD=5;
        # only relax training regularizers for locally measured HIGH obstacles.
        high_obstacle_params = {
            "command_name": "base_velocity",
            "foot_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
            "contact_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
            "relief_start": .18, "relief_end": .30,
        }
        self.rewards.flat_orientation_l2.func = high_obstacle_orientation
        self.rewards.flat_orientation_l2.params.update(copy.deepcopy(high_obstacle_params))
        # Keep the existing tilt term, not a second upright bonus. On large
        # obstacles retain 75% (was 50%) of its pitch cost: effective -1.5
        # instead of -1.0, versus -2 on ordinary rough and -50 on flat columns.
        # Roll, angular-rate cost and the fall termination remain unchanged.
        self.rewards.flat_orientation_l2.params["pitch_scale"] = .75
        self.rewards.leg_joint_torques_l2.func = high_obstacle_torques_l2
        self.rewards.leg_joint_torques_l2.params.update(copy.deepcopy(high_obstacle_params))
        self.rewards.leg_joint_torques_l2.params["obstacle_scale"] = .5
        # Restore the requested HY_1021 threshold (inherited HY value is 100 N).
        self.rewards.contact_forces_hy.params["threshold"] = 150.
        self.rewards.excess_swing_clearance = RewardTermCfg(
            func=ExcessSwingClearance, weight=-.5,
            params={
                "command_name": "base_velocity",
                "foot_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
                "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
                "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
                "patch_radius": .18, "lookahead": .15, "wheel_radius": .096,
                "clearance_margin": .03, "rough_clearance_margin": .06,
                "relief_start": .03, "relief_end": .20,
                "excess_scale": .1, "max_excess": .2,
                "air_time_grace": .04,
            },
        )
        local_terrain_params = {
            "command_name": "base_velocity",
            "foot_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
            "patch_radius": .18, "lookahead": .15,
        }
        self.rewards.flat_rolling_leg_motion = RewardTermCfg(
            func=flat_rolling_leg_motion, weight=-.01,
            params={**copy.deepcopy(local_terrain_params),
                    "asset_cfg": SceneEntityCfg("robot", joint_names=[
                        f"{body[:-5]}_{joint}_joint" for body in FOOT_NAMES
                        for joint in ("hip", "thigh", "calf")], preserve_order=True),
                    "relief_start": .03, "relief_end": .20},
        )
        self.rewards.insufficient_wheel_support = RewardTermCfg(
            func=insufficient_wheel_support, weight=-.5,
            params={**copy.deepcopy(local_terrain_params),
                    "sensor_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
                    "air_time_grace": .04},
        )
        # Reference-inspired deadband, calibrated to OUR nominal ~0.402 m
        # stance, not their .48 m target or -10 weight. At 5 cm outside the
        # band this costs .20 / s versus up to 8 / s velocity tracking;
        # bounded at .60 / s, without paying for a particular squat or leg pose.
        # Existing terrain-conditioned posture/mirror freedom is retained.
        self.rewards.terrain_relative_body_height = RewardTermCfg(
            func=terrain_relative_body_height, weight=-4.,
            params={
                "asset_cfg": SceneEntityCfg("robot"), "command_name": "base_velocity",
                "foot_cfg": SceneEntityCfg("robot", body_names=FOOT_NAMES, preserve_order=True),
                "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
                "contact_cfg": SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True),
                "target_height": .40, "deadband": .05, "obstacle_extra_band": .03,
                "max_error": .15, "half_length": .20, "half_width": .20,
            },
        )


@configclass
class HY1021FlatEnvCfg(HY1021RoughEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        # Identical robot, rewards, networks and noise for flat -> rough resume.
        generator = self.scene.terrain.terrain_generator
        generator.sub_terrains = {"flat": terrain_gen.MeshPlaneTerrainCfg(proportion=1.)}
        generator.curriculum = False
        self.curriculum.terrain_levels = None
        self.curriculum.terrain_progress = None
        self.events.reset_base.params["pose_range"]["x"] = (-1., 1.)
        self.events.reset_base.params["pose_range"]["y"] = (-1., 1.)
        self.terminations.bad_orientation_2.params["max_abs_projected_gravity_xy"] = .70
        self.rewards.bad_orientation_penalty.params["max_abs_projected_gravity_xy"] = .70

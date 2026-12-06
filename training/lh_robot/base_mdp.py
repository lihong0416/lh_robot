# Copyright (c) 2025 Deep Robotics
# SPDX-License-Identifier: BSD-3-Clause
#
# HY adaptation of the DeepRobotics M20 wheel-legged MDP terms.

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

import isaaclab.envs.mdp as mdp
from isaaclab.assets import Articulation, RigidObject
from isaaclab.envs.mdp.actions import JointPositionActionCfg, JointVelocityActionCfg
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor, RayCaster
from isaaclab.terrains import TerrainImporter
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv


# Exact fixed-proportion command sampling used by the official M20 task.
REL_ZERO_VEL_ENVS = 0.15
REL_ONLY_LIN_Y_ENVS = 0.02
REL_ONLY_LIN_X_ENVS = 0.02
REL_ONLY_ANG_Z_ENVS = 0.20


# DeepRobotics curriculum scalar.  On flat ground it remains zero; on rough
# terrain it increases with the mean terrain level and gradually enables the
# gait-shaping/regularization terms.
gait_level: float = 0.0


def update_gait_level_from_terrain_mean(terrain_level_mean: float | torch.Tensor) -> float:
    global gait_level
    mean_tensor = torch.as_tensor(terrain_level_mean, dtype=torch.float32)
    mean_value = float(torch.mean(mean_tensor).item()) if mean_tensor.numel() else 0.0
    if not math.isfinite(mean_value) or mean_value <= 0.0:
        gait_level = 0.0
    elif mean_value < 3.0:
        gait_level = math.exp(mean_value - 3.0)
    else:
        gait_level = 1.0
    return gait_level


def get_gait_level_tensor(env: "ManagerBasedRLEnv") -> torch.Tensor:
    return torch.full((env.num_envs,), gait_level, device=env.device)


def _flat_terrain_mask(env: "ManagerBasedRLEnv", env_ids: torch.Tensor) -> torch.Tensor:
    """Mask the explicit 30% flat-rehearsal columns."""
    terrain: TerrainImporter = env.scene.terrain
    generator = terrain.cfg.terrain_generator
    if generator is None:
        return torch.ones(env_ids.numel(), dtype=torch.bool, device=env.device)
    sub_terrains = generator.sub_terrains
    if "flat" not in sub_terrains:
        return torch.zeros(env_ids.numel(), dtype=torch.bool, device=env.device)
    if tuple(sub_terrains.keys()) == ("flat",):
        return torch.ones(env_ids.numel(), dtype=torch.bool, device=env.device)
    flat_columns = max(
        1,
        min(
            int(generator.num_cols),
            round(int(generator.num_cols) * float(sub_terrains["flat"].proportion)),
        ),
    )
    return terrain.terrain_types[env_ids] < flat_columns


def _platform_terrain_mask(
    env: "ManagerBasedRLEnv", env_ids: torch.Tensor, start_level: int = 6
) -> torch.Tensor:
    terrain: TerrainImporter = env.scene.terrain
    return (terrain.terrain_levels[env_ids] >= int(start_level)) & ~_flat_terrain_mask(
        env, env_ids
    )


def _balance_replay_levels_after_unlock(
    env: "ManagerBasedRLEnv", env_ids: torch.Tensor
) -> None:
    """After level 6 is reached, replay levels 0--6 nearly uniformly."""
    terrain: TerrainImporter = env.scene.terrain
    state_name = "_hy_max_terrain_level_reached"
    max_reached = getattr(env, state_name, None)
    if max_reached is None or max_reached.shape[0] != env.num_envs:
        max_reached = terrain.terrain_levels.clone().long()
        setattr(env, state_name, max_reached)

    max_reached[env_ids] = torch.maximum(
        max_reached[env_ids], terrain.terrain_levels[env_ids].long()
    ).clamp(max=6)
    selected = env_ids[max_reached[env_ids] >= 6]
    if selected.numel() == 0:
        return

    count = 7
    offset = int(torch.randint(count, (1,), device=env.device).item())
    targets = (
        torch.arange(selected.numel(), device=env.device, dtype=torch.long) + offset
    ) % count
    targets = targets[torch.randperm(selected.numel(), device=env.device)]
    terrain.terrain_levels[selected] = targets
    origins = terrain.terrain_origins[targets, terrain.terrain_types[selected]]
    terrain.env_origins[selected] = origins
    env.scene.env_origins[selected] = origins


def terrain_levels_vel(
    env: "ManagerBasedRLEnv",
    env_ids: Sequence[int],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Official M20 terrain curriculum plus synchronized gait level."""
    asset: Articulation = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    command = env.command_manager.get_command("base_velocity")
    distance = torch.linalg.norm(
        asset.data.root_pos_w[env_ids, :2] - env.scene.env_origins[env_ids, :2], dim=1
    )
    levels = terrain.terrain_levels[env_ids]
    platform = _platform_terrain_mask(env, env_ids, start_level=6)

    # Original terrain uses radial distance. Platform success requires climbing,
    # crossing the top, descending, and recovering on the lower exit floor.
    success = distance > terrain.cfg.terrain_generator.size[0] / 2
    if platform.any():
        local_root = asset.data.root_pos_w[env_ids] - env.scene.env_origins[env_ids]
        recovered_height = torch.abs(local_root[:, 2] - 0.42) < 0.20
        recovered_upright = torch.max(
            torch.abs(asset.data.projected_gravity_b[env_ids, :2]), dim=1
        ).values < 0.55
        recovered_vertical = torch.abs(asset.data.root_lin_vel_w[env_ids, 2]) < 0.50
        platform_success = (
            (local_root[:, 0] > terrain.cfg.terrain_generator.size[0] / 2)
            & recovered_height
            & recovered_upright
            & recovered_vertical
        )
        success = torch.where(platform, platform_success, success)

    move_up = success & (torch.rand_like(distance) < 0.8)
    # Level 6 is terminal; never wrap it back to a random lower level here.
    move_up &= levels < 6
    move_down = distance < (
        torch.linalg.norm(command[env_ids, :2], dim=1) * env.max_episode_length_s * 0.5
    )
    move_down *= ~move_up
    terrain.update_env_origins(env_ids, move_up, move_down)
    _balance_replay_levels_after_unlock(
        env, torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    )
    mean_level = torch.mean(terrain.terrain_levels.float())
    update_gait_level_from_terrain_mean(mean_level)
    return mean_level


def gait_level_curve(env: "ManagerBasedRLEnv", env_ids: Sequence[int]) -> torch.Tensor:
    return torch.tensor(gait_level, device=env.device)


class HYVelocityCommand(UniformVelocityCommand):
    """DeepRobotics M20 command sampler mapped to HY.

    This intentionally preserves the upstream behavior:
    - planar command norm <= 0.1 m/s is zeroed;
    - 15% zero velocity;
    - 2% pure lateral;
    - 2% pure longitudinal;
    - 20% pure yaw;
    - remaining samples keep mixed commands.
    """

    def __init__(self, cfg, env: "ManagerBasedEnv"):
        super().__init__(cfg, env)
        self._env = env
        self._full_x = tuple(cfg.ranges.lin_vel_x)
        self._full_y = tuple(cfg.ranges.lin_vel_y)
        self._full_yaw = tuple(cfg.ranges.ang_vel_z)

    def _align_platform_translation_with_crossing(self, env_ids: Sequence[int]):
        """Keep Level-6 translation compatible with the +X crossing task.

        Heading, planar speed, lateral variation and yaw command remain random.
        Only active planar commands are reflected when necessary so that their
        current world-frame X component points toward the platform's far side.
        """
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        platform_ids = env_ids[
            _platform_terrain_mask(self._env, env_ids, start_level=6)
        ]
        if platform_ids.numel() == 0:
            return

        command_xy_b = self.vel_command_b[platform_ids, :2]
        active_translation = torch.linalg.norm(command_xy_b, dim=1) > 0.10
        if not torch.any(active_translation):
            return

        asset: Articulation = self._env.scene["robot"]
        heading = asset.data.heading_w[platform_ids]
        cos_heading = torch.cos(heading)
        sin_heading = torch.sin(heading)

        # Body -> world. Reflect only the crossing-axis component, preserving
        # the sampled planar speed and lateral variation.
        command_x_w = cos_heading * command_xy_b[:, 0] - sin_heading * command_xy_b[:, 1]
        command_y_w = sin_heading * command_xy_b[:, 0] + cos_heading * command_xy_b[:, 1]
        command_x_w = torch.abs(command_x_w)

        # World -> body for observations and velocity-tracking rewards.
        aligned_xy_b = torch.stack(
            (
                cos_heading * command_x_w + sin_heading * command_y_w,
                -sin_heading * command_x_w + cos_heading * command_y_w,
            ),
            dim=1,
        )
        self.vel_command_b[platform_ids, :2] = torch.where(
            active_translation.unsqueeze(1), aligned_xy_b, command_xy_b
        )

    def _update_command(self):
        super()._update_command()
        # Random yaw-rate commands change the body heading after resampling.
        # Re-align each step so they cannot reverse the crossing objective.
        all_env_ids = torch.arange(self.vel_command_b.shape[0], device=self.device)
        self._align_platform_translation_with_crossing(all_env_ids)

    def _resample_command(self, env_ids: Sequence[int]):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        if env_ids.numel() == 0:
            return

        super()._resample_command(env_ids)

        slot = torch.rand(env_ids.numel(), device=self.device)
        c0 = REL_ZERO_VEL_ENVS
        c1 = c0 + REL_ONLY_LIN_Y_ENVS
        c2 = c1 + REL_ONLY_LIN_X_ENVS
        c3 = c2 + REL_ONLY_ANG_Z_ENVS

        ids_zero = env_ids[slot < c0]
        ids_y = env_ids[(slot >= c0) & (slot < c1)]
        ids_x = env_ids[(slot >= c1) & (slot < c2)]
        ids_yaw = env_ids[(slot >= c2) & (slot < c3)]

        if ids_zero.numel() > 0:
            self.vel_command_b[ids_zero] = 0.0
            self.is_standing_env[ids_zero] = True
            self.is_heading_env[ids_zero] = False

        if ids_y.numel() > 0:
            self.vel_command_b[ids_y, 0] = 0.0
            self.vel_command_b[ids_y, 1] = torch.empty(
                ids_y.numel(), device=self.device
            ).uniform_(*self._full_y)
            self.vel_command_b[ids_y, 2] = 0.0
            self.is_standing_env[ids_y] = False
            self.is_heading_env[ids_y] = False

        if ids_x.numel() > 0:
            self.vel_command_b[ids_x, 0] = torch.empty(
                ids_x.numel(), device=self.device
            ).uniform_(*self._full_x)
            self.vel_command_b[ids_x, 1:] = 0.0
            self.is_standing_env[ids_x] = False
            self.is_heading_env[ids_x] = False

        if ids_yaw.numel() > 0:
            self.vel_command_b[ids_yaw, :2] = 0.0
            self.is_standing_env[ids_yaw] = False
            self.is_heading_env[ids_yaw] = bool(self.cfg.heading_command)
            if self.cfg.heading_command:
                self.heading_target[ids_yaw] = torch.empty(
                    ids_yaw.numel(), device=self.device
                ).uniform_(*self.cfg.ranges.heading)
            else:
                self.vel_command_b[ids_yaw, 2] = torch.empty(
                    ids_yaw.numel(), device=self.device
                ).uniform_(*self._full_yaw)

        # Apply the dead-zone after all fixed-proportion slots have finished
        # resampling, so pure-x, pure-y and pure-yaw samples cannot bypass it.
        planar = self.vel_command_b[env_ids, :2]
        active = torch.linalg.norm(planar, dim=1) > 0.10
        self.vel_command_b[env_ids, :2] = planar * active.unsqueeze(1)

        yaw_active = torch.abs(self.vel_command_b[env_ids, 2]) > 0.10
        self.vel_command_b[env_ids, 2] *= yaw_active
        self._align_platform_translation_with_crossing(env_ids)

@configclass
class HYVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration binding for :class:`HYVelocityCommand`."""

    class_type: type = HYVelocityCommand


def reset_root_state_level_aware(
    env: "ManagerBasedEnv",
    env_ids: Sequence[int],
    pose_range: dict[str, tuple[float, float]],
    velocity_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    platform_start_level: int = 6,
) -> None:
    """Use the same random root reset for every terrain level."""
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    if ids.numel() == 0:
        return
    # Keep this argument for existing configuration compatibility. Level 6 no
    # longer receives any aligned or low-randomness reset treatment.
    _ = platform_start_level
    mdp.reset_root_state_uniform(
        env,
        ids,
        pose_range=pose_range,
        velocity_range=velocity_range,
        asset_cfg=asset_cfg,
    )


def joint_pos_rel_without_wheel(
    env: "ManagerBasedEnv",
    asset_cfg: SceneEntityCfg,
    wheel_asset_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """Relative joint position with the four unbounded wheel angles zeroed."""
    asset: Articulation = env.scene[asset_cfg.name]
    relative = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    num_joints = asset.data.joint_pos.shape[1]
    selected = list(range(num_joints))[asset_cfg.joint_ids] if isinstance(asset_cfg.joint_ids, slice) else list(asset_cfg.joint_ids)
    wheel_ids, _ = asset.find_joints(wheel_asset_cfg.joint_names, preserve_order=True)
    output_col = {int(joint_id): i for i, joint_id in enumerate(selected)}
    cols = [output_col[int(joint_id)] for joint_id in wheel_ids if int(joint_id) in output_col]
    if cols:
        relative[:, cols] = 0.0
    return relative


def track_lin_vel_xy_exp(
    env: "ManagerBasedRLEnv",
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.sum(torch.square(env.command_manager.get_command(command_name)[:, :2] - asset.data.root_lin_vel_b[:, :2]), dim=1)
    return torch.exp(-error / float(std) ** 2)


def track_ang_vel_z_exp(
    env: "ManagerBasedRLEnv",
    std: float,
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    error = torch.square(env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_b[:, 2])
    return torch.exp(-error / float(std) ** 2)


def terrain_adaptive_flat_orientation_l2(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    flat_height_span: float = 0.02,
    rough_height_span: float = 0.10,
    rough_scale: float = 0.05,
) -> torch.Tensor:
    """Penalize body tilt strongly on flat ground and softly near obstacles.

    The standard ``flat_orientation_l2`` term always drives the body z-axis
    toward the world z-axis.  That is useful on level ground, but it fights the
    pitch needed to climb a ramp or a stair.  The height scan is therefore used
    only to scale the regularizer:

    - locally flat terrain: 100% of the configured penalty;
    - ramp/stair/rough terrain: smoothly reduced to ``rough_scale``;
    - invalid scan: treated as flat, which is the conservative fallback.

    This term does not prescribe a target pitch.  It merely lets the policy use
    the pitch/roll demanded by the terrain while retaining a weak anti-fall
    regularizer.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    sensor: RayCaster = env.scene.sensors[sensor_cfg.name]

    hit_z = sensor.data.ray_hits_w[..., 2]
    valid = torch.isfinite(hit_z) & (torch.abs(hit_z) <= 1.0e6)
    valid_count = valid.sum(dim=1)

    z_max = torch.where(valid, hit_z, torch.full_like(hit_z, -torch.inf)).max(
        dim=1
    ).values
    z_min = torch.where(valid, hit_z, torch.full_like(hit_z, torch.inf)).min(
        dim=1
    ).values
    height_span = torch.where(
        valid_count > 0, z_max - z_min, torch.zeros_like(z_max)
    )

    denom = max(float(rough_height_span) - float(flat_height_span), 1.0e-6)
    blend = torch.clamp((height_span - float(flat_height_span)) / denom, 0.0, 1.0)
    scale = 1.0 - blend * (1.0 - float(rough_scale))

    tilt_l2 = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    return tilt_l2 * scale


def terrain_type_flat_orientation_l2(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    complex_scale: float = 0.02,
) -> torch.Tensor:
    """Use a strict upright penalty on plane terrain and a weak one elsewhere.

    The terrain generator keeps the rehearsal plane as the first sub-terrain.
    During rough training, environments assigned to that plane receive the full
    configured orientation penalty.  Every other terrain type immediately uses
    ``complex_scale``; there is no height-span interpolation.  A flat-only
    pretraining generator is detected explicitly so all flat environments keep
    the full penalty.

    With a configured reward weight of ``-50`` and ``complex_scale=0.02``, the
    effective weights are exactly ``-50`` on plane terrain and ``-1`` on every
    complex-terrain type.
    """
    asset: RigidObject = env.scene[asset_cfg.name]
    terrain: TerrainImporter = env.scene.terrain
    generator = terrain.cfg.terrain_generator

    if generator is None:
        is_flat = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    else:
        sub_terrains = generator.sub_terrains
        terrain_names = tuple(sub_terrains.keys())

        # HYFlatEnvCfg replaces the generator contents with one plane terrain.
        if terrain_names == ("flat",):
            is_flat = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
        elif "flat" in sub_terrains:
            if terrain_names[0] != "flat":
                raise RuntimeError(
                    "The flat rehearsal terrain must be the first sub-terrain."
                )
            num_cols = int(generator.num_cols)
            flat_proportion = float(sub_terrains["flat"].proportion)
            flat_columns = max(1, min(num_cols, round(num_cols * flat_proportion)))
            is_flat = terrain.terrain_types < flat_columns
        else:
            is_flat = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    scale = torch.where(
        is_flat,
        torch.ones(env.num_envs, device=env.device),
        torch.full((env.num_envs,), float(complex_scale), device=env.device),
    )
    tilt_l2 = torch.sum(torch.square(asset.data.projected_gravity_b[:, :2]), dim=1)
    return tilt_l2 * scale


def joint_torques_l2(
    env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    value = torch.sum(torch.square(asset.data.applied_torque[:, asset_cfg.joint_ids]), dim=1)
    return value


def action_rate_l2(env: "ManagerBasedRLEnv") -> torch.Tensor:
    value = torch.sum(
        torch.square(env.action_manager.action - env.action_manager.prev_action), dim=1
    )
    return value


def joint_pos_penalty(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    flat_forward_penalty_scale: float = 1.0,
) -> torch.Tensor:
    asset: Articulation = env.scene[asset_cfg.name]
    command_value = env.command_manager.get_command(command_name)
    command = torch.linalg.norm(command_value, dim=1)
    velocity = torch.linalg.norm(asset.data.root_lin_vel_b[:, :2], dim=1)
    deviation = torch.linalg.norm(
        asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids], dim=1
    )
    reward = torch.where(
        (command > command_threshold) | (velocity > velocity_threshold),
        deviation,
        float(stand_still_scale) * deviation,
    )

    # The stronger forward-posture constraint belongs only to the explicit
    # flat rehearsal columns. A mean height scan can classify locally level
    # patches on stairs/platforms as flat and previously leaked this boost.
    if float(flat_forward_penalty_scale) != 1.0:
        env_ids = torch.arange(env.num_envs, device=command_value.device)
        flat_terrain = _flat_terrain_mask(env, env_ids)
        flat_forward = (command_value[:, 0] > command_threshold) & flat_terrain
        reward *= torch.where(
            flat_forward,
            torch.full_like(reward, float(flat_forward_penalty_scale)),
            torch.ones_like(reward),
        )

    return reward



def joint_pos_penalty_except_lateral_cmd(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    y_cmd_threshold: float = 0.1,
    lateral_penalty_scale: float = 0.1,
) -> torch.Tensor:
    """Relax the HY hip/abduction default-pose penalty during lateral translation.

    The hip joint is the lateral/abduction DOF on HY. Keeping its default-pose
    penalty fully active during a non-zero ``vy`` command directly fights the
    requested side translation. We therefore retain only a small fraction of
    the posture regularizer while |vy| is above the threshold. At zero/small
    lateral command the original standing regularization is unchanged.
    """
    reward = joint_pos_penalty(
        env,
        command_name,
        asset_cfg,
        stand_still_scale,
        velocity_threshold,
        command_threshold,
    )
    command = env.command_manager.get_command(command_name)
    lateral = torch.abs(command[:, 1]) > float(y_cmd_threshold)
    scale = torch.where(
        lateral,
        torch.full_like(reward, float(lateral_penalty_scale)),
        torch.ones_like(reward),
    )
    return reward * scale

def joint_pos_penalty_except_turn_side_cmd(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg,
    stand_still_scale: float,
    velocity_threshold: float,
    command_threshold: float,
    ang_cmd_threshold: float = 0.1,
    y_cmd_threshold: float = 0.1,
    xy_norm_max: float = 0.1,
    xz_norm_max: float = 0.1,
    sensor_cfg: SceneEntityCfg | None = None,
    terrain_height_threshold: float = 0.06,
    high_terrain_penalty_scale: float = 0.1,
    flat_forward_penalty_scale: float = 2.5,
    turn_side_penalty_scale: float = 0.2,
) -> torch.Tensor:
    """DeepRobotics M20-style thigh/calf posture penalty gate.

    Flat-ground forward commands slightly strengthen the thigh/calf
    default-pose penalty. Pure yaw and pure lateral commands retain a small
    posture penalty instead of disabling it completely. On high terrain, the
    remaining penalty is still reduced to 10%.
    """
    reward = joint_pos_penalty(
        env, command_name, asset_cfg, stand_still_scale, velocity_threshold, command_threshold
    )

    command = env.command_manager.get_command(command_name)

    pure_turn = (
        (torch.abs(command[:, 2]) > ang_cmd_threshold)
        & (torch.linalg.norm(command[:, :2], dim=1) < xy_norm_max)
    )
    pure_side = (
        (torch.abs(command[:, 1]) > y_cmd_threshold)
        & (
            torch.linalg.norm(
                torch.stack((command[:, 0], command[:, 2]), dim=1),
                dim=1,
            )
            < xz_norm_max
        )
    )

    turn_or_side = pure_turn | pure_side
    reward *= torch.where(
        turn_or_side,
        torch.full_like(reward, float(turn_side_penalty_scale)),
        torch.ones_like(reward),
    )

    high = torch.zeros_like(reward, dtype=torch.bool)
    if sensor_cfg is not None:
        sensor: RayCaster = env.scene.sensors[sensor_cfg.name]
        hit_z = sensor.data.ray_hits_w[..., 2]
        valid = torch.isfinite(hit_z) & (torch.abs(hit_z) <= 1.0e6)
        count = valid.sum(dim=1)
        terrain_z = torch.where(valid, hit_z, torch.zeros_like(hit_z)).sum(dim=1) / count.clamp(min=1)
        terrain_z -= env.scene.env_origins[:, 2]

        high = (terrain_z > terrain_height_threshold) & (count > 0)

    # Use the explicit terrain-type columns for the flat-only 2.5x boost.
    # Height scans remain below only for relaxing posture on high obstacles.
    env_ids = torch.arange(env.num_envs, device=command.device)
    flat_terrain = _flat_terrain_mask(env, env_ids)
    flat_forward = (
        (command[:, 0] > command_threshold)
        & (~turn_or_side)
        & flat_terrain
    )
    reward *= torch.where(
        flat_forward,
        torch.full_like(reward, float(flat_forward_penalty_scale)),
        torch.ones_like(reward),
    )

    if sensor_cfg is not None:
        reward *= torch.where(
            high,
            torch.full_like(reward, high_terrain_penalty_scale),
            torch.ones_like(reward),
        )

    return reward


def joint_mirror(env: "ManagerBasedRLEnv", asset_cfg: SceneEntityCfg, mirror_joints: list[list[str]]) -> torch.Tensor:
    """Penalize diagonal-leg asymmetry relative to each leg's own default pose.

    The HY mirrored stance intentionally uses opposite front/rear thigh and calf default
    signs. Comparing absolute joint angles would therefore penalize the desired
    neutral X-stance itself. Comparing deviations from ``default_joint_pos``
    preserves the original symmetry regularizer while making it compatible with
    the mirrored front/rear default configuration.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    cache_name = "_hy_joint_mirror_cache"
    if not hasattr(env, cache_name):
        setattr(env, cache_name, [[asset.find_joints(pattern) for pattern in pair] for pair in mirror_joints])

    reward = torch.zeros(env.num_envs, device=env.device)
    for first, second in getattr(env, cache_name):
        first_ids = first[0]
        second_ids = second[0]

        first_rel = (
            asset.data.joint_pos[:, first_ids]
            - asset.data.default_joint_pos[:, first_ids]
        )
        second_rel = (
            asset.data.joint_pos[:, second_ids]
            - asset.data.default_joint_pos[:, second_ids]
        )
        reward += torch.sum(torch.square(first_rel - second_rel), dim=1)

    reward /= max(len(mirror_joints), 1)
    reward *= torch.clamp(-asset.data.projected_gravity_b[:, 2], 0.0, 0.7) / 0.7
    return reward


def action_smooth_l2(env: "ManagerBasedRLEnv") -> torch.Tensor:
    """DeepRobotics second-order action smoothing."""
    name = "_hy_prev_prev_action"
    if not hasattr(env, name):
        setattr(env, name, torch.zeros_like(env.action_manager.action))
    prev_prev = getattr(env, name)
    diff = torch.square(env.action_manager.action + prev_prev - 2.0 * env.action_manager.prev_action)
    valid = (env.action_manager.prev_action != 0.0) & (prev_prev != 0.0)
    setattr(env, name, env.action_manager.prev_action.clone())
    return torch.sum(diff * valid, dim=1)


def contact_forces(env: "ManagerBasedRLEnv", threshold: float, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
    violation = torch.max(torch.linalg.norm(forces, dim=-1), dim=1).values - float(threshold)
    return torch.sum(torch.clamp(violation, min=0.0), dim=1)


def platform_front_stall_penalty(
    env: "ManagerBasedRLEnv",
    command_name: str,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    platform_start_level: int = 6,
    front_x_range: tuple[float, float] = (0.5, 2.0),
    command_threshold: float = 0.1,
    speed_threshold: float = 0.1,
    grace_time: float = 1.0,
    max_excess_time: float = 3.0,
) -> torch.Tensor:
    """Penalize sustained lack of +X progress before a Level-6 platform.

    A short pause is free. The timer only runs for non-flat Level-6 trials in
    the platform approach zone when a translational command is active but the
    robot's crossing-direction speed remains below the threshold. Lateral or
    backwards motion cannot evade it, and a brief forward pulse only gradually
    reduces the accumulated stall time.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    platform = _platform_terrain_mask(env, env_ids, start_level=platform_start_level)
    local_x = asset.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    in_front = (local_x >= float(front_x_range[0])) & (local_x <= float(front_x_range[1]))
    command = env.command_manager.get_command(command_name)
    commanded_translation = torch.linalg.norm(command[:, :2], dim=1) > float(command_threshold)
    crossing_speed = asset.data.root_lin_vel_w[:, 0]
    monitored = platform & in_front & commanded_translation
    stalled = monitored & (crossing_speed < float(speed_threshold))
    progressing = monitored & (~stalled)

    state_name = "_hy_platform_front_stall_time"
    stall_time = getattr(env, state_name, None)
    if stall_time is None or stall_time.shape[0] != env.num_envs:
        stall_time = torch.zeros(env.num_envs, device=env.device)
    step_dt = float(env.step_dt)
    stall_time = torch.where(stalled, stall_time + step_dt, stall_time)
    # Require sustained real progress to erase accumulated stalling; leaving
    # the monitored approach condition still clears the episode-local state.
    stall_time = torch.where(
        progressing,
        torch.clamp(stall_time - step_dt, min=0.0),
        stall_time,
    )
    stall_time = torch.where(monitored, stall_time, torch.zeros_like(stall_time))
    setattr(env, state_name, stall_time)
    return torch.clamp(
        stall_time - float(grace_time),
        min=0.0,
        max=float(max_excess_time),
    )


def wheel_long_air_time_penalty(
    env: "ManagerBasedRLEnv",
    sensor_cfg: SceneEntityCfg,
    max_air_time: float = 0.25,
    max_excess_time: float = 1.0,
) -> torch.Tensor:
    """Penalize every wheel independently when it remains airborne too long.

    Short wheel unloading is allowed. Air time beyond ``max_air_time`` is
    penalized quadratically per wheel. Capping the excess prevents an
    indefinitely airborne wheel from making the reward magnitude unbounded.
    """
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    current_air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
    excess = torch.clamp(
        current_air_time - float(max_air_time),
        min=0.0,
        max=float(max_excess_time),
    )
    penalty = torch.sum(torch.square(excess), dim=1)
    return penalty


def feet_air_time_ang_z_cmd_hy(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    threshold: float,
    cmd_threshold: float = 0.1,
    foot_height_threshold: float = 0.05,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Exact M20 yaw air-time term with minimum wheel clearance."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
    last_air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
    in_contact = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.0
    wheel_height = (
        asset.data.body_pos_w[:, asset_cfg.body_ids, 2]
        - env.scene.env_origins[:, 2].unsqueeze(1)
    )
    state_name = "_hy_feet_air_time_ang_z_height_state"
    state = getattr(env, state_name, None)
    if state is None or state["ground_height"].shape != wheel_height.shape:
        state = {
            "ground_height": wheel_height.clone(),
            "max_air_height": wheel_height.clone(),
        }
        setattr(env, state_name, state)
    ground_height = state["ground_height"].to(device=wheel_height.device)
    max_air_height = state["max_air_height"].to(device=wheel_height.device)
    max_air_height = torch.where(
        in_contact, max_air_height, torch.maximum(max_air_height, wheel_height)
    )
    cleared_ground = (max_air_height - ground_height) > foot_height_threshold
    reward = torch.sum(
        (last_air_time - float(threshold)) * first_contact * cleared_ground, dim=1
    )
    state["ground_height"] = torch.where(in_contact, wheel_height, ground_height)
    state["max_air_height"] = torch.where(in_contact, wheel_height, max_air_height)
    reward *= torch.abs(env.command_manager.get_command(command_name)[:, 2]) > cmd_threshold
    return reward


def feet_slide_ang_z_cmd(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    cmd_lin_threshold: float = 0.1,
    cmd_ang_threshold: float = 0.1,
) -> torch.Tensor:
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1).values > 1.0
    asset: RigidObject = env.scene[asset_cfg.name]
    rel_vel_w = asset.data.body_lin_vel_w[:, asset_cfg.body_ids] - asset.data.root_lin_vel_w.unsqueeze(1)
    # Horizontal speed magnitude is rotation invariant around world z and is
    # sufficient for the official pure-yaw slide gate.
    slide = torch.linalg.norm(rel_vel_w[..., :2], dim=-1)
    command = env.command_manager.get_command(command_name)
    gate = (torch.linalg.norm(command[:, :2], dim=1) < cmd_lin_threshold) & (torch.abs(command[:, 2]) > cmd_ang_threshold)
    return torch.sum(slide * contacts, dim=1) * gate


def rotation_gait_status(
    env: "ManagerBasedRLEnv",
    command_name: str,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg,
    group_a_body_names: list[str],
    group_b_body_names: list[str],
    target_height: float = 0.05,
    lin_vel_threshold: float = 0.5,
    ang_vel_threshold: float = 0.05,
) -> torch.Tensor:
    key = "_hy_rotation_gait_cache"
    if not hasattr(env, key):
        sensor = env.scene.sensors[sensor_cfg.name]
        asset = env.scene[asset_cfg.name]
        setattr(env, key, {
            "a_sensor": [sensor.find_bodies(n)[0][0] for n in group_a_body_names],
            "b_sensor": [sensor.find_bodies(n)[0][0] for n in group_b_body_names],
            "a_body": [asset.find_bodies(n)[0][0] for n in group_a_body_names],
            "b_body": [asset.find_bodies(n)[0][0] for n in group_b_body_names],
        })
    cache = getattr(env, key)
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    asset: RigidObject = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)
    gate = (torch.linalg.norm(command[:, :2], dim=1) < lin_vel_threshold) & (torch.abs(command[:, 2]) > ang_vel_threshold)
    contact = sensor.data.current_contact_time
    a_ground = (contact[:, cache["a_sensor"]] > 0).all(dim=1)
    b_ground = (contact[:, cache["b_sensor"]] > 0).all(dim=1)
    z_a = asset.data.body_pos_w[:, cache["a_body"], 2].mean(dim=1)
    z_b = asset.data.body_pos_w[:, cache["b_body"], 2].mean(dim=1)
    pattern_a = a_ground & ((z_b - z_a) > target_height)
    pattern_b = b_ground & ((z_a - z_b) > target_height)
    return (pattern_a | pattern_b).float() * gate


class RotationGaitSymmetry(ManagerTermBase):
    """Official M20 five-second diagonal duty-cycle reward."""

    def __init__(self, cfg, env: "ManagerBasedRLEnv"):
        super().__init__(cfg, env)
        self.command_name = cfg.params["command_name"]
        self.lin_threshold = cfg.params["lin_vel_threshold"]
        self.ang_threshold = cfg.params["ang_vel_threshold"]
        self.target_duty = cfg.params["target_duty"]
        self.std = cfg.params["std"]
        self.sensor: ContactSensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        a = [self.sensor.find_bodies(n)[0][0] for n in cfg.params["group_a_body_names"]]
        b = [self.sensor.find_bodies(n)[0][0] for n in cfg.params["group_b_body_names"]]
        self.num_a = len(a)
        self.ids = a + b
        self.size = max(int(5.0 / env.step_dt), 1)
        self.buffer = torch.zeros(env.num_envs, len(self.ids), self.size, device=env.device)
        self.index = 0
        self.filled = False

    def reset(self, env_ids: torch.Tensor | None = None):
        if env_ids is not None and len(env_ids) > 0:
            self.buffer[env_ids] = 0.0

    def __call__(
        self,
        env: "ManagerBasedRLEnv",
        command_name: str,
        sensor_cfg: SceneEntityCfg,
        group_a_body_names: list[str],
        group_b_body_names: list[str],
        target_duty: float,
        std: float,
        lin_vel_threshold: float,
        ang_vel_threshold: float,
    ) -> torch.Tensor:
        # The values are cached in ``__init__``.  They remain explicit here
        # because Isaac Lab 5.1 validates RewardTermCfg.params against this
        # callable signature when the RewardManager is constructed.
        self.buffer[:, :, self.index] = (self.sensor.data.current_contact_time[:, self.ids] > 0).float()
        self.index = (self.index + 1) % self.size
        self.filled |= self.index == 0
        duty_a = self.buffer[:, : self.num_a].mean(dim=(1, 2))
        duty_b = self.buffer[:, self.num_a :].mean(dim=(1, 2))
        reward = torch.exp(-torch.square(duty_a - self.target_duty) / self.std**2)
        reward *= torch.exp(-torch.square(duty_b - self.target_duty) / self.std**2)
        if not self.filled:
            reward *= self.index / self.size
        command = env.command_manager.get_command(self.command_name)
        gate = (torch.linalg.norm(command[:, :2], dim=1) < self.lin_threshold) & (torch.abs(command[:, 2]) > self.ang_threshold)
        return reward * gate


def bad_orientation_penalty(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_abs_projected_gravity_xy: float = 0.7,
) -> torch.Tensor:
    asset: RigidObject = env.scene[asset_cfg.name]
    bad = (asset.data.projected_gravity_b[:, 2] > 0.0) | (
        asset.data.projected_gravity_b[:, :2].abs()
        > float(max_abs_projected_gravity_xy)
    ).any(dim=1)
    return bad.float()


def bad_orientation(
    env: "ManagerBasedRLEnv",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    max_abs_projected_gravity_xy: float = 0.7,
) -> torch.Tensor:
    return bad_orientation_penalty(
        env,
        asset_cfg,
        max_abs_projected_gravity_xy=max_abs_projected_gravity_xy,
    ).bool()

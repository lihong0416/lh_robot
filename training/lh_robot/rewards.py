"""Stationary, wheel-contact and local-terrain reward terms."""
import torch
from isaaclab.managers import SceneEntityCfg
from . import base_mdp as hy_mdp


def local_terrain_relief(env, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Local height range, independent of tile origin or platform elevation.

    Missing rays conservatively count as unknown/rough, not as flat ground.
    This signal is reward-only and never enters the deployed observation.
    """
    heights = env.scene.sensors[sensor_cfg.name].data.ray_hits_w[..., 2]
    valid = torch.isfinite(heights) & (heights.abs() < 1.0e6)
    low = torch.where(valid, heights, torch.inf).amin(dim=1)
    high = torch.where(valid, heights, -torch.inf).amax(dim=1)
    return torch.where(valid.all(dim=1), high - low, torch.inf)


def quiet_joint_velocity(
    env, command_name: str, asset_cfg: SceneEntityCfg, command_threshold: float = 0.1,
) -> torch.Tensor:
    """Penalize constant wheel spin/leg motion too, but only for a zero command."""
    command = env.command_manager.get_command(command_name)[:, :3]
    standing = torch.linalg.vector_norm(command, dim=1) <= command_threshold
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return standing * velocity.square().mean(dim=1)


def airborne_wheel_spin(
    env, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg, grace_time: float = 0.35,
) -> torch.Tensor:
    """Allow transient unloading; discourage spinning a persistently raised wheel.

    Both entity configs must preserve the same LF/LH/RF/RH wheel order.
    """
    air_time = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    return (velocity.square() * (air_time > grace_time)).mean(dim=1)


def low_relief_upward_velocity(
    env, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg,
    velocity_threshold: float = 0.15, relief_start: float = 0.08, relief_end: float = 0.20,
) -> torch.Tensor:
    """Discourage hopping on small steps, without penalizing natural descent.

    Fade out on larger local obstacles; this is not a blanket no-jumping rule.
    Use world vertical velocity, not a tilted robot's body-frame z velocity.
    """
    relief = local_terrain_relief(env, sensor_cfg)
    easy_ground = ((relief_end - relief) / (relief_end - relief_start)).clamp(0.0, 1.0)
    upward = (env.scene[asset_cfg.name].data.root_lin_vel_w[:, 2] - velocity_threshold).clamp(min=0.0)
    return easy_ground * upward.square()


def terrain_aware_leg_posture(
    env, command_name: str, asset_cfg: SceneEntityCfg, sensor_cfg: SceneEntityCfg,
    stand_still_scale: float = 5.0, velocity_threshold: float = 0.5,
    command_threshold: float = 0.1, turn_side_penalty_scale: float = 0.5,
    flat_forward_penalty_scale: float = 2.5, relief_start: float = 0.08,
    relief_end: float = 0.25, rough_penalty_scale: float = 0.2,
) -> torch.Tensor:
    """Keep standing posture on raised flat platforms; relax only for moving on relief."""
    penalty = hy_mdp.joint_pos_penalty_except_turn_side_cmd(
        env, command_name, asset_cfg, stand_still_scale, velocity_threshold, command_threshold,
        sensor_cfg=None, turn_side_penalty_scale=turn_side_penalty_scale,
        flat_forward_penalty_scale=flat_forward_penalty_scale,
    )
    relief = local_terrain_relief(env, sensor_cfg)
    rough = ((relief - relief_start) / (relief_end - relief_start)).clamp(0.0, 1.0)
    moving = torch.linalg.vector_norm(env.command_manager.get_command(command_name)[:, :3], dim=1) > command_threshold
    return penalty * (1.0 - moving * rough * (1.0 - rough_penalty_scale))


def _stationary_mask(
    env, command_name, asset_cfg, command_threshold=0.1,
    linear_velocity_threshold=0.15, angular_velocity_threshold=0.3,
):
    """Only a commanded stop that has settled upright, not braking or recovery.

    Include yaw and lateral commands: zero forward velocity alone is not a stop.
    Use all three measured velocity components to exclude falling/jumping too.
    """
    command = env.command_manager.get_command(command_name)[:, :3]
    data = env.scene[asset_cfg.name].data
    return (
        (command.norm(dim=-1) <= command_threshold)
        & (data.root_lin_vel_b.norm(dim=-1) <= linear_velocity_threshold)
        & (data.root_ang_vel_b.norm(dim=-1) <= angular_velocity_threshold)
        & (data.projected_gravity_b[:, 2] < -0.7)
    )


def standing_wheel_velocity(
    env, command_name, asset_cfg, command_threshold=0.1,
    linear_velocity_threshold=0.15, angular_velocity_threshold=0.3,
):
    """Extra wheel-speed cost at rest; constant spin evades action-rate costs.

    This supplements, rather than replaces, the baseline zero-command reward.
    It does not mask policy actions or alter the wheel controller.
    """
    standing = _stationary_mask(
        env, command_name, asset_cfg, command_threshold,
        linear_velocity_threshold, angular_velocity_threshold,
    )
    velocity = env.scene[asset_cfg.name].data.joint_vel[:, asset_cfg.joint_ids]
    penalty = velocity.square().mean(dim=-1)
    return torch.where(standing, penalty, torch.zeros_like(penalty))


def standing_wheel_support(
    env, command_name, asset_cfg, sensor_cfg, terrain_sensor_cfg,
    grace_time=0.35, max_relief=0.08, command_threshold=0.1,
    linear_velocity_threshold=0.15, angular_velocity_threshold=0.3,
):
    """Penalize persistently unsupported wheels only when stopped on level ground.

    Air-time supplies a touchdown grace period and is reset by the contact sensor.
    The local height span (not absolute height) permits an elevated flat platform
    but excludes stairs, obstacles and invalid scans. No prescribed gait or
    four-contact requirement is imposed during locomotion or rough-ground stops.
    """
    standing = _stationary_mask(
        env, command_name, asset_cfg, command_threshold,
        linear_velocity_threshold, angular_velocity_threshold,
    )
    height = env.scene.sensors[terrain_sensor_cfg.name].data.ray_hits_w[..., 2]
    valid = torch.isfinite(height) & (height.abs() < 1.0e6)
    lower = torch.where(valid, height, torch.inf).amin(dim=-1)
    upper = torch.where(valid, height, -torch.inf).amax(dim=-1)
    level_ground = valid.all(dim=-1) & ((upper - lower) <= max_relief)
    air_time = env.scene.sensors[sensor_cfg.name].data.current_air_time[:, sensor_cfg.body_ids]
    unsupported = (air_time > grace_time).to(height.dtype).sum(dim=-1)
    return torch.where(standing & level_ground, unsupported, torch.zeros_like(unsupported))

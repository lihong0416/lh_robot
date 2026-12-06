"""Ten-level promotion/replay and exact platform masks, scoped to HY_1021."""
import numpy as np
import torch

from isaaclab.managers import SceneEntityCfg
from .base_mdp import update_gait_level_from_terrain_mean


def course_masks(env, env_ids):
    """Match TerrainGenerator's cumulative column allocation, not level>=6."""
    terrain = env.scene.terrain
    cfg = terrain.cfg.terrain_generator
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    no = torch.zeros(ids.numel(), device=env.device, dtype=torch.bool)
    if cfg is None:
        return ~no, no
    cached = getattr(env, "_hy1021_course_column_masks", None)
    if cached is None:
        sub = list(cfg.sub_terrains.items())
        proportions = np.asarray([v.proportion for _, v in sub], dtype=float)
        cumulative = np.cumsum(proportions / proportions.sum())
        columns = np.searchsorted(cumulative, np.arange(cfg.num_cols)/cfg.num_cols+.001, side="right")
        flat_cols = torch.tensor([sub[i][0] == "flat" for i in columns], device=env.device)
        platform_cols = torch.tensor([getattr(sub[i][1], "course_kind", "") == "platform" for i in columns], device=env.device)
        cached = env._hy1021_course_column_masks = (flat_cols, platform_cols)
    flat_cols, platform_cols = cached
    types, levels = terrain.terrain_types[ids], terrain.terrain_levels[ids]
    flat = flat_cols[types]
    platform = ~flat & ((levels == 6) | ((levels >= 7) & platform_cols[types]))
    return flat, platform


def terrain_levels_vel(env, env_ids, asset_cfg=SceneEntityCfg("robot")):
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    robot, terrain = env.scene[asset_cfg.name], env.scene.terrain
    last = terrain.cfg.terrain_generator.num_rows - 1
    command = env.command_manager.get_command("base_velocity")
    local = robot.data.root_pos_w[ids] - env.scene.env_origins[ids]
    distance = torch.linalg.norm(local[:, :2], dim=-1)
    _, platform = course_masks(env, ids)
    success = distance > terrain.cfg.terrain_generator.size[0]/2.
    recovered = ((local[:, 2]-.42).abs() < .20)
    recovered &= robot.data.projected_gravity_b[ids, :2].abs().amax(-1) < .55
    recovered &= robot.data.root_lin_vel_w[ids, 2].abs() < .50
    success = torch.where(platform, (local[:, 0] > terrain.cfg.terrain_generator.size[0]/2.) & recovered, success)
    up = success & (torch.rand_like(distance) < .8) & (terrain.terrain_levels[ids] < last)
    down = (distance < torch.linalg.norm(command[ids, :2], dim=-1)*env.max_episode_length_s*.5) & ~up
    terrain.update_env_origins(ids, up, down)

    # Do not unlock 7..9 just because an environment once reached 6. Reach 9
    # progressively, then replay 0..9 with the original balanced replay policy.
    state = getattr(env, "_hy1021_max_terrain_level_reached", None)
    if state is None:
        state = terrain.terrain_levels.clone().long()
        env._hy1021_max_terrain_level_reached = state
    state[ids] = torch.maximum(state[ids], terrain.terrain_levels[ids]).clamp(max=last)
    selected = ids[state[ids] >= last]
    if selected.numel():
        count = last + 1
        offset = int(torch.randint(count, (1,), device=env.device).item())
        target = (torch.arange(selected.numel(), device=env.device) + offset) % count
        target = target[torch.randperm(selected.numel(), device=env.device)]
        terrain.terrain_levels[selected] = target
        origins = terrain.terrain_origins[target, terrain.terrain_types[selected]]
        terrain.env_origins[selected] = origins
        env.scene.env_origins[selected] = origins
    mean = terrain.terrain_levels.float().mean()
    update_gait_level_from_terrain_mean(mean)
    # Per-level occupancy avoids interpreting a mixed-terrain mean as a cap.
    # extras['log'] is cleared AFTER curriculum.compute() by the environment;
    # expose these through a second CurriculumTerm, not a transient dict write.
    log = env._hy1021_terrain_metrics = {}
    flat, _ = course_masks(env, torch.arange(env.num_envs, device=env.device))
    nonflat_count = (~flat).sum().clamp(min=1)
    for level in range(last+1):
        log[f"level_{level}_fraction"] = (terrain.terrain_levels == level).float().mean()
        log[f"nonflat_level_{level}_fraction"] = ((terrain.terrain_levels == level) & ~flat).sum() / nonflat_count
    log["max_level"] = terrain.terrain_levels.max().float()
    log["nonflat_max_level"] = torch.where(flat, 0, terrain.terrain_levels).max().float()
    return mean


def terrain_progress_metrics(env, env_ids):
    return getattr(env, "_hy1021_terrain_metrics", {})


def platform_front_stall_penalty(env, command_name, asset_cfg=SceneEntityCfg("robot"),
                                platform_start_level=6, front_x_range=(.5, 2.),
                                command_threshold=.1, speed_threshold=.1,
                                grace_time=1., max_excess_time=3.):
    robot = env.scene[asset_cfg.name]
    _, platform = course_masks(env, torch.arange(env.num_envs, device=env.device))
    local_x = robot.data.root_pos_w[:, 0] - env.scene.env_origins[:, 0]
    cmd = env.command_manager.get_command(command_name)
    monitored = platform & (local_x >= front_x_range[0]) & (local_x <= front_x_range[1])
    monitored &= torch.linalg.norm(cmd[:, :2], dim=-1) > command_threshold
    stalled = monitored & (robot.data.root_lin_vel_w[:, 0] < speed_threshold)
    timer = getattr(env, "_hy_platform_front_stall_time", torch.zeros(env.num_envs, device=env.device))
    timer = torch.where(stalled, timer+env.step_dt, timer)
    timer = torch.where(monitored & ~stalled, (timer-env.step_dt).clamp(min=0.), timer)
    timer = torch.where(monitored, timer, torch.zeros_like(timer))
    env._hy_platform_front_stall_time = timer
    return (timer-grace_time).clamp(min=0., max=max_excess_time)

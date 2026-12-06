"""Bounded touchdown feedback and posture relief for HY_1021 pure turns only."""
import torch
from isaaclab.managers import ManagerTermBase
from .rewards import terrain_aware_leg_posture


def turning_leg_posture(env, command_name, asset_cfg, sensor_cfg,
                        turn_side_penalty_scale=0.5, rough_penalty_scale=0.2,
                        turn_penalty_scale=0.2):
    """Relax ONLY pure yaw; retain NP3O's forward/side/standing/terrain recipe."""
    penalty = terrain_aware_leg_posture(
        env, command_name, asset_cfg, sensor_cfg,
        turn_side_penalty_scale=turn_side_penalty_scale, rough_penalty_scale=rough_penalty_scale,
    )
    command = env.command_manager.get_command(command_name)
    pure_turn = (command[:, :2].norm(dim=-1) < .1) & (command[:, 2].abs() > .1)
    return penalty * torch.where(pure_turn, turn_penalty_scale / turn_side_penalty_scale, 1.)


def touchdown_score(air_time, clearance, min_air_time, target_air_time,
                    min_clearance, target_clearance, max_air_time, max_reward):
    """Non-negative per-foot score; reject chatter and prolonged suspension.

    Returned only on touchdown by TurningAirTime. Raising a foot higher or
    holding it longer than the target cannot earn additional reward.
    """
    duration_score = ((air_time - min_air_time) / (target_air_time - min_air_time)).clamp(0., 1.)
    height_score = ((clearance - min_clearance) / (target_clearance - min_clearance)).clamp(0., 1.)
    return max_reward * duration_score * height_score * (air_time <= max_air_time)


class TurningAirTime(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        p = cfg.params
        if not 0. <= p["min_air_time"] < p["target_air_time"] <= p["max_air_time"]:
            raise ValueError("Require 0 <= min_air_time < target_air_time <= max_air_time")
        if not 0. <= p["min_clearance"] < p["target_clearance"] or p["max_reward"] <= 0.:
            raise ValueError("Require 0 <= min_clearance < target_clearance and positive max_reward")
        self.state = None
        self.reset_pending = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids=None):
        self.reset_pending[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, command_name, sensor_cfg, asset_cfg,
                 min_air_time, target_air_time, min_clearance, target_clearance,
                 max_air_time, max_reward, cmd_threshold=0.1, lin_vel_threshold=0.1):
        sensor = env.scene.sensors[sensor_cfg.name]
        in_contact = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.
        first_contact = sensor.compute_first_contact(env.step_dt)[:, sensor_cfg.body_ids]
        air_time = sensor.data.last_air_time[:, sensor_cfg.body_ids]
        height = env.scene[asset_cfg.name].data.body_pos_w[:, asset_cfg.body_ids, 2]
        command = env.command_manager.get_command(command_name)
        turning = ((command[:, :2].norm(dim=-1) < lin_vel_threshold)
                   & (command[:, 2].abs() > cmd_threshold))
        if self.state is None:
            self.state = {
                "ground_height": height.clone(), "max_air_height": height.clone(),
                "was_in_contact": in_contact.clone(), "turn_swing": torch.zeros_like(in_contact),
            }
        state = self.state
        reset = self.reset_pending[:, None]
        for key in ("ground_height", "max_air_height"):
            state[key] = torch.where(reset, height, state[key])
        state["was_in_contact"] = torch.where(reset, in_contact, state["was_in_contact"])
        state["turn_swing"] &= ~reset
        takeoff = state["was_in_contact"] & ~in_contact
        state["turn_swing"] = torch.where(takeoff, turning[:, None], state["turn_swing"])
        state["turn_swing"] &= turning[:, None]
        state["max_air_height"] = torch.where(
            in_contact, state["max_air_height"], torch.maximum(state["max_air_height"], height))
        score = touchdown_score(
            air_time, state["max_air_height"] - state["ground_height"],
            min_air_time, target_air_time, min_clearance, target_clearance, max_air_time, max_reward,
        )
        # A swing must start AND finish under a turn command. No reward at
        # reset, while standing, for inherited airborne states, or for hovering.
        reward = (score * first_contact * state["turn_swing"] * ~reset).sum(dim=-1)
        for key in ("ground_height", "max_air_height"):
            state[key] = torch.where(in_contact, height, state[key])
        state["turn_swing"] &= ~in_contact
        state["was_in_contact"] = in_contact.clone()
        self.reset_pending.zero_()
        return reward

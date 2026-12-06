"""Leg-major action ABI feeding HY's existing delayed PD actuators."""
import torch
from isaaclab.managers import ActionTerm, ActionTermCfg
from isaaclab.utils import configclass

from .contract import JOINT_NAMES, action_targets


class DeploymentAction(ActionTerm):
    """Set 12 leg positions and four wheel velocities in deployment order."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.joint_ids, names = self._asset.find_joints(JOINT_NAMES, preserve_order=True)
        if names != JOINT_NAMES:
            raise ValueError(f"HY_1021 deployment joint mapping mismatch: {names}")
        self._raw_actions = torch.zeros(env.num_envs, 16, device=env.device)
        self._processed_actions = torch.zeros_like(self._raw_actions)
        self.default_q = self._asset.data.default_joint_pos[:, self.joint_ids].clone()
        self.position_targets = self.default_q.clone()
        self.velocity_targets = torch.zeros_like(self._raw_actions)

    @property
    def action_dim(self):
        return 16

    @property
    def raw_actions(self):
        return self._raw_actions

    @property
    def processed_actions(self):
        return self._processed_actions

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        self._processed_actions.copy_(actions)
        position, velocity = action_targets(actions, self.default_q)
        self.position_targets.copy_(position)
        self.velocity_targets.copy_(velocity)

    def apply_actions(self):
        self._asset.set_joint_position_target(self.position_targets, joint_ids=self.joint_ids)
        self._asset.set_joint_velocity_target(self.velocity_targets, joint_ids=self.joint_ids)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self._raw_actions[ids] = 0.
        self._processed_actions[ids] = 0.
        self.position_targets[ids] = self.default_q[ids]
        self.velocity_targets[ids] = 0.


@configclass
class DeploymentActionCfg(ActionTermCfg):
    class_type: type = DeploymentAction
    asset_name: str = "robot"

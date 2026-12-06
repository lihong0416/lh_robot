from __future__ import annotations

import torch

from isaaclab.envs import ManagerBasedRLEnv
from isaaclab.assets import Articulation

from .robot_cfg import HY_LEG_JOINT_NAMES, HY_POLICY_JOINT_NAMES, HY_WHEEL_JOINT_NAMES


class HY1021Env(ManagerBasedRLEnv):
    """ManagerBasedRLEnv that exposes the three latest-method NP3O costs through infos.

    The task/reward dynamics remain those configured by the HY environment.  Costs are extra training signals only.
    """

    def _np3o_joint_ids(self):
        if not hasattr(self, "_hy_np3o_ids"):
            robot: Articulation = self.scene["robot"]
            all_ids, _ = robot.find_joints(HY_POLICY_JOINT_NAMES, preserve_order=True)
            leg_ids, _ = robot.find_joints(HY_LEG_JOINT_NAMES, preserve_order=True)
            wheel_ids, _ = robot.find_joints(HY_WHEEL_JOINT_NAMES, preserve_order=True)
            self._hy_np3o_ids = (all_ids, leg_ids, wheel_ids)
        return self._hy_np3o_ids

    def _compute_np3o_costs(self) -> torch.Tensor:
        robot: Articulation = self.scene["robot"]
        all_ids, leg_ids, wheel_ids = self._np3o_joint_ids()

        # 1) soft position-limit violation. Wheels are intentionally excluded because angle is unbounded.
        limits = robot.data.soft_joint_pos_limits
        if limits.ndim == 2:
            lo = limits[leg_ids, 0].unsqueeze(0)
            hi = limits[leg_ids, 1].unsqueeze(0)
        else:
            lo = limits[:, leg_ids, 0]
            hi = limits[:, leg_ids, 1]
        q = robot.data.joint_pos[:, leg_ids]
        pos_violation = torch.relu(lo - q) + torch.relu(q - hi)
        pos_cost = pos_violation.mean(dim=1)

        # 2) torque-limit violation using unchanged HY actuator limits.
        tau = torch.abs(robot.data.applied_torque[:, all_ids])
        tau_limit = torch.full_like(tau, 140.0)
        # policy order is 12 leg + 4 wheel in the mature HY branch.
        if tau.shape[1] >= 16:
            tau_limit[:, 12:16] = 28.68
        torque_cost = torch.relu(tau / tau_limit - 1.0).mean(dim=1)

        # 3) joint-velocity-limit violation using unchanged HY limits.
        dq = torch.abs(robot.data.joint_vel[:, all_ids])
        vel_limit = torch.full_like(dq, 15.18)
        if dq.shape[1] >= 16:
            vel_limit[:, 12:16] = 99.0
        vel_cost = torch.relu(dq / vel_limit - 1.0).mean(dim=1)

        return torch.stack((pos_cost, torque_cost, vel_cost), dim=-1)

    def step(self, action: torch.Tensor):
        obs, reward, terminated, truncated, extras = super().step(action)
        extras["np3o_costs"] = self._compute_np3o_costs()
        return obs, reward, terminated, truncated, extras

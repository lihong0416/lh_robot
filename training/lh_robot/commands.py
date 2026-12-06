"""HY_1021-only sustained yaw samples; preserve HY's other command slots."""
import torch
from isaaclab.utils import configclass

from .base_mdp import HYVelocityCommand, HYVelocityCommandCfg
from .course_mdp import course_masks


class HY1021VelocityCommand(HYVelocityCommand):
    def _align_platform_translation_with_crossing(self, env_ids):
        # Only genuine platform tiles use the crossing-axis objective. High
        # stairs/pits/slopes must not inherit HY's old "all levels >=6" mask.
        ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        _, mask = course_masks(self._env, ids)
        ids = ids[mask]
        if ids.numel() == 0:
            return
        xy = self.vel_command_b[ids, :2]
        active = torch.linalg.norm(xy, dim=-1) > .1
        heading = self._env.scene["robot"].data.heading_w[ids]
        c, s = torch.cos(heading), torch.sin(heading)
        xw, yw = (c*xy[:, 0]-s*xy[:, 1]).abs(), s*xy[:, 0]+c*xy[:, 1]
        aligned = torch.stack((c*xw+s*yw, -s*xw+c*yw), dim=-1)
        self.vel_command_b[ids, :2] = torch.where(active[:, None], aligned, xy)

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if not 0. <= cfg.direct_yaw_fraction <= 1.:
            raise ValueError("direct_yaw_fraction must be in [0, 1]")
        if not 0.1 < cfg.direct_yaw_min <= min(-self._full_yaw[0], self._full_yaw[1]):
            raise ValueError("direct_yaw_min must exceed the dead zone and fit both yaw bounds")

    def _resample_command(self, env_ids):
        super()._resample_command(env_ids)
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        # Only heading-controlled, non-standing pure-yaw samples are eligible.
        # Forward, lateral, mixed and commanded-stop samples are untouched.
        pure_yaw = (
            self.is_heading_env[env_ids] & ~self.is_standing_env[env_ids]
            & (self.vel_command_b[env_ids, :2] == 0.).all(dim=-1)
        )
        selected = env_ids[pure_yaw]
        selected = selected[torch.rand(selected.numel(), device=self.device) < self.cfg.direct_yaw_fraction]
        if selected.numel() == 0:
            return
        positive = torch.rand(selected.numel(), device=self.device) < .5
        upper = torch.where(positive, self._full_yaw[1], -self._full_yaw[0])
        magnitude = self.cfg.direct_yaw_min + torch.rand(selected.numel(), device=self.device) * (
            upper - self.cfg.direct_yaw_min)
        self.vel_command_b[selected, 2] = torch.where(positive, magnitude, -magnitude)
        # The inherited heading update must NOT overwrite these commands.
        # They remain constant until the usual next resample/reset (10 s).
        self.is_heading_env[selected] = False


@configclass
class HY1021VelocityCommandCfg(HYVelocityCommandCfg):
    class_type: type = HY1021VelocityCommand
    direct_yaw_fraction: float = .5  # half of the ~20% pure-yaw slots
    direct_yaw_min: float = .2  # rad/s; upper bounds remain the deployment limits

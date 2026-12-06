"""Common reward slots and stationary-contact terms."""
from isaaclab.utils import configclass
from isaaclab.managers import RewardTermCfg as RewTerm, SceneEntityCfg
from .base_env_cfg import BaseRewardsCfgHY
from .robot_cfg import HY_WHEEL_JOINT_NAMES, HY_WHEEL_BODY_NAMES
from . import rewards as mdp


@configclass
class WheelRewardsCfg(BaseRewardsCfgHY):
    quiet_wheel_velocity: RewTerm | None = None
    quiet_leg_velocity: RewTerm | None = None
    wheel_long_air: RewTerm | None = None
    airborne_wheel_spin: RewTerm | None = None
    low_relief_upward_velocity: RewTerm | None = None


@configclass
class StationaryRewardsCfg(WheelRewardsCfg):
    # Additions only: all moving-policy rewards/weights remain the NP3O baseline.
    standing_wheel_velocity = RewTerm(
        func=mdp.standing_wheel_velocity,
        weight=-0.02,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot", joint_names=HY_WHEEL_JOINT_NAMES, preserve_order=True),
            "command_threshold": 0.1,
            "linear_velocity_threshold": 0.15,
            "angular_velocity_threshold": 0.3,
        },
    )
    standing_wheel_support = RewTerm(
        func=mdp.standing_wheel_support,
        weight=-1.0,
        params={
            "command_name": "base_velocity",
            "asset_cfg": SceneEntityCfg("robot"),
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=HY_WHEEL_BODY_NAMES, preserve_order=True),
            "terrain_sensor_cfg": SceneEntityCfg("height_scanner"),
            "grace_time": 0.35,
            "max_relief": 0.08,
            "command_threshold": 0.1,
            "linear_velocity_threshold": 0.15,
            "angular_velocity_threshold": 0.3,
        },
    )

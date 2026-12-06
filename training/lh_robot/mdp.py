"""Training actor history and privileged critic observations."""
import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.envs.mdp import height_scan
from .contract import FOOT_NAMES
from isaaclab.managers import ManagerTermBase

from .contract import JOINT_NAMES, ObservationHistory, add_proprioceptive_noise, pack_observation


def current_observation(env, command_name="base_velocity"):
    robot = env.scene["robot"]
    if not hasattr(env, "_hy1021_deploy_joint_ids"):
        ids, names = robot.find_joints(JOINT_NAMES, preserve_order=True)
        if names != JOINT_NAMES:
            raise ValueError(f"HY_1021 observation joint mapping mismatch: {names}")
        env._hy1021_deploy_joint_ids = ids
    ids = env._hy1021_deploy_joint_ids
    data = robot.data
    return pack_observation(
        data.root_ang_vel_b, data.projected_gravity_b,
        env.command_manager.get_command(command_name)[:, :3],
        data.joint_pos[:, ids], data.default_joint_pos[:, ids], data.joint_vel[:, ids],
        env.action_manager.action,
    )


class DeploymentObservation(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.history = ObservationHistory(env.num_envs, env.device)

    def reset(self, env_ids=None):
        self.history.reset(env_ids)

    def __call__(self, env):
        current = current_observation(env)
        if env.cfg.observations.policy.enable_corruption:
            current = add_proprioceptive_noise(current)
        # Current and FIFO use the SAME noisy sample. Repeated reads during
        # runner setup neither advance history nor change its last frame.
        return self.history.update(current, env.common_step_counter)


def reference_body_force(env, env_ids, force_range, asset_cfg):
    """One physics-step force pulse in the base's LOCAL frame, as in DOG.py.

    The interval event runs after a control step. The instantaneous composer
    delivers this pulse at the next physics write and clears it automatically;
    a permanent wrench would incorrectly turn the pulse into a sustained load.
    No direct torque is added. Each local XYZ component is sampled separately.
    """
    if len(asset_cfg.body_ids) != 1:
        raise ValueError("HY_1021 disturbance must target exactly the base body")
    count = env.num_envs if env_ids is None else len(env_ids)
    if count == 0:
        return
    force = torch.empty((count, 1, 3), device=env.device).uniform_(*force_range)
    env.scene[asset_cfg.name].instantaneous_wrench_composer.add_forces_and_torques(
        forces=force, torques=torch.zeros_like(force),
        body_ids=asset_cfg.body_ids, env_ids=env_ids, is_global=False,
    )


def cache_physics(env, env_ids=None):
    """Read PhysX after startup randomization; keep CPU queries out of rollout.

    Materials are randomized per shape. The two material features report the
    actual shape-mean dynamic friction and restitution, not nominal constants.
    """
    robot = env.scene["robot"]
    base = robot.find_bodies("base")[0][0]
    masses = robot.root_physx_view.get_masses().to(env.device)
    com = robot.root_physx_view.get_coms()[:, base, :3].to(env.device)
    materials = robot.root_physx_view.get_material_properties().to(env.device)
    added_mass = masses[:, base] - robot.data.default_mass[:, base].to(env.device)
    env._hy1021_physics = torch.cat((added_mass[:, None], com - env._hy1021_nominal_com,
                                    materials[:, :, 1:].mean(1)), dim=-1)


class CriticObservation(ManagerTermBase):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        robot = env.scene["robot"]
        self.joint_ids, names = robot.find_joints(JOINT_NAMES, preserve_order=True)
        if names != JOINT_NAMES:
            raise ValueError(f"HY_1021 privileged joint order mismatch: {names}")
        base = robot.find_bodies("base")[0][0]
        env._hy1021_nominal_com = robot.root_physx_view.get_coms()[:, base, :3].to(env.device).clone()
        self.contacts_cfg = SceneEntityCfg("contact_forces", body_names=FOOT_NAMES, preserve_order=True)
        self.contacts_cfg.resolve(env.scene)
        self.scan_cfg = SceneEntityCfg("height_scanner")
        self.scan_cfg.resolve(env.scene)
        cache_physics(env)

    def __call__(self, env):
        robot = env.scene["robot"]
        sensor = env.scene["contact_forces"]
        contacts = (sensor.data.current_contact_time[:, self.contacts_cfg.body_ids] > 0.).float()
        scan = height_scan(env, sensor_cfg=self.scan_cfg).clamp(-1., 1.)
        kp0, kd0 = robot.data.default_joint_stiffness, robot.data.default_joint_damping
        kp, kd = torch.zeros_like(kp0), torch.zeros_like(kd0)
        strength = torch.ones_like(kp0)
        for actuator in robot.actuators.values():
            ids = actuator.joint_indices
            kp[:, ids], kd[:, ids] = actuator.stiffness, actuator.damping
            strength[:, ids] = actuator.motor_strength
        # A zero nominal wheel Kp stays zero; its effective relative gain is 1.
        kp_factor = torch.where(kp0 != 0, kp / kp0.clamp_min(1e-8), torch.ones_like(kp0))
        kd_factor = torch.where(kd0 != 0, kd / kd0.clamp_min(1e-8), torch.ones_like(kd0))
        lag = robot.actuators["joint"].positions_delay_buffer.time_lags.float()[:, None]
        extra = torch.cat((lag, env._hy1021_physics, strength[:, self.joint_ids],
                           kp_factor[:, self.joint_ids], kd_factor[:, self.joint_ids]), dim=-1)
        # HY_NP3O supervises CURRENT velocity in m/s, not a previous-step scaled
        # label. Velocity predictions are internal to the exported student.
        # Preserve the first 64 teacher inputs and all 251 old critic channels.
        # Append 55 = lag1 + mass/COM4 + material2 + strength16 + Kp16 + Kd16.
        return torch.cat((robot.data.root_lin_vel_b, current_observation(env), contacts, scan, extra), dim=-1)

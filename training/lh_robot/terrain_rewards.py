"""Reward-only wheel/leg coordination; no change to the deployment interface.

Borrow the reference's command/terrain-dependent posture regularization, not
its fixed swing-height target. Use short per-wheel terrain patches instead of
the full scan span. Unknown terrain must not impose a new height restriction.
"""
import torch

from isaaclab.managers import ManagerTermBase

from .turn_rewards import turning_leg_posture
from .base_mdp import joint_mirror as baseline_joint_mirror
from .base_mdp import terrain_type_flat_orientation_l2 as baseline_orientation


def wheel_terrain_patch(rays, feet, direction, patch_radius=.18, lookahead=.15):
    """Min/max terrain in a short capsule along the commanded world-XY path.

    All coordinates are world coordinates. Three rays are required per wheel;
    an invalid scan disables the added restriction rather than treating a ray
    miss as ground at zero. Returned heights remain finite even on a ray miss.
    """
    valid_rays = torch.isfinite(rays).all(dim=-1) & (rays.abs() < 1.e6).all(dim=-1)
    safe_rays = torch.where(valid_rays[..., None], rays, torch.zeros_like(rays))
    delta = safe_rays[:, None, :, :2] - feet[:, :, None, :2]
    # Either one translation direction per robot or a separate tangent per wheel.
    direction = direction[:, None, :] if direction.ndim == 2 else direction
    along = (delta * direction[:, :, None, :]).sum(dim=-1).clamp(0., lookahead)
    distance = delta - along[..., None] * direction[:, :, None, :]
    mask = (distance.square().sum(dim=-1) <= patch_radius**2) & valid_rays[:, None, :]
    known = (mask.sum(dim=-1) >= 3) & valid_rays.all(dim=-1)[:, None]
    z = safe_rays[:, None, :, 2]
    lower = torch.where(mask, z, torch.inf).amin(dim=-1)
    upper = torch.where(mask, z, -torch.inf).amax(dim=-1)
    return (torch.where(known, lower, torch.zeros_like(lower)),
            torch.where(known, upper, torch.zeros_like(upper)), known)


def wheel_motion_direction(command, feet, base_position, heading):
    """World-XY tangent of v + omega x r, including pure yaw and reverse turns.

    This is reward-only lookahead, NOT a commanded foot trajectory. A stationary
    wheel has a zero direction and uses the circular patch under that wheel.
    """
    c, s = heading.cos(), heading.sin()
    translation = torch.stack((c * command[:, 0] - s * command[:, 1],
                               s * command[:, 0] + c * command[:, 1]), dim=-1)
    relative = feet[..., :2] - base_position[:, None, :2]
    tangent = torch.stack((-relative[..., 1], relative[..., 0]), dim=-1)
    velocity = translation[:, None, :] + command[:, None, 2:3] * tangent
    return velocity / velocity.norm(dim=-1, keepdim=True).clamp_min(1.e-6)


def _terrain(env, command_name, foot_cfg, terrain_sensor_cfg, patch_radius, lookahead,
             include_yaw=False):
    robot = env.scene[foot_cfg.name]
    command = env.command_manager.get_command(command_name)
    planar = command[:, :2]
    direction = planar / planar.norm(dim=-1, keepdim=True).clamp_min(1.e-6)
    yaw = robot.data.heading_w
    cosine, sine = yaw.cos(), yaw.sin()
    world_direction = torch.stack((cosine * direction[:, 0] - sine * direction[:, 1],
                                   sine * direction[:, 0] + cosine * direction[:, 1]), dim=-1)
    feet = robot.data.body_pos_w[:, foot_cfg.body_ids]
    if include_yaw:
        world_direction = wheel_motion_direction(command, feet, robot.data.root_pos_w, yaw)
    rays = env.scene.sensors[terrain_sensor_cfg.name].data.ray_hits_w
    lower, upper, known = wheel_terrain_patch(rays, feet, world_direction, patch_radius, lookahead)
    return command, feet, lower, upper, known


def terrain_blend(relief, relief_start=.03, relief_end=.20):
    """Continuous local flat-to-obstacle blend, independent of world elevation."""
    if not 0. <= relief_start < relief_end:
        raise ValueError("Require 0 <= relief_start < relief_end")
    blend = ((relief - relief_start) / (relief_end - relief_start)).clamp(0., 1.)
    return blend.square() * (3. - 2. * blend)


def motion_weight(command):
    """No hole for slow translation or pure yaw; zero only at a zero command."""
    return 1. - torch.exp(-command[:, :2].square().sum(-1) / .1**2 - command[:, 2].square() / .2**2)


def local_base_height(rays, base_position, heading, half_length=.20, half_width=.20):
    """Vertical base-link height above a small yaw-aligned terrain footprint.

    Like the reference's central height samples, NOT world Z, full-scan mean,
    wheel height or whole-robot center of mass. Distant risers must not change
    the target. Require finite rays and coverage on both sides of both axes.
    """
    if half_length <= 0. or half_width <= 0.:
        raise ValueError("Height footprint half extents must be positive")
    finite = torch.isfinite(rays).all(-1) & (rays.abs() < 1.e6).all(-1)
    base_valid = torch.isfinite(base_position).all(-1) & torch.isfinite(heading)
    safe_rays = torch.where(finite[..., None], rays, torch.zeros_like(rays))
    base = torch.where(base_valid[:, None], base_position, torch.zeros_like(base_position))
    yaw = torch.where(base_valid, heading, torch.zeros_like(heading))
    delta = safe_rays[..., :2] - base[:, None, :2]
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    x, y = c * delta[..., 0] + s * delta[..., 1], -s * delta[..., 0] + c * delta[..., 1]
    mask = (x.abs() <= half_length + 1.e-5) & (y.abs() <= half_width + 1.e-5) & finite
    count = mask.sum(-1)
    known = (count >= 9) & finite.all(-1) & base_valid
    for axis in (x, y):
        known &= (mask & (axis < -.025)).any(-1) & (mask & (axis > .025)).any(-1)
    ground = (safe_rays[..., 2] * mask).sum(-1) / count.clamp_min(1)
    height = torch.where(known, base[:, 2] - ground, torch.zeros_like(ground))
    return height, known


def body_height_band_cost(height, known, gravity_z, supported, obstacle_gate,
                          target_height=.40, deadband=.05, obstacle_extra_band=.03,
                          max_error=.15):
    """Small bounded linear cost OUTSIDE a free range; no reward for crouching.

    Nominal HY deployed pose has ~0.402 m base-link height (not reference .48).
    0.35--0.45 m is free on level ground; supported transitions smoothly allow
    0.32--0.48 m. Widen both ends so climbs/slopes aren't forced into a squat.
    Flight and bad scans must not generate artificial height targets.
    """
    if not 0. < deadband < target_height or not 0. <= obstacle_extra_band < target_height - deadband or max_error <= 0.:
        raise ValueError("Invalid body height band")
    valid = known & torch.isfinite(height) & torch.isfinite(gravity_z) & torch.isfinite(obstacle_gate)
    h = torch.where(valid, height, torch.full_like(height, target_height))
    gate = torch.where(valid, obstacle_gate, torch.zeros_like(obstacle_gate)).clamp(0., 1.)
    free = deadband + obstacle_extra_band * gate
    excess = ((h - target_height).abs() - free).clamp(0., max_error)
    upright = torch.where(valid, -gravity_z, torch.zeros_like(gravity_z)).clamp(0., 1.)
    return excess * upright * valid * supported


def terrain_relative_body_height(env, asset_cfg, command_name, foot_cfg,
                                 terrain_sensor_cfg, contact_cfg,
                                 target_height=.40, deadband=.05, obstacle_extra_band=.03,
                                 max_error=.15, half_length=.20, half_width=.20):
    """Training-only height shaping; the actor still receives no terrain scan."""
    data = env.scene[asset_cfg.name].data
    rays = env.scene.sensors[terrain_sensor_cfg.name].data.ray_hits_w
    height, known = local_base_height(rays, data.root_pos_w, data.heading_w, half_length, half_width)
    command, _, low, high, terrain_known = _terrain(
        env, command_name, foot_cfg, terrain_sensor_cfg, .18, .15)
    contact = env.scene.sensors[contact_cfg.name].data.current_contact_time[:, contact_cfg.body_ids] > 0.
    supported = contact.sum(-1) >= 2
    gate = step_coordination_gate(command, low, high, terrain_known, data.projected_gravity_b[:, 2])
    return body_height_band_cost(height, known, data.projected_gravity_b[:, 2], supported, gate,
                                 target_height, deadband, obstacle_extra_band, max_error)


def rolling_posture_scale(command, relief, known, relief_start=.06, relief_end=.25,
                          rough_penalty_scale=.2, rolling_scale=2.5):
    """Smoothly relax each leg near obstacles and during lateral/yaw motion."""
    blend = ((relief - relief_start) / (relief_end - relief_start)).clamp(0., 1.)
    blend = blend.square() * (3. - 2. * blend)
    forward = ((command[:, 0].abs() - .1) / .4).clamp(0., 1.)
    wheel_friendly = torch.exp(-5. * command[:, 1].abs() - 2. * command[:, 2].abs())
    level_scale = 1. + (rolling_scale - 1.) * forward * wheel_friendly
    scale = rough_penalty_scale + (1. - blend) * (level_scale[:, None] - rough_penalty_scale)
    return torch.where(known, scale, torch.full_like(scale, rough_penalty_scale))


def step_coordination_gate(command, lower, upper, known, gravity_z,
                           relief_start=.06, relief_end=.20):
    """Bounded whole-body freedom over LOCAL support-height transitions.

    Do not use absolute world/base height or the entire scanner's distant span.
    Comparing four short wheel patches detects split-level support even after
    the front wheels reach the upper tread. Elevated flat platforms have zero
    gate. Preserve stationary, pure-yaw and pure-lateral behavior exactly.
    Unknown terrain and tipped robots do not activate the added relaxation.
    """
    if not 0. <= relief_start < relief_end:
        raise ValueError("Require 0 <= relief_start < relief_end")
    valid = known.all(dim=-1) & torch.isfinite(lower).all(-1) & torch.isfinite(upper).all(-1)
    low = torch.where(valid[:, None], lower, torch.zeros_like(lower))
    high = torch.where(valid[:, None], upper, torch.zeros_like(upper))
    relief = high.amax(-1) - low.amin(-1)
    blend = ((relief - relief_start) / (relief_end - relief_start)).clamp(0., 1.)
    blend = blend.square() * (3. - 2. * blend)
    active = (command[:, 0].abs() > .1) & (gravity_z < -.7) & valid
    return torch.where(active, blend, torch.zeros_like(blend))


def support_posture_freedom(scale, gate, contact, moving_deadband=.08,
                            support_deadband=.14, rolling_scale=2.5, support_penalty_scale=.6):
    """Only grounded legs get extra compliant posture freedom; never pay to squat.

    Swing-leg shaping is unchanged so the existing anti-excess-lift cost remains
    meaningful. At least two supported wheels are required. This is a soft
    reward change, not a control target, base-height target or motor gain change.
    """
    if not 0. <= moving_deadband <= support_deadband or not 0. < support_penalty_scale <= rolling_scale:
        raise ValueError("Invalid support posture bounds")
    blend = gate[:, None] * contact * (contact.sum(-1, keepdim=True) >= 2)
    ceiling = rolling_scale + blend * (support_penalty_scale - rolling_scale)
    deadband = moving_deadband + blend * (support_deadband - moving_deadband)
    return torch.minimum(scale, ceiling), deadband


def high_obstacle_support_gate(command, lower, upper, known, gravity_z, contact,
                               relief_start=.18, relief_end=.30):
    """Local high obstacle + translation + upright + >=2 supported wheels.

    This is NOT a terrain-level switch. Flat plateaus, distant obstacles,
    standing, pure turns, invalid scans and flight keep the previous recipe.
    """
    gate = step_coordination_gate(command, lower, upper, known, gravity_z,
                                  relief_start, relief_end)
    return gate * (contact.sum(-1) >= 2)


def high_obstacle_gate(env, command_name, asset_cfg, foot_cfg, terrain_sensor_cfg,
                       contact_cfg, relief_start=.18, relief_end=.30,
                       patch_radius=.18, lookahead=.15):
    command, _, lower, upper, known = _terrain(
        env, command_name, foot_cfg, terrain_sensor_cfg, patch_radius, lookahead)
    contact = env.scene.sensors[contact_cfg.name].data.current_contact_time[:, contact_cfg.body_ids] > 0.
    return high_obstacle_support_gate(command, lower, upper, known,
        env.scene[asset_cfg.name].data.projected_gravity_b[:, 2], contact, relief_start, relief_end)


def high_obstacle_orientation(env, asset_cfg, complex_scale, command_name, foot_cfg,
                              terrain_sensor_cfg, contact_cfg, pitch_scale=.5,
                              relief_start=.18, relief_end=.30):
    """Relax pitch cost only; roll cost, upright termination and contacts stay."""
    if not 0. < pitch_scale <= 1.:
        raise ValueError('pitch_scale must be in (0,1]')
    value = baseline_orientation(env, asset_cfg, complex_scale)
    gate = high_obstacle_gate(env, command_name, asset_cfg, foot_cfg,
                              terrain_sensor_cfg, contact_cfg, relief_start, relief_end)
    gravity = env.scene[asset_cfg.name].data.projected_gravity_b
    # projected gravity x encodes pitch; preserve roll (y) and exact zero tilt.
    pitch_fraction = gravity[:, 0].square() / gravity[:, :2].square().sum(-1).clamp_min(1.e-12)
    return value * (1. - (1. - pitch_scale) * gate * pitch_fraction)


def high_obstacle_torques_l2(env, asset_cfg, command_name, foot_cfg,
                            terrain_sensor_cfg, contact_cfg, obstacle_scale=.5,
                            relief_start=.18, relief_end=.30):
    """Allow short obstacle effort via smaller COST, never via extra force."""
    if not 0. < obstacle_scale <= 1.:
        raise ValueError('obstacle_scale must be in (0,1]')
    gate = high_obstacle_gate(env, command_name, asset_cfg, foot_cfg,
                              terrain_sensor_cfg, contact_cfg, relief_start, relief_end)
    torque = env.scene[asset_cfg.name].data.applied_torque[:, asset_cfg.joint_ids]
    return torque.square().sum(-1) * (1. - (1. - obstacle_scale) * gate)


def terrain_coordinated_leg_posture(
    env, command_name, asset_cfg, sensor_cfg, foot_cfg,
    turn_side_penalty_scale=.5, rough_penalty_scale=.2, turn_penalty_scale=.2,
    moving_deadband=.08, patch_radius=.18, lookahead=.15,
    relief_start=.06, relief_end=.25, rolling_scale=2.5,
    contact_cfg=None, support_penalty_scale=.6, support_deadband=.14,
    coordination_relief_end=.20,
    high_relief_start=.18, high_relief_end=.30,
    high_support_penalty_scale=.6, high_support_deadband=.14,
    adaptive_turn_scale=.5,
):
    """Local terrain-dependent posture, without prescribing a turn gait.

    asset_cfg joints and foot_cfg bodies MUST be ordered by the same legs.
    Stops and pure lateral commands retain the previous recipe. Near pure yaw,
    replace the old globally weakened posture with local per-leg regularization.
    The reference-inspired deadband leaves small translating-leg adjustments free.
    """
    baseline = turning_leg_posture(
        env, command_name, asset_cfg, sensor_cfg,
        turn_side_penalty_scale, rough_penalty_scale, turn_penalty_scale,
    )
    command, _, lower, upper, known = _terrain(
        env, command_name, foot_cfg, sensor_cfg, patch_radius, lookahead)
    scale = rolling_posture_scale(command, upper - lower, known, relief_start,
                                  relief_end, rough_penalty_scale, rolling_scale)
    data = env.scene[asset_cfg.name].data
    deadband = moving_deadband
    if contact_cfg is not None:
        contact = env.scene.sensors[contact_cfg.name].data.current_contact_time[:, contact_cfg.body_ids] > 0.
        gate = step_coordination_gate(command, lower, upper, known,
                                      data.projected_gravity_b[:, 2], relief_start, coordination_relief_end)
        scale, deadband = support_posture_freedom(
            scale, gate, contact, moving_deadband, support_deadband, rolling_scale, support_penalty_scale)
        if not 0. < high_support_penalty_scale <= support_penalty_scale or high_support_deadband < support_deadband:
            raise ValueError('High obstacle bounds must relax, not invert, support shaping')
        high_gate = high_obstacle_support_gate(command, lower, upper, known,
            data.projected_gravity_b[:, 2], contact, high_relief_start, high_relief_end)
        blend = high_gate[:, None] * contact
        ceiling = support_penalty_scale + blend * (high_support_penalty_scale - support_penalty_scale)
        # Only cap when active, preserving legacy bounds off high obstacles.
        scale = torch.where(blend > 0., torch.minimum(scale, ceiling), scale)
        deadband = deadband + blend * (high_support_deadband - deadband)
    deviation = (data.joint_pos[:, asset_cfg.joint_ids]
                 - data.default_joint_pos[:, asset_cfg.joint_ids]).abs()
    penalty = ((deviation - deadband).clamp_min(0.) * scale).norm(dim=-1)
    translating = command[:, :2].norm(dim=-1) > .1
    pure_side = (command[:, 1].abs() > .1) & (command[:, [0, 2]].norm(dim=-1) < .1)
    value = torch.where(translating & ~pure_side, penalty, baseline)
    _, _, turn_low, turn_high, turn_known = _terrain(
        env, command_name, foot_cfg, sensor_cfg, patch_radius, lookahead, include_yaw=True)
    rough = terrain_blend(turn_high - turn_low, relief_start, relief_end)
    turn_scale = adaptive_turn_scale * (1. - (1. - rough_penalty_scale) * rough)
    turn_scale = torch.where(turn_known, turn_scale, adaptive_turn_scale * rough_penalty_scale)
    turn_cost = (deviation * turn_scale).norm(dim=-1)
    # Smooth handover at turn/translation boundaries; don't add a second cost.
    turn_blend = torch.exp(-command[:, :2].square().sum(-1) / .1**2)
    turn_blend *= 1. - torch.exp(-command[:, 2].square() / .1**2)
    return value + turn_blend * (turn_cost - value)


def flat_rolling_leg_motion(env, command_name, asset_cfg, foot_cfg, terrain_sensor_cfg,
                            patch_radius=.18, lookahead=.15, relief_start=.03, relief_end=.20):
    """Reference run_still-style gating, applied to unnecessary LEG velocity.

    Joint order must be hip/thigh/calf for each foot in foot_cfg order. Wheels
    are excluded. Sideways motion, yaw and real local obstacles smoothly relax
    this cost; standing retains its existing quiet_joint_velocity term.
    """
    command, _, lower, upper, known = _terrain(
        env, command_name, foot_cfg, terrain_sensor_cfg, patch_radius, lookahead, include_yaw=True)
    flat = (1. - terrain_blend(upper - lower, relief_start, relief_end)) * known
    speed = command[:, :2].norm(dim=-1)
    move = speed.clamp(max=3.) * (1. - torch.exp(-5. * speed))
    move *= torch.exp(-5. * command[:, 1].abs() - 2. * command[:, 2].abs())
    data = env.scene[asset_cfg.name].data
    velocity = data.joint_vel[:, asset_cfg.joint_ids].reshape(env.num_envs, -1, 3)
    per_leg = velocity.square().mean(dim=-1)
    return (per_leg * flat).mean(dim=-1) * move * (-data.projected_gravity_b[:, 2]).clamp(0., 1.)


def insufficient_wheel_support(env, command_name, foot_cfg, sensor_cfg, terrain_sensor_cfg,
                               patch_radius=.18, lookahead=.15, air_time_grace=.04):
    """Soft cost for <2 supports, not a phase/duty-cycle or four-wheel mandate.

    Brief contact dropouts are tolerated. Keep half the cost on rough/unknown
    ground; no reward can be obtained by lifting all four wheels together.
    """
    command, _, lower, upper, known = _terrain(
        env, command_name, foot_cfg, terrain_sensor_cfg, patch_radius, lookahead, include_yaw=True)
    data = env.scene.sensors[sensor_cfg.name].data
    air = data.current_air_time[:, sensor_cfg.body_ids]
    support = (data.current_contact_time[:, sensor_cfg.body_ids] > 0.) | (air <= air_time_grace)
    flat = ((1. - terrain_blend(upper - lower)) * known).mean(-1)
    deficit = (2. - support.sum(-1)).clamp_min(0.)
    upright = (-env.scene[foot_cfg.name].data.projected_gravity_b[:, 2]).clamp(0., 1.)
    return deficit.square() * (.5 + .5 * flat) * motion_weight(command) * upright


def terrain_coordinated_joint_mirror(
    env, asset_cfg, mirror_joints, command_name, foot_cfg, terrain_sensor_cfg,
    contact_cfg, obstacle_scale=.25, patch_radius=.18, lookahead=.15,
    relief_start=.06, relief_end=.20,
    high_obstacle_scale=.25, high_relief_start=.18, high_relief_end=.30,
):
    """Keep reference-style weak symmetry at steps, not a prescribed crouch."""
    if not 0. <= obstacle_scale <= 1.:
        raise ValueError("obstacle_scale must be within [0,1]")
    value = baseline_joint_mirror(env, asset_cfg, mirror_joints)
    command, _, lower, upper, known = _terrain(
        env, command_name, foot_cfg, terrain_sensor_cfg, patch_radius, lookahead)
    gate = step_coordination_gate(command, lower, upper, known,
                                  env.scene[asset_cfg.name].data.projected_gravity_b[:, 2],
                                  relief_start, relief_end)
    contact = env.scene.sensors[contact_cfg.name].data.current_contact_time[:, contact_cfg.body_ids] > 0.
    gate = gate * (contact.sum(-1) >= 2)
    if not 0. <= high_obstacle_scale <= obstacle_scale:
        raise ValueError('High obstacle symmetry scale must be between 0 and obstacle_scale')
    high_gate = high_obstacle_support_gate(command, lower, upper, known,
        env.scene[asset_cfg.name].data.projected_gravity_b[:, 2], contact,
        high_relief_start, high_relief_end)
    # Interpolate between the existing result and the weaker high-obstacle one.
    original_scale = 1. - (1. - obstacle_scale) * gate
    return value * (original_scale + high_gate * (high_obstacle_scale - original_scale))


def excess_swing_cost(height, takeoff_height, terrain_top, airborne, known,
                      wheel_radius=.096, clearance_margin=.06, excess_scale=.1,
                      max_excess=.2):
    """One-sided cost: no target lift and no penalty for natural step-down.

    A wheel may clear the higher of the takeoff surface and the nearby obstacle,
    plus a safety margin. Keep the takeoff reference when the landing is lower.
    """
    ceiling = torch.maximum(takeoff_height, terrain_top + wheel_radius) + clearance_margin
    excess = (height - ceiling).clamp(0., max_excess)
    return torch.where(airborne & known, (excess / excess_scale).square(), torch.zeros_like(excess))


class ExcessSwingClearance(ManagerTermBase):
    """Terrain-adaptive excess-clearance COST, including in-place turns.

    No positive lift reward or minimum clearance. The allowance follows local
    terrain/takeoff height, with a small smoothly varying margin, not a fixed
    desired foot height. It never clips actions or changes the deployed ABI.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.takeoff_height = None
        self.grounded_once = None
        self.reset_pending = torch.ones(env.num_envs, device=env.device, dtype=torch.bool)
        p = cfg.params
        for name in ("patch_radius", "wheel_radius", "clearance_margin", "excess_scale", "max_excess"):
            if p[name] <= 0.:
                raise ValueError(f"{name} must be positive")
        if p["lookahead"] < 0. or p["air_time_grace"] < 0.:
            raise ValueError("lookahead and air_time_grace must be non-negative")
        if p.get("rough_clearance_margin", .06) < p["clearance_margin"]:
            raise ValueError("Rough clearance margin must be >= flat clearance margin")
        terrain_blend(torch.zeros(1), p.get("relief_start", .03), p.get("relief_end", .20))

    def reset(self, env_ids=None):
        self.reset_pending[slice(None) if env_ids is None else env_ids] = True

    def __call__(self, env, command_name, foot_cfg, sensor_cfg, terrain_sensor_cfg,
                 patch_radius=.18, lookahead=.15, wheel_radius=.096,
                 clearance_margin=.06, excess_scale=.1, max_excess=.2, air_time_grace=.04,
                 rough_clearance_margin=.06, relief_start=.03, relief_end=.20):
        command, feet, lower, upper, known = _terrain(
            env, command_name, foot_cfg, terrain_sensor_cfg, patch_radius, lookahead, include_yaw=True)
        sensor = env.scene.sensors[sensor_cfg.name]
        contact = sensor.data.current_contact_time[:, sensor_cfg.body_ids] > 0.
        air_time = sensor.data.current_air_time[:, sensor_cfg.body_ids]
        height = feet[:, :, 2]
        if self.takeoff_height is None:
            self.takeoff_height = height.clone()
            self.grounded_once = torch.zeros_like(contact)
        reset = self.reset_pending[:, None]
        self.grounded_once = (self.grounded_once & ~reset) | contact
        self.takeoff_height = torch.where(contact | reset, height, self.takeoff_height)
        margin = clearance_margin + (rough_clearance_margin - clearance_margin) * terrain_blend(
            upper - lower, relief_start, relief_end)
        cost = excess_swing_cost(
            height, self.takeoff_height, upper,
            ~contact & self.grounded_once & (air_time > air_time_grace) & ~reset, known,
            wheel_radius, margin, excess_scale, max_excess,
        ).sum(dim=-1)
        upright = env.scene[foot_cfg.name].data.projected_gravity_b[:, 2] < -.7
        active = motion_weight(command) * upright
        self.reset_pending.zero_()
        return active * cost

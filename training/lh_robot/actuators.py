"""Motor-strength perturbation before saturation; deployment setpoints unchanged."""
import torch
from isaaclab.actuators import DelayedPDActuator


class StrengthRandomizedPDActuator(DelayedPDActuator):
    def __init__(self, cfg, *args, **kwargs):
        super().__init__(cfg, *args, **kwargs)
        self.motor_strength = torch.ones_like(self.stiffness)

    def _clip_effort(self, effort):
        # Same reference law: strength * (Kp * error_q + Kd * error_dq),
        # THEN clamp to the unchanged physical effort limits. Scaling already
        # clipped torque would produce the wrong saturation behavior.
        self.computed_effort = effort * self.motor_strength
        return super()._clip_effort(self.computed_effort)


def randomize_motor_strength(env, env_ids, strength_range=(0.9, 1.1)):
    low, high = strength_range
    if not 0. < low <= high:
        raise ValueError(f"Invalid motor strength range: {strength_range}")
    ids = slice(None) if env_ids is None else env_ids
    for actuator in env.scene["robot"].actuators.values():
        if not isinstance(actuator, StrengthRandomizedPDActuator):
            raise TypeError("HY_1021 requires strength-aware actuators for every joint")
        # Write the sampled tensor back explicitly: indexed tensors can be copies.
        sampled = torch.empty_like(actuator.motor_strength[ids]).uniform_(low, high)
        actuator.motor_strength[ids] = sampled

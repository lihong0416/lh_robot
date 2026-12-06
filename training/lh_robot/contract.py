"""HY_1021 observation/action ABI, current-inclusive history and gains."""
import torch

JOINT_NAMES = [
    "LF_hip_joint", "LF_thigh_joint", "LF_calf_joint", "LF_foot_joint",
    "RF_hip_joint", "RF_thigh_joint", "RF_calf_joint", "RF_foot",
    "LH_hip_joint", "LH_thigh_joint", "LH_calf_joint", "LH_foot_joint",
    "RH_hip_joint", "RH_thigh_joint", "RH_calf_joint", "RH_foot_joint",
]
FOOT_NAMES = ["LF_foot", "RF_foot", "LH_foot", "RH_foot"]
WHEELS = [3, 7, 11, 15]
HIPS = [0, 4, 8, 12]
LEGS = [i for i in range(16) if i not in WHEELS]
DEFAULT_Q = [0., .8, -1.6, 0., 0., .8, -1.6, 0.,
             0., -.8, 1.6, 0., 0., -.8, 1.6, 0.]
OBS_DIM = 57
HISTORY_LEN = 10
ACTOR_DIM = OBS_DIM * (HISTORY_LEN + 1)
CRITIC_DIM = 306
LEG_ACTION_SCALE = .25
HIP_ACTION_SCALE = .125
WHEEL_ACTION_SCALE = 10.
LEG_KP, LEG_KD = 100., 5.
WHEEL_KP, WHEEL_KD = 0., .125
LIN_X_RANGE = (-1., 1.)
LIN_Y_RANGE = (-.5, .5)
YAW_RANGE = (-1., 1.)
# Same tensor shapes as the earlier 20261020 version, DIFFERENT action/pose
# semantics. Do not silently resume weights trained under the earlier ABI.
LEGACY_KD2P5_CONTRACT_VERSION = 2026102202
LEGACY_WHEELKD1P25_CONTRACT_VERSION = 2026102601
CONTRACT_VERSION = 2026103001


def pack_observation(angular_velocity, gravity, command, joint_position,
                     default_position, joint_velocity, previous_action):
    """All joint tensors must already be in JOINT_NAMES order; no clipping."""
    error = joint_position - default_position
    error[:, WHEELS] = 0.
    return torch.cat((
        angular_velocity * .25, gravity,
        command * command.new_tensor([2., 2., .25]),
        error, joint_velocity * .05, previous_action,
    ), dim=-1)




def action_targets(actions, default_position):
    """Motor setpoints; PD is applied by the actuator, not a second controller."""
    position = default_position + LEG_ACTION_SCALE * actions
    position[:, HIPS] = default_position[..., HIPS] + HIP_ACTION_SCALE * actions[:, HIPS]
    position[:, WHEELS] = default_position[..., WHEELS]
    velocity = torch.zeros_like(actions)
    velocity[:, WHEELS] = WHEEL_ACTION_SCALE * actions[:, WHEELS]
    return position, velocity


class ObservationHistory:
    """Current-inclusive FIFO, first-frame repeat, idempotent within each step."""

    def __init__(self, num_envs, device):
        self.buffer = torch.zeros(num_envs, HISTORY_LEN, OBS_DIM, device=device)
        self.last_step = torch.full((num_envs,), -1, device=device, dtype=torch.long)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.buffer[ids] = 0.
        self.last_step[ids] = -1

    def update(self, current, step):
        advance = self.last_step != step
        first = self.last_step < 0
        shifted = torch.cat((self.buffer[:, 1:], current[:, None]), dim=1)
        candidate = torch.where(first[:, None, None], current[:, None], shifted)
        self.buffer.copy_(torch.where(advance[:, None, None], candidate, self.buffer))
        self.last_step.fill_(step)
        # Concat prevents future steps from mutating stored rollout observations.
        return torch.cat((self.buffer[:, -1], self.buffer.flatten(1)), dim=-1)




def add_proprioceptive_noise(observation):
    """Training only: reference gyro noise AFTER the 0.25 observation scale.

    Gyro channels receive uniform +/-0.2 (raw-rate equivalent +/-0.8 rad/s).
    All other amplitudes retain the existing HY_1021 values; wheel positions,
    commands and previous actions remain uncorrupted. Never used at deployment.
    """
    amplitude = observation.new_tensor(
        [.2] * 3 + [.05] * 3 + [0.] * 3
        + [.01, .01, .01, 0.] * 4 + [.075] * 16 + [0.] * 16
    )
    return observation + (2. * torch.rand_like(observation) - 1.) * amplitude


def deployment_manifest():
    manifest = {
        "contract_version": CONTRACT_VERSION,
        "task": "HY_1021_np3o_mlp",
        "inputs": {"obs": ["batch", 57], "history": ["batch", 10, 57]},
        "output": {"actions": ["batch", 16]},
        "joint_names": JOINT_NAMES, "default_q": DEFAULT_Q,
        "history": {"order": "oldest_to_newest", "includes_current": True,
                    "startup": "repeat_first_observation", "reset": "clear_history_and_previous_action"},
        "observation_layout": {
            "0:3": "body_angular_velocity * 0.25", "3:6": "body_projected_gravity",
            "6:9": "body_command[vx,vy,yaw] * [2,2,0.25]",
            "9:25": "joint_position - default_q; wheel channels zero",
            "25:41": "joint_velocity * 0.05", "41:57": "previous_raw_policy_action",
        },
        "leg_action_scale": LEG_ACTION_SCALE, "hip_action_scale": HIP_ACTION_SCALE,
        "wheel_action_scale": WHEEL_ACTION_SCALE,
        "action_scale": [HIP_ACTION_SCALE, LEG_ACTION_SCALE, LEG_ACTION_SCALE, WHEEL_ACTION_SCALE] * 4,
        "leg_kp_kd": [LEG_KP, LEG_KD], "wheel_kp_kd": [WHEEL_KP, WHEEL_KD],
        "normalization": None, "observation_clip": None, "action_clip": None,
        "policy_hz": 50, "physics_hz": 200,
        "training_yaw_range_rad_s": list(YAW_RANGE),
        "command_ranges": {"lin_vel_x": list(LIN_X_RANGE), "lin_vel_y": list(LIN_Y_RANGE),
                           "ang_vel_z": list(YAW_RANGE)},
        "deployment_changes_required": [
            "Match leg KP/KD=100/5 and wheel KP/KD=0/0.125",
        ],
        "model_installation": {
            "source": "policy.onnx",
            "destination": "/home/orangepi/Desktop/DM_DeviceSDK/model.onnx",
            "startup": "restart the controller with actuation disabled; use its existing warmup/reset",
        },
    }
    manifest.update({
        "task": "HY_1021_np3o_mlp", "contract_version": CONTRACT_VERSION,
        "leg_kp_kd": [LEG_KP, LEG_KD],
        "wheel_kp_kd": [WHEEL_KP, WHEEL_KD],
        "deployment_changes_required": [
            "Match wheel KD=0.125 in Main and Motor fallback before deploying this branch; this training change does not modify the robot",
        ],
        "validation_required": "Use leg KP/KD=100/5 and wheel KP/KD=0/0.125 in sim2sim, then staged robot checks; old wheel-KD=1.25 profiles are not equivalent",
        "normalization": "empirical mean/std and BatchNorm frozen INSIDE exported actor; do not normalize twice",
        "actor": {"encoder_frames": 5, "latent": 16, "estimated_velocity": 3,
                  "hidden_dims": [512, 256, 128]},
        "critic_dim_training_only": CRITIC_DIM,
        "critic_layout_training_only": {
            "0:3": "current body linear velocity (m/s)", "3:60": "clean deployment current",
            "60:64": "wheel contacts", "64:251": "height scan",
            "251:252": "actual leg command delay (physics steps)",
            "252:256": "added base mass (kg), base COM offset (m)",
            "256:258": "actual shape-mean dynamic friction, restitution",
            "258:274": "motor strength factors", "274:290": "effective Kp factors",
            "290:306": "effective Kd factors",
        },
        "history_adapter": "input already includes current; encode history[-5:] without appending current again",
        "training": "Student closed-loop NP3O with velocity/Barlow auxiliaries; frozen inference normalization statistics; teacher never exported",
    })
    return manifest

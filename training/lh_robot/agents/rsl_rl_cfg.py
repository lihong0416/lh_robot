"""HY_1021 network, NP3O and rollout configuration."""
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg, RslRlOnPolicyRunnerCfg


@configclass
class ConstrainedAlgorithmCfg(RslRlPpoAlgorithmCfg):
    # Same eval()-namespace registration as the custom policy above.
    class_name: str = "NP3OHY1021"
    cost_value_loss_coef: float = 1.0
    cost_viol_loss_coef: float = 1.0
    num_costs: int = 3
    cost_d_values: list[float] = [0.0, 0.0, 0.0]
    dual_lr: float = 0.01
    imitation_coef: float = 1.0
    velocity_coef: float = 1.0
    barlow_coef: float = 0.005
    # Bound the working batches used by the auxiliary objectives.
    # This does not change PPO's num_mini_batches or optimizer-step count.
    auxiliary_mini_batch_size: int = 2048


@configclass
class HY1021PolicyCfg(RslRlPpoActorCriticCfg):
    class_name: str = "ActorCriticHY1021"
    num_costs: int = 3
    teacher_act: bool = False
    imi_flag: bool = False
    teacher_hidden_dims: list[int] = [512, 512, 256]
    # Explicit weight transfer only: old 306-D wheel KD=1.25 -> wheel KD=0.125.
    # Also accepts the older leg-KD=2.5 contract (current leg KD remains 5).
    # Resets optimizer/dual/iteration; normal matching-version resume is unchanged.
    allow_gain_transfer: bool = False


@configclass
class HY1021AlgorithmCfg(ConstrainedAlgorithmCfg):
    class_name: str = "NP3OHY1021"
    cost_policy_clip: bool = True
    kl_stop_multiplier: float = 4.0  # stop remaining updates above KL=0.04
    max_log_ratio: float = 8.0  # tail guard BEFORE exp; ratio > ~2981
    update_diagnostics: bool = True


@configclass
class HY1021RoughRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 100
    max_iterations = 20000
    save_interval = 100
    empirical_normalization = False
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
    experiment_name = "hy_1021_np3o_mlp"
    clip_actions = None  # C++ uses raw actions for setpoints AND previous action
    policy = HY1021PolicyCfg(
        init_noise_std=1., noise_std_type="scalar", activation="elu",
        actor_hidden_dims=[512, 256, 128], critic_hidden_dims=[512, 512, 256],
        actor_obs_normalization=True, critic_obs_normalization=False,
    )
    algorithm = HY1021AlgorithmCfg(
        value_loss_coef=1., cost_value_loss_coef=1., cost_viol_loss_coef=1.,
        use_clipped_value_loss=True, clip_param=.2, entropy_coef=.01,
        # Conservative weight-transfer stage: no automatic LR growth. The
        # existing KL guard can still lower this LR if an update is too large.
        num_learning_epochs=5, num_mini_batches=4, learning_rate=.0001,
        schedule="fixed", gamma=.99, lam=.95, desired_kl=.01, max_grad_norm=1.,
        imitation_coef=0., velocity_coef=1., barlow_coef=.005,
    )


@configclass
class HY1021FlatRunnerCfg(HY1021RoughRunnerCfg):
    def __post_init__(self):
        super().__post_init__()
        self.max_iterations = 5000

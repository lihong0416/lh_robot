"""HY_NP3O update with task-local cost clipping and trust-region diagnostics.

The reward objective, adaptive dual update, auxiliaries and checkpoint ABI stay
unchanged. Guards reject a minibatch BEFORE backward/step; they are not a rollback
of preceding optimizer steps. No observations or motor commands are clipped here.
"""
import math

import torch
from .np3o_base import NP3O as BaseNP3O


def finite(name, value):
    if not torch.isfinite(value).all():
        raise FloatingPointError(f"HY_1021 non-finite {name}; stop before corrupting the policy")


class NP3OHY1021(BaseNP3O):
    def __init__(self, policy, cost_policy_clip=True, kl_stop_multiplier=4.0,
                 max_log_ratio=8.0, update_diagnostics=True, imitation_coef=None, **kwargs):
        if imitation_coef is None:
            imitation_coef = 1. if policy.imi_flag else 0.
        if imitation_coef != 0. and not policy.imi_flag:
            raise ValueError("Nonzero imitation_coef requires policy.imi_flag=true")
        super().__init__(policy, imitation_coef=imitation_coef, **kwargs)
        for name, value in (("kl_stop_multiplier", kl_stop_multiplier), ("max_log_ratio", max_log_ratio)):
            if value is not None and (not math.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be positive and finite, or None")
        self.cost_policy_clip = cost_policy_clip
        self.kl_stop_multiplier = kl_stop_multiplier
        self.max_log_ratio = max_log_ratio
        self.update_diagnostics = update_diagnostics
        self._diagnostics = {}
        self._attempts = 0
        self._cost_batches = 0
        # Runner checkpoints policy buffers, not arbitrary algorithm fields.
        self.dual = policy._np3o_dual
        self.optimizer.register_step_pre_hook(self._check_gradients)

    def _check_gradients(self, optimizer, args, kwargs):
        for name, param in self.policy.named_parameters():
            if param.grad is not None:
                finite(f"gradient/{name}", param.grad)

    def _validate_std(self):
        finite("policy std", self.policy.std)
        if (self.policy.std <= 0.).any():
            raise FloatingPointError("HY_1021 non-positive policy std")

    def act(self, obs):
        for key in ("policy", "critic"):
            finite(f"observation/{key}", obs[key])
        self._validate_std()
        return super().act(obs)

    def process_env_step(self, obs, rewards, dones, extras):
        finite("rewards", rewards)
        finite("physical costs", extras["np3o_costs"])
        super().process_env_step(obs, rewards, dones, extras)

    def compute_returns(self, obs):
        super().compute_returns(obs)
        finite("reward returns", self.storage.returns)
        finite("cost returns", self.cost_returns)
        finite("cost advantages", self.cost_advantages)

    @torch.no_grad()
    def _accept_minibatch(self, log_ratio, mu, sigma, old_mu, old_sigma, kl):
        if kl is None:
            kl = (torch.log(sigma / old_sigma + 1.e-5)
                  + (old_sigma.square() + (old_mu - mu).square()) / (2. * sigma.square())
                  - .5).sum(-1).mean()
            if self.is_multi_gpu:
                torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                kl /= self.gpu_world_size
        # Every rank must take the same stop/error branch before gradient collectives.
        stats = torch.stack((log_ratio.max(), log_ratio.abs().max(),
                             (~torch.isfinite(log_ratio).all() | ~torch.isfinite(kl)).float()))
        if self.is_multi_gpu:
            torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.MAX)
        if stats[2].item():
            raise FloatingPointError("HY_1021 non-finite policy ratio/KL before backward")
        kl_value, log_max, log_abs_max = float(kl), float(stats[0]), float(stats[1])
        kl_stop = (self.kl_stop_multiplier is not None and self.desired_kl is not None
                   and kl_value > self.kl_stop_multiplier * self.desired_kl)
        ratio_stop = self.max_log_ratio is not None and log_max > self.max_log_ratio
        self._attempts += 1
        if self.update_diagnostics:
            d = self._diagnostics
            d["kl_sum"] = d.get("kl_sum", 0.) + kl_value
            d["kl_max"] = max(d.get("kl_max", 0.), kl_value)
            d["log_ratio_max"] = max(d.get("log_ratio_max", -math.inf), log_max)
            d["abs_log_ratio_max"] = max(d.get("abs_log_ratio_max", 0.), log_abs_max)
            d["early_stop_kl"] = float(kl_stop)
            d["early_stop_ratio"] = float(ratio_stop)
        if kl_stop or ratio_stop:
            # Start the next rollout with a smaller step, including fixed schedules.
            self.learning_rate = max(1.e-5, self.learning_rate / 1.5)
            for group in self.optimizer.param_groups:
                group["lr"] = self.learning_rate
            self.optimizer.zero_grad(set_to_none=True)
            if getattr(self, "gpu_global_rank", 0) == 0:
                print(f"[HY_1021 NP3O] early stop before minibatch update: "
                      f"KL={kl_value:.5g}, max_log_ratio={log_max:.5g}, lr={self.learning_rate:.5g}")
            return False
        return True

    def _cost_surrogate_each(self, ratio, advantages):
        raw = ratio.unsqueeze(-1) * advantages
        if self.cost_policy_clip:
            clipped = ratio.clamp(1. - self.clip_param, 1. + self.clip_param).unsqueeze(-1) * advantages
            # Cost is MINIMIZED: use max, not the reward-maximization min.
            result = torch.maximum(raw, clipped).mean(0)
        else:
            result = raw.mean(0)
        if self.update_diagnostics:
            with torch.no_grad():
                d = self._diagnostics
                fraction = (((advantages < 0) & (ratio[:, None] > 1. + self.clip_param))
                            | ((advantages > 0) & (ratio[:, None] < 1. - self.clip_param))).float().mean()
                d["cost_clip_fraction_sum"] = d.get("cost_clip_fraction_sum", 0.) + float(fraction)
                d["accepted_ratio_max"] = max(d.get("accepted_ratio_max", 0.), float(ratio.max()))
                d["raw_cost_surrogate_sum"] = d.get("raw_cost_surrogate_sum", 0.) + float(
                    (self.dual.relu() * raw.mean(0)).sum())
                self._cost_batches += 1
        return result

    def _clip_gradients(self):
        # Fail before step even if finite elementwise gradients overflow their norm.
        norm = torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm,
                                             error_if_nonfinite=True)
        if self.update_diagnostics:
            d = self._diagnostics
            d["grad_norm_max"] = max(d.get("grad_norm_max", 0.), float(norm))
        return norm

    def update(self):
        # Runner restores optimizer LR. Start adaptive scheduling from it.
        self.learning_rate = float(self.optimizer.param_groups[0]["lr"])
        self._validate_std()
        self._diagnostics = {}
        self._attempts = self._cost_batches = 0
        if self.update_diagnostics:
            with torch.no_grad():
                raw_advantages = self.cost_returns - self.cost_values
                for i in range(self.num_costs):
                    self._diagnostics[f"cost_{i}_mean"] = float(self.costs[..., i].mean())
                    self._diagnostics[f"cost_{i}_max"] = float(self.costs[..., i].max())
                    self._diagnostics[f"cost_{i}_adv_std"] = float(raw_advantages[..., i].std(unbiased=False))
        result = super().update()
        self._validate_std()
        if self.update_diagnostics:
            d = self._diagnostics
            d["kl_mean"] = d.pop("kl_sum", 0.) / max(self._attempts, 1)
            d["cost_clip_fraction"] = d.pop("cost_clip_fraction_sum", 0.) / max(self._cost_batches, 1)
            d["raw_cost_surrogate"] = d.pop("raw_cost_surrogate_sum", 0.) / max(self._cost_batches, 1)
            d["optimizer_steps"] = float(self._last_num_updates)
            d["early_stop"] = float(self._last_num_updates < self.num_learning_epochs * self.num_mini_batches)
            d["student_rollout"] = float(not self.policy.teacher_act)
            result.update({f"np3o/{key}": value for key, value in d.items()})
        return result

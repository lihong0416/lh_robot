"""Constrained PPO rollout, cost GAE and auxiliary training objectives."""
import torch
import torch.nn as nn
from rsl_rl.algorithms import PPO as _BasePPO


class NP3O(_BasePPO):
    """NP3O extension for the RSL-RL 3.1.x TensorDict runner API.

    The installed runner constructs algorithms first as::

        alg = NP3O(policy, device=..., **algorithm_cfg)

    and only afterwards calls::

        alg.init_storage("rl", num_envs, num_steps, obs, [num_actions])

    Therefore storage-dependent NP3O buffers are allocated in :meth:`init_storage`,
    not in ``__init__``.
    """

    def __init__(
        self,
        policy,
        cost_value_loss_coef=1.0,
        cost_viol_loss_coef=1.0,
        num_costs=3,
        cost_d_values=(0.0, 0.0, 0.0),
        dual_lr=0.01,
        imitation_coef=1.0,
        velocity_coef=1.0,
        barlow_coef=0.005,
        auxiliary_mini_batch_size=2048,
        device="cpu",
        multi_gpu_cfg=None,
        **kwargs,
    ):
        # RSL-RL releases around 3.1.x and IsaacLab wrappers can expose a few
        # config keys that are not accepted by the exact installed PPO class.
        # Forward only parameters actually supported by that PPO.__init__.
        import inspect

        base_sig = inspect.signature(_BasePPO.__init__)
        accepted = set(base_sig.parameters) - {"self", "policy", "actor_critic"}
        base_kwargs = {k: v for k, v in kwargs.items() if k in accepted}
        ignored = sorted(k for k in kwargs if k not in accepted)
        if ignored:
            print(f"[HY NP3O] ignored base-PPO compatibility arguments: {ignored}")

        if "device" in accepted:
            base_kwargs["device"] = device
        if "multi_gpu_cfg" in accepted:
            base_kwargs["multi_gpu_cfg"] = multi_gpu_cfg

        # v3.1.x PPO uses the name `policy`; older-compatible variants may use
        # a positional actor-critic argument. Passing it positionally works for both.
        super().__init__(policy, **base_kwargs)

        self.num_costs = int(num_costs)
        self.cost_value_loss_coef = float(cost_value_loss_coef)
        self.cost_viol_loss_coef = float(cost_viol_loss_coef)
        self.cost_d_values = torch.tensor(cost_d_values, device=self.device, dtype=torch.float32)
        if self.cost_d_values.numel() != self.num_costs:
            raise ValueError(
                f"cost_d_values has {self.cost_d_values.numel()} entries but num_costs={self.num_costs}"
            )
        self.dual_lr = float(dual_lr)
        self.imitation_coef = float(imitation_coef)
        self.velocity_coef = float(velocity_coef)
        self.barlow_coef = float(barlow_coef)
        self.auxiliary_mini_batch_size = int(auxiliary_mini_batch_size)
        if self.auxiliary_mini_batch_size <= 0:
            raise ValueError(
                "auxiliary_mini_batch_size must be positive, got "
                f"{self.auxiliary_mini_batch_size}"
            )
        self.dual = torch.zeros(self.num_costs, device=self.device)
        self._pending_cost_values = None

        # Allocated only after OnPolicyRunner calls init_storage().
        self.costs = None
        self.cost_values = None
        self.cost_returns = None
        self.cost_advantages = None

        print(
            f"[HY NP3O] algorithm constructed (storage pending): costs={self.num_costs}, device={self.device}"
        )

    def init_storage(self, *args, **kwargs):
        """Let the installed PPO create its native TensorDict RolloutStorage, then
        allocate NP3O cost buffers with exactly the same time/env dimensions."""
        super().init_storage(*args, **kwargs)
        if self.storage is None:
            raise RuntimeError("RSL-RL PPO.init_storage() returned without creating storage")

        t = int(self.storage.num_transitions_per_env)
        n = int(self.storage.num_envs)
        self.costs = torch.zeros(t, n, self.num_costs, device=self.device)
        self.cost_values = torch.zeros_like(self.costs)
        self.cost_returns = torch.zeros_like(self.costs)
        self.cost_advantages = torch.zeros_like(self.costs)
        self._pending_cost_values = None

        print(
            f"[HY NP3O] storage initialized: steps={t}, envs={n}, costs={self.num_costs}, device={self.device}"
        )

    def _require_cost_storage(self):
        if self.storage is None or self.costs is None:
            raise RuntimeError("NP3O storage is not initialized. OnPolicyRunner must call init_storage() first.")

    def act(self, obs):
        self._require_cost_storage()
        # Match RSL-RL 3.1.x PPO TensorDict transition semantics.
        self.transition.actions = self.policy.act(obs).detach()
        self.transition.values = self.policy.evaluate(obs).detach()
        self._pending_cost_values = self.policy.evaluate_cost(obs).detach()
        self.transition.actions_log_prob = self.policy.get_actions_log_prob(self.transition.actions).detach()
        self.transition.action_mean = self.policy.action_mean.detach()
        self.transition.action_sigma = self.policy.action_std.detach()
        self.transition.observations = obs
        return self.transition.actions

    def process_env_step(self, obs, rewards, dones, extras):
        self._require_cost_storage()
        # Cost belongs to the action sampled before this env step, so write it at
        # the current storage index before PPO.add_transitions increments storage.step.
        step = int(self.storage.step)
        costs = extras.get("np3o_costs")
        if costs is None:
            raise RuntimeError(
                "HY NP3O environment did not provide extras['np3o_costs']. "
                "Make sure the task registration uses HYNP3OManagerBasedRLEnv."
            )
        if self._pending_cost_values is None:
            raise RuntimeError("NP3O pending cost values are missing; act() must run before process_env_step().")
        if costs.shape[-1] != self.num_costs:
            raise RuntimeError(
                f"Expected {self.num_costs} NP3O costs, got shape {tuple(costs.shape)}"
            )
        self.costs[step].copy_(costs.to(self.device))
        self.cost_values[step].copy_(self._pending_cost_values)
        super().process_env_step(obs, rewards, dones, extras)
        self._pending_cost_values = None

    def compute_returns(self, obs):
        self._require_cost_storage()
        super().compute_returns(obs)
        next_cost_values = self.policy.evaluate_cost(obs).detach()
        advantage = torch.zeros_like(next_cost_values)
        for step in reversed(range(self.storage.num_transitions_per_env)):
            next_values = (
                next_cost_values
                if step == self.storage.num_transitions_per_env - 1
                else self.cost_values[step + 1]
            )
            next_is_not_terminal = 1.0 - self.storage.dones[step].float()
            delta = self.costs[step] + next_is_not_terminal * self.gamma * next_values - self.cost_values[step]
            advantage = delta + next_is_not_terminal * self.gamma * self.lam * advantage
            self.cost_returns[step] = advantage + self.cost_values[step]

        self.cost_advantages.copy_(self.cost_returns - self.cost_values)
        mean = self.cost_advantages.mean(dim=(0, 1), keepdim=True)
        std = self.cost_advantages.std(dim=(0, 1), keepdim=True) + 1.0e-8
        self.cost_advantages.sub_(mean).div_(std)

    def _accept_minibatch(self, log_ratio, mu, sigma, old_mu, old_sigma, kl):
        """Optional task-local trust-region guard; legacy tasks keep all updates."""
        return True

    def _cost_surrogate_each(self, ratio, advantages):
        """Legacy objective. Tasks may opt into a clipped cost objective."""
        return (ratio.unsqueeze(-1) * advantages).mean(dim=0)

    def _clip_gradients(self):
        return nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)

    def update(self):
        self._require_cost_storage()
        # Feed-forward from RSL-RL's perspective: the 10-frame temporal context is
        # already explicitly present in each TensorDict policy observation.
        obs = self.storage.observations.flatten(0, 1)
        actions = self.storage.actions.flatten(0, 1)
        old_values = self.storage.values.flatten(0, 1)
        returns = self.storage.returns.flatten(0, 1)
        advantages = self.storage.advantages.flatten(0, 1)
        old_logp = self.storage.actions_log_prob.flatten(0, 1)
        old_mu = self.storage.mu.flatten(0, 1)
        old_sigma = self.storage.sigma.flatten(0, 1)
        cost_returns = self.cost_returns.flatten(0, 1)
        cost_advantages = self.cost_advantages.flatten(0, 1)

        batch_size = int(self.storage.num_envs * self.storage.num_transitions_per_env)
        mini_batch_size = batch_size // self.num_mini_batches
        if mini_batch_size <= 0:
            raise RuntimeError(
                f"Invalid mini batch: batch={batch_size}, num_mini_batches={self.num_mini_batches}"
            )

        sums = {
            k: 0.0
            for k in (
                "value_function",
                "surrogate",
                "cost_value",
                "cost_surrogate",
                "imitation",
                "velocity",
                "barlow",
                "entropy",
            )
        }
        n_updates = 0
        stop_update = False

        for _ in range(self.num_learning_epochs):
            # Re-shuffle every epoch. Keep only complete minibatches, consistent
            # with stock RSL-RL behavior when the batch is not evenly divisible.
            usable = mini_batch_size * self.num_mini_batches
            indices = torch.randperm(batch_size, device=self.device)[:usable]
            for i in range(self.num_mini_batches):
                idx = indices[i * mini_batch_size : (i + 1) * mini_batch_size]
                obs_batch = obs[idx]
                actions_batch = actions[idx]

                self.policy.act(obs_batch)
                log_prob = self.policy.get_actions_log_prob(actions_batch)
                mu = self.policy.action_mean
                sigma = self.policy.action_std
                entropy = self.policy.entropy.mean()

                kl = None
                if self.desired_kl is not None and self.schedule == "adaptive":
                    with torch.no_grad():
                        kl = torch.sum(
                            torch.log(sigma / old_sigma[idx] + 1.0e-5)
                            + (old_sigma[idx].pow(2) + (old_mu[idx] - mu).pow(2))
                            / (2.0 * sigma.pow(2))
                            - 0.5,
                            dim=-1,
                        ).mean()
                        if self.is_multi_gpu:
                            torch.distributed.all_reduce(kl, op=torch.distributed.ReduceOp.SUM)
                            kl /= self.gpu_world_size
                        if getattr(self, "gpu_global_rank", 0) == 0:
                            if kl > self.desired_kl * 2.0:
                                self.learning_rate = max(1.0e-5, self.learning_rate / 1.5)
                            elif kl < self.desired_kl / 2.0 and kl > 0.0:
                                self.learning_rate = min(1.0e-2, self.learning_rate * 1.5)
                        if self.is_multi_gpu:
                            lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                            torch.distributed.broadcast(lr_tensor, src=0)
                            self.learning_rate = lr_tensor.item()
                        for param_group in self.optimizer.param_groups:
                            param_group["lr"] = self.learning_rate

                log_ratio = log_prob - old_logp[idx].squeeze(-1)
                if not self._accept_minibatch(log_ratio, mu, sigma, old_mu[idx], old_sigma[idx], kl):
                    stop_update = True
                    break
                ratio = torch.exp(log_ratio)
                advantage = advantages[idx].squeeze(-1)
                surrogate = torch.max(
                    -advantage * ratio,
                    -advantage * torch.clamp(ratio, 1.0 - self.clip_param, 1.0 + self.clip_param),
                ).mean()

                value = self.policy.evaluate(obs_batch)
                if self.use_clipped_value_loss:
                    value_clipped = old_values[idx] + (value - old_values[idx]).clamp(
                        -self.clip_param, self.clip_param
                    )
                    value_loss = torch.max(
                        (value - returns[idx]).pow(2),
                        (value_clipped - returns[idx]).pow(2),
                    ).mean()
                else:
                    value_loss = (returns[idx] - value).pow(2).mean()

                cost_value = self.policy.evaluate_cost(obs_batch)
                cost_value_loss = (cost_value - cost_returns[idx]).pow(2).mean()

                # Positive cost advantage + positive dual weight reduces the
                # probability of costly actions under loss minimization.
                cost_surrogate_each = self._cost_surrogate_each(ratio, cost_advantages[idx])
                dual = torch.relu(self.dual).detach()
                cost_surrogate = torch.sum(dual * cost_surrogate_each)

                # The rollout can be very large (e.g. 100 * 2048 samples).  A
                # single auxiliary forward retains three LSTM graphs, which can
                # require several GiB even though the ordinary PPO MLP forward
                # fits comfortably.  Accumulate auxiliary gradients in bounded
                # chunks while preserving one optimizer step per PPO minibatch.
                base_loss = (
                    surrogate
                    + self.value_loss_coef * value_loss
                    + self.cost_value_loss_coef * cost_value_loss
                    + self.cost_viol_loss_coef * cost_surrogate
                    - self.entropy_coef * entropy
                )

                self.optimizer.zero_grad()
                auxiliary_sums = torch.zeros(3, device=self.device)
                auxiliary_batch_size = int(obs_batch.batch_size[0])
                # Single-frame NP3O policies can disable all auxiliary losses;
                # they need not implement a teacher/history encoder interface.
                auxiliary_enabled = any((self.imitation_coef, self.velocity_coef, self.barlow_coef))
                for start in range(0, auxiliary_batch_size if auxiliary_enabled else 0, self.auxiliary_mini_batch_size):
                    stop = min(start + self.auxiliary_mini_batch_size, auxiliary_batch_size)
                    chunk_weight = (stop - start) / auxiliary_batch_size
                    imitation, velocity, barlow = self.policy.auxiliary_losses(obs_batch[start:stop])
                    auxiliary_loss = chunk_weight * (
                        self.imitation_coef * imitation
                        + self.velocity_coef * velocity
                        + self.barlow_coef * barlow
                    )
                    auxiliary_loss.backward()
                    auxiliary_sums += chunk_weight * torch.stack(
                        (imitation.detach(), velocity.detach(), barlow.detach())
                    )
                base_loss.backward()
                if self.is_multi_gpu:
                    self.reduce_parameters()
                self._clip_gradients()
                self.optimizer.step()

                vals = (
                    value_loss,
                    surrogate,
                    cost_value_loss,
                    cost_surrogate,
                    auxiliary_sums[0],
                    auxiliary_sums[1],
                    auxiliary_sums[2],
                    entropy,
                )
                for key, val in zip(sums.keys(), vals):
                    sums[key] += float(val.detach())
                n_updates += 1
            if stop_update:
                break

        self._last_num_updates = n_updates

        with torch.no_grad():
            violation = self.cost_returns.mean(dim=(0, 1)) - self.cost_d_values
            self.dual.add_(self.dual_lr * violation).clamp_(min=0.0, max=100.0)

        self.storage.clear()
        denom = max(n_updates, 1)
        out = {key: value / denom for key, value in sums.items()}
        for i, val in enumerate(self.dual):
            out[f"dual_{i}"] = float(val)
        return out

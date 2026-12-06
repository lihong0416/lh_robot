"""Closed-loop history-actor fine-tuning, with the existing robot FIFO.

History architecture and auxiliary losses follow the local
np30/modules/actor_critic.py implementation. Closed-loop fine-tuning keeps the
inherited inference statistics fixed while optimizing the deployed actor.
Its training history EXCLUDED current and forward appended it; our external FIFO
INCLUDES current, so slice directly. This preserves the training window without
changing the robot's history writer or duplicating the newest frame.
"""
import copy
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from torch.distributions import Normal
from rsl_rl.modules import ActorCritic

from ..contract import (
    ACTOR_DIM, CRITIC_DIM, CONTRACT_VERSION, LEGACY_KD2P5_CONTRACT_VERSION,
    LEGACY_WHEELKD1P25_CONTRACT_VERSION, deployment_manifest,
)

STUDENT_TRAINING_VERSION = 2026102901  # training recipe only; deployment ABI unchanged


class EmpiricalNormalization(nn.Module):
    """Reference running moments, with the sample count also checkpointed."""
    def __init__(self, size, eps=1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer("mean", torch.zeros(1, size))
        self.register_buffer("var", torch.ones(1, size))
        self.register_buffer("std", torch.ones(1, size))
        self.register_buffer("count", torch.zeros((), dtype=torch.long))

    @torch.jit.unused
    @torch.no_grad()
    def update(self, x):
        self.count.add_(x.shape[0])
        rate = x.shape[0] / self.count.to(dtype=x.dtype)
        delta = x.mean(0, keepdim=True) - self.mean
        self.mean.add_(rate * delta)
        self.var.add_(rate * (x.var(0, unbiased=False, keepdim=True) - self.var
                             + delta * (x.mean(0, keepdim=True) - self.mean)))
        self.std.copy_(self.var.clamp_min(0.).sqrt())

    def forward(self, x):
        if self.training:
            self.update(x.detach())
        return (x - self.mean.clone()) / (self.std.clone() + self.eps)


def mlp(dimensions, batch_norm=False, bias=True):
    layers = []
    for i, (left, right) in enumerate(zip(dimensions[:-1], dimensions[1:])):
        layers.append(nn.Linear(left, right, bias=bias))
        if batch_norm or i < len(dimensions) - 2:
            if batch_norm:
                layers.append(nn.BatchNorm1d(right))
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class HistoryActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.normalizer = EmpiricalNormalization(57)
        self.encoder = mlp([5 * 57, 128, 64], batch_norm=True)
        self.latent = nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ELU(), nn.Linear(32, 16))
        self.velocity = nn.Linear(64, 3)
        self.action_net = mlp([76, 512, 256, 128, 16])
        self.projector = nn.Sequential(
            *mlp([16, 64], batch_norm=True, bias=False), nn.Linear(64, 64, bias=False))
        self.correlation_bn = nn.BatchNorm1d(64, affine=False)

    def normalize(self, packed):
        current = self.normalizer(packed[:, :57])
        history = self.normalizer(packed[:, 57:].reshape(-1, 57)).reshape(-1, 10, 57)
        return current, history

    def forward(self, packed):
        current, history = self.normalize(packed)
        encoded = self.encoder(history[:, -5:].reshape(-1, 285))
        z = self.latent(encoded)
        velocity = self.velocity(encoded)
        # Keep the history encoder and velocity head connected to PPO gradients.
        return self.action_net(torch.cat((velocity, z, current.detach()), dim=-1))

    @torch.jit.unused
    def auxiliary_losses(self, packed, velocity_target):
        _, history = self.normalize(packed)
        history = history.detach()
        current_features = self.encoder(history[:, -5:].reshape(-1, 285))
        previous_features = self.encoder(history[:, -6:-1].reshape(-1, 285))
        current_z = self.projector(self.latent(current_features))
        previous_z = self.projector(self.latent(previous_features))
        correlation = self.correlation_bn(current_z).T @ self.correlation_bn(previous_z)
        correlation = correlation / packed.shape[0]
        diagonal = torch.diagonal(correlation)
        on_diagonal = (diagonal - 1.).square().sum()
        off_diagonal = (correlation - torch.diag(diagonal)).square().sum()
        barlow = on_diagonal + 5e-3 * off_diagonal
        velocity_loss = F.mse_loss(self.velocity(current_features), velocity_target.detach())
        return barlow, velocity_loss


class DeploymentPolicy(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = copy.deepcopy(actor).cpu().eval()

    def forward(self, obs, history):
        return self.actor(torch.cat((obs, history.flatten(1)), dim=-1))


class ActorCriticHY1021(ActorCritic):
    def __init__(self, obs, obs_groups, num_actions, num_costs=3, init_noise_std=1.,
                 actor_hidden_dims=(512, 256, 128), critic_hidden_dims=(512, 512, 256),
                 teacher_hidden_dims=(512, 512, 256), teacher_act=False, imi_flag=False,
                 activation="elu", noise_std_type="scalar", actor_obs_normalization=True,
                 critic_obs_normalization=False, allow_gain_transfer=False, **kwargs):
        nn.Module.__init__(self)
        dimensions = tuple(sum(obs[k].shape[-1] for k in obs_groups[g]) for g in ("policy", "critic"))
        if dimensions != (ACTOR_DIM, CRITIC_DIM) or (num_actions, num_costs) != (16, 3):
            raise ValueError(f"HY_1021 expects actor=627, critic={CRITIC_DIM}, actions=16, costs=3; got {dimensions}")
        if tuple(actor_hidden_dims) != (512, 256, 128) or activation != "elu" or noise_std_type != "scalar":
            raise ValueError("HY_1021 uses the reference ELU actor [512,256,128] and scalar std")
        if not actor_obs_normalization or critic_obs_normalization:
            raise ValueError("HY_1021 normalizes only the reference student; teacher/critic use HY_NP3O physical scales")
        if teacher_act and not imi_flag:
            raise ValueError("Legacy teacher rollout requires student action imitation")
        self.obs_groups = obs_groups
        self.actor_obs_normalization = True
        self.critic_obs_normalization = False
        self.teacher_act, self.imi_flag = teacher_act, imi_flag
        self.allow_gain_transfer = bool(allow_gain_transfer)
        self.actor = HistoryActor()
        # Actor normalization belongs to the 57-D encoder, not an external 627-D layer.
        self.actor_obs_normalizer = nn.Identity()
        self.critic_obs_normalizer = nn.Identity()
        # Keep the legacy teacher for lossless checkpoint migration. In student
        # mode it is frozen and only used if imitation is explicitly enabled.
        self.teacher = mlp([64, *teacher_hidden_dims, 16])
        self.teacher.requires_grad_(bool(teacher_act))
        self.critic = mlp([CRITIC_DIM, *critic_hidden_dims, 1])
        self.cost_critic = nn.Sequential(mlp([CRITIC_DIM, *critic_hidden_dims, 3]), nn.Softplus())
        self.noise_std_type = "scalar"
        self.std = nn.Parameter(torch.full((16,), float(init_noise_std)))
        self.distribution = None
        self.num_costs = 3
        self.register_buffer("_deployment_contract_version", torch.tensor(CONTRACT_VERSION))
        self.register_buffer("_np3o_dual", torch.zeros(3))
        self.register_buffer("_training_recipe_version", torch.tensor(0 if teacher_act else STUDENT_TRAINING_VERSION))
        self.train()
        mode = "legacy teacher rollout" if teacher_act else "student closed-loop (frozen inference statistics)"
        print(f"[HY_1021] NP3O {mode}; actor=57+10x57; encoder=5x57->128->64; critic={CRITIC_DIM}")

    def train(self, mode=True):
        super().train(mode)
        if not self.teacher_act:
            # eval() freezes statistics, NOT trainable affine/linear parameters.
            # Sampling, shuffled PPO minibatches and single-robot deployment
            # must all use the same normalization. Keep inherited statistics
            # throughout this fine-tuning stage. Auxiliary-only BNs still train.
            self.actor.normalizer.eval()
            self.actor.encoder.eval()
            self.actor.latent.eval()
            self.teacher.eval()
        return self

    def act(self, obs, **kwargs):
        if self.training and self.teacher_act:
            mean = self.teacher_forward(obs)
        else:
            mean = self.act_inference(obs)
        self.distribution = Normal(mean, self.std.expand_as(mean))
        return self.distribution.sample()

    def teacher_forward(self, obs):
        return self.teacher(self.get_critic_obs(obs)[:, :64])

    def evaluate_cost(self, obs):
        return self.cost_critic(self.critic_obs_normalizer(self.get_critic_obs(obs)))

    def update_normalization(self, obs):
        # Student fine-tuning freezes inherited statistics; legacy mode updates
        # them in forward. Neither path needs the base PPO normalizer hook.
        pass

    def auxiliary_losses(self, obs):
        actor_obs, critic_obs = self.get_actor_obs(obs), self.get_critic_obs(obs)
        imitation = actor_obs.new_zeros(())
        if self.imi_flag:
            student_mean = self.actor(actor_obs)
            with torch.no_grad():
                teacher_mean = self.teacher_forward(obs)
            imitation = F.mse_loss(student_mean, teacher_mean)
        barlow, velocity = self.actor.auxiliary_losses(actor_obs, critic_obs[:, :3])
        return imitation, velocity, barlow

    def load_state_dict(self, state_dict, strict=True):
        version = state_dict.get("_deployment_contract_version")
        source_version = None if version is None else int(version)
        gain_transfer = source_version in (
            LEGACY_KD2P5_CONTRACT_VERSION, LEGACY_WHEELKD1P25_CONTRACT_VERSION,
        )
        if gain_transfer and not self.allow_gain_transfer:
            raise ValueError("HY_1021 checkpoint uses different gains; current task uses leg KD=5, wheel KD=0.125. "
                             "For explicit weight-only fine-tuning set agent.policy.allow_gain_transfer=true; "
                             "optimizer/dual/iteration will reset. This is not an identical-dynamics resume.")
        if version is None or (int(version) != CONTRACT_VERSION and not gain_transfer):
            raise ValueError("HY_1021 NP3O/MLP requires a checkpoint matching the network and deployment contract; older incompatible contracts cannot resume")
        source_recipe = int(state_dict.get("_training_recipe_version", 0))
        target_recipe = int(self._training_recipe_version)
        if source_recipe not in (0, STUDENT_TRAINING_VERSION):
            raise ValueError(f"Unknown HY_1021 training recipe: {source_recipe}")
        if source_recipe != target_recipe and self.teacher_act:
            raise ValueError("Cannot resume a student closed-loop checkpoint as a legacy teacher run")
        student_transfer = source_recipe != target_recipe
        if not all(torch.isfinite(value).all() for value in state_dict.values()):
            raise ValueError("Cannot load a checkpoint containing NaN/Inf")
        adapted = state_dict.copy()  # never mutate the source checkpoint/state
        adapted["_deployment_contract_version"] = self._deployment_contract_version.clone()
        adapted["_training_recipe_version"] = self._training_recipe_version.clone()
        if gain_transfer or student_transfer:
            adapted["_np3o_dual"] = torch.zeros_like(self._np3o_dual)
        nn.Module.load_state_dict(self, adapted, strict=strict)
        self.train(self.training)
        if gain_transfer or student_transfer:
            changes = []
            if gain_transfer:
                if source_version == LEGACY_KD2P5_CONTRACT_VERSION:
                    changes.append("leg KD 2.5 -> 5")
                changes.append("wheel KD 1.25 -> 0.125")
            if student_transfer:
                changes.append("teacher -> student closed-loop")
            print(f"[HY_1021 WEIGHT TRANSFER] {', '.join(changes)}; "
                  "all network weights/normalizers retained; fresh optimizer, zero dual multipliers, "
                  "iteration restarts at 0. Original checkpoint is unchanged.")
            return False  # installed RSL-RL skips optimizer and iteration restoration
        return True  # installed RSL-RL uses this to restore optimizer/iteration

    def export_deployment(self, path):
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        model = DeploymentPolicy(self.actor).eval()
        torch.jit.script(model).save(str(directory / "policy.pt"))
        torch.onnx.export(
            model, (torch.zeros(1, 57), torch.zeros(1, 10, 57)), str(directory / "policy.onnx"),
            input_names=["obs", "history"], output_names=["actions"],
            dynamic_axes={"obs": {0: "batch"}, "history": {0: "batch"}, "actions": {0: "batch"}},
            opset_version=17, dynamo=False,
        )
        manifest = deployment_manifest()
        manifest["training_recipe_version"] = int(self._training_recipe_version)
        if self.teacher_act:
            manifest["training"] = "Legacy HY_NP3O teacher rollout and student action imitation; teacher never exported"
        (directory / "deployment_contract.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

"""Small online learners. All objective arithmetic comes from rl_contract.

Sampling/shuffling use private CPU generators, so they never advance the native
VLA's global torch stream. Collection and episode boundaries belong to callers.
"""

from __future__ import annotations

import copy
import math
from collections import deque

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from roboloop_rl import contract

RESIDUAL_FEATURES = 2217
FPO_FEATURES = 2057
ACTION_DIMS = 8


def _mlp(inputs, outputs):
    return nn.Sequential(nn.Linear(inputs, 256), nn.ReLU(), nn.Linear(256, 256),
                         nn.ReLU(), nn.Linear(256, outputs))


class ResidualActor(nn.Module):
    def __init__(self, *, state_dependent_std):
        super().__init__()
        self.body = _mlp(RESIDUAL_FEATURES, 16 if state_dependent_std else 8)
        self.state_dependent_std = state_dependent_std
        nn.init.zeros_(self.body[-1].weight)
        nn.init.zeros_(self.body[-1].bias)
        if state_dependent_std:
            with torch.no_grad():
                self.body[-1].bias[8:].fill_(-1.5)
        else:
            self.log_std = nn.Parameter(torch.full((8,), -1.5))

    def forward(self, feature):
        output = self.body(feature)
        if self.state_dependent_std:
            mean, log_std = output.chunk(2, dim=-1)
        else:
            mean, log_std = output, self.log_std.expand_as(output)
        return mean, log_std.clamp(-5, 1)


class ScalarNetwork(nn.Module):
    def __init__(self, inputs):
        super().__init__()
        self.net = _mlp(inputs, 1)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, feature, action=None):
        if action is not None:
            feature = torch.cat((feature, action), dim=-1)
        return self.net(feature).squeeze(-1)


def _cpu(value):
    """Clone normally detached tensors, including originally inference tensors."""
    if isinstance(value, torch.Tensor):
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: _cpu(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(v) for v in value)
    if isinstance(value, np.ndarray):
        return value.copy()
    return copy.deepcopy(value)


def _move(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: _move(v, device) for k, v in value.items()}
    return value


def _clip(parameters, maximum):
    norm = torch.nn.utils.clip_grad_norm_(parameters, maximum, error_if_nonfinite=True)
    return float(norm)


class _Learner:
    algorithm = None

    def __init__(self, config, seed, device):
        self.config = copy.deepcopy(config)
        self.options = self.config[self.algorithm]
        self.device = torch.device(device)
        self.seed = int(seed)
        self.generator = torch.Generator(device="cpu").manual_seed(self.seed + 1001)
        self.cfm_generator = torch.Generator(device="cpu").manual_seed(self.seed + 2001)
        self.decisions = 0
        self.gradient_updates = 0
        self.update_rounds = 0
        self.optimizer_calls = dict(actor=0, critic=0, temperature=0)

    def _construct(self, constructor):
        # Initialize CPU modules without disturbing CPU/CUDA native sampling RNG.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed)
            return constructor().float().to(self.device)

    def _tensor(self, value):
        return torch.as_tensor(value, dtype=torch.float32, device=self.device)

    def _sample(self, feature, deterministic=False):
        mean, log_std = self.actor(feature)
        if deterministic:
            z = mean
        else:
            eps = torch.randn(mean.shape, generator=self.generator, dtype=torch.float32)
            z = mean + log_std.exp() * eps.to(self.device)
        return z.tanh(), z, contract.tanh_normal_log_prob(z, mean, log_std)

    @property
    def updates(self):
        return self.gradient_updates

    @torch.no_grad()
    def act(self, feature, deterministic=False):
        feature = self._tensor(feature).reshape(1, RESIDUAL_FEATURES)
        action, z, logp = self._sample(feature, deterministic)
        return dict(unit_residual=action[0].cpu().numpy(), pre_tanh=z[0].cpu().numpy(),
                    log_prob=float(logp[0]), value=self.value(feature))

    def value(self, feature):
        return None

    def _common_state(self):
        return dict(schema_version=1, algorithm=self.algorithm, config=self.config,
                    seed=self.seed, decisions=self.decisions,
                    gradient_updates=self.gradient_updates, update_rounds=self.update_rounds,
                    optimizer_calls=self.optimizer_calls.copy(),
                    generator=self.generator.get_state(), cfm_generator=self.cfm_generator.get_state())

    def _load_common(self, state):
        if state["schema_version"] != 1 or state["algorithm"] != self.algorithm:
            raise ValueError("Learner checkpoint schema/algorithm mismatch")
        if state["config"] != self.config or state["seed"] != self.seed:
            raise ValueError("Learner checkpoint protocol/seed mismatch")
        for name in ("decisions", "gradient_updates", "update_rounds", "optimizer_calls"):
            setattr(self, name, copy.deepcopy(state[name]))
        self.generator.set_state(state["generator"].cpu())
        self.cfm_generator.set_state(state["cfm_generator"].cpu())


class SACLearner(_Learner):
    algorithm = "sac"

    def __init__(self, config, seed=20261026, device="cpu"):
        super().__init__(config, seed, device)
        self.actor = self._construct(lambda: ResidualActor(state_dependent_std=True))
        self.q1 = self._construct(lambda: ScalarNetwork(RESIDUAL_FEATURES + ACTION_DIMS))
        # Independent initial Q weights, rather than identical critics.
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(self.seed + 1)
            self.q2 = ScalarNetwork(RESIDUAL_FEATURES + ACTION_DIMS).to(self.device)
        self.target_q1, self.target_q2 = copy.deepcopy(self.q1), copy.deepcopy(self.q2)
        self.target_q1.requires_grad_(False)
        self.target_q2.requires_grad_(False)
        self.log_alpha = nn.Parameter(self._tensor(math.log(self.options["initial_temperature"])))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.options["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()), lr=self.options["critic_lr"])
        self.temperature_optimizer = torch.optim.Adam([self.log_alpha], lr=self.options["temperature_lr"])
        self.replay = deque(maxlen=self.options["replay_decisions"])

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def observe(self, transition):
        if transition.get("split", "training") not in ("training", "smoke"):
            raise ValueError("Excluded evaluation/development data cannot enter replay")
        # Never retain large native contexts or confuse a native latent action
        # with the 8D unit residual that SAC's Q networks actually score.
        item = {key: _cpu(transition[key]) for key in
                ("feature", "next_feature", "reward", "discount", "terminal")}
        item["action"] = _cpu(transition.get("unit_residual", transition.get("action")))
        if np.shape(item["action"]) != (ACTION_DIMS,):
            raise ValueError("SAC replay requires the 8D unit residual action")
        item["split"] = transition.get("split", "training")
        self.replay.append(item)
        self.decisions += 1

    def update(self):
        batch_size = self.options["batch_size"]
        if self.decisions <= self.options["learning_starts_decisions"] or len(self.replay) < batch_size:
            return None
        indices = torch.randperm(len(self.replay), generator=self.generator)[:batch_size].tolist()
        rows = [self.replay[i] for i in indices]
        feature = self._tensor(np.stack([r["feature"] for r in rows]))
        successor = self._tensor(np.stack([r["next_feature"] for r in rows]))
        action = self._tensor(np.stack([r["action"] for r in rows]))
        reward = self._tensor([r["reward"] for r in rows])
        discount = self._tensor([r["discount"] for r in rows])
        terminal = torch.tensor([r["terminal"] for r in rows], dtype=torch.bool, device=self.device)
        with torch.no_grad():
            next_action, _, next_logp = self._sample(successor)
            target = contract.sac_target(reward, discount, terminal,
                                         self.target_q1(successor, next_action),
                                         self.target_q2(successor, next_action), next_logp, self.alpha)
        critic_loss = F.mse_loss(self.q1(feature, action), target) + F.mse_loss(self.q2(feature, action), target)
        self.critic_optimizer.zero_grad(set_to_none=True)
        critic_loss.backward()
        qs = list(self.q1.parameters()) + list(self.q2.parameters())
        critic_grad = _clip(qs, self.options["gradient_clip_norm"])
        self.critic_optimizer.step()
        self.optimizer_calls["critic"] += 1
        for p in qs:
            p.requires_grad_(False)
        try:
            sampled, _, logp = self._sample(feature)
            actor_loss = contract.sac_actor_loss(self.q1(feature, sampled), self.q2(feature, sampled), logp, self.alpha)
            self.actor_optimizer.zero_grad(set_to_none=True)
            actor_loss.backward()
            actor_grad = _clip(self.actor.parameters(), self.options["gradient_clip_norm"])
            self.actor_optimizer.step()
            self.optimizer_calls["actor"] += 1
        finally:
            for p in qs:
                p.requires_grad_(True)
        temperature_loss = contract.sac_temperature_loss(self.log_alpha, logp, self.options["target_entropy"])
        self.temperature_optimizer.zero_grad(set_to_none=True)
        temperature_loss.backward()
        _clip([self.log_alpha], self.options["gradient_clip_norm"])
        self.temperature_optimizer.step()
        self.optimizer_calls["temperature"] += 1
        with torch.no_grad():
            tau = self.options["target_tau"]
            for target_q, online in ((self.target_q1, self.q1), (self.target_q2, self.q2)):
                for target_p, online_p in zip(target_q.parameters(), online.parameters(), strict=True):
                    target_p.mul_(1 - tau).add_(online_p, alpha=tau)
        self.gradient_updates += 1
        self.update_rounds += 1
        return dict(critic_loss=float(critic_loss.detach()), actor_loss=float(actor_loss.detach()),
                    temperature_loss=float(temperature_loss.detach()), alpha=float(self.alpha.detach()),
                    actor_gradient_norm=actor_grad, critic_gradient_norm=critic_grad,
                    gradient_updates=self.gradient_updates, replay_decisions=len(self.replay),
                    optimizer_calls=self.optimizer_calls.copy())

    def state_dict(self):
        state = self._common_state()
        state.update({name: getattr(self, name).state_dict() for name in
                      ("actor", "q1", "q2", "target_q1", "target_q2", "actor_optimizer",
                       "critic_optimizer", "temperature_optimizer")})
        state.update(log_alpha=self.log_alpha.detach().clone(), replay=list(self.replay))
        return state

    def load_state_dict(self, state):
        self._load_common(state)
        for name in ("actor", "q1", "q2", "target_q1", "target_q2", "actor_optimizer",
                     "critic_optimizer", "temperature_optimizer"):
            getattr(self, name).load_state_dict(state[name])
        with torch.no_grad():
            self.log_alpha.copy_(state["log_alpha"])
        self.replay = deque(_cpu(state["replay"]), maxlen=self.options["replay_decisions"])


class _OnPolicyLearner(_Learner):
    def observe(self, transition):
        if transition.get("split", "training") not in ("training", "smoke"):
            raise ValueError("Excluded evaluation/development data cannot enter rollout")
        if self.algorithm == "ppo":
            transition = {key: transition[key] for key in
                          ("feature", "pre_tanh", "log_prob", "value", "next_value",
                           "reward", "discount", "terminal", "chain_continues")}
        self.rollout.append(_cpu(transition))
        self.decisions += 1

    @torch.no_grad()
    def value(self, feature):
        return float(self.critic(self._tensor(feature).reshape(1, -1))[0])

    def _advantages(self):
        rows = self.rollout
        advantage, returns = contract.gae(
            [r["reward"] for r in rows], [r["discount"] for r in rows],
            [r["value"] for r in rows], [r["next_value"] for r in rows],
            [r["terminal"] for r in rows],
            [r["chain_continues"] and i < len(rows) - 1 for i, r in enumerate(rows)],
            self.options["gae_lambda_per_decision"])
        advantage = self._tensor(advantage)
        if self.options["normalize_advantages"]:
            advantage = contract.normalized_advantages(advantage)
        return advantage, self._tensor(returns)

    def _on_policy_state(self):
        state = self._common_state()
        state.update(critic=self.critic.state_dict(), critic_optimizer=self.critic_optimizer.state_dict(),
                     actor_optimizer=self.actor_optimizer.state_dict(), rollout=self.rollout)
        return state

    def _load_on_policy(self, state):
        self._load_common(state)
        for name in ("critic", "critic_optimizer", "actor_optimizer"):
            getattr(self, name).load_state_dict(state[name])
        self.rollout = _cpu(state["rollout"])


class PPOLearner(_OnPolicyLearner):
    algorithm = "ppo"

    def __init__(self, config, seed=20261026, device="cpu"):
        super().__init__(config, seed, device)
        self.actor = self._construct(lambda: ResidualActor(state_dependent_std=False))
        self.critic = self._construct(lambda: ScalarNetwork(RESIDUAL_FEATURES))
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=self.options["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.options["critic_lr"])
        self.rollout = []

    def update(self):
        if not self.rollout:
            return None
        advantage, returns = self._advantages()
        features = self._tensor(np.stack([r["feature"] for r in self.rollout]))
        z = self._tensor(np.stack([r["pre_tanh"] for r in self.rollout]))
        old_logp = self._tensor([r["log_prob"] for r in self.rollout])
        totals = dict(actor_loss=0., critic_loss=0., surrogate_ratio=0.)
        weight = 0
        actor_grad = critic_grad = 0.
        for _ in range(self.options["epochs"]):
            order = torch.randperm(len(self.rollout), generator=self.generator).tolist()
            for start in range(0, len(order), self.options["minibatch_decisions"]):
                indices = order[start:start + self.options["minibatch_decisions"]]
                mean, log_std = self.actor(features[indices])
                logp = contract.tanh_normal_log_prob(z[indices], mean, log_std)
                actor_loss, ratio = contract.ppo_actor_loss(logp, old_logp[indices], advantage[indices], self.options["clip_ratio"])
                critic_loss = self.options["value_loss_coefficient"] * F.mse_loss(self.critic(features[indices]), returns[indices])
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad = _clip(self.actor.parameters(), self.options["gradient_clip_norm"])
                self.actor_optimizer.step()
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                critic_grad = _clip(self.critic.parameters(), self.options["gradient_clip_norm"])
                self.critic_optimizer.step()
                self.optimizer_calls["actor"] += 1
                self.optimizer_calls["critic"] += 1
                self.gradient_updates += 1
                n = len(indices)
                for name, val in (("actor_loss", actor_loss), ("critic_loss", critic_loss), ("surrogate_ratio", ratio.mean())):
                    totals[name] += float(val.detach()) * n
                weight += n
        count = len(self.rollout)
        self.rollout.clear()
        self.update_rounds += 1
        return dict(**{k: v / weight for k, v in totals.items()}, rollout_decisions=count,
                    actor_gradient_norm=actor_grad, critic_gradient_norm=critic_grad,
                    gradient_updates=self.gradient_updates, optimizer_calls=self.optimizer_calls.copy())

    def state_dict(self):
        state = self._on_policy_state()
        state["actor"] = self.actor.state_dict()
        return state

    def load_state_dict(self, state):
        self._load_on_policy(state)
        self.actor.load_state_dict(state["actor"])


class FPOLearner(_OnPolicyLearner):
    """Native expert-only CFM adaptation with saved behavior register context."""

    algorithm = "fpo"

    def __init__(self, config, seed=20261026, device="cpu", flow_model=None):
        super().__init__(config, seed, device)
        if flow_model is None:
            raise ValueError("FPO requires the actual native flow model")
        self.flow_model = flow_model
        self.trainable = {n: p for n, p in flow_model.named_parameters() if p.requires_grad}
        count = sum(p.numel() for p in self.trainable.values())
        if count != self.options["expected_trainable_parameters"]:
            raise ValueError(f"Native expert-only parameter count {count} does not equal required {self.options['expected_trainable_parameters']}")
        from roboloop.common import use_vendor
        use_vendor()
        from reki.policy.optim import StochasticRoundingAdamW
        self.actor_optimizer = StochasticRoundingAdamW(
            self.trainable.values(), lr=self.options["actor_lr"],
            betas=tuple(self.options["actor_betas"]), weight_decay=self.options["actor_weight_decay"],
            master_weights=True)
        self.critic = self._construct(lambda: ScalarNetwork(FPO_FEATURES))
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.options["critic_lr"])
        self.rollout = []

    def cfm_losses(self, row):
        r = _move(row, self.device)
        return contract.reki_cfm_losses(self.flow_model, r["context"], r["register_snapshot"],
                                        r["state"], r["action"], r["noise"], r["times"], r["n"])

    def prepare_fixed_draws(self, archive_callback=None):
        """Called once while behavior weights are unchanged, before any update.

        archive_callback(row) persists the added noise/times/old_cfm tensors in
        that decision's immutable archive. It must return before optimization.
        """
        for row in self.rollout:
            if "old_cfm" not in row:
                draws = self.options["cfm_draws"]
                noise = torch.zeros(draws, 20, 32, dtype=torch.float32)
                noise[..., :8] = torch.randn(draws, 20, 8, generator=self.cfm_generator)
                row["noise"] = noise.to(dtype=row["action"].dtype)
                row["times"] = torch.rand(draws, generator=self.cfm_generator)
                with torch.no_grad():
                    row["old_cfm"] = self.cfm_losses(row).detach().cpu().clone()
                if not torch.isfinite(row["old_cfm"]).all():
                    raise FloatingPointError("Nonfinite behavior CFM loss")
                if archive_callback is not None:
                    archive_callback(row)

    def update(self, archive_callback=None, on_prepared=None):
        if not self.rollout:
            return None
        self.prepare_fixed_draws(archive_callback)
        if on_prepared is not None:
            on_prepared(self.rollout)
        advantage, returns = self._advantages()
        features = self._tensor(np.stack([r["feature"] for r in self.rollout]))
        totals = dict(actor_loss=0., critic_loss=0., cfm_surrogate_ratio=0., new_cfm_loss=0.)
        weight = 0
        actor_grad = critic_grad = 0.
        for _ in range(self.options["epochs"]):
            order = torch.randperm(len(self.rollout), generator=self.generator).tolist()
            batch_size = self.options["effective_minibatch_decisions"]
            for start in range(0, len(order), batch_size):
                indices = order[start:start + batch_size]
                self.actor_optimizer.zero_grad(set_to_none=True)
                for i in indices:
                    new = self.cfm_losses(self.rollout[i]).reshape(1, -1)
                    old = self.rollout[i]["old_cfm"].to(self.device).reshape(1, -1)
                    actor_loss, ratio = contract.fpo_actor_loss(new, old, advantage[i:i + 1],
                        self.options["clip_ratio"], self.options["ratio_difference_clip"])
                    # Effective minibatch mean; last short batch uses its real count.
                    (actor_loss / len(indices)).backward()
                    totals["actor_loss"] += float(actor_loss.detach())
                    totals["cfm_surrogate_ratio"] += float(ratio.detach()[0])
                    totals["new_cfm_loss"] += float(new.detach().mean())
                actor_grad = _clip(self.trainable.values(), self.options["gradient_clip_norm"])
                self.actor_optimizer.step()
                self.optimizer_calls["actor"] += 1
                critic_loss = .5 * F.mse_loss(self.critic(features[indices]), returns[indices])
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                critic_grad = _clip(self.critic.parameters(), self.options["gradient_clip_norm"])
                self.critic_optimizer.step()
                self.optimizer_calls["critic"] += 1
                self.gradient_updates += 1
                totals["critic_loss"] += float(critic_loss.detach()) * len(indices)
                weight += len(indices)
        count = len(self.rollout)
        self.rollout.clear()
        self.update_rounds += 1
        return dict(**{k: v / weight for k, v in totals.items()}, rollout_decisions=count,
                    actor_gradient_norm=actor_grad, critic_gradient_norm=critic_grad,
                    gradient_updates=self.gradient_updates, optimizer_calls=self.optimizer_calls.copy())

    def state_dict(self):
        state = self._on_policy_state()
        state["actor"] = {n: p.detach().clone() for n, p in self.trainable.items()}
        state["native_optimizer_aux"] = dict(sr_step=self.actor_optimizer._sr_step,
            sr_generators={str(d): g.get_state() for d, g in self.actor_optimizer._sr_gens.items()},
            master_weights=self.actor_optimizer._master)
        return state

    def load_state_dict(self, state):
        if set(state["actor"]) != set(self.trainable):
            raise ValueError("FPO trainable parameter identity mismatch")
        with torch.no_grad():
            for name, param in self.trainable.items():
                param.copy_(state["actor"][name])
        self._load_on_policy(state)
        aux = state["native_optimizer_aux"]
        if not aux["master_weights"]:
            raise ValueError("FPO checkpoint lacks native master weights")
        self.actor_optimizer._sr_step = aux["sr_step"]
        self.actor_optimizer._sr_gens = {}
        self.actor_optimizer._master_validated = False
        for device, rng in aux["sr_generators"].items():
            gen = torch.Generator(device=device)
            gen.set_state(rng.cpu())
            self.actor_optimizer._sr_gens[torch.device(device)] = gen

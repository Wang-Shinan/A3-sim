"""PPO with a budgeted Bernoulli gate, fixed noise annealing and hybrid entropy.

The action space is {off} union {on} x (-1, 1)^8. Off has no continuous
likelihood term. Every ratio uses the behavior sample's mask and noise scale.
"""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from roboloop_rl import contract

from .learners import RESIDUAL_FEATURES, PPOLearner, ScalarNetwork, _clip, _cpu, _mlp


def anneal(step, duration, start, end):
    fraction = min(max(float(step) / duration, 0.0), 1.0)
    return start + (end - start) * fraction


def piecewise_value(fraction, knots):
    """Linear interpolation over sorted (fraction, value) knots, clamped at ends."""
    points = [(float(f), float(v)) for f, v in knots]
    if len(points) < 2 or points[0][0] != 0.0 or points[-1][0] != 1.0:
        raise ValueError("Piecewise schedule must span fractions 0..1")
    if any(points[i + 1][0] <= points[i][0] for i in range(len(points) - 1)):
        raise ValueError("Piecewise schedule fractions must strictly increase")
    fraction = min(max(float(fraction), 0.0), 1.0)
    for i in range(len(points) - 1):
        left, right = points[i], points[i + 1]
        if fraction <= right[0]:
            span = right[0] - left[0]
            return left[1] + (right[1] - left[1]) * ((fraction - left[0]) / span)
    return points[-1][1]


def hybrid_log_prob(z, mean, log_std, logits, gate, eligible):
    discrete = -F.binary_cross_entropy_with_logits(logits, gate, reduction="none")
    continuous = contract.tanh_normal_log_prob(z, mean, log_std)
    return eligible * (discrete + gate * continuous)


def hybrid_entropy(mean, log_std, logits, eligible, noise):
    """Reparameterized Monte Carlo entropy in unit tanh coordinates."""
    probability = logits.sigmoid()
    discrete = F.softplus(logits) - probability * logits
    z = mean + log_std.exp() * noise
    continuous = -contract.tanh_normal_log_prob(z, mean, log_std)
    return eligible * (discrete + probability * continuous)


class ComboPPOLearner(PPOLearner):
    def __init__(self, config, seed=20261026, device="cpu", assigned_env_steps=None):
        super().__init__(config, seed, device)
        self.combo = copy.deepcopy(config["ppo_combo"])
        # Schedule fractions are measured against the caller's assigned budget:
        # the whole run in synchronous mode, one collector's slice in fleet mode.
        self.assigned_env_steps = int(assigned_env_steps
                                      if assigned_env_steps is not None
                                      else config["budget"]["training_env_steps_per_run"])
        c = self.combo
        if (c["max_interventions_per_episode"] < 1 or c["cooldown_decisions"] < 0
                or not 0 < c["initial_gate_probability"] < 1):
            raise ValueError("Invalid combined exploration protocol")
        if "noise_schedule" in c:
            if "noise_decay_env_steps" in c or "entropy_decay_env_steps" in c:
                raise ValueError("Choose exactly one noise schedule form")
            schedule = c["noise_schedule"]
            if schedule.get("type") != "piecewise_fraction":
                raise ValueError("Unsupported noise schedule type")
            piecewise_value(0.5, schedule["knots"])
            if any(value <= 0 for _, value in schedule["knots"]):
                raise ValueError("Noise scale must stay positive")
            entropy = c["entropy_schedule"]
            if (entropy.get("type") != "linear_fraction" or entropy["initial"] < 0
                    or entropy["final"] != 0 or not 0 < entropy["end_fraction"] <= 1):
                raise ValueError("Invalid entropy schedule")
        elif (c["noise_decay_env_steps"] < 1 or c["entropy_decay_env_steps"] < 1
                or not 0 < c["noise_scale_final"] <= c["noise_scale_initial"]
                or c["entropy_initial"] < 0 or c["entropy_final"] != 0):
            raise ValueError("Invalid combined exploration protocol")
        # Freezing this parameter makes effective std decay explicit, not merely
        # a multiplier that a learned std could cancel. Warm-start still loads it.
        self.actor.log_std.requires_grad_(False)
        self.gate = self._construct(lambda: _mlp(RESIDUAL_FEATURES + 3, 1))
        with torch.no_grad():
            nn.init.zeros_(self.gate[-1].weight)
            self.gate[-1].bias.fill_(math.log(c["initial_gate_probability"] / (1 - c["initial_gate_probability"])))
        self.critic = self._construct(lambda: ScalarNetwork(RESIDUAL_FEATURES + 3))
        self.actor_optimizer = torch.optim.Adam(self.policy_parameters(), lr=self.options["actor_lr"])
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=self.options["critic_lr"])
        self.environment_steps = 0
        self.reset_episode()

    def policy_parameters(self):
        return [p for p in self.actor.parameters() if p.requires_grad] + list(self.gate.parameters())

    def reset_episode(self):
        self.budget_left = int(self.combo["max_interventions_per_episode"])
        self.cooldown_left = 0

    def advance_env_steps(self, count):
        if count < 1 or count > 20:
            raise ValueError("Exploration clock advances only by executed physical steps")
        self.environment_steps += int(count)

    def schedule(self):
        c = self.combo
        if "noise_schedule" in c:
            fraction = min(self.environment_steps / max(1, self.assigned_env_steps), 1.0)
            entropy = c["entropy_schedule"]
            ent_fraction = min(fraction / entropy["end_fraction"], 1.0)
            return (piecewise_value(fraction, c["noise_schedule"]["knots"]),
                    entropy["initial"] + (entropy["final"] - entropy["initial"]) * ent_fraction)
        return (
            anneal(self.environment_steps, c["noise_decay_env_steps"],
                   c["noise_scale_initial"], c["noise_scale_final"]),
            anneal(self.environment_steps, c["entropy_decay_env_steps"],
                   c["entropy_initial"], c["entropy_final"]),
        )

    def _context(self):
        scale, _ = self.schedule()
        return np.asarray([
            self.budget_left / self.combo["max_interventions_per_episode"],
            self.cooldown_left / max(1, self.combo["cooldown_decisions"]), scale,
        ], dtype=np.float32)

    def _distribution(self, features, contexts):
        mean, base_log_std = self.actor(features)
        log_std = base_log_std + contexts[:, 2:3].log()
        augmented = torch.cat((features, contexts), dim=-1)
        logits = self.gate(augmented).squeeze(-1)
        eligible = ((contexts[:, 0] > 0) & (contexts[:, 1] == 0)).to(features.dtype)
        return mean, log_std, logits, eligible, augmented

    @torch.no_grad()
    def act(self, feature, deterministic=False):
        x = self._tensor(feature).reshape(1, RESIDUAL_FEATURES)
        context = self._context()
        mean, log_std, logits, eligible, augmented = self._distribution(
            x, self._tensor(context).reshape(1, 3))
        probability = logits.sigmoid()
        if deterministic:
            gate = ((probability >= self.combo["evaluation_gate_threshold"]) & eligible.bool()).float()
            z = mean
        else:
            uniform = torch.rand((1,), generator=self.generator).to(self.device)
            gate = ((uniform < probability) & eligible.bool()).float()
            noise = torch.randn(mean.shape, generator=self.generator).to(self.device)
            z = mean + log_std.exp() * noise
        logp = hybrid_log_prob(z, mean, log_std, logits, gate, eligible)
        result = dict(
            unit_residual=(gate[:, None] * z.tanh())[0].cpu().numpy(),
            pre_tanh=z[0].cpu().numpy(), log_prob=float(logp[0]),
            value=float(self.critic(augmented)[0]),
            combo_context=context, intervention_gate=int(gate.item()),
            gate_probability=float(probability.item()), gate_eligible=bool(eligible.item()),
            budget_before=self.budget_left, cooldown_before=self.cooldown_left,
            noise_scale=float(context[2]), entropy_coefficient=self.schedule()[1],
            effective_std=log_std[0].exp().cpu().numpy(),
        )
        if result["intervention_gate"]:
            self.budget_left -= 1
            self.cooldown_left = int(self.combo["cooldown_decisions"])
        else:
            self.cooldown_left = max(0, self.cooldown_left - 1)
        return result

    @torch.no_grad()
    def value(self, feature):
        x = self._tensor(feature).reshape(1, RESIDUAL_FEATURES)
        context = self._tensor(self._context()).reshape(1, 3)
        return float(self.critic(torch.cat((x, context), dim=-1))[0])

    def observe(self, transition):
        if transition.get("split", "training") not in ("training", "smoke"):
            raise ValueError("Evaluation data cannot enter rollout")
        keys = ("feature", "pre_tanh", "log_prob", "value", "next_value", "reward",
                "discount", "terminal", "chain_continues", "combo_context",
                "intervention_gate", "entropy_coefficient")
        self.rollout.append(_cpu({key: transition[key] for key in keys}))
        self.decisions += 1

    def _rollout_tensors(self):
        return (
            self._tensor(np.stack([r["feature"] for r in self.rollout])),
            self._tensor(np.stack([r["combo_context"] for r in self.rollout])),
            self._tensor(np.stack([r["pre_tanh"] for r in self.rollout])),
            self._tensor([r["intervention_gate"] for r in self.rollout]),
            self._tensor([r["log_prob"] for r in self.rollout]),
            self._tensor([r["entropy_coefficient"] for r in self.rollout]),
        )

    def _combo_ppo_epochs(self, features, contexts, z, gates, old_logp, beta, advantage, returns):
        """PPO epochs over the behavior-recorded contexts; rollout is retained."""
        totals = dict(actor_loss=0., critic_loss=0., surrogate_ratio=0., entropy_estimate=0.)
        weight = 0
        actor_grad = critic_grad = 0.
        for _ in range(self.options["epochs"]):
            order = torch.randperm(len(self.rollout), generator=self.generator).tolist()
            for start in range(0, len(order), self.options["minibatch_decisions"]):
                indices = order[start:start + self.options["minibatch_decisions"]]
                mean, log_std, logits, eligible, augmented = self._distribution(features[indices], contexts[indices])
                logp = hybrid_log_prob(z[indices], mean, log_std, logits, gates[indices], eligible)
                surrogate, ratio = contract.ppo_actor_loss(logp, old_logp[indices], advantage[indices], self.options["clip_ratio"])
                noise = torch.randn(mean.shape, generator=self.cfm_generator).to(self.device)
                entropy = hybrid_entropy(mean, log_std, logits, eligible, noise)
                actor_loss = surrogate - (beta[indices] * entropy).mean()
                critic_loss = self.options["value_loss_coefficient"] * F.mse_loss(self.critic(augmented), returns[indices])
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_grad = _clip(self.policy_parameters(), self.options["gradient_clip_norm"])
                self.actor_optimizer.step()
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                critic_grad = _clip(self.critic.parameters(), self.options["gradient_clip_norm"])
                self.critic_optimizer.step()
                self.optimizer_calls["actor"] += 1
                self.optimizer_calls["critic"] += 1
                self.gradient_updates += 1
                n = len(indices)
                for name, val in (("actor_loss", actor_loss), ("critic_loss", critic_loss),
                                  ("surrogate_ratio", ratio.mean()), ("entropy_estimate", entropy.mean())):
                    totals[name] += float(val.detach()) * n
                weight += n
        return totals, weight, actor_grad, critic_grad

    def update(self):
        if not self.rollout:
            return None
        advantage, returns = self._advantages()
        features, contexts, z, gates, old_logp, beta = self._rollout_tensors()
        totals, weight, actor_grad, critic_grad = self._combo_ppo_epochs(
            features, contexts, z, gates, old_logp, beta, advantage, returns)
        count = len(self.rollout)
        scale, entropy_coefficient = self.schedule()
        self.rollout.clear()
        self.update_rounds += 1
        return dict(
            **{k: v / weight for k, v in totals.items()}, rollout_decisions=count,
            actor_gradient_norm=actor_grad, critic_gradient_norm=critic_grad,
            gradient_updates=self.gradient_updates, optimizer_calls=self.optimizer_calls.copy(),
            environment_steps=self.environment_steps, noise_scale=scale,
            entropy_coefficient=entropy_coefficient,
            rollout_interventions=int(gates.sum().item()),
            rollout_gate_eligible=int(((contexts[:, 0] > 0) & (contexts[:, 1] == 0)).sum().item()),
            effective_std_mean=float(self.actor.log_std.clamp(-5, 1).exp().mean().detach()) * scale,
        )

    def state_dict(self):
        state = super().state_dict()
        state["combo_state"] = dict(
            gate=self.gate.state_dict(), environment_steps=self.environment_steps,
            budget_left=self.budget_left, cooldown_left=self.cooldown_left,
        )
        return state

    def load_state_dict(self, state):
        super().load_state_dict(state)
        combo = state["combo_state"]
        self.gate.load_state_dict(combo["gate"])
        for name in ("environment_steps", "budget_left", "cooldown_left"):
            setattr(self, name, int(combo[name]))

    def combo_policy_state(self):
        return dict(gate=self.gate.state_dict(), environment_steps=self.environment_steps,
                    config=copy.deepcopy(self.combo))

    def load_combo_policy(self, state):
        if state["config"] != self.combo:
            raise ValueError("Combo policy configuration mismatch")
        self.gate.load_state_dict(state["gate"])
        self.environment_steps = int(state["environment_steps"])
        self.reset_episode()

    def load_gate_only(self, state):
        """Deployment load for fleet collectors: gate weights, never the clock.

        Each collector measures its own schedule fraction against its assigned
        slice; importing the publisher's global clock would corrupt the local
        behavior schedule.
        """
        if state["config"] != self.combo:
            raise ValueError("Combo policy configuration mismatch")
        self.gate.load_state_dict(state["gate"])
        self.reset_episode()

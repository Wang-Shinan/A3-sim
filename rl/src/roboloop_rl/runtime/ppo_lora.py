"""Combo residual PPO plus a LoRA CFM surrogate on the native action expert.

The residual actor and Bernoulli gate keep the exact combo PPO objective. In
addition, each decision's saved native context replays through the installed
LoRA adapters: the same advantage drives an FPO-style CFM ratio update on the
adapter matrices only. Base expert weights stay frozen; the executed action
still contains the bounded residual, so the CFM surrogate trains the native
latent sample — absorption of successful exploration, not an exact likelihood
ratio of the deployed mixture policy.
"""

from __future__ import annotations

import copy

import torch

from roboloop_rl import contract

from .learners import _clip, _cpu, _move
from .lora_success import successful_lora_indices
from .ppo_combo import ComboPPOLearner

LORA_ROW_KEYS = ("context", "register_snapshot", "state", "native_action", "n")


class ComboLoRALearner(ComboPPOLearner):
    def __init__(self, config, seed=20261026, device="cpu", flow_model=None,
                 lora=None, assigned_env_steps=None):
        super().__init__(config, seed, device, assigned_env_steps=assigned_env_steps)
        if "lora" not in config:
            raise ValueError("Combined residual+LoRA learner requires a lora config section")
        if flow_model is None or lora is None:
            raise ValueError("LoRA learner requires the native flow model and installed adapters")
        self.flow_model = flow_model
        self.lora_options = copy.deepcopy(config["lora"])
        self.lora_named = list(lora["parameters"])
        if not self.lora_named or any(not p.requires_grad for _, p in self.lora_named):
            raise ValueError("LoRA adapter parameters must exist and require gradients")
        count = sum(p.numel() for _, p in self.lora_named)
        expected = self.lora_options.get("expected_trainable_parameters")
        if expected is not None and count != expected:
            raise ValueError(f"LoRA parameter count {count} does not equal required {expected}")
        self.lora_parameter_count = count
        if self.lora_options.get("draws_at", "collection") not in ("collection", "update"):
            raise ValueError("LoRA CFM draws must be fixed at collection or update")
        from roboloop.common import use_vendor
        use_vendor()
        from reki.policy.optim import StochasticRoundingAdamW
        self.lora_optimizer = StochasticRoundingAdamW(
            [p for _, p in self.lora_named], lr=self.lora_options["actor_lr"],
            betas=tuple(self.lora_options["actor_betas"]),
            weight_decay=self.lora_options["actor_weight_decay"], master_weights=True)
        self.optimizer_calls["lora"] = 0

    def trainable_named(self):
        named = [("actor." + name, p) for name, p in self.actor.named_parameters()]
        named += [("gate." + name, p) for name, p in self.gate.named_parameters()]
        named += [("lora." + name, p) for name, p in self.lora_named]
        return named

    def cfm_losses(self, row):
        r = _move(row, self.device)
        return contract.reki_cfm_losses(self.flow_model, r["context"], r["register_snapshot"],
                                        r["state"], r["native_action"], r["noise"], r["times"], r["n"])

    def record_lora_draws(self, record):
        """Fix CFM draws and the behavior CFM loss at act time.

        Called inside the collector before the decision archive is written, so
        old_cfm is evaluated under the exact adapter weights that produced the
        behavior sample — no update-time staleness for this term.
        """
        if "old_cfm" in record:
            raise ValueError("Decision already carries fixed LoRA draws")
        draws = int(self.lora_options["cfm_draws"])
        noise = torch.zeros(draws, 20, 32, dtype=torch.float32)
        noise[..., :8] = torch.randn(draws, 20, 8, generator=self.cfm_generator)
        record["noise"] = noise.to(dtype=record["native_action"].dtype)
        record["times"] = torch.rand(draws, generator=self.cfm_generator)
        with torch.no_grad():
            record["old_cfm"] = self.cfm_losses(record).detach().cpu().clone()
        if not torch.isfinite(record["old_cfm"]).all():
            raise FloatingPointError("Nonfinite behavior CFM loss")

    def observe(self, transition):
        if transition.get("split", "training") not in ("training", "smoke"):
            raise ValueError("Evaluation data cannot enter rollout")
        keys = ("feature", "pre_tanh", "log_prob", "value", "next_value", "reward",
                "discount", "terminal", "chain_continues", "combo_context",
                "intervention_gate", "entropy_coefficient")
        row = {key: transition[key] for key in keys}
        for key in (*LORA_ROW_KEYS, "noise", "times", "old_cfm",
                    "_archive_path", "_capture_path", "_decision_index"):
            if key in transition:
                row[key] = transition[key]
        if any(key not in row for key in LORA_ROW_KEYS):
            raise ValueError("LoRA training requires the saved native CFM context")
        self.rollout.append(_cpu(row))
        self.decisions += 1

    def lora_update_indices(self):
        if self.lora_options.get("successful_episodes_only", False):
            return successful_lora_indices(self.rollout)
        return list(range(len(self.rollout)))

    def _lora_epochs(self, advantage, eligible_indices=None):
        options = self.lora_options
        eligible = set(range(len(self.rollout)) if eligible_indices is None else eligible_indices)
        totals = dict(lora_loss=0., lora_ratio=0., lora_new_cfm=0.)
        weight = 0
        lora_grad = 0.
        for _ in range(options["epochs"]):
            order = torch.randperm(len(self.rollout), generator=self.generator).tolist()
            order = [index for index in order if index in eligible]
            batch = options["microbatch_decisions"]
            for start in range(0, len(order), batch):
                indices = order[start:start + batch]
                losses, olds, advs = [], [], []
                for i in indices:
                    row = self.rollout[i]
                    losses.append(self.cfm_losses(row))
                    olds.append(row["old_cfm"].to(self.device))
                    advs.append(advantage[i])
                loss, ratio = contract.fpo_actor_loss(
                    torch.stack(losses), torch.stack(olds), torch.stack(advs).detach(),
                    options["clip_ratio"], options["ratio_difference_clip"])
                self.lora_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                lora_grad = _clip([p for _, p in self.lora_named], options["gradient_clip_norm"])
                self.lora_optimizer.step()
                self.optimizer_calls["lora"] += 1
                self.gradient_updates += 1
                n = len(indices)
                totals["lora_loss"] += float(loss.detach()) * n
                totals["lora_ratio"] += float(ratio.mean().detach()) * n
                totals["lora_new_cfm"] += float(torch.stack(losses).detach().mean()) * n
                weight += n
        return totals, weight, lora_grad

    def update(self, archive_callback=None):
        if not self.rollout:
            return None
        eligible_indices = self.lora_update_indices()
        for row in self.rollout:
            if "old_cfm" not in row:
                # Update-time fallback covers synchronous rows collected before
                # draws_at=collection shipped; behavior weights are the weights
                # at this update round, matching FPO semantics.
                self.record_lora_draws(row)
            if archive_callback is not None:
                archive_callback(row)
        advantage, returns = self._advantages()
        features, contexts, z, gates, old_logp, beta = self._rollout_tensors()
        totals, weight, actor_grad, critic_grad = self._combo_ppo_epochs(
            features, contexts, z, gates, old_logp, beta, advantage, returns)
        lora_totals, lora_weight, lora_grad = self._lora_epochs(advantage, eligible_indices)
        count = len(self.rollout)
        eligible_count = len(eligible_indices)
        self.rollout.clear()
        self.update_rounds += 1
        return dict(
            **{k: v / weight for k, v in totals.items()},
            **{k: v / max(lora_weight, 1) for k, v in lora_totals.items()},
            rollout_decisions=count,
            lora_eligible_decisions=eligible_count,
            lora_excluded_decisions=count - eligible_count,
            lora_success_filter_enabled=int(self.lora_options.get("successful_episodes_only", False)),
            actor_gradient_norm=actor_grad, critic_gradient_norm=critic_grad,
            lora_gradient_norm=lora_grad,
            gradient_updates=self.gradient_updates, optimizer_calls=self.optimizer_calls.copy(),
            rollout_interventions=int(gates.sum().item()),
            rollout_gate_eligible=int(((contexts[:, 0] > 0) & (contexts[:, 1] == 0)).sum().item()),
            # Behavior scales were recorded per decision; report what was
            # actually deployed, not the publisher-side clock.
            noise_scale=float(contexts[:, 2].mean()),
            effective_std_mean=float(
                self.actor.log_std.clamp(-5, 1).exp().mean().detach() * contexts[:, 2].mean()),
        )

    def state_dict(self):
        state = super().state_dict()
        state["lora_state"] = {name: p.detach().cpu().clone() for name, p in self.lora_named}
        state["lora_optimizer_state"] = self.lora_optimizer.state_dict()
        state["lora_optimizer_aux"] = dict(
            sr_step=self.lora_optimizer._sr_step,
            sr_generators={str(d): g.get_state() for d, g in self.lora_optimizer._sr_gens.items()},
            master_weights=self.lora_optimizer._master)
        return state

    def load_state_dict(self, state):
        params = dict(self.lora_named)
        if set(state["lora_state"]) != set(params):
            raise ValueError("LoRA checkpoint parameter identity mismatch")
        with torch.no_grad():
            for name, value in state["lora_state"].items():
                params[name].copy_(value.to(params[name]))
        super().load_state_dict(state)
        self.lora_optimizer.load_state_dict(state["lora_optimizer_state"])
        aux = state["lora_optimizer_aux"]
        if not aux["master_weights"]:
            raise ValueError("LoRA checkpoint lacks native master weights")
        self.lora_optimizer._sr_step = aux["sr_step"]
        self.lora_optimizer._sr_gens = {}
        self.lora_optimizer._master_validated = False
        for device, rng in aux["sr_generators"].items():
            generator = torch.Generator(device=device)
            generator.set_state(rng.cpu())
            self.lora_optimizer._sr_gens[torch.device(device)] = generator

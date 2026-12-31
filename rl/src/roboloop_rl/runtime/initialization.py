"""Explicit task selection and read-only PPO actor initialization for adaptation."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import torch

from roboloop.common import read_json, sha256


def benchmark_options(config):
    task = config["task"]
    if (task["task"] != "2x5" or task["episode_max_env_steps"] != 1600
            or task["success_hold_steps"] != 20 or task["control_hz"] != 20
            or task["actions_per_decision"] != 20):
        raise ValueError("Training contract requires 2x5, 1600 steps, 20Hz and 20-step hold/chunks")
    if task["profile"] not in ("basic", "medium", "advanced"):
        raise ValueError("Unsupported randomization profile")
    if str(task["source_column"]) not in ("1", "2", "3", "4"):
        raise ValueError("Training requires an explicit source column")
    return dict(task="2x5", profile=task["profile"], source_column=str(task["source_column"]),
                strict_policy_completion=True, success_hold_steps=20, max_steps=1600)


def initialize_ppo_actor(config, arm, native, learner):
    spec = config.get("initial_policy")
    if spec is None:
        return None
    if arm != "ppo" or spec["mode"] != "actor_only_fresh_critic_optimizer":
        raise ValueError("Warm initialization supports only PPO actor with fresh critic/optimizer")
    path = Path(spec["path"])
    receipt = read_json(path / "identity.json")
    files = {str(p.relative_to(path)): sha256(p) for p in sorted(path.rglob("*"))
             if p.is_file() and p.name != "identity.json"}
    identity = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if files != receipt["files"] or receipt["sha256"] != identity or identity != spec["sha256"]:
        raise ValueError("Initialization policy snapshot identity mismatch")
    policy = read_json(path / "policy.json")
    if (policy["algorithm"] != "ppo" or policy["residual"] != config["residual"]
            or policy["native_identity"]["base_weight_sha256"] != config["base_weight_sha256"]):
        raise ValueError("Initialization actor contract or base identity differs")
    if learner.updates or learner.actor_optimizer.state or learner.critic_optimizer.state:
        raise ValueError("Initialization requires fresh optimizer state")
    native.load_bundle(path / "native")
    learner.actor.load_state_dict(torch.load(path / "residual_actor.pt",
                                            map_location=learner.device, weights_only=True), strict=True)
    return dict(policy_sha256=identity, actor_sha256=files["residual_actor.pt"],
                mode=spec["mode"], source_training_env_steps=policy["rl_env_steps"],
                source_gradient_updates=policy["rl_gradient_updates"],
                new_training_env_steps=0)

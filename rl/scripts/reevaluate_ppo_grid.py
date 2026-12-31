"""Frozen PPO policy reevaluation; no optimizer calls or checkpoint selection."""
from __future__ import annotations

import argparse
import hashlib
import json
import signal
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from roboloop_rl.contract import residual_action
from roboloop_rl.runtime.collector import (
    DecisionArchive,
    EvaluationPolicy,
    _array,
    _EvaluationEnv,
    _pixel_hash,
    transition_row,
)
from roboloop_rl.runtime.learners import PPOLearner
from roboloop_rl.runtime.native import NativeAdapter

from roboloop.common import load_yaml, read_json, sha256, use_vendor, write_json


def check_policy(snapshot, expected):
    """Read-only verification: never regenerate a historical identity receipt."""
    identity = read_json(snapshot / "identity.json")
    files = {str(p.relative_to(snapshot)): sha256(p)
             for p in sorted(snapshot.rglob("*"))
             if p.is_file() and p.name != "identity.json"}
    actual = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    if identity["files"] != files or identity["sha256"] != actual or actual != expected:
        raise ValueError("Selected PPO snapshot identity mismatch")


def summarize(rows, capacity, planned):
    counts = [r["final_placed"] for r in rows]
    return dict(
        completed_episodes=len(rows), planned_episodes=planned,
        complete=len(rows) == planned,
        strict_successes=sum(r["strict_success"] for r in rows),
        raw_final_count=sum(counts),
        capped_final_count=sum(min(max(n, 0), capacity) for n in counts),
        capacity_per_episode=capacity, completed_capacity=len(rows) * capacity,
        underfilled_episodes=sum(n < capacity for n in counts),
        overfilled_episodes=sum(n > capacity for n in counts),
        exact_count_but_failed=sum(n == capacity and not r["strict_success"] for n, r in zip(counts, rows)),
        count_distribution={str(n): counts.count(n) for n in sorted(set(counts))},
    )


class GridPolicy(EvaluationPolicy):
    """Same trained actor; remaining-time feature is normalized by this task's limit."""
    def __init__(self, *args, horizon, **kwargs):
        super().__init__(*args, **kwargs)
        self.horizon = horizon

    def act(self, observation, task=None):
        if self.chunk is None or self.index == 20:
            proposal = self.native.sample(
                observation, (self.horizon - self.steps) / self.horizon,
                task=task or self.metadata["task_instruction"],
            )
            behavior = self.learner.act(proposal["features"], deterministic=True)
            self.unit = _array(behavior["unit_residual"]).reshape(8)
            self.base = np.asarray(proposal["base_chunk"], dtype=np.float64)
            self.chunk = residual_action(self.base, self.unit, self.config["residual"]["bounds"])
            self.index = 0
            self.decision_index += 1
            self.current_record = dict(proposal=proposal, behavior=behavior, n=0)
        self.last_base = self.base[self.index]
        self.last_residual = self.chunk[self.index] - self.last_base
        action = np.r_[self.chunk[self.index], self.right_hold]
        self.index += 1
        self.steps += 1
        self.current_record["n"] += 1
        return action


class GridEnv(_EvaluationEnv):
    def __init__(self, *args, cell, expected_source, progress, **kwargs):
        super().__init__(*args, **kwargs)
        self.cell, self.expected_source, self.progress = cell, expected_source, progress

    def reset(self, *, seed, options):
        observation, info = super().reset(seed=seed, options=options)
        reference_root = self.metadata.get("paired_initial_reference_dir")
        if reference_root:
            observed = dict(scene_seed=seed, rgb_sha256=_pixel_hash(observation),
                            state=np.asarray(observation["observation.state"]).tolist())
            reference = Path(reference_root) / f"{seed}.json"
            if reference.exists():
                expected = read_json(reference)["observation"]
                matches = expected == observed
            else:
                if not self.cell.get("establish_initial_reference", False):
                    raise ValueError("Initial observation reference is missing")
                write_json(reference, dict(observation=observed, reference_cell=self.cell["key"]))
                expected, matches = observed, True
            write_json(self.capture.root / "initial_observation_audit.json",
                       dict(expected=expected, observed=observed, matches=matches))
            if not matches:
                raise ValueError("Paired initial RGB/state mismatch; checkpoint comparison blocked")
        return observation, info

    def step(self, action):
        if self.stop_requested():
            raise InterruptedError("Evaluation interrupted; partial capture retained")
        observation, reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        terminal = bool(terminated or truncated or info.get("safety_reason")
                        or self.steps >= self.cell["max_steps"])
        row = transition_row(
            self.env, info, action, self.policy.last_base, self.policy.last_residual,
            reward, 0.0, terminated, truncated, terminal, False,
            self.policy.decision_index, self.metadata["policy_version"], self.steps,
        )
        # The old collector's strict_success helper is specific to ten cookies.
        row["strict_success"] = bool(
            info["success"] and info["cookies_in_target"] == self.cell["capacity"]
            and info["cookies_in_source"] == self.expected_source and not info.get("safety_reason")
        )
        row.update(split=self.metadata["split"], reward_training_applicable=False)
        self.capture.append(row, observation)
        self.raw_pixel_hashes.append(_pixel_hash(observation))
        self.info = info
        if self.policy.index == 20 or terminal:
            self._save_decision()
        self.progress.update(episode_step=self.steps, last_step_at=time.time())
        return observation, reward, terminated, truncated, info


def self_test():
    # Includes overfill: a sum above capacity must not hide a deficient episode.
    rows = [dict(final_placed=n, strict_success=s)
            for n, s in ((11, False), (10, False), (6, False), (10, True))]
    s = summarize(rows, 10, 4)
    assert (s["raw_final_count"], s["capped_final_count"], s["strict_successes"]) == (37, 36, 1)
    assert (s["underfilled_episodes"], s["overfilled_episodes"], s["exact_count_but_failed"]) == (1, 1, 1)
    from types import SimpleNamespace
    seen = []
    native = SimpleNamespace(sample=lambda obs, remaining, task: (
        seen.append(remaining) or dict(features=np.zeros(2217), base_chunk=np.zeros((20, 8)))))
    learner = SimpleNamespace(act=lambda feature, deterministic: dict(unit_residual=np.zeros(8)))
    config = dict(residual=dict(bounds=[.03] * 7 + [.05]))
    for horizon in (1600, 3200):
        p = GridPolicy(native, learner, config, dict(policy_version="test", task_instruction="test"),
                       910000, None, horizon=horizon)
        p.right_hold = np.zeros(8)
        p.steps = horizon - 20
        assert p.act(None).shape == (16,)
        assert seen[-1] == 20 / horizon
    # Exact 2x5 action equivalence with the historical evaluation adapter.
    old = EvaluationPolicy(native, learner, config,
                           dict(algorithm="ppo", policy_version="test", task_instruction="test"), 910000, None)
    new = GridPolicy(native, learner, config,
                     dict(algorithm="ppo", policy_version="test", task_instruction="test"), 910000, None, horizon=1600)
    old.right_hold = new.right_hold = np.arange(8)
    for _ in range(45):
        np.testing.assert_array_equal(old.act(None), new.act(None))
    import tempfile
    from unittest.mock import patch
    with tempfile.TemporaryDirectory() as temporary:
        grid = GridEnv.__new__(GridEnv)
        grid.metadata = dict(paired_initial_reference_dir=str(Path(temporary) / "references"))
        grid.cell = dict(key="initial", establish_initial_reference=True)
        grid.capture = SimpleNamespace(root=Path(temporary))
        observation = {"observation.state": np.zeros(16)}
        for camera in ("front", "left_wrist", "right_wrist"):
            observation[f"observation.images.{camera}"] = np.zeros((2, 2, 3), dtype=np.uint8)
        with patch.object(_EvaluationEnv, "reset", return_value=(observation, {})):
            grid.reset(seed=42000, options={})
            grid.cell = dict(key="later", establish_initial_reference=False)
            grid.reset(seed=42000, options={})
            observation["observation.images.front"][0, 0, 0] = 1
            try:
                grid.reset(seed=42000, options={})
            except ValueError as error:
                assert "mismatch" in str(error)
            else:
                raise AssertionError("Changed initial RGB was accepted")
            try:
                grid.reset(seed=42001, options={})
            except ValueError as error:
                assert "reference is missing" in str(error)
            else:
                raise AssertionError("Missing initial reference was accepted")
    print("Grid metrics, horizon, adapter and paired-observation checks passed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path)
    parser.add_argument("--cell")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    package = args.package.resolve()
    plan = read_json(package / "experiment.json")
    cell = next(c for c in plan["cells"] if c["key"] == args.cell)
    protocol_hash = sha256(package / "experiment.json")
    manifest = read_json(package / "manifest.json")
    for relative, expected in manifest["files"].items():
        if sha256(package / relative) != expected:
            raise ValueError(f"Frozen package changed: {relative}")
    snapshot = package / cell.get("policy_path", "policy")
    policy_identity = cell.get("policy_sha256", plan.get("policy_sha256"))
    check_policy(snapshot, policy_identity)
    config = load_yaml(package / "training_protocol.yaml")
    if sha256(package / "training_protocol.yaml") != plan["training_protocol_sha256"]:
        raise ValueError("Training configuration changed")
    if config["base_weight_sha256"] != plan["base_weight_sha256"]:
        raise ValueError("Base checkpoint identity differs")
    if args.validate_only:
        print("Package, training protocol and selected policy verified:", args.cell)
        return
    use_vendor()
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
    from a3_dual_arm_sim.workflows.diagnostics import EpisodeDiagnostic
    output = package / "runs" / args.cell
    output.mkdir(parents=True, exist_ok=True)
    if (output / "progress.json").exists():
        raise FileExistsError("Use a new output attempt; do not overwrite evaluation")
    progress = dict(status="loading", cell=cell, policy_sha256=policy_identity,
                    protocol_sha256=protocol_hash, completed_episodes=0, episode_step=0)
    stop, done = threading.Event(), threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    signal.signal(signal.SIGINT, lambda *_: stop.set())

    def heartbeat():
        while not done.is_set():
            write_json(output / "progress.json", dict(progress, heartbeat=time.time()))
            done.wait(10)

    thread = threading.Thread(target=heartbeat, daemon=True)
    thread.start()
    rows = []
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        native = NativeAdapter(config, "ppo")
        native.load_bundle(snapshot / "native")
        learner = PPOLearner(config, seed=20261107, device="cuda:0")
        learner.actor.load_state_dict(torch.load(snapshot / "residual_actor.pt", map_location="cuda:0", weights_only=True))
        learner.actor.eval().requires_grad_(False)
        learner.policy_version = policy_identity
        write_json(output / "loaded_policy.json", dict(
            policy_sha256=policy_identity, native_identity=native.identity,
            residual_actor_sha256=sha256(snapshot / "residual_actor.pt"), training_updates_performed=0,
        ))
        for index, scene in enumerate(plan["scene_seeds"]):
            if stop.is_set():
                raise InterruptedError("Evaluation stopped at episode boundary")
            progress.update(status="evaluating", scene_seed=scene, episode_step=0)
            benchmark = make_cookie_benchmark(
                task=cell["task"], profile=cell["profile"], source_column="1",
                prompt_style=cell["prompt_style"], first_grasp=cell.get("first_grasp"),
                strict_policy_completion=True, success_hold_steps=20, max_steps=cell["max_steps"],
            )
            noise_seed = plan["noise_seed_base"] + index
            metadata = dict(
                run_id=plan["experiment_id"], algorithm="ppo", split=plan.get("evaluation_split", "final"),
                policy_version=policy_identity, base_weight_sha256=plan["base_weight_sha256"],
                protocol_sha256=protocol_hash, scene_seed=scene, policy_noise_seed=noise_seed,
                task_instruction=benchmark._episode_task(1, scene), cell=cell,
                reward_training_applicable=False, learner_seed=20261107,
            )
            if plan.get("paired_initial_observation_check"):
                metadata["paired_initial_reference_dir"] = str(package / "initial_observation_references")
            archive = DecisionArchive(output / "decisions" / str(scene))
            policy = GridPolicy(native, learner, config, metadata, noise_seed, archive,
                                horizon=cell["max_steps"])
            env = benchmark.create_env(render_cameras=True)
            wrapped = GridEnv(
                env, policy, config, metadata, output / "trajectories" / str(scene),
                stop_requested=stop.is_set, cell=cell, progress=progress,
                expected_source=len(benchmark.config.cookie_transfer.cookie_source_positions_m) - cell["capacity"],
            )
            try:
                diagnostic = EpisodeDiagnostic(output / "diagnostics" / str(scene), fps=20)
                try:
                    score = benchmark.run_episode(policy, scene, episode_idx=index + 1,
                                                  env=wrapped, diagnostic=diagnostic)
                    wrapped.finish(True, "strict_success" if score.success else "policy_failure")
                finally:
                    diagnostic.close()
                result = dict(
                    seed=scene, completed=True, strict_success=bool(score.success),
                    final_placed=int(score.cookies_in_target), steps=int(score.steps),
                    policy_version=policy_identity, protocol_sha256=protocol_hash,
                    cell=cell, score=score.to_dict(), capture_path=str(wrapped.capture.root),
                )
                write_json(output / "episodes" / str(scene) / "result.json", result)
                rows.append(result)
                write_json(output / "summary.json", summarize(rows, cell["capacity"], len(plan["scene_seeds"])))
                progress["completed_episodes"] = len(rows)
                print(json.dumps(dict(seed=scene, success=score.success, final_placed=score.cookies_in_target)), flush=True)
            except BaseException:
                wrapped.finish(False, "infrastructure_error")
                raise
            finally:
                env.close()
        check_policy(snapshot, policy_identity)
        progress["status"] = "completed"
    except BaseException as error:
        progress.update(status="failed", error=str(error), traceback=traceback.format_exc())
        raise
    finally:
        done.set()
        thread.join()
        write_json(output / "progress.json", dict(progress, heartbeat=time.time()))


if __name__ == "__main__":
    main()

"""Synchronous physical-step collection and native-scored evaluation adapters."""

from __future__ import annotations

import hashlib
import json
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from roboloop.common import read_json, sha256, write_json
from roboloop.evaluation import summarize
from roboloop_rl.capture import CAMERAS, EpisodeCapture
from roboloop_rl.contract import discount_chunk, residual_action, shaped_reward, strict_success
from roboloop_rl.runtime.initialization import benchmark_options

COMBO_AUDIT_KEYS = ("intervention_gate", "gate_probability", "gate_eligible", "budget_before",
                    "cooldown_before", "noise_scale", "entropy_coefficient", "effective_std")


def reset_options(benchmark, seed):
    """The reset mapping constructed by native EpisodeExecution.run_episode."""
    return dict(
        randomize_cookies=benchmark.randomize_cookies,
        randomize_boxes=benchmark.randomize_boxes,
        randomize_source_bin=benchmark.randomize_boxes,
        randomize_target_bin=benchmark.randomize_boxes,
        source_bin_noise_m=benchmark.source_bin_noise_m,
        target_bin_noise_m=benchmark.target_bin_noise_m,
        target_bin_yaw_noise_rad=benchmark.target_bin_yaw_noise_rad,
        randomization_profile=benchmark.profile or "basic",
        appearance_seed=int(seed),
        randomization_settings=benchmark.randomization_settings,
    )


def training_noise_seed(learner_seed, episode_index):
    """Shared deterministic derivation, independent of all optimizer generators."""
    return int(np.random.SeedSequence([int(learner_seed), int(episode_index), 0x524C]).generate_state(1)[0])


def _plain(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, np.ndarray):
        return value.copy()
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return type(value)(_plain(v) for v in value)
    return value


def _array(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _pixel_hash(observation):
    rgb = np.stack([np.asarray(observation[f"observation.images.{camera}"]) for camera in CAMERAS])
    return hashlib.sha256(rgb.tobytes(order="C")).hexdigest()


def _save_pixel_hashes(capture, hashes):
    if len(hashes) != capture.frame_count:
        raise ValueError("Raw pixel audit and captured observation frames disagree")
    path = capture.root / "pixel_hashes.json"
    if path.exists():
        raise FileExistsError("Refusing to overwrite immutable source pixel hashes")
    write_json(path, dict(algorithm="sha256", layout="camera,height,width,channel",
                          cameras=list(CAMERAS), frame_hashes=hashes))
    return sha256(path)


def _renderer_identity(native, env):
    if hasattr(native, "flow_model"):
        from .native import verify_renderer
        return verify_renderer(env)
    return dict(renderer="fake_environment_integration_test")


class DecisionArchive:
    """Immutable decision tensor files, linked into the capture manifest at close."""

    def __init__(self, root):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.records = []

    def append(self, index, record):
        path = self.root / f"decision_{index:06d}.pt"
        temp = path.with_suffix(".pt.tmp")
        with temp.open("xb") as stream:
            torch.save(_plain(record), stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp, path)
        item = dict(decision_index=index, file=path.name, sha256=sha256(path), n=int(record["n"]))
        self.records.append(item)
        with (self.root / "decisions.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return item

    def finish(self):
        path = self.root / "manifest.json"
        write_json(path, dict(decisions=self.records, records_sha256=sha256(self.root / "decisions.jsonl")
                             if self.records else None))
        return path


class SynchronousCollector:
    """One environment and one native context; no background or dropped frames.

    ``native.sample(obs, remaining_time, task)`` returns base_chunk, features,
    value_features and payload. A successor native proposal is cached, whereas
    the residual is sampled only when that proposal is actually executed.
    """

    def __init__(self, env, native, learner, config, capture_root, decision_root, metadata,
                 *, benchmark=None):
        self.env, self.native, self.learner, self.config = env, native, learner, config
        self.capture_root, self.decision_root = Path(capture_root), Path(decision_root)
        self.metadata = dict(metadata)
        self.benchmark = benchmark
        self.total_env_steps = 0
        self.env_steps = 0
        self.episode_done = True
        self.capture = None
        self.cached = None
        self.decision_index = 0
        self.capture_seconds = 0.0
        self.env_seconds = 0.0
        self.sample_seconds = 0.0

    def reset(self, scene_seed, noise_seed, *, options=None):
        if self.capture is not None and not self.capture.closed:
            raise ValueError("Finish the current episode before resetting")
        if options is None:
            if self.benchmark is None:
                raise ValueError("Reset requires native benchmark or its exact reset options")
            options = reset_options(self.benchmark, scene_seed)
        self.observation, self.info = self.env.reset(seed=int(scene_seed), options=options)
        self.native.bind_env(self.env)
        self.native.reset(int(noise_seed))
        if hasattr(self.learner, "reset_episode"):
            self.learner.reset_episode()
        self.right_hold = np.asarray(self.env.current_joint_action, dtype=np.float64)[8:].copy()
        if self.right_hold.shape != (8,) or not np.isfinite(self.right_hold).all():
            raise ValueError("Reset must provide the real finite right-arm hold target")
        self.cached = None
        self.env_steps = self.decision_index = 0
        self.episode_done = False
        self.attempt = f"{int(scene_seed)}_{uuid.uuid4().hex}"
        self.archive = DecisionArchive(self.decision_root / self.attempt)
        if self.benchmark is not None:
            from a3_dual_arm_sim.sim.randomization import choose_column
            column = (choose_column(self.benchmark.source_column, int(scene_seed))
                      if self.benchmark.source_column is not None else None)
            self.metadata["task_instruction"] = self.benchmark._episode_task(column, int(scene_seed))
        metadata = dict(self.metadata, scene_seed=int(scene_seed), policy_noise_seed=int(noise_seed),
                        reset_options=options, randomization=getattr(self.env, "randomization_metadata", {}),
                        episode_attempt=self.attempt, decisions_path=str(self.archive.root.resolve()),
                        renderer=_renderer_identity(self.native, self.env))
        self.capture = EpisodeCapture(self.capture_root / self.attempt, metadata)
        self.capture.begin(self.observation)
        self.raw_pixel_hashes = [_pixel_hash(self.observation)]
        return self.observation

    def _sample(self):
        start = time.perf_counter()
        decision = self.native.sample(self.observation,
                                      (self.config["task"]["episode_max_env_steps"] - self.env_steps)
                                      / self.config["task"]["episode_max_env_steps"],
                                      task=self.metadata["task_instruction"])
        self.sample_seconds += time.perf_counter() - start
        if np.asarray(decision["base_chunk"]).shape != (20, 8):
            raise ValueError("Native decision must provide all 20 left-arm proposals")
        return decision

    def _behavior(self, proposal, deterministic=False):
        arm = self.metadata["algorithm"]
        if self.learner is not None and arm in ("sac", "ppo", "residual_sac", "residual_ppo"):
            return self.learner.act(proposal["features"], deterministic=deterministic)
        value = (self.learner.value(proposal["value_features"])
                 if self.learner is not None else 0.0)
        return dict(unit_residual=np.zeros(8), value=value)

    def step(self, remaining_budget):
        try:
            return self._step(remaining_budget)
        except BaseException as exc:
            self.episode_done = True
            try:
                self.finish(completed=False, outcome=f"error:{type(exc).__name__}")
            except BaseException as flush_error:
                if self.capture is not None:
                    write_json(self.capture.root / "flush_error.json", dict(error=repr(flush_error)))
            raise

    def _step(self, remaining_budget):
        if self.episode_done or remaining_budget <= 0:
            raise ValueError("Collection requires an active episode and positive remaining budget")
        proposal = self.cached if self.cached is not None else self._sample()
        self.cached = None
        behavior = self._behavior(proposal)
        unit = _array(behavior["unit_residual"]).reshape(8)
        base = np.asarray(proposal["base_chunk"], dtype=np.float64)
        chunk = residual_action(base, unit, self.config["residual"]["bounds"])
        rewards = []
        terminal = cut = False
        version = str(getattr(self.learner, "policy_version", self.metadata["policy_version"]))
        if self.learner is not None and not hasattr(self.learner, "policy_version"):
            version += f":update{getattr(self.learner, 'gradient_updates', 0)}"
        try:
            limit = min(20, int(remaining_budget),
                        self.config["task"]["episode_max_env_steps"] - self.env_steps)
            for j in range(limit):
                requested = np.r_[chunk[j], self.right_hold]
                previous_placed = int(self.info["cookies_in_target"])
                start = time.perf_counter()
                next_obs, native_reward, terminated, truncated, info = self.env.step(requested)
                self.env_seconds += time.perf_counter() - start
                self.env_steps += 1
                self.total_env_steps += 1
                terminal = bool(terminated or truncated or info.get("safety_reason") or
                                self.env_steps >= self.config["task"]["episode_max_env_steps"])
                cut = bool(j + 1 == remaining_budget and not terminal)
                reward = shaped_reward(previous_placed, info["cookies_in_target"],
                                       success=strict_success(info), safety=bool(info.get("safety_reason")),
                                       terminal=terminal, config=self.config["reward"])
                rewards.append(reward)
                row = transition_row(self.env, info, requested, base[j], chunk[j] - base[j],
                                     native_reward, reward, terminated, truncated, terminal, cut,
                                     self.decision_index, version, self.env_steps)
                row["split"] = self.metadata["split"]
                row.update({k: behavior[k] for k in COMBO_AUDIT_KEYS if k in behavior})
                start = time.perf_counter()
                raw_pixel_hash = _pixel_hash(next_obs)
                self.capture.append(row, next_obs)
                self.raw_pixel_hashes.append(raw_pixel_hash)
                self.capture_seconds += time.perf_counter() - start
                self.observation, self.info = next_obs, info
                if terminal or cut:
                    break
            reward, discount = discount_chunk(rewards, self.config["reward"]["frame_discount"])
            if hasattr(self.learner, "advance_env_steps"):
                self.learner.advance_env_steps(len(rewards))
            # A collector cut bootstraps from the actual successor without env.step.
            if not terminal:
                self.cached = self._sample()
            feature = proposal.get("value_features") if self.metadata["algorithm"] == "fpo" else proposal.get("features")
            next_feature = np.zeros_like(_array(feature)) if terminal else (self.cached.get("value_features")
                           if self.metadata["algorithm"] == "fpo" else self.cached.get("features"))
            if self.learner is not None and hasattr(self.learner, "value"):
                next_value = 0.0 if terminal else self.learner.value(next_feature)
            else:
                next_value = 0.0
            record = dict(feature=feature, next_feature=next_feature, action=unit,
                          unit_residual=unit, reward=reward, discount=discount, terminal=terminal,
                          chain_continues=not (terminal or cut), n=len(rewards),
                          collector_cut=cut, policy_version=version, base_chunk=base,
                          next_value=next_value, **{k: v for k, v in behavior.items() if k != "unit_residual"})
            payload = dict(proposal.get("payload", {}))
            if self.metadata["algorithm"] != "fpo" and "action" in payload:
                payload["native_action"] = payload.pop("action")
            if "noise" in payload:
                payload["native_noise"] = payload.pop("noise")
            record.update(payload)
            record.update(split=self.metadata["split"], _capture_path=str(self.capture.root.resolve()),
                          _archive_path=str((self.archive.root / f"decision_{self.decision_index:06d}.pt").resolve()),
                          _decision_index=self.decision_index,
                          policy_snapshot_path=str(getattr(self.learner, "policy_snapshot_path", "")))
            if self.metadata["algorithm"] == "fpo" and "action" not in proposal.get("payload", {}):
                raise ValueError("FPO decision must contain the original unclipped latent action")
            if getattr(self.learner, "record_lora_draws", None) is not None \
                    and self.learner.lora_options.get("draws_at", "collection") == "collection":
                self.learner.record_lora_draws(record)
            self.archive.append(self.decision_index, record)
            self.decision_index += 1
            if terminal or cut:
                self.episode_done = True
                self.finish(completed=terminal, outcome=("strict_success" if strict_success(self.info)
                            else "safety_failure" if self.info.get("safety_reason")
                            else "task_terminal" if terminal else "budget_cut"))
            return record
        except BaseException as exc:
            self.episode_done = True
            try:
                self.finish(completed=False, outcome=f"error:{type(exc).__name__}")
            except BaseException as flush_error:
                write_json(self.capture.root / "flush_error.json", dict(error=repr(flush_error)))
            raise

    def finish(self, *, completed=False, outcome="interrupted"):
        if self.capture is None or self.capture.closed:
            return
        decisions_manifest = self.archive.finish()
        pixels_sha256 = _save_pixel_hashes(self.capture, self.raw_pixel_hashes)
        receipt = self.capture.finish(completed=completed, outcome=outcome)
        receipt.update(decisions_manifest_path=str(decisions_manifest.resolve()),
                       decisions_manifest_sha256=sha256(decisions_manifest),
                       raw_pixel_hashes_file="pixel_hashes.json", raw_pixel_hashes_sha256=pixels_sha256)
        write_json(self.capture.root / "capture_manifest.json", receipt)
        return receipt


def transition_row(env, info, requested, base, residual, native_reward, reward, terminated,
                   truncated, terminal, cut, decision_index, policy_version, env_steps):
    return dict(decision_index=decision_index, policy_version=policy_version,
                base_action_left=base, residual_action_left=residual,
                requested_action=requested, applied_action=np.asarray(info["applied_action"]),
                reward_native=float(native_reward), reward_training=float(reward),
                terminated=bool(terminated), truncated=bool(truncated), task_terminal=terminal,
                collector_cut=cut, strict_success=strict_success(info),
                cookies_in_target=int(info["cookies_in_target"]),
                cookies_in_source=int(info["cookies_in_source"]),
                success_hold_count=int(info.get("success_hold_count", 0)),
                safety_reason=info.get("safety_reason"),
                time=float(getattr(getattr(env, "data", None), "time", env_steps / 20)))


def persist_cfm_draws(row):
    """Attach fixed behavior draws without mutating the original decision archive."""
    source = Path(row["_archive_path"])
    path = source.with_name(source.stem + "_cfm.pt")
    with path.open("xb") as stream:
        torch.save(_plain(dict(noise=row["noise"], times=row["times"], old_cfm=row["old_cfm"],
                               n=row["n"], source_decision_sha256=sha256(source))), stream)
        stream.flush()
        os.fsync(stream.fileno())
    manifest_path = source.parent / "cfm_manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else dict(archives=[])
    manifest["archives"].append(dict(decision_index=row["_decision_index"], file=path.name,
                                      sha256=sha256(path), source_file=source.name,
                                      source_sha256=sha256(source)))
    write_json(manifest_path, manifest)
    capture_path = Path(row["_capture_path"]) / "capture_manifest.json"
    capture = read_json(capture_path)
    capture.update(cfm_manifest_path=str(manifest_path.resolve()),
                   cfm_manifest_sha256=sha256(manifest_path))
    write_json(capture_path, capture)


def verify_capture(root, *, expected_rgb=None):
    """Read every byte archive and transition, including decision integrity links."""
    root = Path(root)
    manifest, metadata = read_json(root / "capture_manifest.json"), read_json(root / "metadata.json")
    if manifest["metadata_sha256"] != sha256(root / "metadata.json"):
        raise ValueError("Capture metadata hash mismatch")
    if manifest["transitions_sha256"] != sha256(root / "transitions.jsonl"):
        raise ValueError("Capture transition hash mismatch")
    frames = []
    for item in manifest["archives"]:
        path = root / item["file"]
        if sha256(path) != item["sha256"]:
            raise ValueError("Frame archive hash mismatch")
        with np.load(path, allow_pickle=False) as archive:
            rgb, indices = archive["rgb"], archive["frame_index"]
            if rgb.dtype != np.uint8 or rgb.shape != (item["count"], len(CAMERAS), 256, 256, 3):
                raise ValueError("Invalid captured RGB")
            np.testing.assert_array_equal(indices, np.arange(len(frames), len(frames) + len(rgb)))
            frames.extend(rgb.copy())
    rows = [json.loads(line) for line in (root / "transitions.jsonl").read_text().splitlines()]
    if len(rows) != manifest["env_steps"] or len(frames) != len(rows) + 1:
        raise ValueError("Capture must have exactly T+1 frames")
    if "raw_pixel_hashes_file" in manifest:
        path = root / manifest["raw_pixel_hashes_file"]
        if sha256(path) != manifest["raw_pixel_hashes_sha256"]:
            raise ValueError("Source pixel hash manifest mismatch")
        raw_hashes = read_json(path)["frame_hashes"]
        decoded_hashes = [hashlib.sha256(frame.tobytes(order="C")).hexdigest() for frame in frames]
        if decoded_hashes != raw_hashes:
            raise ValueError("NPZ pixels did not round-trip the actor's raw environment RGB")
    for index, row in enumerate(rows):
        if (row["step"], row["observation_frame"], row["next_observation_frame"]) != (index + 1, index, index + 1):
            raise ValueError("Transition/frame alignment mismatch")
        for key in ("requested_action", "applied_action", "observation_state", "next_observation_state",
                    "base_action_left", "residual_action_left", "reward_native", "reward_training", "time"):
            if not np.isfinite(np.asarray(row[key], dtype=float)).all():
                raise ValueError(f"Nonfinite capture field {key}")
        if index and row["observation_state"] != rows[index - 1]["next_observation_state"]:
            raise ValueError("Observation state crosses an episode boundary")
        if index and row["time"] <= rows[index - 1]["time"]:
            raise ValueError("Simulator timestamps cannot be aligned")
        np.testing.assert_allclose(np.asarray(row["requested_action"])[:8],
                                   np.asarray(row["base_action_left"]) + row["residual_action_left"], rtol=0, atol=1e-12)
    if manifest["training_eligible"] != (metadata["split"] == "training"):
        raise ValueError("Invalid dataset split eligibility")
    if expected_rgb is not None:
        np.testing.assert_array_equal(np.stack(frames), expected_rgb)
    if "decisions_manifest_path" in manifest:
        path = Path(manifest["decisions_manifest_path"])
        if sha256(path) != manifest["decisions_manifest_sha256"]:
            raise ValueError("Decision manifest hash mismatch")
        decision_manifest = read_json(path)
        if decision_manifest["decisions"]:
            if sha256(path.parent / "decisions.jsonl") != decision_manifest["records_sha256"]:
                raise ValueError("Decision records hash mismatch")
        for item in decision_manifest["decisions"]:
            if sha256(path.parent / item["file"]) != item["sha256"]:
                raise ValueError("Decision tensor hash mismatch")
            record = torch.load(path.parent / item["file"], map_location="cpu", weights_only=False)
            proposal = record.get("proposal", record)
            aligned = [row for row in rows if row["decision_index"] == item["decision_index"]]
            if len(aligned) != item["n"]:
                raise ValueError("Decision executed length does not match transition rows")
            for offset, row in enumerate(aligned):
                np.testing.assert_array_equal(row["base_action_left"], _array(proposal["base_chunk"])[offset])
                if row["policy_version"] != record.get("policy_version", metadata["policy_version"]):
                    raise ValueError("Decision policy version does not match transition")
        if manifest["completed"] and sum(x["n"] for x in decision_manifest["decisions"]) != len(rows):
            raise ValueError("Decision/transition action alignment mismatch")
    if "cfm_manifest_path" in manifest:
        path = Path(manifest["cfm_manifest_path"])
        if sha256(path) != manifest["cfm_manifest_sha256"]:
            raise ValueError("Fixed CFM manifest hash mismatch")
        for item in read_json(path)["archives"]:
            if sha256(path.parent / item["file"]) != item["sha256"] or sha256(path.parent / item["source_file"]) != item["source_sha256"]:
                raise ValueError("Fixed CFM archive/source hash mismatch")
    return dict(env_steps=len(rows), frames=len(frames), completed=manifest["completed"],
                training_eligible=manifest["training_eligible"],
                bytes=sum(p.stat().st_size for p in root.iterdir() if p.is_file()))


class EvaluationPolicy:
    """Queued actions for native run_episode, with one native sample per decision."""

    action_mode = "joint_position"

    def __init__(self, native, learner, config, metadata, noise_seed, archive):
        self.native, self.learner, self.config = native, learner, config
        self.metadata, self.noise_seed, self.archive = metadata, noise_seed, archive
        self.name = metadata["policy_version"]
        self.steps = 0
        self.index = 0
        self.chunk = None
        self.decision_index = -1

    def bind_env(self, env):
        self.env = env
        self.native.bind_env(env)
        self.right_hold = np.asarray(env.current_joint_action)[8:].copy()

    def reset(self, context=None):
        self.native.reset(self.noise_seed)
        if hasattr(self.learner, "reset_episode"):
            self.learner.reset_episode()
        self.steps = self.index = 0
        self.chunk = None
        self.decision_index = -1

    def act(self, observation, task=None):
        if self.chunk is None or self.index == 20:
            proposal = self.native.sample(observation, (1600 - self.steps) / 1600,
                                          task=task or self.metadata["task_instruction"])
            behavior = (self.learner.act(proposal["features"], deterministic=True)
                        if self.learner is not None and self.metadata["algorithm"] != "fpo"
                        else dict(unit_residual=np.zeros(8)))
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


class _EvaluationEnv:
    """Capture the real step tuple that native scoring intentionally ignores."""

    def __init__(self, env, policy, config, metadata, capture_path, stop_requested=None):
        self.env, self.policy, self.config, self.metadata = env, policy, config, metadata
        self.capture_path = capture_path
        self.capture = None
        self.steps = 0
        self.saved_decision = -1
        self.stop_requested = stop_requested

    def __getattr__(self, key):
        return getattr(self.env, key)

    def reset(self, *, seed, options):
        observation, self.info = self.env.reset(seed=seed, options=options)
        metadata = dict(self.metadata, scene_seed=seed, reset_options=options,
                        randomization=getattr(self.env, "randomization_metadata", {}),
                        decisions_path=str(self.policy.archive.root.resolve()),
                        renderer=_renderer_identity(self.policy.native, self.env))
        self.capture = EpisodeCapture(self.capture_path, metadata)
        self.capture.begin(observation)
        self.raw_pixel_hashes = [_pixel_hash(observation)]
        return observation, self.info

    def _save_decision(self):
        if self.policy.decision_index > self.saved_decision:
            self.policy.archive.append(self.policy.decision_index, self.policy.current_record)
            self.saved_decision = self.policy.decision_index

    def step(self, action):
        if self.stop_requested is not None and self.stop_requested():
            raise InterruptedError("Final evaluation stopped by supervisor; partial capture preserved")
        observation, native_reward, terminated, truncated, info = self.env.step(action)
        self.steps += 1
        terminal = bool(terminated or truncated or info.get("safety_reason") or self.steps >= 1600)
        reward = shaped_reward(self.info["cookies_in_target"], info["cookies_in_target"],
                               success=strict_success(info), safety=bool(info.get("safety_reason")),
                               terminal=terminal, config=self.config["reward"])
        row = transition_row(self.env, info, action, self.policy.last_base, self.policy.last_residual,
                             native_reward, reward, terminated, truncated, terminal, False,
                             self.policy.decision_index, self.metadata["policy_version"], self.steps)
        row["split"] = self.metadata["split"]
        behavior = self.policy.current_record["behavior"]
        row.update({k: behavior[k] for k in COMBO_AUDIT_KEYS if k in behavior})
        raw_pixel_hash = _pixel_hash(observation)
        self.capture.append(row, observation)
        self.raw_pixel_hashes.append(raw_pixel_hash)
        self.info = info
        if self.policy.index == 20 or terminal:
            self._save_decision()
        return observation, native_reward, terminated, truncated, info

    def finish(self, completed, outcome):
        if self.capture is None or self.capture.closed:
            return
        if hasattr(self.policy, "current_record"):
            self._save_decision()
        path = self.policy.archive.finish()
        pixels_sha256 = _save_pixel_hashes(self.capture, self.raw_pixel_hashes)
        receipt = self.capture.finish(completed=completed, outcome=outcome)
        receipt.update(decisions_manifest_path=str(path.resolve()), decisions_manifest_sha256=sha256(path),
                       raw_pixel_hashes_file="pixel_hashes.json", raw_pixel_hashes_sha256=pixels_sha256)
        write_json(self.capture.root / "capture_manifest.json", receipt)


def evaluate_native(config, native, learner, output, metadata, *, benchmark_factory=None, stop_requested=None):
    """Evaluate the exact registered scene set through native completion/scoring."""
    using_default_factory = benchmark_factory is None
    if benchmark_factory is None:
        from roboloop.common import use_vendor
        use_vendor()
        from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
        benchmark_factory = make_cookie_benchmark
    output = Path(output)
    scenes = list(config["scene_seeds"]["final"])
    if len(scenes) != 20 or scenes != list(range(41000, 41020)):
        raise ValueError("Final evaluation requires exactly the 20 registered paired scenes")
    for scene in scenes:
        if stop_requested is not None and stop_requested():
            raise InterruptedError("Evaluation stopped at episode boundary")
        dest = output / "episodes" / str(scene)
        result_path = dest / "result.json"
        if result_path.exists():
            previous = read_json(result_path)
            if previous.get("policy_version") != metadata["policy_version"]:
                raise ValueError("Evaluation policy identity mismatch")
            continue
        benchmark = benchmark_factory(**benchmark_options(config))
        if using_default_factory and config["resources"].get("collector_environment_process"):
            from roboloop_rl.runtime.process_env import ProcessEnv
            env = ProcessEnv(benchmark_options(config),
                             timeout_seconds=float(config["resources"].get(
                                 "renderer_rpc_timeout_seconds", 60)),
                             log_path=output / f"renderer_{scene}.log")
        else:
            env = benchmark.create_env(render_cameras=True)
        attempt = f"{scene}_{uuid.uuid4().hex}"
        archive = DecisionArchive(output / "decisions" / attempt)
        noise_seed = int(config["evaluation"]["policy_noise_seed_base"] + scene - 41000)
        episode_metadata = dict(metadata, scene_seed=scene, policy_noise_seed=noise_seed,
                                episode_attempt=attempt, split=("frozen_control" if metadata["algorithm"] == "frozen_control" else "final"))
        policy = EvaluationPolicy(native, learner, config, episode_metadata, noise_seed, archive)
        wrapped = _EvaluationEnv(env, policy, config, episode_metadata, output / "trajectories" / attempt,
                                 stop_requested=stop_requested)
        try:
            score = benchmark.run_episode(policy, scene, env=wrapped)
            wrapped.finish(True, "strict_success" if score.success else "policy_failure")
            write_json(result_path, dict(seed=scene, completed=True, strict_success=bool(score.success),
                                        final_placed=int(score.cookies_in_target), steps=int(score.steps),
                                        policy_version=metadata["policy_version"],
                                        protocol_sha256=metadata["protocol_sha256"], score=score.to_dict(),
                                        capture_path=str(wrapped.capture.root.resolve()), time=time.time()))
        except BaseException:
            wrapped.finish(False, "infrastructure_error")
            raise
        finally:
            env.close()
    results = [read_json(output / "episodes" / str(scene) / "result.json") for scene in scenes]
    if [x["seed"] for x in results] != scenes or any(x["policy_version"] != metadata["policy_version"] for x in results):
        raise ValueError("Final score membership or policy identity mismatch")
    summary = dict(summarize(results), policy_version=metadata["policy_version"], scene_seeds=scenes,
                   protocol_sha256=metadata["protocol_sha256"])
    write_json(output / "summary.json", summary)
    return summary

"""Filesystem-synchronized fleet collection for the combo LoRA arm.

One learner process owns the optimizer; K collector processes each own one
environment plus their own native model copy and residual actor. Collectors
publish immutable per-episode receipts into ``fleet/inbox`` and reload the
newest published policy snapshot at every reset. The learner ingests whole
episodes, so PPO still updates only at episode boundaries. Every decision
row carries the policy version, combo context and fixed CFM draws recorded at
act time; the behavior likelihood and behavior CFM are therefore exact per
decision even though the rollout mixes policy versions.

Schedule clocks are per-collector: each collector's combo schedule fraction is
its own executed steps over its assigned slice, so all collectors anneal in
the same phase while the fleet executes.
"""

from __future__ import annotations

import copy
import faulthandler
import json
import os
import signal
import subprocess
import sys
import threading
import time
import traceback
import uuid
from pathlib import Path

import numpy as np
import torch

from roboloop.common import process_lock, read_json, sha256, write_json
from roboloop_rl.runtime.collector import (
    SynchronousCollector,
    persist_cfm_draws,
    training_noise_seed,
)
from roboloop_rl.runtime.initialization import benchmark_options, initialize_ppo_actor
from roboloop_rl.runtime.native import NativeAdapter, verify_renderer
from roboloop_rl.runtime.ppo_lora import ComboLoRALearner
from roboloop_rl.runtime.protocol import initialize_protocol
from roboloop_rl.runtime.supervisor import resources, source_environment


def _learner_for_fleet(config, native):
    from roboloop_rl.runtime.worker import learner_for
    return learner_for("ppo", config, native)


def fleet_paths(base):
    fleet = Path(base) / "fleet"
    return dict(fleet=fleet, inbox=fleet / "inbox", latest=fleet / "latest.json",
                stop=fleet / "STOP", collectors=fleet)


def collector_slices(config):
    """Exact per-collector env-step budgets; last collector takes the remainder."""
    total = int(config["budget"]["training_env_steps_per_run"])
    count = int(config["resources"]["collector_processes"])
    if count < 1 or total < count:
        raise ValueError("Fleet requires at least one step per collector")
    slices = [total // count] * count
    slices[-1] += total - sum(slices)
    return slices


def scene_for_episode(config, collector_index, local_episode):
    """Globally disjoint training scenes: collector i owns episodes i, i+K, ..."""
    count = int(config["resources"]["collector_processes"])
    scenes = config["scene_seeds"]
    global_index = int(collector_index) + count * int(local_episode)
    return int(scenes["training_start"] + global_index % int(scenes["training_count"])), global_index


def read_receipts(inbox):
    inbox = Path(inbox)
    receipts = []
    if inbox.is_dir():
        for path in sorted(inbox.glob("c*_e*.json")):
            receipt = read_json(path)
            receipt["_path"] = path
            receipts.append(receipt)
    return receipts


def publish_latest(fleet, snapshot, identity):
    """Advertise a policy snapshot; collectors verify the small deployable files."""
    snapshot = Path(snapshot)
    names = ["residual_actor.pt", "combo_policy.pt", "native/lora.safetensors"]
    files = {}
    for name in names:
        path = snapshot / name
        if path.is_file():
            files[name] = sha256(path)
    write_json(Path(fleet) / "latest.json",
               dict(path=str(snapshot.resolve()), identity=identity, files=files,
                    published_at=time.time()))


def load_published(learner, native, snapshot, identity, files):
    """Deploy residual actor, gate and LoRA overlay into a collector's models.

    The collector's local schedule clock is preserved (gate-only load); the
    published environment_steps is the publisher's global clock and must not
    override the collector's own annealing fraction.
    """
    snapshot = Path(snapshot)
    for name, expected in files.items():
        if sha256(snapshot / name) != expected:
            raise ValueError(f"Published policy artifact hash mismatch: {name}")
    learner.actor.load_state_dict(torch.load(snapshot / "residual_actor.pt",
                                           map_location=learner.device, weights_only=True))
    learner.load_gate_only(torch.load(snapshot / "combo_policy.pt",
                                      map_location="cpu", weights_only=False))
    if native.lora_modules:
        from safetensors.torch import load_file
        native.load_lora_state_dict(load_file(str(snapshot / "native" / "lora.safetensors")))
    learner.policy_version = identity
    learner.policy_snapshot_path = str(snapshot.resolve())


def verify_decision_bundle(receipt):
    """Re-hash a collector's decision manifest and every tensor before ingest."""
    root = Path(receipt["decisions_dir"])
    manifest_path = root / "manifest.json"
    if sha256(manifest_path) != receipt["decisions_manifest_sha256"]:
        raise ValueError("Inbox decision manifest hash mismatch")
    manifest = read_json(manifest_path)
    if sha256(root / "decisions.jsonl") != manifest["records_sha256"]:
        raise ValueError("Inbox decision records hash mismatch")
    rows = []
    for item in manifest["decisions"]:
        path = root / item["file"]
        if sha256(path) != item["sha256"]:
            raise ValueError("Inbox decision tensor hash mismatch")
        rows.append(torch.load(path, map_location="cpu", weights_only=False))
    if sum(int(row["n"]) for row in rows) != int(receipt["env_steps"]):
        raise ValueError("Inbox receipt env-step total differs from decision rows")
    return rows


def _receipt_path(inbox, collector_index, seq, attempt):
    return Path(inbox) / f"c{collector_index}_e{seq:05d}_{attempt}.json"


def fleet_device_assignment(config):
    """Map each fleet worker name to its selected CUDA device identifier.

    Explicit ``resources.fleet_gpu_assignment`` requires canonical ``GPU-`` UUID
    strings so aliases cannot bypass the per-collector uniqueness check. The
    learner renders nothing and may share a collector's device. Without an
    explicit assignment only the legacy single-collector fallback is allowed.
    """
    resources = config["resources"]
    count = int(resources["collector_processes"])
    if count < 1:
        raise ValueError("collector_processes must be at least one")
    spec = resources.get("fleet_gpu_assignment")
    if spec is None:
        if count > 1:
            raise ValueError("collector_processes>1 requires an explicit distinct "
                             "resources.fleet_gpu_assignment")
        gpu = str(resources["cuda_assignment"].get("ppo", 0))
        return {"learn": gpu, "c0": gpu}
    if not isinstance(spec, dict):
        raise ValueError("fleet_gpu_assignment must be a mapping with learn and collectors")

    def canonical(name, value):
        text = str(value).strip()
        if not (text.startswith("GPU-") and len(text) > 4):
            raise ValueError(f"fleet_gpu_assignment.{name} requires a canonical GPU- UUID")
        try:
            canonical_text = "GPU-" + str(uuid.UUID(text[4:]))
        except ValueError:
            raise ValueError(f"fleet_gpu_assignment.{name} is not a valid GPU- UUID")
        if text != canonical_text:
            raise ValueError(f"fleet_gpu_assignment.{name} must be the canonical "
                             f"{canonical_text}")
        return canonical_text

    learners = spec.get("learn")
    collectors = spec.get("collectors")
    if not isinstance(collectors, list) or len(collectors) != count:
        raise ValueError("fleet_gpu_assignment.collectors must list exactly one "
                         "device per collector")
    mapping = {"learn": canonical("learn", learners)}
    seen = set()
    for index, value in enumerate(collectors):
        device = canonical(f"collectors[{index}]", value)
        if device in seen:
            raise ValueError("fleet_gpu_assignment.collectors must be unique per collector")
        seen.add(device)
        mapping[f"c{index}"] = device
    return mapping


def fleet_worker_environments(config, base_environment, base):
    """Validated per-worker environments; completes before any process spawns.

    Every explicit-assignment worker gets single-device CUDA visibility plus a
    matching lease identity. Collectors additionally resolve their MuJoCo EGL
    index by running ``resources.egl_selector_script`` once under their own
    environment; the returned index is the EGL device, never the CUDA index.
    The legacy single-collector path keeps the historical shared GPU ordinal.
    """
    mapping = fleet_device_assignment(config)
    explicit = config["resources"].get("fleet_gpu_assignment") is not None
    selector = config["resources"].get("egl_selector_script")
    base = Path(base)
    names = ("learn",) + tuple(f"c{i}" for i in range(int(config["resources"]["collector_processes"])))
    environments = {}
    for name in names:
        env = dict(base_environment)
        if not explicit:
            device = mapping[name]
            env.update(CUDA_VISIBLE_DEVICES=device, MUJOCO_EGL_DEVICE_ID=device)
            environments[name] = env
            continue
        env.pop("MUJOCO_EGL_DEVICE_ID", None)
        env.pop("A3_EVAL_RENDERING_METADATA", None)
        device = mapping[name]
        env.update(CUDA_VISIBLE_DEVICES=device, A3_EVAL_GPU=device,
                   A3_EVAL_GPU_LEASE_UUID=device)
        if name == "learn":
            environments[name] = env
            continue
        if not selector:
            raise ValueError("Explicit fleet_gpu_assignment requires "
                             "resources.egl_selector_script for collector EGL binding")
        metadata_path = base / "fleet" / name / "gpu_binding.json"
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        output = subprocess.check_output([sys.executable, str(selector), str(metadata_path)],
                                         env=env, text=True)
        index = output.strip()
        if not index.isdigit():
            raise ValueError(f"EGL selector for {name} must print a non-negative "
                             f"index, got {output!r}")
        env["MUJOCO_EGL_DEVICE_ID"] = str(int(index))
        env["A3_EVAL_RENDERING_METADATA"] = str(metadata_path)
        environments[name] = env
    return environments


def worker_progress_counters(name, progress):
    """The actual-work tuple watched for progress; heartbeats never count.

    Malformed, non-integer or negative fields are treated as missing progress
    rather than crashing the supervisor.
    """
    if not isinstance(progress, dict) or "env_steps" not in progress:
        return None
    try:
        if name == "learn":
            counters = (int(progress["env_steps"]), int(progress.get("updates", 0)))
        else:
            counters = (int(progress["env_steps"]), int(progress.get("episodes", 0)))
    except (TypeError, ValueError, OverflowError):
        return None
    if any(counter < 0 for counter in counters):
        return None
    return counters


def advance_progress_monitor(monitor, counters, now, *, work_expected=None):
    """Fold one progress reading into a watch entry.

    The first valid counters are the baseline (a restored continuation offset
    is a baseline, not proof of new work). A strict increase over baseline
    marks useful work; any change refreshes the stall clock. A counter that
    decreases within the same spawn fails closed as a regression.

    ``work_expected`` tracks when the learner actually has input to consume
    (queued backlog or no collectors left to feed it). Waiting for input is
    not learner execution time; the work clock starts on the first poll where
    work exists and clears while none does.
    """
    if work_expected is not None:
        if work_expected:
            if monitor.get("work_expected_since") is None:
                monitor["work_expected_since"] = now
        else:
            monitor["work_expected_since"] = None
    if counters is None:
        return None
    last = monitor["counters"]
    if last is not None and any(c < p for c, p in zip(counters, last)):
        return f"progress counter regression {last} -> {counters}"
    if monitor["baseline"] is None:
        monitor["baseline"] = counters
    if not monitor["advanced"] and any(c > b for c, b in zip(counters, monitor["baseline"])):
        monitor["advanced"] = True
    if counters != last:
        monitor["last_change"] = now
    monitor["counters"] = counters
    return None


def fleet_stall_reasons(monitors, now, resources):
    """Evaluate per-worker progress ages against configured watchdog budgets.

    ``monitors`` maps worker name to dict(launched, last_change, valid,
    completed, counters, backlog, collectors_active). Missing/malformed
    progress becomes a startup failure only after startup grace; collectors
    that completed their slice are exempt; the learner is stale only when
    work is backlogged or no collector remains to feed it. Missing resource
    keys disable their check.
    """
    startup_grace = resources.get("worker_startup_grace_seconds")
    collector_timeout = resources.get("collector_no_progress_timeout_seconds")
    learner_timeout = resources.get("learner_no_progress_timeout_seconds")
    reasons = []
    for name, monitor in sorted(monitors.items()):
        if monitor.get("over_budget"):
            reasons.append(f"{name} exceeded its assigned budget counters={monitor['counters']}")
            continue
        if not monitor["valid"]:
            if startup_grace is not None and now - monitor["launched"] > startup_grace:
                reasons.append(f"{name} produced no valid progress within startup grace "
                               f"{startup_grace}s")
            continue
        if not monitor.get("advanced", True):
            grace_start = monitor["launched"]
            if name == "learn":
                # Waiting on collector input is not learner execution: the
                # startup clock only runs once work is expected.
                if not monitor["backlog"] and monitor["collectors_active"]:
                    continue
                work_since = monitor.get("work_expected_since")
                if work_since is not None:
                    grace_start = work_since
            if startup_grace is not None and now - grace_start > startup_grace:
                reasons.append(f"{name} produced no useful work within startup grace "
                               f"{startup_grace}s counters={monitor['counters']}")
            continue
        age = now - monitor["last_change"]
        if name == "learn":
            work_since = monitor.get("work_expected_since")
            if work_since is not None:
                # Idle time spent with no queued input does not count toward
                # the learner stall once work finally arrives.
                age = now - max(monitor["last_change"], work_since)
            if (learner_timeout is not None and age > learner_timeout
                    and (monitor["backlog"] or not monitor["collectors_active"])):
                reasons.append(f"learner made no progress for {age:.0f}s "
                               f"(limit {learner_timeout}s) counters={monitor['counters']}")
        elif (collector_timeout is not None and age > collector_timeout
              and not monitor["completed"]):
            reasons.append(f"{name} made no progress for {age:.0f}s "
                           f"(limit {collector_timeout}s) counters={monitor['counters']}")
    return reasons


def fleet_exit_failure(name, code, progress, expected_env_steps, *, learner=False):
    """Clean exit before the assigned budget is a failure, not completion."""
    if code != 0:
        return f"{name} exited {code}"
    counters = worker_progress_counters("learn" if learner else name, progress)
    if counters is None:
        return f"{name} exited 0 without progress evidence"
    if counters[0] != int(expected_env_steps):
        return f"{name} exited at {counters[0]} of {expected_env_steps} env steps"
    if learner and counters[1] < 1:
        return f"{name} exited 0 without any gradient update"
    return None


def _restore_collector_sampler_rng(config, learner, paths, collector_index,
                                   env_steps, receipt_count, root):
    """Restore a collector's private sampler RNG exactly at the saved boundary.

    The continuation branch reuses recovered receipts for the collector's
    offset, so the sampler must resume from the RNG state the parent saved at
    that boundary rather than restarting its schedule. All mismatches fail
    closed before any new act consumes randomness.
    """
    rng_path = paths["collectors"] / f"c{collector_index}" / "sampling_rng.pt"
    if not rng_path.is_file():
        raise ValueError(f"Continuation requires collector sampler RNG state: {rng_path}")
    registry = read_json(Path(root) / "continuation_prepared.json")
    entry = registry["collector_rng_files"][str(collector_index)]
    if Path(entry["path"]).resolve() != rng_path.resolve():
        raise ValueError("Continuation sampler RNG path does not match registry")
    if sha256(rng_path) != entry["sha256"]:
        raise ValueError("Continuation sampler RNG hash mismatch")
    rng = torch.load(rng_path, map_location="cpu", weights_only=True)
    if rng.get("schema_version") != 1:
        raise ValueError("Unsupported collector sampler RNG schema")
    expected = dict(env_steps=int(env_steps), receipt_count=int(receipt_count),
                    parent_state_sha256=config["continuation"]["parent_state_sha256"])
    for key, value in expected.items():
        if rng.get(key) != value:
            raise ValueError(f"Collector sampler RNG {key} mismatch: "
                             f"{rng.get(key)} != {value}")
    learner.generator.set_state(rng["generator"])
    learner.cfm_generator.set_state(rng["cfm_generator"])
    return dict(path=str(rng_path), sha256=entry["sha256"],
                env_steps=int(env_steps), receipt_count=int(receipt_count))


def collect(config_path, collector_index):
    """Fleet collector: exact slice of training env steps, receipt per episode."""
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config, root, protocol_hash, source_hash = initialize_protocol(config_path)
    collector_index = int(collector_index)
    slice_steps = collector_slices(config)[collector_index]
    seed = int(config["learner_seeds"][0])
    base = root / "ppo" / f"seed{seed}"
    paths = fleet_paths(base)
    cbase = paths["collectors"] / f"c{collector_index}"
    cbase.mkdir(parents=True, exist_ok=True)
    with process_lock(cbase / "worker.lock"):
        progress = dict(status="collecting", pid=os.getpid(), collector_index=collector_index,
                        env_steps=0, slice_env_steps=slice_steps, episodes=0,
                        heartbeat=time.time(), started_at=time.time(), last_activity=time.time(),
                        source_sha256=source_hash, protocol_sha256=protocol_hash)
        shutdown = threading.Event()
        requested_stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda signum, frame: requested_stop.set())
        signal.signal(signal.SIGINT, lambda signum, frame: requested_stop.set())

        def heartbeat():
            while not shutdown.wait(15):
                progress["heartbeat"] = time.time()
                write_json(cbase / "progress.json", progress.copy())

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        write_json(cbase / "progress.json", progress)
        native = learner = collector = env = None
        try:
            native = NativeAdapter(config, "ppo")
            worker_config = copy.deepcopy(config)
            learner = _learner_for_fleet(worker_config, native)
            if not isinstance(learner, ComboLoRALearner):
                raise ValueError("Fleet collection requires the combo LoRA learner")
            learner.assigned_env_steps = slice_steps
            from roboloop.common import use_vendor
            use_vendor()
            from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark
            benchmark = make_cookie_benchmark(**benchmark_options(worker_config))
            if worker_config["resources"].get("collector_environment_process"):
                from roboloop_rl.runtime.process_env import ProcessEnv
                env = ProcessEnv(benchmark_options(worker_config),
                                 timeout_seconds=float(worker_config["resources"].get(
                                     "renderer_rpc_timeout_seconds", 60)),
                                 log_path=cbase / "renderer_process.log")
            else:
                env = benchmark.create_env(render_cameras=True)
            metadata = dict(run_id=config["experiment_id"], algorithm="ppo", split="training",
                            policy_version="pristine", collector_index=collector_index,
                            base_weight_sha256=config["base_weight_sha256"],
                            protocol_sha256=protocol_hash, source_sha256=source_hash,
                            task_instruction="Transfer 10 cookies from source column 1 into the target box in two batches of five.",
                            learner_seed=seed, native_identity=native.identity,
                            policy_snapshot_root=str((base / "policy_snapshots").resolve()))
            collector = SynchronousCollector(env, native, learner, worker_config,
                                             cbase / "trajectories" / "training", cbase / "decisions",
                                             metadata, benchmark=benchmark)
            delivered = [r for r in read_receipts(paths["inbox"])
                         if r["collector_index"] == collector_index]
            seq = len(delivered)
            collector.total_env_steps = sum(int(r["env_steps"]) for r in delivered)
            learner.environment_steps = collector.total_env_steps
            progress.update(env_steps=collector.total_env_steps, episodes=seq)
            sampler_rng_continuation = None
            if config.get("continuation"):
                sampler_rng_continuation = _restore_collector_sampler_rng(
                    config, learner, paths, collector_index,
                    collector.total_env_steps, seq, root)
            write_json(cbase / "run.json", dict(
                algorithm="ppo", mode="fleet_collector", collector_index=collector_index,
                slice_env_steps=slice_steps, seed=seed, config=worker_config,
                protocol_sha256=protocol_hash, source_sha256=source_hash,
                native_identity=native.identity,
                worker_environment={key: os.environ.get(key) for key in (
                    "CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "MUJOCO_GL",
                    "PYOPENGL_PLATFORM", "A3_EVAL_GPU", "A3_EVAL_GPU_LEASE_UUID",
                    "A3_EVAL_RENDERING_METADATA")},
                sampler_rng_continuation=sampler_rng_continuation,
                resumed_delivered_episodes=seq, started_at=progress["started_at"]))
            current_identity = None
            episode_cursor = seq
            while collector.total_env_steps < slice_steps:
                if requested_stop.is_set() or paths["stop"].exists():
                    raise InterruptedError("Fleet collector stopped by orchestrator")
                if collector.episode_done:
                    while True:
                        if requested_stop.is_set() or paths["stop"].exists():
                            raise InterruptedError("Fleet collector stopped waiting for policy")
                        if paths["latest"].exists():
                            latest = read_json(paths["latest"])
                            if latest["identity"] != current_identity:
                                load_published(learner, native, latest["path"], latest["identity"],
                                               latest["files"])
                                current_identity = latest["identity"]
                                progress["policy_hash"] = current_identity
                            break
                        progress["heartbeat"] = time.time()
                        write_json(cbase / "progress.json", progress.copy())
                        time.sleep(5)
                    scene, global_index = scene_for_episode(config, collector_index, episode_cursor)
                    collector.reset(scene, training_noise_seed(seed, global_index))
                    renderer = verify_renderer(env)
                    progress["renderer"] = renderer
                    write_json(cbase / "renderer.json", renderer)
                row = collector.step(slice_steps - collector.total_env_steps)
                progress.update(env_steps=collector.total_env_steps, heartbeat=time.time(),
                                last_activity=time.time())
                if learner.environment_steps != collector.total_env_steps:
                    raise ValueError("Collector schedule clock differs from executed steps")
                if collector.episode_done:
                    manifest_path = collector.archive.root / "manifest.json"
                    capture_manifest = collector.capture.root / "capture_manifest.json"
                    receipt = dict(
                        collector_index=collector_index, seq=seq, attempt=collector.attempt,
                        decisions_dir=str(collector.archive.root.resolve()),
                        decisions_manifest_sha256=sha256(manifest_path),
                        capture_manifest_sha256=sha256(capture_manifest),
                        env_steps=collector.env_steps, decisions=collector.decision_index,
                        terminal=bool(row["terminal"]), collector_cut=bool(row["collector_cut"]),
                        policy_version=str(row["policy_version"]), scene_seed=int(scene),
                        finished_at=time.time())
                    write_json(_receipt_path(paths["inbox"], collector_index, seq, collector.attempt),
                               receipt)
                    seq += 1
                    episode_cursor += 1
                    progress["episodes"] = seq
                write_json(cbase / "progress.json", progress.copy())
            progress.update(status="completed", finished_at=time.time(), heartbeat=time.time())
            write_json(cbase / "collector_done.json", dict(
                collector_index=collector_index, env_steps=collector.total_env_steps,
                episodes=seq, slice_env_steps=slice_steps, finished_at=time.time()))
            write_json(cbase / "progress.json", progress)
            return 0
        except BaseException as exc:
            if collector is not None:
                collector.finish(completed=False, outcome=f"error:{type(exc).__name__}")
            progress.update(status="partial" if isinstance(exc, InterruptedError) else "blocked",
                            heartbeat=time.time(), error=str(exc),
                            traceback=traceback.format_exc())
            write_json(cbase / "error.json", progress)
            write_json(cbase / "progress.json", progress)
            print(traceback.format_exc(), flush=True)
            return 0 if isinstance(exc, InterruptedError) else 1
        finally:
            shutdown.set()
            thread.join(timeout=5)
            if env is not None:
                env.close()


def _metric(path, value):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def learn(config_path):
    """Fleet learner: ingest verified episodes, update, publish snapshots."""
    from roboloop_rl.runtime.worker import (
        load_checkpoint,
        policy_snapshot,
        save_checkpoint,
        state_fingerprint,  # noqa: F401  (kept for audit parity)
        trainable_hash,
    )

    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config, root, protocol_hash, source_hash = initialize_protocol(config_path)
    seed = int(config["learner_seeds"][0])
    base = root / "ppo" / f"seed{seed}"
    paths = fleet_paths(base)
    paths["inbox"].mkdir(parents=True, exist_ok=True)
    base.mkdir(parents=True, exist_ok=True)
    target = int(config["budget"]["training_env_steps_per_run"])
    with process_lock(base / "learner.lock"):
        progress = dict(status="training", pid=os.getpid(), env_steps=0, updates=0,
                        episode_index=0, heartbeat=time.time(), target_env_steps=target,
                        started_at=time.time(), last_activity=time.time(), mode="fleet_learner",
                        source_sha256=source_hash, protocol_sha256=protocol_hash,
                        ingested=[])
        shutdown = threading.Event()
        requested_stop = threading.Event()
        signal.signal(signal.SIGTERM, lambda signum, frame: requested_stop.set())
        signal.signal(signal.SIGINT, lambda signum, frame: requested_stop.set())

        def heartbeat():
            while not shutdown.wait(15):
                progress["heartbeat"] = time.time()
                write_json(base / "progress.json", progress.copy())

        thread = threading.Thread(target=heartbeat, daemon=True)
        thread.start()
        write_json(base / "progress.json", progress)
        native = learner = None
        try:
            native = NativeAdapter(config, "ppo")
            worker_config = copy.deepcopy(config)
            learner = _learner_for_fleet(worker_config, native)
            initialization = None
            if config.get("initial_policy"):
                initialization = initialize_ppo_actor(worker_config, "ppo", native, learner)
                write_json(base / "initialization.json", initialization)
            frozen_before = native.frozen_parameter_hash()
            actor_before = trainable_hash(learner)
            checkpoint_step = 0
            if (base / "latest_checkpoint.json").exists():
                state = load_checkpoint(base, native, learner, protocol_hash, source_hash)
                progress.update(state["progress"])
                progress.update(status="training", pid=os.getpid(), heartbeat=time.time())
                checkpoint_step = int(state["progress"]["env_steps"])
            ingested = set(progress.get("ingested", []))
            # The published combo clock is the fleet's global executed steps so a
            # restoring evaluation sees the schedule fraction at publish time.
            learner.environment_steps = int(progress["env_steps"])
            snapshot, identity = policy_snapshot(base, native, learner, config,
                                                 protocol_hash, source_hash, progress["env_steps"])
            publish_latest(paths["fleet"], snapshot, identity)
            progress.update(policy_hash=identity, policy_snapshot=str(snapshot))
            write_json(base / "run.json", dict(
                algorithm="ppo", mode="fleet_learner", seed=seed, config=worker_config,
                collector_processes=int(config["resources"]["collector_processes"]),
                protocol_sha256=protocol_hash, source_sha256=source_hash,
                native_identity=native.identity, initialization=initialization,
                actual_learner_seed=learner.seed, stage="fleet",
                worker_environment={key: os.environ.get(key) for key in (
                    "CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "MUJOCO_GL",
                    "PYOPENGL_PLATFORM", "A3_EVAL_GPU", "A3_EVAL_GPU_LEASE_UUID",
                    "A3_EVAL_RENDERING_METADATA")},
                started_at=progress["started_at"],
                native_frozen_hash_before=frozen_before,
                updated_parameter_count=sum(p.numel() for p in learner.policy_parameters())
                + getattr(learner, "lora_parameter_count", 0),
                off_policy_note="Decisions from parallel collectors may span published policy versions; per-decision behavior log-prob and collection-time CFM draws are exact."))
            episode_cursor = int(progress.get("episode_index", 0))
            while progress["env_steps"] < target:
                pending = [r for r in read_receipts(paths["inbox"])
                           if r["_path"].name not in ingested]
                pending.sort(key=lambda r: (r["collector_index"], r["seq"]))
                delivered = False
                for receipt in pending:
                    rows = verify_decision_bundle(receipt)
                    for row in rows:
                        row.setdefault("policy_snapshot_path", str(snapshot))
                        learner.observe(row)
                        progress["env_steps"] += int(row["n"])
                    ingested.add(receipt["_path"].name)
                    progress["ingested"] = sorted(ingested)
                    delivered = True
                    episode_cursor += 1
                    progress["episode_index"] = episode_cursor
                update_started = time.perf_counter()
                metrics = None
                if learner.rollout and (len(learner.rollout) >= worker_config["ppo"]["rollout_min_decisions"]
                                        or progress["env_steps"] >= target):
                    metrics = learner.update(archive_callback=persist_cfm_draws)
                if metrics is not None:
                    metrics["update_seconds"] = time.perf_counter() - update_started
                    if not all(np.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
                        raise FloatingPointError("Nonfinite learner metrics")
                    _metric(base / "learner_metrics.jsonl",
                            dict(metrics, env_steps=progress["env_steps"], time=time.time()))
                    learner.environment_steps = int(progress["env_steps"])
                    snapshot, identity = policy_snapshot(base, native, learner, config,
                                                         protocol_hash, source_hash,
                                                         progress["env_steps"])
                    publish_latest(paths["fleet"], snapshot, identity)
                    progress.update(policy_hash=identity, policy_snapshot=str(snapshot),
                                    updates=learner.updates,
                                    optimizer_calls=learner.optimizer_calls)
                if progress["env_steps"] - checkpoint_step >= config["budget"]["checkpoint_env_steps"] \
                        or progress["env_steps"] >= target:
                    save_checkpoint(base, native, learner, progress, protocol_hash, source_hash,
                                    episode_cursor, resumable=True)
                    checkpoint_step = progress["env_steps"]
                if delivered or metrics is not None:
                    progress["last_activity"] = time.time()
                write_json(base / "progress.json", progress.copy())
                if requested_stop.is_set() or paths["stop"].exists():
                    progress["status"] = "partial"
                    write_json(base / "progress.json", progress.copy())
                    if checkpoint_step != progress["env_steps"]:
                        save_checkpoint(base, native, learner, progress, protocol_hash,
                                        source_hash, episode_cursor, resumable=True)
                    raise InterruptedError("Fleet learner stopped gracefully")
                if not delivered:
                    progress["heartbeat"] = time.time()
                    time.sleep(10)
            if progress["env_steps"] != target or learner.updates < 1:
                raise RuntimeError("Fleet training budget/update evidence is incomplete")
            frozen_after = native.frozen_parameter_hash()
            actor_after = trainable_hash(learner)
            if frozen_after != frozen_before or actor_after == actor_before:
                raise RuntimeError("Frozen weights changed or trainable parameters did not change")
            write_json(base / "final_policy.json",
                       dict(path=str(snapshot.resolve()), sha256=identity,
                            env_steps=progress["env_steps"], gradient_updates=learner.updates))
            progress.update(status="training", training_finished=True,
                            heartbeat=time.time(), finished_at=time.time())
            write_json(base / "progress.json", progress.copy())
            return 0
        except BaseException as exc:
            progress.update(status="partial" if isinstance(exc, InterruptedError) else "blocked",
                            heartbeat=time.time(), error=str(exc),
                            traceback=traceback.format_exc())
            write_json(base / "error.json", progress)
            write_json(base / "progress.json", progress)
            print(traceback.format_exc(), flush=True)
            return 0 if isinstance(exc, InterruptedError) else 1
        finally:
            shutdown.set()
            thread.join(timeout=5)


def orchestrate(config_path):
    """Spawn the fleet learner and K collectors inside this allocation."""
    config, root, protocol_hash, source_hash = initialize_protocol(config_path)
    seed = int(config["learner_seeds"][0])
    base = root / "ppo" / f"seed{seed}"
    paths = fleet_paths(base)
    paths["inbox"].mkdir(parents=True, exist_ok=True)
    count = int(config["resources"]["collector_processes"])
    retries = int(config["budget"]["maximum_infrastructure_retries"])
    environment = source_environment(config)
    environments = fleet_worker_environments(config, environment, base)
    log_root = root / "logs"
    log_root.mkdir(exist_ok=True)
    state_path = base / "fleet_status.json"
    state = dict(status="fleet_running", started_at=time.time(), heartbeat=time.time(),
                 protocol_sha256=protocol_hash, source_sha256=source_hash,
                 device_assignment=fleet_device_assignment(config))
    write_json(state_path, state)
    script = Path(__file__).resolve().parents[3] / "scripts" / "run_rl_baselines.py"
    attempts = {"learn": 0, **{f"c{i}": 0 for i in range(count)}}

    def spawn(name):
        attempts[name] += 1
        log = log_root / f"fleet_{name}_{attempts[name]}.log"
        if name == "learn":
            argv = [sys.executable, str(script), "--config", str(config_path),
                    "--arm", "ppo", "--stage", "learn"]
        else:
            argv = [sys.executable, str(script), "--config", str(config_path),
                    "--arm", "ppo", "--stage", "collect", "--collector-index", name[1:]]
        worker_env = environments[name]
        stream = open(log, "ab")
        return dict(process=subprocess.Popen(argv, cwd=Path(script).resolve().parents[2],
                                             env=worker_env, stdout=stream, stderr=subprocess.STDOUT),
                    log=str(log), stream=stream, launched=time.time())

    active = {"learn": spawn("learn")}
    for i in range(count):
        active[f"c{i}"] = spawn(f"c{i}")
    progress_files = {"learn": base / "progress.json",
                      **{f"c{i}": paths["collectors"] / f"c{i}" / "progress.json"
                         for i in range(count)}}
    slices = collector_slices(config)
    target = int(config["budget"]["training_env_steps_per_run"])
    watch = {name: dict(launched=item["launched"], last_change=item["launched"],
                        baseline=None, counters=None, advanced=False)
             for name, item in active.items()}
    failures = []
    stop_sent = False
    while active:
        metric = resources()
        wall_exceeded = time.time() - state["started_at"] > \
            config["budget"]["maximum_experiment_wall_hours"] * 3600
        memory_stop = metric["container_used_gib"] >= \
            config["resources"]["stop_owned_workers_at_container_used_gib"]
        if (wall_exceeded or memory_stop) and not stop_sent:
            paths["stop"].write_text("stop requested: wall/resource limit\n")
            for name, item in active.items():
                item["process"].send_signal(signal.SIGTERM)
            stop_sent = True
            failures.append("wall/resource limit reached; graceful stop requested")
        if not stop_sent:
            monitors = {}
            now = time.time()
            ingested = set()
            learn_progress = None
            try:
                learn_progress = read_json(progress_files["learn"])
                ingested = set(learn_progress.get("ingested") or [])
            except (OSError, ValueError, KeyError):
                pass
            pending = {path.name for path in paths["inbox"].glob("c*_e*.json")}
            backlog = bool(pending - ingested)
            collectors_active = any(name != "learn" for name in active)
            reasons_pre = []
            for name, item in active.items():
                progress = None
                try:
                    progress = read_json(progress_files[name])
                except (OSError, ValueError):
                    pass
                counters = worker_progress_counters(name, progress)
                monitor = watch[name]
                regression = advance_progress_monitor(
                    monitor, counters, now,
                    work_expected=(backlog or not collectors_active)
                    if name == "learn" else None)
                if regression is not None:
                    reasons_pre.append(regression)
                completed = False
                over_budget = False
                if name != "learn" and counters is not None:
                    completed = counters[0] == slices[int(name[1:])]
                    over_budget = counters[0] > slices[int(name[1:])]
                monitors[name] = dict(launched=monitor["launched"],
                                      last_change=monitor["last_change"],
                                      advanced=monitor["advanced"],
                                      valid=counters is not None, completed=completed,
                                      over_budget=over_budget,
                                      counters=counters, backlog=backlog,
                                      collectors_active=collectors_active,
                                      work_expected_since=monitor.get("work_expected_since"))
            reasons = reasons_pre + fleet_stall_reasons(monitors, now, config["resources"])
            if reasons:
                detail = "; ".join(reasons)
                paths["stop"].write_text(f"stop requested: progress watchdog: {detail}\n")
                for name, item in active.items():
                    item["process"].send_signal(signal.SIGTERM)
                stop_sent = True
                failures.extend(f"progress watchdog: {reason}" for reason in reasons)
        for name, item in list(active.items()):
            code = item["process"].poll()
            if code is None:
                continue
            item["stream"].close()
            del active[name]
            if name == "learn":
                state["learner_exit_code"] = code
                progress = None
                try:
                    progress = read_json(progress_files["learn"])
                except (OSError, ValueError):
                    pass
                reason = fleet_exit_failure("learner", code, progress, target, learner=True)
                if reason is not None:
                    failures.append(f"{reason}; see {item['log']}")
                    paths["stop"].write_text("stop requested: learner exited\n")
                    stop_sent = True
            elif code != 0:
                state.setdefault("collector_exits", {})[name] = code
                if attempts[name] <= retries:
                    active[name] = spawn(name)
                    watch[name] = dict(launched=time.time(), last_change=time.time(),
                                       baseline=None, counters=None, advanced=False)
                    continue
                failures.append(f"collector {name} exited {code}; see {item['log']}")
                paths["stop"].write_text("stop requested: collector failed\n")
                stop_sent = True
            else:
                progress = None
                try:
                    progress = read_json(progress_files[name])
                except (OSError, ValueError):
                    pass
                reason = fleet_exit_failure(name, code, progress, slices[int(name[1:])])
                if reason is not None:
                    state.setdefault("collector_exits", {})[name] = code
                    failures.append(f"{reason}; see {item['log']}")
                    paths["stop"].write_text("stop requested: collector exited early\n")
                    stop_sent = True
        state.update(heartbeat=time.time(), active=sorted(active), failures=failures)
        write_json(state_path, state)
        if failures:
            for name, item in active.items():
                item["process"].send_signal(signal.SIGTERM)
            deadline = time.time() + float(
                config["resources"].get("worker_stop_grace_seconds") or 300)
            for name, item in active.items():
                try:
                    item["process"].wait(timeout=max(1, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    item["process"].kill()
                item["stream"].close()
            active.clear()
            break
        if active:
            time.sleep(min(60, config["resources"]["monitor_interval_seconds"]))
    state.update(status="completed" if not failures and state.get("learner_exit_code") == 0
                 else "partial", finished_at=time.time())
    write_json(state_path, state)
    if failures:
        raise RuntimeError("; ".join(failures))
    return 0

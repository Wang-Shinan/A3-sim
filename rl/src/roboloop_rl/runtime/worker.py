"""Gate, bounded online training, and frozen native-scored evaluation workers."""

from __future__ import annotations

import copy
import faulthandler
import hashlib
import json
import os
import signal
import threading
import time
import traceback
from pathlib import Path

import numpy as np
import torch

from roboloop.common import process_lock, read_json, sha256, use_vendor, write_json

from .collector import (
    SynchronousCollector,
    evaluate_native,
    persist_cfm_draws,
    training_noise_seed,
    verify_capture,
)
from .initialization import benchmark_options, initialize_ppo_actor
from .learners import FPOLearner, PPOLearner, SACLearner
from .native import NativeAdapter, fpo_native_gate, verify_renderer
from .ppo_combo import ComboPPOLearner
from .ppo_lora import ComboLoRALearner
from .protocol import atomic_torch_save, bundle_identity, initialize_protocol


def learner_for(arm, config, native):
    seed = int(config["learner_seeds"][0])
    if arm == "ppo" and config.get("lora"):
        if not config.get("ppo_combo"):
            raise ValueError("The residual+LoRA arm requires the ppo_combo protocol section")
        return ComboLoRALearner(config, seed=seed, device="cuda:0",
                                flow_model=native.flow_model,
                                lora=dict(parameters=native.lora_parameters()))
    if arm == "ppo" and config.get("ppo_combo"):
        return ComboPPOLearner(config, seed=seed, device="cuda:0")
    if arm == "fpo":
        return FPOLearner(config, seed=seed, device="cuda:0", flow_model=native.flow_model)
    return {"sac": SACLearner, "ppo": PPOLearner}[arm](config, seed=seed, device="cuda:0")


def trainable_hash(learner):
    if isinstance(learner, FPOLearner):
        named = learner.trainable.items()
    elif isinstance(learner, ComboLoRALearner):
        named = learner.trainable_named()
    elif isinstance(learner, ComboPPOLearner):
        named = [("actor." + name, p) for name, p in learner.actor.named_parameters()]
        named += [("gate." + name, p) for name, p in learner.gate.named_parameters()]
    else:
        named = learner.actor.named_parameters()
    digest = hashlib.sha256()
    for name, parameter in named:
        digest.update(name.encode())
        digest.update(parameter.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes())
    return digest.hexdigest()


def state_fingerprint(value):
    """Exact state comparison independent of tensor storage/device."""
    digest = hashlib.sha256()

    def add(item):
        if isinstance(item, torch.Tensor):
            digest.update(str((item.shape, item.dtype)).encode())
            raw = item.detach().reshape(-1).contiguous().view(torch.uint8)
            for part in raw.split(16 * 1024 * 1024):
                digest.update(part.cpu().numpy().tobytes())
        elif isinstance(item, np.ndarray):
            digest.update(str((item.shape, item.dtype)).encode())
            digest.update(item.tobytes())
        elif isinstance(item, dict):
            for key in sorted(item, key=str):
                digest.update(str(key).encode())
                add(item[key])
        elif isinstance(item, (tuple, list)):
            digest.update(str(len(item)).encode())
            for child in item:
                add(child)
        else:
            digest.update(repr(item).encode())
    add(value)
    return digest.hexdigest()


def policy_snapshot(base, native, learner, config, protocol_hash, source_hash, steps):
    updates = 0 if learner is None else learner.updates
    path = base / "policy_snapshots" / f"env_{steps}_update_{updates}"
    if not path.exists():
        path.mkdir(parents=True, exist_ok=False)
        native.export_bundle(path / "native", counters=dict(rl_env_steps=steps, rl_gradient_updates=updates,
                                                           supervised_base_optimizer_updates=20000))
        if learner is not None and not isinstance(learner, FPOLearner):
            atomic_torch_save(learner.actor.state_dict(), path / "residual_actor.pt")
        if isinstance(learner, ComboPPOLearner):
            atomic_torch_save(learner.combo_policy_state(), path / "combo_policy.pt")
        write_json(path / "policy.json", dict(algorithm=native.arm, protocol_sha256=protocol_hash,
                                             source_sha256=source_hash, native_identity=native.identity,
                                             residual=config["residual"], rl_env_steps=steps,
                                             rl_gradient_updates=updates))
        identity = bundle_identity(path)
    else:
        identity = read_json(path / "identity.json")["sha256"]
        if bundle_identity(path) != identity:
            raise ValueError("Existing policy snapshot was modified")
    if learner is not None:
        learner.policy_version = identity
        learner.policy_snapshot_path = str(path.resolve())
    return path, identity


def save_checkpoint(base, native, learner, progress, protocol_hash, source_hash, episode_index,
                    *, resumable):
    destination = base / "checkpoints" / f"env_{progress['env_steps']}"
    destination.mkdir(parents=True, exist_ok=False)
    state = dict(schema_version=1, protocol_sha256=protocol_hash, source_sha256=source_hash,
                 learner=learner.state_dict(), native=native.state_dict(), progress=progress.copy(),
                 episode_index=episode_index, episode_boundary_resumable=bool(resumable),
                 budget_exhausted=progress["env_steps"] == progress["target_env_steps"],
                 torch_cpu_rng=torch.get_rng_state(), torch_cuda_rng=torch.cuda.get_rng_state_all(),
                 numpy_rng=np.random.get_state(),
                 capture_cursor=sorted(str(path.relative_to(base)) for path in
                                       (base / "trajectories").glob("*/*") if path.is_dir()))
    atomic_torch_save(state, destination / "state.pt")
    write_json(destination / "receipt.json", dict(
        state_sha256=sha256(destination / "state.pt"), protocol_sha256=protocol_hash,
        source_sha256=source_hash, env_steps=progress["env_steps"],
        gradient_updates=learner.updates, episode_cursor=episode_index,
        episode_boundary_resumable=resumable, budget_exhausted=state["budget_exhausted"]))
    write_json(base / "latest_checkpoint.json", dict(path=str(destination.resolve()),
                                                   receipt_sha256=sha256(destination / "receipt.json")))
    return destination


def load_checkpoint(base, native, learner, protocol_hash, source_hash):
    reference = read_json(base / "latest_checkpoint.json")
    path = Path(reference["path"])
    if sha256(path / "receipt.json") != reference["receipt_sha256"]:
        raise ValueError("Checkpoint receipt/hash mismatch")
    receipt = read_json(path / "receipt.json")
    if sha256(path / "state.pt") != receipt["state_sha256"]:
        raise ValueError("Checkpoint state/hash mismatch")
    state = torch.load(path / "state.pt", map_location="cpu", weights_only=False)
    if state["protocol_sha256"] != protocol_hash or state["source_sha256"] != source_hash:
        raise ValueError("Checkpoint protocol/source mismatch")
    current_cursor = sorted(str(path.relative_to(base)) for path in
                            (base / "trajectories").glob("*/*") if path.is_dir())
    if current_cursor != state["capture_cursor"]:
        raise ValueError("Trajectory activity beyond checkpoint cannot be repeated on resume")
    if any(not (base / path / "capture_manifest.json").is_file() for path in current_cursor):
        raise ValueError("Unfinalized trajectory attempt prevents episode-boundary resume")
    if not state["episode_boundary_resumable"] and not state["budget_exhausted"]:
        raise ValueError("Interrupted mid-episode checkpoint cannot resume without simulator state")
    learner.load_state_dict(state["learner"])
    native.load_state_dict(state["native"])
    torch.set_rng_state(state["torch_cpu_rng"])
    torch.cuda.set_rng_state_all(state["torch_cuda_rng"])
    np.random.set_state(state["numpy_rng"])
    return state


def _metric(path, value):
    with path.open("a") as stream:
        stream.write(json.dumps(value, allow_nan=False) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def execute(config_path, arm, stage, collector_index=None):
    if stage == "fleet":
        from .parallel import orchestrate
        return orchestrate(config_path)
    if stage == "collect":
        from .parallel import collect
        return collect(config_path, collector_index)
    if stage == "learn":
        from .parallel import learn
        return learn(config_path)
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    config, root, protocol_hash, source_hash = initialize_protocol(config_path)
    if stage == "all":
        raise ValueError("Arm workers require one explicit gate/train/evaluate stage")
    base = (root / "gates" / arm if stage == "gate" else
            root / arm if arm == "frozen_control" else root / arm / f"seed{config['learner_seeds'][0]}")
    base.mkdir(parents=True, exist_ok=True)
    with process_lock(base / "worker.lock"):
        previous_progress = read_json(base / "progress.json") if (base / "progress.json").exists() else {}
        progress = dict(status="gate_running" if stage == "gate" else "evaluating" if stage == "evaluate" else "training",
                        pid=os.getpid(), env_steps=0, updates=0, episode_index=0, heartbeat=time.time(),
                        target_env_steps=(config["budget"]["smoke_env_steps_per_arm"] if stage == "gate" else
                                          config["budget"]["training_env_steps_per_run"]),
                        started_at=time.time(), last_activity=time.time(), source_sha256=source_hash,
                        protocol_sha256=protocol_hash)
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
        native = learner = collector = env = None
        try:
            native = NativeAdapter(config, arm)
            progress["last_activity"] = time.time()
            worker_config = copy.deepcopy(config)
            if stage == "gate":
                if arm == "frozen_control":
                    raise ValueError("Frozen control has no learner smoke gate")
                worker_config[arm].update(config["smoke_overrides"][arm])
                if "lora" in worker_config and "lora" in config["smoke_overrides"]:
                    worker_config["lora"].update(config["smoke_overrides"]["lora"])
            if arm != "frozen_control":
                learner = learner_for(arm, worker_config, native)
            initialization = None
            if stage in ("gate", "train") and config.get("initial_policy"):
                initialization = initialize_ppo_actor(worker_config, arm, native, learner)
                write_json(base / "initialization.json", initialization)
            metadata = dict(run_id=config["experiment_id"], algorithm=arm,
                            split="smoke" if stage == "gate" else "training",
                            policy_version="pristine", base_weight_sha256=config["base_weight_sha256"],
                            protocol_sha256=protocol_hash, source_sha256=source_hash,
                            task_instruction="Transfer 10 cookies from source column 1 into the target box in two batches of five.",
                            learner_seed=config["learner_seeds"][0], native_identity=native.identity,
                            policy_snapshot_root=str((base / "policy_snapshots").resolve()))
            if config.get("ppo_combo"):
                metadata["ppo_combo"] = config["ppo_combo"]
            if stage == "evaluate":
                if learner is not None:
                    gate = root / "gates" / arm / "gate.json"
                    if not gate.exists() or not read_json(gate).get("passed"):
                        raise ValueError("Final evaluation requires passed independent gate")
                    state = load_checkpoint(base, native, learner, protocol_hash, source_hash)
                    if (not state["budget_exhausted"] or state["progress"]["env_steps"]
                            != config["budget"]["training_env_steps_per_run"]):
                        raise ValueError("Final evaluation requires exactly exhausted main training budget")
                    progress.update(state["progress"])
                    progress["status"] = "evaluating"
                    snapshot = Path(read_json(base / "final_policy.json")["path"])
                    identity = read_json(base / "final_policy.json")["sha256"]
                    if bundle_identity(snapshot) != identity:
                        raise ValueError("Final policy identity mismatch")
                    native.load_bundle(snapshot / "native")
                    if arm != "fpo":
                        learner.actor.load_state_dict(torch.load(snapshot / "residual_actor.pt", weights_only=True))
                    if isinstance(learner, ComboPPOLearner):
                        learner.load_combo_policy(torch.load(snapshot / "combo_policy.pt", weights_only=True, map_location="cpu"))
                    learner.policy_version = identity
                else:
                    snapshot, identity = policy_snapshot(base, native, None, config, protocol_hash, source_hash, 0)
                    progress["target_env_steps"] = 0
                progress.update(policy_hash=identity, policy_snapshot=str(snapshot))
                metadata.update(policy_version=identity, split="frozen_control" if arm == "frozen_control" else "final")
                evaluate_native(config, native, learner, base / "final", metadata,
                                stop_requested=requested_stop.is_set)
                # Each evaluated attempt must be finalized and auditable before completion.
                for path in (base / "final/trajectories").glob("*/capture_manifest.json"):
                    verify_capture(path.parent)
                progress.update(status="completed", final_episodes=20, heartbeat=time.time())
                write_json(base / "progress.json", progress)
                return 0

            if stage == "train":
                if config["resources"].get("collector_processes", 1) > 1:
                    raise ValueError("Parallel protocol runs stage fleet, not the synchronous train stage")
                if not (root / "gates" / arm / "gate.json").exists() or not read_json(root / "gates" / arm / "gate.json")["passed"]:
                    raise ValueError("Main training requires passed independent real smoke gate")
                if (base / "run.json").exists():
                    if not (base / "latest_checkpoint.json").exists():
                        raise ValueError("Interrupted training without complete learner state cannot resume")
                    state = load_checkpoint(base, native, learner, protocol_hash, source_hash)
                    if previous_progress.get("env_steps", 0) > state["progress"]["env_steps"]:
                        raise ValueError("Physical steps beyond checkpoint cannot be silently repeated on resume")
                    progress.update(state["progress"])
                    if state["budget_exhausted"]:
                        final_policy = read_json(base / "final_policy.json")
                        if learner.updates < 1 or bundle_identity(final_policy["path"]) != final_policy["sha256"]:
                            raise ValueError("Exhausted training policy/update artifacts are invalid")
                        progress.update(status="training", training_finished=True, pid=os.getpid(), heartbeat=time.time())
                        write_json(base / "progress.json", progress)
                        return 0
            elif (base / "gate.json").exists():
                raise ValueError("Smoke gate already exists; preserve its independent weights/artifacts")

            frozen_before = native.frozen_parameter_hash()
            actor_before = trainable_hash(learner)
            snapshot, identity = policy_snapshot(base, native, learner, config, protocol_hash, source_hash, progress["env_steps"])
            metadata["policy_version"] = identity
            progress.update(policy_hash=identity, policy_snapshot=str(snapshot))
            write_json(base / "run.json", dict(
                algorithm=arm, seed=config["learner_seeds"][0], config=worker_config,
                protocol_sha256=protocol_hash, source_sha256=source_hash, native_identity=native.identity,
                pristine_initialization=progress["env_steps"] == 0 and initialization is None,
                initialization=initialization, actual_learner_seed=learner.seed,
                smoke_weights_used_for_main=False, stage=stage, started_at=progress["started_at"],
                native_frozen_hash_before=frozen_before,
                worker_environment={key: os.environ.get(key) for key in (
                    "CUDA_VISIBLE_DEVICES", "MUJOCO_EGL_DEVICE_ID", "MUJOCO_GL", "PYOPENGL_PLATFORM",
                    "__EGL_VENDOR_LIBRARY_FILENAMES", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")},
                torch_threads=torch.get_num_threads(), torch_interop_threads=torch.get_num_interop_threads(),
                updated_parameter_count=(sum(p.numel() for p in learner.trainable.values()) if arm == "fpo" else
                                         sum(p.numel() for _, p in learner.trainable_named()) if isinstance(learner, ComboLoRALearner) else
                                         sum(p.numel() for p in learner.policy_parameters()) if isinstance(learner, ComboPPOLearner) else
                                         sum(p.numel() for p in learner.actor.parameters())),
                checkpoint_resume="episode-boundary only; exhausted final collector cut retained"))
            use_vendor()
            from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

            benchmark = make_cookie_benchmark(**benchmark_options(worker_config))
            if worker_config["resources"].get("collector_environment_process"):
                from roboloop_rl.runtime.process_env import ProcessEnv
                env = ProcessEnv(benchmark_options(worker_config),
                                 timeout_seconds=float(worker_config["resources"].get(
                                     "renderer_rpc_timeout_seconds", 60)),
                                 log_path=base / "renderer_process.log")
            else:
                env = benchmark.create_env(render_cameras=True)
            collector = SynchronousCollector(env, native, learner, worker_config,
                                             base / "trajectories" / metadata["split"], base / "decisions", metadata,
                                             benchmark=benchmark)
            episode_index = progress["episode_index"]
            collector.total_env_steps = progress["env_steps"]
            checkpoint_step = progress["env_steps"]
            gate_details = {}
            first_row = None
            cfm_probe = None
            cfm_after = None
            while progress["env_steps"] < progress["target_env_steps"]:
                if collector.episode_done:
                    scene = (config["scene_seeds"]["smoke"][episode_index % 2] if stage == "gate" else
                             config["scene_seeds"]["training_start"] + episode_index % config["scene_seeds"]["training_count"])
                    collector.reset(scene, training_noise_seed(config["learner_seeds"][0], episode_index))
                    renderer = verify_renderer(env)
                    progress["renderer"] = renderer
                    write_json(base / "renderer.json", renderer)
                row = collector.step(progress["target_env_steps"] - progress["env_steps"])
                progress.update(env_steps=collector.total_env_steps, heartbeat=time.time(), last_activity=time.time())
                if first_row is None:
                    first_row = row
                    if stage == "gate" and arm == "fpo":
                        gate_details["native"] = fpo_native_gate(native, dict(row, noise=row["native_noise"]))
                    elif stage == "gate" and isinstance(learner, ComboLoRALearner):
                        gate_details["native"] = fpo_native_gate(
                            native, dict(row, action=row["native_action"],
                                         noise=row["native_noise"]),
                            required=("expert", "lora", "frozen_clean"))
                learner.observe(row)
                if isinstance(learner, ComboPPOLearner) and learner.environment_steps != collector.total_env_steps:
                    raise ValueError("Combo schedule clock differs from executed environment steps")
                metrics = None
                update_started = time.perf_counter()
                should_update = (arm == "sac" or collector.episode_done and
                                 (len(learner.rollout) >= worker_config[arm]["rollout_min_decisions"] or
                                  progress["env_steps"] == progress["target_env_steps"]))
                if stage == "gate" and should_update and progress["env_steps"] == progress["target_env_steps"]:
                    if arm == "fpo":
                        learner.prepare_fixed_draws(archive_callback=persist_cfm_draws)
                        cfm_probe = copy.deepcopy(learner.rollout[0])
                    elif isinstance(learner, ComboLoRALearner):
                        eligible = learner.lora_update_indices()
                        cfm_probe = copy.deepcopy(learner.rollout[eligible[0]]) if eligible else None
                        gate_details["lora_probe_eligible_decisions"] = len(eligible)
                    probe_path = base / "gate_resume_probe.pt"
                    before_state = learner.state_dict()
                    before_fingerprint = state_fingerprint(before_state)
                    before_updates = learner.updates
                    atomic_torch_save(dict(learner=before_state, native=native.state_dict()), probe_path)
                    del before_state
                    probe_state = torch.load(probe_path, weights_only=False, map_location="cpu")
                    learner.load_state_dict(probe_state["learner"])
                    native.load_state_dict(probe_state["native"])
                    if state_fingerprint(learner.state_dict()) != before_fingerprint:
                        raise ValueError("Gate learner/optimizer/replay/RNG reload mismatch")
                    gate_details.update(pre_update_reload_state_sha256=before_fingerprint,
                                        updates_before_reload=before_updates)
                    del probe_state
                if arm == "sac":
                    metrics = learner.update()
                elif collector.episode_done and (len(learner.rollout) >= worker_config[arm]["rollout_min_decisions"] or
                                                  progress["env_steps"] == progress["target_env_steps"]):
                    if arm == "fpo" or isinstance(learner, ComboLoRALearner):
                        metrics = learner.update(archive_callback=persist_cfm_draws)
                    else:
                        metrics = learner.update()
                if metrics is not None:
                    metrics["update_seconds"] = time.perf_counter() - update_started
                    if not all(np.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
                        raise FloatingPointError("Nonfinite learner metrics")
                    _metric(base / "learner_metrics.jsonl", dict(metrics, env_steps=progress["env_steps"], time=time.time()))
                    snapshot, identity = policy_snapshot(base, native, learner, config, protocol_hash, source_hash,
                                                         progress["env_steps"])
                    progress.update(policy_hash=identity, policy_snapshot=str(snapshot))
                    if stage == "gate" and cfm_probe is not None:
                        with torch.no_grad():
                            cfm_after = learner.cfm_losses(cfm_probe).detach().cpu().clone()
                        if not torch.isfinite(cfm_after).all() or torch.equal(cfm_after, cfm_probe["old_cfm"]):
                            raise ValueError("Real FPO update failed to change fixed-draw CFM loss")
                        gate_details["cfm_loss_changed"] = True
                progress.update(updates=learner.updates, optimizer_calls=learner.optimizer_calls,
                                episode_env_steps=collector.env_steps,
                                collection_seconds=dict(native_sample=collector.sample_seconds, env_step=collector.env_seconds,
                                                        capture_append=collector.capture_seconds),
                                cuda_max_reserved_gib=torch.cuda.max_memory_reserved() / 2**30)
                if collector.episode_done:
                    episode_index += 1
                    progress["episode_index"] = episode_index
                    if progress["env_steps"] - checkpoint_step >= config["budget"]["checkpoint_env_steps"] or \
                            progress["env_steps"] == progress["target_env_steps"]:
                        save_checkpoint(base, native, learner, progress, protocol_hash, source_hash,
                                        episode_index, resumable=row["terminal"])
                        checkpoint_step = progress["env_steps"]
                write_json(base / "progress.json", progress)
                if requested_stop.is_set():
                    collector.finish(completed=False, outcome="supervisor_stop")
                    if checkpoint_step != progress["env_steps"]:
                        save_checkpoint(base, native, learner, progress, protocol_hash, source_hash,
                                        episode_index, resumable=collector.episode_done and row["terminal"])
                    progress["status"] = "partial"
                    raise InterruptedError("Owned worker stopped gracefully by supervisor")
                if torch.cuda.memory_reserved() / 2**30 > config["resources"]["maximum_cuda_reserved_gib_per_gpu"]:
                    raise RuntimeError("Worker CUDA reserved memory exceeds registered limit")
            if progress["env_steps"] != progress["target_env_steps"] or learner.updates < 1:
                raise RuntimeError("Training budget/update evidence is incomplete")
            frozen_after = native.frozen_parameter_hash()
            actor_after = trainable_hash(learner)
            if frozen_after != frozen_before or actor_after == actor_before:
                raise RuntimeError("Frozen weights changed or permitted actor parameters did not change")
            write_json(base / "final_policy.json", dict(path=str(snapshot.resolve()), sha256=identity,
                                                       env_steps=progress["env_steps"], gradient_updates=learner.updates))
            if stage == "gate":
                receipts = [verify_capture(path.parent) for path in
                            (base / "trajectories/smoke").glob("*/capture_manifest.json")]
                if not receipts or any(r["training_eligible"] for r in receipts):
                    raise ValueError("Smoke capture missing or training eligible")
                # Reload all native/optimizer/replay/RNG state, then perform an additional
                # genuine update on existing real gate data. This never enters main runs.
                final_fingerprint = state_fingerprint(learner.state_dict())
                state = load_checkpoint(base, native, learner, protocol_hash, source_hash)
                if state_fingerprint(learner.state_dict()) != final_fingerprint:
                    raise ValueError("Final gate checkpoint failed exact learner/optimizer/RNG restoration")
                if learner.updates <= gate_details["updates_before_reload"]:
                    raise ValueError("Reloaded gate state did not advance through a real optimizer update")
                if cfm_probe is not None:
                    with torch.no_grad():
                        torch.testing.assert_close(learner.cfm_losses(cfm_probe).detach().cpu(), cfm_after, rtol=0, atol=0)
                gate_details.update(checkpoint_reload_verified=True, env_steps=progress["env_steps"],
                                    optimizer_calls=learner.optimizer_calls.copy(), captures=receipts,
                                    actor_hash_before=actor_before, actor_hash_after=actor_after,
                                    frozen_hash_before=frozen_before, frozen_hash_after=frozen_after)
                if state["progress"]["updates"] != learner.updates:
                    raise ValueError("Gate checkpoint update counter mismatch")
                write_json(base / "gate.json", dict(passed=True, **gate_details))
            progress.update(status="completed" if stage == "gate" else "training", training_finished=True,
                            heartbeat=time.time(), finished_at=time.time())
            write_json(base / "progress.json", progress)
            return 0
        except BaseException as exc:
            if collector is not None:
                collector.finish(completed=False, outcome=f"error:{type(exc).__name__}")
            progress.update(status="partial" if isinstance(exc, InterruptedError) else
                            "gate_failed" if stage == "gate" else "blocked", heartbeat=time.time(),
                            error=str(exc), traceback=traceback.format_exc())
            write_json(base / "error.json", progress)
            write_json(base / "progress.json", progress)
            (base / "BLOCKED.md").write_text(f"# {arm}: {stage} blocked\n\n{traceback.format_exc()}\n")
            print(traceback.format_exc(), flush=True)
            return 1
        finally:
            shutdown.set()
            thread.join(timeout=5)
            if env is not None:
                env.close()

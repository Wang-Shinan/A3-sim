"""Durable subprocess supervision for the fixed experiment, with no CUDA forks."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

from roboloop.common import ROOT, process_lock, read_json, write_json

from .protocol import initialize_protocol

ARMS = ("sac", "ppo", "fpo")


def resources():
    def number(path, default=0):
        try:
            return int(Path(path).read_text().strip())
        except (OSError, ValueError):
            return default

    maximum = number("/sys/fs/cgroup/memory/memory.limit_in_bytes", 256 * 2**30)
    used = number("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    inactive = 0
    try:
        stats = dict(line.split() for line in Path("/sys/fs/cgroup/memory/memory.stat").read_text().splitlines())
        inactive = int(stats.get("total_inactive_file", 0))
    except OSError:
        pass
    result = dict(time=time.time(), container_limit_gib=maximum / 2**30,
                  container_used_gib=used / 2**30, container_inactive_file_gib=inactive / 2**30,
                  container_available_gib=(maximum - used) / 2**30,
                  filesystem_free_gib=shutil.disk_usage(ROOT / "storage").free / 2**30)
    try:
        output = subprocess.check_output([
            "nvidia-smi", "--query-gpu=index,memory.used,memory.total,utilization.gpu",
            "--format=csv,noheader,nounits"], text=True, timeout=15)
        result["gpus"] = [dict(zip(("index", "memory_used_mib", "memory_total_mib", "utilization_percent"),
                                   [int(x.strip()) for x in line.split(",")]))
                          for line in output.splitlines()]
    except (OSError, subprocess.SubprocessError):
        result["gpus"] = []
    return result


def _append(path, record):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(record, allow_nan=False) + "\n")
        stream.flush()


def artifact_usage(root):
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def release_closed_owned_cache(root):
    """Only clean closed experiment archives; never a global cache operation."""
    paths = set()
    for manifest_path in root.rglob("capture_manifest.json"):
        for archive in read_json(manifest_path).get("archives", []):
            paths.add(manifest_path.parent / archive["file"])
    for receipt in root.rglob("receipt.json"):
        candidate = receipt.parent / "state.pt"
        if candidate.is_file():
            paths.add(candidate)
    count = total = 0
    for path in paths:
        with path.open("rb") as stream:
            size = path.stat().st_size
            os.posix_fadvise(stream.fileno(), 0, size, os.POSIX_FADV_DONTNEED)
            count += 1
            total += size
    _append(root / "supervisor.log", dict(event="owned_closed_artifact_fadvise", files=count, bytes=total,
                                          time=time.time()))


def source_environment(config):
    # The snippet is a local user-authorized graphics runtime, never a host driver change.
    import shlex

    snippet = ROOT / config["runtime_env"]
    script = "source " + shlex.quote(str(snippet)) + "\nexec /usr/bin/env -0"
    raw = subprocess.check_output(["bash", "-c", script], cwd=ROOT)
    environment = dict(item.decode().split("=", 1) for item in raw.split(b"\0") if item)
    environment.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false",
                       HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", ROBOLOOP_STORAGE=str(ROOT / "storage"))
    return environment


def report(root, config, state):
    results = dict(protocol_sha256=(root / "protocol.sha256").read_text().strip(),
                   status=state["status"], arms={}, concurrent_throughput_is_algorithm_ranking=False)
    lines = ["# Bounded RL baselines", "", f"Experiment status: **{state['status']}**.", "",
             "Single learner seed; concurrent throughput is not an isolated algorithm-speed ranking.", ""]
    for arm in (*ARMS, "frozen_control"):
        base = root / arm / "seed20261026" if arm != "frozen_control" else root / arm
        run = read_json(base / "run.json") if (base / "run.json").exists() else {}
        progress = read_json(base / "progress.json") if (base / "progress.json").exists() else {}
        summary = read_json(base / "final/summary.json") if (base / "final/summary.json").exists() else None
        entry = dict(state=state["arms"].get(arm, {}), run=run, progress=progress, final=summary)
        results["arms"][arm] = entry
        lines.append(f"- {arm}: {entry['state'].get('status', 'not_started')}; "
                     f"training env steps={progress.get('env_steps', 0)}, "
                     f"gradient updates={progress.get('updates', 0)}; "
                     f"policy hash={progress.get('policy_hash', 'unavailable')}.")
        if summary:
            lines.append(f"  Strict success {summary['strict_successes']}/20, "
                         f"Wilson95={summary['wilson95']}; placement {summary['final_placed']}/200.")
        error = entry["state"].get("error")
        if error:
            lines.append(f"  {error}")
        learner_log = base / "learner_metrics.jsonl"
        metrics = [json.loads(line) for line in learner_log.read_text().splitlines()] if learner_log.exists() else []
        entry["learner_update_seconds"] = sum(item.get("update_seconds", 0) for item in metrics)
        entry["training_episode_returns"] = []
        for manifest_path in sorted((base / "trajectories/training").glob("*/capture_manifest.json")):
            manifest = read_json(manifest_path)
            rows = [json.loads(line) for line in (manifest_path.parent / "transitions.jsonl").read_text().splitlines()]
            entry["training_episode_returns"].append(dict(
                path=str(manifest_path.parent.relative_to(root)), completed_task=manifest["completed"],
                outcome=manifest["outcome"], env_steps=len(rows),
                discounted_shaped_return=sum(config["reward"]["frame_discount"] ** i * row["reward_training"]
                                             for i, row in enumerate(rows)),
                undiscounted_native_return=sum(row["reward_native"] for row in rows)))
    captures = []
    for path in root.rglob("capture_manifest.json"):
        manifest = read_json(path)
        captures.append(dict(path=str(path.relative_to(root)), completed=manifest["completed"],
                             split=read_json(path.parent / "metadata.json")["split"],
                             steps=manifest["env_steps"], frames=manifest["observation_frames"]))
    data_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and
                     ("trajectories" in p.parts or "decisions" in p.parts))
    results["dataset"] = dict(attempts=captures, episodes=len(captures),
                              frames=sum(x["frames"] for x in captures), bytes=data_bytes,
                              incomplete_attempts=sum(not x["completed"] for x in captures))
    monitor_path = root / "resource_metrics.jsonl"
    monitor = [json.loads(line) for line in monitor_path.read_text().splitlines()] if monitor_path.exists() else []
    results["resources"] = dict(
        peak_container_used_gib=max((row["container_used_gib"] for row in monitor), default=0),
        peak_gpu_memory_mib={str(gpu): max((device["memory_used_mib"] for row in monitor
                                          for device in row.get("gpus", []) if device["index"] == gpu), default=0)
                             for gpu in (0, 1)},
        monitor_samples=len(monitor), experiment_wall_seconds=time.time() - state["started_at"])
    results["final_groups"] = dict(scene_seeds=config["scene_seeds"]["final"],
                                   policy_noise_seeds=[910000 + s - 41000 for s in config["scene_seeds"]["final"]])
    lines.extend(["", f"Dataset: {len(captures)} attempts, {results['dataset']['frames']} observations, "
                  f"{data_bytes} bytes of trajectories and decisions; "
                  f"{results['dataset']['incomplete_attempts']} partial attempts preserved.", "",
                  f"Resource peaks: container {results['resources']['peak_container_used_gib']:.2f} GiB; "
                  f"GPU memory MiB {results['resources']['peak_gpu_memory_mib']}. "
                  f"Experiment wall seconds {results['resources']['experiment_wall_seconds']:.1f}.", "",
                  "Only exact complete final groups use the existing roboloop.evaluation.summarize arithmetic. "
                  "No improvement claim is made from return alone or incomplete final sets.", "",
                  "Implementation: native sampling adapter, supplied reward/objective helpers, synchronous "
                  "EpisodeCapture collection, complete learner checkpoints, immutable protocol/source hashes, "
                  "independent subprocesses and resource/heartbeat monitoring.", "",
                  "Resume limitation: checkpoints support episode boundaries and an exhausted final collector cut. "
                  "An interrupted episode is preserved and cannot silently resume weights alone. "
                  "FPO uses truncated gradients conditioned on detached behavior recurrent state; its CFM ratio "
                  "is a surrogate, not an exact full-history likelihood ratio.", "",
                  "Resource time series: resource_metrics.jsonl. Per-run timing and optimizer counts: "
                  "run.json, progress.json and learner_metrics.jsonl. Capture write time is included in collection "
                  "wall time. Historical software-rendered 35% is excluded."])
    preflight = root / "preflight.json"
    if preflight.exists():
        results["preflight"] = read_json(preflight)
        lines.extend(["", f"Preflight: {results['preflight']['tests']}; Ruff passed."])
    write_json(root / "results.json", results)
    (root / "report.md").write_text("\n".join(lines) + "\n")


def coordinate(config_path, stage):
    config, root, protocol_hash, source_hash = initialize_protocol(config_path)
    with process_lock(root / "coordinator.lock"):
        state_path = root / "status.json"
        state = read_json(state_path) if state_path.exists() else dict(
            status="implementing", arms={arm: {"status": "not_started"} for arm in (*ARMS, "frozen_control")},
            started_at=time.time(), protocol_sha256=protocol_hash, source_sha256=source_hash)
        state.update(coordinator_pid=os.getpid(), stage=stage)
        write_json(root / "coordinator_pid.json", dict(pid=os.getpid(), started_at=time.time()))
        env = source_environment(config)
        active = {}
        stop_requested = False

        def stop(signum, frame):
            nonlocal stop_requested
            stop_requested = True

        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)

        def launch(arm, phase):
            gpu = config["resources"]["cuda_assignment"].get(arm, 1)
            attempt = 1 + len(list((root / "worker_exits").glob(f"{phase}_{arm}_*.json")))
            log = root / "logs" / f"{phase}_{arm}_{attempt}.log"
            log.parent.mkdir(exist_ok=True)
            worker_env = dict(env, CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
            with log.open("x") as stream:
                process = subprocess.Popen([sys.executable, str(ROOT / "rl/scripts/run_rl_baselines.py"),
                                            "--config", str(config_path), "--stage", phase, "--arm", arm],
                                           cwd=ROOT, env=worker_env, stdout=stream, stderr=subprocess.STDOUT)
            active[arm] = dict(process=process, phase=phase, attempt=attempt, log=str(log), launched=time.time())
            state["arms"][arm].update(status={"gate": "gate_running", "train": "training", "evaluate": "evaluating"}[phase],
                                       pid=process.pid, log=str(log), phase=phase)
            _append(root / "supervisor.log", dict(event="launch", arm=arm, phase=phase, pid=process.pid))

        def phase_run(arms, phase):
            queue = list(arms)
            state["status"] = {"gate": "gate_running", "train": "training", "evaluate": "evaluating"}[phase]
            while queue or active:
                metric = resources()
                metric["owned_artifact_bytes"] = artifact_usage(root)
                if metric["container_used_gib"] >= config["resources"]["pause_new_work_at_container_used_gib"]:
                    release_closed_owned_cache(root)
                    metric.update(resources())
                metric["workers"] = {}
                hard_stop = (stop_requested or time.time() - state["started_at"] >
                             config["budget"]["maximum_experiment_wall_hours"] * 3600 or
                             metric["container_used_gib"] >= config["resources"]["stop_owned_workers_at_container_used_gib"] or
                             metric["owned_artifact_bytes"] > config["capture"]["maximum_total_data_gib"] * 2**30 or
                             metric["filesystem_free_gib"] < config["resources"]["minimum_filesystem_free_gib"])
                if hard_stop:
                    for arm in queue:
                        state["arms"][arm].update(status="partial", queued=False,
                                                  error="Not launched: wall/resource/user limit")
                    queue.clear()
                    for arm, item in active.items():
                        item["process"].send_signal(signal.SIGTERM)
                        state["arms"][arm]["error"] = "Graceful stop: wall/resource/user limit"
                can_launch = (not hard_stop and
                              metric["container_available_gib"] >= config["resources"]["minimum_container_available_gib_to_launch"] and
                              metric["container_used_gib"] < config["resources"]["pause_new_work_at_container_used_gib"])
                # Admit one load at a time; existing learners keep training concurrently.
                # A fresh resource sample after the prior model load admits the next process.
                loading = False
                for current_arm, current_item in active.items():
                    current_path = root / (f"gates/{current_arm}/progress.json" if phase == "gate" else
                                            f"{current_arm}/seed20261026/progress.json" if current_arm != "frozen_control" else
                                            "frozen_control/progress.json")
                    current_progress = read_json(current_path) if current_path.exists() else {}
                    loading |= not bool(current_progress.get("renderer") or current_progress.get("policy_hash"))
                if can_launch and not loading and queue:
                    launch(queue.pop(0), phase)
                elif queue:
                    for arm in queue:
                        state["arms"][arm].update(status="not_started", queued=True,
                                                  reason="waiting for model load/resource admission")
                for arm, item in list(active.items()):
                    process = item["process"]
                    progress_path = root / (f"gates/{arm}/progress.json" if phase == "gate" else
                                             f"{arm}/seed20261026/progress.json" if arm != "frozen_control" else
                                             "frozen_control/progress.json")
                    progress = read_json(progress_path) if progress_path.exists() else {}
                    metric["workers"][arm] = dict(pid=process.pid, phase=phase, progress=progress)
                    if process.poll() is not None:
                        code = process.returncode
                        write_json(root / "worker_exits" / f"{phase}_{arm}_{item['attempt']}.json",
                                   dict(pid=process.pid, exit_code=code, log=item["log"], time=time.time()))
                        if code == 0:
                            state["arms"][arm].update(status="completed" if phase == "evaluate" else
                                                      "training" if phase == "train" else "not_started",
                                                      **{phase + "_passed": True})
                        else:
                            worker_status = progress.get("status")
                            state["arms"][arm].update(status="partial" if worker_status == "partial" else
                                                      "gate_failed" if phase == "gate" else "blocked",
                                                      error=f"{phase} worker exit {code}; see {item['log']}")
                        del active[arm]
                    elif time.time() - progress.get("last_activity", item["launched"]) > \
                            config["resources"]["stale_worker_heartbeat_minutes"] * 60:
                        # Capture stacks first; do not reclassify a slow numerical update as infrastructure.
                        if not item.get("stale_dump_at"):
                            process.send_signal(signal.SIGUSR1)
                            item["stale_dump_at"] = time.time()
                            _append(root / "supervisor.log", dict(event="stale_stack_requested", arm=arm,
                                                                 pid=process.pid, resources=metric))
                        elif time.time() - item["stale_dump_at"] >= 60:
                            process.send_signal(signal.SIGTERM)
                            state["arms"][arm]["error"] = "Unresponsive after stack/resource capture; safe mid-episode resume unavailable"
                            _append(root / "supervisor.log", dict(event="stale_graceful_stop", arm=arm, pid=process.pid))
                _append(root / "resource_metrics.jsonl", metric)
                state["heartbeat"] = time.time()
                write_json(state_path, state)
                if queue or active:
                    time.sleep(min(60, config["resources"]["monitor_interval_seconds"]))
                if hard_stop and not active:
                    break

        if stage in ("all", "gate"):
            pending = [arm for arm in ARMS if not state["arms"][arm].get("gate_passed")]
            phase_run(pending, "gate")
        if stage in ("all", "train"):
            eligible = [arm for arm in ARMS if state["arms"][arm].get("gate_passed") and
                        not state["arms"][arm].get("train_passed")]
            phase_run(eligible, "train")
        if stage in ("all", "evaluate"):
            if config["budget"]["evaluate_frozen_control"] and not state["arms"]["frozen_control"].get("evaluate_passed"):
                phase_run(["frozen_control"], "evaluate")
            eligible = [arm for arm in ARMS if state["arms"][arm].get("train_passed") and
                        not state["arms"][arm].get("evaluate_passed")]
            phase_run(eligible, "evaluate")
        finished = all(state["arms"][arm].get("evaluate_passed") for arm in (*ARMS, "frozen_control"))
        state["status"] = "completed" if finished else "partial"
        state["finished_at"] = time.time()
        write_json(state_path, state)
        blocked = {arm: value for arm, value in state["arms"].items()
                   if value.get("status") in ("gate_failed", "blocked", "failed")}
        if blocked:
            lines = ["# Execution blockers", "", "Independent valid arms were allowed to continue.", ""]
            for arm, entry in blocked.items():
                lines.append(f"- {arm}: {entry.get('error')}; traceback and exact code path in "
                             f"gates/{arm}/BLOCKED.md or {arm}/seed20261026/BLOCKED.md. "
                             "Next action: inspect the preserved traceback and correct the incompatibility "
                             "under a new recorded implementation revision; never warm-start silently.")
            lines.extend(["", "Every arm state:", "", json.dumps(state["arms"], indent=2)])
            (root / "BLOCKED.md").write_text("\n".join(lines) + "\n")
        report(root, config, state)
        return 0 if finished or stage == "gate" else 1

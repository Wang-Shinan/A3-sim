"""Train DINO–REKI from the no-force pilot and score the cumulative milestones."""

from __future__ import annotations

import argparse
import datetime as dt
import importlib.metadata
import math
import os
import random
import socket
import tempfile
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
from align_dino_reki_public100 import N_FRAMES, PATCH_SHAPE
from dino_reki_async_io import CheckpointPublisher, restore_rng
from dino_reki_feature_cache import FeatureCacheTrial
from probe_dino_reki_alignment import BASE, DINO_SHA256, ROOT, read_json, sha256, storage, use_vendor
from safetensors.torch import load_file, save_file
from train_dino_reki_public100_joint import (
    BASE_SHA,
    BATCH,
    CHUNK,
    EXPERT_LR,
    EXPERT_SHA,
    HISTORY,
    PILOT,
    PROJECTOR_LR,
    PROJECTOR_SHA,
    SEED,
    WARMUP,
    PackedReplay,
    encode_train,
    load_initial,
)

from roboloop.common import process_lock, write_json

BASE_STEP, PILOT_STEPS = 20_000, 280
START = BASE_STEP + PILOT_STEPS
MILESTONES = (30_000, 40_000, 50_000)
RECOVERY_STEPS = 1_000
SCENES = tuple(range(38_000, 38_020))
MAX_STEPS, HOLD_STEPS = 1600, 20
BASE_EXPERIMENT = BASE.parents[3]
BASELINE = BASE_EXPERIMENT / "evals/nvidia/reki-public100-s2024/attempts/tione_resume_20261030"


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def job_id():
    return f"{os.environ.get('ROBOLOOP_JOB_ID', socket.gethostname())}-{os.getpid()}"


def write_or_verify(path, document):
    if path.exists():
        if read_json(path) != document:
            raise ValueError(f"Recorded configuration differs: {path}")
    else:
        write_json(path, document)


def verify_baseline(output):
    if sha256(BASE / "model.safetensors") != BASE_SHA:
        raise ValueError("20k base checkpoint hash mismatch")
    archived = read_json(BASELINE / "report.json")
    manifest = read_json(BASELINE / "episodes/manifest.json")
    completion = read_json(BASELINE / "completion.json")
    worker = read_json(BASELINE / "worker.json")
    old_train = read_json(BASE_EXPERIMENT / "cloud_status.json")["reki-public100-s2024"]
    if (
        read_json(BASE / "training_state.json")["step"] != BASE_STEP
        or not completion["accepted"] or completion["process_exit_code"] != 0
        or (manifest["task"], manifest["profile"], str(manifest["source_column"])) != ("2x5", "basic", "1")
        or (manifest["seed_start"], manifest["episodes"], manifest["max_steps"], manifest["success_hold_steps"])
        != (SCENES[0], len(SCENES), MAX_STEPS, HOLD_STEPS)
        or tuple(row["seed"] for row in archived["episodes"]) != SCENES
    ):
        raise ValueError("Archived REKI evaluation does not match the benchmark")
    log = (BASELINE / "eval.log").read_text(errors="replace")
    model_path = str(BASE / "model.safetensors")
    if model_path not in log or "Loaded 873/873 keys" not in log:
        raise ValueError("Could not attribute the historical evaluation to the exact 20k base")
    eval_id = "-".join(worker["hostname"].split("-")[:2])
    rows = []
    for summary in archived["episodes"]:
        seed = summary["seed"]
        path = BASELINE / "episodes" / f"seed_{seed}" / "result.json"
        result = read_json(path)
        fields = ("seed", "success", "steps", "cookies_in_target", "cookies_in_source")
        if any(result[k] != summary[k] for k in fields):
            raise ValueError(f"Historical summary differs from seed {seed}")
        if (result["randomization"]["seed"], result["randomization"]["profile"]) != (seed, "basic"):
            raise ValueError(f"Historical seed {seed} has different randomization")
        if not (1 <= result["steps"] <= MAX_STEPS):
            raise ValueError(f"Historical seed {seed} has an invalid episode length")
        rows.append(dict(seed=seed, result_path=str(path), result_sha256=sha256(path),
                         success=result["success"], cookies_in_target=result["cookies_in_target"],
                         eval_job_id=eval_id))
    write_or_verify(output / "evaluation/step20000/reused.json", dict(
        cumulative_step=BASE_STEP, architecture="native REKI", checkpoint=str(BASE), model_sha256=BASE_SHA,
        training_job_id=old_train["Id"], eval_job_id=eval_id, protocol=str(BASELINE / "episodes/manifest.json"),
        report=str(BASELINE / "report.json"), strict_successes=sum(row["success"] for row in rows), seeds=rows,
    ))


def cache_inputs(output, scratch, reki, vision, *, device_cache, feature_trial=None):
    if device_cache:
        input_path = output / "public100_input.json"
        if feature_trial is not None:
            cached = feature_trial.try_reload(reki.device, (N_FRAMES, *PATCH_SHAPE), input_path)
            if cached is not None:
                return checked_replay(reki, *cached, read_json(input_path))
        started = time.monotonic()
        patches, states, actions, windows, task, example, data = encode_train(
            reki, vision, smoke=False, full_public100=True,
        )
        write_or_verify(input_path, data)
        if feature_trial is not None:
            feature_trial.record_encode((patches, states, actions, windows, task, example), input_path,
                                        time.monotonic() - started)
        return checked_replay(reki, patches, states, actions, windows, task, example, data)
    scratch.mkdir(parents=True, exist_ok=True)
    patch_path = scratch / "patches.npy"
    arrays_path = scratch / "replay.npz"
    receipt_path = scratch / "complete.json"
    if receipt_path.exists():
        cached = read_json(receipt_path)
        if cached["plan"] != read_json(output / "public100_input.json") or any(
            sha256(scratch / name) != digest for name, digest in cached["files"].items()
        ):
            raise ValueError(f"DINO replay data failed verification: {scratch}")
        with np.load(arrays_path, allow_pickle=False) as arrays:
            offsets = arrays["offsets"]
            windows = np.split(arrays["windows"], offsets[:-1])
            states, actions, task, example = arrays["states"], arrays["actions"], str(arrays["task"]), arrays["example"]
        patches = torch.from_numpy(np.load(patch_path, mmap_mode="c", allow_pickle=False)).view(torch.bfloat16)
        data = cached["plan"]
    else:
        patches, states, actions, windows, task, example, data = encode_train(
            reki, vision, smoke=False, full_public100=True, patch_file=patch_path,
        )
        write_or_verify(output / "public100_input.json", data)
        np.savez(arrays_path, states=states, actions=actions, task=task, example=example,
                 windows=np.concatenate(windows), offsets=np.cumsum([len(window) for window in windows]))
        write_json(receipt_path, dict(plan=data, files={p.name: sha256(p) for p in (patch_path, arrays_path)}))
    return checked_replay(reki, patches, states, actions, windows, task, example, data)


def checked_replay(reki, patches, states, actions, windows, task, example, data):
    if data["train_episodes"] != list(range(100)) or len(states) != 42_681 or len(windows) != 40_781:
        raise ValueError("Replay did not expose the entire Public100 training dataset")
    return PackedReplay(reki, patches, states, actions, task, example), windows


def write_checkpoint(output, step, vision, expert, optimizer, scheduler, plan_sha, worker):
    final = output / f"checkpoint-{step}"
    if final.exists():
        raise FileExistsError(final)
    tmp = Path(tempfile.mkdtemp(dir=output, prefix=f".checkpoint-{step}-"))
    for name, module in (("projector", vision.projector), ("expert", expert)):
        save_file({k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()},
                  tmp / f"{name}.safetensors")
    torch.save(dict(optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                    python_rng=random.getstate()), tmp / "optimizer_state.pt")
    files = {p.name: dict(bytes=p.stat().st_size, sha256=sha256(p)) for p in sorted(tmp.iterdir())}
    write_json(tmp / "training_state.json", dict(
        cumulative_step=step, optimizer_updates_since_pilot=step - START, plan_sha256=plan_sha,
        checkpoint_path=str(final), training_job_id=worker, saved_at=utc_now(), files=files,
    ))
    tmp.rename(final)
    print(f"CHECKPOINT step={step} path={final}", flush=True)


def verify_checkpoint(output, step, *, with_optimizer=False):
    path = output / f"checkpoint-{step}"
    receipt = read_json(path / "training_state.json")
    if (
        receipt["cumulative_step"] != step or receipt["optimizer_updates_since_pilot"] != step - START
        or receipt["plan_sha256"] != sha256(output / "training_plan.json")
    ):
        raise ValueError(f"Checkpoint lineage mismatch: {path}")
    names = ["projector.safetensors", "expert.safetensors"]
    if with_optimizer:
        names.append("optimizer_state.pt")
    for name in names:
        f = path / name
        expected = receipt["files"][name]
        if f.stat().st_size != expected["bytes"] or sha256(f) != expected["sha256"]:
            raise ValueError(f"Checkpoint failed verification: {f}")
    return path, receipt


def load_components(path, vision, expert):
    vision.projector.load_state_dict(load_file(path / "projector.safetensors"), strict=True)
    expert.load_state_dict(load_file(path / "expert.safetensors"), strict=True)


def verify_completed_evaluation(output, step):
    dest = output / "evaluation" / f"step{step}"
    summary = read_json(dest / "summary.json")
    checkpoint = read_json(output / f"checkpoint-{step}" / "training_state.json")
    protocol_sha = sha256(dest / "protocol.json")
    if (summary["checkpoint"] != checkpoint or summary["protocol_sha256"] != protocol_sha
            or summary["completed_episodes"] != len(SCENES)
            or tuple(row["seed"] for row in summary["seeds"]) != SCENES):
        raise ValueError(f"The preceding {step} evaluation is incomplete or belongs to another checkpoint")
    for row in summary["seeds"]:
        seed = row["seed"]
        result_path = dest / "episodes" / str(seed) / "result.json"
        result = read_json(result_path)
        if (
            row["result_path"] != str(result_path) or sha256(result_path) != row["result_sha256"]
            or (result["seed"], result["protocol_sha256"], result["completed"]) != (seed, protocol_sha, True)
        ):
            raise ValueError(f"Unverified {step} result for seed {seed}")


def train(output, scratch, end, *, device_cache, continuation_sha=None, measure_feature_cache=False):
    use_vendor()
    from reki.policy.optim import StochasticRoundingAdamW
    from transformers import get_cosine_with_min_lr_schedule_with_warmup

    workers = output / "jobs"
    worker = job_id()
    receipt_path = workers / f"train-to-{end}-{worker}.json"
    receipt = dict(job_id=worker, pid=os.getpid(), target_step=end, started_at=utc_now(),
                   gpu=os.environ["CUDA_VISIBLE_DEVICES"], status="starting",
                   patch_cache="cuda" if device_cache else "disk")
    if continuation_sha:
        receipt["continuation_manifest_sha256"] = continuation_sha
    write_json(receipt_path, receipt)
    torch.manual_seed(SEED)
    random.seed(SEED)
    torch.set_float32_matmul_precision("high")
    pilot_state = read_json(storage() / PILOT / "action/no_force/expert_train.json")
    if pilot_state["flow"]["updates"] != PILOT_STEPS or pilot_state["weights"]["expert.safetensors"] != EXPERT_SHA:
        raise ValueError("The upstream pilot optimizer-step receipt does not match the selected weights")
    reki, vision, expert = load_initial()
    model = reki.policy.eval().requires_grad_(False)
    expert.train().requires_grad_(True)
    vision.projector.train().requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = StochasticRoundingAdamW(
        [dict(params=expert.parameters(), lr=EXPERT_LR), dict(params=vision.projector.parameters(), lr=PROJECTOR_LR)],
        betas=(0.9, 0.95), weight_decay=0.0, master_weights=True,
    )
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, num_warmup_steps=WARMUP, num_training_steps=MILESTONES[-1] - START, min_lr_rate=0.1,
    )
    plan_path = output / "training_plan.json"
    plan = dict(
        cumulative_base_steps=BASE_STEP, pilot_expert_updates=PILOT_STEPS, cumulative_initial_step=START,
        cumulative_target_step=MILESTONES[-1], new_optimizer_updates=MILESTONES[-1] - START,
        initialization="no-force pilot weights with fresh optimizer because the pilot saved components only",
        base_checkpoint=str(BASE), base_sha256=BASE_SHA, dino_sha256=DINO_SHA256,
        initial_projector_sha256=PROJECTOR_SHA, initial_expert_sha256=EXPERT_SHA,
        optimizer=dict(name="StochasticRoundingAdamW", master_weights=True, weight_decay=0.0,
                       betas=[0.9, 0.95], expert_lr=EXPERT_LR, projector_lr=PROJECTOR_LR, max_grad_norm=1.0),
        scheduler=dict(name="cosine", warmup_updates=WARMUP, min_lr_ratio=0.1),
        seed=SEED, batch_groups=BATCH, sampler="episode-safe sliding chunks; shuffled every epoch; preserve tail",
        chunk_length=CHUNK, max_register_history=HISTORY, history_stride_steps=CHUNK,
        objective="REKI Flow Matching", trainable=["projector", "action_expert"], force_inputs=False,
        dataset_manifest_sha256=sha256(ROOT / "manifests/artifacts.json"),
        source_manifest_sha256=sha256(output / "source.sha256"),
        versions={name: importlib.metadata.version(name) for name in ("torch", "timm", "transformers", "pyarrow")},
        target_milestones=list(MILESTONES), recovery_interval=RECOVERY_STEPS, evaluation_seeds=list(SCENES),
    )
    write_or_verify(plan_path, plan)
    plan_sha = sha256(plan_path)
    earlier = [int(p.name.split("-")[1]) for p in output.glob("checkpoint-*") if p.is_dir()]
    step = max(earlier, default=START)
    if step >= end:
        path, saved = verify_checkpoint(output, end, with_optimizer=True)
        if end == MILESTONES[-1]:
            write_or_verify(output / "training_done.json", dict(step=end, checkpoint=str(path),
                                                                 plan_sha256=plan_sha,
                                                                 job_id=saved["training_job_id"]))
        write_json(receipt_path, dict(receipt, status="verified_existing", end_step=end, ended_at=utc_now()))
        return
    resumed_rng = None
    if step > START:
        path, _ = verify_checkpoint(output, step, with_optimizer=True)
        load_components(path, vision, expert)
        state = torch.load(path / "optimizer_state.pt", map_location="cpu", weights_only=True)
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        if scheduler.last_epoch != step - START:
            raise ValueError("Scheduler step does not match the checkpoint")
        if state.get("next_cumulative_step", step + 1) != step + 1:
            raise ValueError("Snapshot resume step differs from its published checkpoint")
        resumed_rng = {name: value for name, value in state.items() if name.endswith("_rng")}
        if not continuation_sha:
            restore_rng(resumed_rng)
        del state
    publisher = CheckpointPublisher(output, plan_sha, worker, START, continuation_sha) if continuation_sha else None
    trial = FeatureCacheTrial(output, worker, end, publisher.busy) if measure_feature_cache else None
    with (trial or nullcontext()), (publisher or nullcontext()):
        replay, windows = cache_inputs(output, scratch, reki, vision, device_cache=device_cache, feature_trial=trial)
        if continuation_sha and resumed_rng is not None:
            restore_rng(resumed_rng)
        receipt.update(status="running", resume_step=step)
        write_json(receipt_path, receipt)

        n_batches = math.ceil(len(windows) / BATCH)
        tracked = (vision.projector[-1].weight, expert.registers)
        original = [p.detach().clone() for p in tracked] if step == START else None
        start_time = time.monotonic()
        sampler_epoch = -1
        first_grad = None
        next_step = step + 1
        for step in range(next_step, end + 1):
            if publisher is not None:
                publisher.check()
            epoch, batch_index = divmod(step - START - 1, n_batches)
            if sampler_epoch != epoch:
                order = np.random.default_rng([SEED, epoch]).permutation(len(windows))
                sampler_epoch = epoch
            batch_ids = order[batch_index * BATCH:(batch_index + 1) * BATCH]
            batch = replay.batch([windows[i] for i in batch_ids])
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at step {step}")
            loss.backward()
            if step == START + 1:
                first_grad = [float(p.grad.float().norm()) for p in tracked]
                if not all(math.isfinite(n) and n > 0 for n in first_grad) or any(
                    p.grad is not None for p in model.parameters() if not p.requires_grad
                ):
                    raise RuntimeError("Unexpected gradients in the projector/expert training gate")
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            if step == START + 5:
                changes = [float((p.detach() - old).abs().max()) for p, old in zip(tracked, original, strict=True)]
                if not all(math.isfinite(n) and n > 0 for n in changes):
                    raise RuntimeError("Projector and action expert must both change at the training gate")
                write_json(output / "optimizer_gate.json", dict(step=step, first_grad_norms=first_grad,
                                                                max_parameter_changes=changes, job_id=worker))
                del original
            if step == START + 1 or step % 25 == 0 or step == end:
                print(f"STEP {step}/{MILESTONES[-1]} loss={float(loss.detach()):.6f} norm={float(norm):.5f} "
                      f"elapsed={time.monotonic() - start_time:.2f}s peak={torch.cuda.max_memory_allocated()/2**30:.2f}GiB",
                      flush=True)
            if step == START + 5 or step % RECOVERY_STEPS == 0 or step == end:
                if publisher is not None:
                    publisher.submit(step, vision.projector, expert, optimizer, scheduler)
                else:
                    write_checkpoint(output, step, vision, expert, optimizer, scheduler, plan_sha, worker)
            if batch_index + 1 == n_batches and not (output / "first_full_epoch.json").exists():
                write_json(output / "first_full_epoch.json", dict(step=step, train_episodes=100, action_frames=42681,
                                                                  anchors=len(windows), updates=n_batches, job_id=worker))
    write_json(receipt_path, dict(receipt, status="completed", end_step=end, ended_at=utc_now()))
    if end == MILESTONES[-1]:
        write_or_verify(output / "training_done.json", dict(step=end, checkpoint=str(output / f"checkpoint-{end}"),
                                                             plan_sha256=plan_sha, job_id=worker))


def evaluate(output, step):
    use_vendor()
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

    from roboloop.evaluation import Progress, summarize
    from roboloop.policy import RekiA3Policy

    class ChunkPolicy(RekiA3Policy):
        def bind_env(self, env):
            super().bind_env(env)
            self.env = env

        def act(self, observation, task):
            action = super().act(observation, task)
            self.env.render_cameras = not self.queue
            return action

    class SlotProgress(Progress):
        def add_frame(self, observation, action, info, **kwargs):
            self.final_slots = sum(int(cookie) >= 0 for cookie in info["target_slot_occupancy"])
            super().add_frame(observation, action, info, **kwargs)

    path, checkpoint = verify_checkpoint(output, step)
    dest = output / "evaluation" / f"step{step}"
    worker = job_id()
    criteria = read_json(BASELINE / "episodes/manifest.json")["success_conditions"]
    protocol = dict(
        step=step, checkpoint=checkpoint, seeds=list(SCENES), task="2x5", profile="basic", source_column="1",
        control_hz=20, max_steps=MAX_STEPS, prompt_style="training", hold_steps=HOLD_STEPS,
        success_conditions=criteria, policy="DINO REKI action chunks without force or in-chunk action feedback",
        historical_protocol=str(BASELINE / "episodes/manifest.json"),
    )
    write_or_verify(dest / "protocol.json", protocol)
    protocol_sha = sha256(dest / "protocol.json")
    if (dest / "summary.json").exists():
        existing = read_json(dest / "summary.json")
        if existing["protocol_sha256"] != protocol_sha or tuple(row["seed"] for row in existing["seeds"]) != SCENES:
            raise ValueError("Existing summary does not match checkpoint/protocol")
        if all(sha256(row["result_path"]) == row["result_sha256"] for row in existing["seeds"]):
            return
        raise ValueError("Existing evaluation result failed digest verification")
    job_path = output / "jobs" / f"evaluate-{step}-{worker}.json"
    job = dict(job_id=worker, pid=os.getpid(), checkpoint=str(path), cumulative_step=step, started_at=utc_now(),
               gpu=os.environ["CUDA_VISIBLE_DEVICES"], status="running", result_root=str(dest))
    write_json(job_path, job)
    reki, vision, expert = load_initial()
    load_components(path, vision, expert)
    reki.policy.eval().requires_grad_(False)
    policy = ChunkPolicy(predictor=reki)
    results, seed_receipts = [], []
    for seed in SCENES:
        episode_dir = dest / "episodes" / str(seed)
        result_path = episode_dir / "result.json"
        if result_path.exists():
            result = read_json(result_path)
            if (result["seed"], result["protocol_sha256"], result["completed"]) != (seed, protocol_sha, True):
                raise ValueError(f"Incompatible prior seed result: {result_path}")
        else:
            attempt = episode_dir / "attempts" / worker
            attempt.mkdir(parents=True)
            write_json(attempt / "started.json", dict(seed=seed, job_id=worker, started_at=utc_now(),
                                                      protocol_sha256=protocol_sha, checkpoint=str(path)))
            benchmark = make_cookie_benchmark(
                task="2x5", profile="basic", source_column="1", prompt_style="training",
                strict_policy_completion=True, success_hold_steps=HOLD_STEPS, max_steps=MAX_STEPS,
                slot_tolerance_m=tuple(criteria["slot_tolerance_m"]),
                wall_contact_tolerance_m=criteria["wall_contact_tolerance_m"],
            )
            env = benchmark.create_env(render_cameras=True)
            observer = SlotProgress(attempt, seed)
            try:
                score = benchmark.run_episode(policy, seed, env=env, diagnostic=observer)
            finally:
                observer.close()
                env.close()
            result = dict(seed=seed, cumulative_step=step, completed=True, strict_success=bool(score.success),
                          final_placed=int(score.cookies_in_target), final_slots=observer.final_slots,
                          score=score.to_dict(), checkpoint=str(path), training_job_id=checkpoint["training_job_id"],
                          eval_job_id=worker, protocol_sha256=protocol_sha, result_path=str(result_path), time=utc_now())
            write_json(result_path, result)
            print(f"EVAL step={step} seed={seed} strict={score.success} placed={score.cookies_in_target} "
                  f"slots={observer.final_slots} steps={score.steps}", flush=True)
        results.append(result)
        seed_receipts.append(dict(seed=seed, eval_job_id=result["eval_job_id"], result_path=str(result_path),
                                  result_sha256=sha256(result_path)))
    write_json(dest / "summary.json", dict(
        **summarize(results), protocol_sha256=protocol_sha, seeds=seed_receipts,
        sum_final_slots=sum(r["final_slots"] for r in results), checkpoint=checkpoint,
    ))
    write_json(job_path, dict(job, status="completed", end_time=utc_now(), validated_seeds=len(results)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("baseline", "train", "evaluate"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--step", choices=MILESTONES, type=int)
    parser.add_argument("--scratch", type=Path)
    parser.add_argument("--gpu-replay", action="store_true", help="Keep the frozen bfloat16 features in GPU memory")
    parser.add_argument("--async-checkpoints", action="store_true", help="Publish snapshots on a background thread")
    parser.add_argument("--feature-cache-trial", action="store_true", help="Compare CFS BF16 reload with recomputation")
    args = parser.parse_args()
    if args.phase != "baseline" and args.step is None:
        parser.error("--step is required for training and evaluation")
    if args.phase == "train" and args.scratch is None:
        parser.error("--scratch is required for training")
    if args.async_checkpoints and (args.phase != "train" or args.step not in MILESTONES[1:]):
        parser.error("Asynchronous checkpoints begin after the verified 30k evaluation")
    if args.feature_cache_trial and not (args.gpu_replay and args.async_checkpoints):
        parser.error("The feature-cache trial requires GPU replay and asynchronous checkpoints")
    output = args.output.resolve()
    with process_lock(output / "run.lock"):
        if args.phase == "baseline":
            verify_baseline(output)
        elif args.phase == "train":
            manifest_sha = None
            if args.async_checkpoints:
                verify_completed_evaluation(output, MILESTONES[MILESTONES.index(args.step) - 1])
                manifest_sha = sha256(output / "continuation-source.sha256")
            train(output, args.scratch, args.step, device_cache=args.gpu_replay, continuation_sha=manifest_sha,
                  measure_feature_cache=args.feature_cache_trial)
        else:
            evaluate(output, args.step)


if __name__ == "__main__":
    main()

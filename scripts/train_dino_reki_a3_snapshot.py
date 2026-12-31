"""Continue DINO–REKI on the same immutable A3 snapshot as the VEGA run."""

from __future__ import annotations

import argparse
import datetime as dt
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

from dino_reki_async_io import CheckpointPublisher, restore_rng
from probe_dino_reki_alignment import Frame, inference_sample, use_vendor
from run_dino_reki_public100_50k import load_components, verify_checkpoint
from train_dino_reki_public100_joint import EXPERT_LR, HISTORY, PROJECTOR_LR, TOKENS, WARMUP, load_initial
from train_vega_a3 import assignments
from vega_a3_data import ACTION, STATE, A3Replay, CHUNK, SOURCES, file_sha, publish_json, read_json

BASE_STEP, PILOT_START, TRAIN_STEPS = 50000, 20280, 5000
CACHE_FRAMES, ENCODE_BATCH = 1024, 12


class RegisterReplay:
    def __init__(self, index, reki, vision):
        from reki.data.robotics.normalization import normalize_feature
        from reki.data.robotics.registry import DATASETS
        from reki.data.robotics.transforms import negate_gripper_dims
        from reki.inference.features import prep_eval_state
        from reki.inference.spec import select_stats

        self.data = A3Replay(index, normalized=False)
        self.reki, self.vision = reki, vision
        spec = reki.spec
        state_stats, action_stats = select_stats(reki.stats, spec.per_task_stats, None)
        self.states = prep_eval_state(torch.from_numpy(self.data.states), state_stats, dataset=spec.dataset)
        actions = torch.from_numpy(self.data.actions).to(reki.device)
        self.actions = normalize_feature(actions, action_stats)
        negate_gripper_dims(self.actions, DATASETS[spec.dataset].gripper_flip_action)
        if not torch.isfinite(self.actions).all() or not torch.isfinite(self.states).all():
            raise ValueError("Nonfinite state or actions after REKI normalization")
        valid = self.data.valid
        self.episode_starts = np.flatnonzero(valid & ~np.r_[False, valid[:-1]])
        self.patches, self.text = OrderedDict(), {}

    def context(self, anchor):
        if not self.data.valid[anchor]:
            raise ValueError("Anchor lacks a full action chunk")
        begin = self.episode_starts[np.searchsorted(self.episode_starts, anchor, side="right") - 1]
        depth = min(HISTORY - 1, (anchor - begin) // CHUNK)
        return tuple(range(anchor - CHUNK * depth, anchor + 1, CHUNK))

    @torch.no_grad()
    def encode(self, windows):
        needed = tuple(dict.fromkeys(frame for window in windows for frame in window))
        for frame in needed:
            if frame in self.patches:
                self.patches.move_to_end(frame)
        missing = [frame for frame in needed if frame not in self.patches]
        for offset in range(0, len(missing), ENCODE_BATCH):
            frames = missing[offset:offset + ENCODE_BATCH]
            rgb = torch.from_numpy(np.stack([np.stack(self.data.images_at(frame)) for frame in frames]))
            features = self.vision.encoder(rgb.to(self.reki.device))
            for frame, patch in zip(frames, features, strict=True):
                self.patches[frame] = patch
        for frame in needed:
            self.patches.move_to_end(frame)
        while len(self.patches) > CACHE_FRAMES:
            self.patches.popitem(last=False)

    def batch(self, source, selections):
        from reki.data.robotics.collate import combined_collate

        anchors, instructions = [], []
        for group, row in selections:
            file, tasks = self.data.groups[source][group]
            anchor = file["offset"] + row
            anchors.append(anchor)
            instructions.append(tasks[str(int(self.data.tasks[anchor]))])
        windows = [self.context(anchor) for anchor in anchors]
        self.encode(windows)
        items = []
        for anchor, window, task in zip(anchors, windows, instructions, strict=True):
            if task not in self.text:
                sample = inference_sample(
                    self.reki, Frame(0, 0, task, np.stack(self.data.images_at(anchor)),
                                     self.data.states[anchor], self.data.actions[anchor:anchor + CHUNK]),
                )
                template = {k: v for k, v in sample["vision_inputs"][0].items() if k != "pixel_values"}
                self.text[task] = sample[TOKENS], template
            tokens, template = self.text[task]
            spec = self.reki.spec
            items.append({"group_items": [{
                TOKENS: tokens,
                "vision_inputs": {**template, "pixel_values": self.patches[frame]},
                STATE: self.states[frame],
                ACTION: self.actions[frame:frame + CHUNK],
                "camera_indices": spec.camera_indices,
                "state_mlp_embodiment": spec.embodiment,
                "chunk_size": CHUNK,
            } for frame in window]})
        batch = combined_collate(items)
        batch["seq_lens"] = batch["seq_lens"].to(self.reki.device)
        return batch


def train(args):
    use_vendor()
    from reki.policy.optim import StochasticRoundingAdamW
    from transformers import get_cosine_with_min_lr_schedule_with_warmup

    root, base, index = args.output.resolve(), args.base.resolve(), args.index.resolve()
    root.mkdir(parents=True, exist_ok=True)
    checkpoint, source_receipt = verify_checkpoint(base, BASE_STEP, with_optimizer=True)
    source_manifest = root.parent / "provenance/source.sha256"
    settings = dict(
        initial_step=BASE_STEP, expected_new_updates=args.steps, cumulative_target=BASE_STEP + args.steps,
        source_training_job_id=source_receipt["training_job_id"], checkpoint=str(checkpoint),
        checkpoint_files=source_receipt["files"], checkpoint_state_sha256=file_sha(checkpoint / "training_state.json"),
        dataset_index=str(index), dataset_index_sha256=file_sha(index),
        optimizer="restore StochasticRoundingAdamW moments and master weights; restart the LR schedule",
        lr=dict(expert=EXPERT_LR, projector=PROJECTOR_LR),
        lr_warmup=min(WARMUP, max(1, args.steps // 3)), min_lr_ratio=0.1,
        trainable=["action_expert", "projector"], force_inputs=False, history=HISTORY,
        history_stride=CHUNK, action_chunk_shape=[CHUNK, 8], batch=args.batch, sample_seed=args.seed,
        sample_schedule="prefix of the 20000-step VEGA source and anchor schedule" if args.steps > 3 else
                        "smoke: one update per source",
        normalization="REKI 50k proprio and action statistics with original gripper convention",
        features="frozen DINOv3 BF16 patches, encoded on demand with bounded GPU cache",
        training_sources_sha256=file_sha(source_manifest),
    )
    plan = root / "training_plan.json"
    if plan.exists():
        if settings != read_json(plan):
            raise ValueError("Resume recipe mismatch")
    else:
        publish_json(plan, settings)
    plan_sha = file_sha(plan)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    torch.set_num_threads(3)
    torch.set_float32_matmul_precision("high")
    reki, vision, expert = load_initial()
    model = reki.policy.eval().requires_grad_(False)
    expert.train().requires_grad_(True)
    vision.projector.train().requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = StochasticRoundingAdamW(
        [dict(params=expert.parameters(), lr=EXPERT_LR), dict(params=vision.projector.parameters(), lr=PROJECTOR_LR)],
        betas=(0.9, 0.95), weight_decay=0.0, master_weights=True,
    )
    saved = max((int(p.name.split("-")[1]) for p in root.glob("checkpoint-*") if p.is_dir()), default=BASE_STEP)
    if saved > BASE_STEP:
        checkpoint, _ = verify_checkpoint(root, saved, with_optimizer=True)
    load_components(checkpoint, vision, expert)
    state = torch.load(checkpoint / "optimizer_state.pt", map_location="cpu", weights_only=True)
    optimizer.load_state_dict(state["optimizer"])
    for group, lr in zip(optimizer.param_groups, (EXPERT_LR, PROJECTOR_LR), strict=True):
        group["lr"] = group["initial_lr"] = lr
    scheduler = get_cosine_with_min_lr_schedule_with_warmup(
        optimizer, num_warmup_steps=settings["lr_warmup"], num_training_steps=args.steps, min_lr_rate=0.1,
    )
    if saved > BASE_STEP:
        scheduler.load_state_dict(state["scheduler"])
        if (scheduler.last_epoch, state["next_cumulative_step"]) != (saved - BASE_STEP, saved + 1):
            raise ValueError("Checkpoint schedule is inconsistent with its cumulative step")
        for group, lr in zip(optimizer.param_groups, scheduler.get_last_lr(), strict=True):
            group["lr"] = lr
    rng = {name: value for name, value in state.items() if name.endswith("_rng")}
    del state
    replay = RegisterReplay(index, reki, vision)
    shared_sources = assignments(replay.data, 20000 if args.steps > 3 else args.steps, args.batch, args.seed)
    sources = shared_sources[:args.steps]
    selections = {
        source: replay.data.schedule(source, shared_sources.count(source) * args.batch, args.seed + i + 1)
        [:sources.count(source) * args.batch]
        for i, source in enumerate(SOURCES)
    }
    cursors = {source: sources[:saved - BASE_STEP].count(source) * args.batch for source in SOURCES}
    publish_json(root / "sampling.json", {
        source: dict(draws=len(rows), distinct_anchors=len(set(rows)), source_files=len(replay.data.groups[source]),
                     selected_files=len({file for file, _ in rows}))
        for source, rows in selections.items()
    })
    restore_rng(rng)
    job = f"{os.environ.get('ROBOLOOP_REKI_SNAPSHOT_JOB', 'interactive')}-{os.getpid()}"
    publish_json(root / "worker.json", dict(id=job, pid=os.getpid(), resume_step=saved, target=BASE_STEP + args.steps))
    started = time.monotonic()
    with CheckpointPublisher(root, plan_sha, job, PILOT_START, settings["training_sources_sha256"]) as saver:
        for step in range(saved + 1, BASE_STEP + args.steps + 1):
            saver.check()
            source = sources[step - BASE_STEP - 1]
            at = cursors[source]
            batch = replay.batch(source, selections[source][at:at + args.batch])
            cursors[source] += args.batch
            optimizer.zero_grad(set_to_none=True)
            loss, _ = model(batch)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite REKI loss at {step}")
            loss.backward()
            if step == BASE_STEP + 1:
                watched = (vision.projector[-1].weight, expert.registers)
                gradients = [float(p.grad.float().norm()) for p in watched]
                if any(not np.isfinite(value) or value <= 0 for value in gradients) or any(
                    p.grad is not None for p in model.parameters() if not p.requires_grad
                ):
                    raise RuntimeError("REKI expert/projector gradient gate failed")
                publish_json(root / "optimizer_gate.json", dict(step=step, gradient_l2=gradients, job_id=job))
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            relative = step - BASE_STEP
            if relative <= 5 or relative % 25 == 0 or relative == args.steps:
                print(f"STEP {step} (+{relative}/{args.steps}) source={source} loss={float(loss.detach()):.6f} "
                      f"grad={float(norm):.5f} elapsed_s={time.monotonic() - started:.1f} "
                      f"peak_GiB={torch.cuda.max_memory_allocated()/2**30:.2f}", flush=True)
            if relative % args.save_every == 0 or relative == args.steps:
                saver.submit(step, vision.projector, expert, optimizer, scheduler)
    publish_json(root / "complete.json", dict(step=BASE_STEP + args.steps, new_updates=args.steps,
                  job_id=job, ended_at=dt.datetime.now(dt.timezone.utc).isoformat(), examples=cursors))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--index", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()
    if not 0 < args.steps <= TRAIN_STEPS or args.batch < 1 or args.save_every < 1:
        parser.error("Invalid REKI snapshot training dimensions")
    train(args)

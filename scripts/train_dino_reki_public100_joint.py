"""Continue the DINOv3 projector and REKI action expert, without force inputs."""

from __future__ import annotations

import argparse
import io
import math
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from align_dino_reki_public100 import IMAGE_COLS, N_FRAMES, PATCH_SHAPE, provenance, verify_source
from PIL import Image
from probe_dino_reki_alignment import (
    DINO,
    DINO_SHA256,
    ROOT,
    DinoEncoder,
    DinoVisionBridge,
    Frame,
    inference_sample,
    install_dino_vision,
    read_json,
    sha256,
    storage,
    use_vendor,
)
from safetensors.torch import load_file, save_file
from transformers.modeling_outputs import BaseModelOutputWithPooling

from roboloop.common import load_yaml, process_lock, write_json  # noqa: E402

PILOT = "runs/dino_reki_public100_touch_v1"
BASE_SHA = "dcd252adec492f5673cb6109241011cbecf40d8485d2445f66fd96b681256640"
PROJECTOR_SHA = "2c155cfec09050127f4151814352e8806df9b1dfc46bdbb1dbfe767e943b218d"
EXPERT_SHA = "428ebda70075873d53a9a038d6d246b9551c9cef98c92b236ad58e3f2bfc46e9"
PROPRIO_FEEDBACK_SHA = "3d5815059d28ea03036a19f578109a85c4b7433d9505c62ea198fe5de010f481"
PROTOCOL = ROOT / "configs/eval/basic20_39000.yaml"
PILOT_SEEDS = tuple(range(37010, 37016))
EXTRA_STEPS, SAVE_EVERY = 20_000, 5_000
CHUNK, HISTORY, BATCH, SEED = 20, 3, 16, 2024
EXPERT_LR, PROJECTOR_LR, WARMUP = 1e-5, 3e-6, 100
STATE, ACTION, TOKENS = "observation.state", "action", "observation.language.tokens"


class CachedDinoBridge(DinoVisionBridge):
    """Project fixed pre-merger patches during training; RGB remains the inference input."""

    def forward(self, pixel_values, *, grid_thw, return_dict=True):
        if pixel_values.shape[1:] != PATCH_SHAPE[1:]:
            return super().forward(pixel_values, grid_thw=grid_thw, return_dict=return_dict)
        expected = grid_thw.new_tensor([1, self.encoder.grid, self.encoder.grid])
        if not return_dict or not torch.equal(grid_thw, expected.expand(len(pixel_values), 3)):
            raise ValueError("Cached DINO patch geometry does not match the REKI placeholders")
        tokens = self.project(pixel_values).flatten(0, 1).to(self.dtype)
        return BaseModelOutputWithPooling(pooler_output=tokens)


def load_initial():
    from align_dino_reki_public100 import load_base

    pilot = storage() / PILOT
    projector = pilot / "bridge/projector.safetensors"
    expert_path = pilot / "action/no_force/expert.safetensors"
    online = read_json(pilot / "online_parallel_v1/plan.json")
    if (online["base_sha256"], online["dino_sha256"], online["bridge_sha256"]) != (
        BASE_SHA, DINO_SHA256, PROJECTOR_SHA,
    ) or online["weight_sha256"]["no_force"] != {
        "expert.safetensors": EXPERT_SHA, "feedback.safetensors": PROPRIO_FEEDBACK_SHA,
    } or online["modes"]["no_force"] != ["no_force", False, True]:
        raise ValueError("Saved paired-run receipt does not match the no-force pilot")
    if sha256(projector) != PROJECTOR_SHA or sha256(expert_path) != EXPERT_SHA:
        raise ValueError("Benchmarked no-force weights failed digest verification")
    reki = load_base("cuda:0")
    if (reki.train_cfg.history_k, reki.train_cfg.history_stride_s) != (HISTORY, 1.0):
        raise ValueError("Expected a three-observation register history at one-second stride")
    vision = CachedDinoBridge(DinoEncoder.from_weights(storage() / DINO), 2048)
    vision.projector.load_state_dict(load_file(projector), strict=True)
    install_dino_vision(reki, vision)
    expert = reki.policy.model.vlm_with_expert.action_expert
    expert.load_state_dict(load_file(expert_path), strict=True)
    return reki, vision, expert


@torch.no_grad()
def encode_train(reki, bridge, *, smoke, full_public100=False, patch_file=None):
    raw, shards, plan, episodes, frames = provenance()
    task_file = next(
        f for f in read_json(ROOT / "manifests/artifacts.json")["data"]["files"]
        if f["name"] == "meta/tasks.parquet"
    )
    verify_source(raw / task_file["name"], task_file)
    tasks = pq.read_table(raw / task_file["name"]).to_pylist()
    if len(tasks) != 1 or tasks[0]["task_index"] != 0:
        raise ValueError("Expected one public100 instruction")
    task = tasks[0]["task"]
    if full_public100:
        selected = sorted(set(plan["train_episodes"]) | set(plan["validation_episodes"]))
        if selected != list(range(100)) or smoke:
            raise ValueError("Full Public100 training requires all 100 episodes")
    else:
        selected = plan["train_episodes"][:2] if smoke else plan["train_episodes"]
    keep = np.isin(episodes, selected)
    n = int(keep.sum())
    if patch_file is None:
        patches = torch.empty(n, *PATCH_SHAPE, dtype=bridge.dtype, device=reki.device)
    else:
        if bridge.dtype != torch.bfloat16:
            raise TypeError("Disk-backed DINO patches must store bf16 bits")
        mapped = np.lib.format.open_memmap(patch_file, mode="w+", dtype=np.int16, shape=(n, *PATCH_SHAPE))
        patches = torch.from_numpy(mapped).view(torch.bfloat16)
    states = np.empty((n, 8), dtype=np.float32)
    actions = np.empty_like(states)
    columns = ["index", "episode_index", "frame_index", "task_index", STATE, ACTION, *IMAGE_COLS]
    cursor = written = 0
    example = None
    for entry in shards:
        path = raw / entry["name"]
        reader = pq.ParquetFile(path)
        end = cursor + reader.metadata.num_rows
        if not keep[cursor:end].any():
            cursor = end
            continue
        verify_source(path, entry)
        for batch in reader.iter_batches(batch_size=32, columns=columns):
            stop = cursor + batch.num_rows
            rows = np.flatnonzero(keep[cursor:stop])
            if len(rows):
                batch = batch.take(rows)
                keys = (np.arange(cursor, stop), episodes[cursor:stop], frames[cursor:stop])
                for i, key in enumerate(keys):
                    np.testing.assert_array_equal(batch.column(i).to_numpy(), key[rows])
                if (batch.column(3).to_numpy() != 0).any():
                    raise ValueError("Unexpected task_index")
                dst = slice(written, written + len(rows))
                states[dst] = batch.column(4).to_pylist()
                actions[dst] = batch.column(5).to_pylist()
                cameras = [batch.column(i).field("bytes").to_pylist() for i in range(6, 9)]
                rgb = []
                for packed in zip(*cameras, strict=True):
                    for blob in packed:
                        with Image.open(io.BytesIO(blob)) as image:
                            if image.mode != "RGB" or image.size != (256, 256):
                                raise ValueError("Unexpected public100 RGB shape or mode")
                            rgb.append(np.asarray(image))
                if example is None:
                    example = np.stack(rgb[:3])
                rgb = torch.from_numpy(np.stack(rgb)).to(reki.device)
                features = bridge.encoder.encode_images(rgb).reshape(len(rows), *PATCH_SHAPE)
                if not torch.isfinite(features).all():
                    raise FloatingPointError("DINOv3 cache contains nonfinite values")
                patches[dst].copy_(features)
                written += len(rows)
            cursor = stop
        print(f"DINO train cache {written}/{n} frames", flush=True)
    if cursor != N_FRAMES or written != n or example is None:
        raise ValueError("Incomplete public100 cache")
    if not np.isfinite(states).all() or not np.isfinite(actions).all():
        raise ValueError("Nonfinite demonstration state/action")
    if np.any((actions[:, 7] < 0) | (actions[:, 7] > 1)):
        raise ValueError("Expected normalized absolute gripper opening")
    ea, fa = episodes[keep], frames[keep]
    lengths = np.bincount(ea)
    anchors = np.flatnonzero(fa + CHUNK <= lengths[ea])
    if len(anchors) != n - (CHUNK - 1) * len(selected):
        raise ValueError("Missing full one-second training chunks")
    windows = [r - CHUNK * np.arange(min(HISTORY - 1, fa[r] // CHUNK), -1, -1) for r in anchors]
    if not all(np.all(ea[w] == ea[w[-1]]) for w in windows):
        raise ValueError("Register history crossed an episode boundary")
    if full_public100:
        plan.update(previous_validation_episodes=plan.pop("validation_episodes"), validation_episodes=[],
                    n_validation_frames=0, scope="all Public100 episodes and every action row",
                    objective="REKI Flow Matching on the full Public100 release")
        plan.pop("optimizer")
        plan.pop("caveat")
        covered = np.zeros(n + 1, dtype=np.int64)
        np.add.at(covered, anchors, 1)
        np.add.at(covered, anchors + CHUNK, -1)
        if (covered[:-1].cumsum() == 0).any():
            raise ValueError("Public100 action targets do not cover every demonstration row")
    if patch_file is not None:
        mapped.flush()
    plan.update(train_episodes=selected, n_train_frames=n, full_chunk_anchors=len(windows))
    return patches, states, actions, windows, task, example, plan


class PackedReplay:
    def __init__(self, reki, patches, states, actions, task, example):
        from reki.data.robotics.normalization import normalize_feature
        from reki.data.robotics.registry import DATASETS
        from reki.data.robotics.transforms import negate_gripper_dims
        from reki.inference.features import prep_eval_state
        from reki.inference.spec import select_stats

        self.reki, self.patches = reki, patches
        spec = reki.spec
        state_stats, action_stats = select_stats(reki.stats, spec.per_task_stats, None)
        self.states = prep_eval_state(torch.from_numpy(states), state_stats, dataset=spec.dataset)
        self.actions = normalize_feature(torch.from_numpy(actions).to(reki.device), action_stats)
        negate_gripper_dims(self.actions, DATASETS[spec.dataset].gripper_flip_action)
        sample = inference_sample(reki, Frame(0, 0, task, example, states[0], actions[:CHUNK]))
        self.tokens = sample[TOKENS]
        self.vision = {k: v for k, v in sample["vision_inputs"][0].items() if k != "pixel_values"}

    def batch(self, windows):
        from reki.data.robotics.collate import combined_collate

        frame_ids = np.concatenate(windows)
        patches = self.patches[frame_ids].to(self.reki.device) if self.patches.device.type == "cpu" else None

        def row(r, patch):
            return {
                TOKENS: self.tokens,
                "vision_inputs": {**self.vision, "pixel_values": patch},
                STATE: self.states[r],
                ACTION: self.actions[r:r + CHUNK],
                "camera_indices": self.reki.spec.camera_indices,
                "state_mlp_embodiment": self.reki.spec.embodiment,
                "chunk_size": CHUNK,
            }

        frame_patches = iter(patches) if patches is not None else (self.patches[r] for r in frame_ids)
        batch = combined_collate([{"group_items": [row(r, next(frame_patches)) for r in window]}
                                  for window in windows])
        batch["seq_lens"] = batch["seq_lens"].to(self.reki.device)
        return batch


def save_checkpoint(output, updates, vision, expert):
    path = output / f"checkpoint-{updates}"
    path.mkdir()
    hashes = {}
    for name, module in (("projector", vision.projector), ("expert", expert)):
        dest = path / f"{name}.safetensors"
        save_file({k: v.detach().cpu().contiguous() for k, v in module.state_dict().items()}, dest)
        hashes[dest.name] = sha256(dest)
    write_json(path / "training_state.json", dict(
        step=updates, additional_updates=updates, optimizer_resume=False,
        base_sha256=BASE_SHA, dino_sha256=DINO_SHA256, initial_projector_sha256=PROJECTOR_SHA,
        initial_expert_sha256=EXPERT_SHA,
        weights=hashes,
    ))


def train(output, smoke=False):
    use_vendor()
    from reki.policy.optim import StochasticRoundingAdamW
    from transformers import get_cosine_with_min_lr_schedule_with_warmup

    updates = 12 if smoke else EXTRA_STEPS
    torch.manual_seed(SEED)
    torch.set_float32_matmul_precision("high")
    reki, vision, expert = load_initial()
    patches, states, actions, windows, task, example, data_plan = encode_train(reki, vision, smoke=smoke)
    replay = PackedReplay(reki, patches, states, actions, task, example)
    model = reki.policy
    model.eval().requires_grad_(False)
    expert.train().requires_grad_(True)
    vision.projector.train().requires_grad_(True)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = StochasticRoundingAdamW(
        [dict(params=expert.parameters(), lr=EXPERT_LR), dict(params=vision.projector.parameters(), lr=PROJECTOR_LR)],
        betas=(0.9, 0.95), weight_decay=0.0, master_weights=True,
    )
    schedule = get_cosine_with_min_lr_schedule_with_warmup(
        opt, num_warmup_steps=(2 if smoke else WARMUP), num_training_steps=updates, min_lr_rate=0.1,
    )
    write_json(output / "training_plan.json", dict(
        smoke=smoke, initialization=str(storage() / PILOT / "action/no_force"), base_sha256=BASE_SHA,
        dino_sha256=DINO_SHA256, projector_initial_sha256=PROJECTOR_SHA,
        expert_initial_sha256=EXPERT_SHA, evaluation_proprio_feedback_sha256=PROPRIO_FEEDBACK_SHA,
        new_updates=updates, seed=SEED, batch_groups=BATCH, objective="native REKI Flow Matching",
        expert_lr=EXPERT_LR, projector_lr=PROJECTOR_LR, force_inputs=False,
        optimizer="fresh StochasticRoundingAdamW; warmup + cosine; no old optimizer state",
        evaluation_protocol_sha256=sha256(PROTOCOL), evaluation_pilot_seeds=PILOT_SEEDS,
        split=data_plan, trainable_modules=["visual.projector", "action_expert"],
    ))
    rng = np.random.default_rng(SEED)
    per_epoch = len(windows) // BATCH
    tracked = (vision.projector[-1].weight, expert.registers)
    initial = [p.detach().clone() for p in tracked]
    start = time.monotonic()
    first_grad = None
    for step in range(1, updates + 1):
        offset = (step - 1) % per_epoch * BATCH
        if not offset:
            order = rng.permutation(len(windows))
        batch = replay.batch([windows[i] for i in order[offset:offset + BATCH]])
        opt.zero_grad(set_to_none=True)
        loss, _ = model(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite loss at update {step}")
        loss.backward()
        if step == 1:
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise RuntimeError("A frozen parameter received a gradient")
            first_grad = [float(p.grad.float().norm()) for p in tracked]
            if not all(math.isfinite(g) and g > 0 for g in first_grad):
                raise RuntimeError(f"Projector and expert both need nonzero gradients: {first_grad}")
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step == 5:
            deltas = [float((p.detach() - q).abs().max()) for p, q in zip(tracked, initial, strict=True)]
            if not all(math.isfinite(d) and d > 0 for d in deltas):
                raise RuntimeError(f"Projector/expert did not update: {deltas}")
            write_json(output / "optimizer_gate.json", dict(
                updates=step, order=["projector_last_weight", "register_bank"],
                first_grad_l2=first_grad, max_weight_changes=deltas,
            ))
        if step == 1 or step % 25 == 0 or step == updates:
            print(f"update={step}/{updates} loss={float(loss):.6f} grad={float(norm):.5f} "
                  f"elapsed_s={time.monotonic() - start:.2f} "
                  f"peak_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
        if step % SAVE_EVERY == 0 or step == updates:
            save_checkpoint(output, step, vision, expert)
    write_json(output / "training_done.json", dict(
        additional_updates=updates, final_checkpoint=f"checkpoint-{updates}", smoke=smoke,
    ))


def evaluate(output, smoke=False):
    use_vendor()
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

    from roboloop.evaluation import Progress, summarize
    from roboloop.reki_tactile import FORCE_DIM, ChunkFeedback, ForceFeatures, TactileA3Policy

    class NoForcePolicy(TactileA3Policy):
        def bind_env(self, env):
            super().bind_env(env)
            self.env = env

        def act(self, observation, task):
            # Preserve the benchmarked proprio-only branch, with no force supplied at all.
            inputs = {k: value for k, value in observation.items() if k != "observation.force"}
            action = super().act(inputs, task)
            self.env.render_cameras = not self.queue
            return action

    class SlotProgress(Progress):
        def add_frame(self, observation, action, info, **kwargs):
            self.final_slots = sum(int(cookie) >= 0 for cookie in info["target_slot_occupancy"])
            super().add_frame(observation, action, info, **kwargs)

    done = read_json(output / "training_done.json")
    if done["smoke"] != smoke or done["additional_updates"] != (12 if smoke else EXTRA_STEPS):
        raise ValueError("Cannot evaluate an incomplete or different training run")
    checkpoint = output / done["final_checkpoint"]
    receipt = read_json(checkpoint / "training_state.json")
    if (receipt["additional_updates"], receipt["base_sha256"], receipt["initial_expert_sha256"]) != (
        done["additional_updates"], BASE_SHA, EXPERT_SHA,
    ):
        raise ValueError("Final checkpoint receipt mismatch")
    for name in ("expert.safetensors", "projector.safetensors"):
        if sha256(checkpoint / name) != receipt["weights"][name]:
            raise ValueError(f"Unexpected final checkpoint digest: {name}")
    cfg = load_yaml(PROTOCOL)
    seeds = list(PILOT_SEEDS[:1] if smoke else (*PILOT_SEEDS, *cfg["seeds"]))
    budget = 25 if smoke else cfg["max_steps"]
    reki, bridge, expert = load_initial()
    reki.policy.eval().requires_grad_(False)
    feedback_path = storage() / PILOT / "action/no_force/feedback.safetensors"
    if sha256(feedback_path) != PROPRIO_FEEDBACK_SHA:
        raise ValueError("Proprio-only feedback weights do not match the tested policy")
    feedback = ChunkFeedback()
    feedback.load_state_dict(load_file(feedback_path), strict=True)
    policy = NoForcePolicy(
        reki, ForceFeatures(torch.zeros(FORCE_DIM), torch.ones(FORCE_DIM)),
        feedback, use_force=False,
    )
    for arm in ("dino_initial", "dino_continued"):
        if arm == "dino_continued":
            expert.load_state_dict(load_file(checkpoint / "expert.safetensors"), strict=True)
            bridge.projector.load_state_dict(load_file(checkpoint / "projector.safetensors"), strict=True)
        results = []
        for seed in seeds:
            dest = output / "evaluation" / arm / str(seed)
            dest.mkdir(parents=True, exist_ok=True)
            result_file = dest / "result.json"
            if result_file.exists():
                results.append(read_json(result_file))
                continue
            benchmark = make_cookie_benchmark(
                task=cfg["task"], profile=cfg["profile"], source_column=str(cfg["source_column"]),
                strict_policy_completion=True, success_hold_steps=cfg["success_hold_steps"], max_steps=budget,
            )
            env = benchmark.create_env(render_cameras=True)
            observer = SlotProgress(dest, seed)
            try:
                score = benchmark.run_episode(policy, seed, env=env, diagnostic=observer)
            finally:
                observer.close()
                env.close()
            result = dict(
                completed=True, strict_success=bool(score.success), final_placed=int(score.cookies_in_target),
                final_slots=observer.final_slots, score=score.to_dict(),
            )
            write_json(result_file, result)
            results.append(result)
            print(f"{arm} seed={seed} strict={score.success} cookies={score.cookies_in_target} "
                  f"slots={observer.final_slots} steps={score.steps}", flush=True)
        write_json(output / "evaluation" / arm / "summary.json", dict(
            **summarize(results), final_slots=sum(r["final_slots"] for r in results), seeds=seeds,
            max_steps=budget, smoke=smoke, force_inputs=False,
            base_sha256=BASE_SHA, projector_initial_sha256=PROJECTOR_SHA,
            expert_initial_sha256=EXPERT_SHA, proprio_feedback_sha256=PROPRIO_FEEDBACK_SHA,
            continued_checkpoint=receipt if arm == "dino_continued" else None,
        ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("train", "evaluate"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true", help="12 updates and 25-step infrastructure check only")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with process_lock(args.output / "run.lock"):
        if args.phase == "train":
            if (args.output / "training_plan.json").exists():
                raise FileExistsError("Choose a new run directory for training")
            train(args.output, args.smoke)
        else:
            evaluate(args.output, args.smoke)

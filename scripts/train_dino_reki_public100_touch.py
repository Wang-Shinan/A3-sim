"""Paired public100 action-expert continuation and causal in-chunk feedback pilot."""

from __future__ import annotations

import argparse
import io
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from align_dino_reki_public100 import (
    BASE_SHA256,
    DINO,
    DINO_SHA256,
    IMAGE_COLS,
    N_FRAMES,
    ROOT,
    DinoEncoder,
    DinoVisionBridge,
    load_base,
    provenance,
    read_json,
    sha256,
    storage,
    verify_source,
)
from PIL import Image
from probe_dino_reki_alignment import Frame, inference_sample, install_dino_vision
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from roboloop.common import process_lock, write_json  # noqa: E402
from roboloop.reki_tactile import (  # noqa: E402
    CHUNK,
    FORCE_DIM,
    HISTORY,
    ChunkFeedback,
    ForceFeatures,
    TactileA3Policy,
    apply_feedback,
    install_tactile_state,
)

SEED = 20261121
GROUP_BATCH, EXPERT_LR, TOUCH_LR = 6, 1e-5, 3e-4
FEEDBACK_EPOCHS, FEEDBACK_BATCH, FEEDBACK_LR = 6, 512, 3e-4
ARMS = ("no_force", "force")
DEV_EVAL_CONFIG = ROOT / "configs/eval/development.yaml"
TOKEN_KEY, STATE_KEY = "observation.language.tokens", "observation.state"


@dataclass
class Demos:
    rgb: torch.Tensor  # one frame at each full 20-step chunk start, on CPU
    starts: np.ndarray  # global row of each chunk start
    by_episode: dict[int, np.ndarray]  # chunk indices, ordered within episode
    state: np.ndarray
    action: np.ndarray
    force: np.ndarray
    task: str


def read_demos(raw, entries, episode_by_row, frame_by_row):
    """Read numeric records at 20 Hz, and RGB only where the deployment cadence uses it."""
    from align_dino_reki_public100 import DATA_REV

    manifest = read_json(ROOT / "manifests/artifacts.json")["data"]
    assert manifest["revision"] == DATA_REV
    entry = next(f for f in manifest["files"] if f["name"] == "meta/tasks.parquet")
    verify_source(raw / entry["name"], entry)
    tasks = pq.read_table(raw / entry["name"]).to_pylist()
    if len(tasks) != 1 or tasks[0]["task_index"] != 0:
        raise ValueError("Expected one public100 instruction")
    limits = np.r_[0, np.flatnonzero(np.diff(episode_by_row)) + 1, N_FRAMES]
    starts, by_episode = [], {}
    for lo, hi in zip(limits[:-1], limits[1:], strict=True):
        rows = np.arange(lo, hi - CHUNK + 1, CHUNK)
        if not len(rows):
            raise ValueError("Episode is shorter than a full chunk")
        by_episode[int(episode_by_row[lo])] = np.arange(len(starts), len(starts) + len(rows))
        starts.extend(rows)
    starts = np.asarray(starts, dtype=np.int64)
    rgb = np.empty((len(starts), 3, 256, 256, 3), dtype=np.uint8)
    state = np.empty((N_FRAMES, 8), dtype=np.float32)
    action = np.empty_like(state)
    force = np.empty((N_FRAMES, FORCE_DIM), dtype=np.float32)
    cursor = 0
    cols = ["index", "episode_index", "frame_index", "task_index", STATE_KEY, "action",
            "observation.force", *IMAGE_COLS]
    for shard in entries:
        path = raw / shard["name"]
        verify_source(path, shard)
        tab = pq.read_table(path, columns=cols)
        stop = cursor + len(tab)
        sl = slice(cursor, stop)
        np.testing.assert_array_equal(tab["index"].to_numpy(), np.arange(cursor, stop))
        np.testing.assert_array_equal(tab["episode_index"].to_numpy(), episode_by_row[sl])
        np.testing.assert_array_equal(tab["frame_index"].to_numpy(), frame_by_row[sl])
        if np.any(tab["task_index"].to_numpy() != 0):
            raise ValueError("Unexpected instruction index")
        for dest, key in ((state, STATE_KEY), (action, "action"), (force, "observation.force")):
            dest[sl] = np.asarray(tab[key].to_pylist(), dtype=np.float32)
        a, b = np.searchsorted(starts, [cursor, stop])
        take = tab.select(IMAGE_COLS).take(starts[a:b] - cursor)
        for k, column in enumerate(IMAGE_COLS):
            for j, row in enumerate(take[column].to_pylist(), start=a):
                with Image.open(io.BytesIO(row["bytes"])) as im:
                    if im.mode != "RGB" or im.size != (256, 256):
                        raise ValueError(f"Unexpected camera frame for chunk {j}")
                    rgb[j, k] = np.asarray(im)
        cursor = stop
    if cursor != N_FRAMES or not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError("public100 action rows are incomplete or invalid")
    if np.any((action[:, 7] < 0) | (action[:, 7] > 1)):
        raise ValueError("Recorded gripper actions must be in [0, 1]")
    return Demos(torch.from_numpy(rgb), starts, by_episode, state, action, force, tasks[0]["task"])


def causal_force_features(demos, train_episodes, device):
    train_mask = np.zeros(N_FRAMES, dtype=bool)
    window = np.full((N_FRAMES, HISTORY, FORCE_DIM), np.nan, dtype=np.float32)
    for ep, anchors in demos.by_episode.items():
        lo = demos.starts[anchors[0]]
        next_episode = anchors[-1] + 1
        hi = demos.starts[next_episode] if next_episode < len(demos.starts) else N_FRAMES
        if ep in train_episodes:
            train_mask[lo:hi] = True
        for lag in range(HISTORY):
            window[lo + lag:hi, HISTORY - 1 - lag] = demos.force[lo:hi - lag]
    valid = np.isfinite(demos.force).all(axis=-1)
    x = demos.force[train_mask & valid]
    center = np.median(x, axis=0).astype(np.float32)
    scale = np.maximum(np.quantile(np.abs(x - center), 0.95, axis=0), 1e-3).astype(np.float32)
    module = ForceFeatures(torch.from_numpy(center), torch.from_numpy(scale)).to(device)
    features = module(torch.from_numpy(window))
    assert train_mask.sum() == 34_124
    assert np.array_equal(features[:, -1].cpu().numpy().astype(bool), valid)
    starts = [demos.starts[a[0]] for a in demos.by_episode.values()]
    assert not features[starts, :-(FORCE_DIM + 1)].any()
    return module, features, int(len(x))


class Replay:
    def __init__(self, reki, demos, features):
        from reki.data.robotics.normalization import normalize_feature
        from reki.data.robotics.registry import DATASETS
        from reki.data.robotics.transforms import negate_gripper_dims
        from reki.inference.features import prep_eval_state
        from reki.inference.spec import select_stats

        self.reki, self.demos, self.features = reki, demos, features
        spec = reki.spec
        assert spec.state_slice is None and not spec.state_euler_blocks and spec.euler_rot_dims is None
        state_stats, self.action_stats = select_stats(reki.stats, spec.per_task_stats, None)
        self.state = prep_eval_state(torch.from_numpy(demos.state), state_stats, dataset=spec.dataset).to(reki.device)
        self.action_raw = torch.from_numpy(demos.action).to(reki.device)
        self.action_norm = normalize_feature(self.action_raw, self.action_stats)
        negate_gripper_dims(self.action_norm, DATASETS[spec.dataset].gripper_flip_action)
        i = int(demos.starts[0])
        self.template = inference_sample(reki, Frame(0, 0, demos.task, demos.rgb[0].numpy(),
                                                     demos.state[i], demos.action[i:i + CHUNK]))
        self.tokens = self.template[TOKEN_KEY]
        self.vision = {k: v for k, v in self.template["vision_inputs"][0].items() if k != "pixel_values"}

    def sample(self, anchor, use_force):
        row = self.demos.starts[anchor]
        state = self.state[row]
        if use_force:
            state = torch.cat([state, self.features[row]])
        return {
            TOKEN_KEY: self.tokens,
            "vision_inputs": {**self.vision, "pixel_values": self.demos.rgb[anchor]},
            STATE_KEY: state,
            "action": self.action_norm[row:row + CHUNK],
            "state_mlp_embodiment": self.reki.spec.embodiment,
            "camera_indices": self.reki.spec.camera_indices,
            "chunk_size": CHUNK,
        }

    def training_batch(self, windows, use_force):
        from reki.data.robotics.collate import combined_collate

        groups = [{"group_items": [self.sample(j, use_force) for j in group]} for group in windows]
        batch = combined_collate(groups)
        batch["seq_lens"] = batch["seq_lens"].to(self.reki.device)
        return batch

    @torch.no_grad()
    def chunk(self, anchor, use_force):
        from reki.inference.features import decode_action

        item = self.sample(anchor, use_force)
        batch = {
            TOKEN_KEY: self.tokens,
            "vision_inputs": [item["vision_inputs"]],
            STATE_KEY: [item[STATE_KEY]],
            "state_mlp_embodiment": [self.reki.spec.embodiment],
            "action_dim": 8,
        }
        chunk = self.reki.policy.predict_action_chunk(batch)[0, :CHUNK, :8].float()
        return decode_action(chunk, self.action_stats, dataset=self.reki.spec.dataset, euler_rot_dims=None)


def clone(module):
    return {k: v.detach().cpu().clone().contiguous() for k, v in module.state_dict().items()}


def save_module(module, path):
    temp = path.with_suffix(".tmp")
    save_file(clone(module), temp)
    os.replace(temp, path)
    return sha256(path)


def train_expert(replay, expert, touch, train_ep, use_force):
    from reki.policy.optim import StochasticRoundingAdamW

    policy = replay.reki.policy
    policy.eval().requires_grad_(False)
    expert.train().requires_grad_(True)
    touch.requires_grad_(use_force)
    params = list(expert.parameters())
    groups = [dict(params=params, lr=EXPERT_LR)]
    if use_force:
        groups.append(dict(params=list(touch.parameters()), lr=TOUCH_LR))
    opt = StochasticRoundingAdamW(groups, master_weights=True, weight_decay=0.0)
    windows = []
    for ep in train_ep:
        anchors = replay.demos.by_episode[ep]
        windows.extend(anchors[max(0, i - 2):i + 1] for i in range(len(anchors)))
    order = np.random.default_rng(SEED).permutation(len(windows))
    updates = (len(windows) + GROUP_BATCH - 1) // GROUP_BATCH
    losses, first_grad = [], {}
    for step, start in enumerate(range(0, len(order), GROUP_BATCH), 1):
        rows = order[start:start + GROUP_BATCH]
        batch = replay.training_batch([windows[j] for j in rows], use_force)
        torch.manual_seed(SEED + step)
        opt.zero_grad(set_to_none=True)
        loss, _ = policy(batch)
        loss.backward()
        if step == 1:
            frozen = [p for p in policy.parameters() if not p.requires_grad]
            if any(p.grad is not None for p in frozen):
                raise RuntimeError("Found gradient outside the expert and tactile input")
            first_grad = dict(expert=float(expert.registers.grad.float().norm()))
            if use_force:
                first_grad["touch_last_layer"] = float(touch[-1].weight.grad.float().norm())
            if not all(np.isfinite(value) and value > 0 for value in first_grad.values()):
                raise RuntimeError(f"First-update expert/force gradient check failed: {first_grad}")
        norm = torch.nn.utils.clip_grad_norm_(
            [p for g in opt.param_groups for p in g["params"]], max_norm=1.0, error_if_nonfinite=True,
        )
        opt.step()
        losses.append(float(loss.detach()))
        if step == 1 or step % 32 == 0 or step == updates:
            print(f"{'force' if use_force else 'no_force'} expert {step}/{updates}, "
                  f"loss={losses[-1]:.6f} grad={float(norm):.6f}", flush=True)
    policy.eval()
    return dict(updates=updates, groups_per_update_max=GROUP_BATCH, anchors_seen=len(windows),
                expert_parameter_count=sum(p.numel() for p in params), first_gradient_l2=first_grad,
                loss_trace=losses)


@torch.no_grad()
def rollout_demos(replay, episodes, use_force):
    """Sample actual native chunks, then align step j with demonstration row anchor+j."""
    chunks, frames = [], []
    for count, ep in enumerate(episodes, 1):
        replay.reki.reset()
        for j in replay.demos.by_episode[ep]:
            torch.manual_seed(SEED + 100_000 + int(j))
            pred = replay.chunk(j, use_force)
            if pred.shape != (CHUNK, 8) or not np.isfinite(pred).all():
                raise ValueError("Nonfinite native 20x8 chunk during demo replay")
            chunks.append(pred)
            row = replay.demos.starts[j]
            frames.extend(range(row, row + CHUNK))
        if count == 1 or count % 10 == 0:
            print(f"Predicted {'force' if use_force else 'no_force'} nominal chunks: "
                  f"{count}/{len(episodes)} episodes", flush=True)
    return torch.from_numpy(np.concatenate(chunks)).to(replay.reki.device), np.asarray(frames)


def feedback_inputs(replay, nominal, rows, use_force):
    from reki.data.robotics.normalization import normalize_feature

    ix = torch.from_numpy(rows).to(replay.reki.device)
    f = replay.features[ix]
    phase = (torch.arange(len(rows), device=ix.device) % CHUNK).float().unsqueeze(1) / (CHUNK - 1)
    return (normalize_feature(nominal, replay.action_stats), replay.state[ix],
            f if use_force else torch.zeros_like(f), phase), replay.action_raw[ix]


def fit_feedback(replay, model, nominal, rows, use_force):
    features, actions = feedback_inputs(replay, nominal, rows, use_force)
    opt = torch.optim.AdamW(model.parameters(), lr=FEEDBACK_LR, weight_decay=0)
    rng = torch.Generator().manual_seed(SEED + 1)
    updated = 0
    for epoch in range(1, FEEDBACK_EPOCHS + 1):
        for idx in torch.randperm(len(rows), generator=rng).split(FEEDBACK_BATCH):
            idx = idx.to(nominal.device)
            opt.zero_grad(set_to_none=True)
            estimate = apply_feedback(nominal[idx], model(*(x[idx] for x in features)))
            loss = F.smooth_l1_loss(estimate / model.limit, actions[idx] / model.limit)
            loss.backward()
            opt.step()
            updated += 1
        print(f"{'force' if use_force else 'no_force'} feedback epoch {epoch}/{FEEDBACK_EPOCHS}, "
              f"loss={float(loss.detach()):.6f}", flush=True)
    return dict(updates=updated, train_frames=len(rows), epochs=FEEDBACK_EPOCHS)


@torch.no_grad()
def offline_feedback_metrics(replay, feedback, nominal, rows, use_force):
    features, labels = feedback_inputs(replay, nominal, rows, use_force)
    # Exclude the chunk start for this slice: it measures response to newly arriving observations.
    left_touch = (np.abs(replay.demos.force[rows, 12:14]).max(axis=1) > 1e-6) & (np.arange(len(rows)) % CHUNK > 0)
    if not left_touch.any():
        raise RuntimeError("The validation replay contains no within-chunk left-finger contact")
    ix = torch.from_numpy(left_touch).to(nominal.device)
    masked = (*features[:2], torch.zeros_like(features[2]), features[-1])
    results = {}
    for name, prediction in (
        ("nominal", nominal),
        ("feedback", apply_feedback(nominal, feedback(*features))),
        ("same_feedback_masked_force", apply_feedback(nominal, feedback(*masked))),
    ):
        if not torch.isfinite(prediction).all():
            raise ValueError("Nonfinite action feedback on demonstration validation")
        err = (prediction - labels).abs()
        results[name] = dict(
            all_native_mae=err.mean(0).tolist(),
            left_contact_native_mae=err[ix].mean(0).tolist(),
            all_balanced_mae=float((err / feedback.limit).mean()),
            left_contact_balanced_mae=float((err[ix] / feedback.limit).mean()),
        )
    return dict(frames=len(rows), within_chunk_left_contact_frames=int(ix.sum()), errors=results)


def fit_arm(replay, expert, touch, train_ep, dev_ep, mode, out):
    use_force = mode == "force"
    out.mkdir(exist_ok=True)
    final = out / "report.json"
    if final.exists():
        report = read_json(final)
        for name, digest in report["weights"].items():
            if sha256(out / name) != digest:
                raise ValueError(f"{mode}: checkpoint receipt mismatch for {name}")
        return report
    state = out / "expert_train.json"
    if state.exists():
        saved = read_json(state)
        flow, weights = saved["flow"], saved["weights"]
        for name, digest in weights.items():
            if sha256(out / name) != digest:
                raise ValueError(f"{mode}: expert receipt mismatch for {name}")
        expert.load_state_dict(load_file(out / "expert.safetensors"), strict=True)
        if use_force:
            touch.load_state_dict(load_file(out / "touch.safetensors"), strict=True)
    else:
        flow = train_expert(replay, expert, touch, train_ep, use_force)
        weights = {"expert.safetensors": save_module(expert, out / "expert.safetensors")}
        if use_force:
            weights["touch.safetensors"] = save_module(touch, out / "touch.safetensors")
        write_json(state, dict(flow=flow, weights=weights))
    nominal_train, train_rows = rollout_demos(replay, train_ep, use_force)
    nominal_dev, dev_rows = rollout_demos(replay, dev_ep, use_force)
    if np.intersect1d(train_rows, dev_rows).size:
        raise RuntimeError("Train and validation replay rows overlap")
    torch.manual_seed(SEED)
    model = ChunkFeedback().to(replay.reki.device)
    feedback = fit_feedback(replay, model, nominal_train, train_rows, use_force)
    results = offline_feedback_metrics(replay, model, nominal_dev, dev_rows, use_force)
    weights["feedback.safetensors"] = save_module(model, out / "feedback.safetensors")
    report = dict(mode=mode, flow=flow, feedback=feedback, demo_dev=results, weights=weights)
    write_json(final, report)
    return report


class EpisodeProbe:
    def __init__(self):
        self.peak, self.final_slots, self.place_drops = 0, 0, 0
        self.previous = 0

    def add_frame(self, observation, action, info, **kwargs):
        count = int(info["cookies_in_target"])
        self.peak = max(self.peak, count)
        self.place_drops += max(0, self.previous - count)
        self.previous = count
        self.final_slots = sum(int(cookie) >= 0 for cookie in info["target_slot_occupancy"])


def sim_eval(reki, stats, expert, touch, out):
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

    from roboloop.common import load_yaml

    config = load_yaml(DEV_EVAL_CONFIG)
    modes = (
        ("no_force", "no_force", False, True),
        ("force_chunk_only", "force", True, False),
        ("force_full", "force", True, True),
    )
    results = {}
    for name, arm, use_force, use_feedback in modes:
        weights = out / arm
        expert.load_state_dict(load_file(weights / "expert.safetensors"), strict=True)
        if use_force:
            touch.load_state_dict(load_file(weights / "touch.safetensors"), strict=True)
        feedback = ChunkFeedback()
        feedback.load_state_dict(load_file(weights / "feedback.safetensors"), strict=True)
        policy = TactileA3Policy(reki, stats, feedback if use_feedback else None, use_force=use_force)
        rows = []
        for seed in config["seeds"]:
            dest = out / f"sim_{name}_{seed}.json"
            if dest.exists():
                rows.append(read_json(dest))
                continue
            benchmark = make_cookie_benchmark(
                task=config["task"], profile=config["profile"], source_column=str(config["source_column"]),
                strict_policy_completion=True, success_hold_steps=config["success_hold_steps"],
                max_steps=config["max_steps"],
            )
            diagnostic = EpisodeProbe()
            env = benchmark.create_env(render_cameras=True)
            try:
                score = benchmark.run_episode(policy, seed, env=env, diagnostic=diagnostic)
                row = dict(**score.to_dict(), peak_count=diagnostic.peak, final_slots=diagnostic.final_slots,
                           sum_count_decreases=diagnostic.place_drops)
                write_json(dest, row)
                rows.append(row)
                print(f"Sim dev {name} seed={seed}, strict={score.success}, "
                      f"cookies={score.cookies_in_target}, slots={diagnostic.final_slots}", flush=True)
            finally:
                env.close()
        results[name] = dict(strict_successes=sum(row["success"] for row in rows), episodes=rows)
    write_json(out / "sim_dev.json", results)


def run(alignment, out):
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    out.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    with process_lock(out / ".action.lock"):
        bridge_report = read_json(alignment / "report.json")
        bridge_plan = read_json(alignment / "plan.json")
        bridge_weights = alignment / "projector.safetensors"
        if not bridge_report["alignment_pass"] or sha256(bridge_weights) != bridge_report["projector_sha256"]:
            raise ValueError("Full-data bridge alignment and its verified weights are required before action training")
        raw, entries, plan, episode_by_row, frame_by_row = provenance()
        for k in ("train_episodes", "validation_episodes", "split_sha256", "base_sha256", "dino_sha256"):
            if plan[k] != bridge_plan[k]:
                raise ValueError(f"Bridge and action recipes disagree on {k}")
        train_ep, dev_ep = plan["train_episodes"], plan["validation_episodes"]
        receipt = dict(
            scope="public100 demonstration continuation, not recovery labels or a final benchmark",
            base_sha256=BASE_SHA256, dino_sha256=DINO_SHA256, bridge_sha256=sha256(bridge_weights),
            data_split_sha256=plan["split_sha256"], train_episodes=train_ep, dev_episodes=dev_ep,
            script_sha256=sha256(Path(__file__)),
            tactile_source_sha256=sha256(ROOT / "src/roboloop/reki_tactile.py"),
            seed=SEED, expert_optimizer=dict(name="StochasticRoundingAdamW", master_weights=True,
                                            expert_lr=EXPERT_LR, touch_lr=TOUCH_LR,
                                            epochs=1, groups_per_step=GROUP_BATCH),
            feedback_optimizer=dict(name="AdamW", lr=FEEDBACK_LR, epochs=FEEDBACK_EPOCHS, batch=FEEDBACK_BATCH),
            feedback_limits=dict(joints_rad=0.02, gripper_fraction=0.06),
            demo_layout="Full, nonoverlapping 20-step chunks at each episode's frame 0,20,...; K<=3, stride 1s.",
            force_history="4 readings ending at the current observation, all 18 channels plus validity bits",
            force_norm="train-only median and q95 absolute deviation, floor 1e-3, clamp to [-8,8]",
            sim_config_sha256=sha256(DEV_EVAL_CONFIG),
        )
        plan_path = out / "plan.json"
        if plan_path.exists() and read_json(plan_path) != receipt:
            raise ValueError("Action experiment recipe changed; use a new output")
        write_json(plan_path, receipt)
        reki = load_base("cuda:0")
        bridge = DinoVisionBridge(DinoEncoder.from_weights(storage() / DINO), 2048)
        bridge.projector.load_state_dict(load_file(bridge_weights), strict=True)
        install_dino_vision(reki, bridge)
        reki.policy.requires_grad_(False)
        tactile = install_tactile_state(reki)
        expert = reki.policy.model.vlm_with_expert.action_expert
        initial_expert, initial_touch = clone(expert), clone(tactile.touch)
        demos = read_demos(raw, entries, episode_by_row, frame_by_row)
        print(f"Loaded {len(demos.starts)} full demonstration chunks across {len(demos.by_episode)} episodes",
              flush=True)
        stats, features, rows = causal_force_features(demos, train_ep, reki.device)
        write_json(out / "force_stats.json", dict(center=stats.center.tolist(), scale=stats.scale.tolist(),
                                                finite_train_rows=rows))
        replay = Replay(reki, demos, features)
        for mode in ARMS:
            expert.load_state_dict(initial_expert, strict=True)
            tactile.touch.load_state_dict(initial_touch, strict=True)
            fit_arm(replay, expert, tactile.touch, train_ep, dev_ep, mode, out / mode)
        del replay, demos, features, initial_expert, initial_touch
        reki.policy.eval().requires_grad_(False)
        sim_eval(reki, stats, expert, tactile.touch, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--alignment", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.alignment.resolve(), args.output.resolve())

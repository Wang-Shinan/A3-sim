"""Stage 1: fit only the DINO-to-Qwen projector on paired public100 images."""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roboloop.common import read_json, sha256, storage, use_vendor  # noqa: E402
from roboloop.data import checked_split, register_a3  # noqa: E402
from roboloop.dino_reki import CAMERAS, DINO_SHA256, DinoEncoder  # noqa: E402
from roboloop.dino_reki_single_tower import DinoVisionBridge, install_dino_vision  # noqa: E402

BASE = Path(
    "/workspace/a3_dual_arm_sim/parallel_20k_20261028/runs/reki-public100-s2024/model/checkpoint-20000"
)
BASE_SHA256 = "dcd252adec492f5673cb6109241011cbecf40d8485d2445f66fd96b681256640"
DINO = "models/dinov3_vits16_timm_3bf4720/model.safetensors"
DINO_REV = "3bf4720a82ec2066db88137180ff1f83a675cef0"
DATA_REV = "8fdd8a7caf8275eba8be8a83b53a99176a084062"
IMAGE_COLS = tuple(f"observation.images.{k}" for k in ("front", "left_wrist", "right_wrist"))
SEED, SMOKE_SEED = 20261119, 519
TRAIN_EPISODES, DEV_EPISODES, FRAMES_PER_EPISODE = 8, 4, 8
CHUNK, CHECK_FRAMES = 20, (40, 60, 80)
STEPS, BATCH, LR = 160, 8, 3e-4


@dataclass(frozen=True)
class Frame:
    episode: int
    index: int
    task: str
    rgb: np.ndarray
    state: np.ndarray
    actions: np.ndarray


def write_new(path: Path, data) -> None:
    text = json.dumps(data, indent=2, allow_nan=False)
    with path.open("x", encoding="utf-8") as f:
        f.write(text + "\n")


def read_frames() -> tuple[dict[str, list[Frame]], dict]:
    data_source = read_json(ROOT / "manifests/artifacts.json")["data"]
    split_path = ROOT / "configs/data/split.json"
    split = checked_split(split_path)
    assert split["dataset_revision"] == data_source["revision"] == DATA_REV
    raw = storage() / data_source["directory"]
    manifest = {entry["name"]: entry for entry in data_source["files"]}
    verified = {}

    def verify(path):
        entry = manifest[path.relative_to(raw).as_posix()]
        digest = sha256(path)
        if path.stat().st_size != entry["size"] or digest != entry["sha256"]:
            raise ValueError(f"public100 manifest mismatch: {path}")
        verified[entry["name"]] = digest

    for name in ("meta/info.json", "meta/tasks.parquet"):
        verify(raw / name)
    assert read_json(raw / "meta/info.json")["fps"] == 20
    tasks = {r["task_index"]: r["task"] for r in pq.read_table(raw / "meta/tasks.parquet").to_pylist()}
    cols = ("episode_index", "length", "data/chunk_index", "data/file_index", "dataset_from_index")
    episodes = {}
    for path in sorted((raw / "meta/episodes").rglob("*.parquet")):
        verify(path)
        for r in pq.read_table(path, columns=list(cols)).to_pylist():
            episode = r["episode_index"]
            assert episode not in episodes
            episodes[episode] = r
    assert episodes.keys() == set(split["train_episodes"] + split["validation_episodes"])

    train = split["train_episodes"][:TRAIN_EPISODES]
    dev = split["validation_episodes"][:DEV_EPISODES]
    selections = {
        name: [
            (ep, (episodes[ep]["length"] - CHUNK) * i // (FRAMES_PER_EPISODE - 1))
            for ep in ids for i in range(FRAMES_PER_EPISODE)
        ]
        for name, ids in (("train", train), ("bridge_dev", dev))
    }
    selections["action_check"] = [(dev[0], frame) for frame in CHECK_FRAMES]
    requests = defaultdict(list)
    for ep, frame in sorted(set(x for keys in selections.values() for x in keys)):
        m = episodes[ep]
        assert 0 <= frame <= m["length"] - CHUNK
        chunk_no, file_no = m["data/chunk_index"], m["data/file_index"]
        requests[raw / f"data/chunk-{chunk_no:03}/file-{file_no:03}.parquet"].append((ep, frame))

    frames = {}
    for path, pairs in sorted(requests.items()):
        verify(path)
        table = pq.read_table(
            path,
            columns=["index", "episode_index", "frame_index", "task_index", "observation.state", "action",
                     *IMAGE_COLS],
        )
        indices = table["index"].to_numpy()
        for ep, frame in pairs:
            global_index = episodes[ep]["dataset_from_index"] + frame
            row = int(indices.searchsorted(global_index))
            window = table.slice(row, CHUNK)
            np.testing.assert_array_equal(window["index"].to_numpy(), np.arange(global_index, global_index + CHUNK))
            np.testing.assert_array_equal(window["frame_index"].to_numpy(), np.arange(frame, frame + CHUNK))
            assert window["episode_index"].to_pylist() == [ep] * CHUNK
            task_id = window["task_index"][0].as_py()
            assert window["task_index"].to_pylist() == [task_id] * CHUNK
            rgb = []
            for camera in IMAGE_COLS:
                with Image.open(io.BytesIO(window[camera][0].as_py()["bytes"])) as img:
                    rgb.append(np.array(img.convert("RGB")))
            state = np.asarray(window["observation.state"][0].as_py(), dtype=np.float32)
            actions = np.asarray(window["action"].to_pylist(), dtype=np.float32)
            assert state.shape == (8,) and np.isfinite(state).all()
            assert actions.shape == (CHUNK, 8) and np.isfinite(actions).all()
            rgb = np.stack(rgb)
            assert rgb.shape == (3, 256, 256, 3)
            frames[ep, frame] = Frame(ep, frame, tasks[task_id], rgb, state, actions)
    receipt = dict(
        dataset=data_source["repo"],
        dataset_revision=DATA_REV,
        split_sha256=sha256(split_path),
        frame_keys={name: [list(k) for k in keys] for name, keys in selections.items()},
        parquet_sha256=verified,
        note="Dev episodes are excluded from projector fitting, not from the historical teacher's training.",
    )
    return {name: [frames[k] for k in keys] for name, keys in selections.items()}, receipt


def inference_sample(reki, sample: Frame) -> dict:
    from reki.inference.features import EnvObs, build_inference_sample, model_state
    from reki.inference.spec import select_stats

    spec = reki.spec
    state_stats, _ = select_stats(reki.stats, spec.per_task_stats, None)
    return build_inference_sample(
        EnvObs([Image.fromarray(x) for x in sample.rgb], model_state(spec, sample.state), sample.task),
        preprocessor=reki.preprocessor,
        train_cfg=reki.train_cfg,
        state_stats=state_stats,
        embodiment=spec.embodiment,
        control_mode=spec.control_mode,
        device=reki.device,
        action_dim=spec.action_dim,
        dataset=spec.dataset,
        camera_indices=spec.camera_indices,
        robot_type=spec.robot_type,
        fps=spec.prompt_fps,
    )


def action_batch(reki, frames: list[Frame]) -> dict:
    from reki.data.robotics.collate import combined_collate
    from reki.data.robotics.normalization import normalize_feature
    from reki.data.robotics.registry import DATASETS
    from reki.data.robotics.transforms import negate_gripper_dims
    from reki.inference.spec import select_stats

    assert len({f.episode for f in frames}) == 1
    assert tuple(f.index for f in frames) == CHECK_FRAMES
    assert reki.train_cfg.history_k == 3 and reki.train_cfg.history_stride_s == 1.0
    spec = reki.spec
    _, stats = select_stats(reki.stats, spec.per_task_stats, None)
    items = []
    for frame in frames:
        sample = inference_sample(reki, frame)
        action = normalize_feature(torch.from_numpy(frame.actions), stats)
        negate_gripper_dims(action, DATASETS[spec.dataset].gripper_flip_action)
        sample.update(
            vision_inputs=sample["vision_inputs"][0],
            camera_indices=spec.camera_indices,
            action=action.to(reki.device),
            chunk_size=CHUNK,
            action_is_pad=None,
            state_mlp_embodiment=sample["state_mlp_embodiment"][0],
        )
        sample["observation.state"] = sample["observation.state"][0]
        items.append(sample)
    batch = combined_collate([{"group_items": items}])
    batch["seq_lens"] = batch["seq_lens"].to(reki.device)
    return batch


@torch.no_grad()
def paired_features(reki, bridge, frames: list[Frame]) -> tuple[torch.Tensor, torch.Tensor]:
    vwe = reki.policy.model.vlm_with_expert
    processor = reki.preprocessor._fast_img
    all_patches, all_targets = [], []
    for start in range(0, len(frames), BATCH):
        batch = frames[start : start + BATCH]
        rgb = np.concatenate([f.rgb for f in batch], axis=0)
        native = processor([Image.fromarray(x) for x in rgb])
        grid = native["image_grid_thw"]
        assert torch.equal(grid, torch.tensor([[1, 16, 16]] * len(rgb)))
        targets = vwe.mm_model.get_image_features(
            pixel_values=native["pixel_values"].to(device=reki.device, dtype=vwe.vlm.dtype),
            image_grid_thw=grid,
        ).pooler_output
        target = torch.stack(targets)
        assert target.shape == (len(rgb), 64, bridge.projector[-1].out_features)
        patches = bridge.encoder.encode_images(torch.from_numpy(rgb).to(reki.device))
        all_patches.append(patches.unflatten(0, (len(batch), 3)))
        all_targets.append(target.unflatten(0, (len(batch), 3)))
    return torch.cat(all_patches), torch.cat(all_targets)


def project(bridge, patches):
    return bridge.project(patches.flatten(0, 1)).unflatten(0, patches.shape[:2])


@torch.no_grad()
def token_metrics(bridge, pairs):
    scores = {}
    for name, (patches, targets) in pairs.items():
        pred = torch.cat([project(bridge, x) for x in patches.split(BATCH)])
        target = targets.float()
        sq_error = (pred - target).square()
        target_energy = target.square()
        scores[name] = dict(
            relative_mse=float(sq_error.mean() / target_energy.mean()),
            relative_mse_by_camera=dict(
                zip(CAMERAS, (sq_error.mean((0, 2, 3)) / target_energy.mean((0, 2, 3))).tolist(), strict=True)
            ),
            mean_cosine=float(F.cosine_similarity(pred, target, dim=-1).mean()),
        )
    return scores


@torch.no_grad()
def action_witness(reki, frames):
    vwe = reki.policy.model.vlm_with_expert
    batch = action_batch(reki, frames)
    tokens = batch["observation.language.tokens"]
    prefix = vwe.embed_vlm_inputs(tokens, batch["vision_inputs"], seq_lens=batch["seq_lens"])
    positions = vwe.fwd.position_ids.clone()
    starts = list(vwe.fwd.expert_starts)
    (context, _), _ = vwe(inputs_embeds=(prefix, None), seq_lens=batch["seq_lens"], prefill_only=True)
    reki.reset()
    torch.manual_seed(SMOKE_SEED)
    try:
        actions = np.stack(
            [reki.predict(dict(zip(CAMERAS, f.rgb, strict=True)), f.state, f.task) for f in frames]
        )
    finally:
        reki.reset()
    assert actions.shape == (3, CHUNK, 8) and np.isfinite(actions).all()
    assert torch.isfinite(context).all()
    return tokens, positions, starts, context, actions


def run(out: Path) -> None:
    out.mkdir()
    use_vendor()
    from reki import RekiPolicy
    from reki.data.robotics.registry import DATASETS

    torch.manual_seed(SEED)
    torch.set_num_threads(4)
    frames, data = read_frames()
    print(f"Loaded frame pairs: { {name: len(rows) for name, rows in frames.items()} }", flush=True)
    if sha256(BASE / "model.safetensors") != BASE_SHA256:
        raise ValueError("historical REKI checkpoint hash mismatch")
    register_a3()
    DATASETS["public100"] = DATASETS["a3"]
    reki = RekiPolicy.from_pretrained(BASE, device="cuda:0", use_ema=False, compile=False)
    reki.policy.requires_grad_(False)
    vwe = reki.policy.model.vlm_with_expert
    native_tower = vwe.image_encoder
    enc = DinoEncoder.from_weights(storage() / DINO).to(device=reki.device, dtype=vwe.vlm.dtype)
    bridge = DinoVisionBridge(enc, vwe.text_backbone.embed_tokens.weight.shape[1]).to(reki.device)
    write_new(
        out / "plan.json",
        dict(
            scope="Stage-1 projector alignment and gradient smoke. Not a closed-loop policy benchmark.",
            seed=SEED,
            smoke_seed=SMOKE_SEED,
            optimizer=dict(name="AdamW", lr=LR, weight_decay=0.0, steps=STEPS, batch=BATCH),
            objective="MSE of same-camera, same-frame, spatially matched pre-Qwen image tokens.",
            base_path=str(BASE),
            base_sha256=BASE_SHA256,
            base_metadata_sha256={
                name: sha256(BASE / name)
                for name in ("train_config.yaml", "reki_inference.json", "reki_stats.safetensors")
            },
            dino_revision=DINO_REV,
            dino_sha256=DINO_SHA256,
            script_sha256=sha256(Path(__file__)),
            bridge_source_sha256=sha256(ROOT / "src/roboloop/dino_reki_single_tower.py"),
            data=data,
        ),
    )
    pairs = {name: paired_features(reki, bridge, frames[name]) for name in ("train", "bridge_dev")}
    teacher = action_witness(reki, frames["action_check"])
    install_dino_vision(reki, bridge)
    assert all(m is not native_tower for m in reki.policy.modules())
    del native_tower
    assert vwe.vlm.dtype == vwe.text_backbone.embed_tokens.weight.dtype == bridge.dtype
    params = list(bridge.projector.parameters())
    assert {id(p) for p in reki.policy.parameters() if p.requires_grad} == {id(p) for p in params}
    before = token_metrics(bridge, pairs)
    initial = action_witness(reki, frames["action_check"])
    print(f"Alignment relative MSE before: {before['bridge_dev']['relative_mse']:.6f}", flush=True)

    patches, targets = pairs["train"]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=0)
    rng = torch.Generator().manual_seed(SEED)
    for step in range(1, STEPS + 1):
        rows = torch.randint(len(patches), (BATCH,), generator=rng).to(reki.device)
        loss = F.mse_loss(project(bridge, patches[rows]), targets[rows].float())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step in (1, 40, 80, 120, STEPS):
            print(f"Projector alignment step {step}/{STEPS}: token MSE={loss.item():.6f}", flush=True)
    opt.zero_grad(set_to_none=True)

    after = token_metrics(bridge, pairs)
    aligned = action_witness(reki, frames["action_check"])
    for witness in (initial, aligned):
        assert torch.equal(witness[0], teacher[0]), "Token ids changed on replacement"
        assert torch.equal(witness[1], teacher[1]) and witness[2] == teacher[2], "MRoPE positions changed"
    print(f"Alignment relative MSE after: {after['bridge_dev']['relative_mse']:.6f}", flush=True)
    path = out / "projector.safetensors"
    save_file({key: value.detach().cpu() for key, value in bridge.projector.state_dict().items()}, path)
    bridge.projector.load_state_dict(load_file(path), strict=True)

    # Do not use the inference prefill cache for this check: the native training graph must carry the gradient.
    print("Checking native packed flow-matching backward (no optimizer step)", flush=True)
    torch.manual_seed(SMOKE_SEED)
    flow_loss, _ = reki.policy(action_batch(reki, frames["action_check"]))
    flow_loss.backward()
    grads = [p.grad for p in params]
    assert all(g is not None and torch.isfinite(g).all().item() for g in grads)
    grad_norm = math.sqrt(sum(float(g.float().square().sum()) for g in grads))
    assert math.isfinite(float(flow_loss.detach())) and math.isfinite(grad_norm) and grad_norm > 0
    assert all(p.grad is None for p in reki.policy.parameters() if not p.requires_grad)

    def action_delta(witness):
        return dict(
            context_relative_mse=float((witness[3].float() - teacher[3].float()).square().mean()
                                       / teacher[3].float().square().mean()),
            decoded_action_mae_by_dof=np.abs(witness[4] - teacher[4]).mean(axis=(0, 1)).tolist(),
        )

    improves = after["bridge_dev"]["relative_mse"] < before["bridge_dev"]["relative_mse"]
    write_new(
        out / "report.json",
        dict(
            alignment_pass=improves,
            relative_mse_definition="MSE(projector, teacher) / mean(teacher**2); lower is better",
            token_metrics=dict(before=before, after=after),
            same_token_ids_and_mrope=True,
            native_visual_removed=True,
            action_shape=list(aligned[4].shape),
            action_comparison=dict(before=action_delta(initial), after=action_delta(aligned)),
            projector_trainable_params=sum(p.numel() for p in params),
            packed_flow_loss=float(flow_loss.detach()),
            packed_flow_bridge_gradient_l2=grad_norm,
            frozen_parameter_gradients=False,
            action_optimizer_steps=0,
            projector_sha256=sha256(path),
        ),
    )
    if not improves:
        raise RuntimeError("Bridge did not improve teacher-token error on the bridge-dev episodes")
    print(f"Finished: {out / 'report.json'}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New output directory")
    run(parser.parse_args().output.resolve())

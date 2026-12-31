"""Fit the DINO REKI projector on every train frame and audit every dev frame."""

from __future__ import annotations

import argparse
import io
import math
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from probe_dino_reki_alignment import (
    BASE,
    BASE_SHA256,
    CAMERAS,
    DATA_REV,
    DINO,
    DINO_SHA256,
    IMAGE_COLS,
    ROOT,
    DinoEncoder,
    DinoVisionBridge,
    checked_split,
    read_json,
    register_a3,
    sha256,
    storage,
    use_vendor,
)
from safetensors.torch import load_file, save_file
from torch.nn import functional as F

from roboloop.common import process_lock, write_json  # noqa: E402

N_FRAMES = 42_681
N_TRAIN = 34_124
SEED = 20261120
ENCODE_BATCH, BATCH, EPOCHS, LR = 32, 32, 3, 1e-4
WARM = "probes/dino_reki_bridge_v1_20261119_r2"
PATCH_SHAPE = (3, 16, 16, 384)
TEACHER_SHAPE = (3, 64, 2048)


def load_base(device: str):
    use_vendor()
    from reki import RekiPolicy
    from reki.data.robotics.registry import DATASETS

    if sha256(BASE / "model.safetensors") != BASE_SHA256:
        raise ValueError("Historical REKI checkpoint hash mismatch")
    register_a3()
    DATASETS["public100"] = DATASETS["a3"]
    return RekiPolicy.from_pretrained(BASE, device=device, use_ema=False, compile=False)


def provenance() -> tuple[Path, list[dict], dict, np.ndarray, np.ndarray]:
    src = read_json(ROOT / "manifests/artifacts.json")["data"]
    raw = storage() / src["directory"]
    split_path = ROOT / "configs/data/split.json"
    split = checked_split(split_path)
    if src["revision"] != DATA_REV or split["dataset_revision"] != DATA_REV:
        raise ValueError("Expected the pinned public100 revision")
    entries = sorted((f for f in src["files"] if f["name"].startswith("data/")), key=lambda f: f["name"])
    episode_files = [f for f in src["files"] if f["name"].startswith("meta/episodes/")]
    episode_by_row = np.full(N_FRAMES, -1, dtype=np.int64)
    frame_by_row = np.full(N_FRAMES, -1, dtype=np.int64)
    ids = []
    for entry in episode_files:
        path = raw / entry["name"]
        verify_source(path, entry)
        cols = ["episode_index", "dataset_from_index", "dataset_to_index", "length"]
        for ep in pq.read_table(path, columns=cols).to_pylist():
            e, lo, hi = ep["episode_index"], ep["dataset_from_index"], ep["dataset_to_index"]
            if not 0 <= lo < hi <= N_FRAMES or hi - lo != ep["length"] or (episode_by_row[lo:hi] >= 0).any():
                raise ValueError(f"Unexpected episode row bounds for episode {e}")
            episode_by_row[lo:hi] = e
            frame_by_row[lo:hi] = np.arange(hi - lo)
            ids.append(e)
    if sorted(ids) != list(range(100)) or (episode_by_row < 0).any():
        raise ValueError("public100 episode metadata does not cover the pinned dataset")
    train = np.flatnonzero(np.isin(episode_by_row, split["train_episodes"]))
    dev = np.flatnonzero(np.isin(episode_by_row, split["validation_episodes"]))
    if len(train) != N_TRAIN or len(train) + len(dev) != N_FRAMES:
        raise ValueError("Dataset split frame totals have changed")
    recipe = dict(
        dataset=src["repo"], revision=DATA_REV, split_sha256=sha256(split_path),
        train_episodes=split["train_episodes"], validation_episodes=split["validation_episodes"],
        n_train_frames=len(train), n_validation_frames=len(dev), n_total_frames=N_FRAMES,
        base_sha256=BASE_SHA256, dino_sha256=DINO_SHA256,
        script_sha256=sha256(Path(__file__)),
        bridge_source_sha256=sha256(ROOT / "src/roboloop/dino_reki_single_tower.py"),
        checkpoint_metadata_sha256={
            k: sha256(BASE / k) for k in ("train_config.yaml", "reki_inference.json", "reki_stats.safetensors")
        },
        dataset_shards=entries, episode_metadata=episode_files, camera_keys=list(CAMERAS),
        objective="same-frame and same-camera pre-language image tokens, MSE",
        seed=SEED, optimizer=dict(name="AdamW", lr=LR, epochs=EPOCHS, batch=BATCH, weight_decay=0.0),
        precision="bfloat16 encoders and disk cache, float32 projector (allow TF32 matmul)",
        caveat="Validation is held out of projector fitting and may have been seen by the teacher.",
    )
    return raw, entries, recipe, episode_by_row, frame_by_row


def verify_source(path: Path, entry: dict) -> None:
    if path.stat().st_size != entry["size"] or sha256(path) != entry["sha256"]:
        raise ValueError(f"Manifest mismatch: {path}")


def read_cache(path: Path, shape: tuple[int, ...]) -> np.memmap:
    # numpy has no bf16 dtype. Store exact bits, not int16-converted numeric values.
    if path.exists():
        arr = np.load(path, mmap_mode="r+", allow_pickle=False)
        if arr.dtype != np.int16 or arr.shape != shape:
            raise ValueError(f"Incompatible cache at {path}")
        return arr
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.int16, shape=shape)


@torch.no_grad()
def encode(reki, bridge, raw, entries, scratch, recipe, episode_by_row, frame_by_row):
    marker = scratch / "cache_plan.json"
    if marker.exists():
        if read_json(marker) != recipe:
            raise ValueError("Feature-cache provenance changed; use a new scratch directory")
    else:
        write_json(marker, recipe)
    receipt = scratch / "encoded.json"
    done = read_json(receipt) if receipt.exists() else {}
    if done and not all(p.is_file() for p in (scratch / "patches.npy", scratch / "teacher.npy")):
        raise ValueError("A completed cache component is missing")
    frames = read_cache(scratch / "patches.npy", (N_FRAMES, *PATCH_SHAPE))
    targets = read_cache(scratch / "teacher.npy", (N_FRAMES, *TEACHER_SHAPE))
    native = reki.preprocessor._fast_img
    vwe = reki.policy.model.vlm_with_expert
    cursor = 0
    for shard in entries:
        name = shard["name"]
        if name in done:
            witness = done[name]
            if witness["start"] != cursor or witness["sha256"] != shard["sha256"]:
                raise ValueError(f"Invalid resume state for {name}")
            cursor = witness["end"]
            continue
        start = cursor
        path = raw / name
        verify_source(path, shard)
        cols = ["index", "episode_index", "frame_index", *IMAGE_COLS]
        for batch in pq.ParquetFile(path).iter_batches(batch_size=ENCODE_BATCH, columns=cols):
            n = batch.num_rows
            stop = cursor + n
            np.testing.assert_array_equal(batch.column(0).to_numpy(), np.arange(cursor, stop))
            np.testing.assert_array_equal(batch.column(1).to_numpy(), episode_by_row[cursor:stop])
            np.testing.assert_array_equal(batch.column(2).to_numpy(), frame_by_row[cursor:stop])
            cameras = [batch.column(i).field("bytes").to_pylist() for i in range(3, 6)]
            images = []
            for packed in zip(*cameras, strict=True):
                for blob in packed:
                    with Image.open(io.BytesIO(blob)) as image:
                        if image.mode != "RGB" or image.size != (256, 256):
                            raise ValueError(f"Unexpected camera payload in {name} at row {cursor}")
                        images.append(image.copy())
            native_image = native(images)
            grid = native_image["image_grid_thw"]
            if not torch.equal(grid, torch.tensor([1, 16, 16]).expand(3 * n, 3)):
                raise ValueError("Original Qwen view geometry changed")
            teacher = torch.stack(vwe.mm_model.get_image_features(
                pixel_values=native_image["pixel_values"].to(reki.device, dtype=torch.bfloat16),
                image_grid_thw=grid,
            ).pooler_output).reshape(n, *TEACHER_SHAPE)
            rgb = torch.from_numpy(np.stack(images)).to(reki.device)
            patches = bridge.encoder.encode_images(rgb).reshape(n, *PATCH_SHAPE)
            if not (torch.isfinite(patches).all() and torch.isfinite(teacher).all()):
                raise ValueError(f"Nonfinite cached features for {name} at row {cursor}")
            frames[cursor:stop] = patches.view(torch.int16).cpu().numpy()
            targets[cursor:stop] = teacher.view(torch.int16).cpu().numpy()
            cursor = stop
        frames.flush()
        targets.flush()
        done[name] = dict(start=start, end=cursor, sha256=shard["sha256"])
        write_json(receipt, done)
        print(f"Encoded {len(done):02}/{len(entries)} shards; {cursor}/{N_FRAMES} aligned RGB frames", flush=True)
    if cursor != N_FRAMES or set(done) != {f["name"] for f in entries}:
        raise ValueError("Missing dataset/cache rows")
    return frames, targets


def project(bridge, x):
    return bridge.project(x.flatten(0, 1)).unflatten(0, x.shape[:2])


@torch.no_grad()
def metrics(bridge, x, y, indices):
    error = torch.zeros(3, dtype=torch.float64, device=x.device)
    energy = torch.zeros_like(error)
    cosine = torch.zeros_like(error)
    for rows in indices.split(BATCH):
        p, t = project(bridge, x[rows]), y[rows].float()
        error += (p - t).square().sum((0, 2, 3), dtype=torch.float64)
        energy += t.square().sum((0, 2, 3), dtype=torch.float64)
        cosine += F.cosine_similarity(p, t, dim=-1).sum((0, 2), dtype=torch.float64)
    return dict(
        frames=len(indices), relative_mse=float(error.sum() / energy.sum()),
        relative_mse_by_camera=dict(zip(CAMERAS, (error / energy).tolist(), strict=True)),
        mean_cosine=float(cosine.sum() / (len(indices) * 3 * 64)),
    )


def fit(reki, bridge, patches, targets, train, dev, output):
    x = torch.from_numpy(patches).view(torch.bfloat16).to(reki.device)
    y = torch.from_numpy(targets).view(torch.bfloat16).to(reki.device)
    train = torch.from_numpy(train).to(reki.device)
    dev = torch.from_numpy(dev).to(reki.device)
    opt = torch.optim.AdamW(bridge.projector.parameters(), lr=LR, weight_decay=0.0)
    before = metrics(bridge, x, y, dev)
    print(f"Full dev relative MSE from 64-frame bridge: {before['relative_mse']:.6f}", flush=True)
    history = []
    for epoch in range(1, EPOCHS + 1):
        checkpoint = output / f"epoch{epoch}.pt"
        if checkpoint.exists():
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            bridge.projector.load_state_dict(state["projector"], strict=True)
            opt.load_state_dict(state["optimizer"])
            history.append(state["score"])
            continue
        order = train[torch.randperm(len(train), generator=torch.Generator().manual_seed(SEED + epoch))]
        errors = []
        for start in range(0, len(order), BATCH):
            rows = order[start : start + BATCH]
            opt.zero_grad(set_to_none=True)
            loss = F.mse_loss(project(bridge, x[rows]), y[rows].float())
            loss.backward()
            opt.step()
            errors.append(loss.detach() * len(rows))
            if start == 0 or (start // BATCH + 1) % 200 == 0:
                print(f"Bridge epoch {epoch}/{EPOCHS}, {start + len(rows)}/{len(order)} rows", flush=True)
        score = dict(epoch=epoch, train_mse=float(torch.stack(errors).sum() / len(order)),
                     validation=metrics(bridge, x, y, dev))
        if not math.isfinite(score["train_mse"]):
            raise RuntimeError("Nonfinite alignment loss")
        tmp = checkpoint.with_suffix(".tmp")
        torch.save(dict(projector=bridge.projector.state_dict(), optimizer=opt.state_dict(), score=score), tmp)
        os.replace(tmp, checkpoint)
        history.append(score)
        print(f"Bridge epoch {epoch} metrics: {score}", flush=True)
    if any(p.grad is not None for p in reki.policy.parameters()) or any(
        p.grad is not None for p in bridge.encoder.parameters()
    ):
        raise RuntimeError("A frozen parameter received a gradient")
    return before, history


def run(output: Path, scratch: Path) -> None:
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    output.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with process_lock(output / ".bridge.lock"), process_lock(scratch / ".cache.lock"):
        raw, entries, recipe, episode_by_row, frame_by_row = provenance()
        warm = storage() / WARM / "projector.safetensors"
        recipe["warm_start_sha256"] = sha256(warm)
        if recipe["warm_start_sha256"] != read_json(warm.parent / "report.json")["projector_sha256"]:
            raise ValueError("Warm-start projector receipt mismatch")
        plan = output / "plan.json"
        if plan.exists() and recipe != read_json(plan):
            raise ValueError("Recipe changed; use a fresh run directory")
        write_json(plan, recipe)
        if (output / "report.json").exists():
            report = read_json(output / "report.json")
            if not report["alignment_pass"] or sha256(output / "projector.safetensors") != report["projector_sha256"]:
                raise RuntimeError("Existing alignment report did not pass verification")
            return
        reki = load_base("cuda:0")
        reki.policy.eval().requires_grad_(False)
        enc = DinoEncoder.from_weights(storage() / DINO).to(reki.device, dtype=torch.bfloat16)
        bridge = DinoVisionBridge(enc, TEACHER_SHAPE[-1]).to(reki.device)
        bridge.projector.load_state_dict(load_file(warm), strict=True)
        patches, targets = encode(reki, bridge, raw, entries, scratch, recipe, episode_by_row, frame_by_row)
        torch.set_float32_matmul_precision("high")
        train = np.flatnonzero(np.isin(episode_by_row, recipe["train_episodes"]))
        dev = np.flatnonzero(np.isin(episode_by_row, recipe["validation_episodes"]))
        before, history = fit(reki, bridge, patches, targets, train, dev, output)
        weights = output / "projector.safetensors"
        save_file({k: v.detach().cpu() for k, v in bridge.projector.state_dict().items()}, weights)
        key = "relative_mse"
        passed = history[-1]["validation"][key] < before[key]
        write_json(output / "report.json", dict(
            alignment_pass=passed, metric_definition="MSE(student, teacher) / mean(teacher**2); lower is better",
            cached_view_pairs=3 * N_FRAMES, warm_start_validation=before, epochs=history,
            selected_epoch=EPOCHS, projector_sha256=sha256(weights), frozen_parameter_gradients=False,
        ))
        if not passed:
            raise RuntimeError("Full train projector did not improve held-out token relative MSE")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    args = parser.parse_args()
    run(args.output.resolve(), args.scratch.resolve())

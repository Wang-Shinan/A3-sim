"""Forecast the next second of recorded tactile signals without simulator feedback."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from align_dino_reki_public100 import N_FRAMES, ROOT, provenance, read_json, sha256, verify_source
from safetensors.torch import save_file
from torch import nn

from roboloop.common import process_lock, write_json
from roboloop.reki_tactile import CHUNK, FORCE_DIM, HISTORY, ForceFeatures

SEED = 20261121
EPOCHS, BATCH, LR = 6, 512, 3e-4


def read_observations():
    raw, entries, plan, episodes, frames = provenance()
    state = np.empty((N_FRAMES, 8), dtype=np.float32)
    force = np.empty((N_FRAMES, FORCE_DIM), dtype=np.float32)
    columns = ["index", "episode_index", "frame_index", "observation.state", "observation.force"]
    cursor = 0
    for entry in entries:
        path = raw / entry["name"]
        verify_source(path, entry)
        table = pq.read_table(path, columns=columns)
        stop = cursor + len(table)
        rows = slice(cursor, stop)
        np.testing.assert_array_equal(table["index"].to_numpy(), np.arange(cursor, stop))
        np.testing.assert_array_equal(table["episode_index"].to_numpy(), episodes[rows])
        np.testing.assert_array_equal(table["frame_index"].to_numpy(), frames[rows])
        state[rows] = table["observation.state"].to_pylist()
        force[rows] = table["observation.force"].to_pylist()
        cursor = stop
    if cursor != N_FRAMES or not np.isfinite(state).all():
        raise ValueError("Incomplete Public100 observations")
    info = read_json(raw / "meta/info.json")
    if (info["fps"], info["total_episodes"], info["total_frames"]) != (20, 100, N_FRAMES):
        raise ValueError("Public100 metadata differs from the observed rows")
    return state, force, episodes, frames, plan, info


def run(output):
    if (output / "report.json").exists():
        raise FileExistsError("This open-loop run is already complete")
    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    state, force, episodes, frames, plan, info = read_observations()
    train_frames = np.isin(episodes, plan["train_episodes"])
    valid_force = np.isfinite(force).all(axis=-1)
    training_force = force[train_frames & valid_force]
    center = np.median(training_force, axis=0).astype(np.float32)
    scale = np.maximum(np.quantile(np.abs(training_force - center), 0.95, axis=0), 1e-3).astype(np.float32)
    state_center = state[train_frames].mean(axis=0)
    state_scale = state[train_frames].std(axis=0).clip(min=1e-3)

    lengths = np.bincount(episodes)
    anchors = np.flatnonzero(frames + CHUNK < lengths[episodes])
    history = anchors[:, None] - np.arange(HISTORY - 1, -1, -1)
    history = np.where(history >= anchors[:, None] - frames[anchors, None], history, -1)
    history_force = force[history.clip(min=0)].copy()
    history_force[history < 0] = np.nan
    targets = anchors[:, None] + np.arange(1, CHUNK + 1)
    if not np.all(episodes[targets] == episodes[anchors, None]):
        raise ValueError("Forecast target crossed an episode boundary")
    valid = valid_force[targets]
    keep = valid_force[anchors] & valid.any(axis=1)
    anchors, history_force, targets, valid = anchors[keep], history_force[keep], targets[keep], valid[keep]

    features = ForceFeatures(torch.from_numpy(center), torch.from_numpy(scale))
    current_state = torch.from_numpy(((state[anchors] - state_center) / state_scale).clip(-8, 8))
    inputs = torch.cat((current_state, features(torch.from_numpy(history_force))), dim=-1)
    labels = (force[targets] - center) / scale
    labels[~valid] = 0
    labels = torch.from_numpy(labels)
    valid = torch.from_numpy(valid)
    persistence = torch.from_numpy((force[anchors] - center) / scale)[:, None, :]
    train = torch.from_numpy(np.flatnonzero(train_frames[anchors]))
    dev = torch.from_numpy(np.flatnonzero(~train_frames[anchors]))
    model = nn.Sequential(nn.Linear(inputs.size(1), 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                          nn.Linear(256, CHUNK * FORCE_DIM), nn.Unflatten(-1, (CHUNK, FORCE_DIM)))
    nn.init.zeros_(model[-2].weight)
    nn.init.zeros_(model[-2].bias)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR)
    plan.update(
        task="predict 18 tactile/force channels at t+1 through t+20 at 20 Hz",
        inputs="left-arm state at t and up to four force readings ending at t with validity mask",
        baseline="hold the current force for the full forecast", target_rows=N_FRAMES,
        train_anchors=len(train), validation_anchors=len(dev), seed=SEED, epochs=EPOCHS,
        batch_size=BATCH, learning_rate=LR, script_sha256=sha256(Path(__file__)),
        state_center=state_center, state_scale=state_scale, force_center=center, force_scale=scale,
        job_id=os.environ.get("ROBOLOOP_JOB_ID", f"local-pid-{os.getpid()}"),
    )
    write_json(output / "plan.json", plan)
    print(f"Verified {len(plan['dataset_shards'])} shards and all {N_FRAMES} Public100 rows", flush=True)
    for epoch in range(EPOCHS):
        for batch in train[torch.randperm(len(train))].split(BATCH):
            predicted = persistence[batch] + model(inputs[batch])
            loss = nn.functional.smooth_l1_loss(predicted[valid[batch]], labels[batch][valid[batch]])
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite tactile forecast loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        print(f"epoch={epoch + 1}/{EPOCHS}", flush=True)

    with torch.no_grad():
        prediction = persistence[dev] + model.eval()(inputs[dev])
    error = (prediction - labels[dev]).abs()
    baseline = (persistence[dev] - labels[dev]).abs()
    mask = valid[dev]

    def scores(selected):
        return dict(prediction=float(error[selected].mean()), persistence=float(baseline[selected].mean()),
                    forecast_steps=int(selected.sum()))

    metrics = scores(mask)
    held_out = episodes[anchors[dev.numpy()]]
    horizon = [scores(mask & (torch.arange(CHUNK) == j)) for j in range(CHUNK)]
    per_episode = {int(ep): scores(mask & torch.from_numpy(held_out[:, None] == ep)) for ep in np.unique(held_out)}
    weight_path = output / "tactile_head.safetensors"
    temp = output / "tactile_head.tmp"
    save_file(model.state_dict(), temp)
    os.replace(temp, weight_path)
    np.savez_compressed(
        output / "validation_predictions.npz", anchor=anchors[dev.numpy()], episode=held_out,
        prediction=prediction.numpy() * scale + center, reference=force[targets[dev.numpy()]],
        valid=mask.numpy(), persistence=force[anchors[dev.numpy()]],
    )
    names = info["features"]["observation.force"].get("names")
    write_json(output / "report.json", dict(
        **metrics, metric="MAE normalized by train-only robust channel scale", by_horizon=horizon,
        by_episode=per_episode, channel_names=names, native_unit_mae=(error[mask].mean(0).numpy() * scale),
        persistence_native_unit_mae=(baseline[mask].mean(0).numpy() * scale),
        checkpoint=str(weight_path), checkpoint_sha256=sha256(weight_path), job_id=plan["job_id"],
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with process_lock(args.output / "worker.lock"):
        run(args.output)

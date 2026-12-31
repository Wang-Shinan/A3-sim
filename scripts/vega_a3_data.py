"""Freeze complete A3 collection shards and index 20-step action chunks."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import tempfile
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CAMERAS = tuple(f"observation.images.{name}" for name in ("front", "left_wrist", "right_wrist"))
STATE, ACTION = "observation.state", "action"
SOURCES = ("public100", "2x5", "2x10")
CHUNK, DIM = 20, 8


def read_json(path):
    return json.loads(path.read_text())


def publish_json(path, value):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")
    Path(stream.name).replace(path)


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def freeze_sources(public, collection):
    snapshot = {"public100": []}
    if public is not None:
        snapshot["public100"].append((public, dict(frames=42681, episodes=100), None))
    for layout in SOURCES[1:]:
        committed = []
        for lane in sorted((collection / layout).glob("lane_*")):
            progress = read_json(lane / "progress.json")
            for sequence in range(progress["shards"]):
                shard = lane / f"shard_{sequence:06d}"
                receipt_path = shard / "receipt.json"
                receipt = read_json(receipt_path)
                if (receipt["layout"], receipt["lane"], receipt["sequence"]) != (
                    layout, int(lane.name.removeprefix("lane_")), sequence,
                ):
                    raise ValueError(f"Invalid collection receipt {receipt_path}")
                if receipt["episodes"]:
                    committed.append((shard / "left8", receipt, receipt_path))
        if not committed:
            raise ValueError(f"No completed demonstrations for {layout}")
        snapshot[layout] = committed
    return snapshot


def _float_matrix(column):
    values = np.asarray(column.to_pylist(), dtype=np.float32)
    if values.shape != (len(column), DIM) or not np.isfinite(values).all():
        raise ValueError("Expected finite eight-dimensional A3 coordinates")
    return values


def index_dataset(work):
    source, (root, receipt, receipt_path) = work
    info_path = root / "meta/info.json"
    info = read_json(info_path)
    valid = (info["fps"], info["total_frames"], info["total_episodes"]) == (
        20, receipt["frames"], receipt["episodes"],
    )
    feats = info["features"]
    if not valid or any(feats[key]["shape"] != [DIM] for key in (STATE, ACTION)) or any(
        feats[key]["dtype"] != "image" or feats[key]["shape"] != [256, 256, 3] for key in CAMERAS
    ):
        raise ValueError(f"A3 dataset contract mismatch: {root}")
    if receipt_path is not None:
        summary = read_json(root / "collection_summary.json")
        if (summary["complete_demonstrations"], summary["randomization_profile"],
                summary.get("target_layout", "2x5"), summary["stored_action_mode"]) != (
            True, "advanced", source, "joint_position",
        ):
            raise ValueError(f"Invalid collection summary: {root}")
    task_path = root / "meta/tasks.parquet"
    tasks = {item["task_index"]: item["task"] for item in pq.read_table(task_path).to_pylist()}
    files, columns = [], []
    for path in sorted((root / "data").rglob("*.parquet")):
        parquet = pq.ParquetFile(path)
        table = parquet.read(columns=["index", "episode_index", "frame_index", "task_index", STATE, ACTION])
        files.append(dict(path=str(path), rows=len(table), bytes=path.stat().st_size))
        columns.append((
            *[table[key].to_numpy() for key in ("index", "episode_index", "frame_index", "task_index")],
            _float_matrix(table[STATE]), _float_matrix(table[ACTION]),
        ))
    if not files:
        raise ValueError(f"No data Parquets in {root}")
    index, episodes, frames, task_ids, states, actions = tuple(map(np.concatenate, zip(*columns, strict=True)))
    if not np.array_equal(index, np.arange(info["total_frames"])):
        raise ValueError(f"Nonconsecutive A3 rows in {root}")
    begins = np.r_[0, np.flatnonzero(np.diff(episodes)) + 1]
    ends = np.r_[begins[1:], len(episodes)]
    if not np.array_equal(episodes[begins], np.arange(info["total_episodes"])) or not np.array_equal(
        frames, index - np.repeat(begins, ends - begins),
    ):
        raise ValueError(f"Inconsistent episode/frame ordering in {root}")
    if any(t not in tasks for t in np.unique(task_ids)) or not np.array_equal(
        task_ids, np.repeat(task_ids[begins], ends - begins),
    ):
        raise ValueError(f"Invalid task indices in {root}")
    good = np.zeros(len(index), dtype=bool)
    for lo, hi in zip(begins, ends, strict=True):
        good[lo:hi - CHUNK + 1 if hi - lo >= CHUNK else lo] = True
    result = dict(path=str(root), frames=len(index), episodes=len(begins), info_sha256=file_sha(info_path),
                  tasks_sha256=file_sha(task_path), tasks=tasks, files=files,
                  receipt=str(receipt_path) if receipt_path else None,
                  receipt_sha256=file_sha(receipt_path) if receipt_path else None)
    return source, result, states, actions, task_ids.astype(np.int16), good


def create_index(public, collection, output, workers, *, relative_paths=False):
    if (output / "dataset_index.json").exists():
        raise FileExistsError(output / "dataset_index.json")
    snapshot = freeze_sources(public, collection)
    pending = [(source, item) for source in SOURCES for item in snapshot[source]]
    aggregate = {source: dict(frames=0, episodes=0, usable_anchors=0, datasets=[]) for source in SOURCES}
    states, actions, task_ids, coverage = [], [], [], []
    cursor = 0
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for i, (source, entry, state, action, task, good) in enumerate(executor.map(index_dataset, pending), 1):
            loc = 0
            for f in entry["files"]:
                f["offset"] = cursor + loc
                loc += f["rows"]
            entry["usable_anchors"] = int(good.sum())
            dst = aggregate[source]
            dst["datasets"].append(entry)
            for name in ("frames", "episodes", "usable_anchors"):
                dst[name] += entry[name]
            cursor += len(action)
            states.append(state)
            actions.append(action)
            task_ids.append(task)
            coverage.append(good)
            if i % 100 == 0 or i == len(pending):
                print(f"indexed {i}/{len(pending)} complete datasets ({cursor} frames)", flush=True)
    state, action, task_ids, coverage = map(np.concatenate, (states, actions, task_ids, coverage))
    array_path = output / "dataset_arrays.npz"
    with tempfile.NamedTemporaryFile("wb", dir=output, delete=False) as stream:
        np.savez(stream, state=state, action=action, task_ids=task_ids, coverage=coverage)
    Path(stream.name).replace(array_path)
    normalization = {
        name: np.quantile(array, [0.01, 0.99], axis=0).tolist()
        for name, array in (("state", state), ("action", action))
    }
    manifest = dict(created_at=dt.datetime.now(dt.timezone.utc).isoformat(), public100=str(public) if public else None,
                    collection=str(collection), chunk=CHUNK, fps=20, camera_columns=CAMERAS, dim=DIM,
                    total_frames=cursor, arrays=str(array_path), arrays_sha256=file_sha(array_path),
                    normalization_q01_q99=normalization, sources=aggregate)
    if relative_paths:
        for key in ("public100", "collection", "arrays"):
            if manifest[key] is not None:
                manifest[key] = os.path.relpath(manifest[key], output)
        for group in aggregate.values():
            for entry in group["datasets"]:
                entry["path"] = os.path.relpath(entry["path"], output)
                if entry["receipt"] is not None:
                    entry["receipt"] = os.path.relpath(entry["receipt"], output)
                for file in entry["files"]:
                    file["path"] = os.path.relpath(file["path"], output)
    publish_json(output / "dataset_index.json", manifest)
    print(json.dumps({source: {k: v for k, v in info.items() if k != "datasets"}
                      for source, info in aggregate.items()}, indent=2), flush=True)


def normalize(values, bounds):
    low, high = np.asarray(bounds, dtype=np.float32)
    scaled = 2 * (values - low) / np.maximum(high - low, 1e-5) - 1
    return np.clip(scaled, -1, 1)


class A3Replay:
    """Read original image Parquets on demand against the immutable numeric index."""

    def __init__(self, index, *, normalized=True):
        index = Path(index).resolve()
        self.index_dir = index.parent
        self.manifest = read_json(index)
        manifest = self.manifest
        path = self.index_dir / manifest["arrays"]
        if manifest["arrays_sha256"] != file_sha(path):
            raise ValueError("Dataset array index failed verification")
        with np.load(path, allow_pickle=False) as arrays:
            self.tasks = arrays["task_ids"]
            self.valid = arrays["coverage"]
            ranges = manifest["normalization_q01_q99"]
            self.states, self.actions = arrays["state"], arrays["action"]
            if normalized:
                self.states = normalize(self.states, ranges["state"])
                self.actions = normalize(self.actions, ranges["action"])
        self.groups = {source: [(file, dataset["tasks"]) for dataset in manifest["sources"][source]["datasets"]
                               for file in dataset["files"]] for source in SOURCES}
        self.files = sorted((file for groups in self.groups.values() for file, _ in groups),
                            key=lambda file: file["offset"])
        self.offsets = np.array([file["offset"] for file in self.files])
        self.groups = {source: [item for item in groups if self._anchors(item[0]).size]
                       for source, groups in self.groups.items()}
        self.tables = OrderedDict()

    def _anchors(self, file):
        return np.flatnonzero(self.valid[file["offset"]:file["offset"] + file["rows"]])

    def schedule(self, source, count, seed):
        rng = np.random.default_rng(seed)
        anchors = [self._anchors(file) for file, _ in self.groups[source]]
        sizes = np.array([len(rows) for rows in anchors])
        frames, groups = int(sizes.sum()), len(sizes)
        if count and not frames:
            raise ValueError(f"No trainable anchors for {source}")
        result = []
        while len(result) < count:
            order = rng.permutation(groups)
            take = min(frames, count - len(result))
            if take <= groups:
                quotas = np.zeros(groups, dtype=int)
                quotas[order[:take]] = 1
            else:
                allocation = (take - groups) * (sizes - 1) / (frames - groups)
                quotas = 1 + np.floor(allocation).astype(int)
                residual = take - int(quotas.sum())
                priority = order[np.argsort(-(allocation - (quotas - 1))[order], kind="stable")]
                quotas[priority[:residual]] += 1
            for i in order:
                if quotas[i]:
                    selected = rng.choice(anchors[i], int(quotas[i]), replace=False)
                    result.extend((int(i), int(row)) for row in selected)
        return result

    def images(self, file, row):
        path = self.index_dir / file["path"]
        if path not in self.tables:
            if path.stat().st_size != file["bytes"]:
                raise ValueError(f"Published input changed: {path}")
            self.tables[path] = pq.read_table(path, columns=list(CAMERAS))
            if len(self.tables) > 6:
                self.tables.popitem(last=False)
        self.tables.move_to_end(path)
        table = self.tables[path]
        images = []
        for camera in CAMERAS:
            with Image.open(io.BytesIO(table[camera][row]["bytes"].as_py())) as image:
                if image.mode != "RGB" or image.size != (256, 256):
                    raise ValueError(f"Invalid RGB frame in {path}")
                images.append(image.copy())
        return images

    def images_at(self, index):
        if not 0 <= index < len(self.valid):
            raise IndexError(index)
        slot = np.searchsorted(self.offsets, index, side="right") - 1
        file = self.files[slot]
        return self.images(file, index - file["offset"])

    def example(self, source, selection):
        group, row = selection
        file, tasks = self.groups[source][group]
        anchor = file["offset"] + row
        if not self.valid[anchor]:
            raise ValueError("Requested a partial action chunk")
        return dict(images=self.images(file, row), state=self.states[anchor], actions=self.actions[anchor:anchor + CHUNK],
                    task=tasks[str(int(self.tasks[anchor]))], anchor=anchor, source=source)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--public", required=True, type=Path)
    parser.add_argument("--collection", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    create_index(args.public.resolve(), args.collection.resolve(), args.output.resolve(), args.workers)

from __future__ import annotations

import collections
import shutil
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from .common import ROOT, read_json, storage, write_json

CAMERAS = ("front", "left_wrist", "right_wrist")


def dataset_registry(path=None):
    """Named A3 training datasets: raw dir, split file, view name and pinned frame counts."""
    return read_json(path or ROOT / "configs/data/datasets.json")["datasets"]


def checked_split(path=None, episode_ids=None):
    split = read_json(path or ROOT / "configs/data/split.json")
    train, val = split["train_episodes"], split["validation_episodes"]
    if not train or not val or len(set(train + val)) != len(train + val):
        raise ValueError("Expected unique and disjoint episode IDs")
    episodes = set(range(100)) if episode_ids is None else set(episode_ids)
    if set(train + val) != episodes:
        raise ValueError("Split must cover every dataset episode ID")
    return split


def feature_stats(states, actions):
    """Normalization stats of already-filtered train frames (Nx8 state/action arrays)."""
    result = {}
    for key, values in (("observation.state", states), ("action", actions)):
        values = np.asarray(values, dtype=np.float32)
        if values.ndim != 2 or values.shape[1] != 8 or not np.isfinite(values).all():
            raise ValueError(f"{key} must be finite Nx8 absolute joint targets")
        if not len(values):
            raise ValueError("No training frames")
        block = dict(
            min=values.min(0).tolist(),
            max=values.max(0).tolist(),
            mean=values.mean(0).tolist(),
            std=values.std(0).tolist(),
            count=[len(values)],
        )
        for q in (1, 10, 50, 90, 99):
            block[f"qk{q:02}"] = block[f"q{q:02}"] = np.quantile(values, q / 100, axis=0).tolist()
        result[key] = block
    return result


def train_statistics(states, actions, episode_ids, train_ids):
    keep = np.isin(episode_ids, train_ids)
    return feature_stats(np.asarray(states)[keep], np.asarray(actions)[keep])


def _scan_dataset(raw, split_path):
    """Frame columns, episode counts and split of one raw LeRobot dataset, with checks."""
    raw = Path(raw).resolve()
    info = read_json(raw / "meta/info.json")
    if info["fps"] != 20:
        raise ValueError("A3 requires 20Hz")
    for camera in CAMERAS:
        if info["features"][f"observation.images.{camera}"]["shape"] != [256, 256, 3]:
            raise ValueError(f"Unexpected RGB camera contract: {camera}")
    states, actions, ids = [], [], []
    for path in sorted((raw / "data").rglob("*.parquet")):
        t = pq.read_table(path, columns=["episode_index", "observation.state", "action"])
        ids.extend(t["episode_index"].to_pylist())
        states.extend(t["observation.state"].to_pylist())
        actions.extend(t["action"].to_pylist())
    counts = collections.Counter(ids)
    if not counts:
        raise ValueError(f"No frames found under {raw / 'data'}")
    split = checked_split(split_path, set(counts))
    return dict(raw=raw, split=split, info=info, states=states, actions=actions, ids=ids,
                counts=counts)


def _link_subdir(raw, view, name):
    source, target = raw / name, view / name
    if target.is_symlink() and target.resolve() != source.resolve():
        raise ValueError("Training view points to another dataset")
    if not target.exists():
        target.symlink_to(source, target_is_directory=True)


def _write_view(name, entry, scan, numeric):
    """Write one training view (meta copy + data/videos links + stats) and its audit."""
    raw = scan["raw"]
    if "view_path" in entry:
        view = Path(entry["view_path"]).resolve()
    else:
        view = (storage() / "training_data" / entry["view"]).resolve()
    if view == raw or view.is_relative_to(raw):
        raise ValueError("Training view must not modify the raw dataset")
    view.mkdir(parents=True, exist_ok=True)
    if not (view / "meta").exists():
        shutil.copytree(raw / "meta", view / "meta")
    _link_subdir(raw, view, "data")
    # LeRobot v3 video layout: frames live in videos/, not inside the parquet files.
    if (raw / "videos" / f"observation.images.{CAMERAS[0]}").is_dir():
        _link_subdir(raw, view, "videos")
    stats = read_json(raw / "meta/stats.json")
    stats.update(numeric)
    write_json(view / "meta/stats.json", stats)
    ntrain = sum(scan["counts"][i] for i in scan["split"]["train_episodes"])
    if (expected := entry.get("expected_total_frames")) is not None and len(scan["ids"]) != expected:
        raise ValueError(f"{name}: expected {expected} total frames, found {len(scan['ids'])}")
    if (expected := entry.get("expected_train_frames")) is not None and ntrain != expected:
        raise ValueError(f"{name}: expected {expected} train frames, found {ntrain}")
    audit = dict(
        dataset=name,
        dataset_revision=scan["split"]["dataset_revision"],
        source=entry.get("source"),
        train_episodes=scan["split"]["train_episodes"],
        validation_episodes=scan["split"]["validation_episodes"],
        train_frames=ntrain,
        validation_frames=len(scan["ids"]) - ntrain,
        features=numeric,
        raw=str(raw),
        view=str(view),
    )
    write_json(view / "roboloop_data.json", audit)
    return audit


def prepare_group(names):
    """Training views for every named dataset sharing one union normalization.

    The same state/action stats, computed from the union of all datasets' train
    episodes, are written into every view so the exported checkpoint collapses to a
    single shared stats set.
    """
    names = list(dict.fromkeys(names))
    registry = dataset_registry()
    if unknown := [n for n in names if n not in registry]:
        raise ValueError(f"Unknown datasets {unknown}; registered: {sorted(registry)}")
    scans = {
        name: _scan_dataset(storage() / registry[name]["raw"], ROOT / registry[name]["split"])
        for name in names
    }
    keep = lambda s: np.isin(s["ids"], s["split"]["train_episodes"])  # noqa: E731
    numeric = feature_stats(
        np.concatenate([np.asarray(s["states"])[keep(s)] for s in scans.values()]),
        np.concatenate([np.asarray(s["actions"])[keep(s)] for s in scans.values()]),
    )
    audits = {name: _write_view(name, registry[name], scans[name], numeric) for name in names}
    return dict(datasets=audits, normalization=numeric)


def prepare(raw=None, split_path=None, view=None):
    raw = Path(raw or storage() / "datasets/a3-public-100").resolve()
    entry = dict(dataset_registry()["a3"], view="a3")
    if view is not None:
        entry["view_path"] = view
    scan = _scan_dataset(raw, split_path or ROOT / entry["split"])
    numeric = train_statistics(scan["states"], scan["actions"], scan["ids"], scan["split"]["train_episodes"])
    return _write_view("a3", entry, scan, numeric)


def register_a3():
    from reki.data.robotics.registry import ABSOLUTE_JOINT, DATASETS, DatasetSpec

    for name in dataset_registry():
        DATASETS[name] = DatasetSpec(
            family="A3",
            control_mode=ABSOLUTE_JOINT,
            cameras={
                f"observation.images.{src}": f"observation.images.{dst}"
                for src, dst in zip(
                    CAMERAS, ("camera_top", "camera_wrist_left", "camera_wrist_right"), strict=True
                )
            },
            embodiment="a3_left_joint",
            root=Path(),
            robot_type="a3_dual_arm_left7_gripper",
        )

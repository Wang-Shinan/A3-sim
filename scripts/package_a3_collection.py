"""Package a completed Advanced A3 collection and build its training index."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from vega_a3_data import A3Replay, CAMERAS, CHUNK, DIM, SOURCES, create_index, publish_json, read_json

LAYOUTS = SOURCES[1:]
COUNTS = ("frames", "episodes", "attempts", "shards")


def package_shard(source, output, layout, lane, sequence):
    relative = Path(layout) / f"lane_{lane:02d}" / f"shard_{sequence:06d}"
    shard = source / relative
    receipt = read_json(shard / "receipt.json")
    if (receipt["layout"], receipt["lane"], receipt["sequence"]) != (layout, lane, sequence):
        raise ValueError(f"Unexpected receipt in {shard}")
    seeds = []
    if receipt["episodes"]:
        for view, dimensions in (("dual", 16), ("left8", DIM)):
            root = shard / view
            info = read_json(root / "meta/info.json")
            if (info["fps"], info["total_episodes"], info["total_frames"]) != (
                20, receipt["episodes"], receipt["frames"],
            ) or any(info["features"][key]["shape"] != [dimensions] for key in ("observation.state", "action")):
                raise ValueError(f"Dataset metadata differs from receipt in {root}")
            if view == "dual":
                frames = sum(pq.ParquetFile(p).metadata.num_rows for p in (root / "data").rglob("*.parquet"))
                if frames != receipt["frames"]:
                    raise ValueError(f"Unexpected dual-arm Parquet row count in {root}")
        root = shard / "left8"
        with (root / "a3_episode_metadata.jsonl").open() as stream:
            episodes = [json.loads(line) for line in stream if line.strip()]
        if len(episodes) != receipt["episodes"] or sum(row["frames"] for row in episodes) != receipt["frames"]:
            raise ValueError(f"Episode ledger differs from receipt in {root}")
        seeds = [row["seed"] for row in episodes]
    elif receipt["frames"]:
        raise ValueError(f"An empty shard reports frames in {shard}")
    shutil.copytree(shard, output / relative, copy_function=os.link)
    return receipt, seeds


def package_lane(source, output, lane_dir):
    layout = lane_dir.parent.name
    lane = int(lane_dir.name.removeprefix("lane_"))
    progress_path = lane_dir / "progress.json"
    progress = read_json(progress_path)
    if (progress["layout"], progress["lane"]) != (layout, lane) or progress["frames"] < progress["target_frames"]:
        raise ValueError(f"Incomplete or inconsistent lane {lane_dir}")
    totals = dict.fromkeys(COUNTS, 0)
    seeds = []
    for sequence in range(progress["shards"]):
        receipt, collected = package_shard(source, output, layout, lane, sequence)
        for key in COUNTS[:-1]:
            totals[key] += receipt[key]
        totals["shards"] += 1
        seeds.extend(collected)
    if any(totals[key] != progress[key] for key in COUNTS):
        raise ValueError(f"Lane totals differ from receipts in {lane_dir}")
    shutil.copy2(progress_path, output / progress_path.relative_to(source))
    return layout, totals, seeds


def package_collection(source, destination, workers):
    complete = read_json(source / "complete.json")
    if set(complete) != set(LAYOUTS) or (source / "exit_code").read_text().strip() != "0":
        raise ValueError(f"Collection has not completed successfully in {source}")
    if destination.exists():
        raise FileExistsError(destination)
    if destination.is_relative_to(source):
        raise ValueError("Package must be written outside the source collection")
    output = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    print(f"Staging package in {output}", flush=True)
    lanes = [lane for layout in LAYOUTS for lane in sorted((source / layout).glob("lane_*"))]
    totals = {layout: dict.fromkeys(COUNTS, 0) for layout in LAYOUTS}
    seen = set()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(package_lane, source, output, lane) for lane in lanes]
        for lane, future in zip(lanes, futures, strict=True):
            layout, counts, seeds = future.result()
            print(f"Packaged {layout}/{lane.name}: {counts['shards']} shards", flush=True)
            unique = set(seeds)
            if len(unique) != len(seeds) or seen.intersection(unique):
                raise ValueError(f"Duplicate episode seed in {lane}")
            seen.update(unique)
            for key in COUNTS:
                totals[layout][key] += counts[key]
    for layout in LAYOUTS:
        if any(totals[layout][key] != complete[layout][key] for key in COUNTS):
            raise ValueError(f"Packaged {layout} totals differ from the collection completion record")
    shutil.copy2(source / "complete.json", output / "complete.json")

    create_index(None, output, output, workers, relative_paths=True)
    index = output / "dataset_index.json"
    replay = A3Replay(index, normalized=False)
    for layout in LAYOUTS:
        counts = replay.manifest["sources"][layout]
        if any(counts[key] != totals[layout][key] for key in ("frames", "episodes")):
            raise ValueError(f"Training index totals differ for {layout}")
        # Read the first, middle and last Parquet groups through the training reader.
        groups = replay.groups[layout]
        for group in sorted({0, len(groups) // 2, len(groups) - 1}):
            file, _ = groups[group]
            offset = file["offset"]
            anchors = np.flatnonzero(replay.valid[offset:offset + file["rows"]])
            sample = replay.example(layout, (group, int(anchors[len(anchors) // 2])))
            if len(sample["images"]) != len(CAMERAS) or sample["actions"].shape != (CHUNK, DIM) or not sample["task"]:
                raise ValueError(f"Training reader check failed for {layout} group {group}")
        totals[layout].update(usable_anchors=counts["usable_anchors"], hours=counts["frames"] / 72000)
    publish_json(output / "package.json", dict(
        index=index.name, source_collection=str(source), format="A3Replay indexed LeRobot v3 shards",
        views=["dual", "left8"], training_view="left8", fps=20, layouts=totals,
        total_frames=sum(layout["frames"] for layout in totals.values()),
        total_episodes=len(seen),
        total_hours=sum(layout["hours"] for layout in totals.values()),
    ))
    if destination.exists():
        raise FileExistsError(destination)
    output.rename(destination)
    print(f"Published {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("collection", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    package_collection(args.collection.resolve(), args.output.resolve(), args.workers)

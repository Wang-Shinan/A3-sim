"""Collect and merge A3 cookie 2x5 expert demonstrations on one host."""

import argparse
import fcntl
import io
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
A3 = ROOT / "vendor/a3"
sys.path[:0] = [str(ROOT / "src"), str(A3 / "src")]

from roboloop.common import read_json, write_json  # noqa: E402


def ledger(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def collect_shard(job, *, run, env, lock_fd, videos):
    from a3_dual_arm_sim.data.audit import audit_training_dataset

    name, start, target, budget = job
    dest = run / name
    repo_id = f"local/a3-shard-{name.removeprefix('shard_')}"
    if dest.exists():
        audit_training_dataset(dest, repo_id=repo_id)
        validate_seeds(dest, start, target, budget)
        print(f"{name} already collected", flush=True)
    else:
        # A crashed writer can leave buffered parquet and sidecars out of sync.
        # Rebuild only its unpublished shard, preserving the previous logs.
        stage = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=run))
        with (stage / "collect.log").open("w") as log:
            command = [
                sys.executable,
                str(A3 / "examples/collect_cookie_benchmark.py"),
                "--root",
                str(stage / "dataset"),
                "--repo-id",
                repo_id,
                "--config",
                str(run / "simulator.json"),
                "--randomization-config",
                str(run / "randomization.json"),
                "--seed-start",
                str(start),
                "--episodes",
                str(target),
                "--max-attempts",
                str(budget),
                "--complete-demonstrations",
            ]
            if not videos:
                command.append("--no-videos")
            print(f"{name} seeds {start}..{start + budget - 1}, log {log.name}", flush=True)
            result = subprocess.run(
                command, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock_fd,)
            )
        if result.returncode:
            raise RuntimeError(f"{name} exited {result.returncode}, see {log.name}")
        accepted = stage / "dataset/a3_episode_metadata.jsonl"
        count = len(ledger(accepted)) if accepted.exists() else 0
        if count != target:
            raise RuntimeError(f"{name} saved {count}/{target}, see {log.name}")
        validate_seeds(stage / "dataset", start, target, budget)
        # Collection audited the completed dataset before returning.
        (stage / "dataset").rename(dest)
        print(f"{name} saved {count}/{target}", flush=True)
    return dest


def validate_seeds(dataset, start, target, budget):
    attempts = ledger(dataset / "attempts.jsonl")
    saved = ledger(dataset / "a3_episode_metadata.jsonl")
    if (
        [r["seed"] for r in attempts] != list(range(start, start + len(attempts)))
        or len(attempts) > budget
        or len(saved) != target
        or [r["seed"] for r in saved] != [r["seed"] for r in attempts if r["success"]]
    ):
        raise ValueError(f"Attempt and success ledgers disagree with seed plan in {dataset}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episodes", type=int, required=True, help="Successful demonstrations to save")
    parser.add_argument("--profile", choices=["basic", "medium", "advanced"], default="advanced")
    parser.add_argument("--source-column", choices=["1", "2", "3", "4", "random"], default="1")
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--episodes-per-shard", type=int, default=5)
    parser.add_argument("--attempts-per-shard", type=int, default=25)
    parser.add_argument(
        "--videos", action="store_true", help="Use AV1 videos instead of Public100-style inline PNG frames"
    )
    parser.add_argument("--seed-start", type=int, required=True)
    args = parser.parse_args()
    if min(args.episodes, args.workers, args.episodes_per_shard, args.attempts_per_shard) < 1:
        parser.error("episode, worker and attempt counts must be positive")
    if args.seed_start < 0 or args.attempts_per_shard < min(args.episodes, args.episodes_per_shard):
        parser.error("require a nonnegative seed and sufficient attempts per shard")
    jobs = [
        (
            f"shard_{i:05d}",
            args.seed_start + i * args.attempts_per_shard,
            min(args.episodes_per_shard, args.episodes - offset),
            args.attempts_per_shard,
        )
        for i, offset in enumerate(range(0, args.episodes, args.episodes_per_shard))
    ]
    last = jobs[-1][1] + args.attempts_per_shard - 1
    for path in (ROOT / "configs/eval").glob("*.yaml"):
        reserved = yaml.safe_load(path.read_text()).get("seeds", [])
        if any(args.seed_start <= seed <= last for seed in reserved):
            parser.error(f"seed range overlaps evaluation seeds in {path.name}")
    config = yaml.safe_load((A3 / "configs/randomization.yaml").read_text())
    config.update(profile=args.profile, source_column=args.source_column)
    plan = dict(
        schema_version=1,
        randomization=config,
        complete_demonstrations=True,
        use_videos=args.videos,
        simulator_config=yaml.safe_load((A3 / "configs/cookie_batch.yaml").read_text()),
        jobs=[list(job) for job in jobs],
    )
    run = args.output.resolve()
    run.mkdir(parents=True, exist_ok=True)
    with (run / ".collection.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (run / "plan.json").exists():
            if plan != read_json(run / "plan.json"):
                parser.error("output has a different collection plan, use a new directory")
        elif any(p.name != ".collection.lock" for p in run.iterdir()):
            parser.error("output must be empty for a new run")
        else:
            write_json(run / "plan.json", plan)
        write_json(run / "randomization.json", config)
        write_json(run / "simulator.json", plan["simulator_config"])
        env = dict(
            os.environ,
            MUJOCO_GL="egl",
            PYOPENGL_PLATFORM="egl",
            PYTHONUNBUFFERED="1",
            PYTHONPATH=str(A3 / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""),
        )
        worker = partial(collect_shard, run=run, env=env, lock_fd=lock.fileno(), videos=args.videos)
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            shards = list(pool.map(worker, jobs))
        finalize(run, shards, env, lock.fileno(), args.episodes)


def finalize(run, shards, env, lock_fd, target):
    from a3_dual_arm_sim.data.audit import audit_training_dataset
    from a3_dual_arm_sim.data.prepare_left_arm_dataset_cli import convert

    raw = run / "merged"
    left = run / "left8"
    if not raw.exists():
        stage = Path(tempfile.mkdtemp(prefix=".merge-", dir=run))
        command = [
            sys.executable,
            str(A3 / "scripts/merge_codex_shards.py"),
            "--out-root",
            str(run),
            "--repo-id",
            "local/a3",
            "--shards",
            *map(str, shards),
            "--output",
            str(stage / "dataset"),
        ]
        subprocess.run(command, env=env, pass_fds=(lock_fd,), check=True)
        audit_training_dataset(stage / "dataset", repo_id="local/a3")
        (stage / "dataset").rename(raw)
    if left.exists():
        candidate = left
        report = audit_training_dataset(left, repo_id="local/a3-left8")
    else:
        stage = Path(tempfile.mkdtemp(prefix=".left8-", dir=run))
        candidate = stage / "dataset"
        report = convert(raw, candidate)
    if report["episodes"] != target:
        raise ValueError(f"Expected {target} episodes, found {report['episodes']}")
    report["attempts"] = len(ledger(raw / "attempts.jsonl"))
    info = read_json(candidate / "meta/info.json")
    validate_frames(candidate, report["camera_keys"], info)
    summary = read_json(candidate / "collection_summary.json")
    if candidate != left:
        candidate.rename(left)
    report.update(root=str(left), repo_id="local/a3-left8")
    report.update(
        profile=summary["randomization_profile"],
        source_column=summary["source_column"],
        fps=info["fps"],
        use_videos=summary["use_videos"],
        shards=len(shards),
    )
    write_json(run / "report.json", report)
    print(json.dumps(report, indent=2), flush=True)


def validate_frames(root, cameras, info):
    """Check the persisted left-arm data and camera payloads used for training."""
    import numpy as np
    import pyarrow.parquet as pq
    from PIL import Image

    videos = info["features"][cameras[0]]["dtype"] == "video"
    columns = ["action", "observation.state"] + ([] if videos else cameras)
    for path in sorted((root / "data").rglob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(batch_size=64, columns=columns):
            for key in columns[:2]:
                values = np.asarray(batch[key].to_pylist(), dtype=np.float32)
                if values.shape != (len(batch), 8) or not np.isfinite(values).all():
                    raise ValueError(f"Invalid left-arm {key} in {path}")
            for camera in columns[2:]:
                for blob in batch[camera].field("bytes").to_pylist():
                    with Image.open(io.BytesIO(blob)) as frame:
                        if frame.size != (256, 256) or frame.mode != "RGB":
                            raise ValueError(f"Invalid {camera} image in {path}")
                        frame.verify()
    if videos:
        import av

        # LeRobot v3 stores the camera's file and time span per episode.
        ends = {}
        for path in sorted((root / "meta/episodes").rglob("*.parquet")):
            for episode in pq.read_table(path).to_pylist():
                for camera in cameras:
                    key = f"videos/{camera}/"
                    file = root / info["video_path"].format(
                        video_key=camera,
                        chunk_index=episode[key + "chunk_index"],
                        file_index=episode[key + "file_index"],
                    )
                    first = round(episode[key + "from_timestamp"] * info["fps"])
                    last = round(episode[key + "to_timestamp"] * info["fps"])
                    if first != ends.get(file, 0) or last - first != episode["length"]:
                        raise ValueError(f"Invalid episode video span for {file}")
                    ends[file] = last
        for file, expected in ends.items():
            with av.open(str(file)) as container:
                count = 0
                for frame in container.decode(video=0):
                    if (frame.width, frame.height) != (256, 256):
                        raise ValueError(f"Invalid video dimensions in {file}")
                    count += 1
                if count != expected:
                    raise ValueError(f"Expected {expected} frames in {file}, decoded {count}")


if __name__ == "__main__":
    main()

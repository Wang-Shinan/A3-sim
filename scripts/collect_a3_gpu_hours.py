"""Run the 100-hour A3 advanced collection on one TI-ONE worker."""

import argparse
import ctypes
import os
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from collect_a3_parallel import A3, ledger, read_json, validate_frames, validate_seeds, write_json

FPS = 20
TARGET = 50 * 3600 * FPS
PER_GPU = 4
# Keep seed windows stable when the number of workers changes on resume.
SEED_WINDOW_STRIDE = 16
BUDGET = 24
BASE_SEED = 2_000_000
LAYOUTS = ("2x5", "2x10")


def gpu_uuids(expected_count):
    cuda = ctypes.CDLL("libcuda.so.1")

    def check(rc):
        if rc:
            raise RuntimeError(f"CUDA driver error {rc}")

    check(cuda.cuInit(0))
    count = ctypes.c_int()
    check(cuda.cuDeviceGetCount(ctypes.byref(count)))
    if count.value != expected_count:
        raise RuntimeError(f"Expected {expected_count} allocated CUDA GPUs, found {count.value}")
    ids = []
    for index in range(count.value):
        dev = ctypes.c_int()
        value = (ctypes.c_ubyte * 16)()
        check(cuda.cuDeviceGet(ctypes.byref(dev), index))
        check(cuda.cuDeviceGetUuid(ctypes.byref(value), dev))
        ids.append("GPU-" + str(uuid.UUID(bytes=bytes(value))))
    if len(set(ids)) != expected_count:
        raise RuntimeError("Duplicate GPU mapping")
    return ids


def run_window(out, bundle, layout, lane, seq, requested, env):
    from a3_dual_arm_sim.data.prepare_left_arm_dataset_cli import convert

    name = f"shard_{seq:06d}"
    dest = out / name
    start = BASE_SEED + (seq * SEED_WINDOW_STRIDE + lane) * BUDGET
    collector = "collect_cookie_2x10.py" if layout == "2x10" else "collect_cookie_benchmark.py"
    repo_id = f"local/a3-{layout}-l{lane}-s{seq}"
    with tempfile.TemporaryDirectory(prefix=f"a3-{lane}-") as work:
        raw = Path(work) / "raw"
        log = out / f"{name}.log"
        command = [
            sys.executable,
            str(A3 / "examples" / collector),
            "--config",
            str(bundle / f"{layout}-sim.json"),
            "--randomization-config",
            str(bundle / f"{layout}-randomization.json"),
            "--root",
            str(raw),
            "--repo-id",
            repo_id,
            "--seed-start",
            str(start),
            "--episodes",
            str(requested),
            "--max-attempts",
            str(BUDGET),
            "--complete-demonstrations",
            "--no-videos",
        ]
        # Keep LeRobot temporary PNGs and Hugging Face dataset caches on the worker disk.
        with log.open("a") as stream:
            subprocess.run(
                command,
                env=dict(env, HF_DATASETS_CACHE=str(Path(work) / "hf")),
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
            )
        saved = raw / "a3_episode_metadata.jsonl"
        episodes = len(ledger(saved)) if saved.exists() else 0
        attempts = ledger(raw / "attempts.jsonl")
        if not episodes and len(attempts) != BUDGET:
            raise RuntimeError(f"Unexpected short collection, see {log}")
        if any(r.get("phase") == "SETUP_OR_EXPERT_EXCEPTION" for r in attempts) and not episodes:
            raise RuntimeError(f"No accepted episodes and setup/expert errors, see {log}")
        stage = Path(tempfile.mkdtemp(prefix=f".{name}-", dir=out))
        frames = 0
        if episodes:
            validate_seeds(raw, start, episodes, BUDGET)
            subset = stage / "left8"
            # Persist both the original dual-arm recording and its DINO-compatible view.
            dual = stage / "dual"
            shutil.copytree(raw, dual, ignore=shutil.ignore_patterns("images"))
            report = convert(dual, subset)
            info = read_json(subset / "meta/info.json")
            summary = read_json(subset / "collection_summary.json")
            if (
                info["fps"] != FPS
                or summary["randomization_profile"] != "advanced"
                or summary.get("target_layout", "2x5") != layout
                or not summary["complete_demonstrations"]
                or (layout == "2x10" and summary["first_grasp_mode"] != 5)
            ):
                raise ValueError(f"Unexpected collection contract in {stage}")
            validate_frames(subset, report["camera_keys"], info)
            summary["source_dataset"] = str(dest / "dual")
            write_json(subset / "collection_summary.json", summary)
            frames = report["frames"]
        else:
            shutil.copy2(raw / "attempts.jsonl", stage / "attempts.jsonl")
        receipt = dict(
            layout=layout,
            lane=lane,
            sequence=seq,
            first_seed=start,
            episodes=episodes,
            frames=frames,
            attempts=len(attempts),
        )
        write_json(stage / "receipt.json", receipt)
        stage.rename(dest)
        return receipt


def collect_lane(root, bundle, layout, lane, target, env):
    out = root / layout / f"lane_{lane:02d}"
    out.mkdir(parents=True, exist_ok=True)
    frames = episodes = attempts = seq = empty = 0
    while frames < target:
        path = out / f"shard_{seq:06d}/receipt.json"
        if path.exists():
            receipt = read_json(path)
            if (receipt["layout"], receipt["lane"], receipt["sequence"]) != (layout, lane, seq):
                raise ValueError(f"Unexpected shard receipt {path}")
        else:
            # Small first shard establishes a readable dataset early. Near the
            # quota request a single whole episode to limit the overshoot.
            cap = 3200 if layout == "2x10" else 1600
            batch = 1 if seq == 0 else min(4, max(1, (target - frames) // cap))
            receipt = run_window(out, bundle, layout, lane, seq, batch, env)
        frames += receipt["frames"]
        episodes += receipt["episodes"]
        attempts += receipt["attempts"]
        seq += 1
        empty = 0 if receipt["episodes"] else empty + 1
        write_json(
            out / "progress.json",
            dict(
                layout=layout,
                lane=lane,
                frames=frames,
                episodes=episodes,
                attempts=attempts,
                shards=seq,
                target_frames=target,
                hours=frames / FPS / 3600,
            ),
        )
        if empty >= 3:
            raise RuntimeError(f"No successes in three consecutive seed windows in {out}")


def progress(root):
    by_layout = {}
    for layout in LAYOUTS:
        states = [read_json(p) for p in (root / layout).glob("lane_*/progress.json")]
        totals = {key: sum(s[key] for s in states) for key in ("frames", "episodes", "attempts", "shards")}
        by_layout[layout] = dict(totals, target_frames=TARGET, hours=totals["frames"] / FPS / 3600)
    write_json(root / "progress.json", dict(updated_unix=time.time(), layouts=by_layout))
    return by_layout


def main():
    from roboloop.common import process_lock

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--gpus", type=int, choices=(3, 4), default=4)
    args = parser.parse_args()
    root = args.root.resolve()
    bundle = args.bundle.resolve()
    ids = gpu_uuids(args.gpus)
    lanes = len(ids) * PER_GPU
    target = TARGET // (lanes // len(LAYOUTS))
    with process_lock(root / "collection.lock"):
        environments = []
        for index, gpu in enumerate(ids):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, A3_EVAL_GPU_LEASE_UUID=gpu)
            env.pop("MUJOCO_EGL_DEVICE_ID", None)
            device = subprocess.check_output(
                [sys.executable, str(bundle / "select_eval_egl.py"), str(root / f"gpu_{index}.json")],
                env=env,
                text=True,
            ).strip()
            environments.append(dict(env, MUJOCO_EGL_DEVICE_ID=device))
        pool = ThreadPoolExecutor(max_workers=lanes)
        futures = {
            pool.submit(collect_lane, root, bundle, LAYOUTS[lane % len(LAYOUTS)], lane, target, environments[lane // PER_GPU])
            for lane in range(lanes)
        }
        while futures:
            done, futures = wait(futures, timeout=20, return_when=FIRST_COMPLETED)
            progress(root)
            for future in done:
                try:
                    future.result()
                except Exception:
                    import traceback

                    traceback.print_exc()
                    # Other lanes can be days long. Exit now, retaining all published shards.
                    sys.stderr.flush()
                    os._exit(1)
        pool.shutdown()
        totals = progress(root)
        if not all(s["frames"] >= TARGET for s in totals.values()):
            raise RuntimeError("Incomplete layout quota")
        write_json(root / "complete.json", totals)


if __name__ == "__main__":
    main()

"""Publish only verified checkpoint-probe results; never rederive training data."""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text())


def collect(package, cache):
    plan = read(package / "experiment.json")
    protocol_hash = hashlib.sha256((package / "experiment.json").read_bytes()).hexdigest()
    points = []
    for cell in plan["cells"]:
        run = package / "runs" / cell["key"]
        rows = []
        for seed in plan["scene_seeds"]:
            result_path = run / "episodes" / str(seed) / "result.json"
            if not result_path.exists():
                continue
            key = (cell["key"], seed)
            if key not in cache:
                result = read(result_path)
                if not (result["completed"] and result["seed"] == seed and result["cell"] == cell
                        and result["policy_version"] == cell["policy_sha256"]
                        and result["protocol_sha256"] == protocol_hash):
                    raise ValueError(f"Checkpoint result membership/identity mismatch: {key}")
                audit = read(Path(result["capture_path"]) / "initial_observation_audit.json")
                if not audit["matches"] or audit["observed"] != audit["expected"]:
                    raise ValueError(f"Initial observation mismatch: {key}")
                cache[key] = result
            rows.append(cache[key])
        progress = read(run / "progress.json") if (run / "progress.json").exists() else {}
        successes = sum(r["strict_success"] for r in rows)
        raw_count = sum(r["final_placed"] for r in rows)
        capped_count = sum(min(max(r["final_placed"], 0), cell["capacity"]) for r in rows)
        complete = len(rows) == len(plan["scene_seeds"])
        if complete:
            # Result and summary are separate atomic writes. Wait for the latter
            # rather than treating the brief publication gap as a failed run.
            summary = read(run / "summary.json") if (run / "summary.json").exists() else {}
            complete = summary.get("completed_episodes") == len(rows) and summary.get("complete", False)
            if complete and not (summary["strict_successes"] == successes
                                 and summary["raw_final_count"] == raw_count
                                 and summary["capped_final_count"] == capped_count):
                raise ValueError(f"Checkpoint summary mismatch: {cell['key']}")
        points.append(dict(
            key=cell["key"], env_steps=cell["checkpoint_env_steps"], updates=cell["checkpoint_updates"],
            policy_sha256=cell["policy_sha256"], completed=len(rows), planned=len(plan["scene_seeds"]),
            complete=complete, status=progress.get("status", "pending"), error=progress.get("error"),
            current_scene=progress.get("scene_seed"), current_episode_step=progress.get("episode_step"),
            strict_successes=successes, raw_final_count=raw_count, capped_final_count=capped_count,
            completed_capacity=len(rows) * cell["capacity"],
            success_rate=successes / len(rows) if rows else None,
            placement_fraction=capped_count / (len(rows) * cell["capacity"]) if rows else None,
            initial_observations_verified=len(rows),
        ))
    return dict(checked_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                scene_seeds=plan["scene_seeds"], protocol_sha256=protocol_hash, checkpoints=points,
                note="每点3个固定诊断场景，仅完整点进入学习曲线；不同于历史20局终局成绩。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    package = args.package.resolve()
    cache = {}
    while True:
        result = collect(package, cache)
        target = package / "reports/checkpoint_scores.json"
        temporary = target.with_suffix(".tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        temporary.replace(target)
        if not args.watch or all(p["complete"] for p in result["checkpoints"]) or any(
                p["status"] == "failed" for p in result["checkpoints"]):
            return
        time.sleep(15)


if __name__ == "__main__":
    main()

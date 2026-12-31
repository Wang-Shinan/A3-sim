"""Extract recorded learning data without treating noisy rollouts as evaluation."""
from __future__ import annotations

import argparse
import csv
import datetime
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
import yaml


def read(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate_records(root):
    summary = read(root / "summary.json")
    rows = [read(root / "episodes" / str(seed) / "result.json") for seed in range(41000, 41020)]
    assert all(r["completed"] and r["seed"] == seed for r, seed in zip(rows, range(41000, 41020)))
    assert len({r["policy_version"] for r in rows}) == 1
    counts = [r["final_placed"] for r in rows]
    successes = sum(r["strict_success"] for r in rows)
    assert summary.get("completed_episodes", 20) == 20
    assert successes == summary["strict_successes"]
    assert sum(counts) == summary.get("final_placed", summary.get("raw_final_count"))
    return dict(completed=20, strict_successes=successes, success_rate=successes / 20,
                raw_final_count=sum(counts), capped_final_count=sum(min(max(n, 0), 10) for n in counts),
                capacity=200, source_summary=str(root / "summary.json"),
                source_summary_sha256=digest(root / "summary.json")), rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-package", type=Path, required=True)
    parser.add_argument("--before-evaluation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    package = args.training_package.resolve()
    run = package / "runs/ppo-medium-v2-s20261107/ppo/seed20261107"
    config_path = package / "source/rl/configs/jobs/ppo-medium-v2-s20261107.yaml"
    config = yaml.safe_load(config_path.read_text())
    episodes, cumulative_steps = [], 0
    for path in sorted((run / "trajectories/training").glob("*/capture_manifest.json")):
        manifest = read(path)
        metadata_path, transitions_path = path.parent / "metadata.json", path.parent / "transitions.jsonl"
        assert digest(metadata_path) == manifest["metadata_sha256"]
        assert digest(transitions_path) == manifest["transitions_sha256"]
        metadata = read(metadata_path)
        rows = [json.loads(line) for line in transitions_path.read_text().splitlines()]
        assert metadata["split"] == "training" and metadata["reset_options"]["randomization_profile"] == "medium"
        assert len(rows) == manifest["env_steps"] and [r["step"] for r in rows] == list(range(1, len(rows) + 1))
        assert metadata["scene_seed"] == config["scene_seeds"]["training_start"] + len(episodes)
        rewards = np.asarray([r["reward_training"] for r in rows], dtype=float)
        assert np.isfinite(rewards).all()
        last = rows[-1]
        episodes.append(dict(
            episode=len(episodes) + 1, scene_seed=metadata["scene_seed"],
            start_env_step=cumulative_steps, end_env_step=cumulative_steps + len(rows),
            steps=len(rows), completed=bool(manifest["completed"]),
            collector_cut=bool(last["collector_cut"]), outcome=manifest.get("outcome"),
            strict_success=bool(last["strict_success"]), final_placed=int(last["cookies_in_target"]),
            peak_placed=max(int(r["cookies_in_target"]) for r in rows),
            training_reward_sum=float(rewards.sum()),
            discounted_training_return=float(np.dot(config["reward"]["frame_discount"] ** np.arange(len(rows)), rewards)),
            policy_versions=sorted({r["policy_version"] for r in rows}),
            transitions_sha256=manifest["transitions_sha256"],
        ))
        cumulative_steps += len(rows)
    assert cumulative_steps == 20000
    assert episodes[-1]["collector_cut"] and not episodes[-1]["completed"]
    metrics_path = run / "learner_metrics.jsonl"
    metrics = [json.loads(line) for line in metrics_path.read_text().splitlines()]
    snapshots = []
    for path in sorted((run / "policy_snapshots").iterdir(), key=lambda p: int(p.name.split("_")[1])):
        receipt = read(path / "identity.json")
        files = {str(p.relative_to(path)): digest(p) for p in sorted(path.rglob("*"))
                 if p.is_file() and p.name != "identity.json"}
        assert files == receipt["files"]
        assert hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest() == receipt["sha256"]
        policy = read(path / "policy.json")
        actor = torch.load(path / "residual_actor.pt", map_location="cpu", weights_only=True)
        std = actor["log_std"].clamp(-5, 1).exp()
        snapshots.append(dict(
            env_steps=policy["rl_env_steps"], updates=policy["rl_gradient_updates"],
            policy_path=str(path), policy_sha256=receipt["sha256"],
            actor_sha256=files["residual_actor.pt"], exploration_std=std.tolist(),
            std_min=float(std.min()), std_mean=float(std.mean()), std_max=float(std.max()),
        ))
    assert [r["env_steps"] for r in snapshots] == [0, 3200, 6400, 9600, 12800, 16000, 19200, 20000]
    before, old_rows = evaluate_records(args.before_evaluation.resolve())
    after, new_rows = evaluate_records(run / "final")
    pairs = [dict(seed=a["seed"], before_success=a["strict_success"], after_success=b["strict_success"],
                  before_placed=a["final_placed"], after_placed=b["final_placed"])
             for a, b in zip(old_rows, new_rows)]
    result = dict(
        captured_at=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        experiment="ppo_medium_v2_adapt_20261101",
        training_config_sha256=digest(config_path), metrics_sha256=digest(metrics_path),
        training_steps=cumulative_steps, training_episodes=episodes, learning_metrics=metrics,
        checkpoints=snapshots, before_evaluation=before, after_evaluation=after, paired_final_scenes=pairs,
        notes=[
            "训练曲线含探索噪声，各回合场景不同；不等于策略确定性评测成绩。",
            "最后一段为 800 步采集预算切断，数量和奖励是部分轨迹记录，不算完整失败回合。",
            "训练奖励不等于原生严格成功或入盒分数；actor loss 的优势分布随更新变化，不能当作任务成绩。",
            "20局训练前后结果来自两次历史评测；此前发现初始RGB重复性问题，不能单凭这两个点确定学习退化机制。",
            "中间检查点的固定场景诊断尚待评测，不插值或用训练成绩代替。",
        ],
    )
    args.output.mkdir(parents=True, exist_ok=True)
    target = args.output / "learning_trace.json"
    target.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    columns = ["episode", "scene_seed", "start_env_step", "end_env_step", "steps", "completed",
               "collector_cut", "strict_success", "final_placed", "peak_placed",
               "training_reward_sum", "discounted_training_return"]
    with (args.output / "training_episodes.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(episodes)
    print(json.dumps(dict(before=before, after=after, episodes=episodes, checkpoints=snapshots), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

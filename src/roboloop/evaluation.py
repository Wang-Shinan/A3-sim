from __future__ import annotations

import math
import os
import time
import traceback
from pathlib import Path

from .common import load_yaml, process_lock, read_json, use_vendor, write_json


def summarize(results):
    if not results or any(not x.get("completed") for x in results):
        raise ValueError("Only completed episodes can be summarized")
    n = len(results)
    k = sum(bool(x["strict_success"]) for x in results)
    z = 1.959963984540054
    p = k / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    count = sum(x["final_placed"] for x in results)
    return dict(
        completed_episodes=n,
        strict_successes=k,
        strict_success_rate=p,
        wilson95=[max(0, center - half), min(1, center + half)],
        final_placed=count,
        required=10 * n,
        final_placement_fraction=count / (10 * n),
    )


class Progress:
    def __init__(self, path, seed):
        self.path, self.seed, self.steps = Path(path), seed, 0

    def add_frame(self, observation, action, info, **kwargs):
        self.steps += 1
        if self.steps == 1 or self.steps % 100 == 0:
            write_json(
                self.path / "progress.json",
                dict(
                    seed=self.seed, steps=self.steps, placed=int(info["cookies_in_target"]), time=time.time()
                ),
            )

    def finish(self, env):
        pass

    def close(self):
        pass


class HoldPolicy:
    name = "hold_infrastructure_only"
    action_mode = "joint_position"

    def bind_env(self, env):
        self.action = env.current_joint_action.copy()

    def reset(self, context=None):
        pass

    def act(self, observation, task=None):
        return self.action.copy()


def run(checkpoint, output, config, seeds=None, max_steps=None, record=False, hold=False):
    os.environ.setdefault("MUJOCO_GL", "glfw" if os.name == "nt" else "egl")
    if os.environ["MUJOCO_GL"] in ("egl", "osmesa"):
        os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    use_vendor()
    from a3_dual_arm_sim.workflows.benchmark import make_cookie_benchmark

    cfg = load_yaml(config)
    scene_seeds = seeds if seeds is not None else cfg["seeds"]
    if len(scene_seeds) != len(set(scene_seeds)) or not scene_seeds:
        raise ValueError("Scene seeds must be unique and nonempty")
    budget = max_steps or cfg["max_steps"]
    if budget <= 0 or cfg["control_hz"] != 20 or cfg["success_hold_steps"] != 20:
        raise ValueError("Positive step budget and the frozen 20Hz/20-stable-step contract required")
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with process_lock(output / "evaluation.lock"):
        if hold:
            policy, receipt = HoldPolicy(), None
        else:
            from .policy import RekiA3Policy

            policy = RekiA3Policy(checkpoint, compile=cfg.get("compile", False))
            receipt = policy.receipt
        protocol = dict(
            config=cfg,
            seeds=scene_seeds,
            max_steps=budget,
            checkpoint=receipt,
            source_checkpoint=str(Path(checkpoint).resolve()) if checkpoint else None,
            action_contract="left 8D absolute joint + captured right 8D hold",
            record=record,
            infrastructure_only=hold,
            policy=policy.name,
        )
        if (output / "protocol.json").exists() and read_json(output / "protocol.json") != protocol:
            raise ValueError("Existing output has a different protocol/checkpoint; select a new output")
        write_json(output / "protocol.json", protocol)
        for seed in scene_seeds:
            dest = output / "episodes" / str(seed)
            dest.mkdir(parents=True, exist_ok=True)
            if (dest / "result.json").exists():
                continue
            benchmark = make_cookie_benchmark(
                task=cfg["task"],
                profile=cfg["profile"],
                source_column=str(cfg["source_column"]),
                strict_policy_completion=True,
                success_hold_steps=cfg["success_hold_steps"],
                max_steps=budget,
            )
            env = benchmark.create_env(render_cameras=True)
            if record:
                from .recording import Recorder

                observer = Recorder(dest, seed, budget, label=policy.name)
            else:
                observer = Progress(dest, seed)
            try:
                score = benchmark.run_episode(policy, seed, env=env, diagnostic=observer)
                observer.close()
                if record:
                    observer.verify()
                result = dict(
                    seed=seed,
                    checkpoint=receipt,
                    completed=True,
                    score=score.to_dict(),
                    strict_success=bool(score.success),
                    final_placed=int(score.cookies_in_target),
                    steps=int(score.steps),
                    infrastructure_only=hold,
                    time=time.time(),
                )
                write_json(dest / "result.json", result)
                print(
                    f"seed={seed} success={score.success} final_placed={score.cookies_in_target}/10",
                    flush=True,
                )
            except BaseException:
                write_json(
                    dest / "error.json", dict(seed=seed, completed=False, traceback=traceback.format_exc())
                )
                raise
            finally:
                observer.close()
                env.close()
        results = [read_json(output / "episodes" / str(seed) / "result.json") for seed in scene_seeds]
        summary = dict(
            **summarize(results),
            infrastructure_only=hold,
            checkpoint=receipt,
            independent_speed_benchmark=False,
        )
        write_json(output / "summary.json", summary)
        return summary

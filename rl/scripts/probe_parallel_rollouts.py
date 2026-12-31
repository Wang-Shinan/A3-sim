#!/usr/bin/env python3
"""Fixed-policy sampling probe, not an RL trainer or a final policy evaluation.

Run the same two development seeds serially and on two GPUs. Preserve the
native policy, rewards, termination, observations, and 20-action cadence.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "rl/src"))


def worker(args):
    import torch

    from roboloop import evaluation
    from roboloop.common import use_vendor, write_json

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    use_vendor()
    from a3_dual_arm_sim.sim.env import A3DualArmEnv
    from a3_dual_arm_sim.tasks.cookie_transfer import A3CookieTransferEnv

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    last = {}
    render_identity = {}
    render_seconds = 0.0
    original_render = A3DualArmEnv._render_camera
    original_step = A3CookieTransferEnv.step
    original_progress = evaluation.Progress

    def timed_render(self, *pos, **kw):
        nonlocal render_seconds
        started = time.perf_counter()
        try:
            image = original_render(self, *pos, **kw)
            if not render_identity:
                from OpenGL import GL

                for name, enum in (
                    ("vendor", GL.GL_VENDOR),
                    ("renderer", GL.GL_RENDERER),
                    ("version", GL.GL_VERSION),
                ):
                    render_identity[name] = GL.glGetString(enum).decode()
            return image
        finally:
            render_seconds += time.perf_counter() - started

    def timed_step(self, action):
        nonlocal render_seconds
        render_seconds = 0.0
        started = time.perf_counter()
        observation, reward, terminated, truncated, info = original_step(self, action)
        last.clear()
        last.update(
            reward=float(reward),
            terminated=bool(terminated),
            truncated=bool(truncated),
            env_step_seconds=time.perf_counter() - started,
            render_seconds=render_seconds,
            env_success=bool(info["success"]),
            final_placed=int(info["cookies_in_target"]),
            success_hold_count=int(info["success_hold_count"]),
            safety_reason=info.get("safety_reason"),
        )
        return observation, reward, terminated, truncated, info

    class ProbeProgress(original_progress):
        def __init__(self, path, seed):
            super().__init__(path, seed)
            self.stream = (Path(path) / "transitions.jsonl").open("x")

        def add_frame(self, observation, action, info, **kwargs):
            super().add_frame(observation, action, info, **kwargs)
            # Record the actual env.step reward, not a proxy computed from score.
            self.stream.write(
                json.dumps(
                    dict(
                        **last,
                        seed=self.seed,
                        step=self.steps,
                        policy_seconds=float(kwargs["policy_seconds"]),
                        action_chunk_start=(self.steps - 1) % 20 == 0,
                    )
                )
                + "\n"
            )
            if self.steps % 20 == 0:
                self.stream.flush()

        def close(self):
            self.stream.close()

    A3DualArmEnv._render_camera = timed_render
    A3CookieTransferEnv.step = timed_step
    evaluation.Progress = ProbeProgress
    started = time.time()
    completed = False
    try:
        evaluation.run(
            args.checkpoint,
            output,
            ROOT / "configs/eval/development.yaml",
            seeds=[args.seed],
            max_steps=600,
        )
        completed = True
    finally:
        A3DualArmEnv._render_camera = original_render
        A3CookieTransferEnv.step = original_step
        evaluation.Progress = original_progress
        write_json(
            output / "worker.json",
            dict(
                started_at=started,
                finished_at=time.time(),
                completed=completed,
                seed=args.seed,
                cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
                torch_threads=torch.get_num_threads(),
                torch_interop_threads=torch.get_num_interop_threads(),
                render_identity=render_identity,
                weights_updated=False,
            ),
        )


def coordinator(args):
    from roboloop.common import load_yaml, read_json, write_json

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = Path(args.checkpoint).resolve()
    write_json(
        output / "probe_protocol.json",
        dict(
            purpose="Sampling throughput and reward observability; no RL updates",
            checkpoint=str(checkpoint),
            checkpoint_receipt=read_json(checkpoint / "verified.json"),
            source_config=load_yaml(ROOT / "configs/eval/development.yaml"),
            seeds=[37010, 37011],
            max_steps_per_episode=600,
            modes=["serial", "parallel_2"],
            gpu_assignment={"37010": 0, "37011": 1},
            cpu_threads_per_worker=1,
            compile=False,
            record_video=False,
            formal_evaluation=False,
            timing="env_step includes rendering; process wall includes model loading",
            egl_vendor_library_filenames=os.environ.get("__EGL_VENDOR_LIBRARY_FILENAMES"),
            ld_library_path=os.environ.get("LD_LIBRARY_PATH"),
        ),
    )
    for mode in ("serial", "parallel_2"):
        stage = output / mode
        stage.mkdir()
        processes = []
        started = time.time()
        clock = time.perf_counter()
        try:
            for gpu, seed in enumerate((37010, 37011)):
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES=str(gpu),
                    MUJOCO_EGL_DEVICE_ID=str(gpu),
                    MUJOCO_GL="egl",
                    PYOPENGL_PLATFORM="egl",
                    OMP_NUM_THREADS="1",
                    MKL_NUM_THREADS="1",
                    OPENBLAS_NUM_THREADS="1",
                    NUMEXPR_NUM_THREADS="1",
                    PYTHONUNBUFFERED="1",
                    TOKENIZERS_PARALLELISM="false",
                )
                with (stage / f"{seed}.log").open("x") as stream:
                    process = subprocess.Popen(
                        [
                            sys.executable,
                            str(Path(__file__).resolve()),
                            "--worker",
                            "--seed",
                            str(seed),
                            "--checkpoint",
                            str(checkpoint),
                            "--output",
                            str(stage / str(seed)),
                        ],
                        cwd=ROOT,
                        env=env,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                processes.append(process)
                if mode == "serial" and process.wait() != 0:
                    raise RuntimeError(f"Serial worker seed={seed} failed; see its log")
            codes = [process.wait() for process in processes]
            if any(codes):
                raise RuntimeError(f"{mode} workers failed: {codes}; see worker logs")
        finally:
            # Only stop children owned by this coordinator, never other GPU jobs.
            for process in processes:
                if process.poll() is None:
                    process.terminate()
            for process in processes:
                try:
                    process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
            write_json(
                stage / "execution.json",
                dict(
                    started_at=started,
                    finished_at=time.time(),
                    elapsed_seconds=time.perf_counter() - clock,
                    exit_codes=[process.returncode for process in processes],
                ),
            )
        print(f"{mode} complete", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--seed", type=int, choices=[37010, 37011])
    args = parser.parse_args()
    if args.worker:
        if args.seed is None:
            parser.error("--worker requires --seed")
        worker(args)
    else:
        coordinator(args)

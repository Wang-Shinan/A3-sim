"""Reki-2B A3 policy adapter for the a3_dual_arm_sim course-v1 benchmark.

The A3 controller is a 16-D absolute joint-position action (7 left joints + gripper,
then the same for the right arm).  The fine-tuned Reki checkpoint predicts the left
arm only (8-D), so the right arm is held at its episode-start pose, matching the
protocol used for the earlier A3 simulation runs.
"""

from __future__ import annotations

import ctypes
import os
import uuid
from collections import deque
from pathlib import Path

import numpy as np
import torch

# Benchmark observation key -> Reki camera key (the A3 dataset camera names).
CAMERA_MAP = {
    "observation.images.front": "camera_top",
    "observation.images.left_wrist": "camera_wrist_left",
    "observation.images.right_wrist": "camera_wrist_right",
}


def select_egl_device() -> dict:
    """Bind MuJoCo EGL to the GPU named by CUDA_VISIBLE_DEVICES."""
    from mujoco.egl import egl_ext as egl

    wanted = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not wanted.startswith("GPU-") or "," in wanted:
        raise ValueError("Set CUDA_VISIBLE_DEVICES to one NVIDIA GPU UUID before running MuJoCo EGL")
    library = ctypes.CDLL("libEGL.so.1")
    library.eglGetProcAddress.restype = ctypes.c_void_p
    library.eglGetProcAddress.argtypes = [ctypes.c_char_p]
    query = ctypes.CFUNCTYPE(
        ctypes.c_uint,
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_int),
    )(library.eglGetProcAddress(b"eglQueryDeviceBinaryEXT"))
    for index, device in enumerate(egl.eglQueryDevicesEXT()):
        buffer = (ctypes.c_ubyte * 16)()
        length = ctypes.c_int()
        if query(device, 0x335C, 16, buffer, ctypes.byref(length)):
            actual = "GPU-" + str(uuid.UUID(bytes=bytes(buffer)))
            if actual == wanted:
                os.environ["MUJOCO_EGL_DEVICE_ID"] = str(index)
                return {"cuda_uuid": wanted, "egl_index": index}
    raise RuntimeError(f"No EGL device matched the selected CUDA device {wanted}")


def load_course_policy(checkpoint: str | Path, device: str = "cuda",
                       use_ema: bool = True, compile: bool = False):
    from a3_training_data import register_a3
    from reki.inference.policy import RekiPolicy

    register_a3()
    return RekiPolicy.from_pretrained(checkpoint, device=device, use_ema=use_ema, compile=compile)


class RekiCoursePolicy:
    """stateful Reki policy behind the BenchmarkPolicy protocol."""

    action_mode = "joint_position"
    requires_cameras = True

    def __init__(self, checkpoint: str | Path, device: str = "cuda",
                 use_ema: bool = True, compile: bool = False):
        self.checkpoint = str(checkpoint)
        self.device = device
        self.use_ema = use_ema
        self.policy = load_course_policy(
            self.checkpoint, device=device, use_ema=use_ema, compile=compile
        )
        self.name = f"reki-2b-a3-{Path(self.checkpoint).name}"
        self.queue: deque[np.ndarray] = deque()
        self.right_hold: np.ndarray | None = None
        self.seed = 0
        self.calls = 0
        self.steps = 0
        self.prediction_steps: list[int] = []

    def bind_env(self, env) -> None:
        action = np.asarray(env.current_joint_action, dtype=np.float64)
        assert action.shape == (16,) and np.isfinite(action).all(), action.shape
        self.right_hold = action[8:].copy()

    def reset(self, context=None) -> None:
        self.queue.clear()
        self.policy.reset()
        self.seed = int(getattr(context, "seed", 0) or 0)
        self.calls = 0
        self.steps = 0
        self.prediction_steps = []

    def _predict(self, images, state, task):
        # Per-episode deterministic flow noise, same scheme as the earlier A3 runs.
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(13000 + self.seed * 100 + self.calls)
            chunk = self.policy.predict(images=images, state=state, task=task)
        assert chunk.shape == (self.policy.n_action_steps, 8), chunk.shape
        assert np.isfinite(chunk).all()
        self.calls += 1
        return chunk

    def act(self, observation, task: str) -> np.ndarray:
        assert self.right_hold is not None, "bind_env must run before act"
        if not self.queue:
            images = {
                target: np.ascontiguousarray(np.asarray(observation[source]))
                for source, target in CAMERA_MAP.items()
            }
            state = np.asarray(observation["observation.state"][:8], dtype=np.float32)
            self.queue.extend(self._predict(images, state, task))
            self.prediction_steps.append(self.steps)
        self.steps += 1
        return np.r_[self.queue.popleft(), self.right_hold].astype(np.float64)

    def close(self) -> None:
        self.queue.clear()


def make_policy() -> RekiCoursePolicy:
    """Factory used by ``--policy reki_course_policy:make_policy``."""
    egl = select_egl_device()
    print(f"REKI_EGL {egl}", flush=True)
    checkpoint = os.environ["REKI_CHECKPOINT"]
    print(
        "REKI_CHECKPOINT",
        checkpoint,
        "use_ema=",
        os.environ.get("REKI_USE_EMA", "1") == "1",
        "compile=",
        os.environ.get("REKI_COMPILE", "0") == "1",
        flush=True,
    )
    return RekiCoursePolicy(
        checkpoint,
        device=os.environ.get("REKI_DEVICE", "cuda"),
        use_ema=os.environ.get("REKI_USE_EMA", "1") == "1",
        compile=os.environ.get("REKI_COMPILE", "0") == "1",
    )

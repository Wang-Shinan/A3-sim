from __future__ import annotations

from collections import deque

import numpy as np

from .common import use_vendor


class RekiA3Policy:
    name = "reki_a3"
    action_mode = "joint_position"

    def __init__(self, checkpoint=None, device="cuda", compile=False, *, predictor=None):
        self.native = predictor is None
        if predictor is None:
            import torch

            if not device.startswith("cuda") or not torch.cuda.is_available():
                raise RuntimeError(
                    "Native REKI requires an NVIDIA CUDA GPU; CPU supports data/simulator checks only"
                )
            use_vendor()
            from .artifacts import runtime_checkpoint
            from .data import register_a3

            register_a3()
            from reki import RekiPolicy

            runtime, self.receipt = runtime_checkpoint(checkpoint)
            predictor = RekiPolicy.from_pretrained(runtime, device=device, use_ema=False, compile=compile)
            if predictor.spec.prompt_fps != 20 or predictor.n_action_steps != 20:
                raise ValueError("A3 cadence must be 20 actions at 20Hz")
        self.model = predictor
        self.queue = deque()
        self.right_hold = None

    def bind_env(self, env):
        action = np.asarray(env.current_joint_action, dtype=np.float64)
        if action.shape != (16,) or not np.isfinite(action).all():
            raise ValueError("Reset must supply finite 16D absolute joint targets")
        self.right_hold = action[8:].copy()

    def reset(self, context=None):
        self.queue.clear()
        self.model.reset()
        if context is not None:
            import torch

            torch.manual_seed(context.seed)
            np.random.seed(context.seed)

    def _predict_chunk(self, images, state, task):
        if self.native:
            import torch

            with torch.inference_mode():
                return self.model.predict(images=images, state=state, task=task)
        return self.model.predict(images=images, state=state, task=task)

    def act(self, observation, task="transfer 10 cookies into target box"):
        if self.right_hold is None:
            raise RuntimeError("bind_env must capture the real right-arm reset targets")
        if not self.queue:
            state = np.asarray(observation["observation.state"], dtype=np.float32)
            if state.shape not in ((8,), (16,)) or not np.isfinite(state).all():
                raise ValueError("Invalid A3 joint state")
            images = {
                dst: np.asarray(observation[f"observation.images.{src}"])
                for src, dst in zip(
                    ("front", "left_wrist", "right_wrist"),
                    ("camera_top", "camera_wrist_left", "camera_wrist_right"),
                    strict=True,
                )
            }
            chunk = np.asarray(self._predict_chunk(images, state[:8].copy(), task))
            if chunk.shape != (20, 8) or not np.isfinite(chunk).all():
                raise ValueError("REKI must return finite 20x8 A3 actions; do not slice other robot actions")
            self.queue.extend(chunk)
        return np.r_[self.queue.popleft(), self.right_hold].astype(np.float64)

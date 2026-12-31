"""Lossless, synchronous RL episode capture. No frame dropping or video quantization."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np

from roboloop.common import sha256, write_json

CAMERAS = ("front", "left_wrist", "right_wrist")


def _json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"Unsupported trajectory field type: {type(value).__name__}")


class EpisodeCapture:
    """One folder per immutable episode attempt, including unsuccessful attempts.

    begin(obs_0), append(row_t, obs_{t+1}), ..., finish(completed=..., outcome=...).
    A full episode has T transitions and T+1 RGB/state observations. For dataset
    consumers, transition row i uses observation frame i and next frame i+1.
    Every reset starts a NEW capture object and a NEW episode/attempt identifier.
    """

    def __init__(self, root, metadata, frames_per_archive=50):
        if frames_per_archive != 50:
            raise ValueError("The registered capture format uses 50 frames per archive")
        required = {
            "run_id", "algorithm", "split", "scene_seed", "policy_version",
            "base_weight_sha256", "protocol_sha256", "task_instruction",
            "reset_options", "randomization",
        }
        if not required <= metadata.keys():
            raise ValueError(f"Missing capture metadata: {sorted(required - metadata.keys())}")
        if metadata["split"] not in ("smoke", "training", "development", "final", "frozen_control"):
            raise ValueError("Unknown dataset split")
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=False)
        self.metadata = dict(metadata, training_eligible=metadata["split"] == "training")
        write_json(self.root / "metadata.json", self.metadata)
        self.stream = (self.root / "transitions.jsonl").open("x", encoding="utf-8")
        self.frames = []
        self.frame_start = 0
        self.frame_count = 0
        self.steps = 0
        self.previous_state = None
        self.closed = False
        self.archives = []

    def _observation(self, observation):
        images = [np.asarray(observation[f"observation.images.{name}"]) for name in CAMERAS]
        if any(x.shape != (256, 256, 3) or x.dtype != np.uint8 for x in images):
            raise ValueError("Capture requires exact uint8 RGB 256x256 camera inputs")
        state = np.asarray(observation["observation.state"])
        if state.shape != (16,) or not np.isfinite(state).all():
            raise ValueError("Capture requires the simulator's finite full 16D state")
        self.frames.append(np.stack(images).copy())
        self.frame_count += 1
        if len(self.frames) == 50:
            self._flush_frames()
        return state.copy()

    def _flush_frames(self):
        if not self.frames:
            return
        name = f"frames_{self.frame_start:06d}.npz"
        path = self.root / name
        tmp = self.root / (name + ".tmp")
        with tmp.open("xb") as stream:
            np.savez_compressed(
                stream,
                rgb=np.stack(self.frames),
                frame_index=np.arange(self.frame_start, self.frame_count, dtype=np.int64),
            )
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
        self.archives.append(
            dict(file=name, start=self.frame_start, count=len(self.frames), sha256=sha256(path))
        )
        self.frames.clear()
        self.frame_start = self.frame_count

    def begin(self, observation):
        if self.frame_count or self.closed:
            raise ValueError("Capture already started or closed")
        self.previous_state = self._observation(observation)

    def append(self, row, next_observation):
        if self.previous_state is None or self.closed:
            raise ValueError("Call begin before appending to an open capture")
        required = {
            "decision_index", "policy_version", "base_action_left", "residual_action_left",
            "requested_action", "applied_action", "reward_native", "reward_training",
            "terminated", "truncated", "task_terminal", "collector_cut", "strict_success",
            "cookies_in_target", "cookies_in_source", "success_hold_count",
            "safety_reason", "time",
        }
        if not required <= row.keys():
            raise ValueError(f"Missing transition fields: {sorted(required - row.keys())}")
        for key, size in (
            ("base_action_left", 8), ("residual_action_left", 8),
            ("requested_action", 16), ("applied_action", 16),
        ):
            value = np.asarray(row[key])
            if value.shape != (size,) or not np.isfinite(value).all():
                raise ValueError(f"Invalid action field {key}")
        # Validate JSON/finite numerical values before accepting the next frame.
        json.dumps(row, default=_json_value, allow_nan=False)
        next_state = self._observation(next_observation)
        record = dict(
            row,
            step=self.steps + 1,
            observation_frame=self.steps,
            next_observation_frame=self.steps + 1,
            observation_state=self.previous_state,
            next_observation_state=next_state,
        )
        self.stream.write(json.dumps(record, default=_json_value, allow_nan=False) + "\n")
        self.steps += 1
        self.previous_state = next_state
        if self.steps % 20 == 0:
            self.stream.flush()

    def finish(self, *, completed, outcome):
        if self.closed:
            raise ValueError("An episode capture cannot be finalized twice")
        if self.frame_count != self.steps + 1:
            raise ValueError("A begun episode must contain exactly T+1 observation frames")
        self._flush_frames()
        self.stream.flush()
        os.fsync(self.stream.fileno())
        self.stream.close()
        self.closed = True
        manifest = dict(
            schema_version=1,
            completed=bool(completed),
            outcome=outcome,
            training_eligible=self.metadata["training_eligible"],
            env_steps=self.steps,
            observation_frames=self.frame_count,
            cameras=list(CAMERAS),
            image_format="lossless_npz_uint8_rgb",
            rgb_array_layout="frame,camera,height,width,channel",
            archives=self.archives,
            transitions_sha256=sha256(self.root / "transitions.jsonl"),
            metadata_sha256=sha256(self.root / "metadata.json"),
        )
        write_json(self.root / "capture_manifest.json", manifest)
        return manifest

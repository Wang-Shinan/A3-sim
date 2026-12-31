from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

from .common import sha256, write_json


class Recorder:
    """Independent rendering observer. Diagnostics never enter policy observations."""

    def __init__(self, folder, seed, max_steps=1600, label="REKI / A3", fps=20):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.seed, self.max_steps, self.label, self.fps = seed, max_steps, label, fps
        self.frames = 0
        self.renderer = self.camera = self.encoder = None
        self.trace = (self.folder / "trace.jsonl").open("w")
        self.log = (self.folder / "ffmpeg.log").open("w")
        self.last_frame = None
        self.closed = False

    def add_frame(self, observation, action, info, *, env=None, policy_seconds=None, **kwargs):
        import cv2
        import mujoco
        import numpy as np

        if self.renderer is None:
            env.model.vis.global_.offwidth = max(env.model.vis.global_.offwidth, 960)
            env.model.vis.global_.offheight = max(env.model.vis.global_.offheight, 640)
            self.renderer = mujoco.Renderer(env.model, height=640, width=960)
            self.camera = mujoco.MjvCamera()
            env._configure_viewer_camera(self.camera)
            self.camera.distance *= 1.05
            executable = shutil.which("ffmpeg")
            if executable is None:
                raise RuntimeError("ffmpeg is required for H264 recording; run scripts/bootstrap.sh")
            self.encoder = subprocess.Popen(
                [
                    executable,
                    "-v",
                    "error",
                    "-y",
                    "-f",
                    "rawvideo",
                    "-pix_fmt",
                    "rgb24",
                    "-s",
                    "1280x720",
                    "-r",
                    str(self.fps),
                    "-i",
                    "pipe:0",
                    "-an",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "20",
                    "-threads",
                    "2",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(self.folder / "replay.mp4"),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=self.log,
            )
        self.frames += 1
        self.renderer.update_scene(env.data, camera=self.camera)
        frame = np.full((720, 1280, 3), (16, 20, 29), dtype=np.uint8)
        frame[80:720, :960] = self.renderer.render()
        for i, camera in enumerate(("front", "left_wrist", "right_wrist")):
            y = 80 + i * 213
            frame[y + 22 : y + 212, 1025:1215] = cv2.resize(
                observation[f"observation.images.{camera}"], (190, 190)
            )
            cv2.putText(
                frame,
                camera + " (policy input)",
                (978, y + 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (210, 215, 225),
                1,
                cv2.LINE_AA,
            )
        cv2.putText(
            frame, self.label, (14, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (245, 245, 245), 2, cv2.LINE_AA
        )
        status = (
            f"seed {self.seed} | step {self.frames}/{self.max_steps} | sim {self.frames / self.fps:.2f}s"
            f" | in box {info.get('cookies_in_target', 0)}/10 | hold {info.get('success_hold_count', 0)}/20"
        )
        cv2.putText(frame, status, (14, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (125, 225, 170), 1, cv2.LINE_AA)
        cv2.putText(
            frame,
            "Full episode. Small cameras: pre-action RGB. Truth is used only for diagnostics.",
            (14, 72),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.43,
            (190, 195, 205),
            1,
            cv2.LINE_AA,
        )
        self.last_frame = frame
        if self.frames in (1, max(1, self.max_steps // 2)):
            cv2.imwrite(
                str(self.folder / f"frame_{self.frames:04}.png"), cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            )
        self.encoder.stdin.write(frame.tobytes())
        self.trace.write(
            __import__("json").dumps(
                dict(
                    step=self.frames,
                    placed=info.get("cookies_in_target"),
                    action=np.asarray(action).tolist(),
                    applied_action=np.asarray(info["applied_action"]).tolist(),
                    policy_call_seconds=policy_seconds,
                )
            )
            + "\n"
        )

    def finish(self, env):
        pass

    def close(self):
        if self.closed:
            return
        self.closed = True
        import cv2

        self.trace.close()
        if self.last_frame is not None:
            cv2.imwrite(str(self.folder / "frame_last.png"), cv2.cvtColor(self.last_frame, cv2.COLOR_RGB2BGR))
        if self.encoder:
            self.encoder.stdin.close()
            if self.encoder.wait(timeout=120):
                raise RuntimeError("Video encoding failed; see ffmpeg.log")
        self.log.close()
        if self.renderer:
            self.renderer.close()

    def verify(self):
        import json

        video = self.folder / "replay.mp4"
        probe = json.loads(
            subprocess.check_output(
                [
                    "ffprobe",
                    "-v",
                    "error",
                    "-count_frames",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=codec_name,width,height,r_frame_rate,nb_read_frames,duration",
                    "-of",
                    "json",
                    str(video),
                ],
                text=True,
            )
        )
        stream = probe["streams"][0]
        if (stream["width"], stream["height"], int(stream["nb_read_frames"])) != (1280, 720, self.frames):
            raise ValueError("Video frame/size mismatch")
        if abs(float(stream["duration"]) - self.frames / self.fps) > 0.1:
            raise ValueError("Video duration mismatch")
        subprocess.run(
            ["ffmpeg", "-v", "error", "-xerror", "-i", str(video), "-f", "null", "-"],
            check=True,
            capture_output=True,
            timeout=180,
        )
        write_json(
            self.folder / "video_verified.json",
            dict(probe=probe, frames=self.frames, sha256=sha256(video), full_decode=True, time=time.time()),
        )

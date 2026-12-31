#!/usr/bin/env python3
"""Export lossless RGB captures to H.264 gallery clips; mechanical rendering only."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

REPORTS = Path("/workspace/roboloop/storage/rl/ppo_medium_learning_trace_20261102/reports")
VIDEOS = REPORTS / "videos"
SELECTION = VIDEOS / "selection.json"
FPS = 20


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 24), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frames_from_manifest(capture):
    manifest = json.loads((capture / "capture_manifest.json").read_text())
    archives = manifest["archives"]
    expected_start = 0
    total = 0
    for entry in sorted(archives, key=lambda e: e["start"]):
        if entry["start"] != expected_start:
            raise ValueError(f"Archive order gap at {entry['file']} in {capture}")
        if sha256(capture / entry["file"]) != entry["sha256"]:
            raise ValueError(f"Archive hash mismatch: {capture / entry['file']}")
        total += entry["count"]
        expected_start += entry["count"]
        yield entry
    if total != expected_start:
        raise ValueError("Internal archive count mismatch")


def iter_frames(capture, expected_frames):
    seen = 0
    for entry in frames_from_manifest(capture):
        with np.load(capture / entry["file"]) as bundle:
            rgb, indices = bundle["rgb"], bundle["frame_index"]
        if len(rgb) != entry["count"] or len(indices) != entry["count"]:
            raise ValueError(f"Archive count mismatch: {entry['file']}")
        if not np.array_equal(indices, np.arange(seen, seen + entry["count"])):
            raise ValueError(f"Non-contiguous frame indices: {entry['file']}")
        for frame in rgb:
            yield np.concatenate([frame[0], frame[1], frame[2]], axis=1)
        seen += entry["count"]
    if seen != expected_frames:
        raise ValueError(f"Expected {expected_frames} frames, got {seen} in {capture}")


def probe(path):
    out = json.loads(subprocess.run(
        ["ffprobe", "-v", "quiet", "-print_format", "json", "-show_format", "-show_streams", str(path)],
        check=True, capture_output=True, text=True).stdout)
    stream = next(s for s in out["streams"] if s["codec_type"] == "video")
    return dict(width=stream["width"], height=stream["height"], fps=stream["r_frame_rate"],
                frames=int(stream["nb_frames"]), duration=float(out["format"]["duration"]))


def valid_export(path, expected_frames):
    if not path.exists():
        return False
    try:
        info = probe(path)
    except Exception:
        return False
    return (info["width"] == 768 and info["height"] == 256 and info["fps"] == "20/1"
            and info["frames"] == expected_frames
            and abs(info["duration"] - expected_frames / FPS) <= 1 / FPS)


def export_clip(clip):
    out_path = VIDEOS / clip["video"]
    receipt_path = VIDEOS / (clip["id"] + ".render.json")
    if valid_export(out_path, clip["expected_frames"]) and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text())
        if (receipt["capture_manifest_sha256"] == clip["capture_manifest_sha256"]
                and receipt["video_sha256"] == sha256(out_path)
                and (VIDEOS / clip["poster"]).is_file()):
            return clip["id"], "cached", None
    capture = Path(clip["capture_path"])
    if sha256(capture / "capture_manifest.json") != clip["capture_manifest_sha256"]:
        return clip["id"], "failed", "capture manifest sha256 differs from selection"
    descriptor, temporary = tempfile.mkstemp(dir=VIDEOS, suffix=".mp4")
    os.close(descriptor)
    tmp = Path(temporary)
    tmp.unlink()
    poster_tmp = tmp.with_suffix(".jpg")
    frame_count = 0
    poster_frame = None
    poster_index = min(100, clip["expected_frames"] - 1)
    process = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pixel_format", "rgb24",
         "-video_size", "768x256", "-framerate", "20", "-i", "pipe:0", "-an",
         "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
         "-threads", "2", "-movflags", "+faststart", str(tmp)],
        stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    try:
        for frame in iter_frames(capture, clip["expected_frames"]):
            if frame_count == poster_index:
                poster_frame = frame.copy()
            process.stdin.write(frame.tobytes())
            frame_count += 1
        process.stdin.close()
        stderr = process.stderr.read()
        if process.wait() != 0 or frame_count != clip["expected_frames"]:
            raise RuntimeError(f"ffmpeg failed ({process.returncode}), frames={frame_count}: {stderr.decode()[:400]}")
        if not valid_export(tmp, clip["expected_frames"]):
            raise RuntimeError("Encoded output failed ffprobe verification")
        poster = subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pixel_format", "rgb24",
             "-video_size", "768x256", "-i", "pipe:0", "-frames:v", "1", "-q:v", "3", str(poster_tmp)],
            input=poster_frame.tobytes(), capture_output=True)
        if poster.returncode != 0:
            raise RuntimeError(f"poster encode failed: {poster.stderr.decode()[:300]}")
        info = probe(tmp)
        receipt = dict(
            clip_id=clip["id"], video=clip["video"], poster=clip["poster"],
            capture_path=str(capture),
            capture_manifest_sha256=clip["capture_manifest_sha256"],
            video_sha256=sha256(tmp), frames=info["frames"], fps=info["fps"],
            duration_seconds=info["duration"], expected_frames=clip["expected_frames"])
        (VIDEOS / (clip["id"] + ".render.json")).write_text(json.dumps(receipt, indent=1) + "\n")
        os.replace(tmp, out_path)
        os.replace(poster_tmp, VIDEOS / clip["poster"])
        return clip["id"], "exported", receipt
    except BaseException as exc:
        tmp.unlink(missing_ok=True)
        poster_tmp.unlink(missing_ok=True)
        try:
            process.kill()
        except Exception:
            pass
        return clip["id"], "failed", str(exc)


def main():
    selection = json.loads(SELECTION.read_text())
    results, failures = {}, []
    with ThreadPoolExecutor(max_workers=2) as pool:
        for clip_id, status, detail in pool.map(export_clip, selection["clips"]):
            results[clip_id] = status
            print(f"{status:9s} {clip_id} {detail or ''}", flush=True)
            if status == "failed":
                failures.append((clip_id, detail))
    ready = {}
    for clip in selection["clips"]:
        receipt_path = VIDEOS / (clip["id"] + ".render.json")
        if valid_export(VIDEOS / clip["video"], clip["expected_frames"]) and receipt_path.exists():
            ready[clip["id"]] = json.loads(receipt_path.read_text())
    (VIDEOS / "exports.json").write_text(json.dumps(
        dict(title=selection["title"], clips_ready=len(ready),
             videos={k: v for k, v in ready.items()}), indent=1, ensure_ascii=False) + "\n")
    print(f"ready={len(ready)}/{len(selection['clips'])}")
    if failures:
        print("FAILED:", json.dumps(failures, ensure_ascii=False), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

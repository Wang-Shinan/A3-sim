"""Measure a cross-stage replay reload with exact frozen BF16 patch bits."""

from __future__ import annotations

import hashlib
import math
import os
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from dino_reki_async_io import DigestWriter

from roboloop.common import read_json, sha256, write_json

ROWS_PER_BLOCK = 64


def save_replay(path, payload, input_sha, encode_seconds, checkpoint_busy):
    patches, states, actions, windows, task, example = payload
    if patches.dtype != torch.bfloat16:
        raise ValueError("Replay cache requires bfloat16 patch tokens")
    tmp = Path(tempfile.mkdtemp(dir=path.parent, prefix=".candidate-"))
    started = time.monotonic()
    arrays_path = tmp / "replay.npz"
    with arrays_path.open("xb") as stream:
        np.savez(stream, states=states, actions=actions, task=task, example=example,
                 windows=np.concatenate(windows), offsets=np.cumsum([len(window) for window in windows]))
        stream.flush()
        os.fsync(stream.fileno())
    waited = 0.0
    patch_path = tmp / "patches.bf16"
    with patch_path.open("xb") as stream:
        writer = DigestWriter(stream)
        for start in range(0, len(patches), ROWS_PER_BLOCK):
            if checkpoint_busy.is_set():
                wait_started = time.monotonic()
                while checkpoint_busy.is_set():
                    time.sleep(0.25)
                waited += time.monotonic() - wait_started
            block = patches[start:start + ROWS_PER_BLOCK].detach().to("cpu").contiguous()
            writer.write(block.view(torch.int16).numpy())
        writer.flush()
        os.fsync(stream.fileno())
        feature_receipt = writer.receipt()
    expected = patches.numel() * patches.element_size()
    if expected != feature_receipt["bytes"] or patch_path.stat().st_size != expected:
        raise OSError(f"Incomplete DINO feature capture: {patch_path}")
    elapsed = time.monotonic() - started
    manifest = dict(shape=list(patches.shape), dtype="bf16", byte_order=sys.byteorder,
                    input_manifest_sha256=input_sha, original_encode_seconds=encode_seconds,
                    capture_elapsed_seconds=elapsed, checkpoint_wait_seconds=waited,
                    features=feature_receipt, arrays_sha256=sha256(arrays_path))
    write_json(tmp / "manifest.json", manifest)
    if path.exists():
        raise FileExistsError(path)
    tmp.rename(path)
    return manifest


def load_replay(path, device, shape, input_sha):
    manifest = read_json(path / "manifest.json")
    expected_shape = tuple(shape)
    if (tuple(manifest["shape"]), manifest["dtype"], manifest["byte_order"], manifest["input_manifest_sha256"]) != (
        expected_shape, "bf16", sys.byteorder, input_sha,
    ):
        raise ValueError(f"Cached DINO features are for a different input or layout: {path}")
    arrays_path = path / "replay.npz"
    if sha256(arrays_path) != manifest["arrays_sha256"]:
        raise ValueError(f"Cached replay arrays failed verification: {arrays_path}")
    with np.load(arrays_path, allow_pickle=False) as arrays:
        windows = np.split(arrays["windows"], arrays["offsets"][:-1])
        states, actions, task, example = arrays["states"], arrays["actions"], str(arrays["task"]), arrays["example"]

    patch_path = path / "patches.bf16"
    expected_bytes = math.prod(expected_shape) * 2
    if expected_bytes != patch_path.stat().st_size or expected_bytes != manifest["features"]["bytes"]:
        raise OSError(f"DINO cache size differs from the expected layout: {patch_path}")
    patches = torch.empty(expected_shape, dtype=torch.bfloat16, device=device)
    block = np.empty((min(ROWS_PER_BLOCK, len(patches)), *expected_shape[1:]), dtype=np.int16)
    digest = hashlib.sha256()
    with patch_path.open("rb") as stream:
        for start in range(0, len(patches), ROWS_PER_BLOCK):
            current = block[:len(patches[start:start + ROWS_PER_BLOCK])]
            target = memoryview(current).cast("B")
            if stream.readinto(target) != target.nbytes:
                raise OSError(f"DINO cache ended during readback: {patch_path}")
            digest.update(target)
            patches[start:start + len(current)].copy_(torch.from_numpy(current).view(torch.bfloat16))
    if digest.hexdigest() != manifest["features"]["sha256"]:
        raise ValueError(f"Cached DINO features failed SHA256 readback: {patch_path}")
    return (patches, states, actions, windows, task, example), manifest


class FeatureCacheTrial:
    def __init__(self, output, worker, target_step, checkpoint_busy):
        self.root = output / "feature-cache-trial"
        self.root.mkdir(parents=True, exist_ok=True)
        self.snapshot = self.root / "cache"
        self.receipt = self.root / f"{worker}.json"
        self.worker, self.target_step = worker, target_step
        self.checkpoint_busy = checkpoint_busy
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="feature-cache")
        self._pending = None
        self.measurements = dict(job_id=worker, target_step=target_step, cache_path=str(self.snapshot))

    def __enter__(self):
        return self

    def try_reload(self, device, shape, input_path):
        if not self.snapshot.exists():
            return None
        started = time.monotonic()
        try:
            payload, manifest = load_replay(self.snapshot, device, shape, sha256(input_path))
        except (OSError, ValueError, KeyError) as error:
            self.measurements["reload_error"] = str(error)
            print(f"FEATURE_CACHE_RELOAD_FAILED {error}", flush=True)
            return None
        elapsed = time.monotonic() - started
        encode_seconds = manifest["original_encode_seconds"]
        saved = encode_seconds - elapsed
        write_seconds = manifest["capture_elapsed_seconds"] - manifest["checkpoint_wait_seconds"]
        self.measurements.update(reload_seconds=elapsed, reencode_seconds=encode_seconds,
                                 saved_seconds_per_reload=saved, capture_active_seconds=write_seconds,
                                 capture_elapsed_seconds=manifest["capture_elapsed_seconds"],
                                 separate_writes_break_even_reuses=math.ceil(write_seconds / saved) if saved > 0 else None,
                                 status="verified_reloaded", features=manifest["features"])
        write_json(self.receipt, self.measurements)
        print(f"FEATURE_CACHE_RELOAD verified_seconds={elapsed:.2f} reencode_seconds={encode_seconds:.2f}", flush=True)
        return payload

    def record_encode(self, payload, input_path, elapsed):
        self.measurements.update(reencode_seconds=elapsed, status="encoded")
        write_json(self.receipt, self.measurements)
        print(f"FEATURE_CACHE_ENCODE seconds={elapsed:.2f}", flush=True)
        if self.target_step != 40000 or self.snapshot.exists():
            return
        patches, states, actions, windows, task, example = payload
        payload = (patches, states.copy(), actions.copy(), [window.copy() for window in windows], task, example.copy())
        # Read only immutable patches from the other thread. Wait for the producer's last CUDA copy.
        ready = None
        if patches.is_cuda:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(patches.device))
        self._pending = self._executor.submit(self._capture, payload, sha256(input_path), elapsed, ready)

    def _capture(self, payload, input_sha, elapsed, ready):
        if ready is not None:
            ready.synchronize()
        return save_replay(self.snapshot, payload, input_sha, elapsed, self.checkpoint_busy)

    def __exit__(self, kind, value, traceback):
        self._executor.shutdown(wait=True)
        if self._pending is not None:
            try:
                manifest = self._pending.result()
            except (OSError, RuntimeError, ValueError) as error:
                self.measurements.update(status="capture_failed", capture_error=str(error))
                print(f"FEATURE_CACHE_CAPTURE_FAILED {error}", flush=True)
            else:
                self.measurements.update(status="captured", features=manifest["features"],
                                         capture_elapsed_seconds=manifest["capture_elapsed_seconds"],
                                         checkpoint_wait_seconds=manifest["checkpoint_wait_seconds"])
                print(f"FEATURE_CACHE_CAPTURE seconds={manifest['capture_elapsed_seconds']:.2f}", flush=True)
            write_json(self.receipt, self.measurements)

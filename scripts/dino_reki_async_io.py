"""Freeze training snapshots on the training thread and publish them on CFS."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import os
import random
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import save

from roboloop.common import sha256, write_json


class DigestWriter:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()
        self.size = 0

    def write(self, block):
        view = memoryview(block)
        written = self.stream.write(view)
        if written != view.nbytes:
            raise OSError(f"Incomplete write: {written} of {view.nbytes} bytes")
        self.digest.update(view)
        self.size += written
        return written

    def flush(self):
        self.stream.flush()

    def receipt(self):
        return {"bytes": self.size, "sha256": self.digest.hexdigest()}


def write_verified(path, serialize):
    with path.open("xb") as stream:
        writer = DigestWriter(stream)
        serialize(writer)
        writer.flush()
        os.fsync(stream.fileno())
        receipt = writer.receipt()
    if path.stat().st_size != receipt["bytes"] or sha256(path) != receipt["sha256"]:
        raise OSError(f"CFS readback differs from serialized contents: {path}")
    return receipt


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return copy.deepcopy(value)


def numpy_state():
    name, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return name, keys.tolist(), position, has_gauss, cached_gaussian


def restore_rng(state):
    torch.set_rng_state(state["torch_rng"])
    torch.cuda.set_rng_state_all(state["cuda_rng"])
    random.setstate(state["python_rng"])
    if "numpy_rng" in state:
        name, keys, position, has_gauss, cached_gaussian = state["numpy_rng"]
        np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached_gaussian))


def publish_checkpoint(output, metadata, weights, state):
    step = metadata["cumulative_step"]
    final = output / f"checkpoint-{step}"
    if final.exists():
        raise FileExistsError(final)
    tmp = Path(tempfile.mkdtemp(dir=output, prefix=f".checkpoint-{step}-"))
    started = time.monotonic()
    files = {}
    for name, tensors in weights.items():
        path = tmp / f"{name}.safetensors"
        files[path.name] = write_verified(path, lambda writer: writer.write(save(tensors)))
    path = tmp / "optimizer_state.pt"
    files[path.name] = write_verified(path, lambda writer: torch.save(state, writer))
    elapsed = time.monotonic() - started
    write_json(tmp / "training_state.json", dict(
        **metadata, files=files, checkpoint_path=str(final), saved_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        write_and_verify_seconds=elapsed,
    ))
    tmp.rename(final)
    print(f"CHECKPOINT step={step} path={final} background_write_verify_s={elapsed:.2f}", flush=True)


class CheckpointPublisher:
    """Keep one immutable CPU snapshot in flight and surface failed writes."""

    def __init__(self, output, plan_sha, worker, start, continuation_sha):
        self.output, self.plan_sha, self.worker = output, plan_sha, worker
        self.start, self.continuation_sha = start, continuation_sha
        self.busy = threading.Event()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="checkpoint")
        self._pending = None

    def __enter__(self):
        return self

    def check(self, *, wait=False):
        if self._pending is not None and (wait or self._pending.done()):
            pending, self._pending = self._pending, None
            pending.result()

    def submit(self, step, projector, expert, optimizer, scheduler):
        self.check(wait=True)
        if (self.output / f"checkpoint-{step}").exists():
            raise FileExistsError(f"Step {step} has already been published")
        started = time.monotonic()
        frozen_at = dt.datetime.now(dt.timezone.utc).isoformat()
        torch_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state_all()
        python_rng = random.getstate()
        np_rng = numpy_state()
        weights = {
            name: {k: v.detach().to(device="cpu", copy=True).contiguous() for k, v in module.state_dict().items()}
            for name, module in (("projector", projector), ("expert", expert))
        }
        state = dict(optimizer=cpu_copy(optimizer.state_dict()), scheduler=cpu_copy(scheduler.state_dict()),
                     torch_rng=torch_rng, cuda_rng=cuda_rng, python_rng=python_rng, numpy_rng=np_rng,
                     next_cumulative_step=step + 1)
        elapsed = time.monotonic() - started
        metadata = dict(cumulative_step=step, optimizer_updates_since_pilot=step - self.start,
                        plan_sha256=self.plan_sha, training_job_id=self.worker,
                        continuation_manifest_sha256=self.continuation_sha, frozen_at=frozen_at,
                        freeze_seconds=elapsed, saver="async-verified-cfs")
        self.busy.set()
        try:
            self._pending = self._executor.submit(self._publish, metadata, weights, state)
        except BaseException:
            self.busy.clear()
            raise
        print(f"CHECKPOINT_FROZEN step={step} freeze_s={elapsed:.2f}", flush=True)

    def _publish(self, metadata, weights, state):
        try:
            publish_checkpoint(self.output, metadata, weights, state)
        finally:
            self.busy.clear()

    def __exit__(self, kind, value, traceback):
        self._executor.shutdown(wait=True)
        if kind is None:
            self.check(wait=True)

"""Immutable experiment protocol, implementation provenance and atomic checkpoints."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from roboloop.common import ROOT, load_yaml, read_json, sha256, write_json


def source_files():
    files = set()
    for directory in ("src/roboloop", "rl/src", "vendor/reki/reki", "vendor/a3/src", "tests", "rl/tests"):
        files.update(p for p in (ROOT / directory).rglob("*.py"))
    files.add(ROOT / "rl/scripts/run_rl_baselines.py")
    for directory in ("configs", "rl/configs"):
        files.update((ROOT / directory).rglob("*.yaml"))
    files.update((ROOT / "rl/docs").glob("rl*.md"))
    return sorted(files)


def initialize_protocol(config_path, root=None):
    config_path = Path(config_path).resolve()
    config = load_yaml(config_path)
    root = Path(root or ROOT / config["output_root"]).resolve()
    root.mkdir(parents=True, exist_ok=True)
    raw = config_path.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    saved = root / "protocol.yaml"
    if saved.exists():
        if saved.read_bytes() != raw or (root / "protocol.sha256").read_text().strip() != digest:
            raise ValueError("Protocol/hash mismatch on resume")
    else:
        with saved.open("xb") as stream:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        (root / "protocol.sha256").write_text(digest + "\n")
    manifest = {str(p.relative_to(ROOT)): sha256(p) for p in source_files()}
    snapshot = root / "source_snapshot"
    if (snapshot / "manifest.json").exists():
        if read_json(snapshot / "manifest.json")["files"] != manifest:
            raise ValueError("Implementation source/hash mismatch on resume")
    else:
        snapshot.mkdir(exist_ok=True)
        for relative in manifest:
            target = snapshot / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / relative, target)
        git_head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ROOT)
        (snapshot / "tracked.diff").write_bytes(diff)
        write_json(snapshot / "manifest.json", dict(files=manifest, git_head=git_head,
                                                   tracked_diff_sha256=sha256(snapshot / "tracked.diff")))
    source_digest = sha256(snapshot / "manifest.json")
    if not (root / "environment.json").exists():
        versions = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}
        write_json(root / "environment.json", dict(
            python=platform.python_version(), platform=platform.platform(), packages=versions,
            source_sha256=source_digest, protocol_sha256=digest,
            environment={key: os.environ.get(key) for key in (
                "MUJOCO_GL", "PYOPENGL_PLATFORM", "__EGL_VENDOR_LIBRARY_FILENAMES",
                "LD_LIBRARY_PATH", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
            )},
            created_at=time.time(),
        ))
    return config, root, digest, source_digest


def bundle_identity(directory):
    directory = Path(directory)
    files = {str(p.relative_to(directory)): sha256(p)
             for p in sorted(directory.rglob("*")) if p.is_file() and p.name != "identity.json"}
    digest = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    write_json(directory / "identity.json", dict(sha256=digest, files=files))
    return digest


def atomic_torch_save(value, path):
    import torch

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint {path}")
    fd, name = tempfile.mkstemp(prefix=path.name, suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
    finally:
        if os.path.exists(name):
            os.unlink(name)

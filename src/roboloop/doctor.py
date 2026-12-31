from __future__ import annotations

import importlib.metadata
import os
import platform
import shutil
from pathlib import Path

from .common import ROOT, storage


def inspect():
    result = dict(
        python=platform.python_version(),
        system=platform.system(),
        storage=str(storage()),
        vendor_reki=(ROOT / "vendor/reki/reki").exists(),
        vendor_a3=(ROOT / "vendor/a3/models").exists(),
        ffmpeg=shutil.which("ffmpeg"),
        ffprobe=shutil.which("ffprobe"),
        render_backend=os.environ.get("MUJOCO_GL", "glfw" if os.name == "nt" else "egl"),
        training_started=False,
    )
    versions = {}
    for name in ("torch", "transformers", "flash-linear-attention", "lerobot", "mujoco", "numpy", "pyarrow"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result["versions"] = versions
    if platform.system() == "Linux":
        limits = {}
        for name in ("memory.max", "memory.current", "memory.events", "cpu.max"):
            path = Path("/sys/fs/cgroup") / name
            if path.is_file():
                limits[name] = path.read_text().strip()
        result["container_limits"] = limits
    try:
        import torch

        result["cuda_available"] = torch.cuda.is_available()
        if result["cuda_available"]:
            result["gpu"] = torch.cuda.get_device_name()
            result["gpu_memory_GiB"] = torch.cuda.get_device_properties(0).total_memory / 2**30
    except ImportError:
        result["cuda_available"] = False
    return result

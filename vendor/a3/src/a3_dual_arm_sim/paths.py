from __future__ import annotations

import subprocess
from pathlib import Path


def project_root() -> Path:
    """Source checkout root, or the caller's workspace for an installed wheel."""
    root = Path(__file__).resolve().parents[2]
    return root if (root / "pyproject.toml").is_file() else Path.cwd()


def source_git_commit() -> str | None:
    """Return the checkout revision when Git metadata is available."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--verify", "HEAD"],
            cwd=project_root(),
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        return None


def resource_root() -> Path:
    """Read-only configs/assets bundled in wheels; source resources in editable installs."""
    bundled = Path(__file__).resolve().parent / "_resources"
    return bundled if bundled.is_dir() else Path(__file__).resolve().parents[2]


def default_config_path() -> Path:
    return resource_root() / "configs" / "default.yaml"


def asset_root() -> Path:
    return resource_root() / "assets" / "a3"

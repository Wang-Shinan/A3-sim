"""Mechanically freeze the reviewed continuation runtime over the validated vendor tree."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from roboloop.common import ROOT, read_json, sha256, write_json

OVERLAYS = (
    "rl/src/roboloop_rl/runtime/native.py",
    "rl/src/roboloop_rl/runtime/parallel.py",
    "rl/src/roboloop_rl/runtime/collector.py",
    "rl/src/roboloop_rl/runtime/worker.py",
    "rl/src/roboloop_rl/runtime/process_env.py",
    "rl/tests/test_rl_fleet_recovery_runtime.py",
    "rl/tests/test_fleet_continuation_preparation.py",
    "rl/scripts/prepare_fleet_continuation.py",
    "rl/scripts/run_fleet_guarded.py",
    "rl/scripts/run_local_fleet_continuation.sh",
    "rl/scripts/freeze_fleet_continuation.py",
    "rl/configs/jobs/ppo-fleet-lora-resume-r1-s20261107.yaml",
    "rl/configs/jobs/ppo-fleet-lora-resume-validation-s20261107.yaml",
)
CACHES = ("__pycache__", ".pytest_cache", ".ruff_cache", ".git")


def freeze(package):
    old = ROOT / "storage/rl/ppo_fleet_lora_independent_dual_v1_20261105"
    if (package / "source").exists() or (package / "manifest.json").exists():
        raise FileExistsError("Refusing to refreeze an existing source or manifest")
    for name, expected in read_json(old / "manifest.json")["files"].items():
        if sha256(old / name) != expected:
            raise ValueError(f"Parent frozen artifact changed: {name}")
    shutil.copytree(old / "source", package / "source", symlinks=True,
                    ignore=shutil.ignore_patterns(*CACHES))
    for name in OVERLAYS:
        destination = package / "source" / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    (package / "support").mkdir(exist_ok=False)
    shutil.copy2(old / "support/select_eval_egl.py", package / "support/select_eval_egl.py")
    shutil.copy2(ROOT / "rl/scripts/run_local_fleet_continuation.sh",
                 package / "run_local_resume.sh")
    link = package / "source/storage"
    if not link.is_symlink() or link.resolve() != (ROOT / "storage").resolve():
        raise ValueError("Frozen source/storage must retain the global storage symlink")
    files = [path for path in (package / "source").rglob("*")
             if path.is_file() and not path.is_symlink()
             and not any(part in CACHES for part in path.relative_to(package).parts)]
    files += [package / "support/select_eval_egl.py", package / "run_local_resume.sh",
              package / "collector_rng/manifest.json", package / "collector_rng/c0.pt",
              package / "collector_rng/c1.pt", package / "preflight_recovery.json"]
    manifest = dict(
        schema_version=1, parent_package=str(old.resolve()),
        parent_manifest_sha256=sha256(old / "manifest.json"),
        files={str(path.relative_to(package)): sha256(path) for path in sorted(files)},
        reviewed_runtime_overlays=list(OVERLAYS),
        note="Vendor simulation/REKI tree inherited unchanged; continuation inputs remain separate.",
    )
    write_json(package / "manifest.json", manifest)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, required=True)
    args = parser.parse_args()
    print(f"Frozen files: {len(freeze(args.package)['files'])}")

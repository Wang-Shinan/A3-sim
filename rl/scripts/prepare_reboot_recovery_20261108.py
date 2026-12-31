"""Freeze an infrastructure-only recovery without modifying previous runs."""

from __future__ import annotations

import copy
import hashlib
import json
import runpy
import shutil
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path("/workspace/roboloop")
OLD_NAME = "ppo_fleet_lora_independent_dual_resume_v1_20261107"
NEW_NAME = "ppo_fleet_lora_independent_dual_resume_v2_20261108"
OLD = ROOT / "storage/rl" / OLD_NAME
NEW = ROOT / "storage/rl" / NEW_NAME
GPU_MAP = {
    "GPU-00000000-0000-0000-0000-ad0faf6ffc6c":
        "GPU-00000000-0000-0000-0000-d00f94dbf62d",
    "GPU-00000000-0000-0000-0000-06111068dcf6":
        "GPU-00000000-0000-0000-0000-312588abe91f",
}
PCI_MAP = {"0000:C3:00.0": "0000:33:00.0", "0000:E3:00.0": "0000:43:00.0"}


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def replace(path, substitutions):
    text = path.read_text()
    for before, after in substitutions.items():
        assert before in text, (path, before)
        text = text.replace(before, after)
    path.write_text(text)


def main():
    assert not NEW.exists(), "Never overwrite an existing recovery package"
    manifest = read_json(OLD / "manifest.json")
    for name, expected in manifest["files"].items():
        assert sha256(OLD / name) == expected, ("Frozen parent changed", name)
    hardware = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=uuid,name,pci.bus_id", "--format=csv,noheader"],
        text=True,
    )
    assert len(hardware.strip().splitlines()) == 2
    for gpu, pci in zip(GPU_MAP.values(), PCI_MAP.values(), strict=True):
        assert any(gpu in line and "NVIDIA H20" in line
                   and pci[5:].lower() in line.lower()
                   for line in hardware.splitlines()), hardware

    NEW.mkdir()
    caches = shutil.ignore_patterns("__pycache__", ".pytest_cache", ".ruff_cache", ".git")
    for name in ("source", "support", "collector_rng"):
        shutil.copytree(OLD / name, NEW / name, symlinks=True, ignore=caches)
    for name in ("preflight_recovery.json", "run_local_resume.sh"):
        shutil.copy2(OLD / name, NEW / name)
    source = NEW / "source"
    assert (source / "storage").is_symlink()
    assert (source / "storage").resolve() == (ROOT / "storage").resolve()

    configs = [
        source / "rl/configs/jobs/ppo-fleet-lora-resume-r1-s20261107.yaml",
        source / "rl/configs/jobs/ppo-fleet-lora-resume-validation-s20261107.yaml",
    ]
    for path in configs:
        before = yaml.safe_load(path.read_text())
        replace(path, {OLD_NAME: NEW_NAME, **GPU_MAP})
        after = yaml.safe_load(path.read_text())
        expected = copy.deepcopy(before)
        expected["experiment_id"] = expected["experiment_id"].replace(OLD_NAME, NEW_NAME)
        expected["output_root"] = expected["output_root"].replace(OLD_NAME, NEW_NAME)
        expected["resources"]["fleet_gpu_assignment"] = {
            "learn": list(GPU_MAP.values())[0],
            "collectors": list(GPU_MAP.values()),
        }
        expected["resources"]["egl_selector_script"] = (
            expected["resources"]["egl_selector_script"].replace(OLD_NAME, NEW_NAME))
        expected["continuation"]["collector_rng_manifest"] = (
            expected["continuation"]["collector_rng_manifest"].replace(OLD_NAME, NEW_NAME))
        assert after == expected, "Only device bindings and new artifact paths may change"

    for path in (NEW / "run_local_resume.sh",
                 source / "rl/scripts/run_local_fleet_continuation.sh"):
        replace(path, {OLD_NAME: NEW_NAME, **GPU_MAP})
    guarded = source / "rl/scripts/run_fleet_guarded.py"
    replace(guarded, {
        **PCI_MAP,
        r"(?:c3|e3)": r"(?:33|43)",
    })

    prepare = source / "rl/scripts/prepare_fleet_continuation.py"
    replace(prepare, {
        '    normalized.pop("continuation", None)\n':
        '    normalized.pop("continuation", None)\n'
        '    # A host restart may remap UUIDs, but must preserve worker sharing.\n'
        '    old = parent["resources"].get("fleet_gpu_assignment")\n'
        '    new = current["resources"].get("fleet_gpu_assignment")\n'
        '    if old != new:\n'
        '        from roboloop_rl.runtime.parallel import fleet_device_assignment\n'
        '        previous = fleet_device_assignment(parent)\n'
        '        present = fleet_device_assignment(current)\n'
        '        require(previous.keys() == present.keys(), "Worker topology changed")\n'
        '        require(all((previous[a] == previous[b]) == (present[a] == present[b])\n'
        '                    for a in previous for b in previous),\n'
        '                "GPU sharing topology changed")\n'
        '        normalized["resources"]["fleet_gpu_assignment"] = copy.deepcopy(old)\n',
    })
    sys.path[:0] = [str(source / "src"), str(source / "rl/src")]
    check = runpy.run_path(str(prepare))["check_config"]
    parent_base = Path(yaml.safe_load(configs[0].read_text())["continuation"]["parent_base"])
    parent = yaml.safe_load((parent_base.parents[1] / "protocol.yaml").read_text())
    for path in configs:
        current = yaml.safe_load(path.read_text())
        check(parent, current)
        for section, key, value in (
            ("ppo", "actor_lr", 0.0001),
            ("lora", "rank", 8),
            ("budget", "training_env_steps_per_run", 201120),
            ("resources", "collector_processes", 1),
        ):
            invalid = copy.deepcopy(current)
            invalid[section][key] = value
            try:
                check(parent, invalid)
            except ValueError:
                pass
            else:
                raise AssertionError(("Non-infrastructure mutation accepted", section, key))
        invalid = copy.deepcopy(current)
        invalid["resources"]["fleet_gpu_assignment"]["learn"] = list(GPU_MAP.values())[1]
        try:
            check(parent, invalid)
        except ValueError:
            pass
        else:
            raise AssertionError("Changed learner sharing topology accepted")

    changed = []
    for relative, expected in manifest["files"].items():
        candidate = NEW / relative
        if sha256(candidate) != expected:
            changed.append(relative)
    allowed = {
        "run_local_resume.sh",
        "source/rl/scripts/run_local_fleet_continuation.sh",
        "source/rl/scripts/run_fleet_guarded.py",
        "source/rl/scripts/prepare_fleet_continuation.py",
        *(str(path.relative_to(NEW)) for path in configs),
    }
    assert set(changed) == allowed, changed
    shutil.copy2(Path(__file__), NEW / "recovery_recipe.py")
    write_json(NEW / "hardware_rebinding.json", dict(
        parent_package=str(OLD), parent_manifest_sha256=sha256(OLD / "manifest.json"),
        gpu_map=GPU_MAP, pci_map=PCI_MAP, current_hardware=hardware,
        changed_files=changed,
        unchanged_training_protocol_verified=True,
        invalid_training_mutations_rejected=True,
        historical_validation_weights_not_used=True,
    ))
    files = [p for p in NEW.rglob("*")
             if p.is_file() and not p.is_symlink()
             and not any(part in ("__pycache__", ".pytest_cache", ".ruff_cache")
                         for part in p.relative_to(NEW).parts)]
    write_json(NEW / "manifest.json", dict(
        schema_version=1, parent_package=str(OLD),
        parent_manifest_sha256=sha256(OLD / "manifest.json"),
        files={str(p.relative_to(NEW)): sha256(p) for p in sorted(files)},
        note="Infrastructure-only H20 rebinding; optimizer, sampler, objective and budget preserved.",
    ))
    print(NEW)


if __name__ == "__main__":
    main()

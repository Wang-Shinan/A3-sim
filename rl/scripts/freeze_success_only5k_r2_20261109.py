"""Preserve the interrupted run and rerun with an input-aware watchdog."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import yaml

from roboloop.common import sha256

ROOT = Path("/workspace/roboloop")
PARENT = ROOT / "storage/rl/ppo_fleet_lora_success_only_5k_20261109"
PACKAGE = ROOT / "storage/rl/ppo_fleet_lora_success_only_5k_r2_20261109"
CONFIG = "rl/configs/jobs/ppo-lora-success-only-5k-s20261107.yaml"
GATE = PARENT / "runs/ppo-lora-success-only-5k-s20261107/gates/ppo/gate.json"

INHERIT_GATE = """PHASE=inherit_verified_synchronous_gate
"$PYTHON" - "$PACKAGE" "$CONFIG" <<'VERIFY'
import sys
from pathlib import Path
from roboloop.common import read_json, sha256, write_json
from roboloop_rl.runtime.protocol import initialize_protocol

package, config_path = map(Path, sys.argv[1:])
lineage = read_json(package / "gate_lineage.json")
original = Path(lineage["parent_gate"])
assert sha256(original) == lineage["parent_gate_sha256"]
gate = read_json(original)
assert gate["passed"] and gate["checkpoint_reload_verified"]
assert gate["env_steps"] == 3200
assert gate["frozen_hash_before"] == gate["frozen_hash_after"]
assert gate["actor_hash_before"] != gate["actor_hash_after"]
assert gate["optimizer_calls"]["lora"] == 0
config, root, protocol_hash, source_hash = initialize_protocol(config_path)
gate.update(
    gate_kind="inherited_synchronous_gate_watchdog_only_fix",
    original_gate=str(original), original_gate_sha256=sha256(original),
    original_gate_protocol_sha256=gate.get("protocol_sha256"),
    original_gate_source_sha256=gate.get("source_sha256"),
    protocol_sha256=protocol_hash, source_sha256=source_hash,
    gate_weights_used_for_main=False,
    watchdog_only_fix=True, gate_execution_repeated=False)
write_json(root / "gates/ppo/gate.json", gate)
print("INHERITED_PASSED_SYNCHRONOUS_GATE_NO_GATE_WEIGHTS_USED", flush=True)
VERIFY
"""


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    assert not PACKAGE.exists()
    parent_manifest = json.loads((PARENT / "manifest.json").read_text())
    for name, expected in parent_manifest["files"].items():
        assert sha256(PARENT / name) == expected, name
    gate = json.loads(GATE.read_text())
    assert gate["passed"] and gate["checkpoint_reload_verified"]
    assert gate["env_steps"] == 3200 and gate["optimizer_calls"]["lora"] == 0
    PACKAGE.mkdir()
    shutil.copytree(
        PARENT / "source", PACKAGE / "source", symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".ruff_cache", ".git"))
    shutil.copytree(PARENT / "support", PACKAGE / "support")
    source = PACKAGE / "source"
    for relative in ("rl/src/roboloop_rl/runtime/parallel.py",
                     "rl/tests/test_rl_fleet_recovery_runtime.py"):
        shutil.copy2(ROOT / relative, source / relative)
    for relative in ("rl/src/roboloop_rl/runtime/ppo_lora.py",
                     "rl/src/roboloop_rl/runtime/lora_success.py",
                     "rl/src/roboloop_rl/runtime/worker.py"):
        assert sha256(source / relative) == sha256(PARENT / "source" / relative)
    old_config = yaml.safe_load((PARENT / "source" / CONFIG).read_text())
    config = copy.deepcopy(old_config)
    config["experiment_id"] = PACKAGE.name
    config["output_root"] = str(PACKAGE / "runs/ppo-lora-success-only-5k-s20261107")
    config["resources"]["egl_selector_script"] = str(PACKAGE / "support/select_eval_egl.py")
    normalized = copy.deepcopy(config)
    for key in ("experiment_id", "output_root"):
        normalized[key] = old_config[key]
    normalized["resources"]["egl_selector_script"] = old_config["resources"]["egl_selector_script"]
    assert normalized == old_config, "No training or watchdog thresholds may change"
    (source / CONFIG).write_text(yaml.safe_dump(config, sort_keys=False))
    launcher = (PARENT / "run_local.sh").read_text().replace(PARENT.name, PACKAGE.name)
    start, end = launcher.index("PHASE=gate_binding\n"), launcher.index("PHASE=main_5000\n")
    launcher = launcher[:start] + INHERIT_GATE + launcher[end:]
    (PACKAGE / "run_local.sh").write_text(launcher)
    write_json(PACKAGE / "gate_lineage.json", dict(
        parent_gate=str(GATE), parent_gate_sha256=sha256(GATE),
        passed=True, isolated_env_steps=3200, gate_weights_used_for_main=False,
        rerun_gate=False, reason="Only fleet watchdog input-wait accounting changed.",
        interrupted_parent_run=str(PARENT), fresh_main_env_steps=5000))
    shutil.copy2(Path(__file__), PACKAGE / "freeze_recipe.py")
    changed = []
    for relative, expected in parent_manifest["files"].items():
        if relative.startswith("source/") and sha256(PACKAGE / relative) != expected:
            changed.append(relative)
    assert set(changed) == {
        "source/" + CONFIG,
        "source/rl/src/roboloop_rl/runtime/parallel.py",
        "source/rl/tests/test_rl_fleet_recovery_runtime.py",
    }, changed
    write_json(PACKAGE / "rerun_audit.json", dict(
        parent_manifest_sha256=sha256(PARENT / "manifest.json"), changed_source_files=changed,
        training_configuration_unchanged=True, watchdog_thresholds_unchanged=True,
        fresh_base=True, main_env_steps=5000, interrupted_outputs_preserved=True,
        configuration=config))
    files = [path for path in PACKAGE.rglob("*")
             if path.is_file() and not path.is_symlink()
             and not any(part in ("__pycache__", ".pytest_cache", ".ruff_cache")
                         for part in path.relative_to(PACKAGE).parts)]
    write_json(PACKAGE / "manifest.json", dict(
        schema_version=1, parent_package=str(PARENT),
        parent_manifest_sha256=sha256(PARENT / "manifest.json"),
        files={str(path.relative_to(PACKAGE)): sha256(path) for path in sorted(files)},
        note="Fresh success-only LoRA 5000-step rerun; input-aware fleet watchdog; passed synchronous gate inherited."))
    print(PACKAGE)


if __name__ == "__main__":
    main()

"""Freeze the reviewed success-only-LoRA variant over the validated runtime."""

from __future__ import annotations

import copy
import json
import shutil
from pathlib import Path

import yaml

from roboloop.common import sha256

ROOT = Path("/workspace/roboloop")
PARENT = ROOT / "storage/rl/ppo_fleet_lora_independent_dual_resume_v2_20261108"
PACKAGE = ROOT / "storage/rl/ppo_fleet_lora_success_only_5k_20261109"
CONFIG_NAME = "ppo-lora-success-only-5k-s20261107.yaml"
OVERLAYS = (
    "rl/src/roboloop_rl/runtime/lora_success.py",
    "rl/src/roboloop_rl/runtime/ppo_lora.py",
    "rl/src/roboloop_rl/runtime/worker.py",
    "rl/src/roboloop_rl/runtime/parallel.py",
    "rl/tests/test_rl_learners.py",
    "rl/tests/test_rl_fleet_recovery_runtime.py",
)


def write_json(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    assert not PACKAGE.exists(), "Never overwrite an experiment package"
    parent_manifest = json.loads((PARENT / "manifest.json").read_text())
    for name, expected in parent_manifest["files"].items():
        assert sha256(PARENT / name) == expected, name
    PACKAGE.mkdir()
    shutil.copytree(
        PARENT / "source", PACKAGE / "source", symlinks=True,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache", ".ruff_cache", ".git"))
    shutil.copytree(PARENT / "support", PACKAGE / "support")
    source = PACKAGE / "source"
    for relative in OVERLAYS:
        shutil.copy2(ROOT / relative, source / relative)
    parent_config = yaml.safe_load(
        (source / "rl/configs/jobs/ppo-fleet-lora-resume-r1-s20261107.yaml").read_text())
    config = copy.deepcopy(parent_config)
    config.pop("continuation")
    config["experiment_id"] = PACKAGE.name
    config["purpose"] = "fresh_5000_env_steps_ppo_unchanged_lora_complete_strict_success_only"
    config["output_root"] = str(PACKAGE / "runs" / "ppo-lora-success-only-5k-s20261107")
    config["budget"]["training_env_steps_per_run"] = 5000
    config["lora"]["successful_episodes_only"] = True
    config["resources"]["egl_selector_script"] = str(PACKAGE / "support/select_eval_egl.py")
    assert not config.get("initial_policy")
    assert config["learner_seeds"] == [20261107]
    assert config["resources"]["collector_processes"] == 2
    assert config["resources"]["fleet_gpu_assignment"] == {
        "learn": "GPU-00000000-0000-0000-0000-d00f94dbf62d",
        "collectors": [
            "GPU-00000000-0000-0000-0000-d00f94dbf62d",
            "GPU-00000000-0000-0000-0000-312588abe91f",
        ],
    }
    normalized = copy.deepcopy(config)
    normalized["continuation"] = parent_config["continuation"]
    for key in ("experiment_id", "purpose", "output_root"):
        normalized[key] = parent_config[key]
    normalized["budget"]["training_env_steps_per_run"] = 200000
    normalized["lora"].pop("successful_episodes_only")
    normalized["resources"]["egl_selector_script"] = parent_config["resources"]["egl_selector_script"]
    assert normalized == parent_config, "Unexpected hyperparameter or protocol change"
    config_path = source / "rl/configs/jobs" / CONFIG_NAME
    with config_path.open("x") as stream:
        yaml.safe_dump(config, stream, sort_keys=False)
    assert yaml.safe_load(config_path.read_text()) == config
    for name in ("ppo", "ppo_combo", "reward", "residual", "task", "evaluation", "scene_seeds"):
        assert config[name] == parent_config[name], name
    shutil.copy2(ROOT / "rl/scripts/run_success_only5k_20261109.sh", PACKAGE / "run_local.sh")
    shutil.copy2(Path(__file__), PACKAGE / "freeze_recipe.py")
    assert (source / "storage").is_symlink()
    assert (source / "storage").resolve() == (ROOT / "storage").resolve()
    write_json(PACKAGE / "configuration_audit.json", dict(
        source_config=str(PARENT / "source/rl/configs/jobs/ppo-fleet-lora-resume-r1-s20261107.yaml"),
        source_config_sha256=sha256(
            PARENT / "source/rl/configs/jobs/ppo-fleet-lora-resume-r1-s20261107.yaml"),
        new_config=str(config_path), new_config_sha256=sha256(config_path),
        main_env_steps=5000, collector_slices=[2500, 2500],
        isolated_gate_steps=3200, gate_weights_discarded=True, fresh_supervised_base=True,
        ppo_gate_critic_reward_and_task_parameters_unchanged=True,
        lora_only_change=dict(successful_episodes_only=True),
        no_continuation_or_previous_rl_weights=True, reviewed_overlays=list(OVERLAYS)))
    files = [path for path in PACKAGE.rglob("*")
             if path.is_file() and not path.is_symlink()
             and not any(part in ("__pycache__", ".pytest_cache", ".ruff_cache")
                         for part in path.relative_to(PACKAGE).parts)]
    write_json(PACKAGE / "manifest.json", dict(
        schema_version=1, parent_package=str(PARENT),
        parent_manifest_sha256=sha256(PARENT / "manifest.json"),
        files={str(path.relative_to(PACKAGE)): sha256(path) for path in sorted(files)},
        note="Fresh 5000-step run; PPO unchanged; LoRA only on complete strict-success training episodes."))
    print(PACKAGE)


if __name__ == "__main__":
    main()

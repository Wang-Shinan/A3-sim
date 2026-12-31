#!/usr/bin/env bash
set -euo pipefail
ROOT=/workspace/roboloop
PACKAGE="$ROOT/storage/rl/ppo_fleet_lora_independent_dual_resume_v1_20261107"
SOURCE="$PACKAGE/source"
PYTHON="$ROOT/.venv/bin/python"
MAIN="$SOURCE/rl/configs/jobs/ppo-fleet-lora-resume-r1-s20261107.yaml"
VALIDATION="$SOURCE/rl/configs/jobs/ppo-fleet-lora-resume-validation-s20261107.yaml"
GPU0=GPU-00000000-0000-0000-0000-ad0faf6ffc6c
GPU1=GPU-00000000-0000-0000-0000-06111068dcf6
PHASE=bootstrap
trap 'CODE=$?; printf "CONTINUATION_EXIT phase=%s code=%s\n" "$PHASE" "$CODE"; printf "%s\n" "$CODE" > "$PACKAGE/exit_code.txt"' EXIT
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
unset LIBGL_ALWAYS_SOFTWARE MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA
export NO_PROXY='*' no_proxy='*' PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl A3_EVAL_RENDERER=nvidia PYTHONFAULTHANDLER=1
export PYTHONPATH="$SOURCE/src:$SOURCE/rl/src:$SOURCE/vendor/a3/src:$SOURCE/vendor/reki:$ROOT/.venv/lib/python3.12/site-packages"
export ROBOLOOP_STORAGE="$ROOT/storage"
source "$ROOT/storage/runtime_deps/nvidia-535.216.01/env.sh"
export _ROBOLOOP_RL_RUNTIME_SOURCED=1
LOCKS=/workspace/a3_dual_arm_sim/parallel_20k_20261028/evals/.gpu_locks
[[ -d "$LOCKS" && ! -L "$LOCKS" && -O "$LOCKS" ]]
exec {GPU0_FD}>>"$LOCKS/$GPU0.lock"
flock --exclusive --nonblock "$GPU0_FD"
exec {GPU1_FD}>>"$LOCKS/$GPU1.lock"
flock --exclusive --nonblock "$GPU1_FD"
export CUDA_VISIBLE_DEVICES="$GPU0" A3_EVAL_GPU="$GPU0" A3_EVAL_GPU_LEASE_UUID="$GPU0"
cd "$SOURCE"
PHASE=manifest
"$PYTHON" - "$PACKAGE" "$MAIN" <<'VERIFY'
import json
import subprocess
import sys
from pathlib import Path
from roboloop.common import load_yaml, sha256
from roboloop_rl.runtime.supervisor import resources
package = Path(sys.argv[1])
for name, expected in json.loads((package / "manifest.json").read_text())["files"].items():
    assert sha256(package / name) == expected, f"Frozen artifact changed: {name}"
assert (package / "source/storage").is_symlink()
assert (package / "source/storage").resolve() == Path("/workspace/roboloop/storage").resolve()
config = load_yaml(sys.argv[2])
usage = resources()
assert usage["container_available_gib"] >= config["resources"]["minimum_container_available_gib_to_launch"], usage
assert usage["container_used_gib"] < config["resources"]["stop_owned_workers_at_container_used_gib"], usage
apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
assert not apps.strip(), f"Another GPU workload is present: {apps}"
print("CONTINUATION_MANIFEST_RESOURCES_AND_LEASES_VERIFIED", flush=True)
VERIFY
PHASE=prepare_validation
"$PYTHON" "$SOURCE/rl/scripts/prepare_fleet_continuation.py" --config "$VALIDATION" > "$PACKAGE/validation_preparation.log"
PHASE=validate
"$PYTHON" "$SOURCE/rl/scripts/run_fleet_guarded.py" --config "$VALIDATION" --mode validate \
  --report "$PACKAGE/validation_report.json" --log "$PACKAGE/validation_fleet.log"
PHASE=prepare_main
"$PYTHON" "$SOURCE/rl/scripts/prepare_fleet_continuation.py" --config "$MAIN" > "$PACKAGE/main_preparation.log"
PHASE=continuation_gate
"$PYTHON" - "$PACKAGE" "$MAIN" <<'VERIFY'
import sys
from pathlib import Path
from roboloop.common import load_yaml, read_json, sha256, write_json
package = Path(sys.argv[1])
config = load_yaml(sys.argv[2])
root = Path(config["output_root"])
validation = read_json(package / "validation_report.json")
assert validation["passed"] and validation["intentional_validation_stop"]
assert validation["initial_policy_bitwise_verified"] and validation["validation_updates_discarded"]
assert any(validation["continued_policy_changed"].values())
prepared = read_json(root / "continuation_prepared.json")
assert prepared["parent_state_sha256"] == config["continuation"]["parent_state_sha256"]
assert prepared["checkpoint_resume_env_steps"] == 141234
assert prepared["recovered_inflight_env_steps"] == 1120
assert prepared["checkpoint_receipt"]["preserved_training_state_sha256"] == validation["preparation"]
assert read_json(root / "source_snapshot/manifest.json")["files"] == read_json(package / "validation/source_snapshot/manifest.json")["files"]
parent_root = Path(config["continuation"]["parent_base"]).parents[1]
parent_gate = parent_root / "gates/ppo/gate.json"
assert read_json(parent_gate)["passed"], "Original independent RL gate missing"
write_json(root / "gates/ppo/gate.json", dict(
    passed=True, gate_kind="continuation_runtime_validation",
    parent_independent_gate=str(parent_gate), parent_gate_sha256=sha256(parent_gate),
    validation_report=str(package / "validation_report.json"),
    validation_report_sha256=sha256(package / "validation_report.json"),
    checkpoint_reload_verified=True, validation_updates_used_for_main=False,
    source_sha256=prepared["checkpoint_receipt"]["source_sha256"],
    protocol_sha256=prepared["checkpoint_receipt"]["protocol_sha256"]))
print("CONTINUATION_RESTORE_AND_ISOLATED_RENDERING_GATE_PASSED", flush=True)
VERIFY
PHASE=main_fleet
"$PYTHON" "$SOURCE/rl/scripts/run_fleet_guarded.py" --config "$MAIN" --mode train \
  --report "$PACKAGE/training_report.json" --log "$PACKAGE/main_fleet.log"
PHASE=evaluation_binding
MUJOCO_EGL_DEVICE_ID=$("$PYTHON" "$PACKAGE/support/select_eval_egl.py" "$PACKAGE/evaluation_binding.json")
export MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA="$PACKAGE/evaluation_binding.json"
PHASE=final_evaluation
timeout --signal=TERM --kill-after=600s 8h "$PYTHON" "$SOURCE/rl/scripts/run_rl_baselines.py" --config "$MAIN" --arm ppo --stage evaluate
PHASE=frozen_control
timeout --signal=TERM --kill-after=600s 8h "$PYTHON" "$SOURCE/rl/scripts/run_rl_baselines.py" --config "$MAIN" --arm frozen_control --stage evaluate
PHASE=verify_final
"$PYTHON" - "$MAIN" <<'VERIFY'
import sys
from pathlib import Path
from roboloop.common import load_yaml, read_json
root = Path(load_yaml(sys.argv[1])["output_root"])
for output in (root / "ppo/seed20261107", root / "frozen_control"):
    summary = read_json(output / "final/summary.json")
    assert summary["completed_episodes"] == 20 and summary["required"] == 200
    assert summary["scene_seeds"] == list(range(41000, 41020))
    assert read_json(output / "progress.json")["status"] == "completed"
print("CONTINUATION_TRAINING_AND_PAIRED_EVALUATIONS_COMPLETE", flush=True)
VERIFY
PHASE=completed

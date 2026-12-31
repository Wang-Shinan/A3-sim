#!/usr/bin/env bash
set -euo pipefail
ROOT=/workspace/roboloop
PACKAGE="$ROOT/storage/rl/ppo_fleet_lora_independent_dual_resume_v2_20261108"
SOURCE="$PACKAGE/source"
PYTHON="$ROOT/.venv/bin/python"
MAIN="$SOURCE/rl/configs/jobs/ppo-fleet-lora-resume-r1-s20261107.yaml"
AUDIT="$PACKAGE/evaluation_recovery_20261109"
GPU0=GPU-00000000-0000-0000-0000-d00f94dbf62d
GPU1=GPU-00000000-0000-0000-0000-312588abe91f
PHASE=bootstrap
mkdir "$AUDIT"
trap 'CODE=$?; printf "EVALUATION_EXIT phase=%s code=%s\n" "$PHASE" "$CODE"; printf "%s\n" "$CODE" > "$AUDIT/exit_code.txt"' EXIT
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
unset LIBGL_ALWAYS_SOFTWARE MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA A3_EVAL_INFERENCE_GPU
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
PHASE=verify_completed_training
"$PYTHON" - "$PACKAGE" "$MAIN" "$AUDIT" <<'VERIFY'
import shutil
import subprocess
import sys
from pathlib import Path
from roboloop.common import load_yaml, read_json, sha256, write_json
from roboloop_rl.runtime.supervisor import resources

package, config_path, audit = map(Path, sys.argv[1:])
for name, expected in read_json(package / "manifest.json")["files"].items():
    assert sha256(package / name) == expected, f"Frozen file changed: {name}"
config = load_yaml(config_path)
root = Path(config["output_root"])
base = root / "ppo/seed20261107"
assert config["scene_seeds"]["final"] == list(range(41000, 41020))
assert config["budget"]["final_evaluation_episodes_per_policy"] == 20
assert config["budget"]["training_env_steps_per_run"] == 200000
usage = resources()
assert usage["container_available_gib"] >= config["resources"]["minimum_container_available_gib_to_launch"], usage
assert usage["container_used_gib"] < config["resources"]["stop_owned_workers_at_container_used_gib"], usage
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
assert not apps.strip(), f"Another GPU workload is present: {apps}"
progress = read_json(base / "progress.json")
assert progress["training_finished"] and progress["env_steps"] == 200000
assert progress["updates"] == 21258
fleet = read_json(base / "fleet_status.json")
assert fleet["learner_exit_code"] == 0 and not fleet["active"]
assert len(fleet["failures"]) == 1 and fleet["failures"][0].startswith(
    "learner exited 0 without any gradient update; see ")
for index in range(2):
    collector = read_json(base / f"fleet/c{index}/progress.json")
    assert collector["status"] == "completed" and collector["env_steps"] == 100000
assert read_json(root / "gates/ppo/gate.json")["passed"]
reference = read_json(base / "latest_checkpoint.json")
checkpoint = Path(reference["path"])
assert sha256(checkpoint / "receipt.json") == reference["receipt_sha256"]
receipt = read_json(checkpoint / "receipt.json")
assert sha256(checkpoint / "state.pt") == receipt["state_sha256"]
assert receipt["env_steps"] == 200000 and receipt["gradient_updates"] == 21258
assert receipt["budget_exhausted"]
final = read_json(base / "final_policy.json")
assert final["env_steps"] == 200000 and final["gradient_updates"] == 21258
snapshot = Path(final["path"])
identity = read_json(snapshot / "identity.json")
assert identity["sha256"] == final["sha256"]
for name, expected in identity["files"].items():
    assert sha256(snapshot / name) == expected, name
for target in (base / "final", root / "frozen_control/final"):
    assert not target.exists(), f"Preserve existing evaluation: {target}"
for name in ("progress.json", "fleet_status.json", "latest_checkpoint.json", "final_policy.json"):
    shutil.copy2(base / name, audit / name)
shutil.copy2(package / "training_report.json", audit / "original_training_report.json")
write_json(audit / "completion_audit.json", dict(
    completed_training_verified=True, training_env_steps=200000, gradient_updates=21258,
    original_error_preserved=True, evaluation_only=True, config=str(config_path),
    checkpoint=str(checkpoint), checkpoint_state_sha256=receipt["state_sha256"],
    final_policy=final, training_optimizer_calls=progress["optimizer_calls"],
    frozen_manifest_sha256=sha256(package / "manifest.json")))
print("COMPLETED_TRAINING_AND_IMMUTABLE_FINAL_POLICY_VERIFIED", flush=True)
VERIFY
PHASE=evaluation_binding
MUJOCO_EGL_DEVICE_ID=$("$PYTHON" "$PACKAGE/support/select_eval_egl.py" "$AUDIT/evaluation_binding.json")
export MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA="$AUDIT/evaluation_binding.json"
PHASE=ppo_final20
echo "START_PPO_FINAL20 $(date -Is)"
timeout --signal=TERM --kill-after=600s 8h "$PYTHON" "$SOURCE/rl/scripts/run_rl_baselines.py" \
  --config "$MAIN" --arm ppo --stage evaluate
PHASE=frozen_control20
echo "START_FROZEN_CONTROL20 $(date -Is)"
timeout --signal=TERM --kill-after=600s 8h "$PYTHON" "$SOURCE/rl/scripts/run_rl_baselines.py" \
  --config "$MAIN" --arm frozen_control --stage evaluate
PHASE=verify_final
"$PYTHON" - "$MAIN" "$AUDIT" <<'VERIFY'
import sys
from pathlib import Path
from roboloop.common import load_yaml, read_json, sha256, write_json

root = Path(load_yaml(sys.argv[1])["output_root"])
audit = Path(sys.argv[2])
before = read_json(audit / "completion_audit.json")
base = root / "ppo/seed20261107"
for target in (base, root / "frozen_control"):
    summary = read_json(target / "final/summary.json")
    assert summary["completed_episodes"] == 20 and summary["required"] == 200
    assert summary["scene_seeds"] == list(range(41000, 41020))
    assert read_json(target / "progress.json")["status"] == "completed"
assert read_json(base / "final_policy.json") == before["final_policy"]
assert sha256(Path(before["checkpoint"]) / "state.pt") == before["checkpoint_state_sha256"]
for name, expected in read_json(Path(before["final_policy"]["path"]) / "identity.json")["files"].items():
    assert sha256(Path(before["final_policy"]["path"]) / name) == expected
write_json(audit / "evaluation_complete.json", dict(
    passed=True, training_checkpoint_unchanged=True, final_policy_unchanged=True,
    ppo_summary=str(base / "final/summary.json"),
    frozen_control_summary=str(root / "frozen_control/final/summary.json")))
print("PAIRED_FINAL20_EVALUATIONS_COMPLETE", flush=True)
VERIFY
PHASE=completed

#!/usr/bin/env bash
set -euo pipefail
ROOT=/workspace/roboloop
PACKAGE="$ROOT/storage/rl/ppo_fleet_lora_success_only_5k_20261109"
SOURCE="$PACKAGE/source"
PYTHON="$ROOT/.venv/bin/python"
CONFIG="$SOURCE/rl/configs/jobs/ppo-lora-success-only-5k-s20261107.yaml"
GPU0=GPU-00000000-0000-0000-0000-d00f94dbf62d
GPU1=GPU-00000000-0000-0000-0000-312588abe91f
PHASE=bootstrap
trap 'CODE=$?; printf "SUCCESS_ONLY_EXIT phase=%s code=%s\n" "$PHASE" "$CODE"; printf "%s\n" "$CODE" > "$PACKAGE/exit_code.txt"' EXIT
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
PHASE=preflight
"$PYTHON" - "$PACKAGE" "$CONFIG" <<'VERIFY'
import subprocess
import sys
from pathlib import Path
from roboloop.common import load_yaml, read_json, sha256
from roboloop_rl.runtime.supervisor import resources

package, config_path = map(Path, sys.argv[1:])
for name, expected in read_json(package / "manifest.json")["files"].items():
    assert sha256(package / name) == expected, f"Frozen artifact changed: {name}"
config = load_yaml(config_path)
assert config["budget"]["training_env_steps_per_run"] == 5000
assert config["lora"]["successful_episodes_only"] is True
assert not config.get("continuation") and not config.get("initial_policy")
assert not Path(config["output_root"]).exists(), "Never reuse previous training output"
assert sha256(Path(config["base_checkpoint"]) / "model.safetensors") == config["base_weight_sha256"]
usage = resources()
assert usage["container_available_gib"] >= config["resources"]["minimum_container_available_gib_to_launch"], usage
assert usage["container_used_gib"] < config["resources"]["stop_owned_workers_at_container_used_gib"], usage
assert usage["filesystem_free_gib"] >= config["resources"]["minimum_filesystem_free_gib"], usage
apps = subprocess.check_output(
    ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
assert not apps.strip(), f"Another GPU workload is present: {apps}"
print("FRESH_BASE_5000_STEPS_SUCCESS_ONLY_LORA_VERIFIED", flush=True)
VERIFY
PHASE=gate_binding
MUJOCO_EGL_DEVICE_ID=$("$PYTHON" "$PACKAGE/support/select_eval_egl.py" "$PACKAGE/gate_binding.json")
export MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA="$PACKAGE/gate_binding.json"
PHASE=isolated_gate
echo "START_ISOLATED_3200_STEP_GATE $(date -Is)"
timeout --signal=TERM --kill-after=600s 4h "$PYTHON" "$SOURCE/rl/scripts/run_rl_baselines.py" \
  --config "$CONFIG" --arm ppo --stage gate
unset MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA
PHASE=main_5000
echo "START_FRESH_MAIN_5000 $(date -Is)"
timeout --signal=TERM --kill-after=600s 8h "$PYTHON" "$SOURCE/rl/scripts/run_rl_baselines.py" \
  --config "$CONFIG" --arm ppo --stage fleet
PHASE=verify_main
"$PYTHON" - "$CONFIG" <<'VERIFY'
import json
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from roboloop.common import load_yaml, read_json, sha256, write_json

root = Path(load_yaml(sys.argv[1])["output_root"])
base = root / "ppo/seed20261107"
progress = read_json(base / "progress.json")
fleet = read_json(base / "fleet_status.json")
assert fleet["status"] == "completed" and not fleet["failures"]
assert fleet["learner_exit_code"] == 0
assert progress["env_steps"] == 5000 and progress["training_finished"]
assert progress["optimizer_calls"]["actor"] > 0 and progress["optimizer_calls"]["critic"] > 0
for index in range(2):
    collector = read_json(base / f"fleet/c{index}/progress.json")
    assert collector["status"] == "completed" and collector["env_steps"] == 2500
reference = read_json(base / "latest_checkpoint.json")
checkpoint = Path(reference["path"])
assert sha256(checkpoint / "receipt.json") == reference["receipt_sha256"]
receipt = read_json(checkpoint / "receipt.json")
assert sha256(checkpoint / "state.pt") == receipt["state_sha256"]
assert receipt["env_steps"] == 5000 and receipt["budget_exhausted"]
metrics = [json.loads(line) for line in
           (base / "learner_metrics.jsonl").read_text().splitlines()]
eligible = sum(row["lora_eligible_decisions"] for row in metrics)
excluded = sum(row["lora_excluded_decisions"] for row in metrics)
assert all(row["lora_success_filter_enabled"] == 1 for row in metrics)
assert eligible + excluded == sum(row["rollout_decisions"] for row in metrics)
final = read_json(base / "final_policy.json")
if eligible == 0:
    assert progress["optimizer_calls"]["lora"] == 0
    initial_lora = load_file(str(base / "policy_snapshots/env_0_update_0/native/lora.safetensors"))
    final_lora = load_file(str(Path(final["path"]) / "native/lora.safetensors"))
    assert initial_lora.keys() == final_lora.keys()
    assert all(torch.equal(initial_lora[key], final_lora[key]) for key in initial_lora)
write_json(root / "training_complete.json", dict(
    passed=True, fresh_base=True, env_steps=5000, isolated_gate_steps_not_used_for_main=3200,
    lora_success_only=True, lora_eligible_decisions=eligible, lora_excluded_decisions=excluded,
    optimizer_calls=progress["optimizer_calls"], final_policy=final,
    checkpoint=str(checkpoint), checkpoint_state_sha256=receipt["state_sha256"]))
print("FRESH_5000_STEP_TRAINING_COMPLETE", flush=True)
VERIFY
PHASE=completed

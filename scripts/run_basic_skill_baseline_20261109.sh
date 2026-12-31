#!/usr/bin/env bash
set -euo pipefail
PHASE="${1:?usage: run_basic_skill_baseline_20261109.sh prepare|evaluate}"
[[ "$PHASE" == "prepare" || "$PHASE" == "evaluate" ]]
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PACKAGE="$ROOT/storage/rl/ppo_fleet_lora_independent_dual_resume_v2_20261108"
SOURCE="$PACKAGE/source"
GPU="${A3_EVAL_GPU:?set A3_EVAL_GPU to a GPU UUID}"
PYTHON="$ROOT/.venv/bin/python"
OUTPUT="$ROOT/storage/benchmarks/a3_basic_skill_baseline_v1_20261109"
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY
unset LIBGL_ALWAYS_SOFTWARE MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA A3_EVAL_INFERENCE_GPU
export NO_PROXY='*' no_proxy='*' PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl A3_EVAL_RENDERER=nvidia
export CUDA_VISIBLE_DEVICES="$GPU" A3_EVAL_GPU="$GPU" A3_EVAL_GPU_LEASE_UUID="$GPU"
export PYTHONPATH="$SOURCE/src:$SOURCE/rl/src:$SOURCE/vendor/a3/src:$SOURCE/vendor/reki:$ROOT/.venv/lib/python3.12/site-packages"
export ROBOLOOP_STORAGE="$ROOT/storage"
source "$ROOT/storage/runtime_deps/nvidia-535.216.01/env.sh"
LOCKS="${A3_LOCKS:?set A3_LOCKS to the shared lease directory}"
[[ -d "$LOCKS" && ! -L "$LOCKS" && -O "$LOCKS" ]]
exec {GPU_FD}>>"$LOCKS/$GPU.lock"
flock --exclusive --nonblock "$GPU_FD"
[[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]]
BINDING="$ROOT/storage/benchmarks/basic_skill_binding_20261109.json"
if [[ "$PHASE" == "prepare" ]]; then
  [[ ! -e "$BINDING" ]]
  MUJOCO_EGL_DEVICE_ID=$("$PYTHON" "$PACKAGE/support/select_eval_egl.py" "$BINDING")
else
  [[ -f "$BINDING" ]]
  MUJOCO_EGL_DEVICE_ID=$("$PYTHON" - "$BINDING" <<'BIND'
import json
import sys
print(json.load(open(sys.argv[1]))["mujoco_egl_device_id"])
BIND
)
fi
export MUJOCO_EGL_DEVICE_ID A3_EVAL_RENDERING_METADATA="$BINDING"
exec "$PYTHON" "$ROOT/scripts/evaluate_basic_skill_cases.py" "$PHASE" --output "$OUTPUT"

#!/usr/bin/env bash
set -euo pipefail
printf 'FLEET_LORA_LAUNCH version=1 argc=%s\n' "$#" >&2
PACKAGE=${1:?package root}
KEY=${2:?cell key}
case "$KEY" in ppo-fleet-lora-s20261107|ppo-fleet-lora-independent-s20261107) ;; *) printf 'Unsupported job: %s\n' "$KEY" >&2; exit 2 ;; esac
SOURCE="$PACKAGE/source"
ROOT=/workspace/roboloop
OUT="$PACKAGE/runs/$KEY"
mkdir -p "$OUT"
exec > >(tee -a "$OUT/container.log") 2>&1
PHASE=bootstrap
trap 'STATUS=$?; printf "GRID_EXIT phase=%s code=%s\n" "$PHASE" "$STATUS" >&2; printf "%s\n" "$STATUS" > "$OUT/exit_code.txt" || true' EXIT
unset http_proxy https_proxy all_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY LIBGL_ALWAYS_SOFTWARE MUJOCO_EGL_DEVICE_ID
export NO_PROXY='*' no_proxy='*' PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl A3_EVAL_RENDERER=nvidia PYTHONFAULTHANDLER=1
export TRITON_CACHE_DIR="/tmp/fleet-triton-$KEY" TORCHINDUCTOR_CACHE_DIR="/tmp/fleet-inductor-$KEY"
export PYTHONPATH="$SOURCE/src:$SOURCE/rl/src:$SOURCE/vendor/a3/src:$SOURCE/vendor/reki:$ROOT/.venv/lib/python3.12/site-packages"
export ROBOLOOP_STORAGE="$OUT/runtime-storage"
mkdir -p "$ROBOLOOP_STORAGE"
PYTHON="$ROOT/.venv/bin/python"
if [[ ! -x "$PYTHON" ]]; then PYTHON=$(command -v python3); fi
PHASE=gpu_binding
mapfile -t GPUS < <(nvidia-smi --query-gpu=uuid --format=csv,noheader)
if [[ ${#GPUS[@]} -ne 1 ]]; then echo 'Expected exactly one allocated physical GPU' >&2; exit 2; fi
export A3_EVAL_GPU="${GPUS[0]}"
export A3_EVAL_GPU_LOCK_DIR=/workspace/a3_dual_arm_sim/parallel_20k_20261028/evals/.gpu_locks
source "$PACKAGE/support/eval_gpu_lock.sh"
acquire_eval_gpu
DRIVER=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)
if [[ "$DRIVER" == '535.216.01' ]]; then source "$ROOT/storage/runtime_deps/nvidia-535.216.01/env.sh"; fi
export _ROBOLOOP_RL_RUNTIME_SOURCED=1
EGL_DEVICE=$("$PYTHON" "$PACKAGE/support/select_eval_egl.py" "$OUT/gpu_binding.json")
export MUJOCO_EGL_DEVICE_ID="$EGL_DEVICE" A3_EVAL_RENDERING_METADATA="$OUT/gpu_binding.json"
PHASE=gate_fleet_evaluate
cd "$SOURCE"
timeout --signal=TERM --kill-after=60s 48h "$PYTHON" "$SOURCE/rl/scripts/run_rl_baselines.py" --config "$SOURCE/rl/configs/jobs/$KEY.yaml" --arm ppo --stage all
PHASE=completed

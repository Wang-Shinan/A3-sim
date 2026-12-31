#!/usr/bin/env bash
set -euo pipefail
umask 077
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
project=$(cd -- "$here/../.." && pwd -P)
runs="$project/storage-qwen3.5/runs"
run="$runs/reki_leap_basic_20261203"
source "$runs/dino_reki_tactile_perception_alignment_20261201/sources/tactile_perception_runtime.sh"
export PYTHONPATH="$here:$runs/dino_reki_tactile_column_start250_20261202/sources:$runs/dino_reki_tactile_balanced_overnight_20261202/sources:$runs/dino_reki_tactile_balanced500_20261201/sources:$PYTHONPATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl A3_EVAL_RENDERER=nvidia
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
mode=${1:?local or cloud}
attempt="$run/workers/$(date -u +%Y%m%dT%H%M%S%N)-$mode"
mkdir -p "$attempt"
archive_dir=/workspace/out/roboloop-reki-paired-86k-validation-20261201
if [[ "$mode" == local ]]; then
    uuid=
    for candidate in $(nvidia-smi --query-gpu=uuid --format=csv,noheader); do
        peer="/tmp/3dvlm-v10-stage/$candidate.lock"
        a3="/workspace/a3_dual_arm_sim/parallel_20k_20261028/evals/.gpu_locks/$candidate.lock"
        [[ -f "$peer" && -f "$a3" ]] || continue
        exec 7<>"$peer" 8<>"$a3"
        if flock -n 7 && flock -n 8 &&
           [[ $(nvidia-smi -i "$candidate" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits) == "0, 0" ]] &&
           [[ -z $(nvidia-smi -i "$candidate" --query-compute-apps=pid --format=csv,noheader) ]]; then
            uuid=$candidate
            break
        fi
        exec 7>&- 8>&-
    done
    [[ -n "$uuid" ]] || { echo "NO_IDLE_LEASE"; exit 75; }
    python=( "$PAIR_PYTHON" )
    export TRITON_CACHE_DIR="/tmp/roboloop-tactile-balanced500-eval-$uuid"
    LEAP_JOB="local-$(hostname)-$$"
elif [[ "$mode" == cloud ]]; then
    uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader)
    [[ "$uuid" =~ ^GPU-[a-f0-9-]{36}$ ]]
    runtime=/workspace/out/roboloop-reki75000-mix-basic-advanced-20261130-r2
    (cd "$runtime" && sha256sum --quiet -c python312.sha256)
    scratch=$(mktemp -d /tmp/roboloop-leap.XXXXXXXX)
    archive=/workspace/out/roboloop-reki55000-advanced20-20261127/site-packages.tar.gz
    cp -- "$archive" "$scratch/site-packages.tar.gz"
    (cd "$scratch" && sha256sum -c --quiet "$archive_dir/site-packages.tar.gz.sha256" && tar -xzf site-packages.tar.gz)
    export PYTHONPATH="$scratch/site-packages:$PYTHONPATH" TRITON_CACHE_DIR="$scratch/triton"
    python=( "$runtime/python312/bin/python3.12" -S )
    LEAP_JOB=$(python3 -c 'import json;print(json.load(open("/workspace/out/roboloop-leap-basic-3591-20261203/create_training_task.response.json"))["Id"])')
else
    exit 64
fi
export LEAP_JOB CUDA_VISIBLE_DEVICES="$uuid" A3_EVAL_GPU_LEASE_UUID="$uuid"
if [[ $(nvidia-smi -i "$uuid" --query-gpu=driver_version --format=csv,noheader) == '535.216.01' ]]; then
    source "$ROBOLOOP_STORAGE/runtime_deps/nvidia-535.216.01/env.sh"
fi
(cd "$archive_dir" && sha256sum --quiet -c graphics.sha256 && sha256sum --quiet -c python-headers.sha256)
export CPATH="$archive_dir/python-headers${CPATH:+:$CPATH}"
export LD_LIBRARY_PATH="$archive_dir/graphics${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
mkdir -p "$TRITON_CACHE_DIR"
echo "LEASE $LEAP_JOB $uuid $attempt"
echo "$LEAP_JOB $uuid" > "$attempt/lease"
device=$("${python[@]}" "$PAIR_BASE/continuation-source/select_eval_egl.py" "$attempt/egl.json")
export MUJOCO_EGL_DEVICE_ID="$device"
"${python[@]}" "$here/pilot.py" --register
pids=()
for rank in 0 1 2 3; do
    "${python[@]}" "$here/pilot.py" --worker "$rank" 4 >"$attempt/rank-$rank.log" 2>&1 &
    pids+=("$!")
done
status=0
for pid in "${pids[@]}"; do
    wait "$pid" || status=1
done
echo "$status" >"$attempt/exit"
exit "$status"

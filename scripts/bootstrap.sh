#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo 'Install uv from https://docs.astral.sh/uv/getting-started/installation/'; exit 1; }
if [ "$(uname -s)" != Linux ]; then echo 'Use Linux/WSL2 for the REKI CUDA runtime.'; exit 1; fi
if ! command -v ffmpeg >/dev/null || ! ldconfig -p 2>/dev/null | grep -q libOSMesa; then
  echo 'System packages: apt-get update && apt-get install -y build-essential ffmpeg libegl1 libgl1 libgles2 libosmesa6'
fi
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python 'torch==2.10.0+cu128' 'torchvision==0.25.0+cu128' --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv/bin/python -c requirements/constraints-cu128.txt \
  -e vendor/reki -e vendor/a3 -e '.[dev]' lerobot==0.5.1 torchcodec==0.10.0 \
  accelerate fire fsspec tqdm av imageio
.venv/bin/roboloop doctor

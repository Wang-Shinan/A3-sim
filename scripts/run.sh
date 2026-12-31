#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
export PYTHONPATH="$ROOT/src:$ROOT/vendor/reki:$ROOT/vendor/a3/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${ROBOLOOP_PYTHON:-python}" -m roboloop.cli "$@"

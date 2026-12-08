#!/usr/bin/env bash
# Start CARLA off-screen, run the combined-grip trials on Town12, stop CARLA.
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; CARLA_DIR="${CARLA_DIR:-$HOME/carla/0.9.16}"
PY="${PY:-$ROOT/.venv/bin/python}"; PORT="${PORT:-20137}"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy"; sleep 60; done
CPID=""; cleanup() { [ -n "$CPID" ] && { kill -TERM -- "-$CPID" 2>/dev/null || true; sleep 5; kill -KILL -- "-$CPID" 2>/dev/null || true; }; }
trap cleanup EXIT
cd "$CARLA_DIR"; setsid ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port="$PORT" >"$ROOT/logs/carla_grip.log" 2>&1 & CPID=$!
cd "$ROOT"
"$PY" -I -c "import sys; sys.path.insert(0, '$ROOT/experiments/stage1'); import carla_io; print('CARLA ready:', carla_io.wait_for_server('127.0.0.1', $PORT))"
"$PY" -I experiments/stage6_grip/grip_trials.py --town Town12 --port "$PORT" ${GRIP_ARGS:-}
echo "GRIP DONE"

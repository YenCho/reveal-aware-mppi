#!/usr/bin/env bash
# Stage 1 on the run host: wait until the GPU is idle, start CARLA, run the
# connection check + calibration, stop CARLA. Safe to leave running with nohup.
#
#   nohup setsid bash ~/mppilot/experiments/stage1/run_stage1.sh >/dev/null 2>&1 &
#   cat ~/mppilot/logs/stage1.status        # waiting | running:<step> | done | failed:<step>
#
# "Idle" = no compute process on the GPU, utilisation <= UTIL_MAX %, no other
# CARLA server, for IDLE_CHECKS consecutive polls POLL seconds apart.
set -uo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CARLA_DIR="${CARLA_DIR:-$HOME/carla/0.9.16}"
PY="${PY:-$ROOT/.venv/bin/python}"
PORT="${PORT:-2000}"
POLL="${POLL:-60}"
IDLE_CHECKS="${IDLE_CHECKS:-10}"
UTIL_MAX="${UTIL_MAX:-10}"
S1="$ROOT/experiments/stage1"
mkdir -p "$ROOT/logs"
LOG="$ROOT/logs/stage1_$(date +%Y%m%d_%H%M%S).log"
STATUS="$ROOT/logs/stage1.status"
exec >>"$LOG" 2>&1

status() { echo "$1" >"$STATUS"; echo "[$(date '+%F %T')] $1"; }

gpu_idle() {
    local apps util carla
    apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | grep -c .)
    util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
    carla=$(pgrep -f CarlaUE4-Linux-Shipping | grep -c .)
    echo "[$(date '+%T')] gpu apps=$apps util=$util% carla=$carla"
    [ "$apps" -eq 0 ] && [ "$util" -le "$UTIL_MAX" ] && [ "$carla" -eq 0 ]
}

status waiting
n=0
while [ "$n" -lt "$IDLE_CHECKS" ]; do
    if gpu_idle; then n=$((n + 1)); else n=0; fi
    [ "$n" -lt "$IDLE_CHECKS" ] && sleep "$POLL"
done

CPID=""
cleanup() {
    if [ -n "$CPID" ]; then
        kill -TERM -- "-$CPID" 2>/dev/null
        for _ in $(seq 20); do pgrep -g "$CPID" >/dev/null || break; sleep 1; done
        kill -KILL -- "-$CPID" 2>/dev/null
        echo "[$(date '+%T')] CARLA stopped"
    fi
}
trap cleanup EXIT

status "running:start_carla"
cd "$CARLA_DIR" || { status "failed:no_carla_dir"; exit 1; }
setsid ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port="$PORT" >"$ROOT/logs/carla_server.log" 2>&1 &
CPID=$!
cd "$ROOT" || exit 1
"$PY" -I -c "import sys; sys.path.insert(0, '$S1'); import carla_io; print('server', carla_io.wait_for_server('localhost', $PORT))" \
    || { status "failed:server_did_not_start"; exit 1; }

run() {  # run <step-name> <args...>
    local name="$1"; shift
    status "running:$name"
    "$PY" -I "$@" || { status "failed:$name"; exit 1; }
}

run calib_Town12 "$S1/calibrate.py" --town Town12 --port "$PORT"
run check_Town13 "$S1/calibrate.py" --town Town13 --port "$PORT" --check-only
status done

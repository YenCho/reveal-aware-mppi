#!/usr/bin/env bash
# Run Stage 2/4 CARLA 0.9.16 subcommands on the remote GPU host.
# Starts an off-screen CARLA 0.9.16 server on PORT, waits for connection,
# runs scripts.stage2.run_stage2 <subcmd> --port "$PORT" ..., and cleanly stops CARLA on exit.
#
# Usage:
#   bash experiments/stage2/run_stage2_carla.sh run-carla --mode dev --resume --controllers b0 b1 l1
#   bash experiments/stage2/run_stage2_carla.sh dev-full --seeds 101 --max-steps 140
#   bash experiments/stage2/run_stage2_carla.sh test-full --candidate l1 --seeds 101 202 303 --max-steps 160
set -euo pipefail

ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
CARLA_DIR="${CARLA_DIR:-$HOME/carla/0.9.16}"
PY="${PY:-$ROOT/.venv/bin/python}"
PORT="${PORT:-20135}"

mkdir -p "$ROOT/logs" "$ROOT/outputs/stage2"

CPID=""
cleanup() {
    if [ -n "$CPID" ]; then
        kill -TERM -- "-$CPID" 2>/dev/null || true
        for _ in $(seq 15); do
            pgrep -g "$CPID" >/dev/null 2>&1 || break
            sleep 1
        done
        kill -KILL -- "-$CPID" 2>/dev/null || true
    fi
}
trap cleanup EXIT

cd "$CARLA_DIR"
setsid ./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port="$PORT" >"$ROOT/logs/carla_stage2.log" 2>&1 &
CPID=$!

cd "$ROOT"
"$PY" -I -c "import sys; sys.path.insert(0, '$ROOT/experiments/stage1'); import carla_io; print('CARLA ready:', carla_io.wait_for_server('127.0.0.1', $PORT))"

export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

MODE="${1:-run-carla}"
shift || true

if [ "$MODE" = "dev-full" ]; then
    "$PY" -m scripts.stage2.run_stage2 label-scenes --mode dev --port "$PORT" --budget-multiplier 4 --resume --out "$ROOT/outputs/stage2"
    "$PY" -m scripts.stage2.run_stage2 run-carla --mode dev --port "$PORT" --resume --controllers b0 b1 l1 --out "$ROOT/outputs/stage2" "$@"
    "$PY" -m scripts.stage2.run_stage2 evaluate-m0 --runs "$ROOT/outputs/stage2/stage2_dev_runs.jsonl" --labels "$ROOT/outputs/stage2/dev_labels.json" --out "$ROOT/outputs/stage2/m0_report.json"
elif [ "$MODE" = "test-full" ]; then
    CAND="${CANDIDATE:-l1}"
    "$PY" -m scripts.stage2.run_stage2 label-scenes --mode test --port "$PORT" --budget-multiplier 4 --resume --out "$ROOT/outputs/stage2"
    "$PY" -m scripts.stage2.run_stage2 run-carla --mode test --port "$PORT" --resume --controllers b1 "$CAND" --seeds 101 202 303 --out "$ROOT/outputs/stage2" "$@"
    "$PY" -m scripts.stage2.run_stage2 evaluate-gates --runs "$ROOT/outputs/stage2/stage2_test_runs.jsonl" --labels "$ROOT/outputs/stage2/test_labels.json" --candidate "$CAND" --baseline b1 --seeds 101 202 303 --out "$ROOT/outputs/stage2/stage4_gate_report.json"
else
    "$PY" -m scripts.stage2.run_stage2 "$MODE" --port "$PORT" "$@"
fi

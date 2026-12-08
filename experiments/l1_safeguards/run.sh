#!/usr/bin/env bash
# L1 safeguard trials: does dead-maneuver recovery / centre margin fire and change outcomes on
# the scenes where L1 failed?  Dev (Town12) failures are the tuning set; the Town13 test
# new-failure runs are a mechanism check only (no test-set claims from these).
# Usage: bash experiments/l1_safeguards/run.sh <tag> <config> [dev|test|both]
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT"
TAG="$1"; CFG="$2"; WHICH="${3:-both}"; EXTRA="${EXTRA:-}"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    echo "GPU busy, waiting..."; sleep 60
done
DEV="${DEV:-dev-h1-020:101 dev-h1-028:101 dev-h1-032:101 dev-h2a-001:101 dev-h2a-005:101 dev-h2a-006:101 dev-h2a-007:101 dev-h2a-011:101 dev-h2a-013:101 dev-h2a-018:101 dev-h2a-019:101 dev-h2a-020:101 dev-h2a-021:101 dev-h2a-022:101 dev-h2a-023:101 dev-h2b-011:101 dev-h2b-019:101 dev-h2b-024:101}"
TEST="${TEST:-test-h1-011:101 test-h1-011:202 test-h1-011:303 test-h1-017:303 test-h1-020:303 test-h1-024:101 test-h1-025:101 test-h1-029:101 test-h1-031:202 test-h1-032:101 test-h1-034:101 test-h1-035:202 test-h1-036:303 test-h2a-026:202 test-h2b-011:303 test-h2b-015:101 test-h2b-024:101 test-h2b-026:101 test-h2b-026:303 test-h2b-029:101 test-h2b-031:202 test-h2b-039:303}"
OUT="$ROOT/outputs/l1_safeguards/$TAG"
if [ "$WHICH" != "test" ]; then
  bash experiments/stage2/run_stage2_carla.sh record-scenes --mode dev --resume --controllers l1 \
      --l1-config "$CFG" $EXTRA --locked-runs "$ROOT/outputs/stage2/stage2_dev_runs.jsonl" --max-steps 140 \
      --out "$OUT/dev" --runs $DEV
fi
if [ "$WHICH" != "dev" ]; then
  bash experiments/stage2/run_stage2_carla.sh record-scenes --mode test --resume --controllers l1 \
      --l1-config "$CFG" $EXTRA --out "$OUT/test" --runs $TEST
fi
echo "SAFEGUARDS $TAG DONE"

#!/usr/bin/env bash
# Round 3: Town12 dev (all 80 scenes, seed 101), B1 and L1, planner-model friction calibrated
# from the combined-grip trials (1.7) vs a same-conditions re-run at the configured 0.95.
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; cd "$ROOT"
RUNS="dev-h1-001:101 dev-h1-002:101 dev-h1-003:101 dev-h1-004:101 dev-h1-005:101 dev-h1-006:101 dev-h1-007:101 dev-h1-008:101 dev-h1-009:101 dev-h1-010:101 dev-h1-011:101 dev-h1-012:101 dev-h1-013:101 dev-h1-014:101 dev-h1-015:101 dev-h1-016:101 dev-h1-017:101 dev-h1-018:101 dev-h1-019:101 dev-h1-020:101 dev-h1-021:101 dev-h1-022:101 dev-h1-023:101 dev-h1-024:101 dev-h1-025:101 dev-h1-026:101 dev-h1-027:101 dev-h1-028:101 dev-h1-029:101 dev-h1-030:101 dev-h1-031:101 dev-h1-032:101 dev-h2a-001:101 dev-h2a-002:101 dev-h2a-003:101 dev-h2a-004:101 dev-h2a-005:101 dev-h2a-006:101 dev-h2a-007:101 dev-h2a-008:101 dev-h2a-009:101 dev-h2a-010:101 dev-h2a-011:101 dev-h2a-012:101 dev-h2a-013:101 dev-h2a-014:101 dev-h2a-015:101 dev-h2a-016:101 dev-h2a-017:101 dev-h2a-018:101 dev-h2a-019:101 dev-h2a-020:101 dev-h2a-021:101 dev-h2a-022:101 dev-h2a-023:101 dev-h2a-024:101 dev-h2b-001:101 dev-h2b-002:101 dev-h2b-003:101 dev-h2b-004:101 dev-h2b-005:101 dev-h2b-006:101 dev-h2b-007:101 dev-h2b-008:101 dev-h2b-009:101 dev-h2b-010:101 dev-h2b-011:101 dev-h2b-012:101 dev-h2b-013:101 dev-h2b-014:101 dev-h2b-015:101 dev-h2b-016:101 dev-h2b-017:101 dev-h2b-018:101 dev-h2b-019:101 dev-h2b-020:101 dev-h2b-021:101 dev-h2b-022:101 dev-h2b-023:101 dev-h2b-024:101"
for spec in "mu170:--vehicle-friction 1.7" "mu095:"; do
  TAG="${spec%%:*}"; EXTRA="${spec#*:}"
  while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy"; sleep 60; done
  bash experiments/stage2/run_stage2_carla.sh record-scenes --mode dev --resume --controllers b1 l1 \
      --l1-config configs/l1.yaml $EXTRA --locked-runs "$ROOT/outputs/stage2/stage2_dev_runs.jsonl" --max-steps 140 \
      --out "$ROOT/outputs/stage6_grip/$TAG" --runs $RUNS
done
echo "ROUND3 DONE"

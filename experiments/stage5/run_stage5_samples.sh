#!/usr/bin/env bash
# Stage 5b (final presentation): re-run the BEV clip scenes and also save every executed
# sampled rollout per cycle (world xy, maneuver mode, valid), for the "dying samples" clips.
# Writes only to outputs/stage5_samples; the locked stage2_test_runs.jsonl is untouched.
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT"

# Shared GPU: wait until no other compute process is on it.
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    echo "GPU busy, waiting..."; sleep 60
done

# Clip scenes first (win1, win2, fail1), then the other seeds of the same scenes as backups
# in case a re-run does not match its locked outcome (CARLA PhysX noise).
RUNS="test-h1-023:303 test-h1-014:202 test-h2b-026:303 test-h1-023:202 test-h1-023:101 test-h1-014:101 test-h2b-026:101"

bash experiments/stage2/run_stage2_carla.sh record-scenes --mode test --resume --camera --samples \
    --controllers b1 l1 --out "$ROOT/outputs/stage5_samples" --runs $RUNS
echo "STAGE5B DONE"

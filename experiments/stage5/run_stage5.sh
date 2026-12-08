#!/usr/bin/env bash
# Stage 5 (final presentation): re-run selected Town13 locked-test scenes with
# per-cycle traces. MEDIA runs also record a top-down camera for BEV clips;
# ANALYSIS runs are trace-only (every B1/L1 pair whose locked outcome differed).
# Writes only to outputs/stage5_media; the locked stage2_test_runs.jsonl is untouched.
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
cd "$ROOT"

# Shared GPU: wait until no other compute process is on it.
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do
    echo "GPU busy, waiting..."; sleep 60
done

MEDIA="test-h1-023:202 test-h1-023:303 test-h1-023:101 test-h1-014:101 test-h1-014:202 test-h1-021:303 test-h1-021:101 test-h1-040:202 test-h1-011:101 test-h2b-026:101 test-h2b-026:303 test-h1-036:303"
ANALYSIS="test-h1-010:101 test-h1-011:202 test-h1-011:303 test-h1-014:303 test-h1-015:101 test-h1-017:101 test-h1-017:202 test-h1-017:303 test-h1-019:202 test-h1-020:303 test-h1-021:202 test-h1-022:101 test-h1-022:202 test-h1-022:303 test-h1-024:101 test-h1-024:303 test-h1-025:101 test-h1-027:101 test-h1-027:202 test-h1-028:101 test-h1-028:202 test-h1-028:303 test-h1-029:101 test-h1-029:303 test-h1-031:202 test-h1-031:303 test-h1-032:101 test-h1-033:101 test-h1-033:303 test-h1-034:101 test-h1-035:202 test-h2a-026:202 test-h2a-026:303 test-h2b-011:303 test-h2b-015:101 test-h2b-017:202 test-h2b-024:101 test-h2b-029:101 test-h2b-031:101 test-h2b-031:202 test-h2b-034:101 test-h2b-034:202 test-h2b-034:303 test-h2b-039:303"

bash experiments/stage2/run_stage2_carla.sh record-scenes --mode test --resume --camera \
    --controllers b1 l1 --out "$ROOT/outputs/stage5_media" --runs $MEDIA
bash experiments/stage2/run_stage2_carla.sh record-scenes --mode test --resume \
    --controllers b1 l1 --out "$ROOT/outputs/stage5_media" --runs $ANALYSIS
echo "STAGE5 DONE"

#!/usr/bin/env bash
# Contrast-clip candidates: dev scenes the friction correction fixed in round 3, recorded with camera
# under both the original (0.95) and corrected (1.7) planner friction. Plus fail1 s303 corrected once more.
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; cd "$ROOT"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy"; sleep 60; done
DEVRUNS="dev-h1-020:101 dev-h1-025:101"
COMMON=(record-scenes --mode dev --resume --camera --samples --controllers l1 --l1-config configs/l1.yaml
        --locked-runs "$ROOT/outputs/stage2/stage2_dev_runs.jsonl" --max-steps 140)
bash experiments/stage2/run_stage2_carla.sh "${COMMON[@]}" --vehicle-friction 1.7 --out "$ROOT/outputs/stage6_grip/media2_mu170" --runs $DEVRUNS
bash experiments/stage2/run_stage2_carla.sh "${COMMON[@]}" --out "$ROOT/outputs/stage6_grip/media2_mu095" --runs $DEVRUNS
bash experiments/stage2/run_stage2_carla.sh record-scenes --mode test --resume --camera --samples --controllers l1 \
    --l1-config configs/l1.yaml --vehicle-friction 1.7 --out "$ROOT/outputs/stage6_grip/media3_mu170" --runs test-h2b-026:303
echo "MEDIA2 DONE"

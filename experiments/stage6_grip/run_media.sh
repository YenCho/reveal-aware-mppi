#!/usr/bin/env bash
# Re-record fail1 (test-h2b-026) L1 with the calibrated planner friction (1.7), with camera + samples,
# for the "original vs hypothesis-2" comparison clip. Mechanism illustration only (test scene).
set -euo pipefail
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"; cd "$ROOT"
while [ -n "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ]; do echo "GPU busy"; sleep 60; done
bash experiments/stage2/run_stage2_carla.sh record-scenes --mode test --resume --camera --samples \
    --controllers l1 --l1-config configs/l1.yaml --vehicle-friction 1.7 \
    --out "$ROOT/outputs/stage6_grip/media_mu170" --runs test-h2b-026:303 test-h2b-026:101
echo "MEDIA DONE"

#!/usr/bin/env bash
# Round 2 (theory T1: model over-estimates grip under combined braking + cornering).
# Lower the planner-model friction so plans and stop proofs keep a grip margin.
# Dev restricted to the three verified-avoidable L1 failures (the other 15 are unresolved scenes).
set -euo pipefail
cd "${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
export DEV="dev-h1-020:101 dev-h1-028:101 dev-h1-032:101"
EXTRA="--vehicle-friction 0.80" bash experiments/l1_safeguards/run.sh f080 configs/l1.yaml both
EXTRA="--vehicle-friction 0.70" bash experiments/l1_safeguards/run.sh f070 configs/l1.yaml both
EXTRA="--vehicle-friction 0.80" bash experiments/l1_safeguards/run.sh rm_f080 configs/l1_recover_margin.yaml both
echo "ROUND2 DONE"

#!/usr/bin/env bash
# Round 1: locked L1 (re-run baseline for PhysX noise), trial A, trial B.
set -euo pipefail
cd "${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
for spec in "base configs/l1.yaml" "recover configs/l1_recover.yaml" "recover_margin configs/l1_recover_margin.yaml"; do
    set -- $spec
    bash experiments/l1_safeguards/run.sh "$1" "$2" both
done
echo "ROUND1 DONE"

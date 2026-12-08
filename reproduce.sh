#!/usr/bin/env bash
# Reproduce the final report's quantitative tables, figures, clips and GIFs with one command.
#
#   bash reproduce.sh           # from the locked logs (in git) + recorded runs (release asset, ~160 MB)
#   bash reproduce.sh --carla   # additionally re-record the clip scenes in CARLA 0.9.16 (GPU, ~1 h)
#
# Environment overrides: PYTHON (interpreter for the venv), RECORDED_RUNS (local path to
# recorded_runs.tar.gz instead of downloading it), RELEASE_URL.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
ROOT="$(pwd)"
RELEASE_URL="${RELEASE_URL:-https://github.com/YenCho/reveal-aware-mppi/releases/download/v1.0.0/recorded_runs.tar.gz}"
RECORDED_SHA256="8a6f1443c2eb14b7ca53776218053ef599d8978937745a43df673963961a0484"
CARLA=0; [ "${1:-}" = "--carla" ] && CARLA=1
step() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
need() { command -v "$1" >/dev/null || { echo "missing required tool: $1 ($2)"; exit 1; }; }

step "1/7  Python environment"
need ffmpeg "renders clips and GIFs"
need c++ "builds the C++17 rollout kernel"
[ -x .venv/bin/python ] || "${PYTHON:-python3}" -m venv .venv
P="$ROOT/.venv/bin/python"
"$P" -m pip install -q --upgrade pip
"$P" -m pip install -q -r requirements.txt
for f in /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf /usr/share/fonts/truetype/nanum/NanumSquareB.ttf; do
  [ -f "$f" ] || { echo "missing font $f (apt install fonts-dejavu fonts-nanum)"; exit 1; }
done

step "2/7  C++ kernel and unit tests"
"$P" scripts/b1/build_kernel.py
"$P" -m pytest -q tests

step "3/7  Gates and M0 decision from the locked logs"
mkdir -p outputs/reproduced
"$P" -m scripts.stage2.run_stage2 evaluate-m0 --runs outputs/stage2/stage2_dev_runs.jsonl \
    --labels outputs/stage2/dev_labels.json --out outputs/reproduced/m0_report.json >/dev/null
for c in l1 l2; do
  "$P" -m scripts.stage2.run_stage2 evaluate-gates --runs outputs/stage2/stage2_test_runs.jsonl \
      --labels outputs/stage2/test_labels.json --candidate "$c" --out "outputs/reproduced/gate_report_$c.json" >/dev/null
done
"$P" tools/print_tables.py

step "4/7  Recorded runs (per-cycle traces and BEV frames)"
if [ ! -f outputs/.recorded_runs_ok ]; then
  ARCHIVE="${RECORDED_RUNS:-outputs/recorded_runs.tar.gz}"
  if [ ! -f "$ARCHIVE" ]; then
    echo "downloading $RELEASE_URL"
    curl -fL --retry 3 -o "$ARCHIVE" "$RELEASE_URL"
  fi
  echo "$RECORDED_SHA256  $ARCHIVE" | sha256sum -c -
  tar -xzf "$ARCHIVE"
  touch outputs/.recorded_runs_ok
fi
if [ "$CARLA" = 1 ]; then
  echo "re-recording the clip scenes in CARLA (needs CARLA 0.9.16 at \$CARLA_DIR and requirements-carla.txt)"
  bash experiments/stage5/run_stage5.sh
fi

step "5/7  Trace analysis, clips and GIFs"
"$P" experiments/stage5/analyze_traces.py --media outputs/stage5_media --out outputs/stage5_media/analysis.json >/dev/null
bash tools/render_clips.sh "$P"

step "6/7  Report figures, numbers and follow-up summaries"
"$P" experiments/stage5/make_figures.py --media outputs/stage5_media --clips presentation/final/media --out design_doc/final_report/fig
"$P" presentation/final/build/make_deck_data.py >/dev/null
"$P" experiments/l1_safeguards/summarize.py outputs/l1_safeguards base recover recover_margin
"$P" experiments/stage6_grip/compare_round3.py outputs/stage6_grip
SCORE_S=0.5 "$P" experiments/stage6_grip/analyze_grip.py experiments/stage6_grip/results/Town12_large | head -5

step "7/7  Optional: report PDF and slide deck"
if command -v tectonic >/dev/null; then
  (cd design_doc/final_report && for r in main_ko main_en; do tectonic -X compile $r.tex >/dev/null && echo "report: design_doc/final_report/$r.pdf"; done)
else echo "tectonic not found: skipped the report PDF (numbers are in design_doc/final_report/numbers.tex)"; fi
if command -v node >/dev/null && command -v npm >/dev/null; then
  (cd presentation/final/build && npm ci --silent >/dev/null && node build_deck.js && node build_deck_en.js)
else echo "node not found: skipped the slide deck"; fi

printf '\nDone. Tables above; GIFs in outputs/gifs/; figures in design_doc/final_report/fig/.\n'

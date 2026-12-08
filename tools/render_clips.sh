#!/usr/bin/env bash
# Render the bird's-eye-view clips (MP4 + GIF + poster) used in the report and slides
# from the recorded runs in outputs/. GIF copies go to outputs/gifs/.
#   bash tools/render_clips.sh [python]
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
P="${1:-python3}"
M=presentation/final/media
mkdir -p "$M" outputs/gifs

poster() {  # frame at 75 % of the clip
  local d; d=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$1.mp4")
  ffmpeg -y -loglevel error -ss "$(awk -v d="$d" 'BEGIN{print d*0.75}')" -i "$1.mp4" -frames:v 1 -q:v 3 "$1_poster.jpg"
}
render() {  # name media-dir [render_bev args...]
  local name=$1 media=$2; shift 2
  "$P" experiments/stage5/render_bev.py --media "$media" --fps 10 --gif --out "$M/$name.mp4" "$@" >/dev/null
  poster "$M/$name"
  cp "$M/$name.gif" outputs/gifs/
  echo "  $M/$name.mp4  (+ .gif, _poster.jpg)"
}

# B1 vs L1 on the locked Town13 scenes used in the report (re-runs that match the locked outcome).
for spec in "win1 h1-023 303" "win2 h1-014 202" "fail1 h2b-026 303"; do
  set -- $spec
  tags=("test-$2_$3_b1" "test-$2_$3_l1")
  render "$1_$2_s$3" outputs/stage5_media --tags "${tags[@]}" --labels "B1 (baseline)" "L1 (ours)"
  render "$1_$2_s$3_graph" outputs/stage5_media --graph --tags "${tags[@]}" --labels "B1 (baseline)" "L1 (ours)"
  render "$1_$2_s$3_graph_en" outputs/stage5_media --graph --lang en --tags "${tags[@]}" --labels "B1 (baseline)" "L1 (ours)"
done

# Follow-up hypothesis 2: original L1 vs L1 with the measured planner-model friction (1.7).
C=outputs/stage6_grip/compare
mkdir -p "$C/frames" "$C/traces" "$C/samples"
ln -sfn "$PWD/outputs/stage5_samples/frames/test-h2b-026_303_l1" "$C/frames/orig_test-h2b-026_303_l1"
ln -sfn "$PWD/outputs/stage6_grip/media3_mu170/frames/test-h2b-026_303_l1" "$C/frames/mu170_test-h2b-026_303_l1"
ln -sf "$PWD/outputs/stage5_samples/traces/test-h2b-026_303_l1.json" "$C/traces/orig_test-h2b-026_303_l1.json"
ln -sf "$PWD/outputs/stage6_grip/media3_mu170/traces/test-h2b-026_303_l1.json" "$C/traces/mu170_test-h2b-026_303_l1.json"
ln -sf "$PWD/outputs/stage5_samples/samples/test-h2b-026_303_l1.npz" "$C/samples/orig_test-h2b-026_303_l1.npz"
ln -sf "$PWD/outputs/stage6_grip/media3_mu170/samples/test-h2b-026_303_l1.npz" "$C/samples/mu170_test-h2b-026_303_l1.npz"
render hyp2_h2b-026_s303_compare "$C" --graph --tags orig_test-h2b-026_303_l1 mu170_test-h2b-026_303_l1 \
    --labels "원래 L1" "보정 L1 (마찰 1.7)"
render hyp2_h2b-026_s303_compare_en "$C" --graph --lang en --tags orig_test-h2b-026_303_l1 mu170_test-h2b-026_303_l1 \
    --labels "Original L1" "Calibrated L1 (friction 1.7)"

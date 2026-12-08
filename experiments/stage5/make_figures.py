"""Static figures for the final report from Stage 5 re-run traces/frames.

  python experiments/stage5/make_figures.py --media outputs/stage5_media --out design_doc/final_report/fig
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image  # noqa: E402

STATUS_HEX = {"OK": "#2E9E5B", "VERIFIED_STOP": "#F2A900", "INFEASIBLE": "#D7263D"}


def load(media: Path, tag: str) -> dict:
    return json.loads((media / "traces" / f"{tag}.json").read_text())


def timeline(media: Path, pair: tuple[str, str], labels: tuple[str, str], out: Path, title: str) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(6.4, 3.0), sharex=True, sharey=True, constrained_layout=True)
    for ax, tag, label in zip(axes, pair, labels):
        doc = load(media, tag)
        cyc = [r for r in doc["trace"] if "status" in r]
        t = [r["step"] * 0.05 for r in cyc]
        v = [r["speed"] for r in cyc]
        ax.plot(t, v, color="#3A4450", lw=1.2, zorder=1)
        ax.scatter(t, v, c=[STATUS_HEX[r["status"]] for r in cyc], s=10, zorder=2)
        rec = doc["record"]
        outcome = ("contact" if rec["contact"] else "road departure" if rec["road_departure"]
                   else "passed" if rec["completed"] else "stopped")
        ax.set_ylabel("speed [m/s]", fontsize=8)
        ax.set_title(f"{label}: {outcome}", fontsize=9, loc="left")
        ax.tick_params(labelsize=7)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="#E3E7EC", lw=0.5)
    axes[-1].set_xlabel("time since start [s] (hazard revealed at 0.1 s)", fontsize=8)
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=s) for s, c in STATUS_HEX.items()]
    fig.legend(handles=handles, fontsize=7, frameon=False, ncol=3, loc="outside upper right")
    fig.suptitle(title, fontsize=9, x=0.02, ha="left")
    fig.savefig(out, dpi=200)
    plt.close(fig)


def stills(clip_dir: Path, names: list[str], out: Path, at_s: float = 4.0) -> None:
    import subprocess
    import tempfile

    tiles = []
    with tempfile.TemporaryDirectory() as tmp:
        for n in names:
            dst = Path(tmp) / f"{n}.png"
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-sseof", "-0.2", "-i", str(clip_dir / f"{n}.mp4"),
                            "-frames:v", "1", str(dst)], check=True)
            tiles.append(Image.open(dst).convert("RGB"))
        w = sum(t.width for t in tiles) + 12 * (len(tiles) - 1)
        h = max(t.height for t in tiles)
        canvas = Image.new("RGB", (w, h), "white")
        x = 0
        for t in tiles:
            canvas.paste(t, (x, 0))
            x += t.width + 12
        canvas.thumbnail((2400, 2400))
        canvas.save(out, quality=88)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--media", default="outputs/stage5_media")
    ap.add_argument("--clips", default="presentation/final/media")
    ap.add_argument("--out", default="design_doc/final_report/fig")
    args = ap.parse_args()
    media, out = Path(args.media), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    timeline(media, ("test-h2b-026_303_b1", "test-h2b-026_303_l1"), ("B1", "L1"),
             out / "timeline_h2b026_s303.pdf", "test-h2b-026, seed 303: planner status per 50 ms cycle")
    timeline(media, ("test-h1-023_303_b1", "test-h1-023_303_l1"), ("B1", "L1"),
             out / "timeline_h1023_s303.pdf", "test-h1-023, seed 303: planner status per 50 ms cycle")
    stills(Path(args.clips), ["win1_h1-023_s303", "win2_h1-014_s202", "fail1_h2b-026_s303"], out / "bev_final_frames.jpg")
    print("figures in", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Compose bird's-eye-view (BEV) comparison clips from `record-scenes` output.

Each recorded run (``outputs/stage5_media/frames/<tag>/`` + ``traces/<tag>.json``)
is overlaid with the planner's per-cycle status trail (OK / VERIFIED_STOP /
INFEASIBLE), the revealed hazard, speed and the final outcome, then runs are
placed side by side (e.g. B1 | L1) into one MP4 (+ optional GIF).

  python experiments/stage5/render_bev.py --media outputs/stage5_media \
      --tags test-h1-021_202_b1 test-h1-021_202_l1 --labels "B1 (baseline)" "L1 (ours)" \
      --out outputs/stage5_media/clips/h1_021_202.mp4 --gif
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile

from PIL import Image, ImageDraw, ImageFont

STATUS_RGB = {"OK": (46, 158, 91), "VERIFIED_STOP": (242, 169, 0), "INFEASIBLE": (215, 38, 61)}
STATUS_SHORT = {"OK": "OK", "VERIFIED_STOP": "VERIFIED_STOP", "INFEASIBLE": "INFEASIBLE"}
FONT_BOLD = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
FONT_KO_BOLD = "/usr/share/fonts/truetype/nanum/NanumSquareB.ttf"
# Maneuver colours for sampled rollouts (kept clear of the status green / amber / red).
MODE_RGB = [(76, 155, 232), (155, 108, 240), (34, 211, 238), (244, 114, 182)]  # keep, brake, left, right
TEXT = {  # on-frame labels; --lang selects the table
    "ko": {"modes": ["직진", "제동", "왼쪽", "오른쪽"], "survivors": "살아남은 후보 수", "quota": "후보 배분",
           "quota_fixed": "후보 배분: 기동별 고정", "dead": "충돌 탈락", "count_x": 150, "bar_x": 92},
    "en": {"modes": ["keep", "brake", "left", "right"], "survivors": "valid samples", "quota": "quota",
           "quota_fixed": "quota: fixed per maneuver", "dead": "collided", "count_x": 140, "bar_x": 80},
}
T = TEXT["ko"]
DEAD_COLLISION_RGB, DEAD_OTHER_RGB = (215, 38, 61), (160, 166, 176)
GRAPH_H = 128


def project(cam: dict, meta: dict, x: float, y: float, z: float) -> tuple[float, float]:
    """World (CARLA, left-handed) point -> pixel for a pitch=-90 heading-up camera."""
    w, h = meta["width"], meta["height"]
    focal = w / (2.0 * math.tan(math.radians(meta["fov"]) / 2.0))
    yaw = math.radians(cam["yaw"])
    dx, dy = x - cam["x"], y - cam["y"]
    fwd = dx * math.cos(yaw) + dy * math.sin(yaw)
    right = -dx * math.sin(yaw) + dy * math.cos(yaw)
    depth = max(1e-3, cam["z"] - z)
    return w / 2.0 + focal * right / depth, h / 2.0 - focal * fwd / depth


def outcome_text(rec: dict) -> tuple[str, tuple]:
    if rec.get("contact"):
        spd = rec.get("speed_at_contact_mps")
        return (f"CONTACT at {spd:.1f} m/s" if spd is not None else "CONTACT"), STATUS_RGB["INFEASIBLE"]
    if rec.get("road_departure"):
        return "ROAD DEPARTURE", STATUS_RGB["INFEASIBLE"]
    if rec.get("completed"):
        return "PASSED HAZARD", STATUS_RGB["OK"]
    return "SAFE STOP (no contact)", STATUS_RGB["OK"]


def load_samples(media: Path, tag: str) -> dict[int, dict] | None:
    """Per-cycle sampled rollouts saved by ``record-scenes --samples`` (or None)."""
    path = media / "samples" / f"{tag}.npz"
    if not path.exists():
        return None
    import numpy as np

    z = np.load(path)
    out, start = {}, 0
    for step, n in zip(z["steps"], z["counts"]):
        sl = slice(start, start + int(n))
        out[int(step)] = {k: z[k][sl] for k in ("xy", "mode", "valid", "collision")}
        start += int(n)
    return out


def valid_counts(trace: list) -> dict[int, int]:
    return {r["step"]: int((r.get("diag") or {}).get("valid_sample_count") or 0) for r in trace if "status" in r}


def draw_samples(dr, cam, meta, z_ref, smp: dict) -> None:
    """Dead rollouts first (thin, faint; red when they hit something), then survivors in maneuver colours."""
    order = sorted(range(len(smp["mode"])), key=lambda k: bool(smp["valid"][k]))
    for k in order:
        pts = [project(cam, meta, float(x), float(y), z_ref) for x, y in smp["xy"][k]]
        if smp["valid"][k]:
            dr.line(pts, fill=MODE_RGB[int(smp["mode"][k])] + (235,), width=3)
        else:
            rgb = DEAD_COLLISION_RGB if smp["collision"][k] else DEAD_OTHER_RGB
            dr.line(pts, fill=rgb + (120 if smp["collision"][k] else 80,), width=2)


def draw_graph(dr, x0, y0, w, h, counts: list[int], cursor: int, ymax: int, quotas: dict | None,
               controller: str, legend: bool, n_frames: int) -> None:
    """Survivor-count line chart with a cursor, plus (L1) the current per-maneuver quota bar."""
    f_t = ImageFont.truetype(FONT_KO_BOLD, 17)
    f_s = ImageFont.truetype(FONT_KO_BOLD, 14)
    f_n = ImageFont.truetype(FONT_BOLD, 26)
    dr.rectangle([x0, y0, x0 + w, y0 + h], fill=(18, 22, 30, 255))
    dr.text((x0 + 12, y0 + 8), T["survivors"], font=f_t, fill=(230, 234, 240, 255))
    cur = counts[min(cursor, len(counts) - 1)] if counts else 0
    dr.text((x0 + T["count_x"], y0 + 0), f"{cur}", font=f_n, fill=(255, 255, 255, 255))
    # same x scale as the status strip above (10 px margins, one slot per shared frame)
    gx0, gx1, gy0, gy1 = x0 + 10, x0 + w - 10, y0 + 40, y0 + h - 34
    dr.line([gx0, gy1, gx1, gy1], fill=(90, 98, 110, 255), width=1)
    seg = (gx1 - gx0) / max(1, n_frames)
    pts = [(gx0 + (k + 0.5) * seg, gy1 - (gy1 - gy0) * min(c, ymax) / ymax) for k, c in enumerate(counts[: cursor + 1])]
    if len(pts) > 1:
        dr.line(pts, fill=(255, 255, 255, 255), width=2)
    if pts:
        px, py = pts[-1]
        dr.ellipse([px - 4, py - 4, px + 4, py + 4], fill=(255, 255, 255, 255))
    # bottom row: maneuver quota bar (L1) or legend
    by = y0 + h - 26
    if quotas:
        total = sum(quotas.values()) or 1
        dr.text((x0 + 12, by + 1), T["quota"], font=f_s, fill=(200, 206, 216, 255))
        bx, bw = x0 + T["bar_x"], w - T["bar_x"] - 12
        cx = bx
        for m, name in enumerate(("keep", "brake", "left", "right")):
            seg = bw * quotas.get(name, 0) / total
            if seg > 0:
                dr.rectangle([cx, by, cx + seg, by + 18], fill=MODE_RGB[m] + (255,))
                if seg > 44:
                    dr.text((cx + 5, by + 1), T["modes"][m], font=f_s, fill=(18, 22, 30, 255))
            cx += seg
    elif controller == "b1":
        dr.text((x0 + 12, by + 1), T["quota_fixed"], font=f_s, fill=(200, 206, 216, 255))
    if legend:
        lx = x0 + w - 12
        for name, rgb in reversed(list(zip(T["modes"], MODE_RGB)) + [(T["dead"], DEAD_COLLISION_RGB)]):
            tw = dr.textlength(name, font=f_s)
            lx -= tw + 22
            dr.rectangle([lx, y0 + 14, lx + 14, y0 + 24], fill=rgb + (255,))
            dr.text((lx + 17, y0 + 9), name, font=f_s, fill=(220, 225, 235, 255))


def render_run(media: Path, tag: str, label: str, out_dir: Path, n_frames: int, hold: int,
               graph_ymax: int = 0, use_samples: bool = False) -> int:
    meta = json.loads((media / "frames" / tag / "camera.json").read_text())
    doc = json.loads((media / "traces" / f"{tag}.json").read_text())
    rec, trace = doc["record"], doc["trace"]
    cycles = {r["step"]: r for r in trace if "status" in r}
    hazard = next((r for r in trace if r.get("event") == "hazard"), None)
    frames = meta["frames"]
    statuses = [cycles[s]["status"] for s in sorted(cycles)]
    vc = valid_counts(trace)
    counts = [vc[s] for s in sorted(vc)]
    samples = load_samples(media, tag) if use_samples else None
    controller = tag.rsplit("_", 1)[-1]

    f_big = ImageFont.truetype(FONT_BOLD, 22)
    f_mid = ImageFont.truetype(FONT_BOLD, 17)
    f_small = ImageFont.truetype(FONT, 14)
    total = max(n_frames, len(frames)) + hold
    trail: list[tuple[dict, str]] = []
    out_text, out_rgb = outcome_text(rec)

    for i in range(total):
        fi = min(i, len(frames) - 1)
        fr = frames[fi]
        if i < len(frames):
            row = cycles.get(fr["step"], {})
            trail.append((fr["ego"], row.get("status", "OK")))
        img = Image.open(media / "frames" / tag / fr["file"]).convert("RGB")
        if graph_ymax:
            canvas = Image.new("RGB", (img.width, img.height + GRAPH_H), (18, 22, 30))
            canvas.paste(img, (0, 0))
            img = canvas
        dr = ImageDraw.Draw(img, "RGBA")
        cam = fr["camera"]
        if samples is not None and i < len(frames) and fr["step"] in samples:
            draw_samples(dr, cam, meta, fr["ego"]["z"], samples[fr["step"]])

        # Status-coloured trail of the ego reference point.
        pts = [(project(cam, meta, e["x"], e["y"], e["z"]), s) for e, s in trail]
        for (p0, _), (p1, s1) in zip(pts, pts[1:]):
            dr.line([p0, p1], fill=STATUS_RGB[s1] + (235,), width=7)

        if hazard is not None and fr["step"] >= hazard["step"]:
            hx, hy = project(cam, meta, hazard["x"], hazard["y"], hazard["z"])
            if -40 < hx < meta["width"] + 40 and -40 < hy < meta["height"] + 40:
                r = 26
                dr.ellipse([hx - r, hy - r, hx + r, hy + r], outline=(215, 38, 61, 255), width=4)
                dr.text((hx + r + 4, hy - 9), "hazard", font=f_mid, fill=(255, 255, 255, 255),
                        stroke_width=3, stroke_fill=(215, 38, 61, 255))

        # Header panel.
        row = cycles.get(fr["step"], {})
        status = row.get("status", "OK")
        dr.rectangle([0, 0, meta["width"], 64], fill=(18, 22, 30, 215))
        dr.text((12, 6), label, font=(ImageFont.truetype(FONT_KO_BOLD, 22) if any("가" <= ch <= "힣" for ch in label) else f_big), fill=(255, 255, 255, 255))
        speed = row.get("speed")
        info = f"t={fr['step'] * 0.05:4.2f}s   v={speed * 3.6:5.1f} km/h" if speed is not None else ""
        dr.text((12, 38), info, font=f_small, fill=(220, 225, 235, 255))
        badge = STATUS_SHORT[status]
        bw = dr.textlength(badge, font=f_mid) + 18
        bx = meta["width"] - bw - 10
        dr.rounded_rectangle([bx, 10, bx + bw, 38], radius=7, fill=STATUS_RGB[status] + (255,))
        dr.text((bx + 9, 13), badge, font=f_mid, fill=(255, 255, 255, 255))

        # Status timeline strip with a cursor.
        y0 = meta["height"] - 26
        dr.rectangle([0, y0 - 6, meta["width"], meta["height"]], fill=(18, 22, 30, 215))
        n = max(1, n_frames)
        seg = (meta["width"] - 20) / n
        for k, s in enumerate(statuses):
            dr.rectangle([10 + k * seg, y0, 10 + (k + 1) * seg, y0 + 14], fill=STATUS_RGB[s] + (255,))
        cx = 10 + min(fi + 1, n) * seg
        dr.rectangle([cx - 1, y0 - 5, cx + 1, y0 + 19], fill=(255, 255, 255, 255))

        if graph_ymax:
            k = sorted(vc).index(fr["step"]) if fr["step"] in vc else len(counts) - 1
            quotas = (cycles.get(fr["step"], {}).get("l1") or {}).get("quotas")
            draw_graph(dr, 0, meta["height"], meta["width"], GRAPH_H, counts, k, graph_ymax, quotas,
                       controller, legend=samples is not None, n_frames=n_frames)

        if i >= len(frames) - 1:
            tw = dr.textlength(out_text, font=f_big) + 28
            x0 = (meta["width"] - tw) / 2
            ym = meta["height"] * 0.42
            dr.rounded_rectangle([x0, ym, x0 + tw, ym + 44], radius=10, fill=out_rgb + (240,))
            dr.text((x0 + 14, ym + 9), out_text, font=f_big, fill=(255, 255, 255, 255))
        img.save(out_dir / f"{i:05d}.png")
    return total


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--media", default="outputs/stage5_media")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--labels", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=float, default=20.0, help="20 = real time (one frame per 50 ms cycle)")
    ap.add_argument("--hold-s", type=float, default=1.5)
    ap.add_argument("--gif", action="store_true")
    ap.add_argument("--gif-width", type=int, default=720)
    ap.add_argument("--graph", action="store_true", help="add a survivor-count graph (+ L1 quota bar) under each panel")
    ap.add_argument("--samples", action="store_true", help="overlay sampled rollouts from <media>/samples/<tag>.npz")
    ap.add_argument("--lang", choices=sorted(TEXT), default="ko", help="language of the on-frame labels")
    args = ap.parse_args()
    global T
    T = TEXT[args.lang]
    if len(args.tags) != len(args.labels):
        raise SystemExit("--tags and --labels must have the same length")

    media = Path(args.media)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    n_frames = max(len(json.loads((media / "frames" / t / "camera.json").read_text())["frames"]) for t in args.tags)
    hold = int(round(args.hold_s * args.fps))
    ymax = 0
    if args.graph:
        allc = sorted(c for t in args.tags
                      for c in valid_counts(json.loads((media / "traces" / f"{t}.json").read_text())["trace"]).values())
        ymax = max(4, int(allc[int(0.95 * (len(allc) - 1))] * 1.2)) if allc else 4  # p95, spikes clip
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        totals = []
        for k, (tag, label) in enumerate(zip(args.tags, args.labels)):
            d = tmp / f"p{k}"
            d.mkdir()
            totals.append(render_run(media, tag, label, d, n_frames, hold, graph_ymax=ymax, use_samples=args.samples))
        # Pad shorter panels by repeating their final frame.
        total = max(totals)
        for k, t in enumerate(totals):
            last = tmp / f"p{k}" / f"{t - 1:05d}.png"
            for i in range(t, total):
                shutil.copy(last, tmp / f"p{k}" / f"{i:05d}.png")
        inputs = []
        for k in range(len(args.tags)):
            inputs += ["-framerate", str(args.fps), "-i", str(tmp / f"p{k}" / "%05d.png")]
        n = len(args.tags)
        gap = "".join(f"[{k}:v]pad=iw+8:ih:0:0:color=white[v{k}];" for k in range(n - 1))
        chain = "".join(f"[v{k}]" for k in range(n - 1)) + f"[{n - 1}:v]"
        filt = f"{gap}{chain}hstack=inputs={n}[out]" if n > 1 else "[0:v]copy[out]"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *inputs, "-filter_complex", filt, "-map", "[out]",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart",
                        str(out)], check=True)
        if args.gif:
            gif = out.with_suffix(".gif")
            pal = tmp / "pal.png"
            scale = f"fps=10,scale={args.gif_width}:-1:flags=lanczos"
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-vf",
                            f"{scale},palettegen=stats_mode=diff", str(pal)], check=True)
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(out), "-i", str(pal),
                            "-lavfi", f"{scale}[x];[x][1:v]paletteuse=dither=bayer:bayer_scale=4", str(gif)],
                           check=True)
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

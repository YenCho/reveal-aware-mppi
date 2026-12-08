"""Hypothesis A: CV prediction error per family. See PROTOCOL.md section 1.

usage: python -I hyp_a.py --data <repo>/data --out <repo>/experiments/realdata/results
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cv_error import cluster_bootstrap_quantile, cv_errors  # noqa: E402
import datasets as ds  # noqa: E402

FPS = 25.0
HORIZONS = np.arange(1, 63)          # 0.04 .. 2.48 s
K1S = 25                             # index of 1.0 s is K1S - 1
STRIDE = 25
THRESH = 0.5
BACK = 5                             # backward-difference window (0.2 s)
EDGE = 25                            # sensitivity: drop origins within 1 s of a track end


def family_tracks(family: str, data: Path):
    if family == "H1":
        for csv in ds.highd_recordings(data / "highD"):
            yield from ds.highd_tracks(csv)
    else:
        yield from ds.exid_family_tracks(family, data / "exiD")


def collect(family: str, data: Path):
    euc, lonlat, back_euc, rec, track, cls, lc, interior, strict = [], [], [], [], [], [], [], [], []
    for t in family_tracks(family, data):
        o, e = cv_errors(t["pos"], t["vel"], FPS, HORIZONS, STRIDE)
        if o.size == 0:
            continue
        euc.append(e[:, :, 2])
        lonlat.append(e[:, K1S - 1, :2])
        # sensitivity: velocity from past positions only (origins with >= BACK frames of history)
        vb = np.full_like(t["vel"], np.nan)
        vb[BACK:] = (t["pos"][BACK:] - t["pos"][:-BACK]) * FPS / BACK
        ob = o[o >= BACK]
        if ob.size:
            pred = t["pos"][ob] + vb[ob] * (K1S / FPS)
            be = np.full(o.size, np.nan, np.float32)
            be[o >= BACK] = np.linalg.norm(t["pos"][ob + K1S] - pred, axis=1)
        else:
            be = np.full(o.size, np.nan, np.float32)
        back_euc.append(be)
        n = o.size
        # origins whose whole look-ahead window stays >= EDGE frames from both track ends
        interior.append((o >= EDGE) & (o + HORIZONS.max() <= len(t["pos"]) - 1 - EDGE))
        rec += [t["rec"]] * n
        track += [f'{t["rec"]}/{t["track"]}'] * n
        cls += [t["cls"]] * n
        lc += [t.get("lane_changes", -1)] * n
        strict += [1 if t.get("strict_ramp") else (0 if "strict_ramp" in t else -1)] * n
    return {
        "euc": np.concatenate(euc), "lonlat": np.concatenate(lonlat),
        "back_euc": np.concatenate(back_euc), "rec": np.array(rec),
        "track": np.array(track), "cls": np.array(cls), "lc": np.array(lc),
        "interior": np.concatenate(interior), "strict": np.array(strict),
    }


def q(x, p):
    x = x[~np.isnan(x)]
    return float(np.quantile(x, p)) if x.size else float("nan")


def summarise(family: str, d: dict):
    e1 = d["euc"][:, K1S - 1]
    lo, hi = cluster_bootstrap_quantile(e1, d["rec"], 0.95)
    p95 = q(e1, 0.95)
    curve_t = HORIZONS / FPS
    curve = np.quantile(d["euc"], 0.95, axis=0)
    steps = np.arange(1, 51) * 0.05                       # planner steps to 2.5 s
    step_curve = np.interp(steps, curve_t, curve)
    slope = (curve[-1] - curve[-2]) / (curve_t[-1] - curve_t[-2])
    step_curve[steps > curve_t[-1]] = curve[-1] + slope * (steps[steps > curve_t[-1]] - curve_t[-1])

    def sub(mask):
        return {"n_origins": int(mask.sum()),
                "n_tracks": int(np.unique(d["track"][mask]).size),
                "p50": q(e1[mask], 0.5), "p95": q(e1[mask], 0.95), "p99": q(e1[mask], 0.99)}

    out = {
        "family": family,
        "n_recordings": int(np.unique(d["rec"]).size),
        "n_tracks": int(np.unique(d["track"]).size),
        "n_origins": int(e1.size),
        "euclid_1s": {"p50": q(e1, 0.5), "p90": q(e1, 0.9), "p95": p95,
                      "p95_ci95_cluster_by_recording": [lo, hi], "p99": q(e1, 0.99)},
        "lon_abs_1s": {"p50": q(np.abs(d["lonlat"][:, 0]), 0.5), "p95": q(np.abs(d["lonlat"][:, 0]), 0.95)},
        "lat_abs_1s": {"p50": q(np.abs(d["lonlat"][:, 1]), 0.5), "p95": q(np.abs(d["lonlat"][:, 1]), 0.95)},
        "decision": {"threshold_m": THRESH, "hypothesis_A_holds": bool(p95 <= THRESH)},
        "sensitivity_backward_velocity_euclid_1s": {"p95": q(d["back_euc"], 0.95)},
        # added after the first run (PROTOCOL.md change log 1): track ends carry position artefacts
        "sensitivity_trim_track_edges_1s": {
            "n_origins": int(d["interior"].sum()),
            "euclid_1s_p95": q(e1[d["interior"]], 0.95),
            "p95_curve": {f"{h / FPS:.2f}": float(v) for h, v in
                          zip(HORIZONS, np.quantile(d["euc"][d["interior"]], 0.95, axis=0)) if h % 5 == 0},
        },
        "by_class": {c: sub(d["cls"] == c) for c in np.unique(d["cls"])},
        "p95_euclid_per_planner_step": {f"{s:.2f}": float(v) for s, v in zip(steps, step_curve)},
    }
    if (d["lc"] >= 0).any():
        out["by_lane_changes"] = {"lane_keeping": sub(d["lc"] == 0), "lane_changing": sub(d["lc"] > 0)}
    if (d["strict"] >= 0).any():
        out["sensitivity_strict_ramp_1s"] = sub(d["strict"] == 1)
    return out, curve_t, curve


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", default="H1,H2a,H2b")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    results, curves = {}, {}
    for fam in a.families.split(","):
        d = collect(fam, a.data)
        results[fam], *curves[fam] = summarise(fam, d)
        r = results[fam]
        print(f'{fam}: tracks={r["n_tracks"]} origins={r["n_origins"]} '
              f'p95@1s={r["euclid_1s"]["p95"]:.3f} m CI={r["euclid_1s"]["p95_ci95_cluster_by_recording"]} '
              f'holds={r["decision"]["hypothesis_A_holds"]}', flush=True)
    (a.out / "hyp_a.json").write_text(json.dumps(results, indent=2))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for fam, (t, c) in curves.items():
        ax.plot(t, c, label=fam)
    ax.axhline(THRESH, color="grey", ls="--", lw=1)
    ax.axvline(1.0, color="grey", ls=":", lw=1)
    ax.set_xlabel("prediction horizon [s]")
    ax.set_ylabel("p95 CV error (Euclidean) [m]")
    ax.legend()
    fig.tight_layout()
    fig.savefig(a.out / "hyp_a_p95_curve.png", dpi=150)


if __name__ == "__main__":
    main()

"""Adjacent-traffic speed and gap ranges. See PROTOCOL.md section 2.

usage: python -I traffic_ranges.py --data <repo>/data --out <results dir> [--families H1]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import datasets as ds  # noqa: E402

STRIDE = 25
BANDS = {"H1": (20.0, 30.0), "H2a": (10.0, 25.0), "H2b": (10.0, 25.0)}
PCTS = [1, 5, 25, 50, 75, 95, 99]


def highd_samples():
    """One row per track per second: speed, dhw, thw, lane flow speed."""
    out = []
    for csv in ds.highd_recordings_csv():
        df = pd.read_csv(csv, usecols=["frame", "id", "xVelocity", "yVelocity", "dhw", "thw", "laneId"])
        df["speed"] = np.hypot(df["xVelocity"], df["yVelocity"])
        df["flow"] = df.groupby(["frame", "laneId"])["speed"].transform("median")
        first = df.groupby("id")["frame"].transform("min")
        s = df[(df["frame"] - first) % STRIDE == 0]
        out.append(s[["speed", "dhw", "thw", "flow"]].assign(rec=csv.name[:2]))
    return pd.concat(out, ignore_index=True)


def summarise(s: pd.DataFrame, band):
    lo, hi = band
    s = s[(s["flow"] >= lo) & (s["flow"] <= hi)]
    led = s[s["dhw"] > 0]

    def pct(x):
        return {f"p{p}": float(np.percentile(x, p)) for p in PCTS}

    return {
        "flow_band_mps": [lo, hi],
        "n_samples": int(len(s)), "n_samples_with_leader": int(len(led)),
        "speed_mps": pct(s["speed"]),
        "dhw_m": pct(led["dhw"]),
        "thw_s": pct(led["thw"][led["thw"] > 0]),
        "proposed_range": {
            "speed_mps": [float(np.percentile(s["speed"], 5)), float(np.percentile(s["speed"], 95))],
            "dhw_m": [float(np.percentile(led["dhw"], 5)), float(np.percentile(led["dhw"], 95))],
            "thw_s": [float(np.percentile(led["thw"][led["thw"] > 0], 5)),
                      float(np.percentile(led["thw"][led["thw"] > 0], 95))],
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--families", default="H1,H2a,H2b")
    a = ap.parse_args()
    ds.DATA = a.data
    res = {}
    for fam in a.families.split(","):
        s = highd_samples() if fam == "H1" else ds.exid_traffic_samples(fam, STRIDE)
        res[fam] = summarise(s, BANDS[fam])
        print(fam, json.dumps(res[fam]["proposed_range"]), flush=True)
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "traffic_ranges.json").write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

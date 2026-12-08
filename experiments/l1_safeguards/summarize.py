"""Summarise L1 safeguard trials: outcomes, whether each safeguard fired, INFEASIBLE streaks.

  python experiments/l1_safeguards/summarize.py outputs/l1_safeguards base recover recover_margin
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def run_stats(doc: dict) -> dict:
    rec, trace = doc["record"], [r for r in doc["trace"] if "status" in r]
    resets = sum(1 for r in trace if (r.get("l1") or {}).get("dead_mode_resets"))
    margin = [(r.get("l1") or {}).get("centre_margin") or {} for r in trace]
    tempered = sum(1 for m in margin if m.get("tempered"))
    clamped = sum(1 for m in margin if m.get("lateral_clamped"))
    streak = best = 0
    for r in trace:
        streak = streak + 1 if r["status"] == "INFEASIBLE" else 0
        best = max(best, streak)
    yaws = [r["ego"]["yaw"] for r in trace]
    dyaw = max((abs(((y - yaws[0] + 180) % 360) - 180) for y in yaws), default=0.0)
    fail = rec["contact"] or rec["road_departure"]
    return {"fail": fail, "dep": rec["road_departure"], "contact": rec["contact"], "comp": rec["completed"],
            "resets": resets, "tempered": tempered, "clamped": clamped, "inf_streak": best,
            "max_dyaw": dyaw, "p99": rec.get("latency_p99_ms")}


def main() -> int:
    root, tags = Path(sys.argv[1]), sys.argv[2:]
    data = {}
    for tag in tags:
        for split in ("dev", "test"):
            d = root / tag / split / "traces"
            for f in sorted(d.glob("*.json")) if d.exists() else []:
                key = (split, f.stem.rsplit("_", 1)[0])
                data.setdefault(key, {})[tag] = run_stats(json.loads(f.read_text()))
    for split in ("dev", "test"):
        keys = sorted(k for k in data if k[0] == split)
        if not keys:
            continue
        print(f"\n== {split}: {len(keys)} runs (locked L1 failed all of them) ==")
        print(f"{'tag':16s} fails  dep  contact  comp  runs_with_reset  tempered_cyc  clamped_cyc  med_inf_streak  med_max_dyaw  max_p99")
        for tag in tags:
            rows = [data[k][tag] for k in keys if tag in data[k]]
            if not rows:
                continue
            med = lambda xs: sorted(xs)[len(xs) // 2]
            print(f"{tag:16s} {sum(r['fail'] for r in rows):3d}/{len(rows):<3d}{sum(r['dep'] for r in rows):4d}"
                  f"{sum(r['contact'] for r in rows):8d}{sum(r['comp'] for r in rows):6d}"
                  f"{sum(r['resets'] > 0 for r in rows):12d}{sum(r['tempered'] for r in rows):16d}"
                  f"{sum(r['clamped'] for r in rows):13d}{med([r['inf_streak'] for r in rows]):14d}"
                  f"{med([r['max_dyaw'] for r in rows]):14.1f}{max(r['p99'] or 0 for r in rows):11.1f}")
        # per-run flips relative to the first tag (re-run baseline)
        base = tags[0]
        for tag in tags[1:]:
            fixed = [k[1] for k in keys if base in data[k] and tag in data[k] and data[k][base]["fail"] and not data[k][tag]["fail"]]
            broke = [k[1] for k in keys if base in data[k] and tag in data[k] and not data[k][base]["fail"] and data[k][tag]["fail"]]
            print(f"  {tag} vs {base}: fixed {len(fixed)} {fixed}  newly failed {len(broke)} {broke}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

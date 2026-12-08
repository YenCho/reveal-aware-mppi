"""Round 3 summary: B1/L1 on Town12 dev, friction 1.7 vs same-conditions re-run (0.95) vs locked.

  python experiments/stage6_grip/compare_round3.py [outputs/stage6_grip]
"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
base = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs" / "stage6_grip"
labels = json.load(open(ROOT / "outputs/stage2/dev_labels.json"))
avoid = lambda s: (lambda L: (L.get("label") if isinstance(L, dict) else L))(labels.get(s)) == "verified_avoidable"


def load_tag(tag):
    out = {}
    for f in glob.glob(str(base / tag / "traces" / "*.json")):
        r = json.load(open(f))["record"]
        out[(r["scene_id"], r["controller"])] = r
    return out


locked = {}
for line in open(ROOT / "outputs/stage2/stage2_dev_runs.jsonl"):
    r = json.loads(line)
    locked[(r["scene_id"], r["controller"])] = r
sets = {"locked(0.95)": locked, "rerun 0.95": load_tag("mu095"), "mu 1.7": load_tag("mu170")}
common = None
for d in sets.values():
    keys = {k for k in d if k[1] in ("b1", "l1")}
    common = keys if common is None else common & keys
print(f"runs present in all sets: {len(common)}")
fam = lambda s: s.split("-")[1]
for name, d in sets.items():
    for c in ("b1", "l1"):
        rows = [d[k] for k in sorted(common) if k[1] == c]
        agg = defaultdict(lambda: [0, 0, 0, 0])
        for r in rows:
            for key in (fam(r["scene_id"]), "all", "avoid" if avoid(r["scene_id"]) else None):
                if key is None:
                    continue
                a = agg[key]
                a[0] += 1; a[1] += bool(r["contact"]); a[2] += bool(r["road_departure"]); a[3] += bool(r["completed"])
        p99 = max((r["latency_p99_ms"] for r in rows), default=0)
        print(f"{name:13s} {c}: " + "  ".join(f"{k}: n{a[0]} contact {a[1]} dep {a[2]} comp {a[3]}"
                                              for k, a in sorted(agg.items())) + f"  max p99 {p99:.0f} ms")
# paired changes vs rerun
for c in ("b1", "l1"):
    bad = lambda r: r["contact"] or r["road_departure"]
    fixed = [k[0] for k in sorted(common) if k[1] == c and bad(sets["rerun 0.95"][k]) and not bad(sets["mu 1.7"][k])]
    broke = [k[0] for k in sorted(common) if k[1] == c and not bad(sets["rerun 0.95"][k]) and bad(sets["mu 1.7"][k])]
    print(f"{c} mu1.7 vs rerun: fixed {len(fixed)} {fixed}\n{'':4s}newly failed {len(broke)} {broke}")

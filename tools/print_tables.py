"""Print the report's quantitative table from the locked Town13 logs and check the re-computed
gate reports / M0 decision against the locked copies in outputs/stage2/."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCK, REP = ROOT / "outputs" / "stage2", ROOT / "outputs" / "reproduced"

checks = [("m0_report.json", "m0_report.json"), ("stage4_gate_report.json", "gate_report_l1.json"),
          ("stage4_l2_gate_report.json", "gate_report_l2.json")]
ok = True
for locked, rep in checks:
    same = json.loads((LOCK / locked).read_text()) == json.loads((REP / rep).read_text())
    ok &= same
    print(f"{'MATCH' if same else 'DIFFERENT':9s} outputs/reproduced/{rep}  vs  outputs/stage2/{locked}")

runs = [json.loads(line) for line in open(LOCK / "stage2_test_runs.jsonl")]
labels = json.loads((LOCK / "test_labels.json").read_text())
lab = lambda s: (labels[s]["label"] if isinstance(labels.get(s), dict) else labels.get(s))
gates = {"l1": json.loads((REP / "gate_report_l1.json").read_text())["families"],
         "l2": json.loads((REP / "gate_report_l2.json").read_text())["families"]}
names = {"contact_gate_passed": "contact", "road_departure_gate_passed": "departure",
         "completion_gate_passed": "completion", "latency_gate_passed": "latency"}
print(f"\nTown13 locked test: {len({r['scene_id'] for r in runs})} scenes x seeds "
      f"{sorted({r['seed'] for r in runs})}, {len(runs)} runs")
print(f"{'family':6s} {'ctrl':4s} {'avoid.contact':>13s} {'sign W/L/T (p)':>16s} {'departure':>9s} {'complete':>8s} "
      f"{'p50/p99 ms':>14s}  failed gates")
for fam in ("H1", "H2a", "H2b"):
    avoid = {r["scene_id"] for r in runs if r["family"] == fam and lab(r["scene_id"]) == "verified_avoidable"}
    for c in ("b1", "l1", "l2"):
        rs = [r for r in runs if r["family"] == fam and r["controller"] == c]
        lat = np.concatenate([r["cycle_latencies_ms"] for r in rs])
        g = gates.get(c, {}).get(fam)
        sign = "--" if g is None else "{wins}/{losses}/{ties} ({p_value_one_sided:.2f})".format(**g["contact_sign_test"])
        failed = "baseline" if g is None else (", ".join(v for k, v in names.items() if not g[k]) or "none")
        print(f"{fam:6s} {c:4s} {sum(bool(r['contact']) for r in rs if r['scene_id'] in avoid):13d} {sign:>16s} "
              f"{sum(bool(r['road_departure']) for r in rs):9d} {sum(bool(r['completed']) for r in rs):8d} "
              f"{np.percentile(lat, 50):6.2f}/{np.percentile(lat, 99):6.2f}  {failed}")
    print(f"{'':6s} verified-avoidable scenes: {len(avoid)}/40")
dec = json.loads((REP / "gate_report_l1.json").read_text())["decision"]
print(f"\ndecision: {dec}")
sys.exit(0 if ok else 1)

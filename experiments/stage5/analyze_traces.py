"""Stage 5 failure analysis over per-cycle traces from `record-scenes`.

Questions (all paired B1 vs L1 on the same Town13 scene/seed):
  Q1  Why does a run fall into a long INFEASIBLE streak? For every INFEASIBLE
      cycle we classify the planner's own reason: deadline, stop proof
      attempted-but-failed, or stop proof not attempted (budget / time reserve).
  Q2  What state is the vehicle in when the final streak starts? speed and
      heading change since the reveal (a proxy for "turned away from the lane").
  Q3  Which manoeuvre did the controller execute in its OK cycles before the
      streak (keep / brake / left / right)?
  Q4  Does departure require a long streak? (locked data: no run with <20
      INFEASIBLE cycles departed; checked again on re-runs.)

  python experiments/stage5/analyze_traces.py --media outputs/stage5_media \
      --out outputs/stage5_media/analysis.json
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median


def classify_infeasible(row: dict) -> str:
    d = row.get("diag", {})
    if row.get("deadline_missed") or d.get("reason") == "deadline":
        return "deadline"
    outcome = d.get("stop_validation_outcome")
    if outcome == "failed":
        return "stop_proof_failed"
    if outcome == "not_attempted":
        why = d.get("stop_validation_not_attempted_reason") or "budget"
        return f"stop_proof_not_attempted:{why}"
    return f"other:{d.get('reason')}"


def final_streak(cycles: list[dict]) -> tuple[int, int]:
    """(start index, length) of the trailing run of INFEASIBLE cycles."""
    n = 0
    for r in reversed(cycles):
        if r["status"] != "INFEASIBLE":
            break
        n += 1
    return len(cycles) - n, n


def longest_streak(cycles: list[dict]) -> int:
    best = cur = 0
    for r in cycles:
        cur = cur + 1 if r["status"] == "INFEASIBLE" else 0
        best = max(best, cur)
    return best


BRAKE_MPS2 = 7.72      # harness full-brake deceleration (Stage 2 Lincoln profile)
LATENCY_S = 0.10       # actuation delay used in the design doc's key cases


def stopping_distance(v: float) -> float:
    return v * LATENCY_S + v * v / (2.0 * BRAKE_MPS2)


def hazard_gap(row: dict, hazard: dict | None) -> float | None:
    if hazard is None:
        return None
    e = row["ego"]
    return round(((e["x"] - hazard["x"]) ** 2 + (e["y"] - hazard["y"]) ** 2) ** 0.5, 2)


def yaw_delta(a: float, b: float) -> float:
    return abs((a - b + 180.0) % 360.0 - 180.0)


def analyse_run(doc: dict) -> dict:
    rec = doc["record"]
    cycles = [r for r in doc["trace"] if "status" in r]
    hazard = next((r for r in doc["trace"] if r.get("event") == "hazard"), None)
    reveal = hazard["step"] if hazard else 2
    yaw0 = next((r["ego"]["yaw"] for r in cycles if r["step"] >= reveal), cycles[0]["ego"]["yaw"])
    start, length = final_streak(cycles)
    reasons = Counter(classify_infeasible(r) for r in cycles if r["status"] == "INFEASIBLE")
    streak_reasons = Counter(classify_infeasible(r) for r in cycles[start:])
    ok_modes = Counter((r.get("diag", {}).get("selected_mode") or "?") for r in cycles[reveal:start]
                       if r["status"] == "OK")
    at = cycles[start] if length and start < len(cycles) else None
    max_yaw = max((yaw_delta(r["ego"]["yaw"], yaw0) for r in cycles[reveal:]), default=0.0)
    first_non_ok = next((r for r in cycles[reveal:] if r["status"] != "OK"), None)
    first_vs = next((r for r in cycles[reveal:] if r["status"] == "VERIFIED_STOP"), None)
    speed_1s = next((r["speed"] for r in cycles if r["step"] >= reveal + 20), None)
    l1_reset = sum(1 for r in cycles if r.get("l1", {}).get("reasons"))
    vs_attempts = Counter(r.get("diag", {}).get("stop_validation_outcome") for r in cycles
                          if r["status"] in ("VERIFIED_STOP", "INFEASIBLE"))
    if rec.get("contact"):
        outcome = "contact"
    elif rec.get("road_departure"):
        outcome = "departure"
    elif rec.get("completed"):
        outcome = "passed"
    else:
        outcome = "stopped"
    return {
        "scene_id": rec["scene_id"], "seed": rec["seed"], "controller": rec["controller"],
        "family": rec["family"], "outcome": outcome, "locked_outcome_match": rec.get("locked_outcome_match"),
        "status_counts": rec["status_counts"], "cycles": len(cycles),
        "infeasible_reasons": dict(reasons),
        "final_streak_len": length, "longest_streak": longest_streak(cycles),
        "final_streak_reasons": dict(streak_reasons),
        "streak_start_speed_mps": None if at is None else at["speed"],
        "streak_start_yaw_change_deg": None if at is None else round(yaw_delta(at["ego"]["yaw"], yaw0), 1),
        "max_yaw_change_deg": round(max_yaw, 1),
        "reveal_speed_mps": next((r["speed"] for r in cycles if r["step"] >= reveal), None),
        "speed_1s_after_reveal_mps": speed_1s,
        "streak_start_hazard_gap_m": None if at is None else hazard_gap(at, hazard),
        "streak_start_stopping_distance_m": None if at is None else round(stopping_distance(at["speed"]), 2),
        "first_non_ok_step_after_reveal": None if first_non_ok is None else first_non_ok["step"] - reveal,
        "first_verified_stop_step_after_reveal": None if first_vs is None else first_vs["step"] - reveal,
        "ok_selected_modes_before_streak": dict(ok_modes),
        "l1_reset_cycles": l1_reset,
        "stop_proof_outcomes": {str(k): v for k, v in vs_attempts.items()},
    }


def summarise(runs: list[dict]) -> dict:
    out: dict = {}
    by_ctrl: dict[str, list[dict]] = defaultdict(list)
    for r in runs:
        by_ctrl[r["controller"]].append(r)
    for ctrl, rs in sorted(by_ctrl.items()):
        reasons = Counter()
        for r in rs:
            reasons.update(r["infeasible_reasons"])
        dep = [r for r in rs if r["outcome"] == "departure"]
        modes = Counter()
        for r in rs:
            modes.update(r["ok_selected_modes_before_streak"])
        stop = Counter()
        for r in rs:
            stop.update(r["stop_proof_outcomes"])
        out[ctrl] = {
            "runs": len(rs),
            "outcomes": dict(Counter(r["outcome"] for r in rs)),
            "locked_outcome_match": sum(bool(r["locked_outcome_match"]) for r in rs),
            "infeasible_cycles_by_reason": dict(reasons),
            "stop_proof_outcomes_when_no_task_plan": dict(stop),
            "ok_cycle_selected_modes": dict(modes),
            "departures": len(dep),
            "departure_final_streak_len_median": median([r["final_streak_len"] for r in dep]) if dep else None,
            "departure_min_longest_streak": min((r["longest_streak"] for r in dep), default=None),
            "departure_streak_start_yaw_change_deg_median":
                median([r["streak_start_yaw_change_deg"] for r in dep if r["streak_start_yaw_change_deg"] is not None])
                if dep else None,
            "departure_streak_start_speed_median":
                median([r["streak_start_speed_mps"] for r in dep if r["streak_start_speed_mps"] is not None])
                if dep else None,
            "max_yaw_change_deg_median": median([r["max_yaw_change_deg"] for r in rs]),
            "no_departure_max_streak": max((r["longest_streak"] for r in rs if r["outcome"] != "departure"),
                                           default=None),
        }
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--media", default="outputs/stage5_media")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    runs = [analyse_run(json.loads(p.read_text())) for p in sorted(Path(args.media, "traces").glob("*.json"))]
    result = {"n_runs": len(runs), "summary": summarise(runs), "runs": runs}
    text = json.dumps(result, indent=1)
    if args.out:
        Path(args.out).write_text(text)
    print(json.dumps(result["summary"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Replay the combined-grip trials through the planner's BicycleModel and fit model friction.

For each trial, take the CARLA state one tick before the brake step, then roll the model
forward with the measured front-wheel angle (as steering-rate controls) and either
  planner view : ax = commanded (brake * brake_ax_full, after the measured 0.11 s delay)
  grip only    : ax = CARLA's measured longitudinal acceleration
and compare heading / lateral position at 0.5, 1.0, 1.5 s after brake onset.
Sweeps model friction to find the value that best matches CARLA.

  python experiments/stage6_grip/analyze_grip.py [results/Town12]
"""
from __future__ import annotations

import csv
import dataclasses
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from highway_mppi.dynamics import BicycleModel  # noqa: E402
from highway_mppi.stage2.contract import load_stage2_config  # noqa: E402

DT = 0.05
HORIZONS_S = (0.5, 1.0, 1.5)
SCORE_S = float(__import__("os").environ.get("SCORE_S", "1.0"))
DELAY_TICKS = 2          # carla_braking_response.delay_s = 0.11 s


def load(path: Path) -> list[dict]:
    with open(path) as fh:
        return [{k: (v if k == "phase" else float(v)) for k, v in r.items()} for r in csv.DictReader(fh)]


def to_state(r: dict, wheel_sign: float) -> np.ndarray:
    """CARLA (left-handed) -> planner right-handed state [x, y, psi, vx, vy, r, delta] (actor origin)."""
    th = math.radians(r["yaw_deg"])
    c, s = math.cos(th), math.sin(th)
    vx, vy = r["vx_w"], r["vy_w"]
    delta = wheel_sign * math.radians(0.5 * (r["wheel_fl_deg"] + r["wheel_fr_deg"]))
    return np.array([r["x"], -r["y"], -th, c * vx + s * vy, s * vx - c * vy, -math.radians(r["wz_deg_s"]), delta])


def replay(model, rows, k0, n, wheel_sign, ax_mode, brake_full):
    z0 = to_state(rows[k0], wheel_sign)
    deltas = [to_state(rows[k], wheel_sign)[6] for k in range(k0, k0 + n + 1)]
    u = np.zeros((n, 2))
    u[:, 1] = np.diff(deltas) / DT
    for j in range(n):
        if ax_mode == "planner":
            u[j, 0] = -rows[k0 + 1 + j]["brake"] * brake_full if j >= DELAY_TICKS else 0.0
        else:
            u[j, 0] = (rows[k0 + 1 + j]["v_fwd"] - rows[k0 + j]["v_fwd"]) / DT
    traj = model.rollout(z0, u, DT)
    return z0, traj


def errors(z0, traj, rows, k0, n, wheel_sign):
    out = {}
    c, s = math.cos(z0[2]), math.sin(z0[2])
    for h in HORIZONS_S:
        j = int(round(h / DT))
        if j > n:
            continue
        real = to_state(rows[k0 + j], wheel_sign)
        pred = traj[j]
        dpsi = math.degrees(((real[2] - pred[2] + math.pi) % (2 * math.pi)) - math.pi)
        dx, dy = real[0] - pred[0], real[1] - pred[1]
        out[h] = {"heading_err_deg": dpsi, "lateral_err_m": -s * dx + c * dy,
                  "real_turn_deg": math.degrees(((real[2] - z0[2] + math.pi) % (2 * math.pi)) - math.pi)}
    return out


def main() -> int:
    res = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "results" / "Town12"
    trials = json.loads((res / "trials.json").read_text())
    cfg = load_stage2_config(cpu_kernel="numpy")
    brake_full = float(cfg.vehicle.brake_ax_full_m_s2) if hasattr(cfg.vehicle, "brake_ax_full_m_s2") else -cfg.vehicle.ax_min_m_s2
    # wheel-angle sign: a right steer (CARLA steer > 0) must give a right turn (negative planner yaw rate)
    wheel_sign = None
    data = []
    for t in trials:
        if t["abort"] and not t["abort"].startswith(("limit", "collision")):
            continue
        rows = load(res / t["csv"])
        if t["abort"] and t["abort"].startswith("collision"):
            rows = rows[:-3]          # drop the ticks around the guardrail contact
        k0 = next((i - 1 for i, r in enumerate(rows) if r["phase"] == "brake"), None)
        if k0 is None or k0 < 1:
            continue
        n = len(rows) - 1 - k0
        if n < int(round(HORIZONS_S[0] / DT)):
            continue
        if wheel_sign is None:
            r = rows[k0]
            w = 0.5 * (r["wheel_fl_deg"] + r["wheel_fr_deg"])
            wheel_sign = -1.0 if (w > 0) == (-r["wz_deg_s"] < 0) else 1.0
        data.append((t, rows, k0, n))
    print(f"trials usable: {len(data)} / {len(trials)}   wheel_sign={wheel_sign}   brake_full={brake_full}")

    report = {"wheel_sign": wheel_sign, "fits": {}, "by_trial": []}
    grid = [round(float(x), 2) for x in np.arange(0.40, 2.001, 0.10)] + [0.95]
    for ax_mode in ("planner", "grip_only"):
        for group in ("braking", "pure_turn"):
            sel = [d for d in data if (d[0]["brake"] > 0) == (group == "braking")]
            scores = {}
            for mu in grid:
                veh = dataclasses.replace(cfg.vehicle, friction=mu)
                model = BicycleModel(veh, cpu_kernel="numpy")
                errs = []
                for t, rows, k0, n in sel:
                    z0, traj = replay(model, rows, k0, n, wheel_sign, ax_mode, brake_full)
                    e = errors(z0, traj, rows, k0, n, wheel_sign)
                    if SCORE_S in e:
                        errs.append(abs(e[SCORE_S]["heading_err_deg"]))
                scores[mu] = float(np.sqrt(np.mean(np.square(errs)))) if errs else None
            if not any(v is not None for v in scores.values()):
                print(f"{ax_mode:9s} {group:9s} n={len(sel):2d}  (no trial reaches {SCORE_S}s)")
                continue
            best = min((m for m in scores if scores[m] is not None), key=lambda m: scores[m])
            report["fits"][f"{ax_mode}/{group}"] = {"rms_heading_err_1s_deg": scores, "best_friction": best,
                                                     "n": len(sel)}
            print(f"{ax_mode:9s} {group:9s} n={len(sel):2d}  RMS heading err @{SCORE_S}s: "
                  f"mu=0.95 -> {scores.get(0.95, float('nan')):.2f} deg   best mu={best} -> {scores[best]:.2f} deg")
    # per-trial table at the configured friction
    model = BicycleModel(cfg.vehicle, cpu_kernel="numpy")
    print("\nper trial at configured friction (planner view), heading err @1s [deg] (real turn):")
    for t, rows, k0, n in data:
        z0, traj = replay(model, rows, k0, n, wheel_sign, "planner", brake_full)
        e = errors(z0, traj, rows, k0, n, wheel_sign)
        decel = -(rows[min(k0 + 20, len(rows) - 1)]["v_fwd"] - rows[k0]["v_fwd"]) / (min(20, n) * DT)
        report["by_trial"].append({**{k: t[k] for k in ("v0", "ay_target", "steer", "brake", "abort")},
                                   "errors": e, "measured_decel_1s": decel})
        if SCORE_S in e:
            print(f"  v0={t['v0']:2d} ay={t['ay_target'] or 0:.1f} steer={t['steer']:+.3f} brake={t['brake']:.1f} "
                  f"decel={decel:4.1f}  err={e[SCORE_S]['heading_err_deg']:+6.2f} (real {e[SCORE_S]['real_turn_deg']:+6.1f})"
                  f"  lat_err={e[SCORE_S]['lateral_err_m']:+5.2f} m {t['abort'] or ''}")
    (res / "grip_fit.json").write_text(json.dumps(report, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

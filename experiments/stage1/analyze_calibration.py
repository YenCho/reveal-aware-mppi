"""Analyse Stage 1 calibration logs (runs locally on logs pulled from the run host).

Reads results/calib/<Town>/{meta,trials}.json + trial_XXX.csv and writes
  results/calibration_<Town>.json   aggregate maps used by the planner model
  results/calibration_<Town>.png    brake / throttle / steering plots

Definitions (fixed in PROTOCOL.md before any run):
  step tick k=0       first tick logged with the new command applied
  delay               first k where the response passes 10 % of its step change
  tau                 time from the delay to 63 % of the step change
  steady value        median over the window given per kind below
  equivalent delay    d_stop / v0 - v0 / (2 a_ss): the dead time that makes the
                      constant-deceleration model reproduce the measured stop distance

Usage: python -I experiments/stage1/analyze_calibration.py --town Town12
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DT = 0.05
DOC_DECEL, DOC_DELAY = 8.0, 0.1          # design doc, key-case assumptions


def load(town: str):
    d = HERE / "results" / "calib" / town
    meta = json.loads((d / "meta.json").read_text())
    trials = json.loads((d / "trials.json").read_text())
    for t in trials:
        t["df"] = pd.read_csv(d / t["csv"])
    return meta, trials


def split(df):
    test = df[df.phase == "test"].reset_index(drop=True)
    base = df[df.phase == "settle"].tail(10)
    return base, test


def step_timing(y: np.ndarray, y0: float, yss: float):
    dy = yss - y0
    if abs(dy) < 1e-9:
        return None, None
    frac = (y - y0) / dy
    k10 = next((k for k, f in enumerate(frac) if f >= 0.1), None)
    k63 = next((k for k, f in enumerate(frac) if f >= 0.63), None)
    if k10 is None or k63 is None:
        return None, None
    return k10 * DT, (k63 - k10) * DT


def dvdt(v: np.ndarray) -> np.ndarray:
    """Backward difference: a[k] uses only v[k-1], v[k], so no future leaks into the delay."""
    return np.r_[0.0, np.diff(v)] / DT


def brake_and_coast(trials):
    out = []
    for t in trials:
        if t["kind"] not in ("brake", "coast") or t["abort"]:
            continue
        base, test = split(t["df"])
        v = test.v_fwd.to_numpy()
        a = -dvdt(np.r_[base.v_fwd.to_numpy()[-1:], v])[1:]
        if t["kind"] == "brake":
            win = (np.arange(len(v)) * DT >= 0.5) & (v > 2.0)
        else:
            win = np.arange(len(v)) * DT >= 1.0
        a_ss = float(np.median(a[win])) if win.any() else float("nan")
        a0 = float(-np.mean(dvdt(base.v_fwd.to_numpy()))) if len(base) > 2 else 0.0
        delay, tau = step_timing(a, a0, a_ss)
        rec = {"kind": t["kind"], "v0": t["v0"], "repeat": t["repeat"], "decel_ss": a_ss,
               "delay_s": delay, "tau_s": tau}
        rec["v_step"] = float(base.v_fwd.to_numpy()[-1])   # actual speed at the step (settle allows +-1 m/s)
        if t["kind"] == "brake":
            rec["brake"] = t["brake"]
            p0 = base[["x", "y"]].to_numpy()[-1]
            stop = np.argmax(v < 0.3) if (v < 0.3).any() else None
            if stop is not None:
                d_stop = float(np.sum(np.hypot(*np.diff(np.vstack([p0, test[["x", "y"]].to_numpy()[:stop + 1]]),
                                                       axis=0).T)))
                rec["stop_dist_m"] = d_stop
                vs = rec["v_step"]
                rec["equiv_delay_s"] = d_stop / vs - vs / (2 * a_ss)
        out.append(rec)
    return out


def throttle(trials):
    out = []
    for t in trials:
        if t["kind"] != "throttle" or t["abort"]:
            continue
        base, test = split(t["df"])
        v = test.v_fwd.to_numpy()
        a = dvdt(np.r_[base.v_fwd.to_numpy()[-1:], v])[1:]
        win = (np.arange(len(v)) * DT >= 0.5) & (np.arange(len(v)) * DT <= 1.5)
        out.append({"v0": t["v0"], "throttle": t["throttle"], "repeat": t["repeat"],
                    "accel_0.5_1.5s": float(np.median(a[win]))})
    return out


def steer(trials):
    out = []
    for t in trials:
        if t["kind"] != "steer":
            continue
        if t["abort"] and not t["abort"].startswith("limit:"):
            continue
        base, test = split(t["df"])
        if len(test) < 30:          # need >= 0.5 s of response before the 1 s steady window
            continue
        wheel = ((test.wheel_fl_deg + test.wheel_fr_deg) / 2).to_numpy()
        w0 = float(((base.wheel_fl_deg + base.wheel_fr_deg) / 2).mean())
        r = test.yaw_rate.to_numpy()
        r0 = float(base.yaw_rate.mean())
        tail = slice(max(0, len(test) - 20), len(test))     # last 1 s
        w_ss, r_ss = float(np.median(wheel[tail])), float(np.median(r[tail]))
        v = float(np.median(test.v_fwd.to_numpy()[tail]))
        dw, dr = w_ss - w0, r_ss - r0
        cmd = t["steer"] - float(base.steer.mean())
        dl_w, tau_w = step_timing(wheel, w0, w_ss)
        dl_r, tau_r = step_timing(r, r0, r_ss)
        kappa = dr / v if v > 1 else float("nan")
        out.append({"v0": t["v0"], "steer": t["steer"], "repeat": t["repeat"], "abort": t["abort"],
                    "wheel_deg_per_cmd": dw / cmd if abs(cmd) > 1e-6 else float("nan"),
                    "wheel_delta_deg": dw, "yaw_rate_delta": dr, "kappa_per_m": kappa,
                    "a_lat_ss": float(np.median(test.a_lat.to_numpy()[tail])),
                    "l_eff_m": float(np.tan(np.radians(dw)) / kappa) if abs(kappa) > 1e-6 else float("nan"),
                    "same_sign_cmd_yaw": bool(np.sign(dr) == np.sign(cmd)),
                    "wheel_delay_s": dl_w, "wheel_tau_s": tau_w, "yaw_delay_s": dl_r, "yaw_tau_s": tau_r})
    return out


def standstill(trials):
    for t in trials:
        if t["kind"] == "standstill_steer" and t["repeat"] == 0:
            _, test = split(t["df"])
            wheel = ((test.wheel_fl_deg + test.wheel_fr_deg) / 2).to_numpy()
            h = t["hold_ticks"]
            res = []
            for i, c in enumerate(t["cmds"]):
                seg = wheel[i * h + h // 2:(i + 1) * h]
                if len(seg):
                    res.append({"cmd": c, "wheel_deg": float(np.median(seg))})
            return res
    return []


def repeatability(trials):
    by = defaultdict(list)
    for t in trials:
        key = json.dumps({k: t[k] for k in t if k not in ("repeat", "csv", "abort", "df")}, sort_keys=True)
        by[key].append(t)
    worst_v, worst_w, n = 0.0, 0.0, 0
    for ts in by.values():
        if len(ts) < 2 or any(t["abort"] for t in ts):
            continue
        a, b = ts[0]["df"], ts[1]["df"]
        m = min(len(a), len(b))
        worst_v = max(worst_v, float(np.max(np.abs(a.v_fwd[:m].to_numpy() - b.v_fwd[:m].to_numpy()))))
        worst_w = max(worst_w, float(np.max(np.abs(a.wheel_fl_deg[:m].to_numpy() - b.wheel_fl_deg[:m].to_numpy()))))
        n += 1
    return {"pairs": n, "max_abs_dv_mps": worst_v, "max_abs_dwheel_deg": worst_w}


def agg(rows, keys, fields):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(r)
    out = []
    for k, rs in sorted(g.items()):
        e = dict(zip(keys, k))
        for f in fields:
            vals = [r[f] for r in rs if r.get(f) is not None and np.isfinite(r[f])]
            e[f] = float(np.mean(vals)) if vals else None
        e["n"] = len(rs)
        out.append(e)
    return out


def key_cases(brk):
    full = [r for r in brk if r["kind"] == "brake" and r["brake"] == 1.0 and r["v0"] == 25 and "stop_dist_m" in r]
    if not full:
        return {"note": "no completed full-brake trial at 25 m/s"}
    a = float(np.mean([r["decel_ss"] for r in full]))
    td = float(np.mean([r["equiv_delay_s"] for r in full]))
    v_step = float(np.mean([r["v_step"] for r in full]))
    d_raw = float(np.mean([r["stop_dist_m"] for r in full]))
    d_meas = 25 * td + 25 ** 2 / (2 * a)       # normalised to exactly 25 m/s with the measured a, t_d
    d_doc = 25 * DOC_DELAY + 25 ** 2 / (2 * DOC_DECEL)
    return {
        "doc_assumption": {"decel": DOC_DECEL, "delay_s": DOC_DELAY, "stop_dist_25mps_m": round(d_doc, 2)},
        "measured": {"decel_ss": round(a, 2), "equiv_delay_s": round(td, 3),
                     "stop_dist_25mps_m": round(d_meas, 2),
                     "raw_trial": {"v_step": round(v_step, 2), "stop_dist_m": round(d_raw, 2)}},
        "H1_25mps_dr75_both_blocked": {"stop_needed_m": round(d_meas, 2),
                                       "stops_before_hazard": d_meas < 75.0},
        "H1_25mps_dr37.5_left_free": {"stop_needed_m": round(d_meas, 2),
                                      "braking_alone_avoids": d_meas < 37.5},
        "note": "stop distance at exactly 25 m/s = 25*t_d + 25^2/(2a) with measured a, t_d (trials started at v_step)",
    }


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for v0 in sorted({r["v0"] for r in res["brake_map"]}):
        rs = [r for r in res["brake_map"] if r["v0"] == v0]
        ax[0].plot([r["brake"] for r in rs], [r["decel_ss"] for r in rs], "o-", label=f"v0={v0}")
    ax[0].axhline(DOC_DECEL, ls="--", c="k", lw=0.8, label="doc 8 m/s²")
    ax[0].set(xlabel="brake command", ylabel="steady decel [m/s²]", title="Brake")
    ax[0].legend()
    for v0 in sorted({r["v0"] for r in res["throttle_map"]}):
        rs = [r for r in res["throttle_map"] if r["v0"] == v0]
        ax[1].plot([r["throttle"] for r in rs], [r["accel_0.5_1.5s"] for r in rs], "o-", label=f"v0={v0}")
    ax[1].set(xlabel="throttle command", ylabel="accel 0.5–1.5 s [m/s²]", title="Throttle")
    ax[1].legend()
    sm = [r for r in res["steer_map"]]
    for v0 in sorted({r["v0"] for r in sm}):
        rs = sorted([r for r in sm if r["v0"] == v0], key=lambda r: r["steer"])
        ax[2].plot([r["steer"] for r in rs], [r["wheel_delta_deg"] for r in rs], "o-", label=f"v0={v0}")
    if res["standstill_steer"]:
        ss = sorted(res["standstill_steer"], key=lambda r: r["cmd"])
        ax[2].plot([r["cmd"] for r in ss], [r["wheel_deg"] for r in ss], "k.--", label="standstill")
    ax[2].set(xlabel="steer command", ylabel="wheel angle change [deg]", title="Steering",
              xlim=(-0.12, 0.12), ylim=(-12, 12))
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="Town12")
    args = ap.parse_args()
    meta, trials = load(args.town)
    brk = brake_and_coast(trials)
    thr = throttle(trials)
    st = steer(trials)
    res = {
        "town": args.town,
        "server_version": meta["server_version"],
        "vehicle": {k: meta["physics"][k] for k in ("blueprint", "mass_kg", "wheelbase_m", "bbox_extent_m",
                                                    "steering_curve")},
        "max_steer_angle_deg": meta["physics"]["wheels"][0]["max_steer_angle_deg"],
        "aborted_trials": [{k: t[k] for k in t if k != "df"} for t in trials if t["abort"]],
        "brake_map": agg([r for r in brk if r["kind"] == "brake"], ["v0", "brake"],
                         ["v_step", "decel_ss", "delay_s", "tau_s", "stop_dist_m", "equiv_delay_s"]),
        "coast_map": agg([r for r in brk if r["kind"] == "coast"], ["v0"], ["decel_ss"]),
        "throttle_map": agg(thr, ["v0", "throttle"], ["accel_0.5_1.5s"]),
        "steer_map": agg(st, ["v0", "steer"],
                         ["wheel_deg_per_cmd", "wheel_delta_deg", "kappa_per_m", "l_eff_m", "a_lat_ss",
                          "wheel_delay_s", "wheel_tau_s", "yaw_delay_s", "yaw_tau_s"]),
        "steer_sign_consistent": all(r["same_sign_cmd_yaw"] for r in st),
        "standstill_steer": standstill(trials),
        "repeatability": repeatability(trials),
        "key_cases": key_cases(brk),
        "tick_wall_ms_p50_p99": [float(np.percentile(np.concatenate([t["df"].wall_ms.to_numpy() for t in trials]), q))
                                 for q in (50, 99)],
    }
    out = HERE / "results"
    (out / f"calibration_{args.town}.json").write_text(json.dumps(res, indent=1))
    plot(res, out / f"calibration_{args.town}.png")
    print(json.dumps({k: res[k] for k in ("key_cases", "repeatability", "steer_sign_consistent",
                                          "aborted_trials", "max_steer_angle_deg")}, indent=1))


if __name__ == "__main__":
    main()

"""Stage 1: CARLA connection check and actuator calibration (steer, brake, throttle, delay).

Design doc, Stage 1: "connect CARLA, calibrate steering, braking and input
delay". Each trial: teleport the ego to a straight highway lane, bring it to
v0 with a speed controller + lane keeping (settle), then apply one open-loop
step and log every 50 ms tick. Analysis is separate (analyze_calibration.py).

Usage on the run host (CARLA server already running, see run_stage1.sh):
  python -I experiments/stage1/calibrate.py --town Town12
  python -I experiments/stage1/calibrate.py --town Town13 --check-only

Outputs (experiments/stage1/results/calib/<Town>/):
  meta.json                 versions, world settings, vehicle physics, spawn check
  trials.json               one entry per trial (kind, v0, command, csv, abort reason)
  trial_XXX.csv             per-tick log
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import carla  # noqa: E402

import carla_io as cio  # noqa: E402

SETTLE_S = 4.0
STRAIGHT_CHECK_M = 350.0
MAX_HEADING_CHANGE_DEG = 2.0
SPAWN_TOL_M = 1.0                      # survey xy vs CARLA waypoint xy
ABORT_LAT_ACC = 8.0                    # [m/s^2] steer trials stop beyond this
ABORT_LAT_OFFSET = 5.0                 # [m] from the start lane centre (stays off the guardrail)
STANDSTILL_STEER = [0.0, 0.25, 0.5, 0.75, 1.0, 0.0, -0.25, -0.5, -0.75, -1.0, 0.0]

COLS = ["tick", "t", "phase", "throttle", "steer", "brake", "gear",
        "v_fwd", "a_fwd", "a_lat", "yaw_rate", "wheel_fl_deg", "wheel_fr_deg",
        "x", "y", "z", "yaw_deg", "wall_ms"]


def trial_plan(repeats: int) -> list[dict]:
    plan = [{"kind": "standstill_steer", "v0": 0.0, "dur": len(STANDSTILL_STEER) * 1.0,
             "cmds": STANDSTILL_STEER, "hold_ticks": 20}]
    for v in (10, 20, 25, 30):
        plan.append({"kind": "coast", "v0": v, "dur": 4.0})
    for v in (20, 25, 30):
        for b in (0.2, 0.4, 0.6, 0.8, 1.0):
            plan.append({"kind": "brake", "v0": v, "brake": b, "dur": 6.0})
    for v in (10, 20, 25):
        for th in (0.3, 0.6, 1.0):
            plan.append({"kind": "throttle", "v0": v, "throttle": th, "dur": 4.0})
    for v in (10, 20, 25, 30):
        mags = [0.005, 0.01, 0.02, 0.04] + ([0.1] if v <= 10 else [])
        for m in mags:
            for sgn in (1, -1):
                plan.append({"kind": "steer", "v0": v, "steer": sgn * m, "dur": 2.5})
    out = []
    for r in range(repeats):
        out += [{**p, "repeat": r} for p in plan]
    return out


def straight_check(sess: cio.Session, wp: carla.Waypoint) -> dict:
    yaw0 = wp.transform.rotation.yaw
    dist, worst, cur = 0.0, 0.0, wp
    while dist < STRAIGHT_CHECK_M:
        nxt = cur.next(5.0)
        if not nxt:
            break
        cur = nxt[0]
        dist += 5.0
        d = (cur.transform.rotation.yaw - yaw0 + 180.0) % 360.0 - 180.0
        worst = max(worst, abs(d))
    return {"checked_m": dist, "max_heading_change_deg": worst,
            "ok": dist >= STRAIGHT_CHECK_M and worst <= MAX_HEADING_CHANGE_DEG}


class SpeedPI:
    def __init__(self, kp=0.25, ki=0.08):
        self.kp, self.ki, self.i = kp, ki, 0.0

    def __call__(self, v_ref: float, v: float) -> tuple[float, float]:
        e = v_ref - v
        self.i = max(-5.0, min(10.0, self.i + e * cio.DT))
        u = self.kp * e + self.ki * self.i
        if u >= 0:
            return min(1.0, u), 0.0
        return 0.0, min(1.0, -u) if e < -1.0 else 0.0


def log_row(sess, veh, tick, t, phase, ctrl, wall_ms):
    tf = veh.get_transform()
    f, r = tf.get_forward_vector(), tf.get_right_vector()
    a = veh.get_acceleration()
    w = veh.get_angular_velocity()
    fl = veh.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel)
    fr = veh.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel)
    gear = veh.get_control().gear
    return [tick, round(t, 3), phase, ctrl.throttle, ctrl.steer, ctrl.brake, gear,
            cio.fwd_speed(veh), a.x * f.x + a.y * f.y + a.z * f.z, a.x * r.x + a.y * r.y + a.z * r.z,
            math.radians(w.z), fl, fr, tf.location.x, tf.location.y, tf.location.z,
            tf.rotation.yaw, wall_ms]


def run_trial(sess, veh, start_tf, trial, phys, coll, writer) -> str | None:
    """Returns an abort reason or None."""
    wb = phys["wheelbase_m"]
    max_steer = phys["wheels"][0]["max_steer_angle_deg"]
    veh.set_target_velocity(carla.Vector3D())
    veh.set_target_angular_velocity(carla.Vector3D())
    veh.set_transform(start_tf)
    veh.apply_control(carla.VehicleControl(brake=1.0))
    for _ in range(5):
        sess.tick()
    coll.clear()
    v0 = trial["v0"]
    if v0 > 0:
        f = start_tf.get_forward_vector()
        veh.set_target_velocity(carla.Vector3D(f.x * v0, f.y * v0, f.z * v0))
    pi = SpeedPI()
    n_settle = int(round(SETTLE_S / cio.DT)) if v0 > 0 else 20
    n_test = int(round(trial["dur"] / cio.DT))
    tick = 0
    stopped_for = 0
    for k in range(n_settle + n_test):
        test = k >= n_settle
        j = k - n_settle
        v = cio.fwd_speed(veh)
        lk = cio.pure_pursuit_steer(sess, veh, wb, max_steer) if v0 > 0 else 0.0
        kind = trial["kind"]
        if not test:
            th, br = pi(v0, v) if v0 > 0 else (0.0, 1.0)
            ctrl = carla.VehicleControl(throttle=th, brake=br, steer=lk)
        elif kind == "coast":
            ctrl = carla.VehicleControl(throttle=0.0, brake=0.0, steer=lk)
        elif kind == "brake":
            ctrl = carla.VehicleControl(throttle=0.0, brake=trial["brake"], steer=lk)
        elif kind == "throttle":
            ctrl = carla.VehicleControl(throttle=trial["throttle"], brake=0.0, steer=lk)
        elif kind == "steer":
            th, br = pi(v0, v)
            ctrl = carla.VehicleControl(throttle=th, brake=br, steer=trial["steer"])
        elif kind == "standstill_steer":
            ctrl = carla.VehicleControl(brake=1.0, steer=STANDSTILL_STEER[min(j // 20, len(STANDSTILL_STEER) - 1)])
        else:
            raise ValueError(kind)
        veh.apply_control(ctrl)
        w0 = time.perf_counter()
        sess.tick()
        wall_ms = (time.perf_counter() - w0) * 1000.0
        row = log_row(sess, veh, tick, tick * cio.DT, "test" if test else "settle", ctrl, wall_ms)
        writer.writerow(row)
        tick += 1
        if coll:
            return f"collision with {coll[0][1]}"
        if row[COLS.index("z")] < start_tf.location.z - 5.0:
            return "fell through the road (tile not loaded?)"
        if test and kind == "steer":
            if abs(row[COLS.index("a_lat")]) > ABORT_LAT_ACC:
                return "limit: lateral acceleration"
            r = start_tf.get_right_vector()
            off = (row[COLS.index("x")] - start_tf.location.x) * r.x + (row[COLS.index("y")] - start_tf.location.y) * r.y
            if abs(off) > ABORT_LAT_OFFSET:
                return "limit: lateral offset"
        if test and kind == "throttle" and row[COLS.index("v_fwd")] > 40.0:
            return "speed above 40 m/s"
        if test and kind == "brake" and row[COLS.index("v_fwd")] < 0.3:
            stopped_for += 1
            if stopped_for >= 10:
                return None
        if not test and k == n_settle - 1 and v0 > 0 and abs(v - v0) > 1.0:
            return f"settle failed: v={v:.2f} vs v0={v0}"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="Town12")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--check-only", action="store_true", help="connect, spawn, verify map; no trials")
    ap.add_argument("--no-render", action="store_true")
    args = ap.parse_args()

    survey = json.loads((HERE / "results" / f"map_survey_{args.town}.json").read_text())
    sp = survey["calibration_spawn"]
    out = HERE / "results" / "calib" / args.town
    out.mkdir(parents=True, exist_ok=True)

    with cio.Session(args.town, args.host, args.port, render=not args.no_render) as sess:
        meta = {"server_version": sess.server_version, "client_version": sess.client_version,
                "map": sess.map.name, "settings": sess.settings_dict(), "spawn_survey": sp}
        if not sess.server_version.startswith(cio.EXPECTED_VERSION):
            raise SystemExit(f"server {sess.server_version} != {cio.EXPECTED_VERSION}")
        wp = sess.map.get_waypoint_xodr(sp["road_id"], sp["lane_id"], sp["s"])
        if wp is None:
            raise SystemExit("survey spawn not found in CARLA map")
        loc = wp.transform.location
        err = math.hypot(loc.x - sp["carla_xy"][0], loc.y - sp["carla_xy"][1])
        meta["spawn_carla"] = {"xyz": [loc.x, loc.y, loc.z], "yaw": wp.transform.rotation.yaw,
                               "lane_width": wp.lane_width, "is_junction": wp.is_junction,
                               "survey_xy_error_m": err, "survey_xy_ok": err <= SPAWN_TOL_M}
        meta["straight"] = straight_check(sess, wp)
        veh = sess.spawn_ego(wp.transform)
        meta["physics"] = cio.physics_dict(veh)
        meta["ego_after_spawn_z"] = veh.get_transform().location.z
        (out / "meta.json").write_text(json.dumps(meta, indent=1))
        print(json.dumps({k: meta[k] for k in ("server_version", "map", "spawn_carla", "straight")}, indent=1))
        if args.check_only:
            return
        if not meta["straight"]["ok"]:
            raise SystemExit("spawn lane is not straight enough for calibration")

        coll: list = []
        sess.attach_collision(veh, coll)
        start_tf = carla.Transform(wp.transform.location + carla.Location(z=0.3), wp.transform.rotation)
        plan = trial_plan(args.repeats)
        records = []
        t0 = time.time()
        for i, trial in enumerate(plan):
            name = f"trial_{i:03d}.csv"
            with open(out / name, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(COLS)
                reason = run_trial(sess, veh, start_tf, trial, meta["physics"], coll, w)
            records.append({**trial, "csv": name, "abort": reason})
            print(f"[{i + 1}/{len(plan)}] {trial} -> {reason or 'ok'}  ({time.time() - t0:.0f}s)", flush=True)
            (out / "trials.json").write_text(json.dumps(records, indent=1))
        meta["wall_s"] = time.time() - t0
        (out / "meta.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

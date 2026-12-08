"""Stage 6: combined braking + cornering grip trials (Lincoln MKZ 2020, Town12).

Stage 1 calibrated braking and steering separately. The L1 failure review found departures
after hard braking *while turning* (yaw rate rising as speed falls). This measures that case:
settle straight at v0, step the steering and hold it for TURN_S (steady turn, speed held),
then add a brake step while keeping the steering fixed. Also logs pure-turn references
(brake 0). Writes experiments/stage6_grip/results/<Town>/ (trials.json + one CSV per trial).
Raw world velocity and angular velocity are logged so the planner model can replay each trial.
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
sys.path.insert(0, str(HERE.parent / "stage1"))

import carla  # noqa: E402

import carla_io as cio  # noqa: E402
from calibrate import SETTLE_S, SpeedPI, straight_check  # noqa: E402

TURN_S, BRAKE_S = 1.0, 2.5
ABORT_LAT_OFFSET = 7.0
LARGE_TURN_S, LARGE_LAT_OFFSET = 0.3, 14.0
COLS = ["tick", "t", "phase", "throttle", "steer", "brake", "v_fwd", "yaw_rate",
        "wheel_fl_deg", "wheel_fr_deg", "x", "y", "z", "yaw_deg", "vx_w", "vy_w", "wz_deg_s"]


def trial_plan(phys: dict) -> list[dict]:
    """Steady turn targets by lateral acceleration (kinematic estimate), then brake."""
    wb = phys["wheelbase_m"]
    max_steer = math.radians(phys["wheels"][0]["max_steer_angle_deg"])
    plan = []
    for v in (15, 20, 25):
        for ay in (1.5, 3.0, 4.5):
            steer = math.atan(wb * ay / v ** 2) / max_steer
            for b in (0.0, 0.5, 1.0):
                for sgn in (-1, 1):
                    plan.append({"kind": "turn_brake", "v0": v, "ay_target": ay, "steer": sgn * round(steer, 4),
                                 "brake": b, "dur": TURN_S + BRAKE_S})
    return plan


def trial_plan_large(phys: dict) -> list[dict]:
    """fail1 regime: ~15 m/s with large wheel angles (beyond the model's braking grip circle)."""
    plan = []
    for v in (12, 15):
        for steer in (0.06, 0.10, 0.15, 0.22):
            for b in (0.0, 1.0):
                for sgn in (-1, 1):
                    plan.append({"kind": "turn_brake_large", "v0": v, "ay_target": None, "steer": sgn * steer,
                                 "brake": b, "dur": TURN_S + BRAKE_S})
    return plan


def row(veh, tick, phase, ctrl):
    tf = veh.get_transform()
    vel, w = veh.get_velocity(), veh.get_angular_velocity()
    return [tick, round(tick * cio.DT, 3), phase, ctrl.throttle, ctrl.steer, ctrl.brake, cio.fwd_speed(veh),
            math.radians(w.z), veh.get_wheel_steer_angle(carla.VehicleWheelLocation.FL_Wheel),
            veh.get_wheel_steer_angle(carla.VehicleWheelLocation.FR_Wheel), tf.location.x, tf.location.y,
            tf.location.z, tf.rotation.yaw, vel.x, vel.y, w.z]


def run_trial(sess, veh, start_tf, trial, phys, coll, writer) -> str | None:
    wb, max_steer = phys["wheelbase_m"], phys["wheels"][0]["max_steer_angle_deg"]
    veh.set_target_velocity(carla.Vector3D())
    veh.set_target_angular_velocity(carla.Vector3D())
    veh.set_transform(start_tf)
    veh.apply_control(carla.VehicleControl(brake=1.0))
    for _ in range(5):
        sess.tick()
    coll.clear()
    v0 = trial["v0"]
    f = start_tf.get_forward_vector()
    veh.set_target_velocity(carla.Vector3D(f.x * v0, f.y * v0, f.z * v0))
    pi = SpeedPI()
    large = trial["kind"] == "turn_brake_large"
    n_settle = int(round(SETTLE_S / cio.DT))
    n_turn = int(round((LARGE_TURN_S if large else TURN_S) / cio.DT))
    n_total = n_settle + int(round(trial["dur"] / cio.DT))
    for k in range(n_total):
        v = cio.fwd_speed(veh)
        if k < n_settle:
            th, br = pi(v0, v)
            ctrl, phase = carla.VehicleControl(throttle=th, brake=br, steer=cio.pure_pursuit_steer(sess, veh, wb, max_steer)), "settle"
        elif k < n_settle + n_turn:
            th, br = pi(v0, v)
            ctrl, phase = carla.VehicleControl(throttle=th, brake=br, steer=trial["steer"]), "turn"
        else:
            if trial["brake"] > 0:
                ctrl = carla.VehicleControl(throttle=0.0, brake=trial["brake"], steer=trial["steer"])
            else:
                th, br = pi(v0, v)
                ctrl = carla.VehicleControl(throttle=th, brake=br, steer=trial["steer"])
            phase = "brake"
        veh.apply_control(ctrl)
        sess.tick()
        r = row(veh, k, phase, ctrl)
        writer.writerow(r)
        if coll:
            return f"collision with {coll[0][1]}"
        if r[COLS.index("z")] < start_tf.location.z - 5.0:
            return "fell through the road"
        if k == n_settle - 1 and abs(v - v0) > 1.0:
            return f"settle failed: v={v:.2f}"
        rv = start_tf.get_right_vector()
        off = (r[COLS.index("x")] - start_tf.location.x) * rv.x + (r[COLS.index("y")] - start_tf.location.y) * rv.y
        if abs(off) > (LARGE_LAT_OFFSET if large else ABORT_LAT_OFFSET):
            return "limit: lateral offset"
        if phase == "brake" and r[COLS.index("v_fwd")] < 0.5:
            return None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--town", default="Town12")
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=2000)
    ap.add_argument("--large", action="store_true", help="fail1-regime trials only (large steering)")
    args = ap.parse_args()
    survey = json.loads((HERE.parent / "stage1" / "results" / f"map_survey_{args.town}.json").read_text())
    sp = survey["calibration_spawn"]
    out = HERE / "results" / (args.town + ("_large" if args.large else ""))
    out.mkdir(parents=True, exist_ok=True)
    with cio.Session(args.town, args.host, args.port, render=True) as sess:
        wp = sess.map.get_waypoint_xodr(sp["road_id"], sp["lane_id"], sp["s"])
        if wp is None or not straight_check(sess, wp)["ok"]:
            raise SystemExit("calibration spawn missing or not straight")
        veh = sess.spawn_ego(wp.transform)
        phys = cio.physics_dict(veh)
        (out / "meta.json").write_text(json.dumps({"physics": phys, "server": sess.server_version,
                                                   "turn_s": TURN_S, "brake_s": BRAKE_S}, indent=1))
        coll: list = []
        sess.attach_collision(veh, coll)
        start_tf = carla.Transform(wp.transform.location + carla.Location(z=0.3), wp.transform.rotation)
        records, t0 = [], time.time()
        for i, trial in enumerate((trial_plan_large if args.large else trial_plan)(phys)):
            name = f"trial_{i:03d}.csv"
            with open(out / name, "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(COLS)
                reason = run_trial(sess, veh, start_tf, trial, phys, coll, w)
            records.append({**trial, "csv": name, "abort": reason})
            print(f"[{i + 1}] {trial} -> {reason or 'ok'} ({time.time() - t0:.0f}s)", flush=True)
            (out / "trials.json").write_text(json.dumps(records, indent=1))


if __name__ == "__main__":
    main()

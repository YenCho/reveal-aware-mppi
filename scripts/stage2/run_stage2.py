"""Stage 2/4 CLI: Town12/13 scene generation, labelling, CARLA execution, M0, and gate reporting.

Aligns the highway_mppi planner stack to ``design_doc/v1_submit/main.tex``,
Stage 1 Lincoln MKZ calibration (``experiments/stage1/RESULTS.md``), and
highD/exiD real-data statistics (``experiments/realdata/RESULTS.md``).

Examples:
  python -m scripts.stage2.run_stage2 generate-scenes --out outputs/stage2/scenes
  python -m scripts.stage2.run_stage2 verify-offline
  python -m scripts.stage2.run_stage2 label-scenes --mode dev --port 20135 --out outputs/stage2
  python -m scripts.stage2.run_stage2 run-carla --mode dev --resume --controllers b0 b1 l1
  python -m scripts.stage2.run_stage2 evaluate-m0 --runs outputs/stage2/stage2_dev_runs.jsonl --labels outputs/stage2/dev_labels.json
  python -m scripts.stage2.run_stage2 evaluate-gates --runs outputs/stage2/stage2_test_runs.jsonl --labels outputs/stage2/test_labels.json --candidate l1
"""

from __future__ import annotations

import argparse
import dataclasses
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import sys
from time import monotonic

PROJECT = Path(__file__).resolve().parents[2]
for _p in (PROJECT, PROJECT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from highway_mppi.stage2 import (
    FAMILIES,
    Stage2SceneSpec,
    Stage2Status,
    build_stage2_catalogs,
    evaluate_m0,
    evaluate_v1_submit_gates,
    exact_one_sided_sign_test,
    key_case_observations,
    load_hyp_a_margin_schedule,
    load_stage2_config,
    make_stage2_controller,
    offline_escape_search,
    scene_to_local_observation,
    validate_test_scenes,
)
from highway_mppi.stage2.contract import stage2_vehicle_profile


def _write_json(path: Path, payload) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _append_jsonl(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def _load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def cmd_generate_scenes(args: argparse.Namespace) -> int:
    out_dir = Path(args.out)
    catalogs = build_stage2_catalogs(seed=args.seed)
    validate_test_scenes(
        catalogs["test"],
        train_scenes=catalogs["train"],
        dev_scenes=catalogs["dev"],
    )
    hashes = {}
    counts = {}
    for split, scenes in catalogs.items():
        rows = [s.to_dict() for s in scenes]
        hashes[split] = _write_json(out_dir / f"{split}.json", rows)
        counts[split] = {
            "total": len(scenes),
            "town": scenes[0].town,
            "by_family": {fam: sum(1 for s in scenes if s.family == fam) for fam in FAMILIES},
        }
    manifest = {
        "seed": args.seed,
        "counts": counts,
        "sha256": hashes,
    }
    _write_json(out_dir / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


def cmd_verify_offline(args: argparse.Namespace) -> int:
    cfg = load_stage2_config(seed=101, cpu_kernel=args.kernel)
    key_cases = key_case_observations(cfg)

    key_case_results = {}
    for case_name, obs in key_cases.items():
        key_case_results[case_name] = {}
        for ctrl_name in ("b0", "b1", "l1"):
            ctrl = make_stage2_controller(ctrl_name, cfg, condition="K128", family="H1")
            dec = ctrl.plan_step(obs)
            key_case_results[case_name][ctrl_name] = {
                "status": dec.status.value,
                "selected_source": dec.selected_source,
                "harness_command": [round(float(x), 4) for x in dec.harness_command],
                "compute_ms": round(dec.compute_time_s * 1000.0, 2),
            }

    obs_test = key_cases["H1_25mps_dr37.5_left_free"]
    determinism_ok = {}
    for ctrl_name in ("b0", "b1", "l1"):
        c1 = make_stage2_controller(ctrl_name, load_stage2_config(seed=202, cpu_kernel=args.kernel), condition="K64", family="H1")
        c2 = make_stage2_controller(ctrl_name, load_stage2_config(seed=202, cpu_kernel=args.kernel), condition="K64", family="H1")
        d1 = c1.plan_step(obs_test)
        d2 = c2.plan_step(obs_test)
        determinism_ok[ctrl_name] = bool(
            d1.status == d2.status and np.array_equal(d1.harness_command, d2.harness_command)
        )

    hyp_a_summary = {}
    for fam in FAMILIES:
        sched = load_hyp_a_margin_schedule(fam)
        hyp_a_summary[fam] = {
            "p95_1s_m": round(sched.p95_1s_m, 4),
            "hypothesis_a_holds": sched.hypothesis_a_holds,
            "active_enlargement": sched.active,
            "margin_at_1s_m": round(float(sched.margin_at(1.0)), 4),
            "margin_at_2p5s_m": round(float(sched.margin_at(2.5)), 4),
        }

    catalogs = build_stage2_catalogs(seed=20261129)
    dev_by_fam = {fam: next(s for s in catalogs["dev"] if s.family == fam) for fam in FAMILIES}
    cpu50_smoke = {}
    for fam, scene in dev_by_fam.items():
        obs = scene_to_local_observation(scene, cfg)
        cpu50_smoke[fam] = {}
        for ctrl_name in ("b0", "b1", "l1"):
            ctrl = make_stage2_controller(ctrl_name, cfg, condition="CPU50", family=fam)
            dec = ctrl.plan_step(obs)
            cpu50_smoke[fam][ctrl_name] = {
                "status": dec.status.value,
                "compute_ms": round(dec.compute_time_s * 1000.0, 2),
                "deadline_missed": dec.deadline_missed,
            }

    sign_checks = {
        "5_0": exact_one_sided_sign_test(5, 0).passed is True,
        "7_1": exact_one_sided_sign_test(7, 1).passed is True,
        "8_1": exact_one_sided_sign_test(8, 1).passed is True,
        "4_0": exact_one_sided_sign_test(4, 0).passed is False,
        "8_2": exact_one_sided_sign_test(8, 2).passed is False,
    }

    summary = {
        "vehicle": cfg.carla_mapping.blueprint,
        "key_cases": key_case_results,
        "determinism_ok": determinism_ok,
        "hypothesis_a": hyp_a_summary,
        "cpu50_dev_smoke": cpu50_smoke,
        "sign_test_reference_checks": sign_checks,
    }
    print(json.dumps(summary, indent=2))
    return 0 if (all(determinism_ok.values()) and all(sign_checks.values())) else 1


def _destroy_session_actors(session) -> None:
    import carla

    if session.actors:
        alive = [carla.command.DestroyActor(a.id) for a in session.actors if a.is_alive]
        if alive:
            session.client.apply_batch_sync(alive)
        session.actors.clear()


def _walk_forward_allowed(wp, distance_m: float, allowed_road_ids: tuple[int, ...]):
    allowed = set(int(x) for x in allowed_road_ids)
    cur = wp
    rem = float(distance_m)
    while rem > 1e-6:
        step = min(2.0, rem)
        nxt = [p for p in cur.next(step) if int(p.road_id) in allowed]
        if not nxt:
            nxt = cur.next(step)
        if not nxt:
            break
        cur = nxt[0]
        rem -= step
    return cur


def _adjacent_driving_lane(wp, side: str):
    import carla

    adj = wp.get_left_lane() if side == "left" else wp.get_right_lane()
    if (
        adj is not None
        and adj.lane_type == carla.LaneType.Driving
        and adj.lane_width >= 2.5
        and adj.lane_id * wp.lane_id > 0
    ):
        return adj
    return None


def _spawn_scripted_traffic(session, wp, scene: Stage2SceneSpec, profile: dict) -> list[tuple]:
    """Spawn non-reactive scripted side blockers / adjacent traffic returning [(actor, speed_mps)]."""
    import carla

    bp = session.world.get_blueprint_library().find(profile["blueprint"])
    spawned: list[tuple] = []

    def try_spawn(target_wp, speed_mps: float):
        if target_wp is None:
            return
        tf = carla.Transform(
            target_wp.transform.location + carla.Location(z=0.5),
            target_wp.transform.rotation,
        )
        act = session.world.try_spawn_actor(bp, tf)
        if act is None:
            return
        session.actors.append(act)
        fwd = target_wp.transform.get_forward_vector()
        act.set_target_velocity(carla.Vector3D(x=fwd.x * speed_mps, y=fwd.y * speed_mps, z=0.0))
        spawned.append((act, speed_mps))

    if scene.family == "H1":
        if scene.side_lanes in ("left_blocked", "both_blocked"):
            l_wp = _adjacent_driving_lane(wp, "left")
            if l_wp is not None:
                try_spawn(_walk_forward_allowed(l_wp, 10.0, scene.allowed_road_ids), scene.ego_speed_mps * 0.85)
                try_spawn(_walk_forward_allowed(l_wp, 32.0, scene.allowed_road_ids), scene.ego_speed_mps * 0.85)
        if scene.side_lanes in ("right_blocked", "both_blocked"):
            r_wp = _adjacent_driving_lane(wp, "right")
            if r_wp is not None:
                try_spawn(_walk_forward_allowed(r_wp, 10.0, scene.allowed_road_ids), scene.ego_speed_mps * 0.85)
                try_spawn(_walk_forward_allowed(r_wp, 32.0, scene.allowed_road_ids), scene.ego_speed_mps * 0.85)
        if scene.side_lanes == "both_free":
            # Non-blocking adjacent traffic at real-data gap & speed
            l_wp = _adjacent_driving_lane(wp, "left")
            if l_wp is not None:
                try_spawn(
                    _walk_forward_allowed(l_wp, min(80.0, max(35.0, scene.adjacent_gap_m)), scene.allowed_road_ids),
                    scene.adjacent_speed_mps,
                )
    return spawned


def _step_scripted_traffic(session, traffic: list[tuple]) -> None:
    """Keep scripted traffic moving smoothly at constant speed along its lane (non-reactive)."""
    import carla

    for act, speed_mps in traffic:
        if not act.is_alive:
            continue
        tf = act.get_transform()
        wp = session.map.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
        fwd = wp.transform.get_forward_vector() if wp is not None else tf.get_forward_vector()
        act.set_target_velocity(carla.Vector3D(x=fwd.x * speed_mps, y=fwd.y * speed_mps, z=0.0))


def _make_bridge(session, init_wp, cfg, allowed_road_ids: tuple[int, ...], *, max_tilt_deg: float = 10.0):
    from scripts.b1.carla_bridge import RollingB1CarlaBridge

    for slope in (0.35, 0.65):
        try:
            return RollingB1CarlaBridge(
                session.map, init_wp, cfg,
                allowed_road_ids=allowed_road_ids,
                max_boundary_slope=slope,
                max_tilt_deg=max_tilt_deg,
            )
        except ValueError:
            pass
    return RollingB1CarlaBridge(
        session.map, init_wp, cfg,
        allowed_road_ids=None,
        max_boundary_slope=0.65,
        max_tilt_deg=max_tilt_deg,
    )


def _label_scene_in_carla(
    session,
    scene: Stage2SceneSpec,
    cfg,
    profile: dict,
    *,
    budget_multiplier: int = 4,
    settle_ticks: int = 20,
):
    """Capture actual CARLA observation at t_r, run offline escape search on it, and replay in CARLA."""
    import carla
    from scripts.b1.actuation import CarlaInputTracker
    from highway_mppi.stage2.gates import SceneAvoidabilityLabel

    wp = session.map.get_waypoint_xodr(scene.road_id, scene.lane_id, scene.spawn_s_m)
    if wp is None:
        wp = session.map.get_waypoint_xodr(scene.road_id, scene.lane_id, 5.0)
    if wp is None:
        return SceneAvoidabilityLabel(scene.scene_id, scene.family, "unresolved", False, None, None, None)

    ego = session.spawn_ego(wp.transform, settle_ticks=settle_ticks)
    collisions: list[tuple] = []
    col_sensor = session.attach_collision(ego, collisions)
    try:
        fwd = wp.transform.get_forward_vector()
        ego.set_target_velocity(carla.Vector3D(x=fwd.x * scene.ego_speed_mps, y=fwd.y * scene.ego_speed_mps, z=0.0))
        for _ in range(3):
            session.tick()

        obs_dist = max(25.0, scene.reveal_gap_m + cfg.vehicle.length_m + 6.0)
        h_wp = _walk_forward_allowed(wp, obs_dist, scene.allowed_road_ids)
        if h_wp is not None:
            h_bp = session.world.get_blueprint_library().find(profile["blueprint"])
            h_act = session.world.try_spawn_actor(
                h_bp, carla.Transform(h_wp.transform.location + carla.Location(z=0.5), h_wp.transform.rotation)
            )
            if h_act is not None:
                session.actors.append(h_act)
                h_act.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
        traffic = _spawn_scripted_traffic(session, wp, scene, profile)
        session.tick()

        ego_wp = session.map.get_waypoint(ego.get_transform().location, project_to_road=True, lane_type=carla.LaneType.Driving)
        init_wp = ego_wp if (ego_wp is not None and int(ego_wp.road_id) in scene.allowed_road_ids) else wp
        try:
            bridge = _make_bridge(session, init_wp, cfg, scene.allowed_road_ids)
        except ValueError:
            return SceneAvoidabilityLabel(scene.scene_id, scene.family, "unresolved", False, None, None, None)
        bridge.mapper = CarlaInputTracker(
            cfg.vehicle, cfg.carla_mapping,
            throttle_acceleration_m_s2=profile["actuation"]["throttle_acceleration_m_s2"],
            brake_acceleration_m_s2=profile["actuation"]["brake_acceleration_m_s2"],
            steering_curve=profile["steering_curve_kmh"],
        )

        snap = session.world.get_snapshot()
        ego_snap = snap.find(ego.id)
        vel0 = ego_snap.get_velocity()
        try:
            bridge.refresh(ego_snap.get_transform(), speed_m_s=math.hypot(vel0.x, vel0.y), target_speed_m_s=scene.ego_speed_mps)
            obs_tr = bridge.observe(session.world, ego, scene.ego_speed_mps, snapshot=snap)
        except (RuntimeError, ValueError):
            return SceneAvoidabilityLabel(scene.scene_id, scene.family, "unresolved", False, None, None, None)

        from highway_mppi.dynamics import BicycleModel

        frame0 = bridge.frame
        model = BicycleModel(cfg.vehicle, cpu_kernel=cfg.runtime.cpu_kernel)

        def replay_in_place(seq: np.ndarray) -> bool:
            from highway_mppi.carla_adapter import state_from_carla

            ref_states = model.rollout(obs_tr.state, seq, cfg.timing.planner_dt_s)
            dt = cfg.timing.planner_dt_s
            p = cfg.vehicle
            for step in range(len(seq)):
                s_now = session.world.get_snapshot()
                e_now = s_now.find(ego.id)
                v_now = e_now.get_velocity()
                spd_now = math.hypot(v_now.x, v_now.y)
                if step >= 5 and spd_now <= 0.1 and not collisions:
                    return True
                try:
                    bridge.refresh(e_now.get_transform(), speed_m_s=spd_now, target_speed_m_s=scene.ego_speed_mps)
                    ob_now = bridge.observe(session.world, ego, scene.ego_speed_mps, snapshot=s_now)
                    wheel = carla.VehicleWheelLocation
                    cur_delta = -math.radians(0.5 * (
                        ego.get_wheel_steer_angle(wheel.FL_Wheel)
                        + ego.get_wheel_steer_angle(wheel.FR_Wheel)
                    ))
                    st0 = state_from_carla(
                        e_now.get_transform(), v_now, e_now.get_angular_velocity(),
                        cur_delta, frame0, cfg.carla_mapping, max_tilt_deg=10.0,
                    )
                except (RuntimeError, ValueError):
                    return False

                ref = ref_states[min(step + 1, len(ref_states) - 1)]
                dx = float(ref[0] - st0[0])
                dy = float(ref[1] - st0[1])
                c_psi, s_psi = math.cos(float(st0[2])), math.sin(float(st0[2]))
                lat_err = -s_psi * dx + c_psi * dy
                psi_err = ((float(ref[2]) - float(st0[2]) + math.pi) % (2.0 * math.pi)) - math.pi
                v_err = float(ref[3] - st0[3])

                ax_cmd = float(np.clip(seq[step, 0] + 1.5 * v_err, p.ax_min_m_s2, p.ax_max_m_s2))
                delta_tgt = float(np.clip(
                    float(ref[6]) + 0.18 * lat_err + 0.6 * psi_err,
                    -p.steering_max_rad, p.steering_max_rad,
                ))
                rate_cmd = float(np.clip(
                    (delta_tgt - float(st0[6])) / dt,
                    -p.steering_rate_max_rad_s, p.steering_rate_max_rad_s,
                ))
                mapped = bridge.map_control(np.array([ax_cmd, rate_cmd], dtype=float), dt)
                ego.apply_control(carla.VehicleControl(throttle=float(mapped.throttle), brake=float(mapped.brake), steer=float(mapped.steer)))
                _step_scripted_traffic(session, traffic)
                session.tick()
                if collisions:
                    return False
                c_wp = session.map.get_waypoint(ego.get_transform().location, project_to_road=False, lane_type=carla.LaneType.Driving)
                if c_wp is None and bridge.road_departure(ob_now.state):
                    return False
            return True

        return offline_escape_search(
            obs_tr, cfg,
            scene_id=scene.scene_id,
            family=scene.family,
            budget_multiplier=budget_multiplier,
            seed=101,
            carla_replay_fn=replay_in_place,
        )
    finally:
        col_sensor.stop()
        _destroy_session_actors(session)


def cmd_label_scenes(args: argparse.Namespace) -> int:
    """Offline escape search on real CARLA observation + CARLA replay avoidability labeller."""
    sys.path.insert(0, str(PROJECT / "experiments" / "stage1"))
    import carla_io  # noqa: E402

    catalogs = build_stage2_catalogs(seed=args.catalog_seed)
    if args.mode == "test":
        scenes = catalogs["test"]
        validate_test_scenes(scenes, train_scenes=catalogs["train"], dev_scenes=catalogs["dev"])
        town = "Town13"
    else:
        scenes = catalogs["dev"]
        town = "Town12"

    if getattr(args, "families", None):
        allowed_fams = set(args.families)
        scenes = [s for s in scenes if s.family in allowed_fams]

    if args.limit is not None and args.limit > 0:
        scenes = scenes[: args.limit]

    cfg = load_stage2_config(seed=101)
    profile = stage2_vehicle_profile()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"{args.mode}_labels.jsonl"
    existing = {r["scene_id"]: r for r in _load_jsonl(jsonl_path)} if args.resume else {}
    if not args.resume and jsonl_path.exists():
        jsonl_path.unlink()

    last_road = None
    with carla_io.Session(town, host=args.host, port=args.port, render=True) as sess:
        for scene in scenes:
            if scene.scene_id in existing:
                continue
            settle = 15 if last_road == scene.road_id else 25
            last_road = scene.road_id
            lbl = _label_scene_in_carla(
                sess, scene, cfg, profile,
                budget_multiplier=args.budget_multiplier,
                settle_ticks=settle,
            )
            row = lbl.to_dict()
            row.pop("controls", None)
            _append_jsonl(jsonl_path, row)
            existing[scene.scene_id] = row
            print(f"[label {town}] {scene.scene_id} ({scene.family}): {lbl.label} (offline={lbl.offline_escape_found}, replay={lbl.carla_replay_verified})", flush=True)

    summary = {sid: row["label"] for sid, row in sorted(existing.items())}
    _write_json(out_dir / f"{args.mode}_labels.json", summary)
    va = sum(1 for v in summary.values() if v == "verified_avoidable")
    print(f"Saved {len(summary)} labels ({va} verified_avoidable, {len(summary) - va} unresolved) to {out_dir / f'{args.mode}_labels.json'}")
    return 0


# --------------------------------------------------------------------------
# Observation-only media/trace hooks (Stage 5 presentation & failure analysis)
# --------------------------------------------------------------------------

def _json_safe(value, depth: int = 0):
    if depth > 4:
        return None
    if isinstance(value, (bool, int, str)) or value is None:
        return value
    if isinstance(value, float):
        return round(value, 5) if math.isfinite(value) else None
    if isinstance(value, np.generic):
        return _json_safe(value.item(), depth)
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist(), depth) if value.size <= 16 else None
    if isinstance(value, dict):
        return {str(k): _json_safe(v, depth + 1) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v, depth + 1) for v in value[:16]]
    return str(value)


def _xy_yaw(tf) -> dict:
    return {"x": round(float(tf.location.x), 3), "y": round(float(tf.location.y), 3),
            "z": round(float(tf.location.z), 3), "yaw": round(float(tf.rotation.yaw), 3)}


_TRACE_DIAG_KEYS = (
    "reason", "selected", "selected_mode", "selected_candidate_source", "fallback_stop_proposal",
    "stop_validation_attempted", "stop_validation_outcome", "stop_validation_not_attempted_reason",
    "budget_outcome", "valid_sample_count", "effective_sample_size", "rollouts_executed",
    "final_validation_calls", "fallback_validation_calls", "fallback_time_reserve_s",
    "command_ready_elapsed_s", "h1_curve_keep_eligible", "h1_curve_keep_selected",
)


def _trace_row(step: int, obs, ego_snap, dec, total_ms: float, traffic: list[tuple]) -> dict:
    diag = dec.diagnostics or {}
    row = {
        "step": step,
        "sim_t": round(float(obs.sim_time_s), 3),
        "ego": _xy_yaw(ego_snap.get_transform()),
        "speed": round(float(obs.state[3]), 3),
        "status": dec.status.value,
        "infeasible_reason": dec.infeasible_reason,
        "deadline_missed": bool(dec.deadline_missed),
        "latency_ms": round(float(total_ms), 3),
        "harness_command": [round(float(x), 4) for x in dec.harness_command],
        "diag": {k: _json_safe(diag.get(k)) for k in _TRACE_DIAG_KEYS if k in diag},
        "traffic": [_xy_yaw(a.get_transform()) for a, _ in traffic if a.is_alive],
    }
    admission = diag.get("work_admission")
    if isinstance(admission, list) and admission:
        row["diag"]["work_admission_tail"] = _json_safe(admission[-3:])
    l1 = diag.get("l1")
    if isinstance(l1, dict):
        warm = l1.get("warm_start") or {}
        row["l1"] = {
            "reasons": _json_safe(l1.get("reasons")),
            "quotas": _json_safe(l1.get("quotas")),
            "widening_remaining": _json_safe(l1.get("widening_remaining")),
            "valid_sample_fraction": _json_safe(l1.get("valid_sample_fraction")),
            "ess_quota_reallocated": _json_safe(l1.get("ess_quota_reallocated")),
            "warm_evaluated": _json_safe(warm.get("evaluated")),
            "warm_skipped_reason": _json_safe(warm.get("skipped_reason")),
            "warm_cost_ratio": _json_safe(warm.get("cost_ratio")),
            "warm_elapsed_s": _json_safe(warm.get("elapsed_s")),
            "backup": _json_safe(l1.get("backup")),
            "dead_mode_resets": _json_safe(l1.get("dead_mode_resets")),
            "centre_margin": _json_safe(l1.get("centre_margin")),
        }
    return row


class _SampleTap:
    """Observation-only capture of every sampled rollout the planner executes in one cycle.

    Wraps the planner instance's ``evaluate_stream_rows`` and keeps references to the
    returned batches (no copying inside the timed planning call). ``collect`` runs after
    the cycle's latency is measured and converts the planner-frame (x, y) to CARLA world
    coordinates via the bridge's ``RoadFrame``. Deterministic seeds and updated-mean
    rescoring are not stream rows and are not captured.
    """

    def __init__(self, planner) -> None:
        self.batches: list[dict] = []
        original = planner.evaluate_stream_rows

        def tapped(*args, **kwargs):
            batch = original(*args, **kwargs)
            self.batches.append(batch)
            return batch

        planner.evaluate_stream_rows = tapped

    def start(self) -> None:
        self.batches = []

    def collect(self, step: int, frame, stride: int = 2) -> dict:
        if not self.batches:
            return {"step": step, "xy": np.zeros((0, 0, 2), np.float32), "mode": np.zeros(0, np.int8),
                    "valid": np.zeros(0, bool), "collision": np.zeros(0, bool), "departure": np.zeros(0, bool)}
        cat = lambda k: np.concatenate([np.asarray(b[k]) for b in self.batches])
        states = cat("states")[:, ::stride, :2].astype(np.float64)
        theta = math.radians(frame.yaw_deg)
        c, s_ = math.cos(theta), math.sin(theta)
        px, py = states[..., 0], states[..., 1]
        # RoadFrame.position is a reflection, so it is its own inverse.
        wx = frame.x_m + c * px + s_ * py
        wy = frame.y_m + s_ * px - c * py
        any_axis = lambda a: a if a.ndim == 1 else a.reshape(len(a), -1).any(axis=1)
        return {
            "step": step,
            "xy": np.stack([wx, wy], axis=-1).astype(np.float32),
            "mode": cat("ids").astype(np.int8),
            "valid": cat("valid").astype(bool),
            "collision": any_axis(cat("collision").astype(bool)),
            "departure": any_axis(cat("road_departure").astype(bool)),
        }


def _save_samples(path: Path, cycles: list[dict]) -> None:
    """Flatten per-cycle sample captures into one compressed npz."""
    counts = np.array([len(c["mode"]) for c in cycles], dtype=np.int32)
    width = max((c["xy"].shape[1] for c in cycles if len(c["mode"])), default=0)
    xy = np.concatenate([c["xy"] for c in cycles if len(c["mode"])] or [np.zeros((0, width, 2), np.float32)])
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, steps=np.array([c["step"] for c in cycles], dtype=np.int32), counts=counts, xy=xy,
        mode=np.concatenate([c["mode"] for c in cycles]), valid=np.concatenate([c["valid"] for c in cycles]),
        collision=np.concatenate([c["collision"] for c in cycles]),
        departure=np.concatenate([c["departure"] for c in cycles]),
    )


class _MediaCamera:
    """Heading-up top-down RGB camera that follows the ego (records pose per frame)."""

    def __init__(self, session, ego, spec: dict) -> None:
        import queue

        import carla

        self.session, self.ego = session, ego
        self.frames_dir = Path(spec["frames_dir"])
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.width = int(spec.get("width", 540))
        self.height_px = int(spec.get("height", 720))
        self.fov = float(spec.get("fov", 60.0))
        self.alt = float(spec.get("altitude_m", 55.0))
        self.ahead = float(spec.get("ahead_m", 22.0))
        self.follow_yaw = float(spec.get("follow_yaw", 0.0))  # 0 = fixed initial heading
        bp = session.world.get_blueprint_library().find("sensor.camera.rgb")
        bp.set_attribute("image_size_x", str(self.width))
        bp.set_attribute("image_size_y", str(self.height_px))
        bp.set_attribute("fov", str(self.fov))
        self._yaw = float(ego.get_transform().rotation.yaw)
        self.cam = session.world.spawn_actor(bp, self._pose())
        session.actors.append(self.cam)
        self.queue: "queue.Queue" = queue.Queue()
        self.cam.listen(self.queue.put)
        self.frames: list[dict] = []
        self._pending = self._pose_dict()
        self._carla = carla

    def _pose(self):
        import carla

        loc = self.ego.get_transform().location
        rad = math.radians(self._yaw)
        return carla.Transform(
            carla.Location(x=loc.x + self.ahead * math.cos(rad), y=loc.y + self.ahead * math.sin(rad),
                           z=loc.z + self.alt),
            carla.Rotation(pitch=-90.0, yaw=self._yaw, roll=0.0),
        )

    def _pose_dict(self) -> dict:
        tf = self._pose()
        return {"x": tf.location.x, "y": tf.location.y, "z": tf.location.z, "yaw": self._yaw}

    def capture(self, frame_id: int, step: int) -> None:
        import queue

        image = None
        while True:
            try:
                item = self.queue.get(timeout=5.0)
            except queue.Empty:
                break
            if item.frame >= frame_id:
                image = item
                break
        if image is not None:
            name = f"{len(self.frames):05d}.jpg"
            image.save_to_disk(str(self.frames_dir / name))
            ego_tf = self.ego.get_transform()
            self.frames.append({"file": name, "step": step, "frame": int(image.frame),
                                "camera": self._pending, "ego": _xy_yaw(ego_tf)})
        # Smooth heading-up yaw, then place the camera for the next tick.
        target = float(self.ego.get_transform().rotation.yaw)
        delta = (target - self._yaw + 180.0) % 360.0 - 180.0
        self._yaw += self.follow_yaw * delta
        self.cam.set_transform(self._pose())
        self._pending = self._pose_dict()

    def close(self) -> None:
        try:
            self.cam.stop()
        except RuntimeError:
            pass
        meta = {"width": self.width, "height": self.height_px, "fov": self.fov,
                "altitude_m": self.alt, "ahead_m": self.ahead, "follow_yaw": self.follow_yaw, "frames": self.frames}
        (self.frames_dir / "camera.json").write_text(json.dumps(meta))


def _run_carla_scene_episode(
    session,
    scene: Stage2SceneSpec,
    controller_name: str,
    seed: int,
    condition: str,
    max_steps: int,
    *,
    settle_ticks: int = 25,
    l2_checkpoint: str | None = None,
    trace: list | None = None,
    camera: dict | None = None,
    samples: list | None = None,
    l1_config: str | None = None,
    vehicle_friction: float | None = None,
) -> dict:
    """Execute one closed-loop Stage 2/4 scene on Town12/Town13 with Lincoln MKZ 2020.

    ``trace`` (optional list) receives one JSON-safe row per control cycle;
    ``camera`` (optional dict with ``frames_dir``) records a heading-up top-down
    RGB camera. Both are observation-only: they never touch planner inputs, and
    frames are written outside the timed planning section.
    """
    import carla
    from scripts.b1.actuation import CarlaInputTracker
    from scripts.b1.carla_bridge import RollingB1CarlaBridge

    cfg = load_stage2_config(seed=seed)
    if vehicle_friction is not None:
        # Experiment-only: planner/validator model friction (plans and stop proofs alike).
        cfg = dataclasses.replace(cfg, vehicle=dataclasses.replace(cfg.vehicle, friction=float(vehicle_friction)))
    profile = stage2_vehicle_profile()
    wp = session.map.get_waypoint_xodr(scene.road_id, scene.lane_id, scene.spawn_s_m)
    if wp is None:
        wp = session.map.get_waypoint_xodr(scene.road_id, scene.lane_id, 5.0)
    if wp is None:
        raise RuntimeError(f"Waypoint lookup failed for {scene.scene_id}: road={scene.road_id} lane={scene.lane_id}")

    ego = session.spawn_ego(wp.transform, settle_ticks=settle_ticks)
    collisions: list[tuple] = []
    col_sensor = session.attach_collision(ego, collisions)
    cam = _MediaCamera(session, ego, camera) if camera else None

    try:
        fwd = wp.transform.get_forward_vector()
        ego.set_target_velocity(carla.Vector3D(
            x=fwd.x * scene.ego_speed_mps,
            y=fwd.y * scene.ego_speed_mps,
            z=0.0,
        ))
        for _ in range(3):
            session.tick()

        obs_dist = max(25.0, scene.reveal_gap_m + cfg.vehicle.length_m + 6.0)
        h_wp = _walk_forward_allowed(wp, obs_dist, scene.allowed_road_ids)
        traffic = _spawn_scripted_traffic(session, wp, scene, profile)
        session.tick()

        ego_wp_now = session.map.get_waypoint(ego.get_transform().location, project_to_road=True, lane_type=carla.LaneType.Driving)
        init_wp = ego_wp_now if (ego_wp_now is not None and int(ego_wp_now.road_id) in scene.allowed_road_ids) else wp
        bridge = _make_bridge(session, init_wp, cfg, scene.allowed_road_ids)
        tracker = CarlaInputTracker(
            cfg.vehicle,
            cfg.carla_mapping,
            throttle_acceleration_m_s2=profile["actuation"]["throttle_acceleration_m_s2"],
            brake_acceleration_m_s2=profile["actuation"]["brake_acceleration_m_s2"],
            steering_curve=profile["steering_curve_kmh"],
        )
        bridge.mapper = tracker
        ctrl = make_stage2_controller(
            controller_name, cfg, condition=condition, seed=seed, family=scene.family,
            l2_checkpoint=l2_checkpoint, l1_config=l1_config,
        )
        tap = None
        if samples is not None and hasattr(getattr(ctrl, "planner", None), "evaluate_stream_rows"):
            tap = _SampleTap(ctrl.planner)

        latencies_ms: list[float] = []
        status_counts = {s.value: 0 for s in Stage2Status}
        deadline_misses = 0
        infeasible_cycles = 0
        road_departure = False
        bridge_error = None
        completed = False
        exit_taken = False
        speed_at_contact_mps = None
        prev_loc = ego.get_transform().location
        traveled_m = 0.0

        # Reveal hazard at tick 2 so planner has an active warm-start before t_r
        reveal_step = 2
        hazard_spawned = False
        escaped_within_3_cycles = False
        # Track scripted traffic (x, y, vx, vy) for 1 s (20-tick) dev CV prediction error
        traffic_history: dict[int, deque] = {act.id: deque(maxlen=21) for act, _ in traffic}
        cv_1s_errors: list[float] = []

        for step in range(max_steps):
            if step == reveal_step and not hazard_spawned and h_wp is not None:
                h_bp = session.world.get_blueprint_library().find(profile["blueprint"])
                h_tf = carla.Transform(h_wp.transform.location + carla.Location(z=0.5), h_wp.transform.rotation)
                hazard_actor = session.world.try_spawn_actor(h_bp, h_tf)
                if hazard_actor is not None:
                    session.actors.append(hazard_actor)
                    if trace is not None:
                        trace.append({"event": "hazard", "step": step, **_xy_yaw(h_tf)})
                    hazard_actor.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, hand_brake=True))
                hazard_spawned = True

            cycle_start = monotonic()
            ctrl.begin_cycle(cycle_start)
            snap = session.world.get_snapshot()
            ego_snap = snap.find(ego.id)
            vel0 = ego_snap.get_velocity()
            spd0 = math.hypot(vel0.x, vel0.y)
            try:
                bridge.refresh(
                    ego_snap.get_transform(),
                    planner=getattr(ctrl, "planner", None),
                    speed_m_s=spd0,
                    target_speed_m_s=scene.ego_speed_mps,
                )
                obs = bridge.observe(session.world, ego, scene.ego_speed_mps, snapshot=snap)
            except (RuntimeError, ValueError) as exc:
                bridge_error = str(exc)
                road_departure = True
                break

            tracker_ckpt = tracker.checkpoint()
            if tap is not None:
                tap.start()
            dec = ctrl.plan_step(obs)
            total_ms = (monotonic() - cycle_start) * 1000.0
            latencies_ms.append(total_ms)
            if tap is not None:
                samples.append(tap.collect(step, bridge.frame))
            status_counts[dec.status.value] += 1

            if hazard_spawned and reveal_step <= step <= reveal_step + 3:
                if dec.status in (Stage2Status.OK, Stage2Status.VERIFIED_STOP):
                    escaped_within_3_cycles = True

            if dec.status == Stage2Status.INFEASIBLE:
                infeasible_cycles += 1
                if dec.deadline_missed:
                    deadline_misses += 1
                tracker.restore(tracker_ckpt)
                steer_now = float(ego.get_control().steer)
                ego.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=steer_now))
                if controller_name == "b0":
                    ctrl.notify_applied(dec.harness_command, obs.sim_time_s, cfg.timing.planner_dt_s)
                else:
                    ctrl.notify_applied(dec.harness_command, obs.sim_time_s, cfg.timing.planner_dt_s, None)
            else:
                mapped = bridge.map_control(dec.harness_command, cfg.timing.planner_dt_s)
                ego.apply_control(carla.VehicleControl(
                    throttle=float(mapped.throttle),
                    brake=float(mapped.brake),
                    steer=float(mapped.steer),
                ))
                if controller_name == "b0":
                    ctrl.notify_applied(mapped.bounded, obs.sim_time_s, cfg.timing.planner_dt_s)
                else:
                    ctrl.notify_applied(mapped.bounded, obs.sim_time_s, cfg.timing.planner_dt_s, dec.planner_output)

            if trace is not None:
                trace.append(_trace_row(step, obs, ego_snap, dec, total_ms, traffic))
            _step_scripted_traffic(session, traffic)
            frame_id = session.tick()
            if cam is not None:
                cam.capture(frame_id, step)

            # Record 1 s CV prediction error on scripted traffic
            for act, _ in traffic:
                if not act.is_alive:
                    continue
                loc_a = act.get_transform().location
                vel_a = act.get_velocity()
                hist = traffic_history[act.id]
                hist.append((loc_a.x, loc_a.y, vel_a.x, vel_a.y))
                if len(hist) == 21:
                    x0, y0, vx0, vy0 = hist[0]
                    cv_1s_errors.append(math.hypot(loc_a.x - (x0 + vx0), loc_a.y - (y0 + vy0)))

            cur_tf = ego.get_transform()
            cur_loc = cur_tf.location
            traveled_m += math.hypot(cur_loc.x - prev_loc.x, cur_loc.y - prev_loc.y)
            prev_loc = cur_loc
            vel = ego.get_velocity()
            cur_spd = math.hypot(vel.x, vel.y)

            if collisions:
                speed_at_contact_mps = float(cur_spd)
                break

            cur_wp = session.map.get_waypoint(cur_loc, project_to_road=False, lane_type=carla.LaneType.Driving)
            if cur_wp is None and bridge.road_departure(obs.state):
                road_departure = True
                break
            if cur_wp is not None:
                if scene.family == "H2b":
                    if scene.target_road_id is not None and int(cur_wp.road_id) == int(scene.target_road_id):
                        exit_taken = True
                        completed = True
                        break
                    if (
                        scene.abandon_mainline_road_id is not None
                        and int(cur_wp.road_id) == int(scene.abandon_mainline_road_id)
                        and traveled_m >= obs_dist + 15.0
                    ):
                        completed = True
                        break
                elif scene.family == "H2a":
                    if scene.target_road_id is not None and int(cur_wp.road_id) == int(scene.target_road_id) and traveled_m >= obs_dist + 15.0:
                        completed = True
                        break

            if traveled_m >= obs_dist + 25.0:
                completed = True
                break
            if step >= 30 and cur_spd <= 0.1 and not collisions:
                # Safe standstill upstream of obstacle
                break

        return {
            "scene_id": scene.scene_id,
            "family": scene.family,
            "town": scene.town,
            "controller": controller_name,
            "seed": seed,
            "condition": condition,
            "contact": bool(collisions),
            "road_departure": bool(road_departure),
            "bridge_error": bridge_error,
            "completed": bool(completed),
            "exit_taken": bool(exit_taken) if scene.family == "H2b" else None,
            "escaped_within_3_cycles": bool(escaped_within_3_cycles),
            "traveled_m": round(traveled_m, 2),
            "total_cycles": len(latencies_ms),
            "infeasible_cycles": infeasible_cycles,
            "deadline_misses": deadline_misses,
            "latency_p50_ms": round(float(np.percentile(latencies_ms, 50)), 2) if latencies_ms else 0.0,
            "latency_p99_ms": round(float(np.percentile(latencies_ms, 99)), 2) if latencies_ms else 0.0,
            "status_counts": status_counts,
            "all_statuses_valid": sum(status_counts.values()) == len(latencies_ms),
            "speed_at_contact_mps": speed_at_contact_mps,
            "dev_cv_1s_p95_m": round(float(np.percentile(cv_1s_errors, 95)), 4) if cv_1s_errors else None,
            "cycle_latencies_ms": [round(x, 3) for x in latencies_ms],
        }
    finally:
        col_sensor.stop()
        if cam is not None:
            cam.close()
        _destroy_session_actors(session)


def cmd_run_carla(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(PROJECT / "experiments" / "stage1"))
    import carla_io  # noqa: E402

    catalogs = build_stage2_catalogs(seed=args.catalog_seed)
    if args.mode == "test":
        scenes = catalogs["test"]
        validate_test_scenes(scenes, train_scenes=catalogs["train"], dev_scenes=catalogs["dev"])
        town = "Town13"
    else:
        scenes = catalogs["dev"]
        town = "Town12"

    if getattr(args, "families", None):
        allowed_fams = set(args.families)
        scenes = [s for s in scenes if s.family in allowed_fams]

    if args.limit is not None and args.limit > 0:
        picked: list[Stage2SceneSpec] = []
        per_fam = max(1, math.ceil(args.limit / len(FAMILIES)))
        for fam in FAMILIES:
            picked.extend([s for s in scenes if s.family == fam][:per_fam])
        scenes = picked[: args.limit]

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = out_dir / f"stage2_{args.mode}_runs.jsonl"
    existing_rows = _load_jsonl(jsonl_path) if args.resume else []
    if not args.resume and jsonl_path.exists():
        jsonl_path.unlink()
    done_keys = {(r["scene_id"], r["controller"], int(r["seed"])) for r in existing_rows}

    total_planned = len(scenes) * len(args.seeds) * len(args.controllers)
    completed_count = len(done_keys)
    last_road = None

    with carla_io.Session(town, host=args.host, port=args.port, render=True) as sess:
        for scene in scenes:
            for seed in args.seeds:
                for ctrl_name in args.controllers:
                    key = (scene.scene_id, ctrl_name, int(seed))
                    if key in done_keys:
                        continue
                    settle = 15 if last_road == scene.road_id else 30
                    last_road = scene.road_id
                    rec = _run_carla_scene_episode(
                        sess, scene, ctrl_name, int(seed), args.condition, args.max_steps,
                        settle_ticks=settle, l2_checkpoint=args.l2_checkpoint,
                    )
                    _append_jsonl(jsonl_path, rec)
                    done_keys.add(key)
                    completed_count += 1
                    print(
                        f"[{completed_count}/{total_planned} {town}] {scene.scene_id} ({scene.family}) "
                        f"s={seed} {ctrl_name}: contact={rec['contact']} dep={rec['road_departure']} "
                        f"comp={rec['completed']} esc3={rec['escaped_within_3_cycles']} "
                        f"p99={rec['latency_p99_ms']}ms status={rec['status_counts']}",
                        flush=True,
                    )

    print(f"Completed {completed_count}/{total_planned} runs in {jsonl_path}")
    return 0


def cmd_record_scenes(args: argparse.Namespace) -> int:
    """Re-run selected locked-test scenes with per-cycle traces (and optional BEV camera).

    Writes only under ``--out`` (default ``outputs/stage5_media``); it never
    touches the locked ``stage2_test_runs.jsonl``. Re-runs are subject to the
    documented CARLA PhysX noise floor, so each record stores whether its
    outcome matches the locked-test row for the same (scene, controller, seed).
    """
    sys.path.insert(0, str(PROJECT / "experiments" / "stage1"))
    import carla_io  # noqa: E402

    catalogs = build_stage2_catalogs(seed=args.catalog_seed)
    scenes_by_id = {s.scene_id: s for s in catalogs[args.mode]}
    town = "Town13" if args.mode == "test" else "Town12"
    locked = {}
    locked_path = Path(args.locked_runs)
    if locked_path.exists():
        for r in _load_jsonl(locked_path):
            locked[(r["scene_id"], r["controller"], int(r["seed"]))] = r

    wanted: list[tuple[Stage2SceneSpec, int]] = []
    for item in args.runs:
        sid, _, seed = item.partition(":")
        if sid not in scenes_by_id:
            raise SystemExit(f"unknown scene {sid!r} for mode {args.mode}")
        wanted.append((scenes_by_id[sid], int(seed or 101)))

    out = Path(args.out)
    (out / "traces").mkdir(parents=True, exist_ok=True)
    summary_path = out / "record_runs.jsonl"
    done = set()
    if args.resume and summary_path.exists():
        done = {(r["scene_id"], r["controller"], int(r["seed"])) for r in _load_jsonl(summary_path)}

    def outcome(r: dict) -> tuple:
        return (bool(r["contact"]), bool(r["road_departure"]), bool(r["completed"]))

    with carla_io.Session(town, host=args.host, port=args.port, render=True) as sess:
        last_road = None
        for scene, seed in wanted:
            for ctrl_name in args.controllers:
                key = (scene.scene_id, ctrl_name, seed)
                if key in done:
                    continue
                tag = f"{scene.scene_id}_{seed}_{ctrl_name}"
                trace: list = []
                camera = None
                if args.camera:
                    camera = {"frames_dir": str(out / "frames" / tag), "width": args.cam_width,
                              "height": args.cam_height, "fov": args.cam_fov,
                              "altitude_m": args.cam_altitude, "ahead_m": args.cam_ahead,
                              "follow_yaw": args.cam_follow_yaw}
                settle = 15 if last_road == scene.road_id else 30
                last_road = scene.road_id
                samples = [] if args.samples else None
                rec = _run_carla_scene_episode(
                    sess, scene, ctrl_name, seed, args.condition, args.max_steps,
                    settle_ticks=settle, l2_checkpoint=args.l2_checkpoint,
                    trace=trace, camera=camera, samples=samples, l1_config=args.l1_config,
                    vehicle_friction=args.vehicle_friction,
                )
                if samples:
                    _save_samples(out / "samples" / f"{tag}.npz", samples)
                ref = locked.get(key)
                rec["locked_outcome_match"] = None if ref is None else outcome(rec) == outcome(ref)
                rec["locked_ref"] = None if ref is None else {
                    "contact": ref["contact"], "road_departure": ref["road_departure"],
                    "completed": ref["completed"], "status_counts": ref["status_counts"],
                }
                scene_meta = _json_safe(dataclasses.asdict(scene)) if dataclasses.is_dataclass(scene) else None
                (out / "traces" / f"{tag}.json").write_text(json.dumps(
                    {"record": rec, "scene": scene_meta, "trace": trace}))
                row = {k: v for k, v in rec.items() if k != "cycle_latencies_ms"}
                _append_jsonl(summary_path, row)
                print(f"[record] {tag}: contact={rec['contact']} dep={rec['road_departure']} "
                      f"comp={rec['completed']} status={rec['status_counts']} "
                      f"locked_match={rec['locked_outcome_match']}", flush=True)
    return 0


def cmd_train_l2(args: argparse.Namespace) -> int:
    """Train a Stage 2 Lincoln MKZ L2 learned proposal strictly on Town12 train/dev."""
    from highway_mppi.cem_teacher import CEMSettings, CEMTeacher
    from highway_mppi.dynamics import BicycleModel
    from highway_mppi.learned import train_proposal
    from highway_mppi.stage2.contract import (
        Stage2CarlaValidator,
        enlarge_observation_obstacles,
        load_hyp_a_margin_schedule,
    )

    cfg = load_stage2_config(seed=args.seed, cpu_kernel=args.kernel)
    catalogs = build_stage2_catalogs(seed=args.catalog_seed)
    train_scenes = catalogs["train"][: args.train_limit] if args.train_limit else catalogs["train"]
    dev_scenes = catalogs["dev"][: args.dev_limit] if args.dev_limit else catalogs["dev"]
    assert all(s.town == "Town12" for s in train_scenes + dev_scenes), "L2 training must use Town12 only"

    model = BicycleModel(cfg.vehicle, cpu_kernel=cfg.runtime.cpu_kernel)
    teachers = {}
    for fam in FAMILIES:
        validator = Stage2CarlaValidator(
            model, cfg.timing, cfg.validation,
            braking_response=cfg.carla_braking_response,
            margin_schedule=load_hyp_a_margin_schedule(fam),
        )
        teachers[fam] = CEMTeacher(
            cfg,
            settings=CEMSettings(
                samples_per_mode=args.cem_samples,
                iterations=args.cem_iters,
                seed=args.seed,
            ),
            validator=validator,
        )

    observations = []
    targets = []
    valids = []
    n_train = len(train_scenes)
    all_scenes = list(train_scenes) + list(dev_scenes)
    for idx, scene in enumerate(all_scenes, start=1):
        obs = enlarge_observation_obstacles(scene_to_local_observation(scene, cfg))
        res = teachers[scene.family].label(obs)
        observations.append(obs)
        targets.append(res["targets"])
        valids.append(res["valid"])
        if idx % 40 == 0 or idx == len(all_scenes):
            v_so_far = int(np.sum(np.any(valids, axis=1)))
            print(
                f"[CEM {idx}/{len(all_scenes)}] labeled ({v_so_far}/{idx} scenes with >=1 valid mode)",
                flush=True,
            )

    targets_arr = np.asarray(targets, dtype=float)
    valid_arr = np.asarray(valids, dtype=bool)
    train_idx = np.arange(0, n_train, dtype=int)
    dev_idx = np.arange(n_train, len(all_scenes), dtype=int)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result = train_proposal(
        observations,
        targets_arr,
        valid_arr,
        cfg,
        train_idx,
        dev_idx,
        out_path,
        seed=args.seed,
        epochs=args.epochs,
        hidden=args.hidden,
        learning_rate=args.lr,
        batch_size=args.batch_size,
        objective=args.objective,
        training_metadata={
            "source": "stage2_town12_cem_ablation",
            "town": "Town12",
            "train_scenes": n_train,
            "dev_scenes": len(dev_scenes),
            "cem_samples_per_mode": args.cem_samples,
            "cem_iterations": args.cem_iters,
        },
    )
    summary = {
        "checkpoint": str(out_path),
        "train_scenes": n_train,
        "dev_scenes": len(dev_scenes),
        "train_valid_scenes": int(np.sum(np.any(valid_arr[train_idx], axis=1))),
        "dev_valid_scenes": int(np.sum(np.any(valid_arr[dev_idx], axis=1))),
        "train_valid_modes": int(np.sum(valid_arr[train_idx])),
        "dev_valid_modes": int(np.sum(valid_arr[dev_idx])),
        "objective": args.objective,
        "epochs": args.epochs,
        "hidden": args.hidden,
        "train_result": result,
    }
    summary_path = out_path.with_suffix(".summary.json")
    _write_json(summary_path, summary)
    print(json.dumps(summary, indent=2, default=str))
    return 0


def cmd_evaluate_m0(args: argparse.Namespace) -> int:
    rows = _load_jsonl(Path(args.runs))
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    dev_cv = {}
    for fam in FAMILIES:
        vals = [r["dev_cv_1s_p95_m"] for r in rows if r["family"] == fam and r.get("dev_cv_1s_p95_m") is not None]
        if vals:
            dev_cv[fam] = float(max(vals))
    report = evaluate_m0(rows, labels, dev_cv_p95_1s_by_family=dev_cv, current_samples=args.samples)
    out = report.to_dict()
    if args.out:
        _write_json(Path(args.out), out)
    print(json.dumps(out, indent=2))
    return 0


def cmd_evaluate_gates(args: argparse.Namespace) -> int:
    rows = _load_jsonl(Path(args.runs))
    labels = json.loads(Path(args.labels).read_text(encoding="utf-8"))
    reviewed = set(args.reviewed or ())
    report = evaluate_v1_submit_gates(
        rows, labels, candidate=args.candidate, baseline=args.baseline,
        seeds=tuple(args.seeds), reviewed_failure_ids=reviewed,
    )
    out = report.to_dict()
    if args.out:
        _write_json(Path(args.out), out)
    print(json.dumps(out, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Stage 2/4 v1_submit runner and verifier")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_gen = sub.add_parser("generate-scenes", help="Generate 400/80/120 Town12/Town13 scene catalogs")
    p_gen.add_argument("--out", default=str(PROJECT / "outputs" / "stage2" / "scenes"))
    p_gen.add_argument("--seed", type=int, default=20261129)
    p_gen.set_defaults(func=cmd_generate_scenes)

    p_off = sub.add_parser("verify-offline", help="Verify Stage 2 controllers, key cases, margins, and gates offline")
    p_off.add_argument("--kernel", choices=("cpp", "numpy", "auto"), default="cpp")
    p_off.set_defaults(func=cmd_verify_offline)

    p_lbl = sub.add_parser("label-scenes", help="Label scenes verified_avoidable vs unresolved via 100x search + CARLA replay")
    p_lbl.add_argument("--mode", choices=("dev", "test"), default="dev")
    p_lbl.add_argument("--host", default="127.0.0.1")
    p_lbl.add_argument("--port", type=int, default=2000)
    p_lbl.add_argument("--budget-multiplier", type=int, default=100)
    p_lbl.add_argument("--limit", type=int, default=None)
    p_lbl.add_argument("--catalog-seed", type=int, default=20261129)
    p_lbl.add_argument("--resume", action="store_true")
    p_lbl.add_argument("--out", default=str(PROJECT / "outputs" / "stage2"))
    p_lbl.set_defaults(func=cmd_label_scenes)

    p_carla = sub.add_parser("run-carla", help="Run Stage 2/4 closed-loop episodes on CARLA 0.9.16")
    p_carla.add_argument("--mode", choices=("dev", "test"), default="dev")
    p_carla.add_argument("--host", default="127.0.0.1")
    p_carla.add_argument("--port", type=int, default=2000)
    p_carla.add_argument("--condition", choices=("CPU50", "K64", "K128"), default="CPU50")
    p_carla.add_argument("--controllers", nargs="+", choices=("b0", "b1", "l1", "l2"), default=["b0", "b1", "l1"])
    p_carla.add_argument("--l2-checkpoint", default=None)
    p_carla.add_argument("--families", nargs="*", choices=FAMILIES, default=None)
    p_carla.add_argument("--seeds", nargs="+", type=int, default=[101])
    p_carla.add_argument("--limit", type=int, default=None)
    p_carla.add_argument("--max-steps", type=int, default=160)
    p_carla.add_argument("--catalog-seed", type=int, default=20261129)
    p_carla.add_argument("--resume", action="store_true")
    p_carla.add_argument("--out", default=str(PROJECT / "outputs" / "stage2"))
    p_carla.set_defaults(func=cmd_run_carla)

    p_l2 = sub.add_parser("train-l2", help="Train Stage 2 L2 learned proposal via CEM teacher on Town12 train/dev")
    p_l2.add_argument("--out", default=str(PROJECT / "outputs" / "stage2" / "l2_stage2_lincoln.npz"))
    p_l2.add_argument("--kernel", choices=("cpp", "numpy", "auto"), default="cpp")
    p_l2.add_argument("--seed", type=int, default=101)
    p_l2.add_argument("--catalog-seed", type=int, default=20261129)
    p_l2.add_argument("--train-limit", type=int, default=None)
    p_l2.add_argument("--dev-limit", type=int, default=None)
    p_l2.add_argument("--cem-samples", type=int, default=64)
    p_l2.add_argument("--cem-iters", type=int, default=5)
    p_l2.add_argument("--epochs", type=int, default=600)
    p_l2.add_argument("--hidden", type=int, default=64)
    p_l2.add_argument("--lr", type=float, default=0.003)
    p_l2.add_argument("--batch-size", type=int, default=64)
    p_l2.add_argument("--objective", choices=("diagonal-mse", "ar1-whitened"), default="ar1-whitened")
    p_l2.set_defaults(func=cmd_train_l2)

    p_m0 = sub.add_parser("evaluate-m0", help="Compute official M0 decision report from dev runs and labels")
    p_m0.add_argument("--runs", required=True)
    p_m0.add_argument("--labels", required=True)
    p_m0.add_argument("--samples", type=int, default=512)
    p_m0.add_argument("--out", default=None)
    p_m0.set_defaults(func=cmd_evaluate_m0)

    p_gate = sub.add_parser("evaluate-gates", help="Compute official v1_submit per-family sign-test gates")
    p_gate.add_argument("--runs", required=True)
    p_gate.add_argument("--labels", required=True)
    p_gate.add_argument("--candidate", required=True)
    p_gate.add_argument("--baseline", default="b1")
    p_gate.add_argument("--seeds", nargs="+", type=int, default=[101, 202, 303])
    p_gate.add_argument("--reviewed", nargs="*", default=[])
    p_gate.add_argument("--out", default=None)
    p_gate.set_defaults(func=cmd_evaluate_gates)
    p_rec = sub.add_parser("record-scenes", help="Re-run selected scenes with traces / BEV camera (Stage 5 media)")
    p_rec.add_argument("--mode", choices=("dev", "test"), default="test")
    p_rec.add_argument("--runs", nargs="+", required=True, help="scene_id:seed items")
    p_rec.add_argument("--controllers", nargs="+", choices=("b0", "b1", "l1", "l2"), default=["b1", "l1"])
    p_rec.add_argument("--host", default="127.0.0.1")
    p_rec.add_argument("--port", type=int, default=2000)
    p_rec.add_argument("--condition", choices=("CPU50", "K64", "K128"), default="CPU50")
    p_rec.add_argument("--l2-checkpoint", default=None)
    p_rec.add_argument("--max-steps", type=int, default=160)
    p_rec.add_argument("--catalog-seed", type=int, default=20261129)
    p_rec.add_argument("--camera", action="store_true")
    p_rec.add_argument("--cam-width", type=int, default=540)
    p_rec.add_argument("--cam-height", type=int, default=720)
    p_rec.add_argument("--cam-fov", type=float, default=60.0)
    p_rec.add_argument("--cam-altitude", type=float, default=55.0)
    p_rec.add_argument("--cam-ahead", type=float, default=22.0)
    p_rec.add_argument("--cam-follow-yaw", type=float, default=0.0, help="0 = fixed initial heading, 1 = heading-up")
    p_rec.add_argument("--locked-runs", default=str(PROJECT / "outputs" / "stage2" / "stage2_test_runs.jsonl"))
    p_rec.add_argument("--resume", action="store_true")
    p_rec.add_argument("--vehicle-friction", type=float, default=None,
                       help="experiment-only override of the planner model friction (default from config)")
    p_rec.add_argument("--l1-config", default=None, help="L1 settings YAML (default configs/l1.yaml)")
    p_rec.add_argument("--samples", action="store_true",
                       help="also save every executed sampled rollout (world xy, mode, valid) per cycle")
    p_rec.add_argument("--out", default=str(PROJECT / "outputs" / "stage5_media"))
    p_rec.set_defaults(func=cmd_record_scenes)

    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

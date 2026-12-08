"""Unit tests for Stage 2 alignment to design_doc/v1_submit, Stage 1 Lincoln MKZ, and realdata."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
for _p in (PROJECT, PROJECT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from highway_mppi.stage2 import (
    FAMILIES,
    Stage2Decision,
    Stage2Obstacle,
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


class Stage2V1SubmitTests(unittest.TestCase):
    def test_lincoln_mkz_calibration_config(self):
        cfg = load_stage2_config(seed=101, cpu_kernel="numpy")
        self.assertEqual(cfg.carla_mapping.blueprint, "vehicle.lincoln.mkz_2020")
        self.assertAlmostEqual(cfg.vehicle.mass_kg, 1696.0)
        self.assertAlmostEqual(cfg.vehicle.lf_m + cfg.vehicle.lr_m, 2.8604, places=3)
        self.assertAlmostEqual(cfg.vehicle.ax_min_m_s2, -7.72)
        self.assertAlmostEqual(cfg.carla_braking_response.delay_s, 0.11)
        self.assertAlmostEqual(cfg.carla_braking_response.deceleration_m_s2, 7.59)
        self.assertEqual(cfg.timing.horizon_steps, 50)
        self.assertAlmostEqual(cfg.timing.planner_dt_s, 0.05)

    def test_decision_interface_and_infeasible_contract(self):
        # INFEASIBLE must not carry a planner command, must log reason, and must have 0 steering rate
        with self.assertRaises(ValueError):
            Stage2Decision(
                controller="b1",
                status=Stage2Status.INFEASIBLE,
                command=np.array([-7.72, 0.0]),
                harness_command=np.array([-7.72, 0.0]),
                infeasible_reason="no_verified_candidate",
                selected_source="harness_emergency_brake",
                selected_sample_index=None,
                compute_time_s=0.01,
                deadline_missed=False,
                planner_output=None,
            )
        with self.assertRaises(ValueError):
            Stage2Decision(
                controller="b1",
                status=Stage2Status.INFEASIBLE,
                command=None,
                harness_command=np.array([-7.72, 0.1]),  # non-zero steering rate forbidden
                infeasible_reason="deadline_missed",
                selected_source="harness_emergency_brake",
                selected_sample_index=None,
                compute_time_s=0.06,
                deadline_missed=True,
                planner_output=None,
            )

    def test_key_cases_and_determinism_and_l1_quotas(self):
        cfg = load_stage2_config(seed=101, cpu_kernel="numpy")
        cases = key_case_observations(cfg)

        # Case 1: 75 m, both blocked -> stops without contact (OK brake or VERIFIED_STOP)
        for ctrl_name in ("b0", "b1", "l1"):
            ctrl = make_stage2_controller(ctrl_name, cfg, condition="K64", family="H1")
            dec = ctrl.plan_step(cases["H1_25mps_dr75_both_blocked"])
            self.assertIn(dec.status, (Stage2Status.OK, Stage2Status.VERIFIED_STOP))
            self.assertLess(dec.harness_command[0], 0.0)

        # Case 2: 37.5 m, left free, right blocked -> B1 and L1 swerve left (steering_rate > 0)
        for ctrl_name in ("b1", "l1"):
            ctrl1 = make_stage2_controller(ctrl_name, load_stage2_config(seed=202, cpu_kernel="numpy"), condition="K64", family="H1")
            ctrl2 = make_stage2_controller(ctrl_name, load_stage2_config(seed=202, cpu_kernel="numpy"), condition="K64", family="H1")
            d1 = ctrl1.plan_step(cases["H1_25mps_dr37.5_left_free"])
            d2 = ctrl2.plan_step(cases["H1_25mps_dr37.5_left_free"])
            self.assertEqual(d1.status, Stage2Status.OK)
            self.assertGreater(float(d1.harness_command[1]), 0.0)
            self.assertEqual(d1.status, d2.status)
            np.testing.assert_array_equal(d1.harness_command, d2.harness_command)
            if ctrl_name == "l1":
                qc = d1.diagnostics["stage2_l1_quota_check"]
                self.assertTrue(qc["sum_equals_budget"])
                self.assertTrue(qc["active_above_floor"])

    def test_deadline_expiry_triggers_infeasible_zero_steering_brake(self):
        cfg = load_stage2_config(seed=101, cpu_kernel="numpy")
        obs = key_case_observations(cfg)["H1_25mps_dr37.5_left_free"]
        t = [0.0]

        def slow_clock():
            t[0] += 0.030  # exceeds 50 ms within two calls
            return t[0]

        for ctrl_name in ("b0", "b1", "l1"):
            t[0] = 0.0
            ctrl = make_stage2_controller(ctrl_name, cfg, condition="CPU50", clock=slow_clock, family="H1")
            dec = ctrl.plan_step(obs)
            self.assertEqual(dec.status, Stage2Status.INFEASIBLE)
            self.assertIsNone(dec.command)
            self.assertEqual(dec.infeasible_reason, "deadline_missed")
            self.assertTrue(dec.deadline_missed)
            self.assertAlmostEqual(float(dec.harness_command[0]), cfg.vehicle.ax_min_m_s2)
            self.assertAlmostEqual(float(dec.harness_command[1]), 0.0)

    def test_hypothesis_a_margin_enlarges_moving_obstacles_in_h2(self):
        h1 = load_hyp_a_margin_schedule("H1")
        h2a = load_hyp_a_margin_schedule("H2a")
        h2b = load_hyp_a_margin_schedule("H2b")
        self.assertTrue(h1.hypothesis_a_holds)
        self.assertFalse(h1.active)
        self.assertEqual(h1.margin_at(1.0), 0.0)
        self.assertFalse(h2a.hypothesis_a_holds)
        self.assertTrue(h2a.active)
        self.assertGreater(h2a.margin_at(1.0), 0.5)
        self.assertFalse(h2b.hypothesis_a_holds)
        self.assertTrue(h2b.active)
        self.assertGreater(h2b.margin_at(1.0), 0.5)

        cfg = load_stage2_config(seed=101, cpu_kernel="numpy")
        ctrl_plain = make_stage2_controller("b1", cfg, condition="K64", family="H1")
        ctrl_enlarged = make_stage2_controller("b1", cfg, condition="K64", family="H2a")
        # Place a moving obstacle near ego lane boundary so plain passes at t~1.5 s while enlarged collides
        state = np.array([0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0])
        controls = np.zeros((50, 2))
        states = ctrl_plain.planner.model.rollout(state, controls, 0.05)
        from highway_mppi.types import Road
        road = Road(-5.25, 5.25, 3.5)
        moving_obs = (Stage2Obstacle(x=2.0, y=2.55, length=4.8, width=1.8, vx=20.0, vy=0.0, actor_id="adj"),)
        res_plain = ctrl_plain.validator.trajectory(states, controls, road, moving_obs, dt=0.05)
        res_enlarged = ctrl_enlarged.validator.trajectory(states, controls, road, moving_obs, dt=0.05)
        self.assertTrue(bool(res_plain.valid))
        self.assertFalse(bool(res_enlarged.valid))
        self.assertTrue(bool(res_enlarged.collision))

    def test_scene_catalogs_and_test_runner_refusal(self):
        catalogs = build_stage2_catalogs(seed=20261129)
        self.assertEqual(len(catalogs["train"]), 400)
        self.assertEqual(len(catalogs["dev"]), 80)
        self.assertEqual(len(catalogs["test"]), 120)
        self.assertTrue(all(s.town == "Town12" for s in catalogs["train"]))
        self.assertTrue(all(s.town == "Town12" for s in catalogs["dev"]))
        self.assertTrue(all(s.town == "Town13" for s in catalogs["test"]))
        for fam in FAMILIES:
            self.assertEqual(sum(1 for s in catalogs["test"] if s.family == fam), 40)

        # Valid test catalog passes
        validate_test_scenes(catalogs["test"], train_scenes=catalogs["train"], dev_scenes=catalogs["dev"])

        # Leaked dev scene or Town12 scene must be refused by test runner
        with self.assertRaises(ValueError):
            validate_test_scenes([catalogs["dev"][0]], train_scenes=catalogs["train"], dev_scenes=catalogs["dev"])
        relabeled = replace(catalogs["dev"][0], split="test", town="Town13")
        with self.assertRaises(ValueError):
            validate_test_scenes([relabeled], train_scenes=catalogs["train"], dev_scenes=catalogs["dev"])

        # Scene local observation builds cleanly across all families
        cfg = load_stage2_config(seed=101, cpu_kernel="numpy")
        for fam in FAMILIES:
            sample_scene = next(s for s in catalogs["dev"] if s.family == fam)
            obs = scene_to_local_observation(sample_scene, cfg)
            self.assertEqual(obs.state.shape, (7,))

    def test_sign_test_and_v1_submit_gates_and_m0(self):
        self.assertTrue(exact_one_sided_sign_test(5, 0).passed)
        self.assertTrue(exact_one_sided_sign_test(7, 1).passed)
        self.assertTrue(exact_one_sided_sign_test(8, 1).passed)
        self.assertFalse(exact_one_sided_sign_test(4, 0).passed)
        self.assertFalse(exact_one_sided_sign_test(8, 2).passed)

        # Construct synthetic 3-seed test runs where L1 wins 8-1 in H1 and ties in H2a/H2b
        runs = []
        labels = {}
        for fam in FAMILIES:
            for i in range(10):
                sid = f"test-{fam}-{i:02d}"
                labels[sid] = "verified_avoidable" if i < 9 else "unresolved"
                for seed in (101, 202, 303):
                    b1_contact = (fam == "H1" and i < 8)
                    l1_contact = (fam == "H1" and i == 8 and seed == 101)
                    for ctrl, contact in (("b1", b1_contact), ("l1", l1_contact)):
                        runs.append({
                            "scene_id": sid,
                            "family": fam,
                            "controller": ctrl,
                            "seed": seed,
                            "contact": contact,
                            "road_departure": False,
                            "completed": not contact,
                            "exit_taken": (fam == "H2b" and not contact),
                            "cycle_latencies_ms": [35.0, 41.0],
                            "deadline_misses": 0,
                            "total_cycles": 2,
                            "infeasible_cycles": 0,
                            "all_statuses_valid": True,
                            "speed_at_contact_mps": 12.0 if contact else None,
                            "escaped_within_3_cycles": not contact,
                        })

        # Unreviewed new failure blocks adoption until reviewed
        rep_unrev = evaluate_v1_submit_gates(runs, labels, candidate="l1", baseline="b1")
        self.assertTrue(rep_unrev.families["H1"].all_gates_passed)
        self.assertFalse(rep_unrev.adopt_candidate)

        rep_rev = evaluate_v1_submit_gates(
            runs, labels, candidate="l1", baseline="b1",
            reviewed_failure_ids={"test-H1-08:101"},
        )
        self.assertTrue(rep_rev.adopt_candidate)
        self.assertEqual(rep_rev.decision, "adopt_candidate")

        # M0 evaluation check
        m0 = evaluate_m0(runs, labels, current_samples=512)
        self.assertEqual(m0.enlarge_footprint_families, ("H2a", "H2b"))
        self.assertTrue(m0.hypothesis_b_holds)
        self.assertFalse(m0.hypothesis_c_holds)
        self.assertTrue(m0.hypothesis_d_holds)
        self.assertEqual(m0.next_action, "freeze_l1_drop_l2_proceed_stage4")

    def test_offline_escape_search_requires_carla_replay_for_verified_avoidable(self):
        cfg = load_stage2_config(seed=101, cpu_kernel="numpy")
        obs = key_case_observations(cfg)["H1_25mps_dr37.5_left_free"]
        # Without CARLA replay callback -> must remain unresolved even if offline escape found
        lbl_no_replay = offline_escape_search(
            obs, cfg, scene_id="kc2", family="H1", budget_multiplier=2, seed=101, carla_replay_fn=None
        )
        self.assertTrue(lbl_no_replay.offline_escape_found)
        self.assertEqual(lbl_no_replay.label, "unresolved")

        lbl_replayed = offline_escape_search(
            obs, cfg, scene_id="kc2", family="H1", budget_multiplier=2, seed=101, carla_replay_fn=lambda seq: True
        )
        self.assertEqual(lbl_replayed.label, "verified_avoidable")


if __name__ == "__main__":
    unittest.main()

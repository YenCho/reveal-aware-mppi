"""Offline teacher regressions; CARLA server and learned weights are unnecessary."""

from dataclasses import replace
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from scripts.b1_planner import load_b1_config
from highway_mppi.cem_teacher import CEMSettings, CEMTeacher, teacher_config_hash
from highway_mppi.modes import MODES, mode_centers, mode_predicate
from highway_mppi.types import Observation, Obstacle, Road, Route


ROOT = Path(__file__).resolve().parents[1]


class CEMTeacherTests(unittest.TestCase):
    def setUp(self):
        config = load_b1_config(cpu_kernel="numpy")
        self.config = replace(
            config,
            timing=replace(config.timing, planner_dt_s=.1, simulator_dt_s=.01,
                           horizon_steps=25),
            vehicle=replace(config.vehicle, integration_dt_s=.01),
            carla_physics=replace(config.carla_physics, max_substep_delta_time_s=.01),
        )
        self.settings = CEMSettings(samples_per_mode=12, iterations=2,
                                    dense_candidates=1, elite_keep=2, seed=19)
        self.observation = Observation(
            state=np.array([0., 0., 0., 12., 0., 0., 0.]),
            road=Road(-5.25, 5.25), obstacles=(), sim_time_s=1.,
            target_speed_m_s=12., goal_x_m=100.,
            route=Route(((0., 0.), (200., 0.))),
        )

    def test_labels_and_each_exported_elite_pass_dense_and_mode_checks(self):
        teacher = CEMTeacher(self.config, self.settings)
        result = teacher.label(self.observation)
        self.assertEqual(result["targets"].shape, (4, 25, 2))
        self.assertTrue(result["valid"][0])
        self.assertTrue(result["valid"][1])
        self.assertGreaterEqual(int(result["valid"].sum()), 3)
        for index, mode in enumerate(MODES):
            for sequence in result["elite_controls"][index]:
                proof = teacher.validator.validate_plan(
                    self.observation.state, sequence, self.observation.road, (),
                )
                self.assertTrue(proof.valid, mode)
                self.assertTrue(proof.braking.stopped, mode)
                self.assertTrue(mode_predicate(mode, proof.states, sequence, self.observation), mode)
            if result["valid"][index]:
                np.testing.assert_array_equal(result["targets"][index], result["elite_controls"][index][0])
                self.assertTrue(np.isfinite(result["costs"][index]))
        # Metadata is ready for a strict JSON manifest, including failed modes.
        json.dumps(result["diagnostics"], allow_nan=False)

    def test_fixed_seed_reproduces_targets_without_reusing_search_state(self):
        teacher = CEMTeacher(self.config, self.settings)
        first = teacher.label(self.observation)
        second = teacher.label(self.observation)
        np.testing.assert_array_equal(first["targets"], second["targets"])
        np.testing.assert_array_equal(first["valid"], second["valid"])
        np.testing.assert_array_equal(first["costs"], second["costs"])
        self.assertEqual(first["diagnostics"]["rollouts"], second["diagnostics"]["rollouts"])

    def test_collision_at_initial_state_exports_no_false_feasibility_labels(self):
        observation = replace(self.observation, obstacles=(Obstacle(0., 0., 4.6, 1.8),))
        result = CEMTeacher(self.config, self.settings).label(observation)
        self.assertFalse(result["valid"].any())
        self.assertTrue(np.isfinite(result["targets"]).all())
        self.assertTrue(np.isinf(result["costs"]).all())
        self.assertTrue(all(len(elite) == 0 for elite in result["elite_controls"]))
        self.assertEqual(result["diagnostics"]["status"], "no_valid_found")
        self.assertNotIn("infeasible", json.dumps(result["diagnostics"]))

    def test_unavailable_left_geometry_is_masked_and_other_modes_stay_separate(self):
        observation = replace(self.observation, road=Road(-5.25, 1.75))
        result = CEMTeacher(self.config, self.settings).label(observation)
        self.assertFalse(result["valid"][2])
        self.assertEqual(result["diagnostics"]["modes"]["left"]["status"], "inactive_geometry")
        self.assertEqual(result["elite_controls"][2].shape, (0, 25, 2))
        self.assertTrue(result["valid"][0])
        self.assertTrue(result["valid"][1])

    def test_nonfinite_observation_fails_before_rollout(self):
        state = self.observation.state.copy()
        state[3] = np.nan
        result = CEMTeacher(self.config, self.settings).label(replace(self.observation, state=state))
        self.assertEqual(result["diagnostics"]["status"], "invalid_observation")
        self.assertEqual(result["diagnostics"]["rollouts"], 0)
        self.assertFalse(result["valid"].any())

    def test_braking_response_changes_semantic_hash(self):
        altered = replace(self.config, carla_braking_response=replace(
            self.config.carla_braking_response, delay_s=.3))
        self.assertNotEqual(teacher_config_hash(self.config), teacher_config_hash(altered))

    def test_mode_objective_and_order_change_semantic_hash_but_rng_seed_does_not(self):
        original = teacher_config_hash(self.config)
        changed_objective = replace(self.config, planner=replace(
            self.config.planner, mode_terminal_cost=self.config.planner.mode_terminal_cost + 1.))
        self.assertNotEqual(original, teacher_config_hash(changed_objective))
        with patch("highway_mppi.cem_teacher.MODES", ("brake", "keep", "left", "right")):
            self.assertNotEqual(original, teacher_config_hash(self.config))
        changed_seed = replace(self.config, runtime=replace(self.config.runtime, seed=202))
        self.assertEqual(original, teacher_config_hash(changed_seed))

    def test_passed_carla_validator_must_match_config_braking_response(self):
        from scripts.b1.validation import CarlaValidator

        model = CEMTeacher(self.config, self.settings).model
        matching = CarlaValidator(model, self.config.timing, self.config.validation,
                                  braking_response=self.config.carla_braking_response)
        CEMTeacher(self.config, self.settings, validator=matching)
        different = CarlaValidator(model, self.config.timing, self.config.validation,
                                   braking_response=replace(self.config.carla_braking_response,
                                                            deceleration_m_s2=4.0))
        with self.assertRaisesRegex(ValueError, "braking response differs"):
            CEMTeacher(self.config, self.settings, validator=different)

    def test_large_coverage_bounds_preserve_existing_targets_and_costs(self):
        teacher = CEMTeacher(self.config, self.settings)
        unrestricted = teacher.label(self.observation)
        bounded = teacher.label(self.observation, coverage_bounds=(-20., 200.))
        np.testing.assert_array_equal(unrestricted["targets"], bounded["targets"])
        np.testing.assert_array_equal(unrestricted["valid"], bounded["valid"])
        np.testing.assert_array_equal(unrestricted["costs"], bounded["costs"])
        self.assertEqual(bounded["diagnostics"]["coverage_bounds"], [-20., 200.])
        self.assertEqual(bounded["diagnostics"]["coverage_dense_rejections"], 0)

    def test_short_coverage_rejects_all_labels_instead_of_exporting_outside_support(self):
        teacher = CEMTeacher(self.config, self.settings)
        # The initial center fits, but its 4.6 m footprint already exceeds
        # these bounds.  Checking centers alone would miss this violation.
        result = teacher.label(self.observation, coverage_bounds=(-2., 2.))
        self.assertFalse(result["valid"].any())
        self.assertTrue(all(len(bank) == 0 for bank in result["elite_controls"]))
        self.assertGreater(result["diagnostics"]["coverage_coarse_rejections"], 0)
        self.assertGreater(result["diagnostics"]["coverage_dense_rejections"], 0)
        self.assertEqual(result["diagnostics"]["status"], "no_valid_found")

    def test_stop_extension_outside_coverage_rejects_an_otherwise_valid_seed(self):
        teacher = CEMTeacher(self.config, self.settings)
        keep = mode_centers(self.observation, self.config)[0]
        proof = teacher.validator.validate_plan(self.observation.state, keep,
                                                self.observation.road, ())
        self.assertTrue(proof.valid)
        # Straight cruise fits its horizon; its stopping extension travels
        # farther.  Select a bound strictly between the two front extents.
        half_length = self.config.vehicle.length_m / 2
        horizon_front = float(proof.states[:, 0].max() + half_length)
        stop_front = float(proof.braking.states[:, 0].max() + half_length)
        self.assertGreater(stop_front, horizon_front)
        bound = (horizon_front + stop_front) / 2
        result = teacher.label(self.observation, coverage_bounds=(-10., bound))
        witness = next(row for row in result["diagnostics"]["modes"]["keep"]["seed_witnesses"]
                       if row["label"] == "legacy_keep")
        self.assertFalse(witness["valid"])
        self.assertGreater(result["diagnostics"]["modes"]["keep"]["coverage_dense_rejections"], 0)
        for bank in result["elite_controls"]:
            for sequence in bank:
                checked = teacher.validator.validate_plan(self.observation.state, sequence,
                                                          self.observation.road, ())
                for states in (checked.states, checked.braking.states):
                    extent = (self.config.vehicle.length_m / 2 * np.abs(np.cos(states[:, 2]))
                              + self.config.vehicle.width_m / 2 * np.abs(np.sin(states[:, 2])))
                    self.assertTrue(np.all(states[:, 0] + extent <= bound + 1e-9))

    def test_highd_15m_rejects_braking_witness_outside_delayed_stop(self):
        from highway_mppi.dynamics import BicycleModel
        from scripts.b1.validation import CarlaValidator

        cfg = load_b1_config(cpu_kernel="numpy")
        validator = CarlaValidator(BicycleModel(cfg.vehicle, cpu_kernel="numpy"),
            cfg.timing, cfg.validation, braking_response=cfg.carla_braking_response)
        teacher = CEMTeacher(cfg, CEMSettings(samples_per_mode=4, iterations=1, dense_candidates=1),
                             validator=validator)
        controls = np.tile([-6.73, 0.0], (cfg.timing.horizon_steps, 1))
        controls[:3, 0] = -.97
        proof = validator.validate_plan(self.observation.state, controls, self.observation.road,
                                        (), capture_response=True)
        self.assertTrue(proof.valid and proof.braking.stopped)
        half = cfg.vehicle.length_m / 2
        nominal_front = max(path[:, 0].max() + half for path in (proof.states, proof.braking.states))
        delayed_front = max(path[:, 0].max() + half for path in proof.response_states)
        self.assertAlmostEqual(nominal_front, 14.53, places=2)
        self.assertAlmostEqual(delayed_front, 19.94, places=2)
        with patch("highway_mppi.cem_teacher.deterministic_seed_bank",
                   return_value=([controls], ["visibility_regression"])):
            result = teacher.label(self.observation, coverage_bounds=(-10, 15))
        self.assertFalse(result["diagnostics"]["modes"]["brake"]["seed_witnesses"][0]["valid"])
        self.assertFalse(result["valid"].any())

    def test_teacher_restores_snapshot_inputs_and_clears_unknown_real_history(self):
        from highway_mppi.dynamics import BicycleModel
        from scripts.b1.validation import CarlaValidator

        cfg = self.config
        validator = CarlaValidator(BicycleModel(cfg.vehicle, cpu_kernel="numpy"),
            cfg.timing, cfg.validation, braking_response=cfg.carla_braking_response)
        teacher = CEMTeacher(cfg, CEMSettings(samples_per_mode=4, iterations=1, dense_candidates=1),
                             validator=validator)
        # The obstacle at the initial pose keeps this a short test.
        observation = replace(self.observation, obstacles=(Obstacle(0., 0., 4.6, 1.8),))
        holds = [{"start_offset_s": -.05, "duration_s": .05, "control": [3., 0.]}]
        diagnostics = teacher.label(observation, applied_history=holds)["diagnostics"]
        self.assertEqual(diagnostics["previous_control_for_cost"], [3., 0.])
        self.assertEqual(diagnostics["input_history"], "recorded_applied_holds")
        brakes = np.tile([cfg.vehicle.ax_min_m_s2, 0.], (30, 1))
        self.assertEqual(validator._achieved_inputs(brakes, .01)[0, 0], 3.)
        diagnostics = teacher.label(observation)["diagnostics"]
        self.assertEqual(diagnostics["input_history"], "unavailable_assumed_coasting")
        self.assertEqual(validator._achieved_inputs(brakes, .01)[0, 0], 0.)

    def test_coverage_bounds_require_two_finite_ordered_coordinates(self):
        teacher = CEMTeacher(self.config, self.settings)
        for bounds in ((1., 1.), (2., 1.), (np.nan, 10.), (), (1., 2., 3.)):
            with self.subTest(bounds=bounds), self.assertRaisesRegex(ValueError, "coverage_bounds"):
                teacher.label(self.observation, coverage_bounds=bounds)


if __name__ == "__main__":
    unittest.main()

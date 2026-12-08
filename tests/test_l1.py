"""Reveal-aware sampling math and closed-loop planner contracts; no server used."""

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from highway_mppi.reveal import (
    RevealAwareMPPI, RevealConfig, allocate_mode_counts, sample_statistics, summarize_l1_cycles,
)
from highway_mppi.modes import MODES, mode_centers
from highway_mppi.anytime import AnytimeFourModeMPPI
from highway_mppi.execution_history import ExecutableSequence
from highway_mppi.types import ROUTE_END_OBSTACLE_ID, Observation, Obstacle, PlannerStatus, Road, Route
from scripts.b1_planner import make_b1_planner
from scripts.l1_planner import load_l1_config, make_l1_planner


def observation(*, state=None, obstacles=(), time_s=0.0):
    return Observation(
        np.array([0, 0, 0, 12, 0, 0, 0], dtype=float)
        if state is None else np.asarray(state, dtype=float),
        Road(-5.25, 5.25), tuple(obstacles), time_s, 12.0, 200.0,
        Route(((-10.0, 0.0), (500.0, 0.0))),
    )


def statistics_batch(ids, valid, weights, *, deterministic=None):
    return {
        "ids": np.asarray(ids, dtype=int),
        "valid": np.asarray(valid, dtype=bool),
        "log_weights": np.asarray(weights, dtype=float),
        "deterministic": np.zeros(len(ids), dtype=bool)
        if deterministic is None else np.asarray(deterministic, dtype=bool),
    }


class AllocationTests(unittest.TestCase):
    def test_exact_proportional_counts_include_exploration_floor(self):
        counts = allocate_mode_counts(108, np.ones(4, dtype=bool), [1, 2, 3, 4])
        np.testing.assert_array_equal(counts, [12, 22, 32, 42])

    def test_inactive_mode_has_no_slots_even_when_its_score_is_large(self):
        counts = allocate_mode_counts(14, [True, True, False, True], [1, 3, 1000, 0])
        np.testing.assert_array_equal(counts, [4, 8, 0, 2])

    def test_zero_scores_and_integer_remainders_preserve_exact_budget(self):
        for count in (8, 9, 63, 64, 65, 128):
            with self.subTest(samples=count):
                quotas = allocate_mode_counts(count, [True] * 4, [0] * 4)
                self.assertEqual(int(quotas.sum()), count)
                self.assertTrue(np.all(quotas >= 2))
                self.assertLessEqual(int(quotas.max() - quotas.min()), 1)
                self.assertTrue(np.issubdtype(quotas.dtype, np.integer))

    def test_sharpening_scores_favors_the_surviving_mode(self):
        uniform = allocate_mode_counts(64, [True] * 4, [1, 2, 4, 8], beta=1.0)
        sharpened = allocate_mode_counts(64, [True] * 4, [1, 2, 4, 8], beta=2.0)
        self.assertEqual(int(sharpened.sum()), 64)
        self.assertGreater(sharpened[3], uniform[3])
        self.assertTrue(np.all(sharpened >= 2))

    def test_invalid_allocation_inputs_are_rejected(self):
        for args in (
            (7, [True] * 4, [1] * 4),
            (64, [False] * 4, [1] * 4),
            (64, [True] * 4, [1, -1, 1, 1]),
            (64, [True] * 4, [1, np.nan, 1, 1]),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                allocate_mode_counts(*args)


class SampleStatisticsTests(unittest.TestCase):
    def test_quota_ema_uses_per_draw_quality_under_unequal_execution(self):
        counts = np.array([8, 2, 4, 1])
        ids = np.repeat(np.arange(len(MODES)), counts)
        stats = sample_statistics([statistics_batch(ids, np.ones(len(ids)), np.zeros(len(ids)))])
        config = load_l1_config(cpu_kernel="numpy")
        normalized = make_l1_planner(config, condition="K64")
        historical = make_l1_planner(config, condition="K64",
                                     l1_config=RevealConfig(ess_quota_metric="raw_ess"))
        with patch("highway_mppi.anytime.sample_statistics", return_value=stats):
            normalized_row = normalized.plan(observation()).diagnostics["l1"]
            historical_row = historical.plan(observation()).diagnostics["l1"]

        self.assertEqual(normalized_row["ess_quota_metric"], "normalized_ess")
        np.testing.assert_array_equal(normalized_row["allocation_scores_after"], np.ones(len(MODES)))
        np.testing.assert_array_equal(normalized.mode_sample_counts(observation(), 64), [16] * 4)
        self.assertEqual(historical_row["ess_quota_metric"], "raw_ess")
        np.testing.assert_array_equal(historical_row["allocation_scores_after"], (1 + counts) / 2)
        self.assertGreater(historical.mode_sample_counts(observation(), 64)[0], 16)
        self.assertIs(normalized_row["statistics"], historical_row["statistics"])

    def test_quota_ema_distinguishes_invalid_from_unexecuted_work(self):
        stats = sample_statistics([statistics_batch([0, 0, 1, 2], [True, False, False, True],
                                                   [0, 0, 0, 0], deterministic=[False, False, False, True])])
        planner = make_l1_planner(load_l1_config(cpu_kernel="numpy"), condition="K64")
        with patch("highway_mppi.anytime.sample_statistics", return_value=stats):
            row = planner.plan(observation()).diagnostics["l1"]

        self.assertEqual(stats["modes"]["keep"]["normalized_ess"], 0.5)
        self.assertEqual(stats["modes"]["brake"]["normalized_ess"], 0.0)
        self.assertIsNone(stats["modes"]["left"]["normalized_ess"])
        self.assertIsNone(stats["modes"]["right"]["normalized_ess"])
        self.assertEqual(row["allocation_scores_after"], [0.75, 0.5, 1.0, 1.0])

    def test_ess_quota_ablation_keeps_the_ess_detector_active(self):
        settings = RevealConfig(normalized_ess_threshold=0.02, ess_quota_enabled=False)
        planner = make_l1_planner(load_l1_config(cpu_kernel="numpy"), condition="K64",
                                  l1_config=settings)
        logs = np.full(64, -1000.)
        logs[0] = 0
        planner._previous_statistics = sample_statistics(
            [statistics_batch(np.zeros(64), np.ones(64), logs)]
        )
        planner.allocation_scores[:] = [10., 1., 1., 1.]
        row = planner.plan(observation()).diagnostics["l1"]
        self.assertEqual(row["reasons"], ["ess_collapse"])
        self.assertFalse(row["ess_quota_reallocated"])
        self.assertEqual(len(set(row["quotas"].values())), 1)

    def test_strict_ess_threshold_and_reallocation_are_distinct(self):
        planner = make_l1_planner(load_l1_config(cpu_kernel="numpy"), condition="K64")
        cycles = []
        for count in (64, 128, 200, 201):
            logs = np.full(count, -1000.)
            logs[0] = 0
            stats = sample_statistics([statistics_batch(np.zeros(count), np.ones(count), logs)])
            planner._previous_statistics = stats
            planner.allocation_scores[:] = [10., 1., 1., 1.]
            row = planner.plan(observation()).diagnostics["l1"]
            row["phase"] = "reveal_first_three" if count in (200, 201) else "normal"
            self.assertAlmostEqual(row["detector_previous_statistics"]["normalized_ess"], 1 / count)
            self.assertEqual(row["reasons"], ["ess_collapse"] if count == 201 else [])
            self.assertTrue(row["ess_quota_reallocated"])
            cycles.append(row)
        cycles.append({**cycles[-1], "reasons": ["valid_fraction", "ess_collapse"]})
        phases = summarize_l1_cycles(cycles)["by_phase"]
        self.assertEqual(phases["normal"]["ess_reset_cycles"], 0)
        self.assertEqual(phases["normal"]["ess_quota_reallocation_cycles"], 2)
        self.assertEqual(phases["reveal_first_three"]["single_reason"], {"ess_collapse": 1})
        self.assertEqual(phases["reveal_first_three"]["overlapping_reasons"],
                         {"ess_collapse + valid_fraction": 1})
        self.assertEqual(phases["post_reveal"]["cycles"], 0)

    def test_missing_samples_are_unavailable_instead_of_a_collapse(self):
        for batches in ([], [statistics_batch([0], [True], [1000], deterministic=[True])]):
            with self.subTest(batches=batches):
                stats = sample_statistics(batches)
                self.assertEqual(stats["executed_stochastic"], 0)
                self.assertEqual(stats["valid_stochastic"], 0)
                self.assertIsNone(stats["valid_fraction"])
                self.assertIsNone(stats["normalized_ess"])

    def test_ess_combines_chunks_and_ignores_deterministic_seed_weights(self):
        first = statistics_batch([0, 0, 1, 2], [True, True, False, True],
                                 [0, 1000, -1, np.log(3)],
                                 deterministic=[False, True, False, False])
        second = statistics_batch([0, 2, 2, 3], [True, True, False, False],
                                  [np.log(2), 0, 1000, -np.inf])
        stats = sample_statistics([first, second])
        self.assertEqual(stats["executed_stochastic"], 7)
        self.assertEqual(stats["valid_stochastic"], 4)
        self.assertAlmostEqual(stats["valid_fraction"], 4 / 7)
        self.assertEqual(stats["modes"]["keep"]["executed"], 2)
        self.assertEqual(stats["modes"]["keep"]["valid"], 2)
        self.assertAlmostEqual(stats["modes"]["keep"]["ess"], 9 / 5)
        self.assertAlmostEqual(stats["modes"]["left"]["ess"], 16 / 10)
        self.assertAlmostEqual(stats["modes"]["left"]["normalized_ess"], (16 / 10) / 3)
        self.assertEqual(stats["modes"]["brake"]["ess"], 0)
        self.assertAlmostEqual(stats["normalized_ess"], (9 / 5 + 16 / 10) / 7)
        self.assertTrue(np.isfinite(stats["normalized_ess"]))
        self.assertGreater(stats["normalized_ess"], 0)
        self.assertLessEqual(stats["normalized_ess"], 1)

    def test_genuine_all_invalid_samples_report_zero_survival_and_ess(self):
        stats = sample_statistics([statistics_batch([0, 1, 2, 3], [False] * 4, [0] * 4)])
        self.assertEqual(stats["executed_stochastic"], 4)
        self.assertEqual(stats["valid_fraction"], 0)
        self.assertEqual(stats["normalized_ess"], 0)

    def test_degradation_reset_expires_and_rearms_only_after_measured_recovery(self):
        config = load_l1_config(cpu_kernel="numpy")
        settings = RevealConfig(sample_quality_reset="on_degradation")
        planner = make_l1_planner(config, condition="K64", l1_config=settings)
        empty = sample_statistics([])
        low = sample_statistics([statistics_batch([0], [False], [0])])
        healthy = sample_statistics([statistics_batch([0], [True], [0])])
        observed = [low, low, empty, low, healthy, low]
        rows = []
        for index, evidence in enumerate(observed):
            planner._previous_statistics = evidence
            rows.append(planner.plan(observation(time_s=index * .05)).diagnostics["l1"])

        reasons = ["valid_fraction", "ess_collapse"]
        self.assertEqual([row["reasons"] for row in rows], [reasons, [], [], [], [], reasons])
        self.assertEqual([row["suppressed_sample_quality_reasons"] for row in rows],
                         [[], reasons, [], reasons, [], []])
        self.assertEqual([row["covariance_scale"] for row in rows], [4., 4., 4., 1., 1., 4.])
        summary = summarize_l1_cycles([{**row, "phase": "normal"} for row in rows])
        self.assertEqual(summary["by_phase"]["normal"]["sample_quality_repeat_suppressions"],
                         {"valid_fraction": 2, "ess_collapse": 2})

    def test_degradation_reset_does_not_mask_hard_warm_start_invalidation(self):
        config = load_l1_config(cpu_kernel="numpy")
        planner = make_l1_planner(config, condition="K64",
                                  l1_config=RevealConfig(sample_quality_reset="on_degradation"))
        low = sample_statistics([statistics_batch([0], [False], [0])])
        initial = observation()
        planner._previous_statistics = low
        first = planner.plan(initial)
        self.assertEqual(first.status, PlannerStatus.VALID)
        planner.notify_applied(first.command, 0., .05, output=first)
        planner._previous_statistics = low
        next_state = planner.model.rollout(initial.state, first.command[None], .05)[-1]
        revealed = observation(state=next_state, time_s=.05,
                               obstacles=[Obstacle(20, 0, 4.5, 1.8, actor_id="new")])
        row = planner.plan(revealed).diagnostics["l1"]
        self.assertIn("warm_start_invalid", row["reasons"])
        self.assertEqual(row["suppressed_sample_quality_reasons"], ["valid_fraction", "ess_collapse"])
        self.assertEqual(row["widening_remaining"], planner.reveal_config.widening_cycles)

    def test_clear_road_degradation_policy_preserves_repeated_resets_with_observed_obstacles(self):
        config = load_l1_config(cpu_kernel="numpy")
        settings = RevealConfig(sample_quality_reset="on_degradation_without_obstacles")
        planner = make_l1_planner(config, condition="K64", l1_config=settings)
        planner._previous_statistics = sample_statistics([statistics_batch([0], [False], [0])])
        route_end = Obstacle(150, 0, 1., 200., actor_id=ROUTE_END_OBSTACLE_ID)
        clear = (route_end,)
        occupied = (Obstacle(100, 0, 4.5, 1.8), route_end)
        reasons = ["valid_fraction", "ess_collapse"]
        for obstacles, active in (((), True), (clear, False), (occupied, True), (occupied, True), (clear, False)):
            planner.starting_centers(observation(obstacles=obstacles))
            self.assertEqual(planner._l1["reasons"], reasons if active else [])
            self.assertEqual(planner._l1["suppressed_sample_quality_reasons"], [] if active else reasons)
            self.assertEqual(planner._l1["physical_obstacles_observed"], obstacles == occupied)

    def test_log_weight_offset_does_not_change_ess(self):
        reference = sample_statistics([statistics_batch([0] * 3, [True] * 3, [0, 1, 2])])
        shifted = sample_statistics([statistics_batch([0] * 3, [True] * 3, [10000, 10001, 10002])])
        self.assertAlmostEqual(reference["modes"]["keep"]["ess"],
                               shifted["modes"]["keep"]["ess"])
        self.assertAlmostEqual(reference["normalized_ess"], shifted["normalized_ess"])


class ExecutableHorizonTests(unittest.TestCase):
    def test_partial_suffix_uses_braking_tail_then_stationary_brake_hold(self):
        sequence = ExecutableSequence(
            1, np.array([[-2., .1], [-3., .2]]), .05,
            np.array([[-4., .3], [-5., .4], [-6., .5]]), .01,
            "brake", None, 0., 0., consumed_s=.075,
        )
        controls, details = sequence.remaining_horizon(.05, 4, [-7., 0.])
        np.testing.assert_array_equal(controls, [[-3., .2], [-6., .5], [-7., 0.], [-7., 0.]])
        self.assertTrue(details["fixed_horizon"])
        self.assertTrue(details["regridded_partial_hold"])
        self.assertEqual(details["terminal_hold_rows"], 2)
        self.assertFalse(details["zero_padding"])


class RevealPlannerTests(unittest.TestCase):
    def setUp(self):
        self.config = load_l1_config(cpu_kernel="numpy")

    def test_reveal_configuration_is_immutable_and_rejects_invalid_limits(self):
        config = RevealConfig()
        with self.assertRaises(FrozenInstanceError):
            config.widening_cycles = 100
        for overrides in (
            {"cost_floor": 0}, {"covariance_scale": -1},
            {"widening_cycles": -1}, {"score_smoothing": 2},
            {"valid_fraction_threshold": -0.1}, {"allocation_beta": -1},
            {"ess_quota_metric": "unknown"}, {"sample_quality_reset": "unknown"},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replace(config, **overrides)

    def test_fixed_budget_counts_backup_in_the_same_k(self):
        for condition, count in (("K64", 64), ("K128", 128)):
            with self.subTest(condition=condition):
                planner = make_l1_planner(self.config, condition=condition)
                self.assertIsInstance(planner, RevealAwareMPPI)
                output = planner.plan(observation())
                self.assertEqual(output.diagnostics["distinct_proposal_slots_executed"], count)
                self.assertTrue(np.isfinite(output.command).all())
                self.assertIn(output.status, (PlannerStatus.VALID, PlannerStatus.VERIFIED_STOP))
                self.assertIn("l1", output.diagnostics)
                self.assertLessEqual(abs(output.command[1]),
                                     self.config.vehicle.steering_rate_max_rad_s)
                self.assertGreaterEqual(output.command[0], self.config.vehicle.ax_min_m_s2)

    def test_unobserved_stochastic_samples_do_not_trigger_first_cycle_reset(self):
        planner = make_l1_planner(self.config, condition="K64")
        output = planner.plan(observation())
        self.assertFalse(output.diagnostics["l1"]["invalidated"])
        self.assertEqual(output.diagnostics["l1"]["covariance_scale"], 1)

    def test_factory_floor_preserves_stochastic_search_in_low_score_modes(self):
        planner = make_l1_planner(self.config, condition="K64")
        # A failed lateral maneuver can have a zero score. Its floor must
        # retain random search beyond the two deterministic mode seeds.
        planner.allocation_scores[:] = [1e12, 0, 0, 0]
        output = planner.plan(observation())
        evidence = output.diagnostics["l1"]
        self.assertEqual(sum(evidence["quotas"].values()), 64)
        for mode in ("left", "right"):
            with self.subTest(mode=mode):
                self.assertGreater(evidence["quotas"][mode], 2)
                self.assertGreater(evidence["statistics"]["modes"][mode]["executed"], 0)

    def test_direct_candidates_preserve_both_b1_and_carla_lateral_escapes(self):
        for carla_recovery, speed in ((False, 12.0), (True, 0.0)):
            with self.subTest(carla_recovery=carla_recovery):
                reference = make_b1_planner(self.config, condition="K64",
                                            carla_recovery=carla_recovery)
                planner = make_l1_planner(self.config, condition="K64",
                                          carla_recovery=carla_recovery)
                current = observation(state=[0, 0, 0, speed, 0, 0, 0],
                                      obstacles=[Obstacle(24, 0, 4.5, 1.8)])
                centers = mode_centers(current, self.config)
                original = reference.direct_candidate_seeds(
                    current, centers, hazard=True, incumbent_available=False)
                planner._l1 = {"backup": {}}
                actual = planner.direct_candidate_seeds(
                    current, centers, hazard=True, incumbent_available=False)
                self.assertEqual({row["mode"] for row in original}, {"left", "right"})
                self.assertEqual(len(actual), len(original) + 1)
                for expected, retained in zip(original, actual, strict=False):
                    self.assertEqual(retained["mode"], expected["mode"])
                    self.assertEqual(retained["label"], expected["label"])
                    np.testing.assert_array_equal(retained["controls"], expected["controls"])
                self.assertEqual(actual[-1]["mode"], "brake")

    def test_stored_backup_has_a_deterministic_brake_stream_slot_inside_k(self):
        planner = make_l1_planner(self.config, condition="K64")
        current = observation()
        planner.plan(current)
        centers = mode_centers(current, self.config)
        proposals = planner.direct_candidate_seeds(
            current, centers, hazard=False, incumbent_available=False)
        backup = proposals[-1]
        self.assertEqual(backup["label"], "l1_braking_backup")
        with patch.object(planner.validator, "validate_plan", side_effect=AssertionError(
                "preparing a stream must not require direct dense admission")):
            stream = planner.prepare_stream(current, centers, 64)
        self.assertEqual(len(stream["raw"]), 64)
        self.assertEqual(int(stream["counts"].sum()), 64)
        rows = np.flatnonzero(stream["ids"] == MODES.index("brake"))
        self.assertEqual(stream["seed_labels"][int(rows[0])], "legacy_brake")
        self.assertEqual(stream["seed_labels"][int(rows[1])], "l1_braking_backup")
        self.assertTrue(stream["deterministic"][rows[1]])
        np.testing.assert_array_equal(stream["raw"][rows[1]], backup["controls"])
        np.testing.assert_array_equal(stream["controls"][rows[1]],
                                      planner.bounded_sequence(backup["controls"]))
        self.assertTrue(np.any(~stream["deterministic"][rows]))

    @unittest.skipUnless((ROOT / "src/highway_mppi/_native/libhighway_cpu.so").exists(),
                         "build the optional C++ kernel to check consecutive nominal cycles")
    def test_clear_nominal_cycles_do_not_repeatedly_invalidate_a_valid_warm_start(self):
        config = load_l1_config(cpu_kernel="cpp")
        # A count budget keeps this regression independent of host load while
        # retaining the large proposal population used by the CPU50 profile.
        config = replace(config, planner=replace(config.planner, samples=512))
        planner = RevealAwareMPPI(config, strategy="chunked", chunk_size=32,
                                  strong_brake_seeds=True, max_final_validations=4,
                                  reserved_stop_validations=1,
                                  admission_mode="fixed_rollouts", executed_rollout_limit=512)
        planner.execution_history.explicit_feedback = True
        state = observation().state
        for index in range(3):
            with self.subTest(cycle=index):
                output = planner.plan(observation(state=state, time_s=index * .05))
                self.assertEqual(output.status, PlannerStatus.VALID)
                self.assertFalse(output.diagnostics["l1"]["invalidated"],
                                 output.diagnostics["l1"]["reasons"])
                planner.notify_applied(output.command, index * .05, .05, output=output)
                state = planner.model.rollout(state, output.command[None], .05)[-1]

    def test_revealed_hazard_invalidates_previous_plan_including_negative_cost_case(self):
        planner = make_l1_planner(self.config, condition="K64")
        initial = observation()
        first = planner.plan(initial)
        self.assertEqual(first.status, PlannerStatus.VALID)
        self.assertLess(first.diagnostics["selected_task_cost"], 0)
        planner.notify_applied(first.command, 0.0, .05, output=first)
        next_state = planner.model.rollout(initial.state, first.command[None], .05)[-1]
        revealed = observation(state=next_state, time_s=.05,
                               obstacles=[Obstacle(20, 0, 4.5, 1.8, actor_id="revealed")])
        second = planner.plan(revealed)
        self.assertTrue(second.diagnostics["l1"]["invalidated"])
        self.assertGreater(second.diagnostics["l1"]["covariance_scale"], 1)
        self.assertTrue(np.isfinite(second.command).all())
        self.assertEqual(second.diagnostics["distinct_proposal_slots_executed"], 64)

    def test_widening_expires_after_configured_cycles_without_another_event(self):
        settings = replace(RevealConfig(), valid_fraction_threshold=0, normalized_ess_threshold=0)
        planner = make_l1_planner(self.config, condition="K64", l1_config=settings)
        initial = planner.plan(observation())
        planner.notify_applied(initial.command, 0.0, .05, output=initial)
        hazard = observation(time_s=.05, obstacles=[Obstacle(20, 0, 4.5, 1.8)])
        measured_sigma = []
        proposal_parameters = planner.proposal_parameters

        def capture_sigma(current_observation, centers):
            means, sigma = proposal_parameters(current_observation, centers)
            measured_sigma.append(sigma.copy())
            return means, sigma

        with patch.object(planner, "proposal_parameters", side_effect=capture_sigma):
            outputs = [planner.plan(hazard)]
            for index in range(settings.widening_cycles):
                # No prior plan is a controlled way to remove a second reveal
                # event while retaining the planner's covariance countdown.
                planner._previous_plan = planner._previous_cost = None
                outputs.append(planner.plan(observation(time_s=(index + 2) * .05)))
        scales = [output.diagnostics["l1"]["covariance_scale"] for output in outputs]
        self.assertEqual(scales, [settings.covariance_scale] * settings.widening_cycles + [1.0])
        self.assertTrue(outputs[0].diagnostics["l1"]["invalidated"])
        self.assertTrue(all(not output.diagnostics["l1"]["invalidated"] for output in outputs[1:]))
        baseline = np.array([self.config.planner.noise_ax_m_s2,
                             self.config.planner.noise_steering_rate_rad_s])
        for sigma, scale in zip(measured_sigma, scales, strict=True):
            np.testing.assert_allclose(sigma[0, 0], baseline * np.sqrt(scale))

    def test_old_braking_backup_is_rejected_when_new_observation_blocks_it(self):
        planner = make_l1_planner(self.config, condition="K64")
        initial = observation()
        first = planner.plan(initial)
        self.assertTrue(first.diagnostics["l1"]["backup"]["refreshed"])
        planner.notify_applied(first.command, 0.0, .05, output=first)
        state = planner.model.rollout(initial.state, first.command[None], .05)[-1]
        blocked = observation(state=state, time_s=.05,
                              obstacles=[Obstacle(state[0] + 1, state[1], 4.5, 1.8)])
        second = planner.plan(blocked)
        self.assertTrue(second.diagnostics["l1"]["backup"]["available"])
        self.assertEqual(second.diagnostics["l1"]["backup"]["source"], "l1_braking_backup")
        self.assertFalse(second.diagnostics["l1"]["backup"]["freshly_verified"])
        self.assertNotEqual(second.status, PlannerStatus.VALID)
        self.assertFalse(second.stop_verified)
        attempts = [candidate for candidate in second.diagnostics["candidate_validation_order"]
                    if candidate["origin"] == "l1_braking_backup"]
        self.assertEqual(len(attempts), 1)
        self.assertFalse(attempts[0]["accepted"])
        if not attempts[0]["validation_started"]:
            self.assertEqual(attempts[0]["rejection_reason"], "validation_not_admitted")

    def test_bookkeeping_deadline_discards_the_previously_valid_result(self):
        current_time = [0.0]
        config = replace(self.config, planner=replace(self.config.planner, samples=64))
        planner = make_l1_planner(config, condition="CPU50", clock=lambda: current_time[0])
        planner.begin_cycle(started_at_s=0.0, deadline_at_s=.05)

        record_output = planner._record_warm_output

        def delayed_bookkeeping(result):
            record_output(result)
            current_time[0] = .051

        with patch.object(planner, "_record_warm_output", side_effect=delayed_bookkeeping):
            output = planner.plan(observation())
        self.assertEqual(output.status, PlannerStatus.DEADLINE_EXCEEDED)
        self.assertTrue(output.diagnostics["l1_bookkeeping_deadline"])
        self.assertTrue(output.fallback)
        self.assertFalse(output.stop_verified)
        self.assertEqual(len(output.controls), 0)
        self.assertIsNone(planner._previous_plan)
        self.assertIsNone(planner._previous_cost)
        self.assertNotIn(output.diagnostics["execution_candidate_id"], planner.execution_history.pending)
        np.testing.assert_array_equal(output.command, planner.validator.brake_control(observation().state))

    def test_backup_progress_credits_only_the_input_actually_applied(self):
        planner = make_l1_planner(self.config, condition="K64")
        planner.plan(observation())
        backup = planner._braking_backup
        self.assertIsNotNone(backup)
        command = backup.controls[0].copy()
        planner.notify_applied(command, 0.0, .025)
        self.assertAlmostEqual(backup.consumed_s, .025)
        changed = command.copy()
        changed[0] += .5
        planner.notify_applied(changed, .025, .025, source="substituted")
        self.assertAlmostEqual(backup.consumed_s, .025)
        self.assertAlmostEqual(backup.applied_s, .05)
        self.assertAlmostEqual(backup.deviation_s, .025)

    def test_discarded_unapplied_output_cannot_supply_a_warm_start(self):
        planner = make_l1_planner(self.config, condition="K64")
        first = planner.plan(observation())
        identifier = first.diagnostics["execution_candidate_id"]
        self.assertIn(identifier, planner._warm_records)
        planner.notify_discarded(first, "publication_rejected", 0.0)
        self.assertNotIn(identifier, planner._warm_records)
        second = planner.plan(observation(time_s=.05, obstacles=[Obstacle(20, 0, 4.5, 1.8)]))
        self.assertFalse(second.diagnostics["l1"]["warm_start"]["evaluated"])
        self.assertIsNone(planner._previous_plan)

    def test_synchronous_callers_still_detect_reveal_without_explicit_feedback(self):
        planner = make_l1_planner(self.config, condition="K64")
        planner.execution_history.explicit_feedback = False
        first = planner.plan(observation())
        state = planner.model.rollout(observation().state, first.command[None], .05)[-1]
        second = planner.plan(observation(state=state, time_s=.05,
                                         obstacles=[Obstacle(20, 0, 4.5, 1.8)]))
        self.assertTrue(second.diagnostics["l1"]["warm_start"]["evaluated"])
        self.assertAlmostEqual(second.diagnostics["l1"]["warm_start"]["consumed_s"], .05)
        self.assertTrue(second.diagnostics["l1"]["invalidated"])

    def test_l1_reuses_the_single_common_ess_computation(self):
        planner = make_l1_planner(self.config, condition="K64")
        with patch("highway_mppi.anytime.sample_statistics", wraps=sample_statistics) as common, \
                patch("highway_mppi.reveal.sample_statistics", wraps=sample_statistics) as extra:
            output = planner.plan(observation())
        self.assertEqual(common.call_count, 1)
        self.assertEqual(extra.call_count, 0)
        self.assertIs(output.diagnostics["l1"]["statistics"], output.diagnostics["sampling_statistics"])

    def test_discarding_a_new_output_preserves_the_last_actually_applied_solution(self):
        planner = make_l1_planner(self.config, condition="K64")
        first = planner.plan(observation())
        planner.notify_applied(first.command, 0.0, .05, output=first)
        state = planner.model.rollout(observation().state, first.command[None], .05)[-1]
        current = observation(state=state, time_s=.05)
        pending = planner.plan(current)
        planner.notify_discarded(pending, "publication_rejected", .05)
        third = planner.plan(current)
        warm = third.diagnostics["l1"]["warm_start"]
        self.assertTrue(warm["evaluated"])
        self.assertEqual(warm["execution_candidate_id"], first.diagnostics["execution_candidate_id"])
        self.assertAlmostEqual(warm["consumed_s"], .05)

    def test_partial_actual_hold_is_regridded_without_assuming_a_full_cycle(self):
        planner = make_l1_planner(self.config, condition="K64")
        first = planner.plan(observation())
        planner.notify_applied(first.command, 0.0, .025, output=first)
        state = planner.model.rollout(observation().state, first.command[None], .025)[-1]
        second = planner.plan(observation(state=state, time_s=.025))
        warm = second.diagnostics["l1"]["warm_start"]
        self.assertTrue(warm["evaluated"])
        self.assertAlmostEqual(warm["consumed_s"], .025)
        self.assertTrue(warm["regridded_partial_hold"])
        self.assertEqual(warm["horizon_steps"], 50)

    def test_a_mismatching_applied_input_invalidates_the_warm_execution_record(self):
        planner = make_l1_planner(self.config, condition="K64")
        first = planner.plan(observation())
        planner.notify_applied(first.command, 0.0, .025, output=first)
        replacement = np.array([-7., 0.])
        planner.notify_applied(replacement, .025, .025, source="emergency_replacement")
        second = planner.plan(observation(time_s=.05))
        warm = second.diagnostics["l1"]["warm_start"]
        self.assertFalse(warm["evaluated"])
        self.assertEqual(warm["skipped_reason"], "applied_input_deviation")

    def test_carla_retained_candidates_keep_the_full_objective_horizon(self):
        # Leave sufficient stopping distance for the CARLA brake-response proof.
        initial = observation(obstacles=[Obstacle(25, 0, 4.5, 1.8)])
        for factory in (make_b1_planner, make_l1_planner):
            with self.subTest(factory=factory.__name__):
                planner = factory(self.config, condition="K64", carla_recovery=True)
                first = planner.plan(initial)
                planner.notify_applied(first.command, 0.0, .05, output=first)
                state = planner.model.rollout(initial.state, first.command[None], .05)[-1]
                second = planner.plan(replace(initial, state=state, sim_time_s=.05))
                self.assertEqual(second.status, PlannerStatus.VALID)
                self.assertEqual(len(second.controls), 50)
                self.assertEqual(second.diagnostics["retained_candidate"]["remaining_controls"], 50)
                if "l1" in second.diagnostics:
                    self.assertEqual(second.diagnostics["l1"]["warm_start"]["horizon_steps"], 50)

    def test_backup_is_not_refreshed_by_a_mode_rejected_candidate(self):
        planner = make_l1_planner(self.config, condition="K64")
        store_backup = planner._store_backup
        with patch.object(planner, "candidate_mode_predicate", return_value=False), \
                patch.object(planner, "_store_backup", wraps=store_backup) as stored:
            output = planner.plan(observation())
        self.assertEqual(output.status, PlannerStatus.VERIFIED_STOP)
        # The standalone stop has no maneuver initiation condition and is a
        # genuine fresh proof. Rejected mode candidates cannot replace it.
        self.assertEqual(stored.call_count, 1)
        self.assertEqual(stored.call_args.kwargs["control_dt"], output.prediction_dt_s)

    def test_identical_canonical_brake_proof_counts_as_verified_backup(self):
        planner = make_l1_planner(self.config, condition="K64")
        planner.max_final_validations = 1
        planner.reserved_stop_validations = 0
        direct = planner.direct_candidate_seeds

        def duplicate_brake(*args, **kwargs):
            candidates = direct(*args, **kwargs)
            backup = next(row for row in candidates if row["label"].startswith("l1_braking"))
            return [dict(backup, label="canonical_brake"), backup]

        with patch.object(planner, "direct_candidate_seeds", side_effect=duplicate_brake), \
                patch.object(planner, "schedule_direct_proofs", side_effect=lambda rows, used: rows):
            output = planner.plan(observation())
        self.assertEqual(output.status, PlannerStatus.VALID)
        self.assertEqual(output.diagnostics["selected_candidate_origin"], "canonical_brake")
        self.assertTrue(output.diagnostics["l1"]["backup"]["validation_admitted"])
        self.assertTrue(output.diagnostics["l1"]["backup"]["freshly_verified"])
        self.assertTrue(output.diagnostics["l1"]["backup"]["selected"])


if __name__ == "__main__":
    unittest.main()


class DeadModeRecoveryTests(unittest.TestCase):
    """Opt-in recovery for a maneuver whose executed samples all keep dying."""

    def _dead_left_stats(self):
        # keep/brake/right survive; left is executed but every left sample is invalid
        return sample_statistics([statistics_batch([0, 1, 2, 2, 3], [True, True, False, False, True],
                                                   [0, 0, 0, 0, 0])])

    def test_dead_streak_counts_executed_all_invalid_cycles_and_clears_on_a_survivor(self):
        planner = make_l1_planner(load_l1_config(cpu_kernel="numpy"), condition="K64")
        with patch("highway_mppi.anytime.sample_statistics", return_value=self._dead_left_stats()):
            planner.plan(observation())
            planner.plan(observation(time_s=0.05))
        np.testing.assert_array_equal(planner.dead_streak, [0, 0, 2, 0])
        alive = sample_statistics([statistics_batch([0, 1, 2, 3], [True] * 4, [0] * 4)])
        with patch("highway_mppi.anytime.sample_statistics", return_value=alive):
            planner.plan(observation(time_s=0.10))
        np.testing.assert_array_equal(planner.dead_streak, [0, 0, 0, 0])

    def test_default_is_off_and_keeps_the_stuck_centre(self):
        planner = make_l1_planner(load_l1_config(cpu_kernel="numpy"), condition="K64")
        obs = observation()
        planner._l1 = {}
        planner.mode_nominals = np.full_like(mode_centers(obs, planner.config), 0.3)
        planner.dead_streak[:] = [0, 0, 50, 0]
        centers = planner.starting_centers(obs)
        np.testing.assert_allclose(centers[2, :-1], 0.3)
        self.assertEqual(planner._l1.get("dead_mode_resets", []), [])

    def test_due_maneuver_is_blended_back_to_its_analytic_centre(self):
        for blend in (1.0, 0.5):
            with self.subTest(blend=blend):
                planner = make_l1_planner(load_l1_config(cpu_kernel="numpy"), condition="K64",
                                          l1_config=RevealConfig(dead_mode_reset_cycles=3, dead_mode_blend=blend))
                obs = observation()
                planner._l1 = {}
                stuck = np.full_like(mode_centers(obs, planner.config), 0.3)
                planner.mode_nominals = stuck.copy()
                planner.dead_streak[:] = [0, 0, 3, 2]
                centers = planner.starting_centers(obs)
                shifted = stuck.copy()
                shifted[:, :-1], shifted[:, -1] = stuck[:, 1:], 0
                analytic = mode_centers(obs, planner.config)
                np.testing.assert_allclose(centers[2], (1 - blend) * shifted[2] + blend * analytic[2])
                np.testing.assert_allclose(centers[3], shifted[3])   # streak 2 < 3: untouched
                self.assertEqual(planner._l1["dead_mode_resets"], ["left"])
                np.testing.assert_array_equal(planner.dead_streak, [0, 0, 0, 2])

    def test_invalid_recovery_settings_are_rejected(self):
        for kwargs in ({"dead_mode_reset_cycles": -1}, {"dead_mode_reset_cycles": 1.5},
                       {"dead_mode_blend": 0.0}, {"dead_mode_blend": 1.5}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RevealConfig(**kwargs)


class CentreMarginTests(unittest.TestCase):
    """Opt-in safety margins on the per-maneuver centre update."""

    def _planner(self, **kwargs):
        return make_l1_planner(load_l1_config(cpu_kernel="numpy"), condition="K64",
                               l1_config=RevealConfig(**kwargs))

    def _batch(self, planner, raw, ids, log_weights):
        n = len(ids)
        return {"raw": np.asarray(raw, float), "ids": np.asarray(ids), "valid": np.ones(n, bool),
                "deterministic": np.zeros(n, bool), "log_weights": np.asarray(log_weights, float)}

    def test_off_by_default_matches_the_base_update(self):
        planner = self._planner()
        obs = observation()
        centers = mode_centers(obs, planner.config)
        steps = centers.shape[1]
        raw = np.random.default_rng(0).normal(size=(6, steps, 2)) * 0.1
        batch = self._batch(planner, raw, [2, 2, 2, 3, 3, 3], [0, -1, -50, 0, 0, 0])
        np.testing.assert_allclose(planner.update_from_executed(centers, [batch]),
                                   AnytimeFourModeMPPI.update_from_executed(planner, centers, [batch]))

    def test_one_dominant_sample_is_tempered_to_the_minimum_ess(self):
        w, tau = RevealAwareMPPI._tempered_weights(np.array([0.0, -40.0, -40.0, -40.0]), 3.0)
        self.assertLess(tau, 1.0)
        self.assertAlmostEqual(1.0 / np.sum(w ** 2), 3.0, places=3)
        w, tau = RevealAwareMPPI._tempered_weights(np.zeros(4), 3.0)
        self.assertEqual(tau, 1.0)                       # already diverse: untouched
        w, tau = RevealAwareMPPI._tempered_weights(np.array([0.0, -40.0]), 3.0)
        self.assertAlmostEqual(1.0 / np.sum(w ** 2), 2.0, places=3)   # capped at the sample count

    def test_left_centre_steering_respects_the_lateral_margin(self):
        planner = self._planner(lateral_center_ay_m_s2=2.0)
        obs = observation()                               # 12 m/s, straight wheels
        planner._cycle_observation = obs
        planner._l1 = {}
        centers = mode_centers(obs, planner.config)
        steps = centers.shape[1]
        hard_left = np.zeros((1, steps, 2))
        hard_left[0, :, 1] = planner.config.vehicle.steering_rate_max_rad_s
        updated = planner.update_from_executed(centers, [self._batch(planner, hard_left, [2], [0.0])])
        v = planner.config.vehicle
        dt = planner.config.timing.planner_dt_s
        delta = np.cumsum(updated[2, :, 1]) * dt
        cap = np.arctan((v.lf_m + v.lr_m) * 2.0 / 12.0 ** 2)
        self.assertLessEqual(np.max(np.abs(delta)), cap + 1e-9)
        self.assertIn("left", planner._l1["centre_margin"]["lateral_clamped"])
        np.testing.assert_allclose(updated[0], centers[0])   # keep has no samples: unchanged

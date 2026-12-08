"""L2 learning contracts and optimisation checks, without a CARLA server."""

from dataclasses import replace
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts.b1_planner import load_b1_config
from highway_mppi.learned import (
    TRAINING_OBJECTIVES, LearnedProposal, _loss_gradient, _minibatch_loss_gradient,
    encode_observation, evaluate_proposal, feature_names, train_proposal,
)
from highway_mppi.modes import mode_centers
from highway_mppi.types import GoalRegion, Observation, Obstacle, Road, Route


def observation(speed=12.0, *, dx=0.0, dy=0.0):
    return Observation(
        state=np.array([10 + dx, .1 + dy, .01, speed, .05, .01, .02]),
        road=Road(-5.25 + dy, 5.25 + dy, 3.5,
                  ((-50 + dx, -5.25 + dy, 5.25 + dy),
                   (250 + dx, -5.25 + dy, 5.25 + dy))),
        obstacles=(Obstacle(45 + dx, .2 + dy, 4.5, 1.8, vx=7),
                   Obstacle(60 + dx, 3.5 + dy, 5, 2, vx=10)),
        sim_time_s=0.0, target_speed_m_s=14.0, goal_x_m=200 + dx,
        route=Route(((-50 + dx, dy), (250 + dx, dy))),
        goal_region=GoalRegion(195 + dx, 205 + dx, -1.5 + dy, 1.5 + dy),
    )


class LearnedFeaturesTests(unittest.TestCase):
    def setUp(self):
        self.config = load_b1_config(cpu_kernel="numpy")

    def test_global_translation_does_not_change_features(self):
        np.testing.assert_allclose(encode_observation(observation(), self.config),
                                   encode_observation(observation(dx=1000, dy=40), self.config),
                                   atol=1e-12)

    def test_features_ignore_clock_actor_id_and_neighbour_input_order(self):
        first = observation()
        second = replace(first, sim_time_s=1234,
                         obstacles=tuple(replace(row, actor_id="not-a-feature")
                                         for row in reversed(first.obstacles)))
        np.testing.assert_array_equal(encode_observation(first, self.config),
                                      encode_observation(second, self.config))
        self.assertEqual(len(encode_observation(first, self.config)), len(feature_names()))
        self.assertFalse(any("time" in name or "actor_id" in name for name in feature_names()))

    def test_nonfinite_state_is_rejected(self):
        sample = observation()
        state = sample.state.copy()
        state[3] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            encode_observation(replace(sample, state=state), self.config)


class LearnedTrainingTests(unittest.TestCase):
    def setUp(self):
        self.config = load_b1_config(cpu_kernel="numpy")

    def data(self):
        samples = [observation(speed) for speed in (8, 9, 10, 11, 12, 13, 14, 15)]
        targets = np.asarray([mode_centers(row, self.config) for row in samples])
        lower = [self.config.vehicle.ax_min_m_s2, -self.config.vehicle.steering_rate_max_rad_s]
        upper = [self.config.vehicle.ax_max_m_s2, self.config.vehicle.steering_rate_max_rad_s]
        targets = np.clip(targets, lower, upper)
        for index, row in enumerate(samples):
            targets[index, :, :, 0] += .3 + .02 * row.state[3]
            targets[index, :, :, 1] += .01
        targets = np.clip(targets, lower, upper)
        valid = np.ones((len(samples), 4), dtype=bool)
        return samples, targets, valid

    def test_masked_objective_gradient_matches_finite_difference(self):
        prediction = np.array([[.1, .2, .3, .4]])
        target = np.array([[.3, .4, .2, .1]])
        mask, weights = np.array([[1., 1., 0., 0.]]), np.array([2., 3., 2., 3.])
        _, gradient = _loss_gradient(prediction, target, mask, weights)
        for column in range(4):
            plus, minus = prediction.copy(), prediction.copy()
            plus[0, column] += 1e-6
            minus[0, column] -= 1e-6
            numerical = (_loss_gradient(plus, target, mask, weights)[0]
                         - _loss_gradient(minus, target, mask, weights)[0]) / 2e-6
            self.assertAlmostEqual(gradient[0, column], numerical, places=7)

    def test_ar1_objective_matches_mode_precision_and_weighted_minibatches(self):
        rng = np.random.default_rng(7)
        prediction = rng.normal(size=(2, 3, 4, 2))
        target = rng.normal(size=prediction.shape)
        valid = np.array([[True, False, True], [False, True, False]])
        mask = np.broadcast_to(valid[..., None, None], prediction.shape)
        unit_weights = np.array([2.0, 0.7])
        source_weights = np.array([1.0, 3.0])
        rho = 0.6
        mass = np.sum(source_weights * valid.sum(axis=1)) * 4 * 2

        def objective(candidate, correlation=rho):
            return _loss_gradient(
                candidate, target, mask, unit_weights, source_weights,
                noise_correlation=correlation,
            )

        loss, gradient = objective(prediction)
        steps = np.arange(prediction.shape[-2])
        covariance = rho ** np.abs(steps[:, None] - steps)
        expected = 0.0
        for row, mode in zip(*np.where(valid), strict=True):
            error = (prediction[row, mode] - target[row, mode]) * np.sqrt(unit_weights)
            expected += source_weights[row] * np.sum(error * np.linalg.solve(covariance, error))
        self.assertAlmostEqual(loss, expected / mass)
        np.testing.assert_array_equal(gradient[~valid], 0.0)
        for index in np.ndindex(prediction.shape):
            plus, minus = prediction.copy(), prediction.copy()
            plus[index] += 1e-6
            minus[index] -= 1e-6
            numerical = (objective(plus)[0] - objective(minus)[0]) / 2e-6
            self.assertAlmostEqual(gradient[index], numerical, places=7)

        batch_losses = []
        for index in range(len(prediction)):
            rows = slice(index, index + 1)
            batch_loss, batch_gradient = _minibatch_loss_gradient(
                prediction[rows], target[rows], mask[rows], unit_weights, source_weights[rows],
                mass, len(prediction), noise_correlation=rho,
            )
            batch_losses.append(batch_loss)
            np.testing.assert_allclose(batch_gradient, len(prediction) * gradient[rows])
        self.assertAlmostEqual(np.mean(batch_losses), loss)

        diagonal, _ = objective(prediction, 0.0)
        squared_error = (prediction - target)**2 * unit_weights
        self.assertAlmostEqual(diagonal, np.sum(squared_error * mask * source_weights[:, None, None, None]) / mass)

    def test_training_improves_dev_and_checkpoint_roundtrips(self):
        samples, targets, valid = self.data()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposal.npz"
            metrics = train_proposal(samples, targets, valid, self.config,
                                     [0, 2, 4, 6], [1, 3, 5], path,
                                     epochs=160, hidden=16, seed=3, objective="ar1-whitened")
            self.assertLess(metrics["best_dev_loss"], metrics["initial_dev_loss"] * .25)
            self.assertGreater(metrics["best_epoch"], 0)
            model = LearnedProposal.load(path, self.config)
            self.assertEqual(metrics["objective"], TRAINING_OBJECTIVES["ar1-whitened"])
            self.assertEqual(model.metadata["objective"], metrics["objective"])
            self.assertEqual(model.metadata["objective_noise_correlation"], self.config.planner.noise_correlation)
            centres = mode_centers(samples[7], self.config)
            means, sigma = model.predict(samples[7], centres)
            self.assertEqual(means.shape, (4, 50, 2))
            self.assertEqual(sigma.shape, means.shape)
            self.assertTrue(np.isfinite(means).all())
            second_path = Path(directory) / "copy.npz"
            model.save(second_path)
            loaded = LearnedProposal.load(second_path, self.config)
            np.testing.assert_array_equal(means, loaded.predict(samples[7], centres)[0])
            held_out = evaluate_proposal(loaded, samples, targets, valid, [7])
            self.assertLess(held_out["fixed_sigma_mse"], held_out["baseline_fixed_sigma_mse"])
            self.assertLess(held_out["fixed_sigma_ar1_whitened_mse"],
                            held_out["baseline_fixed_sigma_ar1_whitened_mse"])

    def test_invalid_teacher_modes_are_masked_and_normalization_uses_train_only(self):
        samples, targets, valid = self.data()
        valid[:, 2:] = False
        targets[:, 2:] = np.nan
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposal.npz"
            train_proposal(samples, targets, valid, self.config, [0, 1, 2], [5, 6], path,
                           epochs=2, hidden=8)
            model = LearnedProposal.load(path, self.config)
            self.assertEqual(model.metadata["objective"], TRAINING_OBJECTIVES["diagonal-mse"])
            expected_mean = np.asarray([encode_observation(row, self.config)
                                        for row in samples[:3]]).mean(axis=0)
            np.testing.assert_array_equal(model.feature_mean, expected_mean)
            self.assertTrue(np.isfinite(model.predict(samples[4], mode_centers(samples[4], self.config))[0]).all())

    def test_prediction_is_anchored_to_current_analytic_seed_not_warm_history(self):
        samples, targets, valid = self.data()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposal.npz"
            train_proposal(samples, targets, valid, self.config, [0, 1, 2], [3, 4], path,
                           epochs=20, hidden=8)
            model = LearnedProposal.load(path, self.config)
            analytic = mode_centers(samples[5], self.config)
            warm = analytic.copy()
            warm[..., 0] += 2.5
            warm[..., 1] += .25
            expected, _ = model.predict(samples[5], analytic)
            actual, _ = model.predict(samples[5], warm)
            np.testing.assert_array_equal(expected, actual)
            # Repeated cycles at the same state must not apply a learned
            # correction repeatedly to the previous proposal.
            for _ in range(4):
                actual, _ = model.predict(samples[5], actual)
            np.testing.assert_array_equal(expected, actual)
            self.assertEqual(model.metadata["mean_anchor"], "current_analytic_mode_centers")

    def test_checkpoint_rejects_model_mismatch_but_allows_runtime_and_k_changes(self):
        samples, targets, valid = self.data()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "proposal.npz"
            train_proposal(samples, targets, valid, self.config, [0, 1], [2], path,
                           epochs=1, hidden=8)
            compatible = replace(self.config,
                                 runtime=replace(self.config.runtime, seed=999),
                                 planner=replace(self.config.planner, samples=64))
            LearnedProposal.load(path, compatible)
            incompatible = replace(self.config, vehicle=replace(self.config.vehicle, mass_kg=2000))
            with self.assertRaisesRegex(ValueError, "contract differs"):
                LearnedProposal.load(path, incompatible)
            for change in ({"delay_s": .3}, {"deceleration_m_s2": 4.0}):
                incompatible = replace(
                    self.config,
                    carla_braking_response=replace(self.config.carla_braking_response, **change),
                )
                with self.subTest(braking_response=change):
                    with self.assertRaisesRegex(ValueError, "contract differs"):
                        LearnedProposal.load(path, incompatible)

    def test_overlapping_splits_are_rejected(self):
        samples, targets, valid = self.data()
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, "overlap"):
                train_proposal(samples, targets, valid, self.config, [0, 1], [1, 2],
                               Path(directory) / "bad.npz", epochs=1)


if __name__ == "__main__":
    unittest.main()

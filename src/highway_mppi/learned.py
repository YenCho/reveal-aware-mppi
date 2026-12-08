"""Small NumPy L2 proposal learner for the CARLA/CEM development pilot.

The network predicts bounded residuals around the four analytical proposal
centres.  Sampling scales and temporal correlation remain the B1 settings.
Only currently observed quantities enter the encoder; recording IDs, clocks,
future traffic and reveal schedules are never features.
"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from highway_mppi.data.lineage import training_lineage
from highway_mppi.modes import MODES, mode_centers


FEATURE_VERSION = "carla-current-observation-v1"
MEAN_ANCHOR = "current_analytic_mode_centers"
MAX_NEIGHBOURS = 8
ROAD_OFFSETS_M = (-10.0, 0.0, 10.0, 25.0, 50.0, 75.0)
DEFAULT_TRAINING_OBJECTIVE = "diagonal-mse"
TRAINING_OBJECTIVES = {
    "diagonal-mse": "masked_fixed_sigma_gaussian_squared_error",
    "ar1-whitened": "masked_fixed_sigma_ar1_whitened_squared_error",
}


def feature_names():
    names = ["vx", "vy", "yaw_rate", "steering_angle", "heading_sin", "heading_cos",
             "target_speed", "goal_distance", "lane_width", "goal_present",
             "goal_x_min", "goal_x_max", "goal_y_min", "goal_y_max"]
    for offset in ROAD_OFFSETS_M:
        names.extend(f"road_{offset:g}_{key}" for key in ("lower", "upper", "route_y", "route_heading"))
    for index in range(MAX_NEIGHBOURS):
        names.extend(f"neighbour_{index}_{key}" for key in
                     ("present", "dx", "dy", "dvx", "dvy", "heading_sin", "heading_cos", "length", "width"))
    return tuple(names)


def encode_observation(observation, config):
    """Encode an Observation in SI-derived scales, independent of global origin.

    Neighbours are sorted by present distance with geometry as a deterministic
    tie break.  Padding has an explicit presence mask.  Route geometry is a
    supplied navigation input, not reconstructed from a future trajectory.
    """
    state = np.asarray(observation.state, dtype=float)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("L2 features require a finite seven-element state")
    x, y, yaw, vx, vy, rate, steering = state
    route_heading = (0.0 if observation.route is None
                     else float(observation.route.reference_at(x)[1]))
    features = [vx / 30.0, vy / 5.0, rate, steering / .5,
                np.sin(yaw - route_heading), np.cos(yaw - route_heading),
                observation.target_speed_m_s / 30.0,
                (observation.goal_x_m - x) / 150.0, observation.road.lane_width / 3.5]
    goal = observation.goal_region
    features.extend([0.0] * 5 if goal is None else
                    [1.0, (goal.x_min - x) / 150.0, (goal.x_max - x) / 150.0,
                     (goal.y_min - y) / 10.0, (goal.y_max - y) / 10.0])
    for offset in ROAD_OFFSETS_M:
        at_x = x + offset
        lower, upper = observation.road.bounds_at(at_x)
        if observation.route is None:
            reference, heading = 0.0, 0.0
        else:
            reference, heading = observation.route.reference_at(at_x)
        features.extend([(float(lower) - y) / 10.0, (float(upper) - y) / 10.0,
                         (float(reference) - y) / 10.0, float(heading) - yaw])
    ordered = sorted(observation.obstacles,
                     key=lambda obstacle: ((obstacle.x - x) ** 2 + (obstacle.y - y) ** 2,
                                           obstacle.x - x, obstacle.y - y, obstacle.length,
                                           obstacle.width, obstacle.vx, obstacle.vy))
    # Convert body-frame ego velocity into the immutable road/world frame used
    # by Obstacle.vx/vy before constructing relative velocities.
    ego_vx = vx * np.cos(yaw) - vy * np.sin(yaw)
    ego_vy = vx * np.sin(yaw) + vy * np.cos(yaw)
    for index in range(MAX_NEIGHBOURS):
        if index >= len(ordered):
            features.extend([0.0] * 9)
            continue
        obstacle = ordered[index]
        features.extend([1.0, (obstacle.x - x) / 100.0, (obstacle.y - y) / 10.0,
                         (obstacle.vx - ego_vx) / 30.0, (obstacle.vy - ego_vy) / 10.0,
                         np.sin(obstacle.yaw - yaw), np.cos(obstacle.yaw - yaw),
                         obstacle.length / 10.0, obstacle.width / 3.0])
    result = np.asarray(features, dtype=np.float64)
    if result.shape != (len(feature_names()),) or not np.isfinite(result).all():
        raise ValueError("L2 feature vector is malformed or nonfinite")
    return result


def config_fingerprint(config):
    """Hash label semantics, allowing seed/kernel/sample-budget changes."""
    contract = {
        "vehicle": asdict(config.vehicle), "costs": asdict(config.costs),
        "validation": asdict(config.validation),
        "carla_braking_response": asdict(config.carla_braking_response),
        "timing": {key: getattr(config.timing, key) for key in
                   ("planner_dt_s", "simulator_dt_s", "horizon_steps")},
        "proposal": {key: getattr(config.planner, key) for key in
                     ("noise_ax_m_s2", "noise_steering_rate_rad_s", "noise_correlation",
                      "mode_terminal_cost")},
        "modes": list(MODES),
    }
    encoded = json.dumps(contract, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode()).hexdigest()


def _base_controls(centers, config):
    centers = np.asarray(centers, dtype=float)
    expected = (len(MODES), config.timing.horizon_steps, 2)
    if centers.shape != expected or not np.isfinite(centers).all():
        raise ValueError(f"L2 centres must be finite with shape {expected}")
    return np.clip(centers,
                   [config.vehicle.ax_min_m_s2, -config.vehicle.steering_rate_max_rad_s],
                   [config.vehicle.ax_max_m_s2, config.vehicle.steering_rate_max_rad_s])


def _residual_scale(config):
    return np.asarray([config.vehicle.ax_max_m_s2 - config.vehicle.ax_min_m_s2,
                       2 * config.vehicle.steering_rate_max_rad_s])


class LearnedProposal:
    """A two-hidden-layer tanh network with fixed AR(1) sampling scales."""

    def __init__(self, config, parameters, feature_mean, feature_scale, metadata,
                 *, checkpoint_path=None):
        self.config = config
        self.parameters = {name: np.asarray(value, dtype=float).copy()
                           for name, value in parameters.items()}
        self.feature_mean = np.asarray(feature_mean, dtype=float).copy()
        self.feature_scale = np.asarray(feature_scale, dtype=float).copy()
        self.metadata = dict(metadata)
        self.checkpoint_path = None if checkpoint_path is None else str(Path(checkpoint_path).resolve())
        self.last_diagnostics = {}

    def _forward(self, normalized):
        p = self.parameters
        h1 = np.tanh(normalized @ p["w1"] + p["b1"])
        h2 = np.tanh(h1 @ p["w2"] + p["b2"])
        result = np.tanh(h2 @ p["w3"] + p["b3"])
        return result, (normalized, h1, h2)

    def predict(self, observation, centers):
        """Return an absolute proposal around this observation's analytic seed.

        The shared planner interface supplies its possibly shifted warm-start
        centres.  Those are not model inputs and were not the training label
        anchor.  Adding learned residuals to them would accumulate corrections
        across cycles, so they are checked for shape only.  The planner can
        still retain warm starts through its ordinary candidate/update paths.
        """
        started = perf_counter()
        _base_controls(centers, self.config)
        features = encode_observation(observation, self.config)
        normalized = (features - self.feature_mean) / self.feature_scale
        clipped = np.clip(normalized, -8.0, 8.0)
        residual, _ = self._forward(clipped[None])
        shape = (len(MODES), self.config.timing.horizon_steps, 2)
        analytic_centers = _base_controls(mode_centers(observation, self.config), self.config)
        means = analytic_centers + residual.reshape(shape) * _residual_scale(self.config)
        means = _base_controls(means, self.config)
        sigma = np.broadcast_to(
            [self.config.planner.noise_ax_m_s2, self.config.planner.noise_steering_rate_rad_s],
            shape).copy()
        self.last_diagnostics = {
            "feature_clip_fraction": float(np.mean(clipped != normalized)),
            "inference_s": perf_counter() - started,
        }
        return means, sigma

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as stream:
            np.savez_compressed(stream, **self.parameters, feature_mean=self.feature_mean,
                                feature_scale=self.feature_scale,
                                metadata=np.asarray(json.dumps(self.metadata, sort_keys=True, allow_nan=False)))
        self.checkpoint_path = str(path.resolve())

    @classmethod
    def load(cls, path, config):
        with np.load(path, allow_pickle=False) as data:
            metadata = json.loads(str(data["metadata"].item()))
            if metadata.get("feature_version") != FEATURE_VERSION:
                raise ValueError("L2 checkpoint feature version differs")
            if metadata.get("mean_anchor") != MEAN_ANCHOR:
                raise ValueError("L2 checkpoint mean anchor differs")
            if metadata.get("feature_names") != list(feature_names()):
                raise ValueError("L2 checkpoint feature layout differs")
            expected_response = asdict(config.carla_braking_response)
            trained_response = metadata.get("carla_braking_response", expected_response)
            if trained_response != expected_response:
                raise ValueError("L2 checkpoint model/cost/validation contract differs: braking response "
                                 f"trained {trained_response}, requested {expected_response}")
            if metadata.get("config_sha256") != config_fingerprint(config):
                raise ValueError("L2 checkpoint model/cost/validation contract differs")
            if metadata.get("modes") != list(MODES):
                raise ValueError("L2 checkpoint mode ordering differs")
            parameters = {name: np.array(data[name], dtype=float) for name in
                          ("w1", "b1", "w2", "b2", "w3", "b3")}
            feature_mean = np.array(data["feature_mean"], dtype=float)
            feature_scale = np.array(data["feature_scale"], dtype=float)
        count, hidden = len(feature_names()), metadata["hidden"]
        outputs = len(MODES) * config.timing.horizon_steps * 2
        expected = {"w1": (count, hidden), "b1": (hidden,), "w2": (hidden, hidden),
                    "b2": (hidden,), "w3": (hidden, outputs), "b3": (outputs,)}
        if any(parameters[key].shape != shape or not np.isfinite(parameters[key]).all()
               for key, shape in expected.items()):
            raise ValueError("L2 checkpoint parameter shapes or values are invalid")
        if (feature_mean.shape != (count,) or feature_scale.shape != (count,)
                or not np.isfinite(feature_mean).all() or not np.isfinite(feature_scale).all()
                or np.any(feature_scale <= 0)):
            raise ValueError("L2 checkpoint feature normalization is invalid")
        return cls(config, parameters, feature_mean, feature_scale, metadata, checkpoint_path=path)


def _ar1_innovations(standardized, rho):
    innovations = standardized.copy()
    innovations[..., 1:, :] = (
        standardized[..., 1:, :] - rho * standardized[..., :-1, :]
    ) / np.sqrt(1.0 - rho**2)
    return innovations


def _weighted_mask(mask, sample_weights):
    if sample_weights is None:
        return mask
    weight_shape = (-1,) + (1,) * (mask.ndim - 1)
    return mask * np.asarray(sample_weights).reshape(weight_shape)


def _loss_gradient(prediction, target, mask, loss_weights, sample_weights=None,
                   *, noise_correlation=0.0):
    """Masked squared error in fixed-sigma units, optionally in AR(1) innovations.

    With correlation, the final axes are time and control. Each mode label and
    its coordinate mask cover a complete sequence. CEM labels are bounded,
    so the quadratic metric is a surrogate for fitting the raw proposal.
    """
    error = prediction - target
    weighted_mask = _weighted_mask(mask, sample_weights)
    denominator = float(np.sum(weighted_mask))
    if denominator <= 0:
        raise ValueError("a training/evaluation split has no valid teacher labels")
    if noise_correlation == 0.0:
        weight = weighted_mask * loss_weights
        loss = float(np.sum(weight * error**2) / denominator)
        return loss, 2.0 * weight * error / denominator

    unit_scale = np.sqrt(loss_weights)
    innovations = _ar1_innovations(error * unit_scale, noise_correlation)
    loss = float(np.sum(weighted_mask * innovations**2) / denominator)
    innovation_gradient = 2.0 * weighted_mask * innovations / denominator
    # Apply the transpose of the whitening operator, including the dependence
    # of each innovation on its predecessor within the same mode.
    transition_gradient = innovation_gradient[..., 1:, :] / np.sqrt(1.0 - noise_correlation**2)
    derivative = innovation_gradient.copy()
    derivative[..., 1:, :] = transition_gradient
    derivative[..., :-1, :] -= noise_correlation * transition_gradient
    return loss, derivative * unit_scale


def _minibatch_loss_gradient(prediction, target, mask, loss_weights, sample_weights,
                             total_mass, total_count, *, noise_correlation=0.0):
    """Estimate the complete weighted objective with uniformly drawn batches.

    Normalizing only inside a batch would cancel sample/source weights when
    batch_size=1. The global coordinate mass keeps those weights meaningful.
    """
    loss, gradient = _loss_gradient(
        prediction, target, mask, loss_weights, sample_weights, noise_correlation=noise_correlation
    )
    if not np.isfinite(total_mass) or total_mass <= 0 or total_count < len(prediction):
        raise ValueError("global training mass/count must cover a positive minibatch")
    local_mass = float(np.sum(_weighted_mask(mask, sample_weights)))
    factor = local_mass / total_mass * total_count / len(prediction)
    return loss * factor, gradient * factor


def _indices(values, count, name):
    result = np.asarray(values, dtype=int)
    if (result.ndim != 1 or not len(result) or np.any(result < 0) or np.any(result >= count)
            or len(np.unique(result)) != len(result)):
        raise ValueError(f"{name} must contain unique in-range sample indices")
    return result


def train_proposal(observations, targets, valid, config, train_indices, dev_indices,
                   output_path, *, seed=101, epochs=1000, hidden=64,
                   learning_rate=.003, batch_size=64, weight_decay=1e-5,
                   sample_weights=None, init_checkpoint=None, training_metadata=None, optimizer_steps=None,
                   objective=DEFAULT_TRAINING_OBJECTIVE):
    """Fit mean residuals, selecting a checkpoint using only the dev indices.

    Caller owns recording/scene-root split construction.  Invalid teacher modes
    are masked, including any nonfinite placeholders in their target arrays.
    Training and dev indices must be disjoint; test labels are never accessed
    by normalization, optimisation, or checkpoint selection.
    """
    observations = tuple(observations)
    count, n = len(observations), config.timing.horizon_steps
    targets, valid = np.asarray(targets, dtype=float), np.asarray(valid, dtype=bool)
    if targets.shape != (count, len(MODES), n, 2) or valid.shape != (count, len(MODES)):
        raise ValueError("teacher targets/valid must be [B,4,N,2] and [B,4]")
    if not np.isfinite(targets[valid]).all():
        raise ValueError("valid teacher targets must be finite")
    if epochs < 1 or hidden < 1 or learning_rate <= 0 or batch_size < 1:
        raise ValueError("training settings must be positive")
    if objective not in TRAINING_OBJECTIVES:
        raise ValueError(f"unknown training objective {objective!r}, expected one of {list(TRAINING_OBJECTIVES)}")
    if optimizer_steps is not None and (type(optimizer_steps) is not int or optimizer_steps < 1):
        raise ValueError("optimizer_steps must be a positive integer")
    train = _indices(train_indices, count, "train_indices")
    dev = _indices(dev_indices, count, "dev_indices")
    if np.intersect1d(train, dev).size:
        raise ValueError("training and dev samples overlap")
    weights = np.ones(count) if sample_weights is None else np.asarray(sample_weights, dtype=float)
    if weights.shape != (count,) or not np.isfinite(weights).all() or np.any(weights < 0):
        raise ValueError("sample_weights must be finite nonnegative values with shape [B]")
    for indices in (train, dev):
        if not np.any(valid[indices] & (weights[indices, None] > 0)):
            raise ValueError("training and dev each need a positively weighted valid label")
    if not valid[train].any() or not valid[dev].any():
        raise ValueError("training and dev each need at least one valid teacher label")
    features = np.asarray([encode_observation(observation, config) for observation in observations])
    trainable = train[(weights[train] > 0) & valid[train].any(axis=1)]
    mean = np.average(features[trainable], axis=0, weights=weights[trainable])
    variance = np.average((features[trainable] - mean) ** 2, axis=0, weights=weights[trainable])
    scale = np.maximum(np.sqrt(variance), .05)
    initialization = None
    if init_checkpoint is not None:
        initialization = LearnedProposal.load(init_checkpoint, config)
        if initialization.metadata["hidden"] != hidden:
            raise ValueError("initial checkpoint hidden width differs from requested training width")
        # Preserve the pretrained encoder's feature coordinates. Its provenance
        # is stored separately; no test data is used to recompute normalization.
        mean, scale = initialization.feature_mean.copy(), initialization.feature_scale.copy()
    lineage = training_lineage(training_metadata, initialization.metadata if initialization else None)
    normalized = np.clip((features - mean) / scale, -8, 8)
    centres = np.asarray([_base_controls(mode_centers(observation, config), config)
                          for observation in observations])
    residual_scale = _residual_scale(config)
    safe_targets = np.where(valid[..., None, None], targets, centres)
    residual_targets = (safe_targets - centres) / residual_scale
    masks = np.broadcast_to(valid[..., None, None], targets.shape)
    training_mass = float(np.sum(_weighted_mask(masks[trainable], weights[trainable])))
    noise = np.array([config.planner.noise_ax_m_s2, config.planner.noise_steering_rate_rad_s])
    loss_weights = (residual_scale / noise) ** 2
    loss_correlation = config.planner.noise_correlation if objective == "ar1-whitened" else 0.0
    sequence_shape = (len(MODES), n, 2)
    rng = np.random.default_rng(seed)
    dimensions, outputs = features.shape[1], len(MODES) * n * 2
    parameters = {
        "w1": rng.normal(0, np.sqrt(2 / (dimensions + hidden)), (dimensions, hidden)),
        "b1": np.zeros(hidden),
        "w2": rng.normal(0, np.sqrt(1 / hidden), (hidden, hidden)),
        "b2": np.zeros(hidden),
        # Starting from the existing B1 centre also provides an epoch-zero
        # checkpoint if no learned epoch improves held-out dev error.
        "w3": np.zeros((hidden, outputs)), "b3": np.zeros(outputs),
    }
    if initialization is not None:
        parameters = {key: value.copy() for key, value in initialization.parameters.items()}
    metadata = {
        "schema_version": 1, "feature_version": FEATURE_VERSION,
        "mean_anchor": MEAN_ANCHOR,
        "feature_names": list(feature_names()), "config_sha256": config_fingerprint(config),
        "carla_braking_response": asdict(config.carla_braking_response),
        "modes": list(MODES), "horizon_steps": n,
        "planner_dt_s": config.timing.planner_dt_s, "hidden": int(hidden),
        "seed": int(seed), "fixed_sigma": noise.tolist(),
        "objective": TRAINING_OBJECTIVES[objective],
        "objective_noise_correlation": loss_correlation,
        "residual_scale": residual_scale.tolist(),
        "train_indices": train.tolist(), "dev_indices": dev.tolist(),
        "normalization_origin": "current_train" if initialization is None else "initial_checkpoint",
        "sample_weighted": sample_weights is not None,
        "training_lineage": lineage,
    }
    if init_checkpoint is not None:
        metadata["initial_checkpoint_sha256"] = hashlib.sha256(Path(init_checkpoint).read_bytes()).hexdigest()
    if training_metadata is not None:
        # Dataset provenance cannot replace the model/feature compatibility keys.
        json.dumps(training_metadata, allow_nan=False)
        metadata["training_data"] = dict(training_metadata)
    model = LearnedProposal(config, parameters, mean, scale, metadata)
    p = model.parameters
    first_moment = {key: np.zeros_like(value) for key, value in p.items()}
    second_moment = {key: np.zeros_like(value) for key, value in p.items()}

    def loss_at(indices):
        prediction, _ = model._forward(normalized[indices])
        return _loss_gradient(
            prediction.reshape(-1, *sequence_shape), residual_targets[indices], masks[indices],
            loss_weights, weights[indices], noise_correlation=loss_correlation,
        )[0]

    initial_train, initial_dev = loss_at(train), loss_at(dev)
    best_dev, best_epoch = initial_dev, 0
    best_parameters = {key: value.copy() for key, value in p.items()}
    history = [{"epoch": 0, "train_loss": initial_train, "dev_loss": initial_dev}]
    step, started = 0, perf_counter()
    if optimizer_steps is not None:
        batches = (len(trainable) + batch_size - 1) // batch_size
        epochs = (optimizer_steps + batches - 1) // batches
    for epoch in range(1, epochs + 1):
        shuffled = rng.permutation(trainable)
        for start in range(0, len(shuffled), batch_size):
            if step == optimizer_steps:
                break
            batch = shuffled[start:start + batch_size]
            prediction, (x, h1, h2) = model._forward(normalized[batch])
            _, derivative = _minibatch_loss_gradient(
                prediction.reshape(-1, *sequence_shape), residual_targets[batch], masks[batch],
                loss_weights, weights[batch], training_mass, len(trainable),
                noise_correlation=loss_correlation,
            )
            dz3 = derivative.reshape(prediction.shape) * (1 - prediction ** 2)
            dz2 = (dz3 @ p["w3"].T) * (1 - h2 ** 2)
            dz1 = (dz2 @ p["w2"].T) * (1 - h1 ** 2)
            gradients = {"w3": h2.T @ dz3, "b3": dz3.sum(axis=0),
                         "w2": h1.T @ dz2, "b2": dz2.sum(axis=0),
                         "w1": x.T @ dz1, "b1": dz1.sum(axis=0)}
            for key in ("w1", "w2", "w3"):
                gradients[key] += weight_decay * p[key]
            norm = np.sqrt(sum(float(np.sum(value ** 2)) for value in gradients.values()))
            factor = min(1.0, 10.0 / max(norm, 1e-12))
            step += 1
            for key in p:
                gradient = gradients[key] * factor
                first_moment[key] = .9 * first_moment[key] + .1 * gradient
                second_moment[key] = .999 * second_moment[key] + .001 * gradient ** 2
                corrected_m = first_moment[key] / (1 - .9 ** step)
                corrected_v = second_moment[key] / (1 - .999 ** step)
                p[key] -= learning_rate * corrected_m / (np.sqrt(corrected_v) + 1e-8)
        dev_loss = loss_at(dev)
        if dev_loss < best_dev:
            best_dev, best_epoch = dev_loss, epoch
            best_parameters = {key: value.copy() for key, value in p.items()}
        if epoch % 10 == 0 or epoch == epochs:
            history.append({"epoch": epoch, "train_loss": loss_at(train), "dev_loss": dev_loss})
    model.parameters = best_parameters
    best_train = loss_at(train)
    metadata.update(best_epoch=int(best_epoch), epochs=int(epochs), optimizer_steps=step,
                    requested_optimizer_steps=optimizer_steps,
                    best_dev_loss=float(best_dev), best_train_loss=float(best_train),
                    initial_dev_loss=float(initial_dev), initial_train_loss=float(initial_train))
    model.metadata = metadata
    model.save(output_path)
    return {
        "checkpoint": model.checkpoint_path, "feature_version": FEATURE_VERSION,
        "feature_count": dimensions, "parameter_count": int(sum(value.size for value in p.values())),
        "hidden": int(hidden), "epochs": int(epochs), "best_epoch": int(best_epoch),
        "optimizer_steps": step,
        "objective": TRAINING_OBJECTIVES[objective],
        "objective_noise_correlation": loss_correlation,
        "seed": int(seed), "train_samples": len(train), "dev_samples": len(dev),
        "train_valid_modes": valid[train].sum(axis=0).tolist(),
        "dev_valid_modes": valid[dev].sum(axis=0).tolist(),
        "initial_train_loss": initial_train, "initial_dev_loss": initial_dev,
        "best_train_loss": best_train, "best_dev_loss": best_dev,
        "training_s": perf_counter() - started, "history": history,
    }


def evaluate_proposal(model, observations, targets, valid, indices=None):
    """Report held-out imitation error for learned and unlearned means.

    This is a label-fit metric only.  Call the common validator separately to
    measure candidate feasibility, and CARLA to measure closed-loop behaviour.
    """
    targets, valid = np.asarray(targets, dtype=float), np.asarray(valid, dtype=bool)
    indices = np.arange(len(observations)) if indices is None else np.asarray(indices, dtype=int)
    errors, baseline_errors, timings = [], [], []
    for index in indices:
        centres = mode_centers(observations[index], model.config)
        started = perf_counter()
        means, _ = model.predict(observations[index], centres)
        timings.append(perf_counter() - started)
        mask = valid[index]
        if not mask.any():
            continue
        errors.append(means[mask] - targets[index, mask])
        baseline_errors.append(_base_controls(centres, model.config)[mask] - targets[index, mask])
    if not errors:
        return {"samples": len(indices), "valid_target_modes": 0}
    error, baseline = np.concatenate(errors), np.concatenate(baseline_errors)
    noise = np.array([model.config.planner.noise_ax_m_s2, model.config.planner.noise_steering_rate_rad_s])
    rho = model.config.planner.noise_correlation
    standardized, baseline_standardized = error / noise, baseline / noise
    return {"samples": len(indices), "valid_target_modes": int(valid[indices].sum()),
            "fixed_sigma_mse": float(np.mean(standardized**2)),
            "baseline_fixed_sigma_mse": float(np.mean(baseline_standardized**2)),
            "fixed_sigma_ar1_whitened_mse": float(np.mean(_ar1_innovations(standardized, rho)**2)),
            "baseline_fixed_sigma_ar1_whitened_mse": float(np.mean(_ar1_innovations(baseline_standardized, rho)**2)),
            "ax_mae_m_s2": float(np.mean(np.abs(error[..., 0]))),
            "steering_rate_mae_rad_s": float(np.mean(np.abs(error[..., 1]))),
            "baseline_ax_mae_m_s2": float(np.mean(np.abs(baseline[..., 0]))),
            "baseline_steering_rate_mae_rad_s": float(np.mean(np.abs(baseline[..., 1]))),
            "inference_ms_p50": float(np.percentile(timings, 50) * 1000),
            "inference_ms_p99": float(np.percentile(timings, 99) * 1000)}

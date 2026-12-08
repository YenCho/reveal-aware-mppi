"""Offline, mode-conditioned CEM labels using the online model and proof path.

Only the supplied observation is read.  A failed search is ``no_valid_found``;
it is not evidence that a maneuver is physically impossible.  Every sequence
exported as a target or elite passes dense validation and a stopping extension.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from time import perf_counter

import numpy as np

from highway_mppi.costs import trajectory_cost
from highway_mppi.dynamics import BicycleModel
from highway_mppi.modes import MODES, active_modes, mode_centers, mode_predicate, mode_terminal_penalty
from highway_mppi.seeds import deterministic_seed_bank
from highway_mppi.validation import Validator


@dataclass(frozen=True)
class CEMSettings:
    samples_per_mode: int = 128
    iterations: int = 4
    elite_fraction: float = 0.1
    seed: int = 101
    dense_candidates: int = 3
    elite_keep: int = 3
    smoothing: float = 0.25
    sigma_floor_fraction: float = 0.15

    def __post_init__(self):
        for name in ("samples_per_mode", "iterations", "dense_candidates", "elite_keep"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.samples_per_mode < 4:
            raise ValueError("samples_per_mode must leave room for seeds and exploration")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")
        for name in ("elite_fraction", "sigma_floor_fraction"):
            if not np.isfinite(getattr(self, name)) or not 0 < getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in (0, 1]")
        if not np.isfinite(self.smoothing) or not 0 <= self.smoothing < 1:
            raise ValueError("smoothing must be in [0, 1)")


def teacher_config_hash(config):
    """Fingerprint model, objective and proof settings, independent of RNG seed."""
    payload = {name: asdict(getattr(config, name))
               for name in ("timing", "vehicle", "costs", "validation", "carla_braking_response")}
    payload["mode_terminal_cost"] = config.planner.mode_terminal_cost
    payload["proof_version"] = "lane_continuation_dual_stop_coverage_input_history_v2"
    payload["modes"] = list(MODES)
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class CEMTeacher:
    """A reproducible offline search; the optional validator supplies its model.

    ``label`` starts from the configured seed on every call.  Callers generating
    independent teacher restarts should construct teachers with distinct seeds.
    The returned ``targets`` and ``elite_controls`` contain bounded controls,
    rather than latent Gaussian values.  The student can learn their residual
    relative to its ordinary analytic mode centers.
    """

    def __init__(self, config, settings=None, validator=None):
        self.config = config
        self.settings = CEMSettings() if settings is None else settings
        if not isinstance(self.settings, CEMSettings):
            raise TypeError("settings must be CEMSettings")
        if validator is None:
            self.model = BicycleModel(config.vehicle, cpu_kernel=config.runtime.cpu_kernel)
            self.validator = Validator(self.model, config.timing, config.validation)
        else:
            self.validator = validator
            self.model = validator.model
            if self.model.vehicle != config.vehicle:
                raise ValueError("teacher validator/model vehicle differs from config")
            if validator.timing != config.timing or validator.config != config.validation:
                raise ValueError("teacher validator timing/proof settings differ from config")
            if (hasattr(validator, "response")
                    and validator.response != config.carla_braking_response):
                raise ValueError("teacher validator braking response differs from config")

    def _bounded(self, controls):
        result = np.asarray(controls, dtype=float).copy()
        p = self.config.vehicle
        result[..., 0] = np.clip(result[..., 0], p.ax_min_m_s2, p.ax_max_m_s2)
        result[..., 1] = np.clip(result[..., 1], -p.steering_rate_max_rad_s, p.steering_rate_max_rad_s)
        return result

    def _coverage_mask(self, states, bounds):
        """Require every modeled rectangular footprint to stay in observed X."""
        states = np.asarray(states)
        if bounds is None:
            return np.ones(states.shape[:-2], dtype=bool)
        vehicle = self.config.vehicle
        # Bound translation and rotation throughout each interpolated interval,
        # using the same rotational envelope as the common swept SAT proof.
        first, last = ((states[..., :-1, :], states[..., 1:, :])
                       if states.shape[-2] > 1 else (states, states))
        yaw = (first[..., 2] + last[..., 2]) / 2
        rotation = (np.hypot(vehicle.length_m, vehicle.width_m) / 2
                    * np.minimum(abs(first[..., 2] - last[..., 2]) / 2, 2.0))
        extent = (vehicle.length_m / 2 * np.abs(np.cos(yaw))
                  + vehicle.width_m / 2 * np.abs(np.sin(yaw)) + rotation)
        return np.all((np.minimum(first[..., 0], last[..., 0]) - extent >= bounds[0] - 1e-9)
                      & (np.maximum(first[..., 0], last[..., 0]) + extent <= bounds[1] + 1e-9), axis=-1)

    def _evaluate(self, observation, controls, mode, previous, coverage_bounds=None):
        cfg = self.config
        states = self.model.rollout(observation.state, controls, cfg.timing.planner_dt_s)
        proof = self.validator.trajectory(states, controls, observation.road, observation.obstacles)
        cost = trajectory_cost(states, controls, observation, previous,
                               cfg.timing.planner_dt_s, cfg.costs, cfg.vehicle)
        cost += mode_terminal_penalty(mode, states, observation, cfg)
        predicate = np.asarray(mode_predicate(mode, states, controls, observation, config=cfg), dtype=bool)
        coverage = self._coverage_mask(states, coverage_bounds)
        valid = np.asarray(proof.valid, dtype=bool) & predicate & np.isfinite(cost) & coverage
        # Soft preferences guide an initially empty feasible set.  These flags
        # guide search only and never constitute an exported feasibility label.
        violations = (np.asarray(proof.collision, dtype=float)
                      + np.asarray(proof.road_departure, dtype=float)
                      + ~np.asarray(proof.actuator_ok, dtype=bool)
                      + ~predicate + ~coverage)
        rank = np.where(np.isfinite(cost), cost + 1e6 * violations, np.inf)
        return cost, valid, rank, coverage

    def label(self, observation, previous_control=None, *, coverage_bounds=None, applied_history=None):
        """Label present context, optionally restricting proof footprints to X bounds.

        Coverage is an observation-support constraint, not an obstacle added
        to the network input or the driving objective.  Bounds use the same
        frame as ``observation.state`` and are specific to this sample.
        """
        started = perf_counter()
        cfg, settings = self.config, self.settings
        n = cfg.timing.horizon_steps
        targets = np.zeros((len(MODES), n, 2), dtype=float)
        valid_targets = np.zeros(len(MODES), dtype=bool)
        target_costs = np.full(len(MODES), np.inf)
        elite_controls = [np.empty((0, n, 2)) for _ in MODES]
        previous = np.zeros(2)
        if hasattr(self.validator, "restore_applied_history"):
            previous = self.validator.restore_applied_history(applied_history, observation.sim_time_s)
        if previous_control is not None:
            previous = np.asarray(previous_control, dtype=float)
        if previous.shape != (2,) or not np.isfinite(previous).all():
            raise ValueError("previous_control must contain two finite values")
        if coverage_bounds is not None:
            try:
                coverage_bounds = np.asarray(coverage_bounds, dtype=float)
            except (TypeError, ValueError) as error:
                raise ValueError("coverage_bounds must contain two finite ordered X coordinates") from error
            if (coverage_bounds.shape != (2,) or not np.isfinite(coverage_bounds).all()
                    or coverage_bounds[0] >= coverage_bounds[1]):
                raise ValueError("coverage_bounds must contain two finite ordered X coordinates")
        diagnostics = {"settings": asdict(settings), "modes": {}, "rollouts": 0,
                       "dense_validations": 0, "config_hash": teacher_config_hash(cfg),
                       "validator": type(self.validator).__name__, "kernel": self.model.kernel_name,
                       "carla_braking_response": (asdict(self.validator.response)
                                                  if hasattr(self.validator, "response") else None),
                       "input_history": ("recorded_applied_holds" if applied_history is not None
                                         else "unavailable_assumed_coasting"),
                       "previous_control_for_cost": previous.tolist(),
                       "target_semantics": "best_dense_verified_bounded_sequence",
                       "coverage_bounds": None if coverage_bounds is None else coverage_bounds.tolist(),
                       "coverage_coarse_rejections": 0, "coverage_dense_rejections": 0,
                       "future_schedule_used": False}
        state = np.asarray(observation.state)
        if state.shape != (7,) or not np.isfinite(state).all():
            diagnostics.update(status="invalid_observation", elapsed_s=perf_counter() - started)
            return {"targets": targets, "valid": valid_targets, "costs": target_costs,
                    "elite_controls": elite_controls, "diagnostics": diagnostics}
        centers = self._bounded(mode_centers(observation, cfg))
        active = active_modes(observation, cfg)
        rng = np.random.default_rng(settings.seed)
        base_sigma = np.broadcast_to(
            [cfg.planner.noise_ax_m_s2, cfg.planner.noise_steering_rate_rad_s], (n, 2)).copy()
        rho = cfg.planner.noise_correlation
        elite_count = max(2, int(np.ceil(settings.samples_per_mode * settings.elite_fraction)))
        elite_count = min(elite_count, settings.samples_per_mode)

        for index, mode in enumerate(MODES):
            mode_started = perf_counter()
            row = {"status": "no_valid_found", "active": bool(active[index]), "iterations": [],
                   "seed_witnesses": [], "dense_attempts": 0, "verified_elites": 0,
                   "coverage_coarse_rejections": 0, "coverage_dense_rejections": 0}
            diagnostics["modes"][mode] = row
            if not active[index]:
                row["status"] = "inactive_geometry"
                row["elapsed_s"] = perf_counter() - mode_started
                continue
            bank, names = deterministic_seed_bank(observation, cfg, mode, centers[index], max_count=2)
            # Preserve the original B1 center as an independent baseline even
            # when its dynamic seed bank chooses a different initialization.
            seeds = [self._bounded(sequence) for sequence in bank]
            labels = list(names)
            if not any(np.array_equal(sequence, centers[index]) for sequence in seeds):
                seeds.append(centers[index].copy())
                labels.append("analytic_center")
            mean, sigma = seeds[0].copy(), base_sigma.copy()
            retained = {}

            for iteration in range(settings.iterations):
                noise = rng.standard_normal((settings.samples_per_mode, n, 2))
                for step in range(1, n):
                    noise[:, step] = rho * noise[:, step - 1] + np.sqrt(1 - rho**2) * noise[:, step]
                controls = self._bounded(mean + noise * sigma)
                controls[0] = self._bounded(mean)
                for slot, seed in enumerate(seeds, start=1):
                    if slot < len(controls):
                        controls[slot] = seed
                cost, feasible, ranking, coverage = self._evaluate(
                    observation, controls, mode, previous, coverage_bounds)
                diagnostics["rollouts"] += len(controls)
                rejected = int(np.count_nonzero(~coverage))
                row["coverage_coarse_rejections"] += rejected
                diagnostics["coverage_coarse_rejections"] += rejected
                good = np.flatnonzero(feasible)
                if len(good):
                    ordered = good[np.argsort(cost[good], kind="stable")]
                    for sample in ordered[:max(settings.dense_candidates * 2, settings.elite_keep)]:
                        sequence = controls[sample].copy()
                        retained[sequence.tobytes()] = (float(cost[sample]), sequence)
                    chosen = ordered[:elite_count]
                else:
                    chosen = np.argsort(ranking, kind="stable")[:elite_count]
                row["iterations"].append(
                    {"iteration": iteration, "coarse_valid": int(len(good)),
                     "coarse_valid_fraction": float(np.mean(feasible)),
                     "coverage_rejections": rejected,
                     "best_valid_cost": float(np.min(cost[good])) if len(good) else None})
                update_mean = np.mean(controls[chosen], axis=0)
                update_sigma = np.std(controls[chosen], axis=0)
                mean = settings.smoothing * mean + (1 - settings.smoothing) * update_mean
                sigma = settings.smoothing * sigma + (1 - settings.smoothing) * update_sigma
                sigma = np.clip(sigma, settings.sigma_floor_fraction * base_sigma, 2 * base_sigma)

            verified = {}

            def certify(sequence, source):
                key = sequence.tobytes()
                if key in verified:
                    return True, verified[key][0]
                capture = ({"capture_response": True} if coverage_bounds is not None
                           and hasattr(self.validator, "response") else {})
                proof = self.validator.validate_plan(observation.state, sequence,
                                                     observation.road, observation.obstacles, **capture)
                row["dense_attempts"] += 1
                diagnostics["dense_validations"] += 1
                coverage = all(self._coverage_mask(path, coverage_bounds) for path in
                               (proof.states, proof.braking.states, *proof.response_states))
                if not coverage:
                    row["coverage_dense_rejections"] += 1
                    diagnostics["coverage_dense_rejections"] += 1
                accepted = bool(proof.valid and coverage
                                and mode_predicate(mode, proof.states, sequence, observation, config=cfg))
                if not accepted:
                    return False, None
                coarse = self.model.rollout(observation.state, sequence, cfg.timing.planner_dt_s)
                score = float(trajectory_cost(coarse, sequence, observation, previous,
                                             cfg.timing.planner_dt_s, cfg.costs, cfg.vehicle)
                              + mode_terminal_penalty(mode, coarse, observation, cfg))
                diagnostics["rollouts"] += 1
                if not np.isfinite(score):
                    return False, None
                verified[key] = (score, sequence.copy(), source)
                return True, score

            # Seed witnesses are certified independently of the CEM ranking.
            # This separates search failure from the absence of a known witness.
            baseline_costs = []
            for sequence, source in zip(seeds, labels, strict=True):
                success, score = certify(sequence, source)
                row["seed_witnesses"].append({"label": source, "valid": success, "cost": score})
                if success:
                    baseline_costs.append(score)
            candidates = sorted(retained.values(), key=lambda item: item[0])
            attempts = 0
            for _, sequence in candidates:
                if sequence.tobytes() in verified:
                    continue
                certify(sequence, "cem")
                attempts += 1
                if attempts >= settings.dense_candidates:
                    break
            # The fitted mean is not automatically a label.  It receives the
            # same complete proof as every other candidate before export.
            certify(self._bounded(mean), "final_cem_mean")
            ordered_verified = sorted(verified.values(), key=lambda item: item[0])
            if ordered_verified:
                best_cost, best_sequence, source = ordered_verified[0]
                targets[index] = best_sequence
                valid_targets[index] = True
                target_costs[index] = best_cost
                elite_controls[index] = np.stack([item[1] for item in ordered_verified[:settings.elite_keep]])
                row.update(status="verified", best_cost=best_cost, best_source=source,
                           verified_elites=len(ordered_verified), exported_elites=len(elite_controls[index]),
                           best_seed_cost=min(baseline_costs) if baseline_costs else None,
                           improvement_over_seed=(min(baseline_costs) - best_cost) if baseline_costs else None)
            row["elapsed_s"] = perf_counter() - mode_started
        diagnostics.update(status="verified" if valid_targets.any() else "no_valid_found",
                           elapsed_s=perf_counter() - started,
                           verified_modes=int(valid_targets.sum()))
        return {"targets": targets, "valid": valid_targets, "costs": target_costs,
                "elite_controls": elite_controls, "diagnostics": diagnostics}

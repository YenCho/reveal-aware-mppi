"""B0: one Gaussian proposal, likelihood-corrected MPPI, with final plan verification."""

from math import ceil
from time import perf_counter

import numpy as np

from highway_mppi.budget import WorkBudgetExceeded
from highway_mppi.config import DevelopmentConfig
from highway_mppi.costs import trajectory_cost
from highway_mppi.devices import select_device
from highway_mppi.dynamics import BicycleModel
from highway_mppi.types import Observation, PlannerOutput, PlannerStatus
from highway_mppi.validation import Validator


class GaussianMPPI:
    def __init__(self, config: DevelopmentConfig, *, clock=perf_counter, backend=None):
        self.device_selection = select_device(config.runtime.device)
        self.device = self.device_selection.selected
        self.backend_name = backend or ("torch" if self.device == "cuda" else "numpy")
        if self.backend_name not in ("numpy", "torch"):
            raise ValueError("backend must be numpy or torch")
        if self.backend_name == "numpy" and self.device != "cpu":
            raise ValueError("numpy backend requires device=cpu; no implicit CPU fallback")
        self._torch = None
        if self.backend_name == "torch":
            from highway_mppi.torch_backend import TorchBackend

            self._torch = TorchBackend(config, self.device)
        self.config = config
        self.model = BicycleModel(config.vehicle, cpu_kernel=config.runtime.cpu_kernel)
        self.validator = Validator(self.model, config.timing, config.validation)
        self.rng = np.random.default_rng(config.runtime.seed)
        self.nominal = np.zeros((config.timing.horizon_steps, 2))
        self.previous_control = np.zeros(2)
        self.clock = clock
        self.calls = 0

    def synchronize(self):
        """Wait for this planner's device work; NumPy is already synchronous."""
        if self._torch is not None:
            self._torch.synchronize()

    def _whiten(self, raw):
        p = self.config.planner
        sigma = np.array([p.noise_ax_m_s2, p.noise_steering_rate_rad_s])
        z = np.asarray(raw) / sigma
        out = z.copy()
        out[..., 1:, :] = (z[..., 1:, :] - p.noise_correlation * z[..., :-1, :]) / np.sqrt(
            1 - p.noise_correlation**2
        )
        return out

    def sample(self, mean, innovations=None):
        if self._torch is not None:
            return self._torch.sample(mean, innovations)
        p = self.config.planner
        shape = (p.samples, *mean.shape)
        z = (
            self.rng.standard_normal(shape)
            if innovations is None
            else np.asarray(innovations, dtype=float).copy()
        )
        if z.shape != shape:
            raise ValueError(f"innovations must have shape {shape}")
        if p.antithetic_steering:
            # Each member still has q=N(mean,C). Pairs share longitudinal noise
            # and reflect lateral noise; correlation between samples reduces
            # accidental steering bias in symmetric scenes, without mode labels.
            pairs = p.samples // 2
            z[pairs : 2 * pairs] = z[:pairs]
            z[pairs : 2 * pairs, :, 1] *= -1
        rho = p.noise_correlation
        for t in range(1, mean.shape[0]):
            z[:, t] = rho * z[:, t - 1] + np.sqrt(1 - rho**2) * z[:, t]
        noise = z * [p.noise_ax_m_s2, p.noise_steering_rate_rad_s]
        return mean + noise, noise

    def log_importance_ratio(self, raw, noise):
        if self._torch is not None and self._torch.torch.is_tensor(raw):
            return self._torch.log_importance_ratio(raw, self._torch.tensor(noise))
        # p=N(0,C), q=N(mean,C), evaluated BEFORE deterministic actuator clipping.
        return -0.5 * np.sum(self._whiten(raw) ** 2 - self._whiten(noise) ** 2, axis=(-2, -1))

    def bounded_sequence(self, raw):
        if self._torch is not None and self._torch.torch.is_tensor(raw):
            return self._torch.bounded_sequence(raw)
        v = self.config.vehicle
        return np.clip(
            raw,
            [v.ax_min_m_s2, -v.steering_rate_max_rad_s],
            [v.ax_max_m_s2, v.steering_rate_max_rad_s],
        )

    def evaluate_batch(
        self, observation, mean=None, innovations=None, previous_control=None, *, as_numpy=True
    ):
        """Diagnostic batch API with explicit common innovations [K,N,2].

        Torch results stay on device if as_numpy=False. Downloading a full batch
        is deliberately confined to this comparison API, never the CUDA plan loop.
        This method does not shift/replace the planner nominal or emit a command.
        """
        mean = self.nominal.copy() if mean is None else mean
        previous = self.previous_control if previous_control is None else previous_control
        if self._torch is not None:
            result = self._torch.evaluate(observation, mean, previous, innovations)
            if as_numpy:
                return {key: self._torch.numpy(value) for key, value in result.items()}
            return result
        raw, noise = self.sample(mean, innovations)
        controls = self.bounded_sequence(raw)
        states = self.model.rollout(observation.state, controls, self.config.timing.planner_dt_s)
        check = self.validator.trajectory(states, controls, observation.road, observation.obstacles)
        costs = trajectory_cost(
            states,
            controls,
            observation,
            previous,
            self.config.timing.planner_dt_s,
            self.config.costs,
            self.config.vehicle,
        )
        log_ratio = self.log_importance_ratio(raw, noise)
        log_weights = -costs / self.config.planner.temperature + log_ratio
        valid = np.asarray(check.valid) & np.isfinite(log_weights)
        log_weights[~valid] = -np.inf
        weights = np.zeros_like(costs)
        updated = np.asarray(mean).copy()
        if valid.any():
            weights = np.exp(log_weights - np.max(log_weights))
            weights /= weights.sum()
            eta = self.config.planner.update_rate
            updated = (1 - eta) * mean + eta * np.einsum("k,ktd->td", weights, raw)
        return {
            "raw": raw,
            "noise": noise,
            "controls": controls,
            "states": states,
            "costs": costs,
            "log_ratio": log_ratio,
            "log_weights": log_weights,
            "weights": weights,
            "updated_mean": updated,
            "order": np.argsort(-log_weights),
            "valid": valid,
            "finite": np.asarray(check.finite),
            "actuator_ok": np.asarray(check.actuator_ok),
            "collision": np.asarray(check.collision),
            "road_departure": np.asarray(check.road_departure),
        }

    def _iteration_innovations(self, innovations, iteration):
        if innovations is None:
            return None
        shape = (self.config.planner.samples, self.config.timing.horizon_steps, 2)
        if tuple(innovations.shape) == shape and self.config.planner.iterations == 1:
            return innovations
        expected = (self.config.planner.iterations, *shape)
        if tuple(innovations.shape) != expected:
            raise ValueError(f"plan innovations must have shape {expected}")
        return innovations[iteration]

    def evaluate_chunked(
        self,
        observation,
        mean=None,
        innovations=None,
        previous_control=None,
        *,
        work_budget=None,
        chunk_size=32,
    ):
        """Evaluate one unchanged Gaussian proposal with bounded CPU work units.

        Sampling consumes the original full-batch RNG stream exactly once.
        Antithetic partners travel together, then completed samples are restored
        to source-index order before the one importance-weighted update. The
        returned arrays are diagnostic only; ordinary plan logs keep counts and
        compact index ranges rather than raw trajectories.
        """
        if self._torch is not None:
            raise ValueError("chunked Gaussian evaluation requires the NumPy CPU backend")
        p, cfg = self.config.planner, self.config
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError("chunk_size must be a positive integer")
        if p.antithetic_steering and (p.samples % 2 or chunk_size % 2):
            raise ValueError("antithetic chunking requires even sample and chunk counts")
        mean = self.nominal.copy() if mean is None else np.asarray(mean)
        previous = self.previous_control if previous_control is None else previous_control
        before = self.clock()
        raw, noise = self.sample(mean, innovations)
        sampling_elapsed = self.clock() - before
        source = np.arange(p.samples)
        if p.antithetic_steering:
            half = p.samples // 2
            # Original sample i is paired with i + K/2, not its neighbour.
            source = np.column_stack((source[:half], source[half:])).reshape(-1)
        completed, pieces, chunk_sizes, stage_times = [], [], [], []
        stage_parts = {
            key: 0.0 for key in ("rollout_s", "coarse_check_s", "cost_s", "importance_s")
        }
        executed = 0
        denied = numerical_failure = False
        for offset in range(0, p.samples, chunk_size):
            if work_budget is not None and not work_budget.permit_rollout():
                denied = True
                break
            indices = source[offset : offset + chunk_size]
            # Keep each chunk's first/second halves in original source order.
            indices = np.sort(indices)
            started = self.clock()
            try:
                controls = self.bounded_sequence(raw[indices])
                before = self.clock()
                executed += len(indices)
                chunk_sizes.append(len(indices))
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    states = self.model.rollout(
                        observation.state, controls, cfg.timing.planner_dt_s
                    )
                stage_parts["rollout_s"] += self.clock() - before
                before = self.clock()
                check = self.validator.trajectory(
                    states, controls, observation.road, observation.obstacles
                )
                stage_parts["coarse_check_s"] += self.clock() - before
                before = self.clock()
                costs = trajectory_cost(
                    states, controls, observation, previous, cfg.timing.planner_dt_s,
                    cfg.costs, cfg.vehicle,
                )
                stage_parts["cost_s"] += self.clock() - before
                before = self.clock()
                log_ratio = self.log_importance_ratio(raw[indices], noise[indices])
                log_weights = -costs / p.temperature + log_ratio
                valid = np.asarray(check.valid) & np.isfinite(log_weights)
                log_weights[~valid] = -np.inf
                stage_parts["importance_s"] += self.clock() - before
                completed.append(indices)
                pieces.append({
                    "controls": controls, "states": states, "costs": costs,
                    "log_ratio": log_ratio, "log_weights": log_weights, "valid": valid,
                    **{key: np.asarray(getattr(check, key)) for key in (
                        "finite", "actuator_ok", "collision", "road_departure"
                    )},
                })
            except (FloatingPointError, OverflowError, ValueError):
                # Previous completed work remains useful; an incomplete chunk
                # contributes to actual K but never to candidate weights.
                numerical_failure = True
                break
            finally:
                elapsed = self.clock() - started
                stage_times.append(elapsed)
                if work_budget is not None:
                    # This estimate includes rollout, check, cost and ratio,
                    # once per chunk, instead of timing only the native kernel.
                    work_budget.after_rollout(elapsed)
        before = self.clock()
        indices = np.concatenate(completed) if completed else np.empty(0, dtype=int)
        restore = np.argsort(indices)
        indices = indices[restore]
        result = {
            "raw": raw[indices], "noise": noise[indices],
            "controls": np.empty((0, *mean.shape)),
            "states": np.empty((0, len(mean) + 1, 7)),
            **{key: np.empty(0) for key in ("costs", "log_ratio", "log_weights")},
            **{key: np.empty(0, dtype=bool) for key in (
                "valid", "finite", "actuator_ok", "collision", "road_departure"
            )},
        }
        if pieces:
            for key in pieces[0]:
                result[key] = np.concatenate([piece[key] for piece in pieces])[restore]
        weights = np.zeros_like(result["costs"])
        updated = mean.copy()
        if result["valid"].any():
            weights = np.exp(result["log_weights"] - np.max(result["log_weights"]))
            weights /= weights.sum()
            updated = (1 - p.update_rate) * mean + p.update_rate * np.einsum(
                "k,ktd->td", weights, result["raw"]
            )
        result.update(
            weights=weights, updated_mean=updated,
            order=np.argsort(-result["log_weights"]), sample_indices=indices,
            generated_sample_count=len(raw), rollouts_executed=executed,
            chunk_sizes=chunk_sizes, chunk_stage_elapsed_s=stage_times,
            chunk_stage_parts=stage_parts, sampling_elapsed_s=sampling_elapsed,
            aggregation_elapsed_s=self.clock() - before,
            chunk_admission_denied=denied, numerical_failure=numerical_failure,
        )
        return result

    def _verified_prediction(self, observation, controls, verified):
        """Reuse dense states only when both rollouts use identical integration steps.

        Different subdivision rounding can change the numerical trajectory. In
        that case keep the established planner-grid rollout for predictions.
        Validation doubles without dense states also retain that behavior.
        """
        dt = self.config.timing.planner_dt_s
        integration_dt = self.config.vehicle.integration_dt_s
        subdivisions = ceil(dt / min(self.config.timing.simulator_dt_s, integration_dt))
        dense_dt = dt / subdivisions
        coarse_steps = max(1, ceil(dt / integration_dt - 1e-12))
        dense_steps = max(1, ceil(dense_dt / integration_dt - 1e-12))
        states = getattr(verified, "states", None)
        if (
            states is not None
            and states.shape == (len(controls) * subdivisions + 1, 7)
            and coarse_steps == subdivisions * dense_steps
            and dt / coarse_steps == dense_dt / dense_steps
        ):
            return states[::subdivisions].copy(), True
        return self.model.rollout(observation.state, controls, dt), False

    def plan(
        self, observation: Observation, innovations=None, *, work_budget=None, chunk_size=None
    ) -> PlannerOutput:
        started = self.clock()
        cfg, p = self.config, self.config.planner
        dt = cfg.timing.planner_dt_s
        deadline = p.deadline_s
        diagnostics = {
            "valid_sample_count": 0,
            "weighted_update_valid": False,
            "selected": "none",
            "failure_is_physical_infeasibility": False,
            "backend": self.backend_name,
            "device": self.device,
            "cpu_kernel_requested": self.model.cpu_kernel_selection.requested,
            "cpu_kernel": self.model.cpu_kernel_selection.selected,
            "cpu_kernel_fallback_reason": self.model.cpu_kernel_selection.fallback_reason,
            "cpu_kernel_build": self.model.cpu_kernel_metadata,
            "dtype": "float64",
            "final_validation_calls": 0,
            "final_validation_cache_hits": 0,
            "verified_trajectory_reuses": 0,
            "prediction_rollouts": 0,
        }
        if chunk_size is not None:
            # Admission can fail during a later dense proof. The CPU adapter
            # must still report work already executed in this observation cycle.
            diagnostics.update(candidate_validation_successes=0, candidate_validation_failures=0)
            self._chunk_cycle_diagnostics = diagnostics
        # A proof belongs to this observation, vehicle, grid and validator only.
        # Never retain it across plan calls, where state/obstacles may change.
        validation_cache = {}

        def validate_candidate(bounded):
            key = (bounded.shape, bounded.dtype.str, bounded.tobytes())
            if key in validation_cache:
                diagnostics["final_validation_cache_hits"] += 1
                return validation_cache[key]
            checked = self.validator.validate_plan(
                observation.state, bounded, observation.road, observation.obstacles
            )
            diagnostics["final_validation_calls"] += 1
            if chunk_size is not None:
                key_result = (
                    "candidate_validation_successes"
                    if checked.valid
                    else "candidate_validation_failures"
                )
                diagnostics[key_result] += 1
            validation_cache[key] = checked
            return checked

        def prediction(bounded, verified):
            states, reused = self._verified_prediction(observation, bounded, verified)
            diagnostics["verified_trajectory_reuses"] += int(reused)
            diagnostics["prediction_rollouts"] += int(not reused)
            return states

        if np.asarray(observation.state).shape != (7,):
            raise ValueError("observation state must have shape (7,)")
        if not np.isfinite(observation.state).all():
            command = np.array([cfg.vehicle.ax_min_m_s2, 0.0])
            now = self.clock()
            return PlannerOutput(
                command,
                now,
                observation.sim_time_s,
                np.empty((0, 7)),
                np.empty((0, 2)),
                PlannerStatus.NO_VALID_CANDIDATE,
                now - started,
                True,
                False,
                {
                    **diagnostics,
                    "reason": "nonfinite_observation",
                    "prediction_available": False,
                    "command_ready_elapsed_s": now - started,
                    "fallback_command_ready_elapsed_s": now - started,
                    "stop_verification_finished_elapsed_s": None,
                },
            )
        mean = self.nominal.copy()
        if self.calls:
            mean[:-1] = mean[1:]
            mean[-1] = 0.0
        warm_start = mean.copy()
        self.calls += 1
        selected = None
        selected_raw = None
        selected_verification_finished = None
        late = False
        for iteration in range(p.iterations):
            supplied = self._iteration_innovations(innovations, iteration)
            if self._torch is not None:
                batch = self._torch.evaluate(observation, mean, self.previous_control, supplied)
                candidates, top_valid, summary = self._torch.candidate_bundle(batch, warm_start)
                diagnostics["valid_sample_count"] = int(summary[0])
                if not bool(summary[2]):
                    diagnostics["reason"] = "rollout_numerical_failure"
                    break
                if deadline is not None and self.clock() - started > deadline:
                    late = True
                    break
                if not diagnostics["valid_sample_count"]:
                    break
                mean = batch["updated_mean"]
                diagnostics["effective_sample_size"] = float(summary[1])
                candidate_raw = list(candidates[:2])
                candidate_raw.extend(candidates[2:][top_valid])
            elif chunk_size is not None:
                batch = self.evaluate_chunked(
                    observation, mean, supplied, self.previous_control,
                    work_budget=work_budget, chunk_size=chunk_size,
                )
                valid, raw = batch["valid"], batch["raw"]
                indices = batch["sample_indices"]
                # Inclusive ranges preserve source-index provenance compactly.
                runs = np.split(indices, np.flatnonzero(np.diff(indices) != 1) + 1)
                diagnostics.update(
                    valid_sample_count=int(valid.sum()),
                    generated_sample_count=batch["generated_sample_count"],
                    evaluated_sample_count=len(indices),
                    evaluated_sample_index_ranges=[
                        [int(run[0]), int(run[-1])] for run in runs if len(run)
                    ],
                    rollout_chunk_sizes=batch["chunk_sizes"],
                    rollout_chunk_stage_elapsed_s=batch["chunk_stage_elapsed_s"],
                    rollout_chunk_stage_parts=batch["chunk_stage_parts"],
                    rollout_sampling_elapsed_s=batch["sampling_elapsed_s"],
                    rollout_aggregation_elapsed_s=batch["aggregation_elapsed_s"],
                    rollout_chunk_admission_denied=batch["chunk_admission_denied"],
                    rollout_chunk_numerical_failure=batch["numerical_failure"],
                )
                if not batch["rollouts_executed"] and batch["chunk_admission_denied"]:
                    raise WorkBudgetExceeded("Gaussian first chunk admission refused")
                if not valid.any():
                    break
                mean = batch["updated_mean"]
                weights = batch["weights"]
                diagnostics["effective_sample_size"] = float(1.0 / (weights @ weights))
                candidate_raw = [mean, warm_start]
                candidate_raw.extend(
                    raw[i] for i in batch["order"][: p.final_candidates] if valid[i]
                )
            else:
                # Keep the established NumPy operation/reduction order and RNG.
                raw, noise = self.sample(mean) if supplied is None else self.sample(mean, supplied)
                controls = self.bounded_sequence(raw)
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        states = self.model.rollout(observation.state, controls, dt)
                except (FloatingPointError, OverflowError, ValueError):
                    diagnostics["reason"] = "rollout_numerical_failure"
                    break
                check = self.validator.trajectory(
                    states, controls, observation.road, observation.obstacles
                )
                valid = np.asarray(check.valid)
                diagnostics["valid_sample_count"] = int(valid.sum())
                costs = trajectory_cost(
                    states, controls, observation, self.previous_control, dt, cfg.costs, cfg.vehicle
                )
                log_weights = -costs / p.temperature + self.log_importance_ratio(raw, noise)
                log_weights[~valid] = -np.inf
                if deadline is not None and self.clock() - started > deadline:
                    late = True
                    break
                if not valid.any():
                    break
                weights = np.exp(log_weights - np.max(log_weights))
                weights /= weights.sum()
                mean = (1 - p.update_rate) * mean + p.update_rate * np.einsum(
                    "k,ktd->td", weights, raw
                )
                diagnostics["effective_sample_size"] = float(1.0 / (weights @ weights))
                candidate_raw = [mean, warm_start]
                order = np.argsort(-log_weights)
                candidate_raw.extend(raw[i] for i in order[: p.final_candidates] if valid[i])
            # Final verification applies equally to every backend and candidate.
            for index, candidate in enumerate(candidate_raw):
                bounded = self.bounded_sequence(candidate)
                verified = validate_candidate(bounded)
                verification_finished = self.clock() - started
                if deadline is not None and verification_finished > deadline:
                    late = True
                    break
                if verified.valid:
                    selected = (bounded, prediction(bounded, verified))
                    selected_raw = candidate.copy()
                    selected_verification_finished = verification_finished
                    diagnostics["weighted_update_valid"] = index == 0
                    diagnostics["selected"] = (
                        "weighted_mean"
                        if index == 0
                        else "retained_plan"
                        if index == 1
                        else "sample_recovery"
                    )
                    diagnostics["terminal_stop_verified"] = True
                    break
            if late:
                break
        if (
            selected is None
            and not late
            and diagnostics.get("reason") != "rollout_numerical_failure"
        ):
            retained = self.bounded_sequence(warm_start)
            checked = validate_candidate(retained)
            verification_finished = self.clock() - started
            if checked.valid:
                selected = (retained, prediction(retained, checked))
                selected_raw = warm_start.copy()
                selected_verification_finished = verification_finished
                diagnostics.update(selected="retained_plan", terminal_stop_verified=True)
        # A deadline applies through verification/emission; late candidate is never executed.
        if deadline is not None and self.clock() - started > deadline:
            late = True
        if selected is not None and not late:
            controls, states = selected
            self.nominal = selected_raw
            command = controls[0].copy()
            status = PlannerStatus.VALID
            fallback, stop_verified = False, False
            ready = self.clock() - started
            diagnostics.update(
                command_ready_elapsed_s=ready,
                fallback_command_ready_elapsed_s=None,
                stop_verification_finished_elapsed_s=selected_verification_finished,
            )
        else:
            command = self.validator.brake_control(observation.state)
            ready = self.clock() - started
            diagnostics.update(
                command_ready_elapsed_s=ready,
                fallback_command_ready_elapsed_s=ready,
            )
            braking = self.validator.braking_continuation(
                observation.state, observation.road, observation.obstacles
            )
            diagnostics["stop_verification_finished_elapsed_s"] = self.clock() - started
            controls, states = braking.controls, braking.states
            stop_verified = bool(braking.valid and braking.stopped)
            if deadline is not None and self.clock() - started > deadline:
                late = True
            status = (
                PlannerStatus.DEADLINE_EXCEEDED
                if late
                else PlannerStatus.VERIFIED_STOP
                if stop_verified
                else PlannerStatus.NO_VALID_CANDIDATE
            )
            diagnostics["selected"] = "braking_fallback"
            diagnostics["terminal_stop_verified"] = False
            diagnostics["reason"] = "deadline" if late else "no_verified_candidate"
            self.nominal[:] = 0.0
            fallback = True
        self.previous_control = command.copy()
        now = self.clock()
        if deadline is not None and now - started > deadline and not fallback:
            # Covers emission bookkeeping as well as the main calculation.
            command = self.validator.brake_control(observation.state)
            ready = self.clock() - started
            diagnostics.update(
                command_ready_elapsed_s=ready,
                fallback_command_ready_elapsed_s=ready,
            )
            braking = self.validator.braking_continuation(
                observation.state, observation.road, observation.obstacles
            )
            diagnostics["stop_verification_finished_elapsed_s"] = self.clock() - started
            controls, states = braking.controls, braking.states
            status = PlannerStatus.DEADLINE_EXCEEDED
            fallback, stop_verified = True, bool(braking.valid and braking.stopped)
            diagnostics.update(
                selected="braking_fallback", reason="deadline", terminal_stop_verified=False
            )
            self.nominal[:] = 0
            self.previous_control = command.copy()
            now = self.clock()
        if not np.isfinite(states).all():
            states, controls = np.empty((0, 7)), np.empty((0, 2))
            diagnostics["prediction_available"] = False
        return PlannerOutput(
            command,
            now,
            observation.sim_time_s,
            states,
            controls,
            status,
            now - started,
            fallback,
            stop_verified,
            diagnostics,
            min(cfg.timing.simulator_dt_s, cfg.vehicle.integration_dt_s) if fallback else dt,
        )

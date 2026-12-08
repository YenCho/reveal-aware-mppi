"""B1 CPU pilot: four explicit proposals sharing B0's total rollout budget/validator."""

from time import perf_counter

import numpy as np

from highway_mppi.costs import trajectory_cost
from highway_mppi.execution_history import ExecutionHistory
from highway_mppi.planner import GaussianMPPI
from highway_mppi.types import PlannerOutput, PlannerStatus

MODES = ("keep", "brake", "left", "right")


def mode_centers(observation, config):
    """Analytical smooth lane-change seeds; no hidden model rollouts."""
    n, dt = config.timing.horizon_steps, config.timing.planner_dt_s
    time = np.arange(n + 1) * dt
    duration = max(n * dt, 2.0)
    fraction = np.clip(time / duration, 0, 1)
    blend = 10 * fraction**3 - 15 * fraction**4 + 6 * fraction**5
    speed = max(float(observation.state[3]), 2.0)
    x = observation.state[0] + speed * time
    reference = (
        np.zeros(n + 1) if observation.route is None else observation.route.reference_at(x)[0]
    )
    base = reference + (observation.state[1] - reference[0]) * (1 - blend)
    means = np.zeros((len(MODES), n, 2))
    means[:, :, 0] = np.clip(
        (observation.target_speed_m_s - observation.state[3]) / 2,
        config.vehicle.ax_min_m_s2,
        config.vehicle.ax_max_m_s2,
    )
    for index, offset in enumerate(
        (0.0, 0.0, observation.road.lane_width, -observation.road.lane_width)
    ):
        y = base + offset * blend
        lateral_acceleration = np.gradient(np.gradient(y, dt), dt)
        desired_steering = np.arctan(
            (config.vehicle.lf_m + config.vehicle.lr_m) * lateral_acceleration / speed**2
        )
        desired_steering[0] = observation.state[6]
        means[index, :, 1] = np.diff(desired_steering) / dt
    means[1, :, 0] = config.vehicle.ax_min_m_s2
    means[1, :, 1] = 0
    means[1, 0, 1] = -observation.state[6] / dt
    return means


def active_modes(observation, config):
    terminal_x = observation.state[0] + max(observation.state[3], 0) * config.timing.horizon_s
    reference_y = (
        0.0 if observation.route is None else float(observation.route.reference_at(terminal_x)[0])
    )
    lower, upper = observation.road.bounds_at(terminal_x)
    half_width = config.vehicle.width_m / 2 + config.validation.road_margin_m
    return np.array(
        [
            True,
            True,
            reference_y + observation.road.lane_width + half_width <= upper,
            reference_y - observation.road.lane_width - half_width >= lower,
        ]
    )


def mode_predicate(mode, states, controls, observation, *, config=None):
    """Check initiation and, with known vehicle geometry, an observed lane change."""
    terminal = np.asarray(states)[..., -1, :]
    reference_y = (
        0.0 if observation.route is None else observation.route.reference_at(terminal[..., 0])[0]
    )
    offset = {"keep": 0, "brake": 0, "left": 1, "right": -1}[mode] * observation.road.lane_width
    in_corridor = np.abs(terminal[..., 1] - reference_y - offset) <= observation.road.lane_width / 2
    if config is not None and mode in ("left", "right"):
        reference_now = (0.0 if observation.route is None
                         else float(observation.route.reference_at(observation.state[0])[0]))
        sign = 1 if mode == "left" else -1
        signed_y = sign * (observation.state[1] - reference_now)
        half_lane = observation.road.lane_width / 2
        if abs(signed_y - observation.road.lane_width) <= half_lane:
            return in_corridor
        yaw = observation.state[2]
        half_extent = (config.vehicle.length_m * abs(np.sin(yaw))
                       + config.vehicle.width_m * abs(np.cos(yaw))) / 2
        if (0 < signed_y < half_lane and signed_y + half_extent >= half_lane
                and active_modes(observation, config)[MODES.index(mode)]):
            return (in_corridor & (sign * (terminal[..., 1] - reference_y) > signed_y + 1e-6)
                    & (terminal[..., 0] > observation.state[0] + 1e-6))
    displacement = terminal[..., 1] - observation.state[1]
    if mode == "brake":
        return (terminal[..., 3] <= observation.state[3] + 1e-9) & (
            np.mean(controls[..., 0], axis=-1) <= 1e-9
        )
    if mode == "left":
        return in_corridor & (displacement >= observation.road.lane_width / 2)
    if mode == "right":
        return in_corridor & (displacement <= -observation.road.lane_width / 2)
    return in_corridor


def mode_terminal_penalty(mode, states, observation, config):
    terminal = np.asarray(states)[..., -1, :]
    reference = (
        0.0 if observation.route is None else observation.route.reference_at(terminal[..., 0])[0]
    )
    center = (
        reference
        + {"keep": 0, "brake": 0, "left": 1, "right": -1}[mode] * observation.road.lane_width
    )
    target_speed = 0.0 if mode == "brake" else observation.target_speed_m_s
    return config.planner.mode_terminal_cost * (
        (terminal[..., 1] - center) ** 2 + (terminal[..., 3] - target_speed) ** 2
    )


class FourModeMPPI(GaussianMPPI):
    """A small B1 implementation, not an M0-selected tuning or a latency claim.

    Each mode gets an equal share of K (remainder in declared mode order). One
    member is a deterministic mode seed, the others are Gaussian samples. MPPI
    updates use stochastic members only; every seed still consumes one rollout.
    Final dense validation and fallback use exactly B0's Validator.
    """

    def __init__(
        self,
        config,
        *,
        clock=perf_counter,
        retention=True,
        retention_strategy="recovery_only",
        seed_strategy="legacy",
        work_budget=None,
        max_final_validations=None,
    ):
        if config.runtime.device != "cpu":
            raise ValueError("B1 pilot requires explicit CPU")
        if config.planner.samples < len(MODES):
            raise ValueError("B1 needs at least four total rollouts")
        super().__init__(config, clock=clock, backend="numpy")
        self.last_batch = None
        self.mode_nominals = None
        if retention_strategy not in ("recovery_only", "recovery_first"):
            raise ValueError("unknown executable recovery strategy")
        if seed_strategy not in ("legacy", "dynamic"):
            raise ValueError("unknown deterministic seed strategy")
        self.retention = bool(retention)
        self.retention_strategy = retention_strategy
        self.seed_strategy = seed_strategy
        self.execution_history = ExecutionHistory()
        self.work_budget = work_budget
        self.max_final_validations = max_final_validations

    def notify_applied(
        self,
        command,
        start_time_s,
        duration_s,
        *,
        output=None,
        source="selected",
        actual_control=None,
    ):
        """Report the requested input actually held by the plant for this span.

        ``actual_control`` can record saturation telemetry; matching uses the
        requested command because the common model applies state saturation.
        """
        if not self.retention:
            return 0.0
        return self.execution_history.applied(
            command, start_time_s, duration_s, output=output, source=source
        )

    def notify_discarded(self, output, reason, sim_time_s):
        if self.retention:
            self.execution_history.discarded(output, reason, sim_time_s)

    @staticmethod
    def _continuation_predicate(sequence, states, observation, controls=None):
        if sequence.mode == "brake":
            # The original brake predicate constrains the complete proposal's
            # mean acceleration and terminal speed. A certified suffix can
            # accelerate locally after initial braking; reapplying initiation
            # conditions to it loses that executable recovery. Fresh common
            # stopping validation remains mandatory. Brake has no lateral
            # corridor restriction in the original four-mode contract.
            return True
        terminal = np.asarray(states)[-1]
        reference = (
            0.0 if sequence.route is None else float(sequence.route.reference_at(terminal[0])[0])
        )
        return bool(
            abs(terminal[1] - reference - sequence.lane_offset_m) <= observation.road.lane_width / 2
        )

    def proposal_parameters(self, observation, centers):
        sigma = np.broadcast_to(
            [self.config.planner.noise_ax_m_s2, self.config.planner.noise_steering_rate_rad_s],
            centers.shape,
        ).copy()
        return centers, sigma

    def _log_density(self, raw, mean, sigma):
        rho = self.config.planner.noise_correlation
        z = (raw - mean) / sigma
        white = z.copy()
        white[..., 1:, :] = (z[..., 1:, :] - rho * z[..., :-1, :]) / np.sqrt(1 - rho**2)
        return (
            -0.5 * np.sum(white**2, axis=(-2, -1))
            - np.sum(np.log(sigma), axis=(-2, -1))
            - (raw.shape[-2] - 1) * np.log(1 - rho**2)
            - raw.shape[-2] * np.log(2 * np.pi)
        )

    def evaluate_modes(self, observation, centers=None):
        cfg, p = self.config, self.config.planner
        centers = mode_centers(observation, cfg) if centers is None else centers
        active = np.flatnonzero(active_modes(observation, cfg))
        counts = np.zeros(4, dtype=int)
        quota_weights = np.array([1, 1, 1, 1] if p.quota_profile == "uniform" else [1, 1, 3, 3])
        initial = p.samples * quota_weights // quota_weights.sum()
        initial[: p.samples - initial.sum()] += 1
        counts[active] = initial[active]
        remainder = p.samples - counts.sum()
        counts[active] += remainder // len(active)
        counts[active[: remainder % len(active)]] += 1
        ids = np.repeat(np.arange(4), counts)
        z = self.rng.standard_normal((p.samples, cfg.timing.horizon_steps, 2))
        for index in range(1, cfg.timing.horizon_steps):
            z[:, index] = (
                p.noise_correlation * z[:, index - 1]
                + np.sqrt(1 - p.noise_correlation**2) * z[:, index]
            )
        means, sigma = self.proposal_parameters(observation, centers)
        broad_sigma = np.broadcast_to(
            np.array([p.broad_ax_m_s2, p.broad_steering_rate_rad_s]), sigma.shape
        )
        explore = self.rng.random(p.samples) < p.exploration_fraction
        noise = z * np.where(explore[:, None, None], broad_sigma[ids], sigma[ids])
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        noise[starts[active]] = 0
        raw = np.where(explore[:, None, None], 0.0, means[ids]) + noise
        raw[starts[active]] = means[active]
        deterministic = np.zeros(p.samples, dtype=bool)
        deterministic[starts[active]] = True
        seed_labels = {int(starts[index]): "legacy_center" for index in active}
        if self.seed_strategy == "dynamic":
            from highway_mppi.seeds import deterministic_seed_bank

            for index in active:
                seeds, labels = deterministic_seed_bank(
                    observation,
                    cfg,
                    MODES[index],
                    centers[index],
                    max_count=min(int(counts[index]), 2),
                )
                slots = np.arange(starts[index], starts[index] + len(seeds))
                raw[slots] = seeds
                deterministic[slots] = True
                seed_labels.update(
                    {int(slot): label for slot, label in zip(slots, labels, strict=False)}
                )
        controls = self.bounded_sequence(raw)
        states = self.model.rollout(observation.state, controls, cfg.timing.planner_dt_s)
        check = self.validator.trajectory(states, controls, observation.road, observation.obstacles)
        costs = trajectory_cost(
            states,
            controls,
            observation,
            self.previous_control,
            cfg.timing.planner_dt_s,
            cfg.costs,
            cfg.vehicle,
        )
        prior_sigma = np.broadcast_to([p.prior_ax_m_s2, p.prior_steering_rate_rad_s], raw.shape)
        log_prior = self._log_density(raw, mode_centers(observation, cfg)[ids], prior_sigma)
        log_proposal = np.logaddexp(
            np.log(1 - p.exploration_fraction) + self._log_density(raw, means[ids], sigma[ids]),
            np.log(p.exploration_fraction)
            + self._log_density(raw, np.zeros_like(raw), broad_sigma[ids]),
        )
        mode_costs = costs.copy()
        for index, mode in enumerate(MODES):
            members = ids == index
            if members.any():
                mode_costs[members] += mode_terminal_penalty(
                    mode, states[members], observation, cfg
                )
        log_weights = -mode_costs / p.temperature + log_prior - log_proposal
        valid = np.asarray(check.valid) & np.isfinite(log_weights)
        mode_valid = np.ones(p.samples, dtype=bool)
        for index, mode in enumerate(MODES):
            members = ids == index
            if members.any():
                mode_valid[members] = mode_predicate(
                    mode, states[members], controls[members], observation, config=cfg
                )
        valid &= mode_valid
        updated = centers.copy()
        modes = {}
        for index, name in enumerate(MODES):
            members = ids == index
            stochastic = members & valid
            if counts[index]:
                stochastic[deterministic] = False
            if stochastic.any():
                weights = np.exp(log_weights[stochastic] - np.max(log_weights[stochastic]))
                weights /= weights.sum()
                updated[index] = (1 - p.update_rate) * centers[index] + p.update_rate * np.einsum(
                    "k,ktd->td", weights, raw[stochastic]
                )
            modes[name] = {
                "rollouts": int(members.sum()),
                "valid_count": int(valid[members].sum()),
                "valid_ratio": float(valid[members].mean()) if members.any() else 0.0,
                "active": bool(counts[index]),
                "failure_reasons": {
                    "mode_constraint": int((~mode_valid[members]).sum()),
                    "collision": int(np.asarray(check.collision)[members].sum()),
                    "road_departure": int(np.asarray(check.road_departure)[members].sum()),
                    "nonfinite": int((~np.asarray(check.finite)[members]).sum()),
                    "actuator": int((~np.asarray(check.actuator_ok)[members]).sum()),
                },
            }
        return {
            "raw": raw,
            "controls": controls,
            "states": states,
            "costs": costs,
            "valid": valid,
            "ids": ids,
            "starts": starts,
            "deterministic": deterministic,
            "seed_labels": seed_labels,
            "seed_diagnostics": [
                {
                    "row": int(row),
                    "mode": MODES[ids[row]],
                    "label": seed_labels[int(row)],
                    "terminal_y_m": float(states[row, -1, 1]),
                    "displacement_y_m": float(states[row, -1, 1] - observation.state[1]),
                    "trajectory_valid": bool(np.asarray(check.valid)[row]),
                    "mode_valid": bool(mode_valid[row]),
                    "collision": bool(np.asarray(check.collision)[row]),
                    "road_departure": bool(np.asarray(check.road_departure)[row]),
                }
                for row in np.flatnonzero(deterministic)
            ],
            "updated": updated,
            "modes": modes,
        }

    def plan(self, observation):
        started = self.clock()
        cfg, p = self.config, self.config.planner
        if not np.isfinite(observation.state).all():
            return super().plan(observation)
        events = self.execution_history.before_plan(observation) if self.retention else []
        budget = self.work_budget
        if budget is not None:
            budget.begin(started, self.clock)
        centers = mode_centers(observation, cfg)
        if self.mode_nominals is not None:
            centers[:, :-1] = self.mode_nominals[:, 1:]
            centers[:, -1] = 0
        diagnostics = {
            "planner_variant": "B1",
            "rollout_budget": p.samples * p.iterations,
            "rollouts_executed": 0,
            "final_validation_calls": 0,
            "final_validation_cache_hits": 0,
            "final_failures": [],
            "mode_predicate_rejections": [],
            "modes": {},
            "backend": self.backend_name,
            "device": "cpu",
            "cpu_kernel": getattr(self.model, "kernel_name", "numpy"),
            "cpu_kernel_requested": self.model.cpu_kernel_selection.requested,
            "cpu_kernel_fallback_reason": self.model.cpu_kernel_selection.fallback_reason,
            "cpu_kernel_build": self.model.cpu_kernel_metadata,
            "failure_is_physical_infeasibility": False,
            "retention_enabled": self.retention,
            "retention_strategy": self.retention_strategy,
            "seed_strategy": self.seed_strategy,
            "execution_feedback": "explicit"
            if self.execution_history.explicit_feedback
            else "assumed_synchronous_hold",
            "execution_events": events,
            "retained_available": bool(
                self.retention and self.execution_history.active is not None
            ),
            "retained_revalidation_attempts": 0,
            "retained_revalidation_successes": 0,
            "retained_revalidation_failures": 0,
            "retained_selected": False,
            "retained_actually_applied": False,
            "executable_actually_applied": False,
            "validation_budget_exhausted": False,
        }
        cache = {}

        def validate(controls, kind):
            bounded = self.bounded_sequence(controls)
            key = (bounded.shape, bounded.tobytes())
            if key in cache:
                diagnostics["final_validation_cache_hits"] += 1
                return bounded, cache[key]
            if (
                self.max_final_validations is not None
                and diagnostics["final_validation_calls"] >= self.max_final_validations
            ):
                diagnostics["validation_budget_exhausted"] = True
                return bounded, None
            if budget is not None and not budget.permit_validation(kind):
                diagnostics["validation_budget_exhausted"] = True
                return bounded, None
            before = self.clock()
            verified = self.validator.validate_plan(
                observation.state, bounded, observation.road, observation.obstacles
            )
            if budget is not None:
                budget.after_validation(kind, self.clock() - before)
            cache[key] = verified
            diagnostics["final_validation_calls"] += 1
            return bounded, verified

        def recovery():
            sequence = self.execution_history.active if self.retention else None
            if sequence is None:
                return None
            controls, details = sequence.remaining(cfg.timing.planner_dt_s)
            diagnostics["retained_candidate"] = {
                **details,
                "candidate_id": sequence.candidate_id,
                "mode": sequence.mode,
                "target_lane_offset_m": sequence.lane_offset_m,
                "fresh_current_observation_required": True,
            }
            if not len(controls):
                diagnostics["retained_rejection_reason"] = details["reason"]
                return None
            controls, verified = validate(controls, "retained")
            if verified is None:
                diagnostics["retained_rejection_reason"] = "validation_budget"
                return None
            diagnostics["retained_revalidation_attempts"] += 1
            mode_ok = verified.valid and self._continuation_predicate(
                sequence, verified.states, observation, controls
            )
            accepted = bool(verified.valid and mode_ok)
            diagnostics["retained_revalidation_successes"] += int(accepted)
            diagnostics["retained_revalidation_failures"] += int(not accepted)
            diagnostics["retained_validation"] = {
                "valid": bool(verified.valid),
                "mode_continuation_ok": bool(mode_ok),
                "collision": bool(verified.trajectory.collision),
                "road_departure": bool(verified.trajectory.road_departure),
                "braking_extension": bool(verified.braking.valid),
                "stopped": bool(verified.braking.stopped),
                "initiation_displacement_reapplied": False,
            }
            if not accepted:
                diagnostics["retained_rejection_reason"] = (
                    "common_validation" if not verified.valid else "original_corridor"
                )
                return None
            return controls, verified, sequence.mode

        retained = recovery() if self.retention_strategy == "recovery_first" else None
        batch, late = None, False
        for _ in range(p.iterations):
            if (
                budget is not None
                and hasattr(budget, "permit_rollout")
                and not budget.permit_rollout()
            ):
                diagnostics["rollout_budget_exhausted"] = True
                break
            before = self.clock()
            batch = self.evaluate_modes(observation, centers)
            if budget is not None and hasattr(budget, "after_rollout"):
                budget.after_rollout(self.clock() - before)
            centers = batch["updated"]
            diagnostics["rollouts_executed"] += p.samples
            diagnostics["modes"] = batch["modes"]
            diagnostics["deterministic_seeds"] = batch["seed_diagnostics"]
            if p.deadline_s is not None and self.clock() - started > p.deadline_s:
                late = True
                break
        self.last_batch = batch
        diagnostics["valid_sample_count"] = 0 if batch is None else int(batch["valid"].sum())
        candidates = []
        if batch is not None:
            for index, name in enumerate(MODES):
                if not batch["modes"][name]["active"]:
                    continue
                members = np.flatnonzero((batch["ids"] == index) & batch["valid"])
                if len(members):
                    best = members[np.argmin(batch["costs"][members])]
                    candidates.append(
                        (float(batch["costs"][best]), name, centers[index], "updated_mean")
                    )
                    candidates.append(
                        (float(batch["costs"][best]), name, batch["raw"][best], "best_sample")
                    )
                seed_rows = np.flatnonzero((batch["ids"] == index) & batch["deterministic"])
                for seed in seed_rows:
                    candidates.append(
                        (
                            float(batch["costs"][seed]),
                            name,
                            batch["raw"][seed],
                            batch["seed_labels"][int(seed)],
                        )
                    )
        candidates.sort(key=lambda row: row[0])
        verified_candidates, successful_modes = [], set()
        for _, mode, raw, origin in candidates:
            if mode in successful_modes:
                continue
            if late:
                break
            bounded, verified = validate(raw, "new")
            if verified is None:
                break
            late = p.deadline_s is not None and self.clock() - started > p.deadline_s
            mode_ok = False
            if verified.valid and not late:
                states, _ = self._verified_prediction(observation, bounded, verified)
                mode_ok = bool(mode_predicate(mode, states, bounded, observation, config=cfg))
                if mode_ok:
                    cost = float(
                        trajectory_cost(
                            states,
                            bounded,
                            observation,
                            self.previous_control,
                            cfg.timing.planner_dt_s,
                            cfg.costs,
                            cfg.vehicle,
                        )
                    )
                    verified_candidates.append(
                        (cost, MODES.index(mode), bounded, verified, mode, origin)
                    )
                    successful_modes.add(mode)
                    continue
                diagnostics["mode_predicate_rejections"].append(
                    {
                        "mode": mode,
                        "origin": origin,
                        "common_validation_valid": True,
                        "terminal_y_m": float(states[-1, 1]),
                        "displacement_y_m": float(states[-1, 1] - observation.state[1]),
                        "reason": "initiation_corridor_or_displacement",
                    }
                )
            diagnostics["final_failures"].append(
                {
                    "mode": mode,
                    "origin": origin,
                    "collision": bool(verified.trajectory.collision),
                    "road_departure": bool(verified.trajectory.road_departure),
                    "braking_extension": not verified.braking.valid,
                    "mode_constraint": bool(verified.valid and not mode_ok),
                }
            )
        selected = None
        if verified_candidates:
            best = min(verified_candidates, key=lambda row: (row[0], row[1]))
            selected = best[2], best[3], best[4]
            diagnostics.update(selected_task_cost=best[0], selected_candidate_origin=best[5])
        if selected is None and not late:
            if self.retention_strategy == "recovery_only":
                retained = recovery()
            if retained is not None:
                selected = retained
                diagnostics["retained_selected"] = True
        if p.deadline_s is not None and self.clock() - started > p.deadline_s:
            late = True
        if selected is not None and not late:
            controls, verified, mode = selected
            states, reused = self._verified_prediction(observation, controls, verified)
            command = controls[0].copy()
            status, fallback, stop_verified = PlannerStatus.VALID, False, False
            prediction_dt = cfg.timing.planner_dt_s
            diagnostics.update(
                selected_mode=mode,
                selected="retained_executable"
                if diagnostics["retained_selected"]
                else "mode_candidate",
                terminal_stop_verified=True,
                verified_trajectory_reuses=int(reused),
                reason=None,
                stop_verification_finished_elapsed_s=self.clock() - started,
            )
            if self.retention:
                subdivisions = int(
                    np.ceil(
                        cfg.timing.planner_dt_s
                        / min(cfg.timing.simulator_dt_s, cfg.vehicle.integration_dt_s)
                    )
                )
                identifier = self.execution_history.register(
                    controls,
                    verified,
                    observation,
                    mode,
                    cfg.timing.planner_dt_s,
                    cfg.timing.planner_dt_s / subdivisions,
                )
                if diagnostics["retained_selected"]:
                    pending = self.execution_history.pending[identifier]
                    pending.route = self.execution_history.active.route
                    pending.lane_offset_m = self.execution_history.active.lane_offset_m
                diagnostics["execution_candidate_id"] = identifier
        else:
            command = self.validator.brake_control(observation.state)
            ready = self.clock() - started
            permit_fallback = budget is None or budget.permit_validation("fallback")
            if permit_fallback:
                before = self.clock()
                braking = self.validator.braking_continuation(
                    observation.state, observation.road, observation.obstacles
                )
                if budget is not None:
                    budget.after_validation("fallback", self.clock() - before)
                controls, states = braking.controls, braking.states
                stop_verified = bool(braking.valid and braking.stopped)
                diagnostics["fallback_validation_calls"] = 1
            else:
                controls, states = np.empty((0, 2)), np.empty((0, 7))
                stop_verified = False
                diagnostics.update(
                    fallback_validation_calls=0,
                    bounded_emergency_brake_only=True,
                    prediction_available=False,
                    validation_budget_exhausted=True,
                )
            late |= p.deadline_s is not None and self.clock() - started > p.deadline_s
            status = (
                PlannerStatus.DEADLINE_EXCEEDED
                if late
                else PlannerStatus.VERIFIED_STOP
                if stop_verified
                else PlannerStatus.NO_VALID_CANDIDATE
            )
            fallback = True
            prediction_dt = cfg.timing.planner_dt_s / int(
                np.ceil(
                    cfg.timing.planner_dt_s
                    / min(cfg.timing.simulator_dt_s, cfg.vehicle.integration_dt_s)
                )
            )
            diagnostics.update(
                selected_mode="brake",
                selected="braking_fallback",
                terminal_stop_verified=False,
                reason="deadline"
                if late
                else "validation_budget"
                if not permit_fallback
                else "no_verified_candidate",
                fallback_command_ready_elapsed_s=ready,
                stop_verification_finished_elapsed_s=self.clock() - started
                if permit_fallback
                else None,
            )
        self.mode_nominals = centers.copy()
        self.previous_control = command.copy()
        self.calls += 1
        now = self.clock()
        diagnostics.update(
            command_ready_elapsed_s=ready if fallback else now - started,
            complete_return_elapsed_s=now - started,
        )
        if not fallback:
            diagnostics["fallback_command_ready_elapsed_s"] = None
        if budget is not None:
            values = getattr(budget, "diagnostics", {})
            diagnostics["work_budget"] = values() if callable(values) else values
        output = PlannerOutput(
            command,
            now,
            observation.sim_time_s,
            states,
            controls,
            status,
            now - started,
            fallback,
            bool(stop_verified),
            diagnostics,
            prediction_dt,
        )
        if self.retention:
            self.execution_history.emitted(output, observation)
        return output

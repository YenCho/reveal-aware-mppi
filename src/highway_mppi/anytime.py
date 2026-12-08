"""B1 ordering and bounded streaming search; the v2 planner remains unchanged.

A retained plan is a source of inputs, never an old safety verdict. This planner
first establishes a proof using the *current* observation. Deterministic seeds
occupy ordinary K slots, including seeds sent directly to the common dense
validator. Streaming weights use only executed stochastic members of each mode.
Atomic chunks are admitted conservatively; no Python wall-clock deadline is a
preemptive or hard real-time guarantee.
"""

from collections import Counter
from hashlib import sha256
from math import ceil, hypot
from time import perf_counter

import numpy as np

from highway_mppi.costs import trajectory_cost
from highway_mppi.modes import (
    MODES,
    FourModeMPPI,
    active_modes,
    mode_centers,
    mode_predicate,
    mode_terminal_penalty,
)
from highway_mppi.seeds import deterministic_seed_bank, observed_lane_hazard_time
from highway_mppi.sampling_stats import sample_statistics
from highway_mppi.types import PlannerOutput, PlannerStatus


H2_VALIDATION_ORDERS = ("baseline", "route-progress")
UPDATED_MEAN_RANKINGS = ("coarse-cost", "sample-cost-proxy")
DEFAULT_UPDATED_MEAN_RANKING = "coarse-cost"
H2_ROUTE_PROGRESS_RULE = (
    "when the designated H2 stopped vehicle is observed ahead at up to 0.5 m/s, "
    "promote at most one untried coarse-passing proposal to the front of a nonreserved "
    "coarse-candidate queue per cycle; maximize the final contiguous forward arc length "
    "with the oriented ego footprint inside the intended route's lane width and within "
    "45 degrees of its heading, "
    "with baseline order breaking ties"
)


def balanced_mode_order(ids, excluded=()):
    """Interleave modes in their requested quota proportions, reproducibly.

    Sorting normalized within-mode draw positions keeps every non-exhausted
    mode represented throughout the stream, including a lateral-heavy quota.
    Excluded directly validated seeds are removed before building the order.
    """
    ids = np.asarray(ids)
    excluded = set(int(row) for row in excluded)
    events = []
    for index in range(len(MODES)):
        rows = [int(row) for row in np.flatnonzero(ids == index) if int(row) not in excluded]
        events.extend((position / len(rows), index, row) for position, row in enumerate(rows))
    events.sort()
    return np.asarray([row for _, _, row in events], dtype=int)


def goal_footprint_matches(states, goal, vehicle):
    """One flag per trajectory; exact same yaw-aware rectangle as completion.

    Candidate presence at sampled model states is diagnostic. Common dense
    validation, application guards and the runner's risk-passed completion rule
    remain separate requirements.
    """
    states = np.asarray(states)
    if goal is None:
        return np.zeros(states.shape[:-2], dtype=bool)
    c, s = np.abs(np.cos(states[..., 2])), np.abs(np.sin(states[..., 2]))
    half_x = vehicle.length_m / 2 * c + vehicle.width_m / 2 * s
    half_y = vehicle.length_m / 2 * s + vehicle.width_m / 2 * c
    fits = (
        (states[..., 0] - half_x >= goal.x_min)
        & (states[..., 0] + half_x <= goal.x_max)
        & (states[..., 1] - half_y >= goal.y_min)
        & (states[..., 1] + half_y <= goal.y_max)
    )
    return np.any(fits, axis=-1)


def _route_progress_m(states, observation, vehicle):
    """Forward distance of each rollout's final route-aligned segment."""
    route = observation.route
    points = np.asarray(route.points)
    dx, dy = np.diff(points, axis=0).T
    station = np.r_[0.0, np.hypot(dx, dy).cumsum()]
    x, y, yaw = np.moveaxis(states[..., :3], -1, 0)
    route_y, heading = route.reference_at(x)
    relative_yaw = yaw - heading
    lateral_half_extent = (vehicle.length_m * np.abs(np.sin(relative_yaw))
                           + vehicle.width_m * np.abs(np.cos(relative_yaw))) / 2
    aligned = (
        (x >= points[0, 0]) & (x <= points[-1, 0])
        & (np.abs((y - route_y) * np.cos(heading)) + lateral_half_extent <= observation.road.lane_width / 2)
        & (np.cos(relative_yaw) >= np.sqrt(0.5))
    )
    # Continue through the final aligned states only while actually advancing.
    breaks = np.where(~aligned[:, :-1] | (np.diff(x, axis=1) <= 0), np.arange(1, x.shape[1]), 0)
    start = breaks.max(axis=1)
    first_x = np.maximum(x[np.arange(len(x)), start], observation.state[0])
    start_m, end_m = np.interp([first_x, x[:, -1]], points[:, 0], station)
    return np.where(aligned[:, -1], (end_m - start_m).clip(min=0), 0.0)


def _h2_postpass_slot_eligible(observation, actor, config):
    """Check rear clearance and the current footprint's route-lane alignment."""
    x, y, yaw = observation.state[:3]
    vehicle = config.vehicle
    ego_half_x = (vehicle.length_m * abs(np.cos(yaw)) + vehicle.width_m * abs(np.sin(yaw))) / 2
    actor_half_x = (actor.length * abs(np.cos(actor.yaw)) + actor.width * abs(np.sin(actor.yaw))) / 2
    if x - ego_half_x - actor.x - actor_half_x <= config.validation.collision_margin_m:
        return False
    route_y, route_yaw = observation.route.reference_at(x)
    relative_yaw = yaw - route_yaw
    half_y = (vehicle.length_m * abs(np.sin(relative_yaw))
              + vehicle.width_m * abs(np.cos(relative_yaw))) / 2
    lateral_offset = abs((y - route_y) * np.cos(route_yaw))
    return bool(lateral_offset + half_y > observation.road.lane_width / 2)


class AnytimeFourModeMPPI(FourModeMPPI):
    """Fresh recovery, optional seed-first return, and balanced bounded chunks.

    ``seed_first`` and ``fixed128`` return the first fresh proof on a hazard tick.
    ``chunked`` keeps that proof as incumbent while admitted chunks search for a
    cheaper command. ``fixed128`` caps total distinct proposal slots at 128.
    None of these choices changes the model, seed formula, margins, or costs.
    """

    def __init__(
        self,
        config,
        *,
        clock=perf_counter,
        strategy="seed_first",
        chunk_size=32,
        strong_brake_seeds=False,
        work_budget=None,
        max_final_validations=4,
        reserved_stop_validations=0,
        executed_rollout_limit=None,
        admission_mode="wall_clock",
        host_stage_clock="actual",
        inclusive_deadline=False,
        updated_mean_ranking=DEFAULT_UPDATED_MEAN_RANKING,
    ):
        if strategy not in ("seed_first", "chunked", "fixed128"):
            raise ValueError("unknown anytime strategy")
        if chunk_size not in (32, 64):
            raise ValueError("chunk_size must be 32 or 64")
        if admission_mode not in ("wall_clock", "fixed_rollouts"):
            raise ValueError("unknown work admission mode")
        if host_stage_clock not in ("actual", "planner"):
            raise ValueError("unknown host stage clock")
        if updated_mean_ranking not in UPDATED_MEAN_RANKINGS:
            raise ValueError("unknown updated mean ranking")
        if (
            not isinstance(reserved_stop_validations, int)
            or isinstance(reserved_stop_validations, bool)
            or reserved_stop_validations < 0
            or (max_final_validations is None and reserved_stop_validations)
            or (
                max_final_validations is not None
                and reserved_stop_validations > max_final_validations
            )
        ):
            raise ValueError("invalid reserved stop validation limit")
        if executed_rollout_limit is not None and (
            not isinstance(executed_rollout_limit, int) or executed_rollout_limit < 1
        ):
            raise ValueError("executed_rollout_limit must be a positive integer")
        if admission_mode == "fixed_rollouts" and executed_rollout_limit is None:
            raise ValueError("fixed_rollouts requires an executed_rollout_limit")
        super().__init__(
            config,
            clock=clock,
            retention=True,
            retention_strategy="recovery_first",
            seed_strategy="dynamic",
            work_budget=work_budget,
            max_final_validations=max_final_validations,
        )
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.strong_brake_seeds = bool(strong_brake_seeds)
        self.executed_rollout_limit = executed_rollout_limit
        self.admission_mode = admission_mode
        self.reserved_stop_validations = reserved_stop_validations
        self.host_stage_clock = host_stage_clock
        self.inclusive_deadline = bool(inclusive_deadline)
        self.updated_mean_ranking = updated_mean_ranking
        self.uses_learned_proposal = False
        self.candidate_rank_diagnostics = False
        self.h2_validation_order = "baseline"
        self.h2_reserve_sampled_slots = False
        self.h2_postpass_sampled_slot = False
        self.h2_route_blocker_id = None
        self._proposal_calls = 0
        self._proposal_host_s = 0.0
        self._cycle = None
        # Single-worker C++ costs are learned conservatively from completed
        # chunks. This is a cost estimate, not a promised upper bound.
        self._row_cost_estimate_s = 0.00010
        self._chunk_overhead_estimate_s = 0.0004
        self._mean_scoring_estimate_s = 0.0008
        self._validation_estimate_s = 0.002
        # The 7,474 standalone stops in the Model 3 integrated development
        # run had p99 4.54 ms and a maximum of 7.17 ms on the reference host.
        self._fallback_time_floor_s = 0.008
        self._fallback_estimate_s = self._fallback_time_floor_s
        self._last_obstacle_motion = {}

    def _host_clock(self):
        """Use the runner's monotonic clock for every v1 timing boundary."""
        return self.clock() if self.host_stage_clock == "planner" else perf_counter()

    def starting_centers(self, observation):
        """Pure causal online search centers before any proposal draw or work."""
        centers = mode_centers(observation, self.config)
        if self.mode_nominals is not None:
            centers[:, :-1] = self.mode_nominals[:, 1:]
            centers[:, -1] = 0
        return centers

    def notify_applied(self, command, start_time_s, duration_s, **kwargs):
        credited = super().notify_applied(command, start_time_s, duration_s, **kwargs)
        report_input = getattr(self.validator, "notify_applied", None)
        if report_input is not None:
            applied = kwargs.get("actual_control")
            report_input(command if applied is None else applied, start_time_s, duration_s)
        output = kwargs.get("output")
        if (
            output is not None
            and (output.diagnostics.get("selected_learned_proposal", False)
                 or output.diagnostics.get("retained_has_learned_ancestry", False))
            and output.diagnostics.get("execution_candidate_id")
            == getattr(self.execution_history.active, "candidate_id", None)
            and credited > 0
        ):
            sequence = self.execution_history.active
            start = sequence.consumed_s - credited
            learned_time = min(credited, sequence.learned_input_end_s - start)
            if learned_time > 1e-9:
                retained = output.diagnostics["retained_has_learned_ancestry"]
                stage = "retained" if retained else output.diagnostics["selected_candidate_source"]
                output.diagnostics["l2_contribution"][stage]["applied"] = 1
                if not retained:
                    output.diagnostics["learned_proposal_actually_applied"] = True
                    output.diagnostics["learned_applied_duration_s"] += learned_time
        return credited

    def notify_unobserved_input(self, start_time_s, duration_s):
        """Drop the executable suffix and bound the unobserved braking-delay input."""
        history = self.execution_history
        history.active = None
        history.explicit_feedback = True
        history.events.append({"event": "unobserved_applied_input", "time_s": start_time_s,
                               "duration_s": duration_s})
        response_bound = np.array([self.config.vehicle.ax_max_m_s2, 0.])
        report_input = getattr(self.validator, "notify_applied", None)
        if report_input is not None:
            report_input(response_bound, start_time_s, duration_s)
        return response_bound

    def _sample_source(self, batch, local):
        if batch["deterministic"][local]:
            return "deterministic_seed"
        if batch["broad_exploration"][local]:
            return "broad_exploration"
        return "learned_proposal" if self.uses_learned_proposal else "b1_proposal"

    def _coarse_rank_by_source(self, batches):
        """Report the best valid cost rank per source within each mode."""
        if not batches:
            return {}
        names = ("deterministic_seed", "broad_exploration",
                 "learned_proposal" if self.uses_learned_proposal else "b1_proposal")
        ids = np.concatenate([batch["ids"][batch["valid"]] for batch in batches])
        costs = np.concatenate([batch["costs"][batch["valid"]] for batch in batches])
        deterministic = np.concatenate([batch["deterministic"][batch["valid"]] for batch in batches])
        broad = np.concatenate([batch["broad_exploration"][batch["valid"]] for batch in batches])
        sources = np.where(deterministic, 0, np.where(broad, 1, 2))
        result = {}
        for index, mode in enumerate(MODES):
            in_mode = ids == index
            result[mode] = {}
            for source, name in enumerate(names):
                source_costs = costs[in_mode & (sources == source)]
                if len(source_costs):
                    best = source_costs.min()
                    result[mode][name] = {
                        "coarse_passed": len(source_costs),
                        "best_cost": float(best),
                        "best_cost_rank": 1 + int(np.count_nonzero(in_mode & (costs < best))),
                        "best_cost_ties": int(np.count_nonzero(in_mode & (costs == best))),
                    }
        return result

    def begin_cycle(self, *, started_at_s, deadline_at_s):
        """Share the observation-to-application clock with the runner/guard."""
        if not np.isfinite(started_at_s) or (
            deadline_at_s is not None
            and (not np.isfinite(deadline_at_s) or deadline_at_s < started_at_s)
        ):
            raise ValueError("invalid observation-cycle host times")
        self._cycle = (float(started_at_s), deadline_at_s)

    def direct_candidate_seeds(self, observation, centers, *, hazard, incumbent_available):
        """Proposal extension point; the reference ordering is unchanged.

        Subclasses can supply proposals to the same counted dense admission
        path. This hook does not grant a validity verdict or extra proof slots.
        """
        from highway_mppi.seeds import causal_candidate_seeds

        candidates = causal_candidate_seeds(
            observation, self.config, centers, strong=self.strong_brake_seeds
        )
        route_seed = []
        if not hazard:
            keep, labels = deterministic_seed_bank(
                observation, self.config, "keep", centers[0], max_count=2
            )
            if labels:
                route_seed = [{"mode": "keep", "controls": keep[0], "label": labels[0]}]
        return (candidates[:2] if hazard and not incumbent_available else []) or route_seed

    def candidate_wins(self, candidate, incumbent, cost, incumbent_cost):
        """Reference preference; subclasses may retain a freshly verified maneuver."""
        return (incumbent is None
                or (incumbent[4] is not None and candidate[4] is None)
                or ((incumbent[4] is None) == (candidate[4] is None) and cost < incumbent_cost))

    def schedule_direct_proofs(self, proposals, validations_used):
        return proposals

    def verify_fallback_stop(self, observation, *, deadline_at_s):
        """Return the reserved stop proof and whether its schedule should be retained."""
        return self.validator.braking_continuation(
            observation.state, observation.road, observation.obstacles
        ), False

    def fallback_time_reserve_s(self, observation):
        """Estimated time to retain while an independent stop proof is needed."""
        return self._fallback_estimate_s if self.reserved_stop_validations else 0.0

    def candidate_validation_estimate_s(self):
        return max(self._validation_estimate_s, getattr(self.work_budget, "estimate", 0.0))

    def stream_order(self, stream, excluded):
        return balanced_mode_order(stream["ids"], excluded)

    def candidate_mode_predicate(self, mode, states, controls, observation):
        """Use the same observed maneuver predicate as the offline teacher."""
        return mode_predicate(mode, states, controls, observation, config=self.config)

    def approve_verified_candidate(self, origin, observation, verified):
        """Allow a development proposal to require an additional geometric check."""
        return True

    def mode_sample_counts(self, observation, samples):
        """Requested mode quotas; subclasses may adapt them before sampling."""
        p = self.config.planner
        active = np.flatnonzero(active_modes(observation, self.config))
        quota = np.array([1, 1, 1, 1] if p.quota_profile == "uniform" else [1, 1, 3, 3])
        initial = samples * quota // quota.sum()
        initial[: samples - initial.sum()] += 1
        counts = np.zeros(4, dtype=int)
        counts[active] = initial[active]
        remainder = samples - counts.sum()
        counts[active] += remainder // len(active)
        counts[active[: remainder % len(active)]] += 1
        return counts

    def on_plan_validated(self, observation, controls, verified):
        """Observe a fresh proof after the candidate's maneuver also passes."""

    def retained_candidate_controls(self, observation, sequence):
        """Reference executable suffix; adapters may propose a fixed horizon."""
        return sequence.remaining(self.config.timing.planner_dt_s)

    def prepare_stream(self, observation, centers, samples):
        """Generate a reproducible v2 distribution, without executing a rollout.

        All random draws are made in the old contiguous per-mode row order;
        execution uses ``balanced_mode_order``. Early stopping therefore takes a
        deterministic balanced prefix. Unevaluated rows have zero weight.
        """
        cfg, p = self.config, self.config.planner
        active = np.flatnonzero(active_modes(observation, cfg))
        counts = self.mode_sample_counts(observation, samples)
        ids = np.repeat(np.arange(4), counts)
        z = self.rng.standard_normal((samples, cfg.timing.horizon_steps, 2))
        rho = p.noise_correlation
        for index in range(1, cfg.timing.horizon_steps):
            z[:, index] = rho * z[:, index - 1] + np.sqrt(1 - rho**2) * z[:, index]
        inference_started = self._host_clock()
        means, sigma = self.proposal_parameters(observation, centers)
        self._proposal_host_s += self._host_clock() - inference_started
        self._proposal_calls += 1
        broad_sigma = np.broadcast_to([p.broad_ax_m_s2, p.broad_steering_rate_rad_s], sigma.shape)
        explore = self.rng.random(samples) < p.exploration_fraction
        raw = np.where(explore[:, None, None], 0.0, means[ids]) + z * np.where(
            explore[:, None, None], broad_sigma[ids], sigma[ids]
        )
        starts = np.r_[0, np.cumsum(counts)[:-1]]
        deterministic = np.zeros(samples, dtype=bool)
        labels = {}
        for index in active:
            seeds, names = deterministic_seed_bank(
                observation,
                cfg,
                MODES[index],
                centers[index],
                max_count=min(int(counts[index]), 2),
            )
            for offset, (seed, label) in enumerate(zip(seeds, names, strict=True)):
                row = int(starts[index] + offset)
                raw[row] = seed
                deterministic[row] = True
                labels[row] = label
        return {
            "raw": raw,
            "controls": self.bounded_sequence(raw),
            "ids": ids,
            "counts": counts,
            "starts": starts,
            "deterministic": deterministic,
            "broad_exploration": explore,
            "seed_labels": labels,
            "means": means,
            "sigma": sigma,
            "broad_sigma": broad_sigma,
        }

    def evaluate_stream_rows(self, observation, centers, stream, rows):
        """Execute exactly these rows and compute their original importance terms."""
        cfg, p = self.config, self.config.planner
        rows = np.asarray(rows, dtype=int)
        raw, controls, ids = (
            stream["raw"][rows],
            stream["controls"][rows],
            stream["ids"][rows],
        )
        rollout_started = self._host_clock()
        states = self.model.rollout(observation.state, controls, cfg.timing.planner_dt_s)
        validation_started = self._host_clock()
        check = self.validator.trajectory(states, controls, observation.road, observation.obstacles)
        cost_started = self._host_clock()
        costs = trajectory_cost(
            states,
            controls,
            observation,
            self.previous_control,
            cfg.timing.planner_dt_s,
            cfg.costs,
            cfg.vehicle,
        )
        weighting_started = self._host_clock()
        prior_sigma = np.broadcast_to([p.prior_ax_m_s2, p.prior_steering_rate_rad_s], raw.shape)
        log_prior = self._log_density(raw, mode_centers(observation, cfg)[ids], prior_sigma)
        log_proposal = np.logaddexp(
            np.log(1 - p.exploration_fraction)
            + self._log_density(raw, stream["means"][ids], stream["sigma"][ids]),
            np.log(p.exploration_fraction)
            + self._log_density(raw, np.zeros_like(raw), stream["broad_sigma"][ids]),
        )
        mode_checks_started = self._host_clock()
        mode_costs, mode_valid = costs.copy(), np.ones(len(rows), dtype=bool)
        for index, mode in enumerate(MODES):
            members = ids == index
            if members.any():
                mode_costs[members] += mode_terminal_penalty(
                    mode, states[members], observation, cfg
                )
                mode_valid[members] = self.candidate_mode_predicate(
                    mode, states[members], controls[members], observation
                )
        log_weights = -mode_costs / p.temperature + log_prior - log_proposal
        valid = np.asarray(check.valid) & mode_valid & np.isfinite(log_weights)
        return {
            "sample_stage_s": {
                "rollout": validation_started - rollout_started,
                "coarse_validation": cost_started - validation_started,
                "task_cost": weighting_started - cost_started,
                "proposal_density": mode_checks_started - weighting_started,
                "mode_cost_checks_and_log_weights": self._host_clock() - mode_checks_started,
            },
            "rows": rows,
            "raw": raw,
            "controls": controls,
            "states": states,
            "costs": costs,
            "ids": ids,
            "log_weights": log_weights,
            "log_prior": log_prior,
            "log_proposal": log_proposal,
            "valid": valid,
            "mode_valid": mode_valid,
            "collision": np.asarray(check.collision),
            "road_departure": np.asarray(check.road_departure),
            "finite": np.asarray(check.finite),
            "actuator_ok": np.asarray(check.actuator_ok),
            "deterministic": stream["deterministic"][rows],
            "broad_exploration": stream["broad_exploration"][rows],
            "goal_footprint_match": goal_footprint_matches(
                states, observation.goal_region, cfg.vehicle
            ),
        }

    def update_from_executed(self, centers, batches):
        """Normalize likelihood-corrected weights within each executed mode only."""
        updated = centers.copy()
        if not batches:
            return updated
        raw = np.concatenate([batch["raw"] for batch in batches])
        ids = np.concatenate([batch["ids"] for batch in batches])
        valid = np.concatenate([batch["valid"] for batch in batches])
        deterministic = np.concatenate([batch["deterministic"] for batch in batches])
        log_weights = np.concatenate([batch["log_weights"] for batch in batches])
        for index in range(len(MODES)):
            eligible = (ids == index) & valid & ~deterministic
            if eligible.any():
                weights = np.exp(log_weights[eligible] - np.max(log_weights[eligible]))
                weights /= weights.sum()
                updated[index] = (1 - self.config.planner.update_rate) * centers[
                    index
                ] + self.config.planner.update_rate * np.einsum("k,ktd->td", weights, raw[eligible])
        return updated

    def _score_updated_means(self, observation, modes, controls):
        """Evaluate the average inputs as independent coarse candidates."""
        cfg = self.config
        dt = cfg.timing.planner_dt_s
        states = self.model.rollout(observation.state, controls, dt)
        check = self.validator.trajectory(states, controls, observation.road, observation.obstacles)
        costs = trajectory_cost(
            states, controls, observation, self.previous_control, dt, cfg.costs, cfg.vehicle
        )
        valid = np.asarray(check.valid) & np.isfinite(costs)
        for index, mode in enumerate(modes):
            if valid[index]:
                valid[index] = self.candidate_mode_predicate(
                    mode, states[index], controls[index], observation
                )
        return states, costs, valid

    def plan(self, observation):
        host_plan_started = self._host_clock()
        self._proposal_calls = 0
        self._proposal_host_s = 0.0
        host_stage = {
            "proposal_inference_s": 0.0,
            "proposal_preparation_excluding_inference_s": 0.0,
            "chunk_execution_s": 0.0,
            "updated_mean_coarse_s": 0.0,
            "dense_validation_s": 0.0,
            "fallback_s": 0.0,
        }
        sample_stage_s = dict.fromkeys(
            ("rollout", "coarse_validation", "task_cost", "proposal_density",
             "mode_cost_checks_and_log_weights", "weighted_update"), 0.0
        )
        planner_started = self.clock()
        started, explicit_deadline = (
            self._cycle if self._cycle is not None else (planner_started, None)
        )
        self._cycle = None
        cfg, p, budget = self.config, self.config.planner, self.work_budget
        if not np.isfinite(observation.state).all():
            return super().plan(observation)
        deadline = explicit_deadline
        if deadline is None:
            seconds = budget.seconds if budget is not None else p.deadline_s
            deadline = None if seconds is None else started + seconds
        if self.admission_mode == "fixed_rollouts":
            # An explicitly separate count-budget experiment. Runner delivery,
            # application guards and original virtual deadlines stay active;
            # actual host return+guard costs are still measured by the runner.
            deadline, budget = None, None
        guard_reserve = getattr(budget, "guard_reserve_s", 0.005)
        emission_reserve = getattr(budget, "emission_reserve_s", 0.001)
        fallback_time_reserve = self.fallback_time_reserve_s(observation) if deadline is not None else 0.0
        fallback_duration = 0.0
        if budget is not None:
            budget.begin(started, self.clock)
        events = self.execution_history.before_plan(observation)
        centers = self.starting_centers(observation)
        self.last_starting_centers = centers.copy()
        self.last_previous_control = self.previous_control.copy()
        requested = p.samples * p.iterations
        per_iteration = min(p.samples, 128) if self.strategy == "fixed128" else p.samples
        execution_limit = min(
            per_iteration * p.iterations,
            self.executed_rollout_limit or per_iteration * p.iterations,
        )
        diagnostics = {
            "planner_variant": "B1_anytime",
            "anytime_strategy": self.strategy,
            "chunk_size": self.chunk_size if self.strategy == "chunked" else None,
            "strong_brake_seeds": self.strong_brake_seeds,
            "rollout_budget": requested,
            "effective_rollout_budget": per_iteration * p.iterations,
            "executed_rollout_limit": execution_limit,
            "admission_mode": self.admission_mode,
            "updated_mean_ranking": self.updated_mean_ranking,
            "updated_mean_coarse_rollouts_executed": 0,
            "updated_mean_coarse_rollouts_passed": 0,
            "shared_online_planner": "anytime_v5",
            "online_mode_centers": centers.tolist(),
            "previous_control_before_plan": self.previous_control.tolist(),
            "importance_prior_reference": "canonical_current_application_state_mode_centers",
            "host_stage_timing": host_stage,
            "sample_stage_s": sample_stage_s,
            "host_timing_clock": (
                "shared_planner_monotonic_clock"
                if self.host_stage_clock == "planner"
                else "actual_perf_counter_independent_of_admission_clock"
            ),
            "rollouts_executed": 0,
            "stochastic_rollouts_executed": 0,
            "proposal_stochastic_rollouts_executed": 0,
            "broad_exploration_rollouts_executed": 0,
            "learned_stochastic_rollouts_executed": 0,
            "learned_proposal_actually_applied": False,
            "learned_applied_duration_s": 0.0,
            "selected_learned_proposal": False,
            "retained_has_learned_ancestry": False,
            "selected_candidate_source": "common_fallback",
            "candidate_validation_order": [],
            "candidate_proofs": [],
            "goal_fit_telemetry_scope": (
                "sampled_candidate_states;dense_verified_requires_common_and_mode;"
                "completion_still_requires_actual_risk_passed"
            ),
            "coarse_goal_fit_candidates": 0,
            "coarse_goal_fit_rollouts": 0,
            "dense_verified_goal_fit_candidates": 0,
            "selected_goal_fit": False,
            "deterministic_coarse_rollouts_executed": 0,
            "direct_dense_seed_count": 0,
            "distinct_proposal_slots_executed": 0,
            "final_validation_calls": 0,
            "final_validation_cache_hits": 0,
            "braking_validation_calls": 0,
            "fallback_validation_calls": 0,
            "maximum_final_validations": self.max_final_validations,
            "reserved_stop_validations": self.reserved_stop_validations,
            "stop_validation_attempted": False,
            "stop_validation_outcome": "not_needed",
            "stop_validation_not_attempted_reason": None,
            "final_failures": [],
            "mode_predicate_rejections": [],
            "modes": {},
            "deterministic_seeds": [],
            "backend": self.backend_name,
            "device": "cpu",
            "cpu_kernel": self.model.kernel_name,
            "cpu_kernel_requested": self.model.cpu_kernel_selection.requested,
            "cpu_kernel_fallback_reason": self.model.cpu_kernel_selection.fallback_reason,
            "cpu_kernel_build": self.model.cpu_kernel_metadata,
            "failure_is_physical_infeasibility": False,
            "retention_enabled": True,
            "retention_strategy": "recovery_first",
            "seed_strategy": "dynamic_strong" if self.strong_brake_seeds else "dynamic",
            "execution_feedback": "explicit"
            if self.execution_history.explicit_feedback
            else "assumed_synchronous_hold",
            "execution_events": events,
            "retained_available": self.execution_history.active is not None,
            "retained_revalidation_attempts": 0,
            "retained_revalidation_successes": 0,
            "retained_revalidation_failures": 0,
            "retained_selected": False,
            "retained_actually_applied": False,
            "executable_actually_applied": False,
            "validation_budget_exhausted": False,
            "timing_origin": "observation_acquired_host_clock",
            "observation_acquired_at_s": started,
            "planner_started_at_s": planner_started,
            "deadline_at_s": deadline,
            "deadline_comparison": "greater_than" if self.inclusive_deadline else "at_or_after",
            "guard_reserve_s": guard_reserve,
            "emission_reserve_s": emission_reserve,
            "first_candidate_considered_elapsed_s": None,
            "first_coarse_valid_candidate_elapsed_s": None,
            "first_valid_candidate_elapsed_s": None,
            "first_dense_braking_proof_elapsed_s": None,
            "first_dense_brake_proof_elapsed_s": None,
            "first_mode_proof_elapsed_s": None,
            "first_dense_proof_actual_host_s": None,
            "first_mode_proof_actual_host_s": None,
            "proof_before_stochastic_batch": False,
            "proof_lost_to_optional_work": False,
            "work_admission": [],
            "chunks": [],
            "sample_weight_rule": "per_mode_executed_valid_stochastic_only_likelihood_corrected",
        }
        cache, incumbent, incumbent_cost = {}, None, float("inf")
        contribution = {
            "learned_proposal": dict.fromkeys(("generated", "coarse_evaluated", "coarse_passed",
                                                "dense_assigned", "dense_cached", "dense_passed",
                                                "selected", "applied"), 0),
            "learned_weighted_mean": dict.fromkeys(("generated", "coarse_evaluated", "coarse_passed",
                                                   "dense_assigned", "dense_cached", "dense_passed",
                                                   "selected", "applied"), 0),
            "retained": dict.fromkeys(("selected", "applied"), 0),
        } if self.uses_learned_proposal else {}
        if contribution:
            diagnostics["l2_contribution"] = contribution
        if self.candidate_rank_diagnostics:
            diagnostics["candidate_rank_diagnostics"] = []
        if fallback_time_reserve:
            diagnostics["fallback_time_reserve_s"] = fallback_time_reserve
        route_order = None
        postpass_slot_eligible = False
        stopped_blocker_ahead = False
        blocker_previously_observed = self.h2_route_blocker_id in self._last_obstacle_motion
        if ((self.h2_validation_order == "route-progress" or self.h2_reserve_sampled_slots)
                and observation.route is not None and self.h2_route_blocker_id is not None):
            stopped_blocker_ahead = any(
                actor.actor_id == self.h2_route_blocker_id
                and actor.x > observation.state[0]
                and hypot(actor.vx, actor.vy) <= .5
                for actor in observation.obstacles
            )
        if self.h2_validation_order == "route-progress":
            outcome = "no_observed_route_blocker"
            if observation.route is None:
                outcome = "intended_route_unavailable"
            elif stopped_blocker_ahead:
                outcome = "no_coarse_candidate_queue"
            elif (self.h2_reserve_sampled_slots and self.h2_postpass_sampled_slot
                  and self.h2_route_blocker_id is not None):
                postpass_slot_eligible = any(
                    actor.actor_id == self.h2_route_blocker_id
                    and hypot(actor.vx, actor.vy) <= .5
                    and _h2_postpass_slot_eligible(observation, actor, cfg)
                    for actor in observation.obstacles
                )
            order_diagnostics = {"outcome": outcome, "promoted": None}
            diagnostics["h2_route_progress_order"] = order_diagnostics
            if outcome == "no_coarse_candidate_queue":
                route_order = order_diagnostics
        evaluated, direct_proposals, attempted_candidates = [], [], set()
        modes_summary = {mode: Counter() for mode in MODES}
        initial_braking_calls = self.validator.profiling.get("braking_calls", 0)
        response_counts = ("braking_response_checks", "braking_response_rejections")
        initial_response = {key: self.validator.profiling.get(key, 0) for key in response_counts}

        def elapsed():
            return self.clock() - started

        def remaining():
            return float("inf") if deadline is None else deadline - self.clock()

        def missed_deadline():
            if deadline is None:
                return False
            return self.clock() > deadline if self.inclusive_deadline else self.clock() >= deadline

        def host_snapshot():
            return {**host_stage, "plan_elapsed_s": self._host_clock() - host_plan_started}

        def first(key, value=None):
            if diagnostics[key] is None:
                diagnostics[key] = elapsed() if value is None else value

        def admit_validation(kind):
            denial_reason = None
            if self.max_final_validations is not None and (
                diagnostics["final_validation_calls"] + diagnostics["fallback_validation_calls"]
                >= self.max_final_validations
            ):
                denial_reason = "validation_work_limit"
            elif (
                kind != "fallback"
                and self.max_final_validations is not None
                and diagnostics["final_validation_calls"]
                >= self.max_final_validations - self.reserved_stop_validations
            ):
                denial_reason = "reserved_stop_validation_slot"
            if kind == "fallback" and fallback_time_reserve:
                estimate = fallback_time_reserve
            else:
                estimate = self.candidate_validation_estimate_s()
            stop_reserve = fallback_time_reserve if incumbent is None and kind != "fallback" else 0.0
            if denial_reason is None and remaining() < (
                guard_reserve + emission_reserve + estimate + stop_reserve
            ):
                denial_reason = "time_reserve"
            allowed = denial_reason is None
            if allowed and budget is not None:
                allowed = budget.permit_validation(kind, estimated_work_s=estimate + stop_reserve)
                if not allowed:
                    denial_reason = budget.last_validation_denial
            if not allowed:
                diagnostics["validation_budget_exhausted"] = True
            diagnostics["work_admission"].append(
                {
                    "kind": kind,
                    "permitted": bool(allowed),
                    "denial_reason": denial_reason,
                    "remaining_s": None if deadline is None else remaining(),
                    "estimated_work_s": estimate,
                    "stop_reserve_s": stop_reserve,
                    "guard_reserve_s": guard_reserve,
                    "output_reserve_s": emission_reserve,
                }
            )
            return allowed

        def validate(raw, kind):
            controls = self.bounded_sequence(raw)
            key = (controls.shape, controls.tobytes())
            if key in cache:
                diagnostics["final_validation_cache_hits"] += 1
                return controls, cache[key]
            if not admit_validation(kind):
                return controls, None
            first("first_candidate_considered_elapsed_s")
            before = self.clock()
            host_before = self._host_clock()
            verified = self.validator.validate_plan(
                observation.state, controls, observation.road, observation.obstacles
            )
            host_stage["dense_validation_s"] += self._host_clock() - host_before
            duration = self.clock() - before
            self._validation_estimate_s = max(
                0.0002, self._validation_estimate_s * 0.8, duration * 1.35
            )
            if budget is not None:
                budget.after_validation(kind, duration)
            diagnostics["final_validation_calls"] += 1
            cache[key] = verified
            if verified.valid:
                first("first_dense_braking_proof_elapsed_s")
                first("first_dense_brake_proof_elapsed_s")
                if diagnostics["first_dense_proof_actual_host_s"] is None:
                    diagnostics["first_dense_proof_actual_host_s"] = (
                        self._host_clock() - host_plan_started
                    )
            return controls, verified

        def candidate_order(candidates, coarse_states, stage):
            order = range(len(candidates))
            if route_order is None or route_order["promoted"] is not None:
                return order
            if (self.max_final_validations is not None
                and diagnostics["final_validation_calls"]
                >= self.max_final_validations - self.reserved_stop_validations):
                route_order["outcome"] = "no_nonreserved_slot"
                return order
            evidence = [(index, states) for index, states in enumerate(coarse_states) if states is not None]
            progress = _route_progress_m(np.asarray([states for _, states in evidence]), observation,
                                         cfg.vehicle) if evidence else []
            for scored in np.argsort(-np.asarray(progress), kind="stable"):
                if progress[scored] <= 1e-9:
                    break
                index = evidence[scored][0]
                _, mode, raw, origin, source = candidates[index]
                bounded = self.bounded_sequence(raw)
                controls_bytes = bounded.tobytes()
                if ((mode, bounded.shape, controls_bytes) in attempted_candidates
                    or (bounded.shape, controls_bytes) in cache):
                    continue
                if index == 0:
                    route_order["outcome"] = "eligible_candidate_already_first"
                    return order
                route_order.update(outcome="promoted", promoted={
                    "stage": stage, "baseline_queue_rank": index + 1, "queue_rank": 1,
                    "mode": mode, "origin": origin, "source": source, "route_progress_m": float(progress[scored]),
                    "controls_sha256": sha256(controls_bytes).hexdigest(),
                })
                return [index, *(other for other in order if other != index)]
            route_order["outcome"] = "no_untried_coarse_candidate_with_route_progress"
            return order

        def score_updated_means(mean_candidates):
            if not mean_candidates:
                return ()
            estimate = max(
                self._mean_scoring_estimate_s,
                self._chunk_overhead_estimate_s + len(mean_candidates) * self._row_cost_estimate_s,
            )
            validation_reserve = self.candidate_validation_estimate_s()
            stop_reserve = fallback_time_reserve if incumbent is None else 0.0
            denial_reason = None
            if diagnostics["validation_budget_exhausted"] or (
                self.max_final_validations is not None
                and diagnostics["final_validation_calls"]
                >= self.max_final_validations - self.reserved_stop_validations
            ):
                denial_reason = "no_candidate_validation_slot"
            elif remaining() < estimate + validation_reserve + stop_reserve + guard_reserve + emission_reserve:
                denial_reason = "time_reserve"
            diagnostics["work_admission"].append({
                "kind": "updated_mean_coarse_scoring", "rows": len(mean_candidates),
                "permitted": denial_reason is None, "denial_reason": denial_reason,
                "remaining_s": None if deadline is None else remaining(),
                "estimated_work_s": estimate, "validation_reserve_s": validation_reserve + stop_reserve,
                "stop_reserve_s": stop_reserve,
                "guard_reserve_s": guard_reserve, "output_reserve_s": emission_reserve,
                "incumbent_available": incumbent is not None,
                "host_cumulative_before_admission": host_snapshot(),
            })
            if denial_reason is not None:
                return ()
            modes, controls, sources = zip(*mean_candidates, strict=True)
            before, host_before = self.clock(), self._host_clock()
            states, costs, valid = self._score_updated_means(observation, modes, np.asarray(controls))
            host_stage["updated_mean_coarse_s"] += self._host_clock() - host_before
            duration = self.clock() - before
            self._mean_scoring_estimate_s = max(
                0.0002, self._mean_scoring_estimate_s * 0.8, duration * 1.35
            )
            if budget is not None:
                budget.after_rollout(duration)
                budget.rollout_work_started += 1
            diagnostics["updated_mean_coarse_rollouts_executed"] += len(mean_candidates)
            diagnostics["updated_mean_coarse_rollouts_passed"] += int(valid.sum())
            if contribution:
                stage = contribution["learned_weighted_mean"]
                learned = np.asarray(sources) == "learned_weighted_mean"
                stage["coarse_evaluated"] += int(learned.sum())
                stage["coarse_passed"] += int((learned & valid).sum())
            return [
                ((float(costs[row]), modes[row], controls[row], "updated_mean", sources[row]), states[row])
                for row in np.flatnonzero(valid)
            ]

        def consider(
            raw, mode, origin, *, retained_sequence=None, kind="new", proposal_source=None,
            rank_row=None,
        ):
            nonlocal incumbent, incumbent_cost
            bounded = self.bounded_sequence(raw)
            key = (mode, bounded.shape, bounded.tobytes())
            if key in attempted_candidates:
                if rank_row is not None:
                    rank_row.update(outcome="duplicate_mode_and_controls")
                return None
            attempted_candidates.add(key)
            if proposal_source is None:
                proposal_source = (
                    "retained_executable" if retained_sequence is not None else "deterministic_seed"
                )
            candidate_record = {
                "mode": mode,
                "origin": origin,
                "source": proposal_source,
                "controls_sha256": sha256(bounded.tobytes()).hexdigest(),
                "validation_started": False,
                "accepted": False,
            }
            diagnostics["candidate_validation_order"].append(candidate_record)
            if rank_row is not None:
                rank_row["validation_order"] = len(diagnostics["candidate_validation_order"])
            calls_before = diagnostics["final_validation_calls"]
            controls, verified = validate(bounded, kind)
            candidate_record["validation_started"] = (
                diagnostics["final_validation_calls"] > calls_before
            )
            candidate_record["host_elapsed_s"] = self._host_clock() - host_plan_started
            if verified is None:
                candidate_record["rejection_reason"] = "validation_not_admitted"
                if rank_row is not None:
                    rank_row.update(outcome="validation_not_admitted",
                                    denial_reason=diagnostics["work_admission"][-1]["denial_reason"])
                return None
            mode_ok = False
            states = None
            if verified.valid:
                states, _ = self._verified_prediction(observation, controls, verified)
                mode_ok = (
                    self._continuation_predicate(retained_sequence, states, observation, controls)
                    if retained_sequence is not None
                    else bool(self.candidate_mode_predicate(mode, states, controls, observation))
                ) and self.approve_verified_candidate(origin, observation, verified)
            accepted = bool(verified.valid and mode_ok)
            if rank_row is not None:
                rank_row.update(
                    outcome="dense_started" if candidate_record["validation_started"] else "dense_cached",
                    accepted=accepted,
                )
            if proposal_source in contribution:
                stage = contribution[proposal_source]
                stage["dense_assigned"] += 1
                stage["dense_cached"] += int(not candidate_record["validation_started"])
                stage["dense_passed"] += int(accepted)
            candidate_record.update(
                common_validation_valid=bool(verified.valid),
                braking_valid=bool(verified.braking.valid),
                dense_trajectory_valid=bool(verified.trajectory.valid),
                mode_valid=bool(mode_ok),
                accepted=accepted,
                host_elapsed_s=self._host_clock() - host_plan_started,
            )
            goal_fit = bool(
                accepted and goal_footprint_matches(states, observation.goal_region, cfg.vehicle)
            )
            diagnostics["dense_verified_goal_fit_candidates"] += int(goal_fit)
            row = {
                "mode": mode,
                "origin": origin,
                "source": proposal_source,
                "kind": kind,
                "controls_sha256": sha256(controls.tobytes()).hexdigest(),
                "common_validation_valid": bool(verified.valid),
                "mode_valid": bool(mode_ok),
                "collision": bool(verified.trajectory.collision),
                "road_departure": bool(verified.trajectory.road_departure),
                "braking_extension": bool(verified.braking.valid),
                "stopped": bool(verified.braking.stopped),
                "accepted": accepted,
                "goal_footprint_match": goal_fit,
                "proof_completed_elapsed_s": elapsed(),
                "before_stochastic_batch": diagnostics["rollouts_executed"] == 0,
                "actual_host_elapsed_s": candidate_record["host_elapsed_s"],
            }
            if kind == "seed_direct":
                row.update(
                    label=origin,
                    terminal_y_m=float(verified.states[-1, 1]),
                    displacement_y_m=float(verified.states[-1, 1] - observation.state[1]),
                    trajectory_valid=bool(verified.trajectory.valid),
                    direct_dense=True,
                )
                diagnostics["deterministic_seeds"].append(row)
            if not accepted:
                diagnostics["candidate_proofs"].append(row.copy())
                diagnostics["final_failures"].append(
                    {
                        **row,
                        "braking_valid": bool(verified.braking.valid),
                        "braking_extension": not bool(verified.braking.valid),
                        "mode_constraint": bool(verified.valid and not mode_ok),
                    }
                )
                if verified.valid and not mode_ok:
                    diagnostics["mode_predicate_rejections"].append(
                        {**row, "reason": "initiation_corridor_or_displacement"}
                    )
                return None
            self.on_plan_validated(observation, controls, verified)
            first("first_valid_candidate_elapsed_s")
            first("first_mode_proof_elapsed_s")
            if diagnostics["first_mode_proof_actual_host_s"] is None:
                diagnostics["first_mode_proof_actual_host_s"] = (
                    self._host_clock() - host_plan_started
                )
            if diagnostics["rollouts_executed"] == 0:
                diagnostics["proof_before_stochastic_batch"] = True
            cost = float(
                trajectory_cost(
                    states,
                    controls,
                    observation,
                    self.previous_control,
                    cfg.timing.planner_dt_s,
                    cfg.costs,
                    cfg.vehicle,
                )
            )
            diagnostics["candidate_proofs"].append({**row, "task_cost": cost})
            candidate_record["task_cost"] = cost
            learned_origin = proposal_source in ("learned_proposal", "learned_weighted_mean")
            candidate = (
                controls,
                verified,
                mode,
                origin,
                retained_sequence,
                elapsed(),
                proposal_source,
                learned_origin,
            )
            if self.candidate_wins(candidate, incumbent, cost, incumbent_cost):
                incumbent, incumbent_cost = candidate, cost
            return candidate

        # A certificate is always refreshed before search. Search nominals are
        # unrelated to what inputs the plant actually applied.
        sequence = self.execution_history.active
        if sequence is not None and np.isfinite(observation.state).all():
            controls, details = self.retained_candidate_controls(observation, sequence)
            diagnostics["retained_candidate"] = {
                **details,
                "candidate_id": sequence.candidate_id,
                "mode": sequence.mode,
                "target_lane_offset_m": sequence.lane_offset_m,
                "fresh_current_observation_required": True,
            }
            if len(controls):
                before_calls = diagnostics["final_validation_calls"]
                retained = consider(
                    controls,
                    sequence.mode,
                    "retained_executable",
                    retained_sequence=sequence,
                    kind="retained",
                )
                attempted = diagnostics["final_validation_calls"] > before_calls
                diagnostics["retained_revalidation_attempts"] = int(attempted)
                diagnostics["retained_revalidation_successes"] = int(retained is not None)
                diagnostics["retained_revalidation_failures"] = int(attempted and retained is None)
                check = cache.get((controls.shape, self.bounded_sequence(controls).tobytes()))
                if check is not None:
                    diagnostics["retained_validation"] = {
                        "valid": bool(check.valid),
                        "mode_continuation_ok": retained is not None,
                        "collision": bool(check.trajectory.collision),
                        "road_departure": bool(check.trajectory.road_departure),
                        "braking_extension": bool(check.braking.valid),
                        "stopped": bool(check.braking.stopped),
                        "initiation_displacement_reapplied": False,
                    }
                if retained is None:
                    if check is None:
                        diagnostics["retained_rejection_reason"] = "validation_budget"
                    else:
                        diagnostics["retained_rejection_reason"] = (
                            "original_corridor" if check.valid else "common_validation"
                        )
            else:
                diagnostics["retained_rejection_reason"] = details["reason"]

        hazard_time = observed_lane_hazard_time(observation, cfg)
        stopping_time = max(float(observation.state[3]), 0.0) / abs(cfg.vehicle.ax_min_m_s2)
        hazard = np.isfinite(hazard_time) and hazard_time <= max(
            cfg.timing.horizon_s, stopping_time + cfg.timing.planner_dt_s
        )
        motion = {
            obstacle.actor_id if obstacle.actor_id is not None else f"slot:{index}": (
                obstacle.vx,
                obstacle.vy,
            )
            for index, obstacle in enumerate(observation.obstacles)
        }
        changed = any(
            identifier not in self._last_obstacle_motion
            or not np.allclose(velocity, self._last_obstacle_motion[identifier], atol=1e-6, rtol=0)
            for identifier, velocity in motion.items()
        )
        self._last_obstacle_motion = motion
        diagnostics.update(
            observed_lane_hazard_time_s=float(hazard_time) if np.isfinite(hazard_time) else None,
            hazard_tick=bool(hazard),
            observed_actor_new_or_velocity_changed=bool(changed),
        )
        early = bool(incumbent is not None and hazard and self.strategy != "chunked")
        if early:
            diagnostics["early_return_reason"] = "fresh_retained_proof_on_hazard"

        if not early and np.isfinite(observation.state).all():
            # Route acquisition uses the existing dynamic keep seed. On hazard
            # ticks the two most promising existing lateral seeds are checked
            # densely even if a 50 ms coarse check would reject them.
            direct = self.direct_candidate_seeds(
                observation, centers, hazard=hazard, incumbent_available=incumbent is not None
            )
            validations_used = diagnostics["final_validation_calls"]
            scheduled = self.schedule_direct_proofs(direct, validations_used)
            direct_proof_cap = None
            if (self.h2_reserve_sampled_slots and route_order is not None
                    and (self.uses_learned_proposal or blocker_previously_observed)):
                # Spend at most two slots before sampling. If the retained
                # candidate was already checked, let the coarse queue use both
                # remaining slots without testing another direct seed first.
                direct_limit = 0 if validations_used else 2
                scheduled = scheduled[:direct_limit]
                diagnostics["h2_direct_proof_limit"] = direct_limit
            elif postpass_slot_eligible:
                # Keep the dynamic-route proof. Release just the acceleration
                # seed's slot so sampled alignment can be checked after passing.
                fewer = [proposal for proposal in scheduled if proposal["label"] != "carla_accelerating_route"]
                if len(fewer) < len(scheduled):
                    scheduled = fewer
                    route_order = diagnostics["h2_route_progress_order"]
                    route_order["outcome"] = "no_coarse_candidate_queue"
                    diagnostics["h2_direct_proof_limit"] = len(scheduled)
                    diagnostics["h2_postpass_sampled_slot_active"] = True
            elif (self.h2_reserve_sampled_slots and stopped_blocker_ahead and blocker_previously_observed
                    and not self.uses_learned_proposal
                    and self.max_final_validations is not None
                    and 0 < self.reserved_stop_validations < self.max_final_validations):
                # Give direct witnesses their normal opportunity on reveal.
                # Afterward preserve one ordinary call for a coarse-passing
                # proposal until a retained or direct proof supplies an incumbent.
                direct_proof_cap = (
                    self.max_final_validations - self.reserved_stop_validations - 1
                )
            for proposal in scheduled:
                if diagnostics["distinct_proposal_slots_executed"] >= min(
                    per_iteration, execution_limit
                ):
                    break
                if (direct_proof_cap is not None and incumbent is None
                        and diagnostics["final_validation_calls"] >= direct_proof_cap):
                    diagnostics["h2_direct_proof_limit"] = diagnostics["direct_dense_seed_count"]
                    diagnostics["h2_approach_sampled_slot_reserved"] = True
                    break
                # A refused verification does not execute/charge a proposal.
                calls_before = diagnostics["final_validation_calls"]
                candidate = consider(
                    proposal["controls"],
                    proposal["mode"],
                    proposal["label"],
                    kind="seed_direct",
                )
                if diagnostics["final_validation_calls"] > calls_before:
                    direct_proposals.append(proposal)
                    diagnostics["direct_dense_seed_count"] += 1
                    diagnostics["distinct_proposal_slots_executed"] += 1
                if candidate is not None and hazard and self.strategy != "chunked":
                    early = True
                    diagnostics["early_return_reason"] = "first_direct_seed_proof_on_hazard"
                    break

        for iteration in range(p.iterations):
            if early or not np.isfinite(observation.state).all():
                break
            if diagnostics["distinct_proposal_slots_executed"] >= execution_limit:
                break
            # Estimate full atomic work before allocating a full stochastic
            # stream. Even non-hazard ticks must not sacrifice an incumbent to
            # an inadmissible K512 batch.
            nominal_chunk = self.chunk_size if self.strategy == "chunked" else per_iteration
            preparation_estimate = 0.0015
            first_estimate = (
                self._chunk_overhead_estimate_s + nominal_chunk * self._row_cost_estimate_s
            )
            final_reserve = self.candidate_validation_estimate_s() if incumbent is None else 0.0
            stop_reserve = fallback_time_reserve if incumbent is None else 0.0
            if remaining() < (
                guard_reserve
                + emission_reserve
                + final_reserve
                + stop_reserve
                + preparation_estimate
                + first_estimate
            ):
                diagnostics["rollout_budget_exhausted"] = True
                diagnostics["work_admission"].append(
                    {
                        "kind": "sample_preparation_and_first_chunk",
                        "permitted": False,
                        "remaining_s": remaining(),
                        "estimated_work_s": preparation_estimate + first_estimate,
                        "validation_reserve_s": final_reserve + stop_reserve,
                        "stop_reserve_s": stop_reserve,
                        "guard_reserve_s": guard_reserve,
                        "output_reserve_s": emission_reserve,
                        "incumbent_available": incumbent is not None,
                        "denial_reason": (
                            "remaining_after_prior_work_below_preparation_chunk_and_reserves"
                        ),
                        "host_cumulative_before_admission": host_snapshot(),
                    }
                )
                break
            prep_started = self.clock()
            host_prep_started, host_inference_before = self._host_clock(), self._proposal_host_s
            stream = self.prepare_stream(observation, centers, per_iteration)
            if contribution:
                contribution["learned_proposal"]["generated"] += int(
                    (~stream["deterministic"] & ~stream["broad_exploration"]).sum()
                )
            prep_host_s = self._host_clock() - host_prep_started
            inference_host_s = self._proposal_host_s - host_inference_before
            host_stage["proposal_inference_s"] += (
                inference_host_s if self.uses_learned_proposal else 0.0
            )
            host_stage["proposal_preparation_excluding_inference_s"] += max(
                0.0, prep_host_s - (inference_host_s if self.uses_learned_proposal else 0.0)
            )
            diagnostics["sample_preparation_elapsed_s"] = (
                diagnostics.get("sample_preparation_elapsed_s", 0.0) + self.clock() - prep_started
            )
            excluded = []
            if iteration == 0:
                for proposal in direct_proposals:
                    matches = np.flatnonzero(
                        (stream["ids"] == MODES.index(proposal["mode"]))
                        & np.all(
                            np.isclose(
                                stream["controls"],
                                proposal["controls"][None],
                                rtol=0,
                                atol=1e-12,
                            ),
                            axis=(1, 2),
                        )
                    )
                    choices = [int(row) for row in matches if row not in excluded]
                    if choices:
                        excluded.append(choices[0])
                    else:
                        # Strong experimental seeds replace ordinary slots in
                        # their own mode. They never increase the requested K.
                        choices = [
                            int(row)
                            for row in np.flatnonzero(
                                (stream["ids"] == MODES.index(proposal["mode"]))
                                & ~stream["deterministic"]
                            )
                            if row not in excluded
                        ]
                        if not choices:
                            choices = [
                                int(row)
                                for row in np.flatnonzero(
                                    stream["ids"] == MODES.index(proposal["mode"])
                                )
                                if row not in excluded
                            ]
                        if not choices:
                            # A dense-only seed can target a mode disabled by
                            # the coarse terminal-corridor heuristic. Charge
                            # its slot to an active mode rather than exceed K.
                            choices = [row for row in range(per_iteration) if row not in excluded]
                        if choices:
                            excluded.append(choices[0])
            order = self.stream_order(stream, excluded)
            order = order[: execution_limit - diagnostics["distinct_proposal_slots_executed"]]
            diagnostics["sample_order_sha256"] = sha256(order.tobytes()).hexdigest()
            chunk_size = self.chunk_size if self.strategy == "chunked" else len(order)
            iteration_batches = []
            rank_audit = None
            if self.candidate_rank_diagnostics:
                rank_audit = {"iteration": iteration, "first_chunk_attempts": [], "shortlist": [],
                              "proposal_draws_sha256": sha256(stream["ids"].tobytes()
                                                               + stream["raw"].tobytes()).hexdigest(),
                              "rollout_order_sha256": diagnostics["sample_order_sha256"]}
                diagnostics["candidate_rank_diagnostics"].append(rank_audit)
            for offset in range(0, len(order), chunk_size):
                rows = order[offset : offset + chunk_size]
                estimate = self._chunk_overhead_estimate_s + len(rows) * self._row_cost_estimate_s
                # A new proof may be needed after a rollout even when a safe
                # incumbent exists, so reserve one validation in both cases.
                reserve_validation = self.candidate_validation_estimate_s()
                stop_reserve = fallback_time_reserve if incumbent is None else 0.0
                permitted = remaining() >= (
                    estimate + reserve_validation + stop_reserve + guard_reserve + emission_reserve
                )
                diagnostics["work_admission"].append(
                    {
                        "kind": "rollout_chunk",
                        "rows": len(rows),
                        "permitted": bool(permitted),
                        "remaining_s": None if deadline is None else remaining(),
                        "estimated_work_s": estimate,
                        "validation_reserve_s": reserve_validation + stop_reserve,
                        "stop_reserve_s": stop_reserve,
                        "guard_reserve_s": guard_reserve,
                        "output_reserve_s": emission_reserve,
                        "incumbent_available": incumbent is not None,
                        "denial_reason": None
                        if permitted
                        else "remaining_after_prior_work_below_chunk_and_reserves",
                        "host_cumulative_before_admission": host_snapshot(),
                    }
                )
                if not permitted:
                    diagnostics["rollout_budget_exhausted"] = True
                    break
                before = self.clock()
                host_chunk_before = self._host_clock()
                batch = self.evaluate_stream_rows(observation, centers, stream, rows)
                host_chunk_s = self._host_clock() - host_chunk_before
                host_stage["chunk_execution_s"] += host_chunk_s
                for stage, seconds in batch["sample_stage_s"].items():
                    sample_stage_s[stage] += seconds
                duration = self.clock() - before
                # Admission bounds future work using a safety-scaled recent
                # upper envelope rather than a full-batch EWMA alone.
                self._row_cost_estimate_s = max(
                    0.000015,
                    self._row_cost_estimate_s * 0.9,
                    duration / max(len(rows), 1) * 1.35,
                )
                if budget is not None:
                    budget.after_rollout(duration)
                    budget.rollout_work_started += 1
                iteration_batches.append(batch)
                evaluated.append(batch)
                stochastic = int((~batch["deterministic"]).sum())
                broad = int((~batch["deterministic"] & batch["broad_exploration"]).sum())
                diagnostics["rollouts_executed"] += len(rows)
                diagnostics["stochastic_rollouts_executed"] += stochastic
                diagnostics["broad_exploration_rollouts_executed"] += broad
                diagnostics["proposal_stochastic_rollouts_executed"] += stochastic - broad
                if self.uses_learned_proposal:
                    diagnostics["learned_stochastic_rollouts_executed"] += stochastic - broad
                    contribution["learned_proposal"]["coarse_evaluated"] += stochastic - broad
                    contribution["learned_proposal"]["coarse_passed"] += int(
                        (batch["valid"] & ~batch["deterministic"] & ~batch["broad_exploration"]).sum()
                    )
                diagnostics["deterministic_coarse_rollouts_executed"] += len(rows) - stochastic
                diagnostics["distinct_proposal_slots_executed"] += len(rows)
                diagnostics["coarse_goal_fit_rollouts"] += int(batch["goal_footprint_match"].sum())
                diagnostics["coarse_goal_fit_candidates"] += int(
                    (batch["valid"] & batch["goal_footprint_match"]).sum()
                )
                if batch["valid"].any():
                    first("first_coarse_valid_candidate_elapsed_s")
                diagnostics["chunks"].append(
                    {
                        "iteration": iteration,
                        "rows": len(rows),
                        "stochastic_rows": stochastic,
                        "mode_counts": {
                            mode: int((batch["ids"] == index).sum())
                            for index, mode in enumerate(MODES)
                        },
                        "source_rows_sha256": sha256(rows.tobytes()).hexdigest(),
                        "elapsed_s": duration,
                        "actual_host_elapsed_s": host_chunk_s,
                        "completed_elapsed_s": elapsed(),
                        "incumbent_available": incumbent is not None,
                    }
                )
                for index, mode in enumerate(MODES):
                    members = batch["ids"] == index
                    summary = modes_summary[mode]
                    summary["rollouts"] += int(members.sum())
                    summary["valid_count"] += int(batch["valid"][members].sum())
                    for name, mask in (
                        ("mode_constraint", ~batch["mode_valid"]),
                        ("collision", batch["collision"]),
                        ("road_departure", batch["road_departure"]),
                        ("nonfinite", ~batch["finite"]),
                        ("actuator", ~batch["actuator_ok"]),
                    ):
                        summary[name] += int(mask[members].sum())
                    for local in np.flatnonzero(members & batch["deterministic"]):
                        global_row = int(batch["rows"][local])
                        diagnostics["deterministic_seeds"].append(
                            {
                                "row": global_row,
                                "mode": mode,
                                "label": stream["seed_labels"][global_row],
                                "terminal_y_m": float(batch["states"][local, -1, 1]),
                                "displacement_y_m": float(
                                    batch["states"][local, -1, 1] - observation.state[1]
                                ),
                                "trajectory_valid": bool(
                                    not batch["collision"][local]
                                    and not batch["road_departure"][local]
                                    and batch["finite"][local]
                                    and batch["actuator_ok"][local]
                                ),
                                "mode_valid": bool(batch["mode_valid"][local]),
                                "collision": bool(batch["collision"][local]),
                                "road_departure": bool(batch["road_departure"][local]),
                                "direct_dense": False,
                            }
                        )
                # When no seed/recovery proof exists, secure one immediately
                # from the first promising chunk before admitting more search.
                if incumbent is None and batch["valid"].any():
                    valid_rows = np.flatnonzero(batch["valid"])
                    ranked_rows = valid_rows[np.argsort(batch["costs"][valid_rows])]
                    first_order = range(len(ranked_rows))
                    if route_order is not None and route_order["promoted"] is None:
                        first_candidates = [
                            (batch["costs"][local], MODES[int(batch["ids"][local])], batch["raw"][local],
                             "first_chunk_best_sample", self._sample_source(batch, local))
                            for local in ranked_rows
                        ]
                        first_order = candidate_order(first_candidates, (batch["states"][row] for row in ranked_rows),
                                                      "first_chunk")
                    for index in first_order:
                        local = ranked_rows[index]
                        mode = MODES[int(batch["ids"][local])]
                        source = self._sample_source(batch, local)
                        rank_row = None
                        if rank_audit is not None:
                            rank_row = {"chunk": len(iteration_batches), "rank": index + 1, "mode": mode,
                                        "cost": float(batch["costs"][local]), "source": source}
                            rank_audit["first_chunk_attempts"].append(rank_row)
                        secured = consider(
                            batch["raw"][local],
                            mode,
                            "first_chunk_best_sample",
                            proposal_source=source,
                            rank_row=rank_row,
                        )
                        if secured is not None or diagnostics["validation_budget_exhausted"]:
                            break
            update_started = self._host_clock()
            updated = self.update_from_executed(centers, iteration_batches)
            sample_stage_s["weighted_update"] += self._host_clock() - update_started
            candidates = []
            mean_candidates = []
            coarse_states = {}
            for index, mode in enumerate(MODES):
                mode_batches = [
                    batch for batch in iteration_batches if (batch["ids"] == index).any()
                ]
                if not mode_batches:
                    continue
                best_rows = []
                for batch in mode_batches:
                    members = np.flatnonzero((batch["ids"] == index) & batch["valid"])
                    if len(members):
                        local = members[np.argmin(batch["costs"][members])]
                        best_rows.append((float(batch["costs"][local]), batch, int(local)))
                if best_rows:
                    cost, batch, local = min(best_rows, key=lambda row: row[0])
                    mean_source = (
                        "learned_weighted_mean"
                        if self.uses_learned_proposal and any(
                            np.any(
                                (item["ids"] == index) & item["valid"]
                                & ~item["deterministic"] & ~item["broad_exploration"]
                            ) for item in mode_batches
                        )
                        else "shared_weighted_mean"
                    )
                    if self.updated_mean_ranking == "sample-cost-proxy":
                        candidates.append((cost, mode, updated[index], "updated_mean", mean_source))
                        if mean_source == "learned_weighted_mean":
                            contribution[mean_source]["generated"] += 1
                    elif not np.array_equal(updated[index], centers[index]):
                        mean_controls = self.bounded_sequence(updated[index])
                        key = (mode, mean_controls.shape, mean_controls.tobytes())
                        if (key not in attempted_candidates
                            and not np.array_equal(mean_controls, self.bounded_sequence(centers[index]))
                            and not np.array_equal(mean_controls, batch["controls"][local])):
                            mean_candidates.append((mode, mean_controls, mean_source))
                            if mean_source == "learned_weighted_mean":
                                contribution[mean_source]["generated"] += 1
                    if route_order is not None:
                        coarse_states[len(candidates)] = batch["states"][local]
                    candidates.append((cost, mode, batch["raw"][local], "best_sample",
                                       self._sample_source(batch, local)))
                for batch in mode_batches:
                    for local in np.flatnonzero((batch["ids"] == index) & batch["deterministic"]):
                        label = stream["seed_labels"][int(batch["rows"][local])]
                        if route_order is not None and batch["valid"][local]:
                            coarse_states[len(candidates)] = batch["states"][local]
                        candidates.append(
                            (
                                float(batch["costs"][local]),
                                mode,
                                batch["raw"][local],
                                label,
                                "deterministic_seed",
                            )
                        )
            for candidate, states in score_updated_means(mean_candidates):
                if route_order is not None:
                    coarse_states[len(candidates)] = states
                candidates.append(candidate)
            if route_order is None:
                candidates.sort(key=lambda row: row[0])
                shortlist_order = range(len(candidates))
            else:
                sorted_indices = sorted(range(len(candidates)), key=lambda index: candidates[index][0])
                candidates = [candidates[index] for index in sorted_indices]
                shortlist_order = candidate_order(
                    candidates, [coarse_states.get(index) for index in sorted_indices], "shortlist"
                ) if candidates else ()
            if rank_audit is not None:
                rank_audit["coarse_by_mode_and_source"] = self._coarse_rank_by_source(iteration_batches)
                rank_audit["shortlist"] = [
                    {"rank": rank, "mode": mode, "origin": origin, "source": source,
                     "ordering_cost": cost if np.isfinite(cost) else None,
                     "ordering_cost_source": "best_sample_proxy" if (
                         origin == "updated_mean" and self.updated_mean_ranking == "sample-cost-proxy"
                     ) else "candidate_coarse_rollout", "outcome": "not_considered"}
                    for rank, (cost, mode, _, origin, source) in enumerate(candidates, 1)
                ]
            successful_modes = set()
            for index in shortlist_order:
                _, mode, raw, origin, proposal_source = candidates[index]
                rank_row = rank_audit["shortlist"][index] if rank_audit is not None else None
                if mode in successful_modes:
                    if rank_row is not None:
                        rank_row["outcome"] = "earlier_proof_in_mode"
                    continue
                candidate = consider(raw, mode, origin, proposal_source=proposal_source, rank_row=rank_row)
                if candidate is not None:
                    successful_modes.add(mode)
                    if hazard and self.strategy != "chunked":
                        diagnostics["early_return_reason"] = "first_post_rollout_proof_on_hazard"
                        if rank_audit is not None:
                            rank_audit["shortlist_stop"] = "first_post_rollout_proof_on_hazard"
                        early = True
                        break
                if diagnostics["validation_budget_exhausted"]:
                    if rank_audit is not None:
                        rank_audit["shortlist_stop"] = "validation_budget_exhausted"
                    break
            centers = updated
            if diagnostics.get("rollout_budget_exhausted"):
                break

        self.last_batch = evaluated[-1] if evaluated else None
        diagnostics.update(
            proposal_calls=self._proposal_calls,
            proposal_parameters_host_s=self._proposal_host_s,
            proposal_inference_host_s=self._proposal_host_s if self.uses_learned_proposal else 0.0,
            learned_proposal_called=bool(self.uses_learned_proposal and self._proposal_calls),
            direct_seed_rollouts_executed=diagnostics["direct_dense_seed_count"],
            total_proposals_evaluated=diagnostics["distinct_proposal_slots_executed"],
            total_sampled_requests_executed=diagnostics["distinct_proposal_slots_executed"],
            coarse_rollouts_executed=diagnostics["rollouts_executed"],
            total_coarse_rollouts_executed=(diagnostics["rollouts_executed"]
                                            + diagnostics["updated_mean_coarse_rollouts_executed"]),
            chunk_count=len(diagnostics["chunks"]),
            chunk_sizes=[chunk["rows"] for chunk in diagnostics["chunks"]],
            incumbent_available=incumbent is not None,
        )
        diagnostics["valid_sample_count"] = int(sum(batch["valid"].sum() for batch in evaluated))
        diagnostics["sampling_statistics"] = sample_statistics(evaluated)
        for mode, summary in modes_summary.items():
            count = summary["rollouts"]
            diagnostics["modes"][mode] = {
                "rollouts": count,
                "valid_count": summary["valid_count"],
                "valid_ratio": summary["valid_count"] / count if count else 0.0,
                "active": count > 0,
                "failure_reasons": {
                    key: summary[key]
                    for key in (
                        "mode_constraint",
                        "collision",
                        "road_departure",
                        "nonfinite",
                        "actuator",
                    )
                },
            }
        if incumbent is not None and missed_deadline():
            diagnostics["proof_lost_to_optional_work"] = any(
                chunk["incumbent_available"] for chunk in diagnostics["chunks"]
            )
            diagnostics["late_verified_candidate_discarded"] = True
            incumbent = None
        diagnostics["incumbent_discarded_due_optional_work"] = diagnostics[
            "proof_lost_to_optional_work"
        ]
        if incumbent is not None:
            (
                controls,
                verified,
                mode,
                origin,
                old_sequence,
                proof_completed,
                proposal_source,
                learned_origin,
            ) = incumbent
            states, reused = self._verified_prediction(observation, controls, verified)
            command = controls[0].copy()
            status, fallback, stop_verified = PlannerStatus.VALID, False, False
            prediction_dt = cfg.timing.planner_dt_s
            learned_input_end = len(controls) * prediction_dt if learned_origin else 0.0
            if old_sequence is not None:
                learned_input_end = max(0.0, old_sequence.learned_input_end_s - old_sequence.consumed_s)
            diagnostics.update(
                selected_mode=mode,
                selected="retained_executable" if old_sequence is not None else "mode_candidate",
                retained_selected=old_sequence is not None,
                selected_candidate_origin=origin,
                selected_candidate_source=proposal_source,
                selected_learned_proposal=learned_origin,
                selected_goal_fit=bool(
                    goal_footprint_matches(states, observation.goal_region, cfg.vehicle)
                ),
                retained_has_learned_ancestry=bool(old_sequence is not None and learned_input_end > 1e-9),
                selected_task_cost=incumbent_cost,
                terminal_stop_verified=True,
                verified_trajectory_reuses=int(reused),
                reason=None,
                stop_verification_finished_elapsed_s=proof_completed,
                selected_proof_completed_elapsed_s=proof_completed,
                bounded_emergency_brake_only=False,
            )
            subdivisions = ceil(
                cfg.timing.planner_dt_s
                / min(cfg.timing.simulator_dt_s, cfg.vehicle.integration_dt_s)
            )
            identifier = self.execution_history.register(
                controls,
                verified,
                observation,
                mode,
                cfg.timing.planner_dt_s,
                cfg.timing.planner_dt_s / subdivisions,
            )
            if learned_origin:
                contribution[proposal_source]["selected"] = 1
            elif diagnostics["retained_has_learned_ancestry"]:
                contribution["retained"]["selected"] = 1
            if old_sequence is not None:
                pending = self.execution_history.pending[identifier]
                pending.route = old_sequence.route
                pending.lane_offset_m = old_sequence.lane_offset_m
            diagnostics["execution_candidate_id"] = identifier
            if route_order is not None or self.candidate_rank_diagnostics:
                diagnostics["selected_controls_sha256"] = sha256(controls.tobytes()).hexdigest()
            self.execution_history.pending[identifier].learned_input_end_s = learned_input_end
        else:
            command = self.validator.brake_control(observation.state)
            diagnostics["fallback_command_ready_elapsed_s"] = elapsed()
            permitted = admit_validation("fallback")
            retain_stop = False
            if permitted:
                before = self.clock()
                host_fallback_before = self._host_clock()
                stop_deadline = None if deadline is None else deadline - guard_reserve - emission_reserve
                braking, retain_stop = self.verify_fallback_stop(
                    observation, deadline_at_s=stop_deadline
                )
                host_stage["fallback_s"] += self._host_clock() - host_fallback_before
                fallback_duration = self.clock() - before
                if budget is not None:
                    budget.after_validation(
                        "fallback", fallback_duration, update_estimate=not fallback_time_reserve,
                    )
                diagnostics["fallback_validation_calls"] += 1
                controls, states = braking.controls, braking.states
                stop_verified = bool(braking.valid and braking.stopped)
            else:
                controls, states = np.empty((0, 2)), np.empty((0, 7))
                stop_verified = False
            diagnostics.update(
                stop_validation_attempted=bool(permitted),
                stop_validation_outcome=(
                    "verified_stop" if stop_verified else "failed" if permitted else "not_attempted"
                ),
                stop_validation_not_attempted_reason=(
                    None if permitted else diagnostics["work_admission"][-1]["denial_reason"]
                ),
            )
            late = missed_deadline()
            status = (
                PlannerStatus.DEADLINE_EXCEEDED
                if late
                else PlannerStatus.VERIFIED_STOP
                if stop_verified
                else PlannerStatus.NO_VALID_CANDIDATE
            )
            fallback = True
            prediction_dt = cfg.timing.planner_dt_s / ceil(
                cfg.timing.planner_dt_s
                / min(cfg.timing.simulator_dt_s, cfg.vehicle.integration_dt_s)
            )
            if retain_stop:
                diagnostics["fallback_stop_proposal"] = "route_following"
                if stop_verified and not late and len(controls):
                    command = controls[0].copy()
                    diagnostics["execution_candidate_id"] = self.execution_history.register_stop(
                        braking, observation, prediction_dt
                    )
                    diagnostics["selected_candidate_source"] = "route_following_stop"
            diagnostics.update(
                selected_mode="brake",
                selected="braking_fallback",
                terminal_stop_verified=False,
                bounded_emergency_brake_only=not stop_verified,
                prediction_available=bool(len(states)),
                reason="deadline"
                if late
                else "no_verified_candidate"
                if permitted
                else "validation_budget",
                budget_outcome="verified_braking_stop"
                if stop_verified
                else "bounded_emergency_brake_without_stop_proof",
                stop_verification_finished_elapsed_s=elapsed() if permitted else None,
            )
        if fallback_time_reserve:
            # Learn a separate, safety-scaled envelope and let stale outliers
            # decay even on cycles that did not need an independent stop.
            self._fallback_estimate_s = max(
                self._fallback_time_floor_s, 0.90 * self._fallback_estimate_s, 1.35 * fallback_duration,
            )
        if (
            budget is not None
            and getattr(self, "cpu_v1_condition", None) == "CPU50"
            and not diagnostics["final_validation_calls"]
            and not diagnostics["fallback_validation_calls"]
            and not diagnostics["rollouts_executed"]
        ):
            first_validation = next(
                (
                    request
                    for request in diagnostics["work_admission"]
                    if request["kind"] in ("retained", "seed_direct", "new", "fallback")
                ),
                None,
            )
            if (
                first_validation is not None
                and first_validation["denial_reason"] == "time_reserve"
                and first_validation["remaining_s"] > guard_reserve + emission_reserve
            ):
                # No measurement can replace the stale estimate this cycle.
                # Age it for the next cycle without retrying or spending its tail.
                dense_before = self._validation_estimate_s
                budget_before = budget.estimate
                self._validation_estimate_s = max(0.0002, 0.8 * dense_before)
                budget.estimate = max(0.0001, 0.8 * budget_before)
                diagnostics["validation_estimate_recovery"] = {
                    "reason": "first_validation_denied_by_time_reserve_without_work",
                    "first_denied_kind": first_validation["kind"],
                    "remaining_at_denial_s": first_validation["remaining_s"],
                    "dense_estimate_before_s": dense_before,
                    "dense_estimate_after_s": self._validation_estimate_s,
                    "budget_estimate_before_s": budget_before,
                    "budget_estimate_after_s": budget.estimate,
                }
        self.mode_nominals = centers.copy()
        diagnostics["dense_goal_fit_candidate_outranked"] = bool(
            incumbent is not None
            and diagnostics["dense_verified_goal_fit_candidates"] > 0
            and not diagnostics["selected_goal_fit"]
        )
        diagnostics["goal_fit_candidate_absent_among_checked"] = bool(
            observation.goal_region is not None
            and diagnostics["coarse_goal_fit_candidates"] == 0
            and diagnostics["dense_verified_goal_fit_candidates"] == 0
        )
        self.previous_control = command.copy()
        self.calls += 1
        now = self.clock()
        host_stage["planner_total_s"] = self._host_clock() - host_plan_started
        host_stage["other_planner_work_s"] = max(
            0.0,
            host_stage["planner_total_s"]
            - sum(
                value
                for key, value in host_stage.items()
                if key not in ("planner_total_s", "other_planner_work_s")
            ),
        )
        diagnostics.update(
            command_ready_elapsed_s=now - started,
            command_return_elapsed_s=now - started,
            complete_return_elapsed_s=now - started,
            braking_validation_calls=self.validator.profiling.get("braking_calls", 0)
            - initial_braking_calls,
        )
        for key, initial_count in initial_response.items():
            diagnostics[key] = self.validator.profiling.get(key, 0) - initial_count
        if budget is not None:
            diagnostics["work_budget"] = budget.diagnostics()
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
        self.execution_history.emitted(output, observation)
        return output

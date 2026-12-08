"""L1 reveal-aware sampling on the shared B1 model, costs and proof path.

Only observed state and previous online search results drive the detector.
Stored braking inputs are proposals: every use requires a fresh dense stopping
proof, admitted by the same deadline and validation limits as B1.
"""

from dataclasses import dataclass, fields, replace
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path

import numpy as np
import yaml

from highway_mppi.anytime import AnytimeFourModeMPPI, balanced_mode_order
from highway_mppi.costs import trajectory_cost
from highway_mppi.execution_history import ExecutableSequence
from highway_mppi.modes import MODES, active_modes
from highway_mppi.sampling_stats import sample_statistics
from highway_mppi.types import ROUTE_END_OBSTACLE_ID, PlannerStatus


@dataclass(frozen=True)
class RevealConfig:
    """Development settings; these are not tuned or locked-test thresholds."""

    cost_ratio_threshold: float = 2.0
    valid_fraction_threshold: float = 0.1
    normalized_ess_threshold: float = 0.005
    cost_floor: float = 1.0
    covariance_scale: float = 4.0
    widening_cycles: int = 3
    min_mode_samples: int = 8
    allocation_beta: float = 1.0
    score_smoothing: float = 0.5
    ess_quota_enabled: bool = True
    ess_quota_metric: str = "normalized_ess"
    sample_quality_reset: str = "while_low"
    # Dead-maneuver recovery (0 = off, the locked v1 behaviour). A maneuver whose executed
    # stochastic samples were all invalid for this many consecutive cycles has its proposal
    # centre blended back toward the analytic maneuver centre by dead_mode_blend (1 = reset).
    # Without it, update_from_executed never moves a centre that has no valid samples, so a
    # centre stuck at a hard steer keeps proposing around it.
    dead_mode_reset_cycles: int = 0
    dead_mode_blend: float = 1.0
    # Centre-update safety margins (0 = off, the locked v1 behaviour).
    # mode_update_min_ess: if one maneuver's surviving weights have ESS below this many samples,
    # temper them (scale log-weights toward uniform) until ESS reaches it, so a single sample
    # cannot pull the maneuver centre onto itself.
    mode_update_min_ess: float = 0.0
    # lateral_center_ay_m_s2: after the update, clamp the steering angle commanded by the left /
    # right centres so v^2 tan(delta) / L stays at or below this lateral acceleration.
    lateral_center_ay_m_s2: float = 0.0

    def __post_init__(self):
        if type(self.ess_quota_enabled) is not bool:
            raise ValueError("ess_quota_enabled must be a boolean")
        if self.ess_quota_metric not in ("normalized_ess", "raw_ess"):
            raise ValueError("ess_quota_metric must be normalized_ess or raw_ess")
        if self.sample_quality_reset not in ("while_low", "on_degradation", "on_degradation_without_obstacles"):
            raise ValueError(
                "sample_quality_reset must be while_low, on_degradation or on_degradation_without_obstacles"
            )
        for item in fields(self):
            if item.name in ("ess_quota_enabled", "ess_quota_metric", "sample_quality_reset"):
                continue
            value = getattr(self, item.name)
            if type(value) not in (int, float) or not np.isfinite(value):
                raise ValueError(f"{item.name} must be a finite number")
        if type(self.dead_mode_reset_cycles) is not int or self.dead_mode_reset_cycles < 0:
            raise ValueError("dead_mode_reset_cycles must be a nonnegative integer")
        if not 0.0 < self.dead_mode_blend <= 1.0:
            raise ValueError("dead_mode_blend must be in (0, 1]")
        if self.mode_update_min_ess < 0 or self.lateral_center_ay_m_s2 < 0:
            raise ValueError("mode_update_min_ess and lateral_center_ay_m_s2 must be nonnegative")
        for name in ("widening_cycles", "min_mode_samples"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.cost_ratio_threshold <= 1 or self.cost_floor <= 0:
            raise ValueError("cost ratio threshold must exceed 1 and cost_floor must be positive")
        if self.covariance_scale < 1 or self.allocation_beta <= 0:
            raise ValueError("covariance_scale must be >= 1 and allocation_beta positive")
        for name in ("valid_fraction_threshold", "normalized_ess_threshold"):
            if not 0 <= getattr(self, name) <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if not 0 < self.score_smoothing <= 1:
            raise ValueError("score_smoothing must be in (0, 1]")


def load_reveal_config(path: str | Path) -> RevealConfig:
    values = yaml.safe_load(Path(path).read_text())
    if not isinstance(values, dict):
        raise ValueError("L1 configuration must be a mapping")
    unknown = set(values) - {item.name for item in fields(RevealConfig)}
    if unknown:
        raise ValueError(f"unknown L1 settings: {', '.join(sorted(unknown))}")
    return RevealConfig(**values)


def allocate_mode_counts(samples, active, scores, minimum=2, beta=1.0):
    """Exact integer K with active-mode floors and stable largest remainders."""
    active, scores = np.asarray(active, dtype=bool), np.asarray(scores, dtype=float)
    if active.shape != (len(MODES),) or scores.shape != active.shape:
        raise ValueError("active and scores must have one entry per mode")
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError("mode scores must be finite and nonnegative")
    if type(samples) is not int or type(minimum) is not int or minimum < 1:
        raise ValueError("sample count and minimum must be positive integers")
    if type(beta) not in (int, float) or not np.isfinite(beta) or beta <= 0:
        raise ValueError("allocation beta must be positive and finite")
    indices = np.flatnonzero(active)
    if not len(indices) or samples < len(indices) * minimum:
        raise ValueError("sample budget cannot satisfy active-mode minimums")
    values = scores[indices]
    # Scaling first prevents overflow for otherwise legitimate large beta.
    weights = (values / values.max()) ** beta if values.max() > 0 else np.ones(len(indices))
    shares = (samples - len(indices) * minimum) * weights / weights.sum()
    whole = np.floor(shares).astype(int)
    count = np.zeros(len(MODES), dtype=int)
    count[indices] = minimum + whole
    remainder = samples - int(count.sum())
    order = np.argsort(-(shares - whole), kind="stable")
    count[indices[order[:remainder]]] += 1
    return count


def summarize_l1_cycles(cycles):
    """Report detector triggers separately from ESS-driven integer allocations."""
    phases = {}
    for phase in ("normal", "reveal_first_three", "post_reveal"):
        rows = [row for row in cycles if row["phase"] == phase]
        reasons = [tuple(sorted(row["reasons"])) for row in rows if row["reasons"]]
        overlaps = Counter(" + ".join(combo) for combo in reasons if len(combo) > 1)
        per_mode = {}
        for mode in MODES:
            evidence = [row["statistics"]["modes"][mode] for row in rows]
            observed = [entry["ess"] for entry in evidence if entry["executed"]]
            per_mode[mode] = {
                "executed_stochastic": sum(entry["executed"] for entry in evidence),
                "valid_stochastic": sum(entry["valid"] for entry in evidence),
                "mean_ess_when_executed": sum(observed) / len(observed) if observed else None,
                "requested_quota_total": sum(row.get("quotas", {}).get(mode, 0) for row in rows),
            }
        phases[phase] = {
            "cycles": len(rows),
            "executed_stochastic": sum(row["statistics"]["executed_stochastic"] for row in rows),
            "reset_cycles": len(reasons),
            "single_reason": dict(Counter(combo[0] for combo in reasons if len(combo) == 1)),
            "overlapping_reasons": dict(overlaps),
            "ess_reset_cycles": sum("ess_collapse" in combo for combo in reasons),
            "sample_quality_repeat_suppressions": dict(Counter(
                reason for row in rows for reason in row.get("suppressed_sample_quality_reasons", ())
            )),
            "ess_quota_reallocation_cycles": sum(bool(row.get("ess_quota_reallocated")) for row in rows),
            "modes": per_mode,
        }
    return {"cycles": len(cycles), "by_phase": phases,
            "invalid_warm_start_cycles": sum(bool(row.get("invalid")) for row in cycles),
            "no_valid_sample_cycles": sum(row["statistics"]["valid_fraction"] == 0 for row in cycles)}


class RevealAwareMPPI(AnytimeFourModeMPPI):
    """Reveal detector, transient covariance inflation, ESS quotas and backup."""

    def __init__(self, config, *, reveal_config=None, **kwargs):
        super().__init__(config, **kwargs)
        self.reveal_config = RevealConfig() if reveal_config is None else reveal_config
        if not isinstance(self.reveal_config, RevealConfig):
            raise ValueError("reveal_config must be a RevealConfig")
        if config.planner.samples < len(MODES) * self.reveal_config.min_mode_samples:
            raise ValueError("L1 sample budget cannot satisfy mode minimums")
        self.allocation_scores = np.ones(len(MODES))
        self.dead_streak = np.zeros(len(MODES), dtype=int)
        self.widening_remaining = 0
        self._previous_statistics = None
        self._sample_quality_low_reasons = ()
        self._previous_plan = None
        self._previous_cost = None
        self._warm_records = {}
        self._warm_record = None
        self._warm_unavailable_reason = "no_applied_solution"
        self._braking_backup = None
        self._last_slot_used_for_escape = False
        self._warm_evaluation_estimate_s = 0.001
        self._l1 = {}
        self._l1_deadline = None

    def retained_candidate_controls(self, observation, sequence):
        """Use the same horizon for recovery, selection and reveal detection."""
        return sequence.remaining_horizon(
            self.config.timing.planner_dt_s, self.config.timing.horizon_steps,
            [self.config.vehicle.ax_min_m_s2, 0.0],
        )

    def _record_warm_output(self, output):
        """A published plan remains pending until actual matching input feedback."""
        if output.status != PlannerStatus.VALID:
            return
        identifier = output.diagnostics.get("execution_candidate_id")
        sequence = self.execution_history.pending.get(identifier)
        cost = output.diagnostics.get("selected_task_cost")
        if sequence is None or cost is None or not np.isfinite(cost):
            return
        self._warm_records[identifier] = {"sequence": sequence, "cost": float(cost)}
        # Mirror the bounded execution-history queue without losing the active
        # record when several later outputs were never applied.
        for key in list(self._warm_records):
            if (key not in self.execution_history.pending
                    and key != getattr(self.execution_history.active, "candidate_id", None)):
                self._warm_records.pop(key)

    def _synchronize_applied_warm(self):
        sequence = self.execution_history.active
        record = self._warm_records.get(getattr(sequence, "candidate_id", None))
        if record is None or sequence.applied_s <= 1e-10:
            self._warm_record = self._previous_plan = self._previous_cost = None
            self._warm_unavailable_reason = "no_applied_solution"
        elif sequence.deviation_s > 1e-9:
            self._warm_record = self._previous_plan = self._previous_cost = None
            self._warm_unavailable_reason = "applied_input_deviation"
        else:
            self._warm_record = record
            self._previous_plan = sequence.controls.copy()
            self._previous_cost = record["cost"]
            self._warm_unavailable_reason = None

    def _backup_proposal(self):
        backup = self._braking_backup
        if backup is None:
            return None
        controls, _ = self.retained_candidate_controls(None, backup)
        return controls

    def _store_backup(self, controls, observation, *, control_dt, braking=None):
        tail = np.empty((0, 2)) if braking is None else braking.controls
        dt = self.config.timing.planner_dt_s / ceil(
            self.config.timing.planner_dt_s
            / min(self.config.timing.simulator_dt_s, self.config.vehicle.integration_dt_s)
        )
        self._braking_backup = ExecutableSequence(
            0, np.asarray(controls).copy(), control_dt, np.asarray(tail).copy(), dt,
            "brake", observation.route, 0.0, observation.sim_time_s,
        )
        self._l1.setdefault("backup", {})["refreshed"] = True

    def on_plan_validated(self, observation, controls, verified):
        super().on_plan_validated(observation, controls, verified)
        if (verified.valid and verified.braking.stopped and len(controls)
                and np.all(controls[:, 0] <= 1e-9)
                and (controls[0, 0] < -1e-6 or self.validator.is_stopped(observation.state))):
            self._store_backup(controls, observation, control_dt=self.config.timing.planner_dt_s, braking=verified.braking)

    def notify_applied(self, command, start_time_s, duration_s, **kwargs):
        credited = super().notify_applied(command, start_time_s, duration_s, **kwargs)
        if self._braking_backup is not None:
            self._braking_backup.consume(command, duration_s)
        self._synchronize_applied_warm()
        return credited

    def notify_unobserved_input(self, start_time_s, duration_s):
        response_bound = super().notify_unobserved_input(start_time_s, duration_s)
        self._braking_backup = None
        self._synchronize_applied_warm()
        return response_bound

    def notify_discarded(self, output, reason, sim_time_s):
        super().notify_discarded(output, reason, sim_time_s)
        identifier = output.diagnostics.get("execution_candidate_id")
        self._warm_records.pop(identifier, None)
        self._synchronize_applied_warm()

    def _sample_quality_reset_reasons(self, previous, *, obstacles_observed):
        settings = self.reveal_config
        if previous is None or not previous["executed_stochastic"]:
            # Without executed stochastic work, there is no recovery evidence.
            return [], []
        low = []
        if previous["valid_fraction"] < settings.valid_fraction_threshold:
            low.append("valid_fraction")
        if previous["normalized_ess"] < settings.normalized_ess_threshold:
            low.append("ess_collapse")
        if settings.sample_quality_reset == "while_low":
            return low, []
        held = self._sample_quality_low_reasons
        self._sample_quality_low_reasons = tuple(low)
        if settings.sample_quality_reset == "on_degradation_without_obstacles" and obstacles_observed:
            return low, []
        return [reason for reason in low if reason not in held], [reason for reason in low if reason in held]

    def starting_centers(self, observation):
        centers = super().starting_centers(observation)
        settings = self.reveal_config
        if settings.dead_mode_reset_cycles:
            due = np.flatnonzero(self.dead_streak >= settings.dead_mode_reset_cycles)
            if len(due):
                from highway_mppi.modes import mode_centers
                analytic = mode_centers(observation, self.config)
                b = settings.dead_mode_blend
                centers[due] = (1 - b) * centers[due] + b * analytic[due]
                self.dead_streak[due] = 0
            self._l1["dead_mode_resets"] = [MODES[i] for i in due]
        # before_plan() has already credited implicit synchronous callers;
        # explicit callers arrive here with the input actually applied.
        self._synchronize_applied_warm()
        settings = self.reveal_config
        warm = {"evaluated": False, "current_cost": None, "previous_cost": self._previous_cost,
                "cost_ratio": None, "raw_cost_ratio": None, "valid": None}
        previous = self._previous_statistics
        obstacles_observed = any(actor.actor_id != ROUTE_END_OBSTACLE_ID for actor in observation.obstacles)
        reasons, suppressed = self._sample_quality_reset_reasons(previous, obstacles_observed=obstacles_observed)
        if self._previous_plan is not None and self._previous_cost is not None:
            reserve = (getattr(self.work_budget, "guard_reserve_s", .005)
                       + getattr(self.work_budget, "emission_reserve_s", .001)
                       + self.candidate_validation_estimate_s() + self.fallback_time_reserve_s(observation)
                       + self._warm_evaluation_estimate_s)
            if self._l1_deadline is not None and self._l1_deadline - self.clock() < reserve:
                warm["skipped_reason"] = "time_reserve"
            else:
                sequence = self._warm_record["sequence"]
                proposal, details = self.retained_candidate_controls(observation, sequence)
                controls = self.bounded_sequence(proposal)
                before = self.clock()
                states = self.model.rollout(observation.state, controls, self.config.timing.planner_dt_s)
                check = self.validator.trajectory(states, controls, observation.road, observation.obstacles)
                cost = float(trajectory_cost(states, controls, observation, self.previous_control,
                             self.config.timing.planner_dt_s, self.config.costs, self.config.vehicle))
                duration = self.clock() - before
                self._warm_evaluation_estimate_s = max(.0001, .8 * self._warm_evaluation_estimate_s, 1.35 * duration)
                ratio = 1 + (cost - self._previous_cost) / max(abs(self._previous_cost), settings.cost_floor)
                finite = bool(np.isfinite(cost) and np.isfinite(ratio))
                warm.update(evaluated=True, current_cost=cost if np.isfinite(cost) else None,
                            cost_ratio=ratio if finite else None,
                            raw_cost_ratio=cost / self._previous_cost if finite and abs(self._previous_cost) >= settings.cost_floor else None,
                            valid=bool(check.valid), elapsed_s=duration,
                            execution_candidate_id=sequence.candidate_id,
                            consumed_s=float(sequence.consumed_s),
                            horizon_steps=len(controls),
                            regridded_partial_hold=details["regridded_partial_hold"],
                            ratio_definition="1 + (current - previous) / max(abs(previous), cost_floor)")
                if not bool(check.valid) or not finite:
                    reasons.append("warm_start_invalid")
                if finite and ratio > settings.cost_ratio_threshold:
                    reasons.append("cost_jump")
        else:
            warm["skipped_reason"] = self._warm_unavailable_reason
        if reasons:
            # Neutral acceleration with the canonical route steering avoids an
            # abrupt steering discontinuity on curved observed roads.
            from highway_mppi.modes import mode_centers
            centers[0] = mode_centers(observation, self.config)[0]
            centers[0, :, 0] = 0.0
            self.widening_remaining = settings.widening_cycles
        self._l1.update(invalidated=bool(reasons), invalid=bool(reasons), reasons=reasons,
                        detector_previous_statistics=previous,
                        sample_quality_reset=settings.sample_quality_reset,
                        physical_obstacles_observed=obstacles_observed,
                        suppressed_sample_quality_reasons=suppressed,
                        warm_start=warm, widening_remaining=self.widening_remaining,
                        covariance_scale=settings.covariance_scale if self.widening_remaining else 1.0,
                        allocation_scores_before=self.allocation_scores.tolist())
        counts = self.mode_sample_counts(observation, self.config.planner.samples)
        self._l1["quotas"] = dict(zip(MODES, counts.tolist(), strict=True))
        # Neutral scores under the identical active modes and integer floors
        # isolate quota changes attributable to the learned ESS evidence.
        neutral = allocate_mode_counts(self.config.planner.samples, counts > 0, np.ones(len(MODES)),
                                       settings.min_mode_samples, settings.allocation_beta)
        self._l1["ess_quota_reallocated"] = not np.array_equal(counts, neutral)
        return centers

    def proposal_parameters(self, observation, centers):
        means, sigma = super().proposal_parameters(observation, centers)
        if self.widening_remaining:
            sigma = sigma * np.sqrt(self.reveal_config.covariance_scale)
        return means, sigma

    @staticmethod
    def _tempered_weights(log_weights, min_ess):
        """Normalized weights; if their ESS is below min_ess, flatten them by bisection on a
        temperature factor tau in [0, 1] (tau = 0 is uniform) until ESS reaches min_ess."""
        def weights(tau):
            z = tau * (log_weights - np.max(log_weights))
            w = np.exp(z)
            return w / w.sum()

        w = weights(1.0)
        target = min(float(min_ess), float(len(log_weights)))
        if target <= 1.0 or 1.0 / np.sum(w ** 2) >= target:
            return w, 1.0
        lo, hi = 0.0, 1.0
        for _ in range(30):
            mid = 0.5 * (lo + hi)
            if 1.0 / np.sum(weights(mid) ** 2) >= target:
                lo = mid
            else:
                hi = mid
        return weights(lo), lo

    def _clamp_lateral_centre(self, controls, observation, ay_max):
        """Clip the steering angle a centre commands to the lateral-acceleration margin."""
        v = self.config.vehicle
        dt = self.config.timing.planner_dt_s
        speed = max(float(observation.state[3]), 1.0)
        cap = min(v.steering_max_rad, float(np.arctan((v.lf_m + v.lr_m) * ay_max / speed ** 2)))
        delta0 = float(observation.state[6])
        delta = np.clip(delta0 + np.cumsum(controls[:, 1]) * dt, -cap, cap)
        out = controls.copy()
        out[:, 1] = np.clip(np.diff(np.concatenate([[delta0], delta])) / dt,
                            -v.steering_rate_max_rad_s, v.steering_rate_max_rad_s)
        return out, cap

    def update_from_executed(self, centers, batches):
        settings = self.reveal_config
        if not (settings.mode_update_min_ess or settings.lateral_center_ay_m_s2) or not batches:
            return super().update_from_executed(centers, batches)
        updated = centers.copy()
        raw = np.concatenate([batch["raw"] for batch in batches])
        ids = np.concatenate([batch["ids"] for batch in batches])
        valid = np.concatenate([batch["valid"] for batch in batches])
        deterministic = np.concatenate([batch["deterministic"] for batch in batches])
        log_weights = np.concatenate([batch["log_weights"] for batch in batches])
        margin = {"tempered": {}, "lateral_clamped": {}}
        for index, mode in enumerate(MODES):
            eligible = (ids == index) & valid & ~deterministic
            if eligible.any():
                w, tau = self._tempered_weights(log_weights[eligible], settings.mode_update_min_ess)
                if tau < 1.0:
                    margin["tempered"][mode] = round(float(tau), 4)
                rate = self.config.planner.update_rate
                updated[index] = (1 - rate) * centers[index] + rate * np.einsum("k,ktd->td", w, raw[eligible])
        observation = getattr(self, "_cycle_observation", None)
        if settings.lateral_center_ay_m_s2 and observation is not None:
            for index in (MODES.index("left"), MODES.index("right")):
                clamped, cap = self._clamp_lateral_centre(updated[index], observation,
                                                          settings.lateral_center_ay_m_s2)
                if not np.allclose(clamped, updated[index]):
                    margin["lateral_clamped"][MODES[index]] = round(cap, 4)
                updated[index] = clamped
        if hasattr(self, "_l1"):
            self._l1["centre_margin"] = margin
        return updated

    def mode_sample_counts(self, observation, samples):
        settings = self.reveal_config
        scores = self.allocation_scores if settings.ess_quota_enabled else np.ones(len(MODES))
        return allocate_mode_counts(samples, active_modes(observation, self.config), scores,
                                    minimum=settings.min_mode_samples, beta=settings.allocation_beta)

    def stream_order(self, stream, excluded):
        # CPU50 may only execute a prefix of K. Spend the exploration floor
        # first, round-robin, then distribute the rest by the ESS quotas.
        ids = stream["ids"]
        charged = np.zeros(len(ids), dtype=bool)
        charged[excluded] = True
        floor = self.reveal_config.min_mode_samples
        first = []
        for mode in range(len(MODES)):
            members = ids == mode
            needed = max(0, floor - np.count_nonzero(charged & members))
            floor_rows = np.flatnonzero(~charged & members)[:needed]
            first.extend((rank, mode, int(row)) for rank, row in enumerate(floor_rows))
        prefix = [row for _, _, row in sorted(first)]
        suffix = balanced_mode_order(ids, [*excluded, *prefix])
        return np.concatenate((np.asarray(prefix, dtype=int), suffix))

    def schedule_direct_proofs(self, proposals, validations_used):
        # A retained plan and all direct seeds can otherwise exhaust every
        # proof slot before a single adaptively sampled plan is considered.
        backup = self._l1_backup_candidate
        others = [candidate for candidate in proposals if candidate is not backup]
        if self.max_final_validations is None:
            self._deferred_seeds = []
            return [backup, *others]
        slots = self.max_final_validations - self.reserved_stop_validations - validations_used
        extra = max(0, slots - 2)  # one backup proof, one sampled proof
        # At a crawl the only observed clear side can otherwise go hundreds
        # of ticks without its accelerating escape ever getting a stop proof.
        # Share the last contested slot across ticks with adaptive candidates.
        contested = slots == 2 and others and others[0].get("observed_only_open_side")
        self._last_slot_used_for_escape = bool(contested and not self._last_slot_used_for_escape)
        if self._last_slot_used_for_escape:
            extra = 1
        self._deferred_seeds = others[extra:]
        return [backup, *others[:extra]]

    def _braking_candidate(self, observation, centers):
        backup = self._backup_proposal()
        if backup is None:
            controls = np.zeros_like(centers[0])
            controls[:, 0] = self.config.vehicle.ax_min_m_s2
            dt = self.config.timing.planner_dt_s
            rate = self.config.vehicle.steering_rate_max_rad_s
            times = np.arange(len(controls) + 1) * dt
            steering = np.sign(observation.state[6]) * np.maximum(abs(observation.state[6]) - rate * times, 0.0)
            controls[:, 1] = np.diff(steering) / dt
            label = "l1_braking_seed"
        else:
            controls, label = backup, "l1_braking_backup"
        return {"mode": "brake", "controls": controls, "label": label}

    def direct_candidate_seeds(self, observation, centers, *, hazard, incumbent_available):
        proposals = super().direct_candidate_seeds(observation, centers, hazard=hazard,
                                                   incumbent_available=incumbent_available)
        backup = self._braking_candidate(observation, centers)
        self._l1_backup_candidate = backup
        self._l1["backup"].update(offered=True, source=backup["label"])
        # Preserve both B1 escape proposals. The common proof cap can refuse
        # later work; the backup also occupies an ordinary brake stream slot.
        return [*proposals, backup]

    def prepare_stream(self, observation, centers, samples):
        stream = super().prepare_stream(observation, centers, samples)
        # Deferred direct proposals remain available in their own mode. Most
        # are already deterministic rows (e.g. the two lateral escape seeds).
        for seed in getattr(self, "_deferred_seeds", []):
            members = stream["ids"] == MODES.index(seed["mode"])
            fixed = np.flatnonzero(members & stream["deterministic"])
            bounded = self.bounded_sequence(seed["controls"])
            if any(np.array_equal(stream["controls"][i], bounded) for i in fixed):
                continue
            free = np.flatnonzero(members & ~stream["deterministic"])
            if len(free):
                row = int(free[0])
                stream["raw"][row] = seed["controls"]
                stream["controls"][row] = bounded
                stream["deterministic"][row] = True
                stream["seed_labels"][row] = seed["label"]
        backup = getattr(self, "_l1_backup_candidate", None)
        if backup is None:
            backup = self._braking_candidate(observation, centers)
        rows = np.flatnonzero(stream["ids"] == MODES.index("brake"))
        if len(rows):
            # Keep the canonical braking seed and replace one stochastic slot.
            row = int(rows[min(1, len(rows) - 1)])
            stream["raw"][row] = backup["controls"]
            stream["controls"][row] = self.bounded_sequence(backup["controls"])
            stream["deterministic"][row] = True
            stream["seed_labels"][row] = backup["label"]
        return stream

    def plan(self, observation):
        started = self._cycle[0] if self._cycle is not None else self.clock()
        deadline = self._cycle[1] if self._cycle is not None else None
        if deadline is None:
            seconds = self.work_budget.seconds if self.work_budget is not None else self.config.planner.deadline_s
            deadline = None if seconds is None else started + seconds
        self._l1_deadline = None if self.admission_mode == "fixed_rollouts" else deadline
        self._l1_backup_candidate = None
        self._l1 = {"invalidated": False, "invalid": False, "reasons": [],
                    "warm_start": {"evaluated": False},
                    "backup": {"available": self._braking_backup is not None, "refreshed": False, "offered": False}}
        history = self.execution_history
        if not history.explicit_feedback and history.last_output is not None and self._braking_backup is not None:
            self._braking_backup.consume(history.last_output.command,
                                         max(0.0, observation.sim_time_s - history.last_observation_time_s))
        self._cycle_observation = observation
        output = super().plan(observation)
        self._record_warm_output(output)
        statistics = output.diagnostics.get("sampling_statistics")
        if statistics is None:
            statistics = sample_statistics(())
        smoothing = self.reveal_config.score_smoothing
        metric = self.reveal_config.ess_quota_metric
        # With equal weights, raw ESS increases with the previous allocation.
        key = "ess" if metric == "raw_ess" else "normalized_ess"
        for index, mode in enumerate(MODES):
            evidence = statistics["modes"][mode]
            if evidence["executed"]:
                # executed but nothing survived -> one more dead cycle; any survivor clears it
                self.dead_streak[index] = self.dead_streak[index] + 1 if evidence["valid"] == 0 else 0
            if evidence["executed"]:
                self.allocation_scores[index] = (
                    (1 - smoothing) * self.allocation_scores[index] + smoothing * evidence[key]
                )
        self._previous_statistics = statistics
        self._l1.update(statistics=statistics, valid_sample_fraction=statistics["valid_fraction"],
                        ess_quota_metric=metric,
                        allocation_scores_after=self.allocation_scores.tolist(),
                        warm_start_rollouts=int(self._l1["warm_start"].get("evaluated", False)))
        # Detection reevaluates a single existing plan, separately from K new
        # proposal slots. Both this work and bookkeeping use the cycle clock.
        coarse_rollouts = output.diagnostics.get("total_coarse_rollouts_executed",
                                                 output.diagnostics.get("coarse_rollouts_executed", 0))
        self._l1["total_coarse_rollouts_including_warm_start"] = (
            coarse_rollouts + self._l1["warm_start_rollouts"])
        candidate = self._l1_backup_candidate
        fingerprint = (None if candidate is None else
                       sha256(self.bounded_sequence(candidate["controls"]).tobytes()).hexdigest())
        # Identical inputs can have been accepted under the canonical brake or
        # retained label. Track the current proof by inputs and maneuver, not
        # by a label that the duplicate-candidate guard may never emit.
        proofs = [row for row in output.diagnostics.get("candidate_validation_order", [])
                  if row["mode"] == "brake" and row["controls_sha256"] == fingerprint]
        admitted = any(row.get("validation_started") or row.get("common_validation_valid") for row in proofs)
        selected_backup = bool(output.status == PlannerStatus.VALID
                               and output.diagnostics.get("selected_mode") == "brake"
                               and sha256(np.asarray(output.controls).tobytes()).hexdigest() == fingerprint)
        self._l1["backup"].update(validation_admitted=bool(admitted),
                                  freshly_verified=any(row.get("accepted", False) for row in proofs),
                                  selected=selected_backup)
        if output.stop_verified and len(output.controls):
            self._store_backup(output.controls, observation, control_dt=output.prediction_dt_s)
        if self.widening_remaining:
            self.widening_remaining -= 1
        output.diagnostics.update(planner_variant="L1_reveal_aware", l1=self._l1)
        if "carla_proposal_profile" in output.diagnostics:
            output.diagnostics["carla_proposal_profile"] = "L1_adaptive_quota_carla"
        now = self.clock()
        elapsed = now - started
        if self._l1_deadline is not None and now > self._l1_deadline and output.status != PlannerStatus.DEADLINE_EXCEEDED:
            self.notify_discarded(output, "l1_bookkeeping_deadline", observation.sim_time_s)
            command = self.validator.brake_control(observation.state)
            output = replace(output, command=command, controls=np.empty((0, 2)), predicted_states=np.empty((0, 7)),
                             status=PlannerStatus.DEADLINE_EXCEEDED, fallback=True, stop_verified=False)
            output.diagnostics.update(reason="deadline", selected_mode="brake", terminal_stop_verified=False,
                                      bounded_emergency_brake_only=True, l1_bookkeeping_deadline=True)
            self.previous_control = command.copy()
            self._l1["backup"]["selected"] = False
        output.diagnostics.update(command_ready_elapsed_s=elapsed, command_return_elapsed_s=elapsed,
                                  complete_return_elapsed_s=elapsed)
        stages = output.diagnostics.get("host_stage_timing")
        if stages is not None:
            extra = max(0.0, elapsed - output.compute_time_s)
            stages["l1_bookkeeping_s"] = extra
            stages["planner_total_s"] += extra
        output = replace(output, generated_at_s=now, compute_time_s=elapsed)
        self.execution_history.emitted(output, observation)
        return output

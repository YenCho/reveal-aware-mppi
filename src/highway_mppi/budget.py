"""Admission control for atomic CPU work; this is not a preemptive watchdog."""

from collections import Counter
from math import isfinite
from time import perf_counter


class WorkBudgetExceeded(RuntimeError):
    pass


class WorkBudget:
    """Reserve guard/emission time and cap actual dense verification work.

    Each rollout/verification remains atomic. Its overrun is measured, never
    relabelled as on-time. The admission estimate is updated between calls.
    """

    def __init__(
        self,
        seconds=0.05,
        *,
        guard_reserve_s=0.005,
        emission_reserve_s=0.001,
        max_final_validations=4,
        reserved_stop_validations=0,
        initial_validation_s=0.001,
        initial_rollout_s=0.015,
    ):
        if not all(
            isfinite(value)
            for value in (
                seconds,
                guard_reserve_s,
                emission_reserve_s,
                initial_validation_s,
                initial_rollout_s,
            )
        ):
            raise ValueError("budget and estimates must be finite")
        if seconds <= 0 or guard_reserve_s < 0 or emission_reserve_s < 0:
            raise ValueError("invalid time budget/reserves")
        if max_final_validations < 1 or min(initial_validation_s, initial_rollout_s) < 0:
            raise ValueError("invalid work limits")
        if (
            not isinstance(reserved_stop_validations, int)
            or isinstance(reserved_stop_validations, bool)
            or not 0 <= reserved_stop_validations <= max_final_validations
        ):
            raise ValueError("invalid reserved stop validation limit")
        self.seconds = seconds
        self.guard_reserve_s = guard_reserve_s
        self.emission_reserve_s = emission_reserve_s
        self.max_final_validations = max_final_validations
        self.reserved_stop_validations = reserved_stop_validations
        self.estimate = initial_validation_s
        self.rollout_estimate = initial_rollout_s
        self.idle_rollout_denials = 0
        self.begin(perf_counter(), perf_counter)

    def begin(self, started, clock=perf_counter):
        self.started, self.clock = started, clock
        self.counts, self.denials = Counter(), Counter()
        self.validation_s = 0.0
        self.atomic_overruns = 0
        self.rollout_work_started = 0
        self.last_validation_denial = None

    def remaining(self):
        return self.seconds - (self.clock() - self.started)

    def permit_rollout(self):
        permitted = self.remaining() >= (
            self.guard_reserve_s + self.emission_reserve_s + self.estimate + self.rollout_estimate
        )
        if not permitted:
            self.denials["rollout_time"] += 1
            self.idle_rollout_denials += 1
            if self.idle_rollout_denials >= 3:
                # An outlier must not disable search forever after the vehicle
                # changes state. Age stale estimates; a fresh atomic overrun is
                # still reported and never certified as meeting the deadline.
                self.rollout_estimate *= 0.9
                self.denials["stale_rollout_estimate_aged"] += 1
        else:
            self.idle_rollout_denials = 0
            self.rollout_work_started += 1
        return permitted

    def after_rollout(self, elapsed):
        self.rollout_estimate = max(0.0001, 0.7 * self.rollout_estimate + 0.3 * elapsed)
        if self.remaining() < self.guard_reserve_s + self.emission_reserve_s:
            self.atomic_overruns += 1

    def permit_validation(self, kind="new", *, estimated_work_s=None):
        self.last_validation_denial = None
        count = sum(self.counts.values())
        if count >= self.max_final_validations:
            self.denials[f"{kind}_work_limit"] += 1
            self.last_validation_denial = "validation_work_limit"
            return False
        candidate_count = count - self.counts["fallback"]
        if kind != "fallback" and candidate_count >= (
            self.max_final_validations - self.reserved_stop_validations
        ):
            self.denials[f"{kind}_reserved_stop_slot"] += 1
            self.last_validation_denial = "reserved_stop_validation_slot"
            return False
        estimate = self.estimate if estimated_work_s is None else estimated_work_s
        if self.remaining() < self.guard_reserve_s + self.emission_reserve_s + estimate:
            self.denials[f"{kind}_time_reserve"] += 1
            self.last_validation_denial = "time_reserve"
            return False
        self.counts[kind] += 1
        return True

    def after_validation(self, kind, elapsed, *, update_estimate=True):
        self.validation_s += elapsed
        if update_estimate:
            self.estimate = max(0.0001, 0.7 * self.estimate + 0.3 * elapsed)
        if self.remaining() < self.guard_reserve_s + self.emission_reserve_s:
            self.atomic_overruns += 1

    def diagnostics(self):
        return {
            "kind": "atomic_work_admission_and_dense_call_limit",
            "budget_s": self.seconds,
            "guard_reserve_s": self.guard_reserve_s,
            "emission_reserve_s": self.emission_reserve_s,
            "maximum_final_validations": self.max_final_validations,
            "reserved_stop_validations": self.reserved_stop_validations,
            "maximum_candidate_validations": (
                self.max_final_validations - self.reserved_stop_validations
            ),
            "validation_work_started": dict(self.counts),
            "work_denied": dict(self.denials),
            "validation_elapsed_s": self.validation_s,
            "validation_estimate_s": self.estimate,
            "rollout_estimate_s": self.rollout_estimate,
            "rollout_work_started": self.rollout_work_started,
            "atomic_overruns": self.atomic_overruns,
            "preemptive": False,
        }

"""Executable inputs retained independently of MPPI's search distribution.

A certificate supplies recovery inputs, never a reusable safety verdict. Progress
is credited only for an actually applied, matching input. Delayed holds and brake
substitutions therefore cannot consume unexecuted parts of an avoidance plan.
"""

from dataclasses import dataclass, field

import numpy as np


@dataclass
class ExecutableSequence:
    candidate_id: int
    controls: np.ndarray
    control_dt_s: float
    braking_controls: np.ndarray
    braking_dt_s: float
    mode: str
    route: object
    lane_offset_m: float
    observation_time_s: float
    consumed_s: float = 0.0
    applied_s: float = 0.0
    deviation_s: float = 0.0
    actual_start_time_s: float | None = None
    actual_end_time_s: float | None = None
    actual_intervals: list = field(default_factory=list)
    control_durations_s: np.ndarray | None = None
    # End of controls derived from the original learned proposal, measured
    # from this sequence's start. Fresh proof tails and stop holds are common.
    learned_input_end_s: float = 0.0

    def _schedule(self):
        main = (
            np.full(len(self.controls), self.control_dt_s)
            if self.control_durations_s is None
            else self.control_durations_s
        )
        tail = np.full(len(self.braking_controls), self.braking_dt_s)
        return np.concatenate((self.controls, self.braking_controls)), np.r_[main, tail]

    def consume(self, command, duration_s):
        controls, durations = self._schedule()
        ends = np.cumsum(durations)
        remaining = float(duration_s)
        credited = 0.0
        while remaining > 1e-10:
            index = int(np.searchsorted(ends, self.consumed_s + 1e-10, side="right"))
            if index >= len(controls) or not np.allclose(
                command, controls[index], rtol=0, atol=1e-9
            ):
                break
            used = min(remaining, float(ends[index] - self.consumed_s))
            self.consumed_s += used
            credited += used
            remaining -= used
        self.applied_s += float(duration_s)
        self.deviation_s += remaining
        return credited

    def remaining(self, planner_dt_s):
        """Re-grid unexecuted inputs for a full next command hold, without zeros.

        Inside the nominal horizon only its suffix is returned; the common
        validator computes a *fresh* braking extension. Once that horizon is
        exhausted the previously certified braking inputs remain recoverable.
        Partial holds shift the grid, which is an input proposal requiring a new
        dense proof, including the slightly extended final hold.
        """
        main_durations = (
            np.full(len(self.controls), self.control_dt_s)
            if self.control_durations_s is None
            else self.control_durations_s
        )
        horizon = float(main_durations.sum())
        if self.consumed_s < horizon - 1e-9:
            controls = self.controls
            source_dt = self.control_dt_s
            source_durations = main_durations
            consumed = self.consumed_s
            source = "selected_horizon"
        else:
            controls = self.braking_controls
            source_dt = self.braking_dt_s
            source_durations = np.full(len(controls), source_dt)
            consumed = self.consumed_s - horizon
            source = "certified_braking_inputs"
        available = float(source_durations.sum()) - consumed
        if available <= 1e-9:
            return np.empty((0, 2)), {"reason": "executable_sequence_exhausted"}
        count = int(np.ceil(available / planner_dt_s - 1e-9))
        times = consumed + np.arange(count) * planner_dt_s
        indices = np.minimum(
            np.searchsorted(np.cumsum(source_durations), times + 1e-9, side="right"),
            len(controls) - 1,
        )
        return controls[indices].copy(), {
            "reason": None,
            "source": source,
            "remaining_controls": count,
            "consumed_s": float(self.consumed_s),
            "actually_applied_s": float(self.applied_s),
            "deviating_input_s": float(self.deviation_s),
            "regridded_partial_hold": bool(
                abs(consumed / source_dt - round(consumed / source_dt)) > 1e-7
            ),
            "zero_padding": False,
        }

    def remaining_horizon(self, planner_dt_s, horizon_steps, terminal_control):
        """Propose a fixed horizon from actual progress, then braking and hold.

        The old schedule supplies inputs only. Re-gridding partial holds and
        extending a stopped terminal hold both require a fresh current-state
        proof before this proposal can be applied.
        """
        controls, durations = self._schedule()
        hold = np.asarray(terminal_control, dtype=float)
        if (type(horizon_steps) is not int or horizon_steps < 1
                or not np.isfinite(planner_dt_s) or planner_dt_s <= 0
                or hold.shape != (2,) or not np.isfinite(hold).all()):
            raise ValueError("fixed horizon requires positive timing and a finite terminal input")
        times = self.consumed_s + np.arange(horizon_steps) * planner_dt_s
        result = np.broadcast_to(hold, (horizon_steps, 2)).copy()
        ends = np.cumsum(durations)
        if len(controls):
            indices = np.searchsorted(ends, times + 1e-9, side="right")
            inside = indices < len(controls)
            result[inside] = controls[indices[inside]]
        else:
            inside = np.zeros(horizon_steps, dtype=bool)
        return result, {
            "reason": None,
            "source": "selected_horizon_and_braking_tail",
            "remaining_controls": horizon_steps,
            "consumed_s": float(self.consumed_s),
            "actually_applied_s": float(self.applied_s),
            "deviating_input_s": float(self.deviation_s),
            "regridded_partial_hold": bool(
                abs(self.consumed_s / planner_dt_s - round(self.consumed_s / planner_dt_s)) > 1e-7),
            "terminal_hold_rows": int((~inside).sum()),
            "fixed_horizon": True,
            "zero_padding": False,
        }

    def remaining_timed(self):
        """Recover exact unexecuted boundaries without extending a partial hold.

        The nominal suffix is returned while any nominal input remains. After
        it is consumed, the old braking inputs remain proposals for recovery;
        the caller must recompute their stopping extension in the current scene.
        This read-only query does not consume actual execution time.
        """
        main_durations = (
            np.full(len(self.controls), self.control_dt_s)
            if self.control_durations_s is None
            else self.control_durations_s
        )
        horizon = float(main_durations.sum())
        if self.consumed_s < horizon - 1e-9:
            controls = self.controls
            source_dt = self.control_dt_s
            source_durations = main_durations
            consumed = self.consumed_s
            source = "selected_horizon"
        else:
            controls = self.braking_controls
            source_dt = self.braking_dt_s
            source_durations = np.full(len(controls), source_dt)
            consumed = self.consumed_s - horizon
            source = "certified_braking_inputs"
        ends = np.cumsum(source_durations)
        index = int(np.searchsorted(ends, consumed + 1e-10, side="right"))
        if index >= len(controls):
            return (
                np.empty((0, 2)),
                np.empty(0),
                {"reason": "executable_sequence_exhausted"},
            )
        remaining = controls[index:].copy()
        durations = source_durations[index:].copy()
        durations[0] = float(ends[index] - consumed)
        return (
            remaining,
            durations,
            {
                "reason": None,
                "source": source,
                "remaining_controls": len(remaining),
                "consumed_s": float(self.consumed_s),
                "actually_applied_s": float(self.applied_s),
                "deviating_input_s": float(self.deviation_s),
                "first_duration_s": float(durations[0]),
                "regridded_partial_hold": False,
                "zero_padding": False,
            },
        )


class ExecutionHistory:
    """Explicit world-tick feedback, with a documented synchronous-only fallback."""

    def __init__(self):
        self.active = None
        self.pending = {}
        self.next_id = 1
        self.explicit_feedback = False
        self.last_output = None
        self.last_observation_time_s = None
        self.events = []

    def register(
        self, controls, verified, observation, mode, control_dt_s, braking_dt_s, *, durations_s=None
    ):
        return self._register(controls, verified.braking.controls, observation, mode,
                              control_dt_s, braking_dt_s, durations_s=durations_s)

    def register_stop(self, proof, observation, integration_dt_s):
        """Retain the complete, already integrated schedule of a verified stop."""
        return self._register(proof.controls, np.empty((0, 2)), observation, "brake",
                              integration_dt_s, integration_dt_s)

    def _register(
        self, controls, braking_controls, observation, mode, control_dt_s, braking_dt_s, *, durations_s=None
    ):
        if durations_s is not None:
            durations_s = np.asarray(durations_s, dtype=float)
            if (
                durations_s.shape != (len(controls),)
                or not np.isfinite(durations_s).all()
                or (durations_s <= 0).any()
            ):
                raise ValueError("exact control durations must be finite positive [N]")
        candidate_id = self.next_id
        self.next_id += 1
        sequence = ExecutableSequence(
            candidate_id,
            np.asarray(controls).copy(),
            control_dt_s,
            np.asarray(braking_controls).copy(),
            braking_dt_s,
            mode,
            observation.route,
            {"keep": 0, "brake": 0, "left": 1, "right": -1}[mode] * observation.road.lane_width,
            observation.sim_time_s,
            control_durations_s=None if durations_s is None else durations_s.copy(),
        )
        self.pending[candidate_id] = sequence
        # Outputs that were never applied cannot be selected as recovery plans.
        if len(self.pending) > 64:
            self.pending.pop(next(iter(self.pending)))
        return candidate_id

    def applied(
        self, command, start_time_s, duration_s, *, output=None, source="selected", implicit=False
    ):
        if not np.isfinite([start_time_s, duration_s]).all() or duration_s < 0:
            raise ValueError("applied input times must be finite with nonnegative duration")
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("applied command must be finite [2]")
        self.explicit_feedback |= not implicit
        identifier = None if output is None else output.diagnostics.get("execution_candidate_id")
        if identifier in self.pending:
            candidate = self.pending[identifier]
            # A pending output is activated only when its own first input was
            # applied. A braking replacement does not activate that output.
            if np.allclose(command, candidate.controls[0], rtol=0, atol=1e-9):
                self.active = self.pending.pop(identifier)
        credited = 0.0
        if self.active is not None:
            credited = self.active.consume(command, duration_s)
            if duration_s > 0:
                if self.active.actual_start_time_s is None:
                    self.active.actual_start_time_s = float(start_time_s)
                self.active.actual_end_time_s = float(start_time_s + duration_s)
                self.active.actual_intervals.append(
                    {
                        "start_time_s": float(start_time_s),
                        "end_time_s": float(start_time_s + duration_s),
                        "duration_s": float(duration_s),
                        "command": command.tolist(),
                        "source": source,
                        "credited_s": float(credited),
                    }
                )
        if output is not None and identifier == getattr(self.active, "candidate_id", None):
            output.diagnostics["executable_actually_applied"] = True
            if output.diagnostics.get("selected") == "retained_executable":
                output.diagnostics["retained_actually_applied"] = True
        if duration_s - credited > 1e-9:
            self.events.append(
                {
                    "event": "execution_deviation",
                    "time_s": float(start_time_s),
                    "source": source,
                    "credited_s": credited,
                    "duration_s": float(duration_s),
                }
            )
        return credited

    def discarded(self, output, reason, sim_time_s):
        identifier = output.diagnostics.get("execution_candidate_id")
        unapplied = identifier in self.pending
        self.pending.pop(identifier, None)
        output.diagnostics["execution_discard_reason"] = reason
        self.events.append(
            {
                "event": "output_discarded",
                "time_s": float(sim_time_s),
                "candidate_id": identifier,
                "reason": reason,
                "unapplied": unapplied,
            }
        )

    def before_plan(self, observation):
        # Old synchronous callers apply one emitted input until the next call.
        # Delay/async runners must call applied(), even when holding an input.
        if not self.explicit_feedback and self.last_output is not None:
            elapsed = observation.sim_time_s - self.last_observation_time_s
            if elapsed < -1e-9:
                raise ValueError("observation times must be monotonic")
            self.applied(
                self.last_output.command,
                self.last_observation_time_s,
                max(elapsed, 0),
                output=self.last_output,
                source="assumed_synchronous_hold",
                implicit=True,
            )
        events, self.events = self.events, []
        return events

    def emitted(self, output, observation):
        self.last_output = output
        self.last_observation_time_s = observation.sim_time_s

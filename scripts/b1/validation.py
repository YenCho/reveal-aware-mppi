"""CARLA road geometry and a second stopping proof with slower brake response."""

from contextlib import nullcontext
from dataclasses import replace
from math import ceil

import numpy as np

from highway_mppi.config import CarlaBrakingResponse
from highway_mppi.dynamics import BicycleModel
from highway_mppi.validation import RoadProfileValidator, Validator


_HISTORY_TIME_TOLERANCE_S = 1e-8


def _path_rejection(validator, stage, states, controls, road, obstacles, dt, *, elapsed=0.0):
    """Explain a failed dense path without changing its proof or its tolerances."""
    result = validator.trajectory(states, controls, road, obstacles, dt)
    if result.valid:
        return {"stage": stage, "reasons": ["did_not_reach_rest"]}

    # A prefix is invalid as soon as any swept interval fails. Keep the
    # original obstacle clock, including when the failed path is a tail.
    lo, hi = 0, len(controls)
    while lo < hi:
        mid = (lo + hi) // 2
        if validator.trajectory(states[:mid + 1], controls[:mid], road, obstacles, dt).valid:
            lo = mid + 1
        else:
            hi = mid
    first = validator.trajectory(states[:lo + 1], controls[:lo], road, obstacles, dt)
    reasons = [name for name, failed in (("collision", first.collision), ("road_departure", first.road_departure),
               ("nonfinite", not first.finite), ("actuator_limits", not first.actuator_ok)) if failed]
    clock = [elapsed + max(0, lo - 1) * dt, elapsed + lo * dt]
    evidence = {"stage": stage, "reasons": reasons, "first_invalid_interval_s": clock}
    if np.isfinite(states[lo]).all():
        evidence["interval_end_state"] = states[lo].tolist()
        if first.road_departure:
            x, y, yaw = states[lo, :3]
            length, width = validator.vehicle.length_m, validator.vehicle.width_m
            c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
            half_x = (length * c + width * s) / 2
            half_y = (length * s + width * c) / 2
            lower, upper = validator.swept_road_bounds(x, half_x, road)
            evidence["sampled_road_clearance_m"] = float(min(y - half_y - lower, upper - y - half_y))
    return evidence


class CarlaValidator(RoadProfileValidator):
    """Require both the nominal executable proof and the brake-response proof.

    Only the second prediction credits weaker and delayed deceleration. Its
    inputs never reach the actuator, the sampling cost or execution history.
    """

    _slow_validator_type = RoadProfileValidator

    def __init__(self, model, timing, validation, *, braking_response=None):
        super().__init__(model, timing, validation)
        self.response = CarlaBrakingResponse() if braking_response is None else braking_response
        weak_limit = max(self.vehicle.ax_min_m_s2, -self.response.deceleration_m_s2)
        weak_vehicle = replace(self.vehicle, ax_min_m_s2=weak_limit)
        weak_model = BicycleModel(weak_vehicle, cpu_kernel=model.kernel_name)
        self._slow = self._slow_validator_type(weak_model, timing, validation)
        steps = ceil(timing.planner_dt_s / min(timing.simulator_dt_s, self.vehicle.integration_dt_s))
        self._brake_dt = timing.planner_dt_s / steps
        self._applied = []

    def notify_applied(self, command, start_time_s, duration_s):
        """Keep actual held inputs over the response window, including partial holds."""
        command = np.asarray(command, dtype=float)
        end = start_time_s + duration_s
        if (command.shape != (2,) or not np.isfinite(command).all()
                or not np.isfinite([start_time_s, duration_s, end]).all() or duration_s < 0):
            raise ValueError("Expected a finite applied input and nonnegative hold duration")
        if not duration_s:
            return
        cutoff = end - self.response.delay_s
        # Replace overlapping feedback and treat any unobserved gap as coasting.
        history = [(start, min(stop, start_time_s), ax) for start, stop, ax in self._applied
                   if start < start_time_s and min(stop, start_time_s) > cutoff]
        if history and history[-1][1] < start_time_s:
            start, stop, ax = history[-1]
            if start_time_s - stop <= _HISTORY_TIME_TOLERANCE_S:
                history[-1] = (start, start_time_s, ax)
            else:
                history.append((stop, start_time_s, 0.0))
        history.append((start_time_s, end, float(command[0])))
        self._applied = history

    def restore_applied_history(self, history, now):
        """Restore one snapshot's relative-time holds without inheriting another row."""
        self._applied = []
        previous = np.zeros(2)
        if history is None:
            return previous  # Missing inputs use coasting, as does an online cold start.
        if not history:
            raise ValueError("recorded applied_history must include a hold ending at the snapshot")
        end_offset = None
        for hold in history:
            offset, duration = float(hold["start_offset_s"]), float(hold["duration_s"])
            if (duration <= 0 or offset + duration > _HISTORY_TIME_TOLERANCE_S or
                    (end_offset is not None and abs(offset - end_offset) > _HISTORY_TIME_TOLERANCE_S)):
                raise ValueError("applied_history must contain contiguous past holds")
            previous = np.asarray(hold["control"], dtype=float)
            self.notify_applied(previous, now + offset, duration)
            end_offset = offset + duration
        if abs(end_offset) > _HISTORY_TIME_TOLERANCE_S:
            raise ValueError("applied_history must end at the snapshot")
        return previous

    def _achieved_inputs(self, requested, dt):
        """Apply increases immediately; reductions must clear the preceding delay window."""
        result = requested.copy()
        count = len(result)
        delay = self.response.delay_s
        previous_steps = min(count - 1, ceil(delay / dt - 1e-10))
        if previous_steps > 0:
            padded = np.pad(requested[:, 0], (previous_steps, 0), constant_values=-np.inf)
            windows = np.lib.stride_tricks.sliding_window_view(padded, previous_steps + 1)
            result[:, 0] = windows.max(axis=1)
        history = self._applied
        now = history[-1][1] if history else 0.0
        first_known = history[0][0] if history else now
        # A past hold ending at t can still affect step k while k*dt < t + delay.
        for stop, ax in [(first_known, 0.0), *((stop, ax) for _, stop, ax in history)]:
            steps = min(count, max(0, ceil((stop - now + delay) / dt - 1e-10)))
            result[:steps, 0] = np.maximum(result[:steps, 0], ax)
        result[:, 0] = np.maximum(result[:, 0], self._slow.vehicle.ax_min_m_s2)
        return result

    def _response_safe(self, nominal_states, dense_controls, dt, road, obstacles, budget, paths=None):
        self._record("braking_response_checks")
        with (budget.section("braking_response") if budget else nullcontext()):
            safe = self._check_response(nominal_states, dense_controls, dt, road, obstacles, budget, paths)
        if not safe:
            self._record("braking_response_rejections")
        return safe

    def _check_response(self, nominal_states, dense_controls, dt, road, obstacles, budget, paths, *, rejection=None):
        # Include the switch to maximum braking in the same response window as
        # the horizon. End on a planner hold boundary before the steady brake
        # kernel takes over. Steering centering follows the nominal brake law.
        plan_dt = self.timing.planner_dt_s
        max_time = self.config.braking_max_time_s
        transition_time = min(max_time, ceil(self.response.delay_s / plan_dt) * plan_dt)
        steps = ceil(transition_time / dt - 1e-10)
        steering = nominal_states[-1, 6]
        times = np.arange(steps + 1) * dt
        boundaries = np.arange(ceil(steps * dt / plan_dt) + 1) * plan_dt
        angles = np.sign(steering) * np.maximum(
            abs(steering) - self.vehicle.steering_rate_max_rad_s * boundaries, 0.0)
        transient = np.empty((steps, 2))
        transient[:, 0] = self.vehicle.ax_min_m_s2
        transient[:, 1] = np.diff(np.interp(times, boundaries, angles)) / dt
        requested = np.concatenate((dense_controls, transient))
        achieved = self._achieved_inputs(requested, dt)
        horizon = len(dense_controls)
        steady_ax = self._slow.vehicle.ax_min_m_s2
        if np.all(achieved[horizon:, 0] == steady_ax):
            # The constant brake-to-rest kernel already models this transition.
            achieved = achieved[:horizon]
        same_horizon = np.array_equal(achieved[:horizon, 0], dense_controls[:, 0])
        if self._at_numerical_rest(nominal_states[0]) and np.all(achieved[:horizon, 0] <= 0):
            # A stationary car cannot move under either braking response.
            same_horizon = True
        skip = horizon if same_horizon else 0
        if same_horizon and self._at_numerical_rest(nominal_states[-1]) and np.all(achieved[horizon:, 0] <= 0):
            return True
        initial = nominal_states[skip]
        achieved = achieved[skip:]
        shifted = tuple(actor.at_offset(skip * dt) for actor in obstacles) if skip else obstacles
        try:
            with (budget.section("braking_response_rollout", atomic=True) if budget else nullcontext()):
                states = self._slow.model.rollout(initial, achieved, dt) if len(achieved) else initial[None]
            # Stop the extension at rest, without demanding future clearance
            # after both the planned horizon and the pending drive input end.
            last_drive = np.flatnonzero(achieved[:, 0] > 0)
            earliest_stop = max(horizon - skip, int(last_drive[-1]) + 1 if len(last_drive) else 0)
            tail_states = states[earliest_stop:]
            rest = np.flatnonzero((np.hypot(tail_states[:, 3], tail_states[:, 4]) <= 1e-8)
                                  & (np.abs(tail_states[:, 5]) <= 1e-8))
            if len(rest):
                end = earliest_stop + int(rest[0])
                states, achieved = states[:end + 1], achieved[:end]
            path_ok = not len(achieved) or self._slow.trajectory(
                states, achieved, road, shifted, dt, _budget=budget).valid
            if path_ok:
                elapsed = (skip + len(achieved)) * dt
                moved = tuple(actor.at_offset(elapsed) for actor in obstacles)
                tail = self._slow.braking_continuation(states[-1], road, moved, _budget=budget)
                tail_time = elapsed - horizon * dt + len(tail.controls) * self._brake_dt
                if tail.valid and tail_time <= max_time + 1e-9:
                    if paths is not None:
                        paths.extend((states, tail.states))
                    return True
                if rejection is not None:
                    if tail.valid:
                        rejection.update(stage="braking_response_stop", reasons=["stopping_time_limit"],
                                         stopping_time_s=tail_time)
                    else:
                        rejection.update(_path_rejection(
                            self._slow, "braking_response_stop", tail.states, tail.controls, road, moved,
                            self._brake_dt, elapsed=elapsed,
                        ))
            elif rejection is not None:
                rejection.update(_path_rejection(
                    self._slow, "braking_response_path", states, achieved, road, shifted, dt, elapsed=skip * dt,
                ))
        except (FloatingPointError, OverflowError):
            if rejection is not None:
                rejection.update(stage="braking_response_path", reasons=["numerical_error"])
        return False

    def _plan_terminal_braking(self, state, road, obstacles, **kwargs):
        # The response check below starts at the actual observation and spans
        # both horizon and extension. Do not restart the delay at its endpoint.
        return super().braking_continuation(state, road, obstacles, **kwargs)

    def _check_plan_response(self, nominal, dt, road, obstacles, budget=None, *, capture_response=False):
        paths = [] if capture_response else None
        if nominal.valid and not self._response_safe(
                nominal.states, nominal.controls, dt, road, obstacles, budget, paths):
            return replace(nominal, valid=False, braking=replace(nominal.braking, valid=False))
        return replace(nominal, response_states=tuple(paths)) if paths else nominal

    def validate_plan(self, initial, controls, road, obstacles, *, capture_response=False):
        nominal = super().validate_plan(initial, controls, road, obstacles)
        return self._check_plan_response(nominal, self._brake_dt, road, obstacles, capture_response=capture_response)

    def horizon_response_states(self, initial, dense_controls):
        """Reconstruct the delayed-response horizon at the dense proof cadence."""
        achieved = self._achieved_inputs(dense_controls, self._brake_dt)
        return self._slow.model.rollout(initial, achieved, self._brake_dt)

    def explain_plan(self, initial, controls, road, obstacles):
        """Recheck one recorded input sequence offline and explain a rejected proof."""
        nominal = super().validate_plan(initial, controls, road, obstacles)
        dt = self._brake_dt
        if not nominal.trajectory.valid:
            return {"valid": False, **_path_rejection(
                self, "nominal_horizon", nominal.states, nominal.controls, road, obstacles, dt,
            )}
        if not nominal.braking.valid:
            elapsed = len(controls) * self.timing.planner_dt_s
            moved = tuple(actor.at_offset(elapsed) for actor in obstacles)
            return {"valid": False, **_path_rejection(
                self, "nominal_stop", nominal.braking.states, nominal.braking.controls, road, moved, dt,
                elapsed=elapsed,
            )}
        rejection = {}
        valid = self._check_response(nominal.states, nominal.controls, dt, road, obstacles, None, None,
                                     rejection=rejection)
        return {"valid": True, "stage": "verified", "reasons": []} if valid else {"valid": False, **rejection}

    def validate_plan_timed(self, initial, controls, durations_s, road, obstacles, *, _budget=None):
        nominal = super().validate_plan_timed(initial, controls, durations_s, road, obstacles, _budget=_budget)
        grid = min(self.timing.simulator_dt_s, self.vehicle.integration_dt_s)
        return self._check_plan_response(nominal, grid, road, obstacles, _budget)

    def braking_continuation(self, state, road, obstacles, *, _budget=None):
        nominal = super().braking_continuation(state, road, obstacles, _budget=_budget)
        if nominal.valid and not self._response_safe(
                nominal.states[:1], np.empty((0, 2)), self._brake_dt, road, obstacles, _budget):
            return replace(nominal, valid=False)
        return nominal


class CarlaReferenceValidator(CarlaValidator):
    """Apply the same brake-response test with the reference road geometry."""

    swept_road_bounds = Validator.swept_road_bounds
    _slow_validator_type = Validator

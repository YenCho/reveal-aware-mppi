"""Shared footprint, actuator, and stopping checks for the local model.

The swept test encloses every footprint under linear interpolation of each
adjacent pair of centers/yaws. Final plans are re-integrated on the internal
time grid before this test; this is a software model check, not a CARLA safety
certificate. See ``docs/feature_guide.md#validation`` for its assumptions and conservatism.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from math import ceil
from time import perf_counter

import numpy as np

from highway_mppi.seeds import route_pursuit_rate
from highway_mppi.types import Observation


@dataclass(frozen=True)
class TrajectoryValidation:
    valid: bool | np.ndarray
    collision: bool | np.ndarray
    road_departure: bool | np.ndarray
    finite: bool | np.ndarray
    actuator_ok: bool | np.ndarray


@dataclass(frozen=True)
class BrakeValidation:
    valid: bool
    stopped: bool
    states: np.ndarray
    controls: np.ndarray


@dataclass(frozen=True)
class PlanValidation:
    valid: bool
    states: np.ndarray
    controls: np.ndarray
    trajectory: TrajectoryValidation
    braking: BrakeValidation
    response_states: tuple[np.ndarray, ...] = ()


class _RouteBudgetExpired(Exception):
    """A partial route-stop calculation is never an executable certificate."""


class _RouteBudget:
    """Cooperative wall-clock limit used only by the route-stop call chain.

    NumPy/model calls are atomic here. Recording both their entry and exit
    exposes the longest interval in which cancellation cannot be observed.
    """

    def __init__(self, deadline_at_s, clock):
        if not np.isfinite(deadline_at_s):
            raise ValueError("route-stop deadline must be finite")
        self.deadline_at_s = float(deadline_at_s)
        self.clock = clock
        self.diagnostics = {
            "deadline_at_s": self.deadline_at_s,
            "started_at_s": float(clock()),
            "budget_aborted": False,
            "abort_phase": None,
            "stages": [],
        }

    def checkpoint(self, phase, now=None):
        now = float(self.clock()) if now is None else now
        if now >= self.deadline_at_s:
            self.diagnostics["budget_aborted"] = True
            self.diagnostics["abort_phase"] = phase
            self.diagnostics["aborted_at_s"] = now
            raise _RouteBudgetExpired
        return now

    @contextmanager
    def section(self, phase, *, atomic=False):
        started = self.checkpoint(f"{phase}.before")
        try:
            yield
        finally:
            ended = float(self.clock())
            self.diagnostics["stages"].append(
                {
                    "phase": phase,
                    "started_at_s": started,
                    "finished_at_s": ended,
                    "duration_s": ended - started,
                    "atomic": atomic,
                }
            )
            self.checkpoint(f"{phase}.after", ended)

    def finish(self):
        ended = float(self.clock())
        self.diagnostics["finished_at_s"] = ended
        self.diagnostics["elapsed_s"] = ended - self.diagnostics["started_at_s"]


class Validator:
    def __init__(self, model, timing, validation):
        self.model = model
        self.timing = timing
        self.config = validation
        self.vehicle = model.vehicle
        self.profiling = {}
        self.route_braking_diagnostics = {}

    def reset_profile(self):
        self.profiling.clear()

    def _record(self, name, value=1):
        self.profiling[name] = self.profiling.get(name, 0) + value

    def swept_road_bounds(self, center_x, extent_x, road):
        """Reference global Lipschitz envelope; geometry adapters may refine it."""
        lower, upper = road.bounds_at(center_x)
        allowance = road.maximum_boundary_slope * extent_x
        return lower + allowance, upper - allowance

    def _geometry(self, states, road, obstacles, dt):
        started = perf_counter()
        try:
            return self._geometry_impl(states, road, obstacles, dt)
        finally:
            self._record("geometry_calls")
            self._record("geometry_s", perf_counter() - started)

    def _geometry_impl(self, states, road, obstacles, dt):
        """Vectorized conservative swept SAT, with one interval per adjacent pose."""
        # Initial-only checks are also useful for a hazard appearing at this tick.
        first = states[:, :-1] if states.shape[1] > 1 else states
        last = states[:, 1:] if states.shape[1] > 1 else states
        center = (first[..., :2] + last[..., :2]) / 2.0
        travel = (last[..., :2] - first[..., :2]) / 2.0
        yaw = (first[..., 2] + last[..., 2]) / 2.0
        delta_yaw = last[..., 2] - first[..., 2]
        half_length = self.vehicle.length_m / 2.0
        half_width = self.vehicle.width_m / 2.0
        radius = np.hypot(half_length, half_width)
        # Chord <= radius * |angle| and <= 2 * radius, relative to midpoint yaw.
        rotation = radius * np.minimum(np.abs(delta_yaw) / 2.0, 2.0)
        forward = np.stack((np.cos(yaw), np.sin(yaw)), axis=-1)
        left = np.stack((-np.sin(yaw), np.cos(yaw)), axis=-1)

        extent_y = (
            half_length * np.abs(forward[..., 1])
            + half_width * np.abs(left[..., 1])
            + np.abs(travel[..., 1])
            + rotation
        )
        if road.boundaries:
            # A Lipschitz envelope contains all boundary values underneath the
            # entire swept footprint, including profile breakpoints.
            extent_x = (
                half_length * np.abs(forward[..., 0])
                + half_width * np.abs(left[..., 0])
                + np.abs(travel[..., 0])
                + rotation
            )
            lower, upper = self.swept_road_bounds(center[..., 0], extent_x, road)
        else:
            lower, upper = road.y_min, road.y_max
        road_departure = np.any(
            (center[..., 1] - extent_y < lower + self.config.road_margin_m)
            | (center[..., 1] + extent_y > upper - self.config.road_margin_m),
            axis=1,
        )
        collision = np.zeros(states.shape[0], dtype=bool)
        for obstacle in obstacles:
            values = [obstacle.x, obstacle.y, obstacle.length, obstacle.width, obstacle.yaw]
            if not np.isfinite(values).all() or min(obstacle.length, obstacle.width) <= 0:
                raise ValueError("obstacle geometry must be finite with positive dimensions")
            obs_forward = np.array([np.cos(obstacle.yaw), np.sin(obstacle.yaw)])
            obs_left = np.array([-np.sin(obstacle.yaw), np.cos(obstacle.yaw)])
            difference = center - np.array([obstacle.x, obstacle.y])
            relative_travel = travel
            if obstacle.vx != 0.0 or obstacle.vy != 0.0:
                velocity = np.array([obstacle.vx, obstacle.vy])
                half_interval = dt / 2 if states.shape[1] > 1 else 0.0
                elapsed = np.arange(center.shape[1]) * dt + half_interval
                difference = difference - elapsed[None, :, None] * velocity
                relative_travel = travel - half_interval * velocity
            overlaps = np.ones(center.shape[:-1], dtype=bool)
            for axis in (forward, left, obs_forward, obs_left):
                ego_extent = half_length * np.abs(
                    np.sum(forward * axis, axis=-1)
                ) + half_width * np.abs(np.sum(left * axis, axis=-1))
                obs_extent = obstacle.length / 2.0 * np.abs(
                    np.sum(obs_forward * axis, axis=-1)
                ) + obstacle.width / 2.0 * np.abs(np.sum(obs_left * axis, axis=-1))
                separation = np.abs(np.sum(difference * axis, axis=-1))
                swept_extent = np.abs(np.sum(relative_travel * axis, axis=-1)) + rotation
                overlaps &= separation <= (
                    ego_extent + obs_extent + swept_extent + self.config.collision_margin_m
                )
            collision |= np.any(overlaps, axis=1)
        return collision, road_departure

    def trajectory(self, states, controls, road, obstacles, dt=None, *, _budget=None):
        """Check one or a batch of trajectories; malformed shapes raise ValueError.

        Numerical invalidity is a failed result, not an exception. Inputs are
        bounded commands, rather than clipped latent Gaussian samples. Tire
        forces are limited inside the shared model; this method also checks the
        steering state and its finite-difference rate.
        """
        if _budget is not None:
            _budget.checkpoint("trajectory_prepare")
        states = np.asarray(states, dtype=float)
        controls = np.asarray(controls, dtype=float)
        single = states.ndim == 2
        if single:
            states = states[None, ...]
            controls = controls[None, ...]
        if (
            states.ndim != 3
            or controls.ndim != 3
            or states.shape[-1] != 7
            or controls.shape[-1] != 2
            or states.shape[0] != controls.shape[0]
            or states.shape[1] != controls.shape[1] + 1
            or states.shape[1] < 1
        ):
            raise ValueError("expected states [K,N+1,7] and controls [K,N,2], or unbatched")
        dt = self.timing.planner_dt_s if dt is None else dt
        if not np.isfinite(dt) or dt <= 0:
            raise ValueError("validation dt must be finite and positive")
        if not np.isfinite([road.y_min, road.y_max]).all() or road.y_min >= road.y_max:
            raise ValueError("road bounds must be finite and ordered")
        finite = np.isfinite(states).all(axis=(1, 2)) & np.isfinite(controls).all(axis=(1, 2))
        v = self.vehicle
        tolerance = 1e-9
        actuator_ok = (
            (controls[..., 0] >= v.ax_min_m_s2 - tolerance).all(axis=1)
            & (controls[..., 0] <= v.ax_max_m_s2 + tolerance).all(axis=1)
            & (np.abs(controls[..., 1]) <= v.steering_rate_max_rad_s + tolerance).all(axis=1)
            & (np.abs(states[..., 6]) <= v.steering_max_rad + tolerance).all(axis=1)
            & (states[..., 3] >= -tolerance).all(axis=1)
            & (
                np.abs(np.diff(states[..., 6], axis=1))
                <= v.steering_rate_max_rad_s * dt + tolerance
            ).all(axis=1)
        )
        # NaNs/infs should never reach trigonometry. These members already fail.
        finite_states = np.where(np.isfinite(states), states, 0.0)
        with (
            _budget.section("trajectory_geometry", atomic=True)
            if _budget is not None
            else nullcontext()
        ):
            collision, road_departure = self._geometry(finite_states, road, obstacles, dt)
        valid = finite & actuator_ok & ~collision & ~road_departure
        if single:
            return TrajectoryValidation(
                *(
                    bool(value[0])
                    for value in (valid, collision, road_departure, finite, actuator_ok)
                )
            )
        return TrajectoryValidation(valid, collision, road_departure, finite, actuator_ok)

    def is_stopped(self, state):
        state = np.asarray(state, dtype=float)
        return bool(
            np.isfinite(state).all()
            and np.hypot(state[3], state[4]) <= self.config.stop_speed_m_s
            and abs(state[5]) <= self.config.stop_yaw_rate_rad_s
        )

    @staticmethod
    def _at_numerical_rest(state):
        return bool(
            np.isfinite(state).all()
            and np.hypot(state[3], state[4]) <= 1e-8
            and abs(state[5]) <= 1e-8
        )

    def brake_control(self, state):
        """Bounded maximum braking and steering centering; no safety claim here."""
        state = np.asarray(state, dtype=float)
        steering = np.where(np.isfinite(state[..., 6]), state[..., 6], 0.0)
        rate = np.clip(
            -steering / self.timing.planner_dt_s,
            -self.vehicle.steering_rate_max_rad_s,
            self.vehicle.steering_rate_max_rad_s,
        )
        return np.stack((np.full_like(rate, self.vehicle.ax_min_m_s2), rate), axis=-1)

    def braking_continuation(self, state, road, obstacles, *, _budget=None):
        """Integrate bounded braking beyond a horizon and verify the entire path."""
        started = perf_counter()
        try:
            if _budget is None:
                return self._braking_continuation_impl(state, road, obstacles)
            return self._braking_continuation_impl(state, road, obstacles, _budget=_budget)
        finally:
            self._record("braking_calls")
            self._record("braking_s", perf_counter() - started)

    def _plan_terminal_braking(self, state, road, obstacles, **kwargs):
        """The terminal part of the nominal dense-plan proof."""
        return self.braking_continuation(state, road, obstacles, **kwargs)

    def _braking_continuation_impl(self, state, road, obstacles, *, _budget=None):
        if _budget is not None:
            _budget.checkpoint("braking_tail_prepare")
        state = np.asarray(state, dtype=float)
        if state.shape != (7,):
            raise ValueError("braking continuation requires one state [7]")
        steps_per_plan = ceil(
            self.timing.planner_dt_s
            / min(self.timing.simulator_dt_s, self.vehicle.integration_dt_s)
        )
        dt = self.timing.planner_dt_s / steps_per_plan
        compiled = getattr(self.model, "_compiled", None)
        if compiled is not None:
            started = perf_counter()
            with (
                _budget.section("braking_tail_kernel", atomic=True)
                if _budget is not None
                else nullcontext()
            ):
                states, controls, stopped, at_rest = compiled.braking(
                    state,
                    dt,
                    steps_per_plan,
                    ceil(self.config.braking_max_time_s / dt),
                    self.config.stop_speed_m_s,
                    self.config.stop_yaw_rate_rad_s,
                )
            self.model._record("braking_kernel_calls")
            self.model._record("braking_kernel_s", perf_counter() - started)
            self.model._record("braking_kernel_steps", len(controls))
            self._record("braking_steps", len(controls))
            result = self.trajectory(
                states,
                controls,
                road,
                obstacles,
                dt=dt,
                **({"_budget": _budget} if _budget is not None else {}),
            )
            return BrakeValidation(bool(result.valid and at_rest), stopped, states, controls)
        states = [state.copy()]
        controls = []
        stopped = self.is_stopped(state)
        at_rest = self._at_numerical_rest(state)
        # A stopped initial state still needs geometry, finite and actuator checks.
        if np.isfinite(state).all():
            for index in range(ceil(self.config.braking_max_time_s / dt)):
                if _budget is not None:
                    _budget.checkpoint("braking_tail_step")
                if at_rest:
                    break
                if index % steps_per_plan == 0:
                    held_command = self.brake_control(state)
                command = self.model.bounded_control(state, held_command, dt)
                try:
                    with np.errstate(over="raise", invalid="raise", divide="raise"):
                        with (
                            _budget.section("braking_tail_step", atomic=True)
                            if _budget is not None
                            else nullcontext()
                        ):
                            state = self.model.step(state, held_command, dt)
                except (FloatingPointError, OverflowError, ValueError):
                    # Shape/dt were checked above; any remaining model failure
                    # means this path cannot establish a verified stop.
                    state = np.full(7, np.nan)
                controls.append(command)
                states.append(state.copy())
                if not np.isfinite(state).all():
                    stopped = False
                    break
                stopped = self.is_stopped(state)
                at_rest = self._at_numerical_rest(state)
        states = np.asarray(states)
        controls = np.asarray(controls).reshape(-1, 2)
        self._record("braking_steps", len(controls))
        result = self.trajectory(
            states,
            controls,
            road,
            obstacles,
            dt=dt,
            **({"_budget": _budget} if _budget is not None else {}),
        )
        return BrakeValidation(bool(result.valid and at_rest), stopped, states, controls)

    def route_braking_continuation(
        self, observation: Observation, *, deadline_at_s=None, clock=None
    ):
        """Propose one maximum-brake route-following stop and verify its schedule.

        This is the fixed speed-aware pure-pursuit proposal diagnosed offline:
        commands change only at planner intervals, with lookahead max(5 m,
        0.7 s * forward speed). Only the supplied observation is read. The
        existing timed validator re-integrates the exact held commands from
        this application state and checks the whole footprint path and tail.
        Returned controls and states are that dense executable proof, so a
        caller must retain the full schedule rather than hold its first input.
        With a deadline, every completed phase is checked before another phase
        begins. An exhausted budget returns no executable controls, even when
        the partial trajectory happens to have reached operational stop.
        """
        started = perf_counter()
        budget = (
            None
            if deadline_at_s is None
            else _RouteBudget(deadline_at_s, perf_counter if clock is None else clock)
        )
        self.route_braking_diagnostics = {} if budget is None else budget.diagnostics
        try:
            return self._route_braking_continuation_impl(observation, _budget=budget)
        except _RouteBudgetExpired:
            initial = np.asarray(observation.state, dtype=float)
            return BrakeValidation(
                False, self.is_stopped(initial), initial[None].copy(), np.empty((0, 2))
            )
        finally:
            if budget is not None:
                budget.finish()
            self._record("route_braking_calls")
            self._record("route_braking_s", perf_counter() - started)

    def _route_braking_continuation_impl(self, observation, *, _budget=None):
        if _budget is not None:
            _budget.checkpoint("route_prepare")
        initial = np.asarray(observation.state, dtype=float)
        if initial.shape != (7,):
            raise ValueError("route braking continuation requires one state [7]")
        invalid = BrakeValidation(
            False, self.is_stopped(initial), initial[None].copy(), np.empty((0, 2))
        )
        if observation.route is None or not np.isfinite(initial).all():
            return invalid
        # Route normally enforces this at construction. Fail closed as well for
        # a malformed deserialized/adapter-supplied observation.
        try:
            route_points = np.asarray(observation.route.points, dtype=float)
        except (AttributeError, TypeError, ValueError):
            return invalid
        if (
            route_points.ndim != 2
            or route_points.shape[1] != 2
            or len(route_points) < 2
            or not np.isfinite(route_points).all()
            or np.any(np.diff(route_points[:, 0]) <= 0)
        ):
            return invalid

        state = initial.copy()
        controls = []
        dt = self.timing.planner_dt_s
        vehicle = self.vehicle
        generation_started = perf_counter()
        try:
            for _ in range(ceil(self.config.braking_max_time_s / dt)):
                if _budget is not None:
                    _budget.checkpoint("route_generation_step")
                if self._at_numerical_rest(state):
                    break
                rate = route_pursuit_rate(state, route_points, vehicle, dt)
                command = np.array([vehicle.ax_min_m_s2, rate])
                controls.append(command)
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    with (
                        _budget.section("route_generation_step", atomic=True)
                        if _budget is not None
                        else nullcontext()
                    ):
                        state = self.model.step(state, command, dt)
                if not np.isfinite(state).all():
                    return invalid
        except (FloatingPointError, OverflowError, ValueError):
            return invalid
        finally:
            self._record("route_braking_generation_s", perf_counter() - generation_started)
            self._record("route_braking_steps", len(controls))

        controls = np.asarray(controls).reshape(-1, 2)
        checked = self.validate_plan_timed(
            initial,
            controls,
            np.full(len(controls), dt),
            observation.road,
            observation.obstacles,
            **({"_budget": _budget} if _budget is not None else {}),
        )
        if _budget is not None:
            _budget.checkpoint("route_proof_assembly")
        states = np.concatenate((checked.states, checked.braking.states[1:]))
        dense_controls = np.concatenate((checked.controls, checked.braking.controls))
        # An extension must not turn a route proposal that exhausted its time
        # limit into a verified route stop. Require the generated and replayed
        # route schedules to have both reached numerical rest.
        at_rest = self._at_numerical_rest(state) and self._at_numerical_rest(checked.states[-1])
        proof = BrakeValidation(
            bool(checked.valid and at_rest),
            self.is_stopped(states[-1]),
            states,
            dense_controls,
        )
        if _budget is not None:
            _budget.checkpoint("route_proof_complete")
        return proof

    def validate_plan(self, initial, controls, road, obstacles):
        """Re-rollout a single plan densely and require a valid stopping extension.

        ``states`` and ``controls`` in the result are on the dense grid. The
        caller may separately retain its coarse predicted trajectory for logs.
        A nonfinite initial state/control fails without calling the model.
        """
        self._record("final_validation_calls")
        initial = np.asarray(initial, dtype=float)
        controls = np.asarray(controls, dtype=float)
        if initial.shape != (7,) or controls.ndim != 2 or controls.shape[-1] != 2:
            raise ValueError("expected initial [7] and controls [N,2]")
        subdivisions = ceil(
            self.timing.planner_dt_s
            / min(self.timing.simulator_dt_s, self.vehicle.integration_dt_s)
        )
        dense_dt = self.timing.planner_dt_s / subdivisions
        dense_controls = np.repeat(controls, subdivisions, axis=0)
        if np.isfinite(initial).all() and np.isfinite(controls).all():
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    started = perf_counter()
                    states = self.model.rollout(initial, dense_controls, dense_dt)
                    self._record("dense_rollout_calls")
                    self._record("dense_rollout_s", perf_counter() - started)
                    self._record("dense_rollout_steps", len(dense_controls))
            except (FloatingPointError, OverflowError, ValueError):
                states = np.full((len(dense_controls) + 1, 7), np.nan)
        else:
            states = np.broadcast_to(initial, (len(dense_controls) + 1, 7)).copy()
        result = self.trajectory(states, dense_controls, road, obstacles, dt=dense_dt)
        if result.valid:
            terminal_obstacles = tuple(
                obstacle.at_offset(len(controls) * self.timing.planner_dt_s)
                for obstacle in obstacles
            )
            braking = self._plan_terminal_braking(states[-1], road, terminal_obstacles)
        else:
            braking = BrakeValidation(False, False, states[-1:].copy(), np.empty((0, 2)))
        return PlanValidation(
            bool(result.valid and braking.valid), states, dense_controls, result, braking
        )

    def validate_plan_timed(self, initial, controls, durations_s, road, obstacles, *, _budget=None):
        """Recheck a remaining executable sequence with explicit held durations.

        Durations are exact multiples of the shared simulator/integration grid.
        A partial first planner interval and a previously certified braking tail
        can therefore be replayed without zero padding or changing stop cadence.
        Off-grid durations fail explicitly instead of rounding execution history.
        The stopping extension is recomputed from the new terminal state.
        """
        self._record("final_validation_calls")
        if _budget is not None:
            _budget.checkpoint("timed_validation_prepare")
        initial = np.asarray(initial, dtype=float)
        controls = np.asarray(controls, dtype=float)
        durations_s = np.asarray(durations_s, dtype=float)
        if (
            initial.shape != (7,)
            or controls.ndim != 2
            or controls.shape[-1] != 2
            or durations_s.shape != (len(controls),)
        ):
            raise ValueError("expected initial [7], controls [N,2], durations_s [N]")
        grid = min(self.timing.simulator_dt_s, self.vehicle.integration_dt_s)
        if not np.isfinite(durations_s).all() or (durations_s <= 0).any():
            raise ValueError("durations_s must be finite and positive")
        counts = np.rint(durations_s / grid).astype(np.int64)
        if (counts < 1).any() or not np.allclose(counts * grid, durations_s, rtol=0, atol=1e-10):
            raise ValueError("durations_s must be exact simulator/integration grid multiples")
        with (
            _budget.section("dense_control_expansion", atomic=True)
            if _budget is not None
            else nullcontext()
        ):
            dense_controls = np.repeat(controls, counts, axis=0)
        if np.isfinite(initial).all() and np.isfinite(controls).all():
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    started = perf_counter()
                    with (
                        _budget.section("dense_rollout", atomic=True)
                        if _budget is not None
                        else nullcontext()
                    ):
                        states = self.model.rollout(initial, dense_controls, grid)
                    self._record("dense_rollout_calls")
                    self._record("dense_rollout_s", perf_counter() - started)
                    self._record("dense_rollout_steps", len(dense_controls))
            except (FloatingPointError, OverflowError, ValueError):
                states = np.full((len(dense_controls) + 1, 7), np.nan)
        else:
            states = np.broadcast_to(initial, (len(dense_controls) + 1, 7)).copy()
        result = self.trajectory(
            states,
            dense_controls,
            road,
            obstacles,
            dt=grid,
            **({"_budget": _budget} if _budget is not None else {}),
        )
        if result.valid:
            if _budget is not None:
                _budget.checkpoint("braking_tail_obstacles")
            terminal_obstacles = tuple(
                obstacle.at_offset(float(durations_s.sum())) for obstacle in obstacles
            )
            braking = self._plan_terminal_braking(
                states[-1],
                road,
                terminal_obstacles,
                **({"_budget": _budget} if _budget is not None else {}),
            )
        else:
            braking = BrakeValidation(False, False, states[-1:].copy(), np.empty((0, 2)))
        if _budget is not None:
            _budget.checkpoint("timed_validation_complete")
        return PlanValidation(
            bool(result.valid and braking.valid), states, dense_controls, result, braking
        )


class RoadProfileValidator(Validator):
    """Use exact profile extrema underneath each swept footprint's x interval.

    A piecewise linear bound has extrema at interval endpoints or contained
    knots. Taking the maximum lower bound and minimum upper bound still
    encloses the complete swept rectangle used by the reference SAT check.
    The local extrema avoid inflating the footprint margin for distant bends.
    """

    def swept_road_bounds(self, center_x, extent_x, road):
        left, right = center_x - extent_x, center_x + extent_x
        low_left, high_left = road.bounds_at(left)
        low_right, high_right = road.bounds_at(right)
        lower, upper = np.maximum(low_left, low_right), np.minimum(high_left, high_right)
        for x, low, high in road.boundaries:
            inside = (left <= x) & (x <= right)
            lower = np.where(inside, np.maximum(lower, low), lower)
            upper = np.where(inside, np.minimum(upper, high), upper)
        return lower, upper

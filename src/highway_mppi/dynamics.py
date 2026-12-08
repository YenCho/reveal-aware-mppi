"""Forward-only, planar dynamic bicycle with a documented low-speed branch.

Array order: ``X, Y, yaw, vx, vy, yaw_rate, steering_angle`` (SI units).
Inputs: longitudinal wheel-force / mass and steering angular velocity.
See ``docs/feature_guide.md#vehicle-model`` for equations, force allocation and approximations.
"""

from __future__ import annotations

import math
from time import perf_counter
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from highway_mppi.config import Vehicle


class BicycleModel:
    """One transition implementation shared by the local plant and batch rollout."""

    def __init__(self, vehicle: Vehicle, *, cpu_kernel="numpy"):
        from highway_mppi.cpu.kernel import select_cpu_kernel

        self.vehicle = vehicle
        self.cpu_kernel_selection, self._compiled = select_cpu_kernel(cpu_kernel, vehicle)
        self.kernel_name = self.cpu_kernel_selection.selected
        self.profiling = {}
        self.cpu_kernel_metadata = None if self._compiled is None else self._compiled.metadata
        self.wheelbase = vehicle.lf_m + vehicle.lr_m
        self.front_fraction = vehicle.lr_m / self.wheelbase
        self.rear_fraction = vehicle.lf_m / self.wheelbase

    def reset_profile(self):
        self.profiling.clear()

    def _record(self, name, value=1):
        self.profiling[name] = self.profiling.get(name, 0) + value

    def bounded_control(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """Bound actuator requests for one integration step; no force is hidden here.

        The steering rate is additionally shortened to reach, but not overshoot,
        the steering-angle limit. Tire saturation is a separate force operation.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        state, control = np.asarray(state, dtype=float), np.asarray(control, dtype=float)
        if state.shape[-1:] != (7,) or control.shape[-1:] != (2,):
            raise ValueError("state/control last dimensions must be 7/2")
        shape = np.broadcast_shapes(state.shape[:-1], control.shape[:-1])
        result = np.empty((*shape, 2), dtype=float)
        p = self.vehicle
        result[..., 0] = np.clip(control[..., 0], p.ax_min_m_s2, p.ax_max_m_s2)
        rate = np.clip(control[..., 1], -p.steering_rate_max_rad_s, p.steering_rate_max_rad_s)
        angle = np.clip(state[..., 6], -p.steering_max_rad, p.steering_max_rad)
        result[..., 1] = np.clip(
            rate, (-p.steering_max_rad - angle) / dt, (p.steering_max_rad - angle) / dt
        )
        return result

    def tire_forces(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Return ``[Fxf, Fyf, Fxr, Fyr]`` in each axle's wheel coordinates (N).

        Static normal loads allocate commanded longitudinal force. Longitudinal
        force has priority; lateral linear-tire forces use the remaining circle.
        Below the low-speed threshold, lateral forces are quasi-static estimates
        for the kinematic branch, not linear-slip tire forces.
        """
        z, u = np.asarray(state, dtype=float), np.asarray(control, dtype=float)
        shape = np.broadcast_shapes(z.shape[:-1], u.shape[:-1])
        p = self.vehicle
        result = np.empty((*shape, 4), dtype=float)
        ax = np.clip(u[..., 0], p.ax_min_m_s2, p.ax_max_m_s2)
        ax = np.clip(ax, -p.friction * p.gravity_m_s2, p.friction * p.gravity_m_s2)
        fxf = p.mass_kg * self.front_fraction * ax
        fxr = p.mass_kg * self.rear_fraction * ax
        front_limit = p.friction * p.mass_kg * p.gravity_m_s2 * self.front_fraction
        rear_limit = p.friction * p.mass_kg * p.gravity_m_s2 * self.rear_fraction
        front_lateral = np.sqrt(np.maximum(0.0, front_limit**2 - fxf**2))
        rear_lateral = np.sqrt(np.maximum(0.0, rear_limit**2 - fxr**2))
        vx = np.maximum(z[..., 3], 0.0)
        denominator = np.maximum(vx, p.low_speed_m_s)
        delta = np.clip(z[..., 6], -p.steering_max_rad, p.steering_max_rad)
        alpha_front = delta - np.arctan2(z[..., 4] + p.lf_m * z[..., 5], denominator)
        alpha_rear = -np.arctan2(z[..., 4] - p.lr_m * z[..., 5], denominator)
        fyf = p.cornering_front_n_rad * alpha_front
        fyr = p.cornering_rear_n_rad * alpha_rear
        low = vx < p.low_speed_m_s
        lateral = p.mass_kg * vx**2 * np.tan(delta) / self.wheelbase
        fyf = np.where(low, self.front_fraction * lateral, fyf)
        fyr = np.where(low, self.rear_fraction * lateral, fyr)
        result[..., 0] = fxf
        result[..., 1] = np.clip(fyf, -front_lateral, front_lateral)
        result[..., 2] = fxr
        result[..., 3] = np.clip(fyr, -rear_lateral, rear_lateral)
        return result

    def _project(self, state: np.ndarray, control: np.ndarray) -> np.ndarray:
        """Project the explicitly forward-only low-speed branch to no-slip motion."""
        p = self.vehicle
        state[..., 3] = np.maximum(state[..., 3], 0.0)
        state[..., 6] = np.clip(state[..., 6], -p.steering_max_rad, p.steering_max_rad)
        low = state[..., 3] < p.low_speed_m_s
        vx = state[..., 3]
        yaw_rate = vx * np.tan(state[..., 6]) / self.wheelbase
        # Preserve the combined longitudinal/lateral friction budget also in the
        # low-speed approximation. A zero lateral budget gives zero curvature.
        ax = np.clip(control[..., 0], p.ax_min_m_s2, p.ax_max_m_s2)
        limit = p.friction * p.gravity_m_s2
        ay_available = np.sqrt(np.maximum(0.0, limit**2 - np.clip(ax, -limit, limit) ** 2))
        max_rate = ay_available / np.maximum(vx, p.low_speed_m_s)
        yaw_rate = np.clip(yaw_rate, -max_rate, max_rate)
        state[..., 4] = np.where(low, p.lr_m * yaw_rate, state[..., 4])
        state[..., 5] = np.where(low, yaw_rate, state[..., 5])
        return state

    def _derivative(self, z: np.ndarray, u: np.ndarray) -> np.ndarray:
        p = self.vehicle
        forces = self.tire_forces(z, u)
        fxf, fyf, fxr, fyr = (forces[..., i] for i in range(4))
        c, s = np.cos(z[..., 6]), np.sin(z[..., 6])
        yaw_c, yaw_s = np.cos(z[..., 2]), np.sin(z[..., 2])
        vx, vy, r = z[..., 3], z[..., 4], z[..., 5]
        rhs = np.empty_like(z)
        rhs[..., 0] = vx * yaw_c - vy * yaw_s
        rhs[..., 1] = vx * yaw_s + vy * yaw_c
        rhs[..., 2] = r
        rhs[..., 3] = (fxf * c - fyf * s + fxr) / p.mass_kg + r * vy
        rhs[..., 4] = (fyf * c + fxf * s + fyr) / p.mass_kg - r * vx
        rhs[..., 5] = (p.lf_m * (fyf * c + fxf * s) - p.lr_m * fyr) / p.inertia_kgm2
        rhs[..., 6] = u[..., 1]
        low = vx < p.low_speed_m_s
        # Quasi-static longitudinal approximation in the low-speed branch. The
        # front wheel's longitudinal force is still projected onto body x.
        rhs[..., 3] = np.where(low, (fxf * c + fxr) / p.mass_kg, rhs[..., 3])
        rhs[..., 4] = np.where(low, 0.0, rhs[..., 4])
        rhs[..., 5] = np.where(low, 0.0, rhs[..., 5])
        return rhs

    def step(self, state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
        """Integrate a zero-order-held request with explicit midpoint substeps.

        ``dt`` is the requested transition duration, not a CARLA physics substep.
        Actuator saturation is evaluated at each numerical integration substep.
        Invalid numeric input is rejected; the validator separately checks limits.
        """
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        z, u = np.asarray(state, dtype=float), np.asarray(control, dtype=float)
        if z.shape[-1:] != (7,) or u.shape[-1:] != (2,):
            raise ValueError("state/control last dimensions must be 7/2")
        if not np.isfinite(z).all() or not np.isfinite(u).all():
            raise ValueError("state and control must be finite")
        shape = np.broadcast_shapes(z.shape[:-1], u.shape[:-1])
        z = np.broadcast_to(z, (*shape, 7)).copy()
        u = np.broadcast_to(u, (*shape, 2))
        if self._compiled is not None:
            started = perf_counter()
            # Flatten arbitrary broadcast batches into the kernel's [K,N,2] ABI.
            states = self._compiled.rollout(z.reshape(-1, 7), u.reshape(-1, 1, 2), dt)[
                :, -1
            ].reshape(*shape, 7)
            self._record("step_calls")
            self._record("step_s", perf_counter() - started)
            self._record("step_transitions", math.prod(shape))
            return states
        count = max(1, math.ceil(dt / self.vehicle.integration_dt_s - 1e-12))
        h = dt / count
        for _ in range(count):
            applied = self.bounded_control(z, u, h)
            z = self._project(z, applied)
            midpoint = self._project(z + 0.5 * h * self._derivative(z, applied), applied)
            z = self._project(z + h * self._derivative(midpoint, applied), applied)
        return z

    def rollout(self, initial: np.ndarray, controls: np.ndarray, dt: float) -> np.ndarray:
        """Return initial state plus every control-grid state for one or K sequences."""
        controls = np.asarray(controls, dtype=float)
        initial = np.asarray(initial, dtype=float)
        if controls.ndim not in (2, 3) or controls.shape[-1] != 2:
            raise ValueError("controls must have shape [N,2] or [K,N,2]")
        shape = controls.shape[:-2]
        try:
            state = np.broadcast_to(initial, (*shape, 7)).copy()
        except ValueError as exc:
            raise ValueError("initial must be [7] or match control batch [K,7]") from exc
        started = perf_counter()
        if self._compiled is not None:
            if not math.isfinite(dt) or dt <= 0:
                raise ValueError("dt must be finite and positive")
            if not np.isfinite(state).all() or not np.isfinite(controls).all():
                raise ValueError("state and control must be finite")
            result = self._compiled.rollout(state, controls, dt)
        else:
            result = np.empty((*shape, controls.shape[-2] + 1, 7), dtype=float)
            result[..., 0, :] = state
            for t in range(controls.shape[-2]):
                state = self.step(state, controls[..., t, :], dt)
                result[..., t + 1, :] = state
        self._record("rollout_calls")
        self._record("rollout_s", perf_counter() - started)
        count = math.prod(shape)
        self._record("rollout_trajectories", count)
        if controls.shape[-2]:
            self._record(
                "rollout_substeps",
                count
                * controls.shape[-2]
                * max(1, math.ceil(dt / self.vehicle.integration_dt_s - 1e-12)),
            )
        return result

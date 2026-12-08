"""Soft preferences only: feasibility comes from the shared validator."""

import numpy as np

from highway_mppi.config import Costs, Vehicle
from highway_mppi.types import Observation


def goal_footprint_lateral_cost(states, observation, dt, weights, vehicle):
    """Yaw-aware goal lateral excess during approach; never changes the goal.

    The ramp starts before the goal's longitudinal window and reaches full
    weight at its front edge. No reward or acceptance condition is added.
    """
    states = np.asarray(states)
    if weights.goal_footprint_lateral == 0 or observation.goal_region is None:
        return np.zeros(states.shape[:-2])
    s = states[..., 1:, :]
    goal = observation.goal_region
    half_y = vehicle.length_m / 2 * np.abs(np.sin(s[..., 2]))
    half_y += vehicle.width_m / 2 * np.abs(np.cos(s[..., 2]))
    excess = np.maximum(goal.y_min - (s[..., 1] - half_y), 0)
    excess += np.maximum(s[..., 1] + half_y - goal.y_max, 0)
    approach = weights.goal_footprint_approach_m
    ramp = np.clip((s[..., 0] - goal.x_min + approach) / max(approach, 1e-12), 0, 1)
    return weights.goal_footprint_lateral * dt * np.sum(ramp * excess**2, axis=-1)


def trajectory_cost(
    states,
    controls,
    observation: Observation,
    previous_control,
    dt: float,
    weights: Costs,
    vehicle: Vehicle,
):
    states = np.asarray(states)
    controls = np.asarray(controls)
    s = states[..., 1:, :]
    w = weights
    reference_y, reference_yaw = (
        (0.0, 0.0) if observation.route is None else observation.route.reference_at(s[..., 0])
    )
    cost = dt * np.sum(
        w.speed * (s[..., 3] - observation.target_speed_m_s) ** 2
        + w.lateral * (s[..., 1] - reference_y) ** 2
        + w.heading * (s[..., 2] - reference_yaw) ** 2
        + w.ax * controls[..., 0] ** 2
        + w.steering_rate * controls[..., 1] ** 2,
        axis=-1,
    )
    cost -= w.progress * (states[..., -1, 0] - states[..., 0, 0])
    cost += w.terminal_speed * (states[..., -1, 3] - observation.target_speed_m_s) ** 2
    prev = np.broadcast_to(previous_control, (*controls.shape[:-2], 1, 2))
    differences = np.diff(np.concatenate((prev, controls), axis=-2), axis=-2)
    cost += w.control_change * np.sum(differences**2, axis=(-2, -1))
    half_y = vehicle.length_m / 2 * np.abs(np.sin(s[..., 2]))
    half_y += vehicle.width_m / 2 * np.abs(np.cos(s[..., 2]))
    lower, upper = observation.road.bounds_at(s[..., 0])
    clearance = np.minimum(s[..., 1] - half_y - lower, upper - s[..., 1] - half_y)
    cost += w.road * dt * np.sum(np.maximum(w.road_clearance_m - clearance, 0.0) ** 2, axis=-1)
    cost += goal_footprint_lateral_cost(states, observation, dt, weights, vehicle)
    for obstacle in observation.obstacles:
        # Smooth OBB-aligned elliptical proximity term; not a collision decision.
        elapsed = np.arange(1, s.shape[-2] + 1) * dt
        dx = s[..., 0] - obstacle.x - obstacle.vx * elapsed
        dy = s[..., 1] - obstacle.y - obstacle.vy * elapsed
        c, sn = np.cos(obstacle.yaw), np.sin(obstacle.yaw)
        longitudinal = (c * dx + sn * dy) / (
            (obstacle.length + vehicle.length_m) / 2 + w.obstacle_longitudinal_padding_m
        )
        lateral = (-sn * dx + c * dy) / (
            (obstacle.width + vehicle.width_m) / 2 + w.obstacle_lateral_padding_m
        )
        cost += w.obstacle * dt * np.sum(np.exp(-0.5 * (longitudinal**2 + lateral**2)), axis=-1)
    return cost

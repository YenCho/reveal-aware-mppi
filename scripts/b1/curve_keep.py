"""Development lane-following proposal for an unoccupied curved H1 approach."""

from itertools import combinations

import numpy as np

from highway_mppi.seeds import route_pursuit_rate
from highway_mppi.types import Road


_CORNER_SIGNS = np.array(((1., 1.), (-1., 1.), (-1., -1.), (1., -1.)))
_EDGE_STARTS, _EDGE_ENDS = np.array(list(combinations(range(8), 2))).T


def reference_lane(observation):
    half_width = observation.road.lane_width / 2
    bounds = tuple((x, y - half_width, y + half_width) for x, y in observation.route.points)
    return Road(min(row[1] for row in bounds), max(row[2] for row in bounds),
                observation.road.lane_width, bounds)


def swept_footprint_in_lane(states, vehicle, lane, *, margin_m=0.005):
    """Enclose the oriented footprint between adjacent integrated poses."""
    if not np.isfinite(states).all():
        return False
    knots = np.asarray(lane.boundaries)
    half_length, half_width = vehicle.length_m / 2, vehicle.width_m / 2
    corners = _CORNER_SIGNS * (half_length, half_width)
    forward, left = corners.T
    yaw = states[:, 2:3]
    cos, sin = np.cos(yaw), np.sin(yaw)
    x = states[:, 0:1] + cos * forward - sin * left
    y = states[:, 1:2] + sin * forward + cos * left

    # The endpoint hull contains the corner chords for a linearly interpolated
    # center and yaw. Expand by the circular arc's maximum chord deviation.
    yaw_change = np.max(np.abs(np.diff(yaw[:, 0])), initial=0.0)
    arc_padding = np.hypot(half_length, half_width) * yaw_change**2 / 8
    padding = margin_m + (1 + lane.maximum_boundary_slope) * arc_padding
    lower, upper = lane.bounds_at(x)
    if np.any((y - lower < padding) | (upper - y < padding)
              | (x < knots[0, 0] + padding) | (x > knots[-1, 0] - padding)):
        return False

    first = slice(None, -1) if len(states) > 1 else slice(None)
    last = slice(1, None) if len(states) > 1 else slice(None)
    x = np.concatenate((x[first], x[last]), axis=1)
    y = np.concatenate((y[first], y[last]), axis=1)
    start_x, end_x = x[:, _EDGE_STARTS], x[:, _EDGE_ENDS]
    start_y, end_y = y[:, _EDGE_STARTS], y[:, _EDGE_ENDS]
    dx = end_x - start_x
    # Every edge of the endpoint hull joins two corners. Checking all corner
    # pairs at the intervening profile knots also covers concave lane edges.
    lo = np.searchsorted(knots[:, 0], np.minimum(start_x, end_x), side="right")
    hi = np.searchsorted(knots[:, 0], np.maximum(start_x, end_x), side="left")
    for offset in range(int(np.max(hi - lo, initial=0))):
        index = np.minimum(lo + offset, len(knots) - 1)
        at_x, low_y, high_y = np.moveaxis(knots[index], -1, 0)
        fraction = np.divide(at_x - start_x, dx, out=np.zeros_like(dx), where=dx != 0)
        at_y = start_y + fraction * (end_y - start_y)
        if np.any((index < hi) & ((at_y - low_y < padding) | (high_y - at_y < padding))):
            return False
    return True


def route_keep_controls(observation, model, config):
    """Propose a mildly decelerating or accelerating route-following horizon."""
    state = np.asarray(observation.state).copy()
    vehicle, timing = config.vehicle, config.timing
    target = min(observation.target_speed_m_s, 20.0)
    acceleration = np.clip((target - state[3]) / 2,
                           max(vehicle.ax_min_m_s2, -1.5), min(vehicle.ax_max_m_s2, 1.5))
    dt = timing.planner_dt_s
    points = np.asarray(observation.route.points)
    controls = np.empty((timing.horizon_steps, 2))
    for command in controls:
        command[:] = acceleration, route_pursuit_rate(state, points, vehicle, dt)
        state = model.step(state, command, dt)
    return controls

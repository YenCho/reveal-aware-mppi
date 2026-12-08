"""Algebraic dynamic-bicycle seeds, counted inside each mode's rollout quota.

The bank never integrates a model or reads a scene, event schedule, goal, or
future actor replay. Every returned sequence still needs the ordinary sampled
rollout, dense footprint check, and stopping extension. The small offline
calibration search is deliberately separate from online proposal generation.
"""

from math import atan, atan2, hypot, sin

import numpy as np


def steering_acceleration_gain(speed_m_s, vehicle):
    """Steady linear-bicycle steering / lateral-acceleration coefficient.

    The legacy kinematic seed uses only L/v**2. The second term is the familiar
    understeer coefficient from front/rear axle cornering stiffness. Tire force
    saturation and transient response remain the shared model's responsibility.
    """
    wheelbase = vehicle.lf_m + vehicle.lr_m
    speed = max(float(speed_m_s), vehicle.low_speed_m_s, 2.0)
    understeer = (
        vehicle.mass_kg
        / wheelbase
        * (
            vehicle.lr_m / vehicle.cornering_front_n_rad
            - vehicle.lf_m / vehicle.cornering_rear_n_rad
        )
    )
    return max(wheelbase / speed**2 + understeer, 1e-6)


def route_pursuit_rate(state, route_points, vehicle, dt):
    """Bounded steering-rate request to a point on the observed route."""
    speed = max(float(state[3]), 0.0)
    target_x = state[0] + max(5.0, 0.7 * speed)
    target_y = float(np.interp(target_x, route_points[:, 0], route_points[:, 1]))
    dx, dy = target_x - state[0], target_y - state[1]
    alpha = atan2(dy, dx) - state[2]
    curvature = 2 * sin(alpha) / hypot(dx, dy)
    desired = atan(steering_acceleration_gain(speed, vehicle) * max(speed, 2.0) ** 2 * curvature)
    desired = min(max(desired, -vehicle.steering_max_rad), vehicle.steering_max_rad)
    return min(max((desired - state[6]) / dt, -vehicle.steering_rate_max_rad_s), vehicle.steering_rate_max_rad_s)


def observed_lane_hazard_time(observation, config):
    """First constant-velocity footprint overlap time along the present lane.

    Lateral traffic in another lane does not trigger an urgent lane-change
    profile. This is proposal timing only; swept validation owns acceptance.
    """
    state = observation.state
    times = []
    for obstacle in observation.obstacles:
        half_width = (config.vehicle.width_m + obstacle.width) / 2
        half_width += config.validation.collision_margin_m
        if abs(obstacle.y - state[1]) > half_width:
            continue
        closing_speed = float(state[3]) - obstacle.vx
        clearance = obstacle.x - state[0] - (config.vehicle.length_m + obstacle.length) / 2
        clearance -= config.validation.collision_margin_m
        if closing_speed > 1e-6 and clearance >= 0:
            times.append(clearance / closing_speed)
    return min(times, default=float("inf"))


def _quintic_acceleration(times, duration, displacement, initial_velocity, initial_acceleration):
    """Acceleration of a quintic with specified initial derivatives and rest end."""
    # Work in normalized time to keep the 3x3 solve well conditioned across dt.
    velocity = initial_velocity * duration
    acceleration = initial_acceleration * duration**2
    coefficients = np.linalg.solve(
        np.array([[1.0, 1.0, 1.0], [3.0, 4.0, 5.0], [6.0, 12.0, 20.0]]),
        np.array(
            [displacement - velocity - acceleration / 2, -velocity - acceleration, -acceleration]
        ),
    )
    fraction = np.clip(times / duration, 0, 1)
    a = (
        acceleration
        + 6 * coefficients[0] * fraction
        + 12 * coefficients[1] * fraction**2
        + 20 * coefficients[2] * fraction**3
    ) / duration**2
    return np.where(times < duration - 1e-10, a, 0.0)


def dynamic_lane_seed(observation, config, mode, *, duration_s, longitudinal_acceleration=0.0):
    """Return one unverified, bounded feedforward seed without hidden rollouts."""
    if mode not in ("keep", "left", "right"):
        raise ValueError("dynamic seed requires keep, left, or right mode")
    n, dt = config.timing.horizon_steps, config.timing.planner_dt_s
    duration = min(max(float(duration_s), dt), n * dt)
    state = np.asarray(observation.state)
    speed = max(float(state[3]), 2.0)
    times = np.arange(n + 1) * dt
    terminal_x = state[0] + speed * n * dt
    reference = (
        0.0 if observation.route is None else float(observation.route.reference_at(terminal_x)[0])
    )
    offset = {"keep": 0, "left": 1, "right": -1}[mode] * observation.road.lane_width
    target = reference + offset
    coefficient = steering_acceleration_gain(speed, config.vehicle)
    lateral_velocity = state[3] * np.sin(state[2]) + state[4] * np.cos(state[2])
    # Match present steering in the first derivative boundary. This prevents
    # restarting an already moving car as if its lateral state were at rest.
    initial_acceleration = np.tan(state[6]) / coefficient
    acceleration = _quintic_acceleration(
        times, duration, target - state[1], lateral_velocity, initial_acceleration
    )
    desired_steering = np.arctan(coefficient * acceleration)
    desired_steering = np.clip(
        desired_steering, -config.vehicle.steering_max_rad, config.vehicle.steering_max_rad
    )
    desired_steering[0] = state[6]
    controls = np.column_stack(
        [np.full(n, longitudinal_acceleration), np.diff(desired_steering) / dt]
    )
    controls[:, 0] = np.clip(controls[:, 0], config.vehicle.ax_min_m_s2, config.vehicle.ax_max_m_s2)
    controls[:, 1] = np.clip(
        controls[:, 1],
        -config.vehicle.steering_rate_max_rad_s,
        config.vehicle.steering_rate_max_rad_s,
    )
    return controls


def deterministic_seed_bank(observation, config, mode, legacy_center, *, max_count=2):
    """Return up to two proposals that replace rows inside an existing quota.

    A short, observed-TTC-conditioned lateral profile is paired with the same
    maneuver under moderate longitudinal deceleration. No seed is appended to
    the total batch. A normal straight-route keep and brake retain their legacy
    proposal; route acquisition also gets a dynamic tracking seed.
    """
    if max_count < 1:
        return np.empty((0, config.timing.horizon_steps, 2)), []
    legacy = np.asarray(legacy_center, dtype=float).copy()
    if mode == "brake":
        return legacy[None], ["legacy_brake"]
    horizon = config.timing.horizon_s
    if mode == "keep":
        end_x = observation.state[0] + max(float(observation.state[3]), 0.0) * horizon
        reference = (
            0.0 if observation.route is None else float(observation.route.reference_at(end_x)[0])
        )
        if abs(reference - observation.state[1]) <= 0.1:
            return legacy[None], ["legacy_keep"]
        dynamic = dynamic_lane_seed(observation, config, mode, duration_s=min(2.0, horizon))
        bank, labels = [dynamic, legacy], ["dynamic_route", "legacy_keep"]
    else:
        hazard_time = observed_lane_hazard_time(observation, config)
        # The 1.4 s floor was checked at both 200 ms and 50 ms control grids.
        # A 1.2 s quintic can saturate the fine-grid bicycle and leave a yaw
        # transient that makes its otherwise clear stopping extension depart.
        duration = float(np.clip(0.85 * hazard_time, 1.4, 2.0))
        # Align the designed zero-steering endpoint to the zero-order-hold grid.
        dt = config.timing.planner_dt_s
        duration = min(np.ceil(duration / dt - 1e-10) * dt, horizon)
        bank = [
            dynamic_lane_seed(observation, config, mode, duration_s=duration),
            dynamic_lane_seed(
                observation,
                config,
                mode,
                duration_s=duration,
                longitudinal_acceleration=max(config.vehicle.ax_min_m_s2, -2.0),
            ),
        ]
        labels = ["dynamic_lateral", "dynamic_lateral_brake"]
    return np.asarray(bank[:max_count]), labels[:max_count]


def observed_braking_risk(observation, config):
    """Report present-lane closing clearance, without replay or future state.

    The relative-speed stopping distance assumes that the observed lead keeps
    its current velocity. It orders unverified proposals only; the common dense
    footprint and braking validator remain the complete acceptance criterion.
    """
    risks = []
    ego = observation.state
    deceleration = max(-config.vehicle.ax_min_m_s2, 1e-9)
    for obstacle in observation.obstacles:
        lateral_overlap = (config.vehicle.width_m + obstacle.width) / 2
        lateral_overlap += config.validation.collision_margin_m
        if abs(obstacle.y - ego[1]) > lateral_overlap:
            continue
        closing = float(ego[3]) - obstacle.vx
        clearance = obstacle.x - ego[0] - (config.vehicle.length_m + obstacle.length) / 2
        clearance -= config.validation.collision_margin_m
        if closing <= 1e-6 or clearance < 0:
            continue
        risks.append(
            {
                "overlap_time_s": float(clearance / closing),
                "closing_speed_m_s": float(closing),
                "clearance_m": float(clearance),
                "relative_braking_margin_m": float(clearance - closing**2 / (2 * deceleration)),
            }
        )
    return min(risks, key=lambda row: row["overlap_time_s"], default=None)


def _causal_lateral_order(observation, config):
    """Order sides by visible road/traffic room, with stable tie breaking."""
    speed = max(float(observation.state[3]), 0.0)
    terminal_x = observation.state[0] + speed * config.timing.horizon_s
    route_y = (
        0.0 if observation.route is None else float(observation.route.reference_at(terminal_x)[0])
    )
    lower, upper = observation.road.bounds_at(terminal_x)
    half_width = config.vehicle.width_m / 2 + config.validation.road_margin_m
    scores = {}
    for mode, sign in (("left", 1), ("right", -1)):
        target_y = route_y + sign * observation.road.lane_width
        boundary_room = min(target_y - float(lower), float(upper) - target_y) - half_width
        # Only current constant-velocity positions are used, as in the shared
        # predictor. Nearby visible traffic breaks otherwise symmetric ties.
        traffic_room = observation.road.lane_width
        for obstacle in observation.obstacles:
            relative_x = obstacle.x + obstacle.vx * 1.4 - (observation.state[0] + speed * 1.4)
            if abs(relative_x) <= 2 * observation.road.lane_width + obstacle.length:
                traffic_room = min(
                    traffic_room,
                    abs(target_y - (obstacle.y + obstacle.vy * 1.4))
                    - (config.vehicle.width_m + obstacle.width) / 2
                    - config.validation.collision_margin_m,
                )
        scores[mode] = (boundary_room >= 0, boundary_room, traffic_room)
    return sorted(("left", "right"), key=lambda mode: scores[mode], reverse=True)


def causal_candidate_seeds(observation, config, centers, *, strong=False):
    """Existing lateral seeds ordered for a few pre-batch dense slots.

    ``strong=False`` changes execution order only: the four control arrays are
    exactly the v2 left/right and coast/moderate-brake bank. With ``strong`` a
    separate experiment prepends two combined steering/braking proposals when
    a currently observed closing actor leaves little relative braking margin.
    Nothing here integrates a trajectory, assigns safety, reads scene identity,
    reads an event schedule, or uses the goal. Every attempted proposal consumes
    one member of the caller's requested K, even if coarse checking is bypassed.
    """
    center_values = (
        centers
        if not isinstance(centers, dict)
        else [centers[mode] for mode in ("keep", "brake", "left", "right")]
    )
    sides = _causal_lateral_order(observation, config)
    banks = {}
    for mode in sides:
        index = {"left": 2, "right": 3}[mode]
        banks[mode] = deterministic_seed_bank(
            observation, config, mode, center_values[index], max_count=2
        )
    risk = observed_braking_risk(observation, config)
    proposals = []
    if (
        strong
        and risk is not None
        and risk["overlap_time_s"] <= 1.0
        and risk["closing_speed_m_s"] >= 2.0
        and risk["relative_braking_margin_m"] <= 1.0
    ):
        # These short profiles are an explicit additional train/dev ablation.
        # Their transient dynamics can fool a coarse swept bound, so the caller
        # reserves limited dense slots independently of coarse validity.
        for duration, acceleration in ((1.3, -6.0), (1.4, -7.0)):
            mode = sides[0]
            proposals.append(
                {
                    "mode": mode,
                    "controls": dynamic_lane_seed(
                        observation,
                        config,
                        mode,
                        duration_s=duration,
                        longitudinal_acceleration=max(config.vehicle.ax_min_m_s2, acceleration),
                    ),
                    "label": f"strong_lateral_{duration:.1f}s_{acceleration:.0f}ax",
                    "metadata": {"strong": True, "duration_s": duration, **risk},
                }
            )
    for variant in range(2):
        for mode in sides:
            bank, labels = banks[mode]
            proposals.append(
                {
                    "mode": mode,
                    "controls": bank[variant].copy(),
                    "label": labels[variant],
                    "metadata": {"strong": False, "observed_risk": risk},
                }
            )
    return proposals

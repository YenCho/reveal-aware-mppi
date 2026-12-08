"""Fixed-quota B1 physical proposals for CARLA, including low-speed maneuvers.

The preserved CPU seed bank assumes a vehicle already moving forwards. Its
coasting/braking lateral seeds cannot leave rest. These algebraic proposals
replace existing deterministic rows; the B1 rollout, dense validation, stopping
extension, K limit and wall-clock admission remain unchanged.
"""

from __future__ import annotations

import numpy as np
from dataclasses import replace
from math import atan2, cos, hypot, sin, tan

from scripts.b1.curve_keep import reference_lane, route_keep_controls, swept_footprint_in_lane
from highway_mppi.anytime import AnytimeFourModeMPPI
from highway_mppi.modes import MODES, active_modes
from highway_mppi.seeds import steering_acceleration_gain
from highway_mppi.types import ROUTE_END_OBSTACLE_ID, PlannerStatus, Route


CURVE_KEEP_ORIGIN = "carla_curve_keep"


def low_speed_lane_change_seed(observation, config, mode, *, variant=0):
    """Bounded accelerating steering arcs; every returned proposal is unverified.

    Steering rises at the normal rate limit, holds briefly, then returns to
    zero. Unlike a fixed-speed lateral-acceleration formula, this curve does
    not countersteer before a car accelerating from rest has moved sideways.
    Two arcs occupy the two existing deterministic rows of each lateral mode.
    """
    if mode not in ("left", "right") or variant not in (0, 1):
        raise ValueError("A low-speed seed requires left/right and variant 0/1")
    reference_y = 0.0 if observation.route is None else float(observation.route.reference_at(observation.state[0])[0])
    offset = (1 if mode == "left" else -1) * observation.road.lane_width
    if abs(observation.state[1] - reference_y - offset) <= observation.road.lane_width / 2:
        # This mode's target lane has already been reached. Propose forward
        # tracking within it, rather than demanding another full lane shift.
        reference_yaw = 0.0 if observation.route is None else float(
            observation.route.reference_at(observation.state[0])[1])
        error = float(observation.state[2] - reference_yaw)
        if abs(error) > .08:
            # At rest, heading cannot be corrected by a lateral-acceleration
            # feedforward formula. Prepare the wheels before moving. This is
            # a deterministic mode proposal, with no controller/event state.
            n, dt = config.timing.horizon_steps, config.timing.planner_dt_s
            rate = config.vehicle.steering_rate_max_rad_s
            target_delta = float(np.clip(-1.2 * error, -.35, .35))
            times = np.arange(n + 1) * dt
            desired = observation.state[6] + np.clip(
                target_delta - observation.state[6], -rate * times, rate * times)
            wait = min(n * dt - .5, abs(target_delta - observation.state[6]) / rate + .1)
            ax = np.where(times[:-1] < wait, 0., min(1.5, config.vehicle.ax_max_m_s2))
            return np.column_stack((ax, np.clip(np.diff(desired) / dt, -rate, rate)))
        points = ((-100., offset), (1000., offset)) if observation.route is None else tuple(
            (x, y + offset) for x, y in observation.route.points)
        target = min(observation.target_speed_m_s, float(observation.state[3]) + 3.0)
        return accelerating_route_seed(replace(observation, route=Route(points),
                                               target_speed_m_s=target), config)
    n, dt = config.timing.horizon_steps, config.timing.planner_dt_s
    vehicle = config.vehicle
    state = np.asarray(observation.state)
    sign = 1.0 if mode == "left" else -1.0
    times = np.arange(n + 1) * dt
    horizon = n * dt
    speed = max(0.0, float(state[3]))
    acceleration = min(1.5, vehicle.ax_max_m_s2)
    end_x = state[0] + speed * horizon + 0.5 * acceleration * horizon**2
    reference = 0.0 if observation.route is None else float(observation.route.reference_at(end_x)[0])
    lateral_error = reference + sign * observation.road.lane_width - state[1]
    progress_scale = float(np.clip(sign * lateral_error / observation.road.lane_width, 0.0, 1.25))
    reference_yaw = 0.0 if observation.route is None else float(
        observation.route.reference_at(state[0])[1])
    heading_error = state[2] - reference_yaw
    peak = float(np.clip(
        (0.45 if variant == 0 else 0.35) * progress_scale / (1 + 0.45 * speed)
        - sign * 0.8 * heading_error, 0.05, vehicle.steering_max_rad))
    rate = vehicle.steering_rate_max_rad_s
    hold_until = (0.56 if variant == 0 else 0.72) * horizon
    # Keep the angle returning towards zero before the end of the horizon.
    hold_until = min(hold_until, max(0.0, horizon - peak / rate))
    desired = state[6] + np.clip(sign * peak - state[6], -rate * times, rate * times)
    returned = sign * np.maximum(0.0, peak - rate * np.maximum(times - hold_until, 0.0))
    desired = np.where(times > hold_until, returned, desired)
    desired[0] = state[6]
    controls = np.column_stack((np.full(n, acceleration), np.diff(desired) / dt))
    controls[:, 1] = np.clip(controls[:, 1], -rate, rate)
    return controls


def accelerating_route_seed(observation, config):
    """Track public route curvature with a changing longitudinal speed.

    The CPU dynamic-route seed assumes constant speed and coasting. On a
    highway it can keep selecting zero acceleration even far below the target.
    This algebraic feedforward proposal uses the accelerating x profile and
    smoothly removes present lateral/heading error; it still needs the common
    dense rollout and stopping proof.
    """
    state = observation.state
    n, dt = config.timing.horizon_steps, config.timing.planner_dt_s
    times = np.arange(n + 1) * dt
    duration = n * dt
    ax = float(np.clip((observation.target_speed_m_s - state[3]) / 2,
                       0.0, config.vehicle.ax_max_m_s2))
    speed = np.maximum(2.0, state[3] + ax * times)
    vx = max(0.0, float(state[3] * np.cos(state[2]) - state[4] * np.sin(state[2])))
    x = state[0] + vx * times + 0.5 * ax * times**2
    if observation.route is None:
        reference, headings = np.zeros(n + 1), np.zeros(n + 1)
    else:
        reference, headings = observation.route.reference_at(x)
    curvature = np.gradient(np.unwrap(headings), dt) / speed
    curvature = np.convolve(np.pad(curvature, (2, 2), mode="edge"), np.ones(5) / 5, mode="valid")
    gains = np.array([steering_acceleration_gain(value, config.vehicle) for value in speed])
    e0 = float(state[1] - reference[0])
    ev = float(state[3] * np.sin(state[2]) + state[4] * np.cos(state[2])
               - vx * np.tan(headings[0]))
    ea = float(np.tan(state[6]) / gains[0] - speed[0]**2 * curvature[0])
    # Quintic correction ends with zero position, velocity and acceleration.
    c3, c4, c5 = np.linalg.solve(
        np.array(((1., 1., 1.), (3., 4., 5.), (6., 12., 20.))),
        -np.array((e0 + ev * duration + .5 * ea * duration**2,
                   ev * duration + ea * duration**2, ea * duration**2)),
    )
    q = times / duration
    correction_accel = ea + (6 * c3 * q + 12 * c4 * q**2 + 20 * c5 * q**3) / duration**2
    desired = np.arctan(gains * (speed**2 * curvature + correction_accel))
    desired = np.clip(desired, -config.vehicle.steering_max_rad, config.vehicle.steering_max_rad)
    desired[0] = state[6]
    controls = np.column_stack((np.full(n, ax), np.diff(desired) / dt))
    controls[:, 1] = np.clip(controls[:, 1], -config.vehicle.steering_rate_max_rad_s,
                             config.vehicle.steering_rate_max_rad_s)
    return controls


def branch_recovery_seed(observation, config, *, lane_offset=0.0):
    """Align to a route lane, then leave a centered braking suffix."""
    state, vehicle = observation.state, config.vehicle
    dt, count = config.timing.planner_dt_s, config.timing.horizon_steps
    times = np.arange(count + 1) * dt
    brake_steps = min(count, max(1, round(0.45 / dt)))
    brake_start = count - brake_steps
    route = observation.route
    preparation_steps = 0
    preparation_angle = 0.0
    if lane_offset and state[3] < 0.25:
        reference_y, heading = route.reference_at(state[0])
        yaw_error = heading + atan2(reference_y + lane_offset - state[1], 4.0) - state[2]
        # Set a modest inward steering angle before advancing from rest at the
        # road edge. Readback on the next cycle determines the remaining hold.
        preparation_angle = float(np.clip(1.5 * yaw_error, -0.12, 0.12))
        turn_per_tick = vehicle.steering_rate_max_rad_s * dt
        preparation_steps = min(count // 4, round(abs(preparation_angle - state[6]) / turn_per_tick))
    drive_speed = min(observation.target_speed_m_s, 3.0 if lane_offset else 5.25)
    drive_accel = min(vehicle.ax_max_m_s2, 2.5)
    brake_accel = max(vehicle.ax_min_m_s2, -3.0)
    moving_time = np.maximum(0.0, times - preparation_steps * dt)
    speed = np.maximum(state[3], np.minimum(drive_speed, state[3] + drive_accel * moving_time))
    if lane_offset and state[3] > drive_speed:
        # The car may enter this stage faster than the alignment target.
        # Reduce speed gradually so that the occupied lane keeps its proof.
        slowdown = max(vehicle.ax_min_m_s2, -1.0)
        speed = np.maximum(drive_speed, state[3] + slowdown * moving_time)
    speed[brake_start:] = np.maximum(0.0, speed[brake_start] + brake_accel * times[:brake_steps + 1])
    distance = np.r_[0.0, np.cumsum((speed[:-1] + speed[1:]) * (dt / 2))]
    x = state[0] + distance * np.cos(state[2])
    reference, headings = route.reference_at(x)
    wheelbase = vehicle.lf_m + vehicle.lr_m
    _, ahead = route.reference_at(x + wheelbase)
    _, behind = route.reference_at(x - wheelbase)
    route_curvature = (ahead - behind) / (2 * wheelbase)

    # Match the present slope and bring the lateral offset to zero over the
    # available travel. The cubic stays in distance coordinates at a stop.
    length = max(distance[-1] if lane_offset else 0.7 * distance[-1], wheelbase)
    fraction = np.minimum(distance / length, 1.0)
    offset = state[1] - reference[0] - lane_offset
    slope = np.tan(state[2]) - np.tan(headings[0])
    derivative = 6 * offset / length * fraction * (fraction - 1) + slope * (
        3 * fraction**2 - 4 * fraction + 1
    )
    second = 6 * offset / length**2 * (2 * fraction - 1) + slope / length * (6 * fraction - 4)
    curvature = route_curvature + np.where(fraction < 1.0, second, 0.0) / (
        1 + (derivative + np.tan(headings))**2
    )**1.5
    model_speed = np.maximum(speed, vehicle.low_speed_m_s)
    gains = np.array([steering_acceleration_gain(v, vehicle) * v**2 for v in model_speed])
    desired = np.clip(np.arctan(gains * curvature), -vehicle.steering_max_rad, vehicle.steering_max_rad)
    desired[1:preparation_steps + 1] = preparation_angle
    desired[brake_start:] = 0.0

    controls = np.column_stack((np.diff(speed) / dt, np.empty(count)))
    steering = state[6]
    max_change = vehicle.steering_rate_max_rad_s * dt
    for index, target in enumerate(desired[1:]):
        change = max(-max_change, min(max_change, target - steering))
        controls[index, 1] = change / dt
        steering += change
    return controls


def _branch_recovery_needed(observation, config, blocker_id):
    state, vehicle = observation.state, config.vehicle
    if (blocker_id is None or observation.route is None or observation.target_speed_m_s <= 1.0
            or not 0 <= state[3] < 4.0 or cos(state[2]) < 0.5):
        return False
    reference, heading = map(float, observation.route.reference_at(state[0]))
    angle = state[2] - heading
    lateral_extent = (vehicle.length_m * abs(sin(angle)) + vehicle.width_m * abs(cos(angle))) / 2
    if abs((state[1] - reference) * cos(heading)) + lateral_extent <= observation.road.lane_width / 2:
        return False
    ego_rear = state[0] - (vehicle.length_m * abs(cos(state[2]))
                          + vehicle.width_m * abs(sin(state[2]))) / 2
    for actor in observation.obstacles:
        if actor.actor_id == blocker_id and hypot(actor.vx, actor.vy) <= 0.5:
            far_edge = actor.x + (actor.length * abs(cos(actor.yaw)) + actor.width * abs(sin(actor.yaw))) / 2
            return far_edge + config.validation.collision_margin_m < ego_rear
    return False


def _branch_recovery_proposal(observation, config):
    state = observation.state
    reference, _ = observation.route.reference_at(state[0])
    offset = state[1] - reference
    width = observation.road.lane_width
    adjacent_mode = "left" if offset > 0 else "right"
    adjacent_offset = width if offset > 0 else -width
    if (abs(offset - adjacent_offset) <= width / 2
            and active_modes(observation, config)[MODES.index(adjacent_mode)]):
        return {"mode": adjacent_mode, "label": "carla_branch_recovery_in_lane",
                "controls": branch_recovery_seed(observation, config, lane_offset=adjacent_offset)}
    return {"mode": "keep", "label": "carla_branch_recovery",
            "controls": branch_recovery_seed(observation, config)}


def _reachable_route_blocker(observation, config, *, lane_offset=0.0):
    """Observed footprint overlap in an offset route's stopping range.

    Constant-velocity TTC is infinite at rest, even beside a stopped blocker.
    This conservative geometric proposal trigger uses no event or future scene
    data. It does not assign safety; every resulting seed is still verified.
    """
    state, vehicle = observation.state, config.vehicle
    duration = config.timing.horizon_s
    speed = max(0.0, float(state[3]))
    end_speed = speed + max(0.0, vehicle.ax_max_m_s2) * duration
    reach = (speed * duration + .5 * max(0.0, vehicle.ax_max_m_s2) * duration**2
             + config.carla_braking_response.stopping_distance(end_speed, vehicle))
    ego_half_x = (vehicle.length_m / 2 * abs(np.cos(state[2]))
                  + vehicle.width_m / 2 * abs(np.sin(state[2])))
    ego_half_y = (vehicle.length_m / 2 * abs(np.sin(state[2]))
                  + vehicle.width_m / 2 * abs(np.cos(state[2])))
    margin = config.validation.collision_margin_m
    for obstacle in observation.obstacles:
        half_x = (obstacle.length / 2 * abs(np.cos(obstacle.yaw))
                  + obstacle.width / 2 * abs(np.sin(obstacle.yaw)))
        half_y = (obstacle.length / 2 * abs(np.sin(obstacle.yaw))
                  + obstacle.width / 2 * abs(np.cos(obstacle.yaw)))
        if obstacle.x + half_x < state[0] - ego_half_x - margin:
            continue
        reference = 0.0 if observation.route is None else float(
            observation.route.reference_at(obstacle.x)[0])
        if abs(obstacle.y - reference - lane_offset) > ego_half_y + half_y + margin:
            continue
        clearance = obstacle.x - state[0] - ego_half_x - half_x - margin
        if clearance <= reach:
            return True
    return False


def _occupied_slice(obstacle, x):
    """Exact interval of an oriented vehicle at a single road-frame x."""
    dx = x - obstacle.x
    c, s = cos(obstacle.yaw), sin(obstacle.yaw)
    low, high = -float("inf"), float("inf")
    # Both oriented rectangle axes constrain the same lateral coordinate.
    for ax, ay, half in ((c, s, obstacle.length / 2), (-s, c, obstacle.width / 2)):
        if abs(ay) < 1e-12:
            if abs(ax * dx) > half:
                return None
        else:
            ends = ((-half - ax * dx) / ay, (half - ax * dx) / ay)
            low, high = max(low, min(ends)), min(high, max(ends))
    return (obstacle.y + low, obstacle.y + high) if low < high else None


def _closed_section_ahead(observation, config):
    """Find a cross-section with no physical ego-width gap, from rest only."""
    vehicle, horizon = config.vehicle, config.timing.horizon_s
    ego_x = observation.state[0]
    speed = vehicle.ax_max_m_s2 * horizon
    # From the ego nose: reach from rest over one horizon, its stopping
    # distance, and one ego length of standstill clearance before the wall.
    stopping = config.carla_braking_response.stopping_distance(speed, vehicle)
    lookahead = .5 * speed * horizon + stopping + vehicle.length_m
    yaw = observation.state[2]
    front = ego_x + (vehicle.length_m * abs(cos(yaw)) + vehicle.width_m * abs(sin(yaw))) / 2
    parked = [actor for actor in observation.obstacles if actor.actor_id != ROUTE_END_OBSTACLE_ID
              and hypot(actor.vx, actor.vy) <= 1e-4]
    for station in sorted({actor.x for actor in parked if front < actor.x <= front + lookahead}):
        lower, upper = map(float, observation.road.bounds_at(station))
        occupied = sorted(interval for actor in parked
                          if (interval := _occupied_slice(actor, station)) is not None)
        occupied_to = lower
        for low, high in occupied:
            if high <= occupied_to or low >= upper:
                continue
            if low - occupied_to >= vehicle.width_m:
                break
            occupied_to = max(occupied_to, high)
        else:
            if upper - occupied_to < vehicle.width_m and occupied_to > lower:
                return float(station)
    return None


class CarlaB1Planner(AnytimeFourModeMPPI):
    """B1's fixed mode quotas with physical CARLA feedforward proposals.

    There is no reveal-triggered reset, adaptive allocation, maneuver lock,
    or route-goal substitution. Every added deterministic proposal replaces
    an ordinary mode slot and passes the original admission and stop proof.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.h1_curve_stop = False
        self.h1_curve_keep = False
        self._curve_keep_lane = None
        self._carla_recovery_seed_count = 0
        self._carla_open_side_variants = {"left": 0, "right": 0}
        self._carla_prioritized_escape = None
        self._carla_closed_section = None

    def verify_fallback_stop(self, observation, *, deadline_at_s):
        if self.h1_curve_stop and self._curve_stop_needed(observation):
            proof = self.validator.route_braking_continuation(
                observation, deadline_at_s=deadline_at_s, clock=self.clock
            )
            return proof, True
        return super().verify_fallback_stop(observation, deadline_at_s=deadline_at_s)

    def fallback_time_reserve_s(self, observation):
        # Timed route-stop replay takes about 15 ms on the development host.
        base = super().fallback_time_reserve_s(observation)
        return max(base, 0.016) if self.h1_curve_stop and self._curve_stop_needed(observation) else base

    def _curve_stop_needed(self, observation):
        length = self.config.carla_braking_response.stopping_distance(
            max(0.0, float(observation.state[3])), self.config.vehicle
        )
        return self._empty_curved_approach(observation, length)

    @staticmethod
    def _empty_curved_approach(observation, length):
        # Compare the observed route with its initial tangent over the lookahead.
        route = observation.route
        if route is None or any(actor.actor_id != ROUTE_END_OBSTACLE_ID for actor in observation.obstacles):
            return False
        x = float(observation.state[0])
        center, heading = map(float, route.reference_at(x))
        end = min(route.points[-1][0], x + length * cos(heading))
        nearby = np.array([point for point, _ in route.points if x < point < end] + [end])
        reference, _ = route.reference_at(nearby)
        tangent = center + (nearby - x) * tan(heading)
        return bool(np.any(np.abs(reference - tangent) >= observation.road.lane_width / 2))

    def approve_verified_candidate(self, origin, observation, verified):
        if origin != CURVE_KEEP_ORIGIN:
            return super().approve_verified_candidate(origin, observation, verified)
        lane, vehicle = self._curve_keep_lane, self.config.vehicle
        if not swept_footprint_in_lane(verified.states, vehicle, lane):
            return False
        delayed = self.validator.horizon_response_states(observation.state, verified.controls)
        return swept_footprint_in_lane(delayed, vehicle, lane)

    def blocked_hold_candidate(self):
        if self._carla_closed_section is None:
            return None
        controls = np.zeros((self.config.timing.horizon_steps, 2))
        controls[:, 0] = self.config.vehicle.ax_min_m_s2
        return {"mode": "brake", "controls": controls, "label": "carla_blocked_hold"}

    def _is_hold(self, controls):
        return bool(len(controls) and np.all(controls[:, 0] == self.config.vehicle.ax_min_m_s2))

    def candidate_wins(self, candidate, incumbent, cost, incumbent_cost):
        # Every contender has just passed the same current-observation proof.
        if self._curve_keep_lane is not None and incumbent is not None:
            follows_lane = candidate[3] == CURVE_KEEP_ORIGIN
            incumbent_follows = incumbent[3] == CURVE_KEEP_ORIGIN
            if follows_lane != incumbent_follows:
                return follows_lane
        if self._carla_closed_section is not None and incumbent is not None:
            candidate_holds, incumbent_holds = self._is_hold(candidate[0]), self._is_hold(incumbent[0])
            if candidate_holds != incumbent_holds:
                return candidate_holds
        # Compare task cost instead of replacing a cheaper executable suffix
        # solely because a newly sampled sequence is available.
        return incumbent is None or cost < incumbent_cost

    def retained_candidate_controls(self, observation, sequence):
        """Compare fresh candidates over the same 2.5 s objective horizon."""
        return sequence.remaining_horizon(
            self.config.timing.planner_dt_s, self.config.timing.horizon_steps,
            [self.config.vehicle.ax_min_m_s2, 0.0],
        )

    def direct_candidate_seeds(self, observation, centers, *, hazard, incumbent_available):
        self._carla_prioritized_escape = None
        hold = self.blocked_hold_candidate()
        if hold is not None:
            return [hold]
        if 0 <= observation.state[3] < 2.0 and observation.target_speed_m_s > 1.0:
            centre_blocked = _reachable_route_blocker(observation, self.config)
            if hazard or centre_blocked:
                proposals = [{"mode": mode, "controls": low_speed_lane_change_seed(
                    observation, self.config, mode), "label": f"carla_low_speed_{mode}_0"}
                        for mode in ("left", "right")]
                if centre_blocked:
                    width = observation.road.lane_width
                    blocked = [_reachable_route_blocker(observation, self.config, lane_offset=offset)
                               for offset in (width, -width)]
                    active = active_modes(observation, self.config)
                    if blocked[0] != blocked[1]:
                        open_index = 1 if blocked[0] else 0
                        # An absent adjacent lane is not an observed clear
                        # escape. All proposals still need their usual proof.
                        if active[MODES.index(proposals[open_index]["mode"])]:
                            candidate = proposals[open_index]
                            mode = candidate["mode"]
                            variant = self._carla_open_side_variants[mode]
                            if variant:
                                candidate.update(controls=low_speed_lane_change_seed(
                                    observation, self.config, mode, variant=variant),
                                    label=f"carla_low_speed_{mode}_{variant}")
                            candidate["observed_only_open_side"] = True
                            self._carla_prioritized_escape = (mode, variant, candidate["label"])
                            if open_index:
                                proposals.reverse()
                return proposals
        proposals = super().direct_candidate_seeds(
            observation, centers, hazard=hazard, incumbent_available=incumbent_available)
        if self._curve_keep_lane is not None and not hazard:
            controls = route_keep_controls(observation, self.model, self.config)
            return [{"mode": "keep", "controls": controls, "label": CURVE_KEEP_ORIGIN}, *proposals[:1]]
        if not hazard and observation.target_speed_m_s - observation.state[3] > .5:
            if (getattr(self, "h2_branch_recovery", False)
                    and _branch_recovery_needed(observation, self.config, self.h2_route_blocker_id)):
                accelerating = _branch_recovery_proposal(observation, self.config)
            else:
                accelerating = {"mode": "keep", "controls": accelerating_route_seed(observation, self.config),
                                "label": "carla_accelerating_route"}
            return [accelerating, *proposals[:1]]
        return proposals

    def prepare_stream(self, observation, centers, samples):
        stream = super().prepare_stream(observation, centers, samples)
        if 0 <= observation.state[3] < 2.0 and observation.target_speed_m_s > 1.0:
            for index, mode in ((2, "left"), (3, "right")):
                rows = np.flatnonzero((stream["ids"] == index) & stream["deterministic"])
                for variant, row in enumerate(rows[:2]):
                    stream["raw"][row] = low_speed_lane_change_seed(observation, self.config, mode,
                                                                   variant=variant)
                    stream["seed_labels"][int(row)] = f"carla_low_speed_{mode}_{variant}"
                    self._carla_recovery_seed_count += 1
            stream["controls"] = self.bounded_sequence(stream["raw"])
        return stream

    def _record_open_side_proof(self, diagnostics):
        """Alternate existing arcs only after an observed rejected dense proof."""
        selected = self._carla_prioritized_escape
        if selected is None:
            return
        mode, variant, origin = selected
        proof = next((row for row in diagnostics.get("candidate_proofs", ())
                      if row.get("origin") == origin and "accepted" in row), None)
        if proof is None:
            proof = next((row for row in diagnostics.get("candidate_validation_order", ())
                          if row.get("origin") == origin and row.get("validation_started")
                          and "accepted" in row), None)
        # A deferred or budget-denied proposal is not evidence about this arc.
        if proof is None:
            return
        accepted = bool(proof["accepted"])
        self._carla_open_side_variants[mode] = variant if accepted else 1 - variant
        diagnostics["carla_open_side_proof"] = {
            "mode": mode, "origin": origin, "accepted": accepted,
            "next_variant": self._carla_open_side_variants[mode],
        }

    def plan(self, observation):
        self._carla_recovery_seed_count = 0
        self._carla_prioritized_escape = None
        self._carla_closed_section = (_closed_section_ahead(observation, self.config)
                                      if self.validator.is_stopped(observation.state) else None)
        self._curve_keep_lane = None
        if self.h1_curve_keep:
            lookahead = max(20.0, float(observation.state[3]) * self.config.timing.horizon_s)
            if observation.target_speed_m_s > 1.0 and self._empty_curved_approach(observation, lookahead):
                lane = reference_lane(observation)
                if swept_footprint_in_lane(observation.state[None], self.config.vehicle, lane, margin_m=0.0):
                    self._curve_keep_lane = lane
        output = super().plan(observation)
        self._record_open_side_proof(output.diagnostics)
        output.diagnostics["carla_blocked_hold"] = {
            "section_x_m": self._carla_closed_section,
            "verified_hold_selected": bool(self._carla_closed_section is not None
                                           and output.status == PlannerStatus.VALID
                                           and self._is_hold(output.controls)),
        }
        output.diagnostics.update(carla_proposal_profile="B1_fixed_quota_carla",
                                  carla_recovery_seed_count=self._carla_recovery_seed_count)
        if self._curve_keep_lane is not None:
            output.diagnostics["h1_curve_keep_eligible"] = True
            output.diagnostics["h1_curve_keep_selected"] = (
                output.diagnostics.get("selected_candidate_origin") == CURVE_KEEP_ORIGIN
            )
        return output

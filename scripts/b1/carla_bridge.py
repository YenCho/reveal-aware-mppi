"""Map a finite CARLA lane route into B1's fixed, right-handed road frame.

This bridge uses simulator ground truth, not sensor perception. It follows one
lane and its successors; choosing a merge/exit lane is a separate route task.
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import carla
import numpy as np

from highway_mppi.carla_adapter import InputMapper, RoadFrame, state_from_carla
from highway_mppi.types import ROUTE_END_OBSTACLE_ID, Observation, Obstacle, Road, Route


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def normalize_stationary_state(state, validation):
    """Remove only bounded reverse jitter from a nearly stationary sample.

    The forward-only predictor rejects any negative longitudinal velocity.
    CARLA suspension/brake noise is often a few millimetres per second at
    rest; retain the raw sample separately and never hide meaningful reverse
    motion, lateral motion, or a rotating vehicle.
    """
    result = np.asarray(state, dtype=float).copy()
    if result.shape != (7,) or not np.isfinite(result).all():
        raise ValueError("state must contain seven finite values")
    tolerance = min(0.05, validation.stop_speed_m_s)
    if (-tolerance <= result[3] < 0
            and math.hypot(result[3], result[4]) <= tolerance
            and abs(result[5]) <= validation.stop_yaw_rate_rad_s):
        result[3] = 0.0
    return result


def conservative_road_envelope(road: Road, max_slope=0.2) -> Road:
    """Return a slope-limited subset of a sampled piecewise-linear corridor.

    Lower bounds become a Lipschitz majorant; upper bounds become a minorant.
    Two passes propagate steep contractions backwards and delay expansions,
    preserving containment between knots as well as at the sampled knots.
    """
    if not math.isfinite(max_slope) or max_slope <= 0:
        raise ValueError("max_slope must be finite and positive")
    if not road.boundaries:
        return road
    points = np.array(road.boundaries)
    lower, upper = points[:, 1].copy(), points[:, 2].copy()
    for index in range(1, len(points)):
        change = max_slope * (points[index, 0] - points[index - 1, 0])
        lower[index] = max(lower[index], lower[index - 1] - change)
        upper[index] = min(upper[index], upper[index - 1] + change)
    for index in range(len(points) - 2, -1, -1):
        change = max_slope * (points[index + 1, 0] - points[index, 0])
        lower[index] = max(lower[index], lower[index + 1] - change)
        upper[index] = min(upper[index], upper[index + 1] + change)
    if np.any(lower >= upper):
        raise ValueError("The slope-limited inner road corridor is empty; shorten the route")
    return Road(float(lower.min()), float(upper.max()), road.lane_width,
                tuple(zip(points[:, 0].tolist(), lower.tolist(), upper.tolist())))


def footprint_in_road(state, vehicle, road: Road, margin_m=0.0) -> bool:
    """Check a yawed rectangular footprint against the sampled raw corridor.

    At every footprint vertex and road-profile breakpoint, polygon vertical
    sections must fit between the linear road bounds. These are all possible
    extrema; no global slope allowance or swept-motion envelope is involved.
    """
    state = np.asarray(state, dtype=float)
    if state.shape != (7,) or not np.isfinite(state).all():
        raise ValueError("state must contain seven finite values")
    if not math.isfinite(margin_m) or margin_m < 0:
        raise ValueError("margin_m must be finite and nonnegative")
    corners = np.array(((1, 1), (-1, 1), (-1, -1), (1, -1)), dtype=float)
    corners *= (vehicle.length_m / 2, vehicle.width_m / 2)
    c, s = math.cos(state[2]), math.sin(state[2])
    corners = corners @ np.array(((c, s), (-s, c))) + state[:2]
    minimum, maximum = corners[:, 0].min(), corners[:, 0].max()
    knots = corners[:, 0]
    if road.boundaries:
        profile = np.asarray(road.boundaries)
        if minimum < profile[0, 0] - 1e-8 or maximum > profile[-1, 0] + 1e-8:
            return False
        knots = np.r_[knots, profile[(profile[:, 0] >= minimum) & (profile[:, 0] <= maximum), 0]]
    for x in np.unique(knots):
        ys = []
        for start, end in zip(corners, np.roll(corners, -1, axis=0)):
            if min(start[0], end[0]) - 1e-8 <= x <= max(start[0], end[0]) + 1e-8:
                if abs(end[0] - start[0]) < 1e-10:
                    ys.extend((start[1], end[1]))
                else:
                    fraction = np.clip((x - start[0]) / (end[0] - start[0]), 0, 1)
                    ys.append(float(start[1] + fraction * (end[1] - start[1])))
        lower, upper = road.bounds_at(x)
        if not ys or min(ys) < lower + margin_m - 1e-8 or max(ys) > upper - margin_m + 1e-8:
            return False
    return True


def obstacle_from_carla(actor, actor_snapshot, frame: RoadFrame) -> Obstacle:
    """Use the bounding-box centre and orientation, rather than actor origin."""
    transform = actor_snapshot.get_transform()
    box = actor.bounding_box
    centre = transform.transform(carla.Location(
        x=box.location.x, y=box.location.y, z=box.location.z,
    ))
    x, y = frame.position(centre.x, centre.y)
    theta = math.radians(frame.yaw_deg)
    c, s = math.cos(theta), math.sin(theta)
    velocity = actor_snapshot.get_velocity()
    # Match the ego adapter's reported COM-velocity assumption. An exact box
    # centre velocity would require a calibrated COM-to-box offset.
    vx, vy = velocity.x, velocity.y
    return Obstacle(
        x=x, y=y, length=2 * box.extent.x, width=2 * box.extent.y,
        yaw=_wrap(theta - math.radians(transform.rotation.yaw + box.rotation.yaw)),
        vx=c * vx + s * vy, vy=s * vx - c * vy, actor_id=str(actor.id),
    )


def _adjacent_edge(waypoint, side):
    """Find an edge across contiguous driving lanes on the same carriageway."""
    current = waypoint
    visited = set()
    direction = waypoint.transform.get_forward_vector()
    while True:
        key = (current.road_id, current.section_id, current.lane_id)
        if key in visited:
            raise ValueError("Cyclic CARLA lane adjacency")
        visited.add(key)
        neighbour = getattr(current, f"get_{side}_lane")()
        if neighbour is None or neighbour.lane_type != carla.LaneType.Driving:
            break
        if (neighbour.road_id, neighbour.section_id) != (waypoint.road_id, waypoint.section_id):
            break
        forward = neighbour.transform.get_forward_vector()
        if direction.x * forward.x + direction.y * forward.y < 0.5:
            break
        if neighbour.lane_width <= 0.01:
            break
        # Adjacency must not turn separated roads into one filled corridor.
        a, b = current.transform.location, neighbour.transform.location
        expected = (current.lane_width + neighbour.lane_width) / 2
        if abs(math.hypot(a.x - b.x, a.y - b.y) - expected) > 0.2:
            raise ValueError("Noncontiguous adjacent lanes cannot form a B1 corridor")
        current = neighbour
    pose = current.transform
    angle = math.radians(pose.rotation.yaw)
    sign = 1 if side == "left" else -1
    return (
        pose.location.x + sign * math.sin(angle) * current.lane_width / 2,
        pose.location.y - sign * math.cos(angle) * current.lane_width / 2,
    )


class B1CarlaBridge:
    """Keep route, retained B1 inputs and observations in one immutable frame.

    Curves are supported within a bounded slope in the initial frame. The route
    ends before a sharper bend; a virtual wall prevents B1 from extrapolating
    finite road ends. Proof geometry is an inner envelope of the raw corridor.
    """

    def __init__(
        self, road_map, initial_waypoint, config, *, sample_spacing_m=2.0,
        allowed_road_ids=None, max_route_distance_m=5000.0, max_boundary_slope=0.2,
        frame=None, max_tilt_deg=2.0,
    ):
        if initial_waypoint is None or initial_waypoint.lane_type != carla.LaneType.Driving:
            raise ValueError("B1 requires an initial driving-lane waypoint")
        for name, value in (
            ("sample_spacing_m", sample_spacing_m), ("max_route_distance_m", max_route_distance_m),
            ("max_boundary_slope", max_boundary_slope), ("max_tilt_deg", max_tilt_deg),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.road_map, self.config = road_map, config
        self.max_tilt_deg = float(max_tilt_deg)
        self.mapper = InputMapper(config.vehicle, config.carla_mapping)
        pose = initial_waypoint.transform
        self.frame = frame or RoadFrame(pose.location.x, pose.location.y, pose.rotation.yaw)
        allowed = None if allowed_road_ids is None else set(allowed_road_ids)
        if allowed is not None and initial_waypoint.road_id not in allowed:
            raise ValueError("The initial road is absent from allowed_road_ids")

        def choose(options, *, backwards=False):
            if allowed is not None:
                options = [point for point in options if point.road_id in allowed]
            unique = {(p.road_id, p.lane_id, round(p.s, 4)): p for p in options
                      if p.lane_type == carla.LaneType.Driving and p.lane_width > 0.01}
            if len(unique) > 1:
                if backwards:
                    return None
                raise ValueError(
                    "Ambiguous route successor; specify allowed_road_ids to choose a branch"
                )
            return next(iter(unique.values()), None)

        behind, point = [], initial_waypoint
        for _ in range(max(1, math.ceil(10.0 / sample_spacing_m))):
            previous = choose(point.previous(sample_spacing_m), backwards=True)
            if previous is None:
                break
            if self.frame.position(previous.transform.location.x,
                                   previous.transform.location.y)[0] >= self.frame.position(
                                       point.transform.location.x, point.transform.location.y)[0] - 1e-5:
                break
            behind.append(previous)
            point = previous
        samples = list(reversed(behind)) + [initial_waypoint]
        self.route_end_reason = "distance_limit"
        point = initial_waypoint
        for _ in range(math.ceil(max_route_distance_m / sample_spacing_m)):
            following = choose(point.next(sample_spacing_m))
            if following is None:
                self.route_end_reason = "road_end"
                break
            x, y = self.frame.position(following.transform.location.x, following.transform.location.y)
            last_x, last_y = self.frame.position(point.transform.location.x, point.transform.location.y)
            if x <= last_x + 1e-5:
                self.route_end_reason = "nonmonotone_route"
                break
            if abs((y - last_y) / (x - last_x)) > max_boundary_slope:
                self.route_end_reason = "slope_limit"
                break
            # Edges may turn back slightly before their lane centreline.
            previous_edges = [_adjacent_edge(point, side) for side in ("right", "left")]
            next_edges = [_adjacent_edge(following, side) for side in ("right", "left")]
            if any(self.frame.position(*b)[0] <= self.frame.position(*a)[0] + 1e-5
                   for a, b in zip(previous_edges, next_edges)):
                self.route_end_reason = "nonmonotone_road_edge"
                break
            samples.append(following)
            point = following
        if len(samples) < 2:
            raise ValueError("Too little x-monotone route geometry for B1")
        centres = np.array([self.frame.position(p.transform.location.x, p.transform.location.y)
                            for p in samples])
        lower = np.array([self.frame.position(*_adjacent_edge(p, "right")) for p in samples])
        upper = np.array([self.frame.position(*_adjacent_edge(p, "left")) for p in samples])
        if any(np.any(np.diff(points[:, 0]) <= 0) for points in (centres, lower, upper)):
            raise ValueError("The sampled road edges are not x-monotone in the initial road frame")
        left_x = max(centres[0, 0], lower[0, 0], upper[0, 0])
        right_x = min(centres[-1, 0], lower[-1, 0], upper[-1, 0])
        if right_x <= max(0, left_x) + config.vehicle.length_m:
            raise ValueError("Insufficient route ahead of the vehicle")
        # Each edge has its own x coordinate on curves. Interpolate the two
        # polylines before pairing bounds, rather than treating normals as y.
        knots = np.unique(np.r_[left_x, right_x, centres[:, 0], lower[:, 0], upper[:, 0]])
        knots = knots[(knots >= left_x) & (knots <= right_x)]
        lows, highs = np.interp(knots, lower[:, 0], lower[:, 1]), np.interp(knots, upper[:, 0], upper[:, 1])
        if np.any(lows >= highs):
            raise ValueError("The sampled CARLA road corridor intersects itself")
        self.raw_road = Road(
            float(lows.min()), float(highs.max()), initial_waypoint.lane_width,
            tuple(zip(knots.tolist(), lows.tolist(), highs.tolist())),
        )
        self.road = conservative_road_envelope(self.raw_road, max_slope=max_boundary_slope)
        route_knots = np.unique(np.r_[left_x, centres[:, 0], right_x])
        route_knots = route_knots[(route_knots >= left_x) & (route_knots <= right_x)]
        self.route = Route(tuple(zip(route_knots.tolist(),
                                     np.interp(route_knots, centres[:, 0], centres[:, 1]).tolist())))
        self.route_start_x_m, self.route_end_x_m = float(left_x), float(right_x)
        # Road.bounds_at() extends its endpoint values. Make that extension
        # physically unavailable to every candidate and its stopping proof.
        self._end_wall = Obstacle(
            x=self.route_end_x_m + 0.5, y=(self.road.y_min + self.road.y_max) / 2,
            length=1.0, width=self.road.y_max - self.road.y_min + 200.0,
            actor_id=ROUTE_END_OBSTACLE_ID,
        )

    def remaining_distance(self, state):
        """Distance in route x to the end, after the ego front and proof margin."""
        state = np.asarray(state)
        half_x = self.config.vehicle.length_m / 2 * abs(math.cos(state[2]))
        half_x += self.config.vehicle.width_m / 2 * abs(math.sin(state[2]))
        return float(self.route_end_x_m - state[0] - half_x
                     - self.config.validation.collision_margin_m - 0.5)

    def map_control(self, command, dt):
        return self.mapper.map(command, dt)

    def road_departure(self, state):
        return not footprint_in_road(state, self.config.vehicle, self.raw_road)

    def footprint_in_reference_lane(self, state):
        """Check the complete measured footprint in the H1 route corridor.

        H1 mainline lanes have constant width. At each reference knot the
        vertical half-width in this road frame lies within that lane's normal
        half-width. The shared polygon test also checks intermediate knots.
        """
        half = self.raw_road.lane_width / 2
        bounds = tuple((x, y - half, y + half) for x, y in self.route.points)
        lane = Road(min(row[1] for row in bounds), max(row[2] for row in bounds),
                    self.raw_road.lane_width, bounds)
        return footprint_in_road(state, self.config.vehicle, lane)

    def observe(self, world, vehicle, target_speed_m_s, *, snapshot=None,
                fresh_actor_transforms=None, removed_actor_ids=()):
        """Read kinematics from one snapshot; the synchronous owner must not tick."""
        if not math.isfinite(target_speed_m_s) or target_speed_m_s < 0:
            raise ValueError("target_speed_m_s must be finite and nonnegative")
        snapshot = world.get_snapshot() if snapshot is None else snapshot
        ego = snapshot.find(vehicle.id)
        if ego is None:
            raise RuntimeError("Ego vehicle is absent from the CARLA snapshot")
        wheel = carla.VehicleWheelLocation
        steering = -math.radians(0.5 * (
            vehicle.get_wheel_steer_angle(wheel.FL_Wheel)
            + vehicle.get_wheel_steer_angle(wheel.FR_Wheel)
        ))
        transform = ego.get_transform()
        self.raw_state = state_from_carla(transform, ego.get_velocity(), ego.get_angular_velocity(),
                                         steering, self.frame, self.config.carla_mapping,
                                         max_tilt_deg=self.max_tilt_deg)
        state = normalize_stationary_state(self.raw_state, self.config.validation)
        self.longitudinal_acceleration_m_s2 = None
        if hasattr(self.mapper, "observe"):
            acceleration = ego.get_acceleration()
            theta = math.radians(transform.rotation.yaw)
            self.longitudinal_acceleration_m_s2 = (
                math.cos(theta) * acceleration.x + math.sin(theta) * acceleration.y
            )
            self.mapper.observe(float(state[3]), self.longitudinal_acceleration_m_s2,
                                float(state[6]), snapshot.timestamp.elapsed_seconds)
        # Begin each plan's rate integration at the wheel angle the model sees.
        # Substeps within that plan still integrate its held steering-rate input.
        self.mapper.steering_target_rad = float(state[6])
        if not self.route_start_x_m <= state[0] <= self.route_end_x_m:
            raise RuntimeError("Ego left the finite x-monotone route coverage")
        obstacles = []
        actors = list(world.get_actors().filter("vehicle.*"))
        known_ids = {actor.id for actor in actors}
        for identifier in fresh_actor_transforms or {}:
            if identifier not in known_ids and identifier not in removed_actor_ids:
                # get_actors() can itself lag the owned spawn until a tick.
                actor = world.get_actor(identifier)
                if actor is None:
                    raise RuntimeError("Fresh hazard actor cannot be resolved before observation")
                actors.append(actor)
        for actor in actors:
            # Actor lists and snapshots can still contain a closure vehicle
            # after its destruction RPC succeeds, until the next world tick.
            if actor.id == vehicle.id or actor.id in removed_actor_ids:
                continue
            sample = snapshot.find(actor.id)
            if sample is None:
                # A stationary hazard spawned between owned ticks does not
                # appear in EpisodeSnapshot until the next tick. Its known
                # spawn pose is current at this same simulation timestamp;
                # include it before publishing the first affected command.
                transform = (fresh_actor_transforms or {}).get(actor.id)
                if transform is None:
                    continue
                sample = SimpleNamespace(get_transform=lambda pose=transform: pose,
                                         get_velocity=carla.Vector3D)
                self.fresh_actor_observations = getattr(self, "fresh_actor_observations", 0) + 1
            elif fresh_actor_transforms:
                # Its first published sample supersedes the one-frame spawn
                # pose. A later missing actor must never revive that stale pose.
                fresh_actor_transforms.pop(actor.id, None)
            # Include every observed vehicle. A fixed radius can omit fast
            # approaching traffic during the horizon or braking continuation.
            obstacles.append(obstacle_from_carla(actor, sample, self.frame))
        if world.get_snapshot().frame != snapshot.frame:
            raise RuntimeError("CARLA advanced during observation; another client may be ticking")
        obstacles.append(self._end_wall)
        return Observation(
            state=state, road=self.road, obstacles=tuple(obstacles),
            sim_time_s=snapshot.timestamp.elapsed_seconds,
            target_speed_m_s=target_speed_m_s, goal_x_m=self.route_end_x_m,
            route=self.route,
        )


def reframe_route(route: Route, old_frame: RoadFrame, new_frame: RoadFrame) -> Route:
    """Rigidly transform a stored reference; inputs and lane offsets stay physical.

    A returned polyline describes exactly the same world-space reference. A
    reference that turns back in the new x direction cannot be represented by
    the preserved B1 Route contract and must be discarded by its caller.
    """
    points = np.asarray(route.points, dtype=float)
    theta = math.radians(old_frame.yaw_deg)
    c, s = math.cos(theta), math.sin(theta)
    world_x = old_frame.x_m + c * points[:, 0] + s * points[:, 1]
    world_y = old_frame.y_m + s * points[:, 0] - c * points[:, 1]
    x, y = new_frame.position(world_x, world_y)
    return Route(tuple(zip(x.tolist(), y.tolist())))


class RollingB1CarlaBridge(B1CarlaBridge):
    """Move a short Cartesian planning frame along the selected native route.

    Each planning observation may refresh the frame. Retained input proposals
    are preserved, while their stored reference polylines are rigidly moved to
    the new coordinates before fresh B1 validation. A local virtual wall only
    bounds the available model geometry; it is not an episode destination.
    """

    def __init__(self, road_map, initial_waypoint, config, *, sample_spacing_m=2.0,
                 allowed_road_ids=None, max_boundary_slope=0.2, max_tilt_deg=2.0):
        self.config = config
        self._allowed = None if allowed_road_ids is None else set(allowed_road_ids)
        self._spacing = sample_spacing_m
        self._boundary_slope = max_boundary_slope
        self._reference_path = [initial_waypoint]
        self._reference_history = []
        self.current_waypoint = initial_waypoint
        self.geometry_refreshes = 0
        self.retained_route_invalidations = 0
        self.distance_travelled_m = 0.0
        self._last_location = None
        self._last_geometry_key = None
        super().__init__(road_map, initial_waypoint, config,
                         sample_spacing_m=sample_spacing_m,
                         allowed_road_ids=allowed_road_ids,
                         max_route_distance_m=self._coverage_distance(0.0, 12.0),
                         max_boundary_slope=max_boundary_slope,
                         max_tilt_deg=max_tilt_deg)
        self._mark_coverage()
        point = initial_waypoint
        for _ in range(max(1, math.ceil(10.0 / self._spacing))):
            options = [p for p in point.previous(self._spacing)
                       if p.lane_type == carla.LaneType.Driving
                       and (self._allowed is None or p.road_id in self._allowed)]
            if len(options) != 1:
                break
            point = options[0]
            self._reference_history.insert(0, point)
        self._extend_reference()

    def _coverage_distance(self, speed_m_s, target_speed_m_s):
        horizon = self.config.timing.horizon_s
        vehicle = self.config.vehicle
        # Include normal horizon travel and a stopping extension. Faster
        # proposals that leave this finite geometry are rejected by its wall.
        # Geometry must cover physically reachable motion and the stopping
        # extension at its terminal speed. A distant cruise target must not
        # enlarge a stopped vehicle's window and its conservative slope bound.
        terminal_speed = speed_m_s + vehicle.ax_max_m_s2 * horizon
        travel = (speed_m_s + terminal_speed) * horizon / 2
        stopping = self.config.carla_braking_response.stopping_distance(terminal_speed, vehicle)
        return max(25.0, min(250.0, travel + stopping + 10.0))

    def _choose_reference(self, options):
        candidates = [point for point in options
                      if point.lane_type == carla.LaneType.Driving and point.lane_width > 0.01
                      and (self._allowed is None or point.road_id in self._allowed)]
        unique = {(p.road_id, p.lane_id, round(p.s, 4)): p for p in candidates}
        if len(unique) > 1:
            raise ValueError("Ambiguous rolling route; select one successor with allowed_road_ids")
        return next(iter(unique.values()), None)

    def _extend_reference(self):
        while len(self._reference_path) < math.ceil(280.0 / self._spacing):
            following = self._choose_reference(self._reference_path[-1].next(self._spacing))
            if following is None:
                break
            self._reference_path.append(following)

    def _mark_coverage(self):
        self._geometry_end_reason = self.route_end_reason
        self._finite_route_end = self.route_end_reason == "road_end"
        if not self._finite_route_end:
            self.route_end_reason = "rolling_horizon"

    def _reframe_history(self, planner, old_frame, new_frame):
        if planner is None:
            return
        history = getattr(planner, "execution_history", None)
        if history is not None:
            active = history.active
            sequences = list(history.pending.values())
            if active is not None:
                sequences.append(active)
            seen = set()
            for sequence in sequences:
                if id(sequence) in seen or sequence.route is None:
                    continue
                seen.add(id(sequence))
                try:
                    sequence.route = reframe_route(sequence.route, old_frame, new_frame)
                except ValueError:
                    self.retained_route_invalidations += 1
                    if sequence is history.active:
                        history.active = None
                    history.pending.pop(sequence.candidate_id, None)
                    history.events.append({
                        "event": "rolling_reference_discarded",
                        "candidate_id": sequence.candidate_id,
                        "reason": "reference_not_x_monotone_after_frame_change",
                    })
        # Velocity-change detection must compare vectors in the same frame.
        motion = getattr(planner, "_last_obstacle_motion", None)
        if motion is not None:
            angle = math.radians(new_frame.yaw_deg - old_frame.yaw_deg)
            c, s = math.cos(angle), math.sin(angle)
            planner._last_obstacle_motion = {
                key: (c * velocity[0] - s * velocity[1],
                      s * velocity[0] + c * velocity[1])
                for key, velocity in motion.items()
            }

    def refresh(self, transform, *, planner=None, speed_m_s=0.0, target_speed_m_s=12.0):
        """Advance the cached intended route and refresh geometry when it moves.

        Selecting from the intended path avoids changing the reference lane
        merely because a B1 avoidance proposal moves into an adjacent lane.
        """
        location = transform.location
        if self._last_location is not None:
            self.distance_travelled_m += math.hypot(location.x - self._last_location[0],
                                                    location.y - self._last_location[1])
        self._last_location = (location.x, location.y)
        closest = min(range(min(80, len(self._reference_path))), key=lambda index: math.hypot(
            self._reference_path[index].transform.location.x - location.x,
            self._reference_path[index].transform.location.y - location.y))
        if closest:
            self._reference_history.extend(self._reference_path[:closest])
            self._reference_history = self._reference_history[-max(1, math.ceil(10.0 / self._spacing)):]
            del self._reference_path[:closest]
        self._extend_reference()
        reference = self._reference_path[0]
        self.current_waypoint = reference
        coverage = self._coverage_distance(speed_m_s, target_speed_m_s)
        key = (reference.road_id, reference.lane_id, round(reference.s, 3), round(coverage / 5))
        if key == self._last_geometry_key:
            return False
        # Trace forwards from the actual cached predecessor. At a merge the
        # native previous() query has two legitimate answers; reconstructing
        # backwards from the rejoin would otherwise discard the footprint's
        # rear coverage just as the vehicle crosses the junction.
        anchor = self._reference_history[0] if self._reference_history else reference
        pose = reference.transform
        frame = RoadFrame(pose.location.x, pose.location.y, pose.rotation.yaw)
        extension = self._spacing * len(self._reference_history)

        def make_geometry(local_frame, slope_limit=None):
            return B1CarlaBridge(
                self.road_map, anchor, self.config, sample_spacing_m=self._spacing,
                allowed_road_ids=self._allowed, max_route_distance_m=coverage + extension,
                max_boundary_slope=self._boundary_slope if slope_limit is None else slope_limit,
                frame=local_frame,
            )

        local = None
        if speed_m_s > 4.0:
            # A tangent-only frame reaches its slope limit about 50m ahead on
            # the graph's 250m curves. That artificial wall can reject a valid
            # highway-speed horizon plus its stopping extension. Centre the heading
            # over the forward window when the current footprint still fits.
            ahead = min(len(self._reference_path) - 1,
                        int(coverage * 0.5 / self._spacing))
            heading = self._reference_path[ahead].transform.rotation.yaw
            front = self._reference_path[:min(len(self._reference_path),
                                              math.ceil(coverage / self._spacing) + 1)]
            turns = [abs(math.tan(math.radians(
                (point.transform.rotation.yaw - heading + 180) % 360 - 180)))
                     for point in self._reference_history + front]
            slope_limit = min(0.8, max(self._boundary_slope, max(turns, default=0.0) + 0.03))
            try:
                candidate = make_geometry(RoadFrame(pose.location.x, pose.location.y, heading), slope_limit)
            except ValueError:
                candidate = None
            x, y = (candidate.frame.position(location.x, location.y) if candidate is not None else (0., 0.))
            yaw = math.radians((candidate.frame.yaw_deg if candidate is not None else frame.yaw_deg)
                               - transform.rotation.yaw)
            vehicle = self.config.vehicle
            half_x = (vehicle.length_m * abs(math.cos(yaw))
                      + vehicle.width_m * abs(math.sin(yaw))) / 2
            half_y = (vehicle.length_m * abs(math.sin(yaw))
                      + vehicle.width_m * abs(math.cos(yaw))) / 2
            lower, upper = candidate.road.bounds_at(x) if candidate is not None else (1., -1.)
            allowance = candidate.road.maximum_boundary_slope * half_x if candidate is not None else 0.
            margin = self.config.validation.road_margin_m
            if y - half_y >= lower + allowance + margin and y + half_y <= upper - allowance - margin:
                local = candidate
        # Outer ramp lanes and a stopped recovery need a tangent frame to
        # retain the original conservative initial-footprint proof.
        if local is None:
            local = make_geometry(frame)
        old_frame = self.frame
        self._reframe_history(planner, old_frame, local.frame)
        for name in ("frame", "road", "raw_road", "route", "route_start_x_m",
                     "route_end_x_m", "route_end_reason", "_end_wall"):
            setattr(self, name, getattr(local, name))
        self._mark_coverage()
        self._last_geometry_key = key
        self.geometry_refreshes += 1
        return True

    def remaining_distance(self, state):
        return super().remaining_distance(state) if self._finite_route_end else float("inf")

    def observe(self, world, vehicle, target_speed_m_s, *, snapshot=None, planner=None,
                refresh=None, fresh_actor_transforms=None, removed_actor_ids=()):
        """Pass planner when planning; omit it to inspect the post-tick frame.

        Post-tick monitoring intentionally keeps the last planning frame so
        the caller's retained-history coordinates remain synchronized.
        """
        snapshot = world.get_snapshot() if snapshot is None else snapshot
        if refresh is None:
            refresh = planner is not None
        if refresh:
            sample = snapshot.find(vehicle.id)
            if sample is None:
                raise RuntimeError("Ego vehicle is absent from the CARLA snapshot")
            velocity = sample.get_velocity()
            self.refresh(sample.get_transform(), planner=planner,
                         speed_m_s=math.hypot(velocity.x, velocity.y),
                         target_speed_m_s=target_speed_m_s)
        return super().observe(world, vehicle, target_speed_m_s, snapshot=snapshot,
                               fresh_actor_transforms=fresh_actor_transforms, removed_actor_ids=removed_actor_ids)

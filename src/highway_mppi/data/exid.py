"""Bounded-memory, current-observation exiD v2 Lanelet2 importer.

This is deliberately a geometric subset importer.  It accepts highway lanelets
whose local corridor has increasing x and modest slope.  A route follows only
unambiguous map successors; recorded future positions never define intent.
Unsupported maps/frames are counted instead of inventing lane geometry.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass
import math
from pathlib import Path
import re
import struct
import xml.etree.ElementTree as ET

import numpy as np

from highway_mppi.types import Observation, Obstacle, Road, Route
from highway_mppi.data.common import RawSource, serialize_observation


class _Skip(ValueError):
    pass


def _count(stats, key, amount=1):
    stats[key] = stats.get(key, 0) + amount


def _skip(stats, reason):
    reasons = stats.setdefault("skip_reasons", {})
    reasons[reason] = reasons.get(reason, 0) + 1


def _wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def _utm32(lat_deg, lon_deg):
    """WGS84 transverse Mercator series, UTM zone 32N (metres).

    exiD sites are in Germany and the supplied origins are EPSG:32632.
    Rejecting coordinates outside that zone makes a wrong projection explicit.
    """
    if not 0 <= lat_deg < 84 or not 6 <= lon_deg <= 12:
        raise _Skip("map_outside_utm32n")
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    a, e2, k0 = 6378137.0, .0066943799901413165, .9996
    ep2 = e2 / (1 - e2)
    sin, cos, tan = math.sin(lat), math.cos(lat), math.tan(lat)
    n = a / math.sqrt(1 - e2 * sin * sin)
    t, c, aa = tan * tan, ep2 * cos * cos, cos * (lon - math.radians(9))
    meridian = a * ((1 - e2 / 4 - 3 * e2 ** 2 / 64 - 5 * e2 ** 3 / 256) * lat
                    - (3 * e2 / 8 + 3 * e2 ** 2 / 32 + 45 * e2 ** 3 / 1024) * math.sin(2 * lat)
                    + (15 * e2 ** 2 / 256 + 45 * e2 ** 3 / 1024) * math.sin(4 * lat)
                    - 35 * e2 ** 3 / 3072 * math.sin(6 * lat))
    easting = 500000 + k0 * n * (aa + (1 - t + c) * aa ** 3 / 6
                                + (5 - 18 * t + t * t + 72 * c - 58 * ep2) * aa ** 5 / 120)
    northing = k0 * (meridian + n * tan * (aa * aa / 2
                    + (5 - t + 9 * c + 4 * c * c) * aa ** 4 / 24
                    + (61 - 58 * t + t * t + 600 * c - 330 * ep2) * aa ** 6 / 720))
    return np.array([easting, northing])


def _resample(points, count=33):
    lengths = np.r_[0., np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    keep = np.r_[True, np.diff(lengths) > 1e-7]
    points, lengths = points[keep], lengths[keep]
    if len(points) < 2 or lengths[-1] < 1:
        raise _Skip("degenerate_lanelet")
    at = np.linspace(0, lengths[-1], count)
    return np.column_stack([np.interp(at, lengths, points[:, axis]) for axis in (0, 1)])


def _contains(polygon, point):
    """Boundary-inclusive ray test, independent of a lanelet annotation."""
    point = np.asarray(point)
    inside = False
    for a, b in zip(polygon, np.roll(polygon, -1, axis=0)):
        delta = b - a
        length2 = float(delta @ delta)
        if length2 > 1e-14:
            projection = a + np.clip(float((point - a) @ delta) / length2, 0., 1.) * delta
            if np.linalg.norm(point - projection) < 1e-5:
                return True
        if (a[1] > point[1]) != (b[1] > point[1]):
            crossing = a[0] + (point[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
            if point[0] < crossing:
                inside = not inside
    return inside


def _slice(polygon, x):
    if x < float(polygon[:, 0].min()) - 1e-7 or x > float(polygon[:, 0].max()) + 1e-7:
        return None
    end = np.roll(polygon, -1, axis=0)
    within = (np.minimum(polygon[:, 0], end[:, 0]) - 1e-7 <= x) & (
        x <= np.maximum(polygon[:, 0], end[:, 0]) + 1e-7)
    dx = end[:, 0] - polygon[:, 0]
    crossing = within & (np.abs(dx) > 1e-10)
    fraction = np.clip((x - polygon[crossing, 0]) / dx[crossing], 0., 1.)
    ys = polygon[crossing, 1] + fraction * (end[crossing, 1] - polygon[crossing, 1])
    vertical = within & (np.abs(dx) <= 1e-10) & (np.abs(x - polygon[:, 0]) < 1e-7)
    ys = np.r_[ys, polygon[vertical, 1], end[vertical, 1]]
    if len(ys) < 2 or float(ys.max() - ys.min()) < 1e-5:
        return None
    return float(ys.min()), float(ys.max())


@dataclass
class _Lanelet:
    identifier: str
    left_ref: str
    right_ref: str
    left: np.ndarray
    right: np.ndarray
    center: np.ndarray
    direction: np.ndarray
    ramp: str | None

    @property
    def polygon(self):
        return np.vstack((self.left, self.right[::-1]))


class _LaneletMap:
    def __init__(self, payload, origin):
        tree = ET.fromstring(payload)
        nodes = {row.attrib["id"]: _utm32(float(row.attrib["lat"]), float(row.attrib["lon"])) - origin
                 for row in tree.findall("node")}
        ways = {}
        for row in tree.findall("way"):
            refs = [node.attrib["ref"] for node in row.findall("nd")]
            if len(refs) >= 2 and all(ref in nodes for ref in refs):
                ways[row.attrib["id"]] = np.asarray([nodes[ref] for ref in refs])
        self.lanelets = {}
        for relation in tree.findall("relation"):
            tags = {row.attrib["k"]: row.attrib["v"] for row in relation.findall("tag")}
            if tags.get("type") != "lanelet" or tags.get("subtype") not in ("highway", "road"):
                continue
            members = {row.attrib["role"]: row.attrib["ref"] for row in relation.findall("member")
                       if row.attrib.get("type") == "way"}
            if any(members.get(side) not in ways for side in ("left", "right")):
                continue
            left, right = ways[members["left"]].copy(), ways[members["right"]].copy()
            if np.linalg.norm(left[0] - right[-1]) + np.linalg.norm(left[-1] - right[0]) < (
                    np.linalg.norm(left[0] - right[0]) + np.linalg.norm(left[-1] - right[-1])):
                right = right[::-1]
            direction = (left[-1] + right[-1] - left[0] - right[0]) / 2
            lateral = np.mean(left, axis=0) - np.mean(right, axis=0)
            if direction[0] * lateral[1] - direction[1] * lateral[0] < 0:
                left, right, direction = left[::-1], right[::-1], -direction
            if np.linalg.norm(direction) < 1:
                continue
            try:
                center = (_resample(left) + _resample(right)) / 2
            except _Skip:
                continue
            ramp = next((key for key in ("onramp", "offramp") if tags.get(key) == "yes"), None)
            lanelet = _Lanelet(relation.attrib["id"], members["left"], members["right"],
                               left, right, center, direction / np.linalg.norm(direction), ramp)
            self.lanelets[lanelet.identifier] = lanelet
        self.adjacent = defaultdict(set)
        self.successors, self.predecessors = defaultdict(set), defaultdict(set)
        lanelets = list(self.lanelets.values())
        for a in lanelets:
            for b in lanelets:
                if a.identifier == b.identifier or a.direction @ b.direction < .9:
                    continue
                if a.left_ref == b.right_ref or a.right_ref == b.left_ref:
                    self.adjacent[a.identifier].add(b.identifier)
                if max(np.linalg.norm(a.left[-1] - b.left[0]),
                       np.linalg.norm(a.right[-1] - b.right[0])) < .05:
                    self.successors[a.identifier].add(b.identifier)
                    self.predecessors[b.identifier].add(a.identifier)

    def _chain(self, lanelet_id, point, tangent):
        chain = [lanelet_id]
        # A missing or branching successor is a map-route boundary, not a hint
        # to inspect the recorded vehicle's future lanelet IDs.
        for graph, before, distance in ((self.predecessors, True, 15.), (self.successors, False, 180.)):
            while len(chain) < 48:
                end = self.lanelets[chain[0] if before else chain[-1]]
                endpoint = end.center[0 if before else -1]
                offset = float((endpoint - point) @ tangent)
                if (-offset if before else offset) >= distance:
                    break
                options = graph[end.identifier]
                if len(options) != 1:
                    break
                candidate = next(iter(options))
                if candidate in chain:
                    break
                if before:
                    chain.insert(0, candidate)
                else:
                    chain.append(candidate)
        return chain

    def geometry(self, lanelet_ids, point, heading, ego_length, ego_width):
        candidates = [self.lanelets[identifier] for identifier in lanelet_ids
                      if identifier in self.lanelets
                      and _contains(self.lanelets[identifier].polygon, point)]
        if not candidates:
            raise _Skip("ego_outside_annotated_lanelet")
        if len(candidates) != 1:
            raise _Skip("ambiguous_current_lanelet")
        current = candidates[0]
        segment = np.diff(current.center, axis=0)
        fractions = np.clip(np.sum((point - current.center[:-1]) * segment, axis=1)
                            / np.maximum(np.sum(segment * segment, axis=1), 1e-12), 0, 1)
        projections = current.center[:-1] + segment * fractions[:, None]
        closest = int(np.argmin(np.linalg.norm(projections - point, axis=1)))
        tangent = segment[closest] / np.linalg.norm(segment[closest])
        theta = math.atan2(tangent[1], tangent[0])
        if math.cos(heading - theta) < .9:
            raise _Skip("ego_heading_disagrees_with_map")
        rotation = np.array([[math.cos(theta), -math.sin(theta)],
                             [math.sin(theta), math.cos(theta)]])
        chain = self._chain(current.identifier, point, tangent)
        projected, polylines = {}, {}
        for identifier, lanelet in self.lanelets.items():
            if lanelet.direction @ tangent < .9:
                continue
            left, right = (lanelet.left - point) @ rotation, (lanelet.right - point) @ rotation
            # Each boundary is a graph y(x).  Loops and large bends need a more
            # general road model than the current highway planner supports.
            if any(np.any(np.diff(bound[:, 0]) <= 1e-7) for bound in (left, right)):
                continue
            if any(np.max(np.abs(np.diff(bound[:, 1]) / np.diff(bound[:, 0]))) > .25
                   for bound in (left, right)):
                continue
            projected[identifier] = np.vstack((left, right[::-1]))
            polylines[identifier] = (left, right)
        if any(identifier not in projected for identifier in chain):
            raise _Skip("unsupported_curved_or_nonmonotone_route")
        route_centers = np.vstack([(self.lanelets[identifier].center - point) @ rotation for identifier in chain])
        # Lanelet end caps can be oblique to this frame.  Stay a vehicle-length
        # inside the last mapped segment rather than narrowing the represented
        # road to a triangular end-cap tip.
        begin = max(float(route_centers[:, 0].min()) + max(5., ego_length), -15.)
        end = min(float(route_centers[:, 0].max()) - max(5., ego_length), 180.)
        if begin > -max(3., ego_length / 2 + .5) or end < 30.:
            raise _Skip("insufficient_mapped_route_extent")
        combined_graph = {identifier: self.adjacent[identifier] | self.successors[identifier]
                          | self.predecessors[identifier] for identifier in projected}
        used_ids = set()

        def section(x):
            intervals = {identifier: value for identifier, polygon in projected.items()
                         if (value := _slice(polygon, x)) is not None}
            starts = set(chain) & set(intervals)
            if not starts:
                raise _Skip("gap_in_map_route")
            chosen, pending = set(starts), list(starts)
            while pending:
                identifier = pending.pop()
                a_low, a_high = intervals[identifier]
                for other in combined_graph.get(identifier, set()):
                    if other in chosen or other not in intervals:
                        continue
                    b_low, b_high = intervals[other]
                    if max(a_low, b_low) <= min(a_high, b_high) + 1e-6:
                        chosen.add(other)
                        pending.append(other)
            sorted_intervals = sorted(intervals[identifier] for identifier in chosen)
            low, high = sorted_intervals[0]
            for a_low, a_high in sorted_intervals[1:]:
                if a_low > high + 1e-6:
                    raise _Skip("disconnected_map_cross_section")
                high = max(high, a_high)
            route_intervals = [intervals[identifier] for identifier in starts]
            route_low = min(value[0] for value in route_intervals)
            route_high = max(value[1] for value in route_intervals)
            used_ids.update(chosen)
            return low, high, (route_low + route_high) / 2

        # Native polygon vertices are all breakpoints of the boundary graphs.
        # Cell extrema followed by adjacent-cell intersections produce an inner
        # corridor even after reducing to <=49 piecewise-linear boundary nodes.
        knots = np.unique(np.r_[(begin, end, *[polygon[:, 0] for polygon in projected.values()])])
        knots = knots[(knots >= begin) & (knots <= end)]
        grid = np.linspace(begin, end, min(49, max(3, math.ceil((end - begin) / 4) + 1)))
        cache = {}

        def cached(x):
            key = float(x)
            if key not in cache:
                cache[key] = section(key)
            return cache[key]

        cell_lower, cell_upper = [], []
        for a, b in zip(grid[:-1], grid[1:]):
            at = np.unique(np.r_[a, b, knots[(knots > a) & (knots < b)]])
            sections = np.asarray([cached(x) for x in at])
            cell_lower.append(float(sections[:, 0].max()))
            cell_upper.append(float(sections[:, 1].min()))
        lower = np.maximum(np.r_[cell_lower[0], cell_lower], np.r_[cell_lower, cell_lower[-1]])
        upper = np.minimum(np.r_[cell_upper[0], cell_upper], np.r_[cell_upper, cell_upper[-1]])
        if np.any(upper - lower < ego_width + .2):
            raise _Skip("empty_conservative_map_corridor")
        reference = np.asarray([cached(x)[2] for x in grid])
        if np.max(np.abs(np.diff(reference) / np.diff(grid))) > .2:
            raise _Skip("unsupported_route_slope")
        # Lane width is measured at the current polygon section, independent of
        # the full multi-lane corridor's width or CSV enrichment approximations.
        current_interval = _slice(projected[current.identifier], 0.)
        if current_interval is None or not 2 <= current_interval[1] - current_interval[0] <= 6:
            raise _Skip("invalid_current_lane_width")
        road = Road(float(lower.min()), float(upper.max()), float(current_interval[1] - current_interval[0]),
                    tuple((float(x), float(lo), float(hi)) for x, lo, hi in zip(grid, lower, upper)))
        yaw = _wrap(heading - theta)
        extent_x = ego_length / 2 * abs(math.cos(yaw)) + ego_width / 2 * abs(math.sin(yaw))
        extent_y = ego_length / 2 * abs(math.sin(yaw)) + ego_width / 2 * abs(math.cos(yaw))
        footprint_x = np.r_[-extent_x, extent_x, grid[(grid >= -extent_x) & (grid <= extent_x)]]
        footprint_low, footprint_high = road.bounds_at(footprint_x)
        if float(np.max(footprint_low)) > -extent_y or float(np.min(footprint_high)) < extent_y:
            raise _Skip("ego_footprint_outside_map_corridor")
        route = Route(tuple((float(x), float(y)) for x, y in zip(grid, reference)))
        wall = Obstacle(float(end), float((lower[-1] + upper[-1]) / 2), .2,
                        float(upper[-1] - lower[-1] + 2), actor_id="exid:map_end")
        info = {"current_lanelet_id": current.identifier, "route_lanelet_ids": chain,
                "corridor_lanelet_ids": sorted(used_ids), "frame_heading_rad": theta,
                "mapped_extent_m": [begin, end], "road_boundary_points": len(grid),
                "corridor_method": "shared_boundary_connected_lanelet_polygon_inner_envelope",
                "route_intent": "current_lanelet_unique_map_successors",
                "virtual_map_end_wall": True}
        return road, route, wall, rotation, theta, info


def _number(row, name):
    try:
        value = float(row[name])
    except (ValueError, TypeError, KeyError) as exc:
        raise _Skip("invalid_current_kinematics") from exc
    if not math.isfinite(value):
        raise _Skip("invalid_current_kinematics")
    return value


def _recording_names(names):
    result = {}
    for name in names:
        match = re.search(r"(?:^|/)(\d+)_recordingMeta\.csv$", name)
        if match:
            result[f"{int(match.group(1)):02d}"] = name
    return result


def _lanelet_ids(row):
    return list(dict.fromkeys(value.strip() for value in row["laneletId"].split(";")
                              if value.strip() not in ("", "-1")))


def _recording_map(raw, names, path):
    with raw.open_text(path) as stream:
        meta = next(csv.DictReader(stream))
    location = int(meta["locationId"])
    frame_rate = float(meta["frameRate"])
    if not math.isfinite(frame_rate) or frame_rate <= 0:
        raise ValueError("exiD frame rate must be finite and positive")
    matches = [name for name in names if re.search(rf"(?:^|/)location{location}\.osm$", name)]
    if len(matches) != 1:
        raise _Skip("missing_or_ambiguous_lanelet_map")
    origin = np.array([float(meta["xUtmOrigin"]), float(meta["yUtmOrigin"])])
    try:
        lane_map = _LaneletMap(raw.read_bytes(matches[0]), origin)
    except (ET.ParseError, _Skip, KeyError, ValueError) as exc:
        raise _Skip("invalid_lanelet_map") from exc
    return meta, location, frame_rate, origin, matches[0], lane_map


def _photo_bounds(raw, names, recording_path, meta):
    """Convert the provider's orthophoto pixel extent into local UTM metres."""
    path = recording_path.replace("_recordingMeta.csv", "_background.png")
    try:
        scale = float(meta["orthoPxToMeter"])
        if path not in names or not math.isfinite(scale) or scale <= 0:
            raise ValueError
        header = raw.read_bytes(path)[:24]
        if header[:16] != b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR":
            raise ValueError
        width, height = struct.unpack(">II", header[16:24])
        if min(width, height) < 3:
            raise ValueError
    except (TypeError, ValueError, KeyError, struct.error) as exc:
        raise _Skip("missing_or_invalid_recording_visibility") from exc
    return np.array([scale, -(height - 2) * scale]), np.array([(width - 2) * scale, -scale])


def _visible_extent(road, point, rotation, photo_bounds, radius):
    """Keep the connected x interval around ego with visible road cross-sections."""
    photo_low, photo_high = photo_bounds
    knots = np.asarray(road.boundaries)
    lateral_extent = float(np.max(np.abs(knots[:, 1:])))
    if lateral_extent >= radius:
        raise _Skip("insufficient_recording_extent")
    longitudinal_radius = math.sqrt(radius ** 2 - lateral_extent ** 2)
    intervals = []
    for (x0, lo0, hi0), (x1, lo1, hi1) in zip(knots[:-1], knots[1:]):
        start = np.array([[x0, lo0], [x0, hi0]]) @ rotation.T + point
        end = np.array([[x1, lo1], [x1, hi1]]) @ rotation.T + point
        lower, upper = 0., 1.
        for a, delta, lo, hi in zip(start.ravel(), (end - start).ravel(),
                                     np.tile(photo_low, 2), np.tile(photo_high, 2)):
            if abs(delta) < 1e-12:
                if not lo <= a <= hi:
                    lower, upper = 1., 0.
                continue
            limits = sorted(((lo - a) / delta, (hi - a) / delta))
            lower, upper = max(lower, limits[0]), min(upper, limits[1])
        if lower <= upper:
            begin = max(-longitudinal_radius, float(x0 + lower * (x1 - x0)))
            finish = min(longitudinal_radius, float(x0 + upper * (x1 - x0)))
            if begin < finish:
                if intervals and begin <= intervals[-1][1] + 1e-8:
                    intervals[-1] = (intervals[-1][0], finish)
                else:
                    intervals.append((begin, finish))
    for begin, end in intervals:
        if begin < 0 < end:
            return -begin, end
    raise _Skip("ego_outside_recording_visibility")


def _event_candidates(raw, tracks_path, track_limits, lane_map, spacing, offsets, rng, limit, stats):
    previous, by_type = {}, defaultdict(list)
    last_event = {}
    event_count = defaultdict(int)
    with raw.open_text(tracks_path) as stream:
        reader = csv.DictReader(stream)
        if not {"trackId", "frame", "laneletId"} <= set(reader.fieldnames or ()):
            raise ValueError("exiD event sampling requires track/frame and lanelet columns")
        for row in reader:
            _count(stats, "event_rows_scanned")
            track = int(row["trackId"])
            if track not in track_limits:
                continue
            frame = int(row["frame"])
            lanes = _lanelet_ids(row)
            lane = lane_map.lanelets.get(lanes[0]) if len(lanes) == 1 else None
            previous_frame, previous_lane, lead_id, previous_gap, previous_adjacent = previous.get(
                track, (-2, None, None, None, (False, False)))
            try:
                gap = _number(row, "leadDHW")
            except _Skip:
                gap = -1.
            adjacent = tuple(bool(row.get(f"{side}AlongsideId") not in (None, "", "-1"))
                             for side in ("left", "right"))
            previous[track] = (frame, lane, row.get("leadId"), gap, adjacent)
            if lane is None or previous_lane is None or previous_frame != frame - 1:
                continue
            kind = None
            if previous_lane.ramp == "onramp" and lane.ramp is None:
                kind = "merge"
            elif previous_lane.ramp is None and lane.ramp == "offramp":
                kind = "diverge"
            elif lane.ramp is not None or previous_lane.ramp is not None:
                if adjacent != previous_adjacent:
                    kind = "gap_closing" if sum(adjacent) > sum(previous_adjacent) else (
                        "gap_opening" if sum(adjacent) < sum(previous_adjacent) else None)
                elif lead_id not in (None, "", "-1") and row.get("leadId") == lead_id and min(previous_gap, gap) > 0:
                    if previous_gap > 30. >= gap:
                        kind = "gap_closing"
                    elif previous_gap <= 30. < gap:
                        kind = "gap_opening"
            key = track, kind
            if (kind is None or event_count[key] >= 2
                    or frame - last_event.get(key, -spacing) < spacing):
                continue
            last_event[key] = frame
            event_count[key] += 1
            # Different phases intentionally share one event and one track root.
            for offset in offsets:
                sample = frame + offset
                first, last = track_limits[track]
                if first <= sample <= last:
                    phase = "approach" if offset < 0 else "transition" if offset == 0 else "settling"
                    by_type[kind, phase].append((sample, track, kind, phase, frame))
    for (kind, phase), rows in by_type.items():
        _count(stats.setdefault("event_candidates", {}), f"{kind}:{phase}", len(rows))
    strata = [list(by_type[key][index] for index in rng.permutation(len(by_type[key])))
              for key in sorted(by_type, key=lambda key: (key[1] != "transition", key))]
    result, seen = [], set()
    # Round-robin across event/phase strata, so free-flow tracks cannot consume
    # all candidate slots before a ramp transition is reviewed.
    while strata and len(result) < limit:
        active = []
        for rows in strata:
            frame, track, kind, phase, event = rows.pop()
            if (frame, track) not in seen:
                result.append((frame, track, kind, phase, event))
                seen.add((frame, track))
            if rows:
                active.append(rows)
            if len(result) >= limit:
                break
        strata = active
    return result


_TRACK_COLUMNS = {"trackId", "frame", "xCenter", "yCenter", "heading", "width", "length",
                  "xVelocity", "yVelocity", "laneletId"}


def _current_pose(ego):
    return (np.array([_number(ego, "xCenter"), _number(ego, "yCenter")]),
            math.radians(_number(ego, "heading")),
            np.array([_number(ego, "xVelocity"), _number(ego, "yVelocity")]), 0., 0.)


def _observation(lane_map, ego, pose, frame_rows, recording, sim_time_s, speed_limit, *,
                 min_speed, max_speed, max_neighbors, neighbor_radius, stats,
                 anchored_lane=None, photo_bounds=None, target_speed=None):
    point, heading, velocity, yaw_rate, steering = pose
    speed = float(np.linalg.norm(velocity))
    if not min_speed <= speed <= max_speed:
        raise _Skip("ego_speed_outside_requested_range")
    length, width = _number(ego, "length"), _number(ego, "width")
    if length <= 0 or width <= 0:
        raise _Skip("invalid_ego_dimensions")
    lanelet_ids = _lanelet_ids(ego) if anchored_lane is None else [anchored_lane]
    road, route, wall, rotation, theta, quality = lane_map.geometry(
        lanelet_ids, point, heading, length, width)
    body_vx = float(velocity @ np.array([math.cos(heading), math.sin(heading)]))
    body_vy = float(velocity @ np.array([-math.sin(heading), math.cos(heading)]))
    if body_vx < min_speed:
        raise _Skip("ego_not_forward_in_body_frame")
    neighbours = []
    for row in frame_rows:
        if row["trackId"] == ego["trackId"]:
            continue
        try:
            position = np.array([_number(row, "xCenter"), _number(row, "yCenter")])
            delta = position - point
            distance_sq = float(delta @ delta)
            if distance_sq > neighbor_radius ** 2:
                continue
            other_length, other_width = _number(row, "length"), _number(row, "width")
            if other_length <= 0 or other_width <= 0:
                if photo_bounds is None:
                    continue
                raise _Skip("unrepresented_neighbour_footprint")
            local_position = delta @ rotation
            local_velocity = np.array([_number(row, "xVelocity"), _number(row, "yVelocity")]) @ rotation
            obstacle = Obstacle(float(local_position[0]), float(local_position[1]),
                                other_length, other_width,
                                yaw=_wrap(math.radians(_number(row, "heading")) - theta),
                                vx=float(local_velocity[0]), vy=float(local_velocity[1]),
                                actor_id=f"exid:{recording}:{row['trackId']}")
            neighbours.append((distance_sq, int(row["trackId"]), obstacle))
        except _Skip as exc:
            _count(stats, "invalid_neighbour_rows")
            if photo_bounds is not None:
                raise _Skip("unrepresented_neighbour_footprint") from exc
    neighbours.sort(key=lambda item: (item[0], item[1]))
    obstacles = tuple(item[2] for item in neighbours[:max_neighbors]) + (wall,)
    if photo_bounds is not None:
        back, front = _visible_extent(road, point, rotation, photo_bounds, neighbor_radius)
        for _, _, omitted in neighbours[max_neighbors:]:
            half_x = (abs(math.cos(omitted.yaw)) * omitted.length
                      + abs(math.sin(omitted.yaw)) * omitted.width) / 2
            # Keep the observation local to retained natural traffic when the
            # configured planner context cap omits an actor in the image.
            if omitted.x >= 0:
                front = min(front, omitted.x - half_x)
            else:
                back = min(back, -omitted.x - half_x)
        yaw = heading - theta
        half_x = (length * abs(math.cos(yaw)) + width * abs(math.sin(yaw))) / 2
        if min(back, front) < half_x:
            raise _Skip("ego_footprint_outside_recording_visibility")
        quality.update(back_visible_m=back, front_visible_m=front,
                       longitudinal_coverage_required=True,
                       visibility_policy="orthophoto_connected_corridor_and_retained_context")
    if target_speed is None:
        target_speed = min(speed, speed_limit) if math.isfinite(speed_limit) and speed_limit > 0 else speed
    observation = Observation(
        np.array([0., 0., _wrap(heading - theta), body_vx, body_vy, yaw_rate, steering]),
        road, obstacles, sim_time_s, target_speed,
        float(quality["mapped_extent_m"][1] - max(5., length)), route)
    quality.update(ego_length_m=length, ego_width_m=width,
                   physical_neighbours_retained=min(len(neighbours), max_neighbors),
                   physical_neighbours_truncated=max(0, len(neighbours) - max_neighbors))
    return observation, quality


def iter_exid(source: Path, recordings=None, *, stride_frames=25,
              max_samples_per_recording=100, max_neighbors=16, neighbor_radius_m=120.,
              ego_classes=("car",), min_speed_m_s=1., max_speed_m_s=35.,
              split_by="recording", seed=101, stats=None, sampling="legacy",
              event_spacing_s=1., event_offsets_s=(-.4, 0., .4)):
    """Yield scene dictionaries from a ZIP or extracted dataset directory.

    One metadata-midpoint candidate per eligible track is aligned to the stride
    grid.  A deterministic oversampled candidate pool is selected *before* the
    large trajectory CSV is read.  Only these frames are retained, limiting
    memory independently of recording duration.  This selection uses lifetimes
    solely for sampling; future measurements never become model inputs.
    The optional event path discovers ramp transitions and changes in gaps,
    then reads the selected frames without passing their event data to the model.
    """
    if stride_frames < 1 or max_samples_per_recording < 1 or max_neighbors < 0:
        raise ValueError("stride/sample limits must be positive and neighbour limit nonnegative")
    if neighbor_radius_m <= 0 or min_speed_m_s < 0 or max_speed_m_s <= min_speed_m_s:
        raise ValueError("invalid exiD speed or neighbour-radius bounds")
    if split_by not in ("recording", "location"):
        raise ValueError("split_by must be recording or location")
    if sampling not in ("legacy", "events"):
        raise ValueError("sampling must be legacy or events")
    if (not math.isfinite(event_spacing_s) or event_spacing_s <= 0
            or not event_offsets_s or not all(math.isfinite(value) for value in event_offsets_s)):
        raise ValueError("event timing must be finite, with positive spacing")
    stats = {} if stats is None else stats
    classes = {str(value).lower() for value in ego_classes}
    with RawSource(Path(source)) as raw:
        names = raw.names()
        available = _recording_names(names)
        selected = sorted(available) if recordings is None else [f"{int(value):02d}" for value in recordings]
        missing = set(selected) - set(available)
        if missing:
            raise ValueError(f"exiD recordings not found: {sorted(missing)}")
        for recording in selected:
            _count(stats, "recordings_seen")
            recording_path = available[recording]
            try:
                recording_meta, location, frame_rate, origin, map_path, lane_map = _recording_map(raw, names, recording_path)
                photo_bounds = (_photo_bounds(raw, names, recording_path, recording_meta)
                                if sampling == "events" else None)
            except _Skip as exc:
                _skip(stats, str(exc))
                continue
            meta_path = recording_path.replace("_recordingMeta.csv", "_tracksMeta.csv")
            tracks_path = recording_path.replace("_recordingMeta.csv", "_tracks.csv")
            track_meta, track_limits, candidates = {}, {}, []
            with raw.open_text(meta_path) as stream:
                for row in csv.DictReader(stream):
                    track_id = int(row["trackId"])
                    track_meta[track_id] = row
                    if row["class"].lower() not in classes:
                        continue
                    first, last = int(row["initialFrame"]), int(row["finalFrame"])
                    track_limits[track_id] = (first, last)
                    first_grid = math.ceil(first / stride_frames) * stride_frames
                    last_grid = math.floor(last / stride_frames) * stride_frames
                    if first_grid > last_grid:
                        _skip(stats, "track_has_no_stride_frame")
                        continue
                    frame = int(np.clip(round((first + last) / (2 * stride_frames)) * stride_frames,
                                        first_grid, last_grid))
                    candidates.append((frame, track_id, "normal", "normal", frame))
            rng = np.random.default_rng(seed + int(recording))
            pool_limit = max_samples_per_recording * 8
            if candidates:
                candidates = [candidates[index] for index in rng.permutation(len(candidates))[:pool_limit]]
            if sampling == "events":
                offsets = sorted({round(value * frame_rate) for value in event_offsets_s})
                spacing = max(1, round(event_spacing_s * frame_rate))
                events = _event_candidates(raw, tracks_path, track_limits, lane_map, spacing, offsets,
                                           rng, pool_limit, stats)
                identified = {(row[0], row[1]) for row in events}
                normal = [row for row in candidates if (row[0], row[1]) not in identified]
                # Reserve a small normal stratum when both groups are available.
                normal_interval = 5
                candidates = []
                event_index = normal_index = 0
                while len(candidates) < pool_limit and (event_index < len(events) or normal_index < len(normal)):
                    if (normal_index < len(normal) and (event_index >= len(events)
                            or len(candidates) % normal_interval == normal_interval - 1)):
                        candidates.append(normal[normal_index])
                        normal_index += 1
                    else:
                        candidates.append(events[event_index])
                        event_index += 1
            target_frames = {candidate[0] for candidate in candidates}
            frames = defaultdict(list)
            with raw.open_text(tracks_path) as stream:
                reader = csv.DictReader(stream)
                if not _TRACK_COLUMNS <= set(reader.fieldnames or ()):
                    raise ValueError("exiD trajectory CSV lacks required v2/current-kinematics columns")
                for row in reader:
                    _count(stats, "trajectory_rows_scanned")
                    frame = int(row["frame"])
                    if frame in target_frames:
                        frames[frame].append(row)
                        _count(stats, "trajectory_rows_retained")
            _count(stats, "selected_frames", len(target_frames))
            yielded = 0
            for frame, track_id, kind, phase, event_frame in candidates:
                if yielded >= max_samples_per_recording:
                    break
                _count(stats, "ego_candidates_checked")
                ego = next((row for row in frames[frame] if int(row["trackId"]) == track_id), None)
                if ego is None:
                    _skip(stats, "missing_current_ego_row")
                    continue
                try:
                    limit = float(recording_meta.get("speedLimit", -1) or -1)
                    observation, quality = _observation(
                        lane_map, ego, _current_pose(ego), frames[frame], recording, frame / frame_rate, limit,
                        min_speed=min_speed_m_s, max_speed=max_speed_m_s, max_neighbors=max_neighbors,
                        neighbor_radius=neighbor_radius_m, stats=stats, photo_bounds=photo_bounds)
                except (_Skip, ValueError, KeyError) as exc:
                    _skip(stats, str(exc) if isinstance(exc, _Skip) else "invalid_current_observation")
                    continue
                sample_id = f"exid:{recording}:{frame}:{track_id}"
                quality.update({
                    "frame": frame, "track_id": track_id, "frame_rate_hz": frame_rate,
                    "ego_class": track_meta[track_id]["class"],
                    "state_approximations": {"yaw_rate_rad_s": "unavailable_assumed_zero",
                                              "steering_angle_rad": "unavailable_assumed_zero"},
                    "projection": "WGS84_UTM32N_EPSG32632_minus_recording_origin",
                    "utm_origin_m": origin.tolist(), "map_path": map_path,
                    "recording_meta_path": recording_path, "tracks_path": tracks_path,
                    "target_speed_source": "min_current_speed_and_known_limit",
                    "sampling": "one_metadata_midpoint_per_track_aligned_to_stride",
                    "future_measurements_used": False,
                })
                yielded += 1
                _count(stats, "yielded")
                root = {}
                if sampling == "events":
                    event_id = f"exid:{recording}:{track_id}:{event_frame}:{kind}"
                    quality.update(event_id=event_id, event_kind=kind, event_phase=phase, event_frame=event_frame,
                                   sampling="recorded_lanelet_and_current_traffic_events",
                                   min_speed_m_s=min_speed_m_s, max_speed_m_s=max_speed_m_s,
                                   observation_max_neighbors=max_neighbors,
                                   observation_neighbor_radius_m=neighbor_radius_m)
                    root = {"root_id": f"exid:{recording}:track:{track_id}"}
                    _count(stats.setdefault("event_samples", {}), kind)
                yield {"sample_id": sample_id, "source": "exid", "recording_id": recording,
                       "location_id": str(location),
                       "group_id": f"exid:{split_by}:{recording if split_by == 'recording' else location}",
                       "scene_id": sample_id, "observation": serialize_observation(observation),
                       "metadata": quality, **root}


def augment_exid(source, parents, *, settings, config, max_neighbors=16, neighbor_radius_m=120., stats=None):
    """Re-read train ego windows and reconstruct same-time exiD observations."""
    from highway_mppi.data.perturbation import (
        PerturbationRejected, augmented_record, perturb_trajectory, perturbation_specs,
    )

    if max_neighbors < 0 or not math.isfinite(neighbor_radius_m) or neighbor_radius_m <= 0:
        raise ValueError("invalid exiD augmentation neighbour limits")
    stats = {} if stats is None else stats
    by_recording = defaultdict(list)
    for parent in parents:
        if parent.get("source") != "exid" or parent.get("split") != "train":
            raise ValueError("exiD augmentation parents must be assigned to train")
        if parent.get("parent_sample_id") is not None:
            raise ValueError("exiD augmentation parents must be original observations")
        by_recording[f"{int(parent['recording_id']):02d}"].append(parent)
    with RawSource(Path(source)) as raw:
        names = raw.names()
        available = _recording_names(names)
        if missing := set(by_recording) - set(available):
            raise ValueError(f"exiD recordings not found: {sorted(missing)}")
        for recording, source_parents in by_recording.items():
            recording_path = available[recording]
            try:
                meta, location, frame_rate, _, map_path, lane_map = _recording_map(raw, names, recording_path)
                photo_bounds = _photo_bounds(raw, names, recording_path, meta)
            except _Skip as exc:
                for _ in source_parents:
                    _skip(stats, str(exc))
                continue
            tracks_path = recording_path.replace("_recordingMeta.csv", "_tracks.csv")
            offsets = max(1, round(settings.half_window_s * frame_rate))
            target_frames, target_windows = set(), defaultdict(set)
            for parent in source_parents:
                quality = parent["metadata"]
                if (int(parent["location_id"]) != location or quality.get("map_path") != map_path
                        or not math.isclose(quality["frame_rate_hz"], frame_rate)
                        or quality.get("recording_meta_path") != recording_path
                        or quality.get("tracks_path") != tracks_path):
                    raise ValueError(f"exiD parent recording metadata differs: {parent['sample_id']}")
                frame, track = quality["frame"], quality["track_id"]
                target_frames.add(frame)
                target_windows[track].update(range(frame - offsets, frame + offsets + 1))
            frames, ego_rows = defaultdict(list), defaultdict(dict)
            with raw.open_text(tracks_path) as stream:
                reader = csv.DictReader(stream)
                if not _TRACK_COLUMNS <= set(reader.fieldnames or ()):
                    raise ValueError("exiD trajectory CSV lacks required v2/current-kinematics columns")
                for row in reader:
                    _count(stats, "augmentation_rows_scanned")
                    frame, track = int(row["frame"]), int(row["trackId"])
                    if frame in target_frames:
                        frames[frame].append(row)
                    if track in target_windows and frame in target_windows[track]:
                        ego_rows[track][frame] = row
            for parent in source_parents:
                _count(stats, "augmentation_parents_checked")
                quality = parent["metadata"]
                frame, track = quality["frame"], quality["track_id"]
                try:
                    ego = ego_rows[track][frame]
                    window = [ego_rows[track][index] for index in range(frame - offsets, frame + offsets + 1)]
                except KeyError:
                    _skip(stats, "incomplete_raw_ego_window")
                    continue
                try:
                    poses = [_current_pose(row) for row in window]
                    positions = np.asarray([pose[0] for pose in poses])
                    velocities = np.asarray([pose[2] for pose in poses])
                except _Skip as exc:
                    _skip(stats, str(exc))
                    continue
                raw_point, raw_heading, raw_velocity, _, _ = poses[offsets]
                for spec in perturbation_specs(parent["sample_id"], settings):
                    _count(stats, "augmentation_variants_attempted")
                    try:
                        point, velocity, yaw_rate, steering = perturb_trajectory(
                            positions, velocities, 1 / frame_rate, spec, config.vehicle)
                        heading = raw_heading + _wrap(
                            math.atan2(velocity[1], velocity[0]) - math.atan2(raw_velocity[1], raw_velocity[0]))
                        observation, rebuilt_quality = _observation(
                            lane_map, ego, (point, heading, velocity, yaw_rate, steering), frames[frame],
                            recording, frame / frame_rate, -1., target_speed=parent["observation"]["target_speed_m_s"],
                            min_speed=quality.get("min_speed_m_s", 1.),
                            max_speed=quality.get("max_speed_m_s", 35.),
                            max_neighbors=quality.get("observation_max_neighbors", max_neighbors),
                            neighbor_radius=quality.get("observation_neighbor_radius_m", neighbor_radius_m),
                            stats=stats, anchored_lane=quality["current_lanelet_id"], photo_bounds=photo_bounds)
                        if rebuilt_quality["route_lanelet_ids"] != quality["route_lanelet_ids"]:
                            raise _Skip("perturbation_changes_map_route")
                        rebuilt = {**parent, "observation": serialize_observation(observation),
                                   "metadata": {**quality, **rebuilt_quality,
                                       "recorded_world_pose_xy_m": raw_point.tolist(),
                                       "perturbed_world_pose_xy_m": point.tolist(),
                                       "augmentation_window_frames": [frame - offsets, frame + offsets],
                                       "state_approximations": {
                                           "yaw_rate_rad_s": "derived_from_pose_perturbation",
                                           "steering_angle_rad": "derived_from_pose_perturbation"}}}
                        variant = augmented_record(parent, rebuilt, spec, config)
                    except (_Skip, PerturbationRejected) as exc:
                        _skip(stats, str(exc))
                        continue
                    _count(stats, "augmentation_variants_yielded")
                    yield variant

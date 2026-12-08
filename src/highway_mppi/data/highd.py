"""Current-scene highD import for common-model CEM distillation.

The released tracks CSV is ordered by track. A stride or a bounded event scan
selects frame numbers, then the importer streams the same-frame raw actors.
Event detection and perturbation windows use recorded motion offline. Planner
inputs are rebuilt at the selected instant without future actor states.

highD stores image-frame box corners: ``width`` is vehicle length and ``height``
is vehicle width.  Coordinates below use the ego box center as origin, road
forward as +X, and driving-left as +Y.  The unobserved yaw rate and steering are
explicit zero approximations, not measured vehicle controls.  This imports real
traffic contexts for CEM labeling; it does not provide human control labels.
"""

from __future__ import annotations

import csv
from collections import defaultdict, deque
import hashlib
from itertools import zip_longest
import math
from pathlib import Path
import re
from typing import Iterator, Sequence

import numpy as np

from highway_mppi.data.common import RawSource, serialize_observation
from highway_mppi.types import Observation, Obstacle, Road, Route


def _bump(stats, name, value=1):
    if stats is not None:
        stats[name] = stats.get(name, 0) + value


def _number(value, default=float("nan")):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _required(reader, names, entry):
    missing = set(names) - set(reader.fieldnames or ())
    if missing:
        raise ValueError(f"highD {entry} missing required columns: {', '.join(sorted(missing))}")


def _recording_id(value):
    try:
        return str(int(str(value))).zfill(2)
    except ValueError as error:
        raise ValueError(f"invalid highD recording ID: {value!r}") from error


def _entries(names, recordings):
    result = {}
    for name in sorted(names):
        match = re.search(r"(?:^|/)(\d+)_tracks\.csv$", name)
        if match:
            recording = _recording_id(match.group(1))
            if recording in result:
                raise ValueError(f"ambiguous highD recording {recording}: multiple tracks CSVs")
            result[recording] = name
    requested = sorted(result) if recordings is None else list(dict.fromkeys(
        _recording_id(value) for value in recordings))
    for recording in requested:
        if recording not in result:
            raise FileNotFoundError(f"highD recording {recording} was not found in source")
        yield recording, result[recording]


def _track_metadata(source, name):
    with source.open_text(name) as stream:
        reader = csv.DictReader(stream)
        _required(reader, ("id", "class", "drivingDirection", "initialFrame", "finalFrame"), name)
        result = {}
        for row in reader:
            try:
                track = int(row["id"])
                direction = int(row["drivingDirection"])
                initial, final = int(row["initialFrame"]), int(row["finalFrame"])
            except (TypeError, ValueError) as error:
                raise ValueError(f"invalid highD track metadata in {name}") from error
            result[track] = {"class": row["class"], "direction": direction,
                             "initial": initial, "final": final}
        return result


def _markings(recording_meta, field):
    values = sorted(_number(part) for part in recording_meta.get(field, "").split(";") if part.strip())
    if len(values) < 2 or not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
        raise ValueError(f"highD requires ordered finite {field} with at least two boundaries")
    return np.asarray(values)


def _read_frames(source, name, frames, tracks, stats, *, history=None):
    selected = {frame: [] for frame in frames}
    with source.open_text(name) as stream:
        reader = csv.DictReader(stream)
        _required(reader, ("frame", "id", "x", "y", "width", "height", "xVelocity", "yVelocity"), name)
        for row in reader:
            _bump(stats, "track_rows_scanned")
            try:
                frame = int(row["frame"])
            except (TypeError, ValueError):
                _bump(stats, "malformed_rows_skipped")
                continue
            frame_history = history.get(frame, {}) if history is not None else {}
            if frame not in selected and not frame_history:
                continue
            try:
                track_id = int(row["id"])
            except (TypeError, ValueError):
                _bump(stats, "malformed_rows_skipped")
                continue
            if frame not in selected and track_id not in frame_history:
                continue
            track = tracks.get(track_id)
            if track is None or track["direction"] not in (1, 2):
                _bump(stats, "unknown_track_or_direction_skipped")
                continue
            length, width = _number(row["width"]), _number(row["height"])
            x, y = _number(row["x"]), _number(row["y"])
            vx, vy = _number(row["xVelocity"]), _number(row["yVelocity"])
            if not np.isfinite((length, width, x, y, vx, vy)).all() or min(length, width) <= 0:
                _bump(stats, "malformed_rows_skipped")
                continue
            entry = {
                "id": track_id, "class": track["class"], "direction": track["direction"],
                "x": x + length / 2, "y": y + width / 2,
                "length": length, "width": width, "vx": vx, "vy": vy,
                "front_visible_m": _number(row.get("frontSightDistance"), None),
                "back_visible_m": _number(row.get("backSightDistance"), None),
            }
            if frame in selected:
                selected[frame].append(entry)
                _bump(stats, "selected_frame_rows_retained")
            if track_id in frame_history:
                frame_history[track_id] = entry
    return selected


EVENT_KINDS = ("lead_braking", "closing", "lane_change", "adjacent_occupancy", "following", "cruise")


def _event_frames(source, name, tracks, fps, spacing_s, offsets_s, stride_frames, limit, rng,
                  classes, min_speed, max_speed, stats):
    """Select deterministic, stratified ego/frame anchors with bounded storage."""
    anchors = {kind: [] for kind in EVENT_KINDS}
    counts = dict.fromkeys(EVENT_KINDS, 0)
    spacing = max(1, round(spacing_s * fps))
    lead_window = max(1, round(.20 * fps))
    offsets = sorted(set(round(seconds * fps) for seconds in offsets_s), key=lambda n: (abs(n), n))
    history = deque()
    previous = None
    last_event = None
    last_control = None
    with source.open_text(name) as stream:
        reader = csv.DictReader(stream)
        _required(reader, ("id", "frame", "xVelocity", "yVelocity", "laneId", "dhw", "precedingId",
                           "precedingXVelocity", "leftAlongsideId", "rightAlongsideId"), name)
        for row in reader:
            _bump(stats, "event_rows_scanned")
            try:
                track_id, frame, lane = int(row["id"]), int(row["frame"]), int(row["laneId"])
                lead = int(row["precedingId"])
                occupied = bool(int(row["leftAlongsideId"]) or int(row["rightAlongsideId"]))
                vx, vy, lead_vx, gap = (float(row[key]) for key in
                                        ("xVelocity", "yVelocity", "precedingXVelocity", "dhw"))
            except (TypeError, ValueError):
                _bump(stats, "event_malformed_rows_skipped")
                continue
            track = tracks.get(track_id)
            if track is None or track["class"].casefold() not in classes or track["direction"] not in (1, 2):
                continue
            if not np.isfinite((vx, vy, lead_vx, gap)).all():
                _bump(stats, "event_malformed_rows_skipped")
                continue
            contiguous = previous is not None and previous[0] == track_id and previous[1] + 1 == frame
            if previous is None or previous[0] != track_id:
                last_event = last_control = None
            same_lead = contiguous and lead > 0 and previous[3] == lead
            if not same_lead:
                history.clear()
            sign = -1 if track["direction"] == 1 else 1
            lead_speed = sign * lead_vx
            history.append((frame, lead_speed))
            while len(history) > 1 and history[1][0] <= frame - lead_window:
                history.popleft()
            oldest_frame, oldest_speed = history[0]
            following = lead > 0 and 0 < gap <= 45.
            closing_speed = sign * vx - lead_speed
            braking = (following and frame - oldest_frame >= lead_window
                       and (lead_speed - oldest_speed) * fps <= -2.0 * (frame - oldest_frame))
            closing = following and closing_speed >= 2. and gap <= 6. * closing_speed
            kind = None
            if braking and (not contiguous or not previous[5]):
                kind = "lead_braking"
            elif closing and (not contiguous or not previous[6]):
                kind = "closing"
            elif contiguous and lane != previous[2]:
                kind = "lane_change"
            elif occupied and (not contiguous or not previous[4]):
                kind = "adjacent_occupancy"
            previous = (track_id, frame, lane, lead, occupied, braking, closing)
            if not min_speed <= math.hypot(vx, vy) <= max_speed or sign * vx <= 0:
                continue
            if kind is not None and (last_event is None or frame - last_event >= spacing):
                last_event = frame
            elif (kind is None and (frame - track["initial"]) % stride_frames == 0
                  and (last_event is None or frame - last_event >= spacing)
                  and (last_control is None or frame - last_control >= spacing)):
                last_control = frame
                kind = "following" if following else "cruise"
            else:
                continue
            counts[kind] += 1
            pool = anchors[kind]
            pick = int(rng.integers(counts[kind]))
            candidate = track_id, frame
            if len(pool) < limit:
                pool.append(candidate)
            elif pick < limit:
                pool[pick] = candidate

    if stats is not None:
        for kind, count in counts.items():
            _bump(stats.setdefault("event_anchors_detected", {}), kind, count)
    # Take one anchor per event kind in each round. All selected phases of an
    # anchor share its root. Controls intentionally use only the anchor frame.
    by_kind = [[(kind, *pool[index]) for index in rng.permutation(len(pool))]
               for kind, pool in anchors.items()]
    selected = {}
    for selection in zip_longest(*by_kind):
        for kind, track_id, anchor in (item for item in selection if item is not None):
            track = tracks[track_id]
            for shift in offsets if kind in EVENT_KINDS[:4] else (0,):
                frame = anchor + shift
                if track["initial"] <= frame <= track["final"]:
                    selected.setdefault((frame, track_id), (kind, anchor, shift))
                if len(selected) == limit:
                    return selected
    return selected


def _ego_rejection(ego, markings, classes, min_speed, max_speed):
    if ego is None:
        return "event_ego_missing_skipped"
    if ego["class"].casefold() not in classes:
        return "ego_class_skipped"
    speed = math.hypot(ego["vx"], ego["vy"])
    sign = -1 if ego["direction"] == 1 else 1
    if not min_speed <= speed <= max_speed or sign * ego["vx"] <= 0:
        return "ego_speed_or_direction_skipped"
    edges = markings[ego["direction"]]
    if not edges[0] <= ego["y"] <= edges[-1]:
        return "ego_outside_carriageway_skipped"
    return None


def _recording_metadata(raw, name):
    with raw.open_text(name) as stream:
        reader = csv.DictReader(stream)
        _required(reader, ("frameRate", "locationId", "upperLaneMarkings", "lowerLaneMarkings"), name)
        meta = next(reader, None)
        if meta is None:
            raise ValueError(f"empty highD recording metadata: {name}")
    fps = _number(meta["frameRate"])
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError(f"invalid highD frame rate in {name}")
    location_number = _number(meta["locationId"])
    if not np.isfinite(location_number) or location_number != int(location_number):
        raise ValueError(f"invalid highD location ID in {name}")
    return fps, str(int(location_number)), {1: _markings(meta, "upperLaneMarkings"),
                                           2: _markings(meta, "lowerLaneMarkings")}


def _sample(recording, location, frame, ego, objects, markings, fps, *,
            max_neighbors, neighbor_radius, split_by, reference_ego=None):
    # Direction 1 travels left in the upper image carriageway.  A 180-degree
    # rotation after image-Y inversion keeps driving-left positive in both.
    sign = -1.0 if ego["direction"] == 1 else 1.0
    edges = markings[ego["direction"]]
    center_y = ego["y"]
    reference = ego if reference_ego is None else reference_ego
    road_y = -sign * (edges - center_y)
    lane_index = int(np.clip(np.searchsorted(edges, reference["y"], side="right") - 1, 0, len(edges) - 2))
    raw_lane_y = float((edges[lane_index] + edges[lane_index + 1]) / 2)
    route_y = -sign * (raw_lane_y - center_y)
    lane_width = float(np.median(np.diff(edges)))
    ego_vx, ego_vy = sign * ego["vx"], -sign * ego["vy"]
    speed = math.hypot(ego_vx, ego_vy)
    yaw = math.atan2(ego_vy, ego_vx)
    route_x_offset = sign * (reference["x"] - ego["x"])
    neighbors = []
    for other in objects:
        if other["id"] == ego["id"] or other["direction"] != ego["direction"]:
            continue
        if not edges[0] <= other["y"] <= edges[-1]:
            continue
        dx, dy = sign * (other["x"] - ego["x"]), -sign * (other["y"] - center_y)
        distance = math.hypot(dx, dy)
        if distance > neighbor_radius:
            continue
        vx, vy = sign * other["vx"], -sign * other["vy"]
        heading = math.atan2(vy, vx) if math.hypot(vx, vy) > .1 else 0.0
        neighbors.append((distance, other["id"], Obstacle(
            x=dx, y=dy, length=other["length"], width=other["width"], yaw=heading,
            vx=vx, vy=vy, actor_id=f"highd:{recording}:{other['id']}",
        )))
    neighbors.sort(key=lambda item: (item[0], item[1]))
    obstacles = tuple(item[2] for item in neighbors[:max_neighbors])
    observation = Observation(
        state=np.array([0., 0., yaw, speed, 0., ego.get("yaw_rate", 0.), ego.get("steering_angle", 0.)]),
        road=Road(float(road_y.min()), float(road_y.max()), lane_width),
        obstacles=obstacles, sim_time_s=(frame - 1) / fps,
        target_speed_m_s=math.hypot(reference["vx"], reference["vy"]), goal_x_m=150. + route_x_offset,
        route=Route(((-20. + route_x_offset, route_y), (250. + route_x_offset, route_y))),
    )
    group = f"highd:{split_by}:{recording if split_by == 'recording' else location}"
    finite_or_none = lambda value: float(value) if value is not None and np.isfinite(value) else None
    return {
        "sample_id": f"highd:{recording}:{frame}:{ego['id']}", "source": "highd",
        "recording_id": recording, "location_id": location, "group_id": group,
        "scene_id": f"highd:{recording}:{frame}",
        "observation": serialize_observation(observation),
        "metadata": {
            "frame": frame, "ego_track_id": ego["id"], "ego_class": ego["class"],
            "frame_rate_hz": fps, "driving_direction": ego["direction"],
            "coordinate_frame": "ego_box_center_origin_road_forward_X_driving_left_Y_SI",
            "raw_ego_box_center_m": [ego["x"], ego["y"]],
            "observed_ego_length_m": ego["length"], "observed_ego_width_m": ego["width"],
            "ego_model_geometry_policy": "downstream common vehicle config; observed dimensions retained as provenance",
            "state_approximations": {"yaw": "current_velocity_heading",
                "vy": "zero_in_velocity_aligned_body_frame", "yaw_rate": "unobserved_zero",
                "steering_angle": "unobserved_zero"},
            "route_policy": "straight_current_lane_center_from_present_geometry",
            "road_geometry_policy": "straight_same_direction_carriageway_lane_markings",
            "lane_width_policy": "median_adjacent_lane_marking_spacing",
            "target_speed_policy": "current_observed_speed_magnitude",
            "neighbor_policy": "same_frame_same_carriageway_current_distance",
            "neighbors_available": len(neighbors), "neighbors_retained": len(obstacles),
            "neighbors_truncated": len(neighbors) > len(obstacles),
            "front_visible_m": finite_or_none(ego["front_visible_m"]),
            "back_visible_m": finite_or_none(ego["back_visible_m"]),
            "future_information_used": False, "human_control_labels_available": False,
        },
    }


def iter_highd(source: Path, recordings: Sequence[str] | None = None, *,
               stride_frames: int = 25, max_samples_per_recording: int = 100,
               max_neighbors: int = 16, neighbor_radius_m: float = 120.,
               ego_classes: tuple = ("Car",), min_speed_m_s: float = 1.,
               max_speed_m_s: float = 35., split_by: str = "recording", seed: int = 101,
               stats: dict | None = None, sampling: str = "stride", event_spacing_s: float = 1.,
               event_offsets_s: Sequence[float] = (-.4, 0., .4)) -> Iterator[dict]:
    """Yield serialized scene records from a dataset ZIP or extracted directory.

    A recording retains at most ``max_samples_per_recording`` distinct frames.
    Egocentric samples are emitted in rounds across those frames, avoiding a
    prefix-only time bias when several vehicles are eligible at one frame.
    Group IDs are provided for the caller's deterministic group-level split.
    """
    for name, value in (("stride_frames", stride_frames),
                        ("max_samples_per_recording", max_samples_per_recording)):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if type(max_neighbors) is not int or max_neighbors < 0:
        raise ValueError("max_neighbors must be a nonnegative integer")
    if (not np.isfinite((neighbor_radius_m, min_speed_m_s, max_speed_m_s)).all()
            or neighbor_radius_m <= 0 or not 0 <= min_speed_m_s < max_speed_m_s):
        raise ValueError("invalid highD neighbor radius or speed range")
    if split_by not in ("recording", "location"):
        raise ValueError("split_by must be recording or location")
    if sampling not in ("stride", "events"):
        raise ValueError("highD sampling must be stride or events")
    event_offsets_s = tuple(event_offsets_s)
    if (not np.isfinite(event_spacing_s) or event_spacing_s <= 0. or 0. not in event_offsets_s
            or not np.isfinite(event_offsets_s).all()):
        raise ValueError("event spacing must be positive and finite offsets must include zero")
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    classes = {str(value).casefold() for value in ego_classes}
    if not classes:
        raise ValueError("ego_classes must not be empty")
    with RawSource(Path(source)) as raw:
        entries = list(_entries(raw.names(), recordings))
        if not entries:
            raise FileNotFoundError("no highD *_tracks.csv recordings found")
        for recording, tracks_name in entries:
            _bump(stats, "recordings_seen")
            prefix = tracks_name[:-len("tracks.csv")]
            meta_name, static_name = prefix + "recordingMeta.csv", prefix + "tracksMeta.csv"
            fps, location, markings = _recording_metadata(raw, meta_name)
            tracks = _track_metadata(raw, static_name)
            if not tracks:
                _bump(stats, "empty_recordings_skipped")
                continue
            recording_seed = int.from_bytes(hashlib.sha256(f"{seed}:highd:{recording}".encode()).digest()[:8], "big")
            rng = np.random.default_rng(recording_seed)
            if sampling == "events":
                selected = _event_frames(raw, tracks_name, tracks, fps, event_spacing_s, event_offsets_s,
                                         stride_frames, max_samples_per_recording, rng, classes,
                                         min_speed_m_s, max_speed_m_s, stats)
                frames = sorted({frame for frame, _ in selected})
                _bump(stats, "frames_selected", len(frames))
                objects_by_frame = _read_frames(raw, tracks_name, frames, tracks, stats)
                by_frame = {frame: {item["id"]: item for item in objects}
                            for frame, objects in objects_by_frame.items()}
                for (frame, track_id), (kind, anchor, shift) in selected.items():
                    ego = by_frame[frame].get(track_id)
                    reason = _ego_rejection(ego, markings, classes, min_speed_m_s, max_speed_m_s)
                    if reason is not None:
                        _bump(stats, reason)
                        continue
                    row = _sample(recording, location, frame, ego, objects_by_frame[frame], markings, fps,
                                  max_neighbors=max_neighbors, neighbor_radius=neighbor_radius_m, split_by=split_by)
                    row["root_id"] = f"highd:{recording}:{track_id}:event:{anchor}"
                    row["metadata"].update(event_kind=kind, event_anchor_frame=anchor,
                                           event_phase="before" if shift < 0 else "after" if shift > 0 else "at")
                    if stats is not None:
                        _bump(stats.setdefault("event_samples_emitted", {}), kind)
                    _bump(stats, "samples_emitted")
                    yield row
                _bump(stats, "recordings_imported")
                continue
            first = min(track["initial"] for track in tracks.values())
            last = max(track["final"] for track in tracks.values())
            candidate_frames = list(range(first, last + 1, stride_frames))
            if not candidate_frames:
                _bump(stats, "empty_recordings_skipped")
                continue
            count = min(len(candidate_frames), max_samples_per_recording)
            frames = [candidate_frames[index] for index in np.linspace(0, len(candidate_frames) - 1,
                                                                     count, dtype=int)]
            _bump(stats, "frames_selected", len(frames))
            objects_by_frame = _read_frames(raw, tracks_name, frames, tracks, stats)
            eligible = {}
            for frame in frames:
                objects = objects_by_frame[frame]
                candidates = []
                for ego in sorted(objects, key=lambda item: item["id"]):
                    reason = _ego_rejection(ego, markings, classes, min_speed_m_s, max_speed_m_s)
                    if reason is not None:
                        _bump(stats, reason)
                        continue
                    candidates.append(ego)
                if candidates:
                    order = rng.permutation(len(candidates))
                    eligible[frame] = [candidates[index] for index in order]
                else:
                    _bump(stats, "frames_without_eligible_ego")
            emitted, round_index = 0, 0
            while emitted < max_samples_per_recording:
                available = False
                for frame in frames:
                    candidates = eligible.get(frame, ())
                    if round_index >= len(candidates):
                        continue
                    available = True
                    sample = _sample(recording, location, frame, candidates[round_index],
                                     objects_by_frame[frame], markings, fps,
                                     max_neighbors=max_neighbors, neighbor_radius=neighbor_radius_m,
                                     split_by=split_by)
                    emitted += 1
                    _bump(stats, "samples_emitted")
                    yield sample
                    if emitted >= max_samples_per_recording:
                        break
                if not available:
                    break
                round_index += 1
            _bump(stats, "recordings_imported")


def augment_highd(source, parents, *, settings, config, max_neighbors=16, neighbor_radius_m=120., stats=None):
    """Rebuild train observations from bounded raw ego windows and current actors."""
    from highway_mppi.data.perturbation import PerturbationRejected, augmented_record, perturbation_specs

    if (type(max_neighbors) is not int or max_neighbors < 0 or not math.isfinite(neighbor_radius_m)
            or neighbor_radius_m <= 0):
        raise ValueError("invalid highD neighbor radius or cap")
    by_recording = defaultdict(list)
    for parent in parents:
        if parent["source"] == "highd" and parent.get("split") == "train" and not parent.get("parent_sample_id"):
            by_recording[_recording_id(parent["recording_id"])].append(parent)
    if not by_recording:
        return

    with RawSource(Path(source)) as raw:
        for recording, name in _entries(raw.names(), sorted(by_recording)):
            prefix = name[:-len("tracks.csv")]
            fps, location, markings = _recording_metadata(raw, prefix + "recordingMeta.csv")
            tracks = _track_metadata(raw, prefix + "tracksMeta.csv")
            parents = by_recording[recording]
            half_window = max(2, round(settings.half_window_s * fps))
            history = defaultdict(dict)
            for parent in parents:
                metadata = parent["metadata"]
                frame, track_id = metadata["frame"], metadata["ego_track_id"]
                for index in range(frame - half_window, frame + half_window + 1):
                    history[index][track_id] = None
            frames = {parent["metadata"]["frame"] for parent in parents}
            objects = _read_frames(raw, name, frames, tracks, stats, history=history)
            for parent in parents:
                metadata = parent["metadata"]
                frame, track_id = metadata["frame"], metadata["ego_track_id"]
                window = [history[index][track_id] for index in range(frame - half_window, frame + half_window + 1)]
                group_kind = "location" if parent["group_id"].startswith("highd:location:") else "recording"
                for spec in perturbation_specs(parent["sample_id"], settings):
                    spec["effective_half_window_s"] = half_window / fps
                    _bump(stats, "augmentation_attempted")
                    try:
                        if any(item is None for item in window):
                            raise PerturbationRejected("missing_ego_window")
                        rebuilt = _perturbed_sample(recording, location, frame, window, objects[frame], markings,
                                                    fps, spec, config, parent, group_kind)
                        child = augmented_record(parent, rebuilt, spec, config)
                        if any(spec[key] for key in ("forward_m", "left_m", "heading_rad")):
                            _limit_neighbors(child, max_neighbors, neighbor_radius_m)
                        else:
                            for key in ("neighbors_available", "neighbors_retained", "neighbors_truncated"):
                                child["metadata"][key] = metadata[key]
                    except PerturbationRejected as error:
                        if stats is not None:
                            _bump(stats.setdefault("augmentation_skip_reasons", {}), str(error))
                        continue
                    _bump(stats, "augmentation_emitted")
                    yield child


def _perturbed_sample(recording, location, frame, window, objects, markings, fps, spec, config, parent, group_kind):
    from highway_mppi.data.perturbation import PerturbationRejected, perturb_trajectory

    reference = window[len(window) // 2]
    if parent["location_id"] != location or parent["metadata"]["raw_ego_box_center_m"] != [reference["x"], reference["y"]]:
        raise PerturbationRejected("raw_parent_mismatch")
    ego = dict(reference)
    if any(spec[key] for key in ("forward_m", "left_m", "heading_rad")):
        positions = np.array([[row["x"], row["y"]] for row in window])
        velocities = np.array([[row["vx"], row["vy"]] for row in window])
        position, velocity, yaw_rate, steering = perturb_trajectory(
            positions, velocities, 1. / fps, spec, config.vehicle, left_sign=-1)
        ego.update(x=float(position[0]), y=float(position[1]), vx=float(velocity[0]), vy=float(velocity[1]),
                   yaw_rate=float(yaw_rate), steering_angle=float(steering))
    sign = -1 if reference["direction"] == 1 else 1
    if sign * ego["vx"] <= 0:
        raise PerturbationRejected("ego_direction")
    if reference["front_visible_m"] is None or reference["back_visible_m"] is None:
        raise PerturbationRejected("insufficient_coverage")
    shift = sign * (ego["x"] - reference["x"])
    ego["front_visible_m"] = reference["front_visible_m"] - shift
    ego["back_visible_m"] = reference["back_visible_m"] + shift
    speed = math.hypot(ego["vx"], ego["vy"])
    half_length = config.vehicle.length_m / 2 + config.validation.collision_margin_m
    required_front = (speed * config.timing.horizon_s
                      + config.carla_braking_response.stopping_distance(speed, config.vehicle) + half_length)
    if ego["front_visible_m"] < required_front or ego["back_visible_m"] < half_length:
        raise PerturbationRejected("insufficient_coverage")
    # Include all actors for the contact check, then apply the planner's cap.
    row = _sample(recording, location, frame, ego, objects, markings, fps, max_neighbors=len(objects),
                  neighbor_radius=math.inf, split_by=group_kind, reference_ego=reference)
    row["metadata"] = {**parent["metadata"], **row["metadata"], "required_front_visible_m": required_front}
    if "yaw_rate" in ego:
        row["metadata"]["state_approximations"].update(
            yaw_rate="perturbed_trajectory_curvature", steering_angle="kinematic_curvature_estimate")
    return row


def _limit_neighbors(row, max_neighbors, radius_m):
    observation, metadata = row["observation"], row["metadata"]
    neighbors = [item for item in observation["obstacles"] if math.hypot(item["x"], item["y"]) <= radius_m]
    observation["obstacles"] = neighbors[:max_neighbors]
    metadata.update(neighbors_available=len(neighbors), neighbors_retained=len(observation["obstacles"]),
                    neighbors_truncated=len(neighbors) > len(observation["obstacles"]))

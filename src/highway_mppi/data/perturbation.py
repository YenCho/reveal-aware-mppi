"""Reproducible, fixed-end ego trajectory perturbations for real training logs."""

from dataclasses import dataclass
import hashlib
import json
import math
from types import SimpleNamespace

import numpy as np

from highway_mppi.data.common import deserialize_observation
from highway_mppi.validation import RoadProfileValidator


VERSION = "fixed-end-ego-v1"
KINDS = ("lane_edge", "short_gap", "heading_error")


class PerturbationRejected(ValueError):
    """A candidate failed a recorded input or physical feasibility check."""


@dataclass(frozen=True)
class PerturbationSettings:
    seed: int = 101
    variants_per_sample: int = 1
    half_window_s: float = 1.0
    longitudinal_m: float = .8
    lateral_m: float = .45
    heading_rad: float = .04

    def __post_init__(self):
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("perturbation seed must be in [0, 2**32)")
        if type(self.variants_per_sample) is not int or self.variants_per_sample < 1:
            raise ValueError("variants_per_sample must be positive")
        if not math.isfinite(self.half_window_s) or self.half_window_s <= 0:
            raise ValueError("half_window_s must be finite and positive")
        for name in ("longitudinal_m", "lateral_m", "heading_rad"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")


def perturbation_specs(parent_id, settings):
    for index in range(settings.variants_per_sample):
        digest = hashlib.sha256(f"{VERSION}:{settings.seed}:{parent_id}:{index}".encode()).digest()
        seed = int.from_bytes(digest[:8], "big")
        rng = np.random.default_rng(seed)
        kind = KINDS[(int.from_bytes(digest[8:10], "big") + index) % len(KINDS)]
        direction = 1 if rng.random() < .5 else -1
        strength = float(rng.uniform(.5, 1.))
        yield {"kind": kind, "seed": seed, "version": VERSION, "variant_index": index,
               "half_window_s": settings.half_window_s,
               "forward_m": settings.longitudinal_m * strength if kind == "short_gap" else 0.,
               "left_m": direction * settings.lateral_m * strength if kind == "lane_edge" else 0.,
               "heading_rad": direction * settings.heading_rad * strength if kind == "heading_error" else 0.}


def perturb_trajectory(positions, velocities, dt_s, spec, vehicle, *, left_sign=1):
    """Return midpoint position, velocity, yaw rate and equivalent steering.

    The displacement and its first two derivatives vanish at both endpoints.
    Velocities are differentiated from the same displacement polynomial.
    """
    xy, velocity = np.asarray(positions, dtype=float), np.asarray(velocities, dtype=float)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 5 or len(xy) % 2 != 1
            or xy.shape != velocity.shape or not np.isfinite(xy).all()
            or not np.isfinite(velocity).all() or not math.isfinite(dt_s) or dt_s <= 0
            or left_sign not in {-1, 1}):
        raise PerturbationRejected("invalid_trajectory_window")
    middle = len(xy) // 2
    base = velocity[middle]
    speed = np.linalg.norm(base)
    if speed < max(.5, vehicle.low_speed_m_s):
        raise PerturbationRejected("low_speed_trajectory")
    forward = base / speed
    left = left_sign * np.array([-forward[1], forward[0]])
    heading = spec["heading_rad"]
    offset = spec["forward_m"] * forward + spec["left_m"] * left
    derivative = speed * ((math.cos(heading) - 1.) * forward + math.sin(heading) * left)
    times = np.arange(-middle, middle + 1) * dt_s
    half = times[-1]
    u = (times / half)[:, None]
    polynomial = (1. - u**2)**3
    first = -6. * u * (1. - u**2)**2 / half
    second = (-6. + 36. * u**2 - 30. * u**4) / half**2
    linear = offset + times[:, None] * derivative
    delta_velocity = first * linear + polynomial * derivative
    delta_acceleration = second * linear + 2. * first * derivative

    # Smooth measurement noise for acceleration and curvature checks while
    # preserving the raw midpoint velocity to reconstruct the observation.
    fit = np.polynomial.Polynomial.fit(times, velocity[:, 0], 3)
    fit_y = np.polynomial.Polynomial.fit(times, velocity[:, 1], 3)
    smooth_velocity = np.column_stack((fit(times), fit_y(times))) + delta_velocity
    acceleration = np.column_stack((fit.deriv()(times), fit_y.deriv()(times))) + delta_acceleration
    speeds = np.linalg.norm(smooth_velocity, axis=1)
    if np.any(speeds < max(.5, vehicle.low_speed_m_s)):
        raise PerturbationRejected("low_speed_trajectory")
    longitudinal = np.sum(smooth_velocity * acceleration, axis=1) / speeds
    cross = (smooth_velocity[:, 0] * acceleration[:, 1] - smooth_velocity[:, 1] * acceleration[:, 0])
    yaw_rate = left_sign * cross / speeds**2
    steering = np.arctan((vehicle.lf_m + vehicle.lr_m) * yaw_rate / speeds)
    if (np.any(longitudinal < vehicle.ax_min_m_s2) or np.any(longitudinal > vehicle.ax_max_m_s2)
            or np.any(np.linalg.norm(acceleration, axis=1) > vehicle.friction * vehicle.gravity_m_s2)
            or np.any(np.abs(steering) > vehicle.steering_max_rad)
            or np.any(np.abs(np.diff(steering)) > dt_s * vehicle.steering_rate_max_rad_s)):
        raise PerturbationRejected("vehicle_dynamics_limit")
    return xy[middle] + offset, base + derivative, float(yaw_rate[middle]), float(steering[middle])


def augmented_record(parent, rebuilt, spec, config):
    if parent.get("split") != "train" or parent.get("parent_sample_id") or parent.get("source") not in {"highd", "exid"}:
        raise PerturbationRejected("augmentation_requires_original_train_sample")
    metadata = {**parent.get("metadata", {}), **rebuilt.get("metadata", {}), "perturbation": dict(spec),
                "input_history": "unavailable_assumed_coasting"}
    observation = rebuilt["observation"]
    decoded = deserialize_observation(observation)
    # Match the CEM teacher’s local swept-road envelope at time zero.
    validator = RoadProfileValidator(SimpleNamespace(vehicle=config.vehicle), config.timing, config.validation)
    result = validator.trajectory(
        decoded.state[None], np.empty((0, 2)), decoded.road, decoded.obstacles)
    if result.road_departure:
        raise PerturbationRejected("initial_road_departure")
    if result.collision:
        raise PerturbationRejected("initial_contact")
    if not result.valid:
        raise PerturbationRejected("initial_state_invalid")
    if all(spec[key] == 0 for key in ("forward_m", "left_m", "heading_rad")):
        observation = parent["observation"]
    parent_id = parent["sample_id"]
    transform_hash = hashlib.sha256(json.dumps(spec, sort_keys=True, allow_nan=False).encode()).hexdigest()
    sample = {**parent, "observation": observation, "metadata": metadata,
              "sample_id": f"{parent_id}:{VERSION}:{transform_hash[:20]}", "parent_sample_id": parent_id,
              "root_id": parent.get("root_id", parent["scene_id"])}
    sample.pop("applied_history", None)
    return sample

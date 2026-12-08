"""Shared contracts. Arrays use SI and a right-handed CG frame; see docs/feature_guide.md#coordinates-and-types."""

from dataclasses import dataclass, field, replace
from enum import Enum
try:
    from enum import StrEnum
except ImportError:  # Python 3.10 compatibility (CARLA 0.9.16 cp310 wheel)
    class StrEnum(str, Enum):
        def __str__(self) -> str:
            return str(self.value)
from typing import Protocol

import numpy as np

STATE_NAMES = ("X", "Y", "yaw", "vx", "vy", "yaw_rate", "steering_angle")
CONTROL_NAMES = ("ax", "steering_rate")
ROUTE_END_OBSTACLE_ID = "virtual_route_end"


@dataclass(frozen=True)
class VehicleState:
    X: float
    Y: float
    yaw: float
    vx: float
    vy: float
    yaw_rate: float
    steering_angle: float

    def as_array(self) -> np.ndarray:
        return np.array([getattr(self, key) for key in STATE_NAMES], dtype=float)

    @classmethod
    def from_array(cls, array):
        return cls(*np.asarray(array, dtype=float).reshape(7).tolist())


@dataclass(frozen=True)
class Control:
    ax: float
    steering_rate: float

    def as_array(self) -> np.ndarray:
        return np.array([self.ax, self.steering_rate], dtype=float)


@dataclass(frozen=True)
class Road:
    y_min: float
    y_max: float
    lane_width: float = 3.5
    # Optional piecewise-linear drivable corridor: (x, lower_y, upper_y).
    boundaries: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self):
        if not np.isfinite([self.y_min, self.y_max, self.lane_width]).all():
            raise ValueError("road geometry must be finite")
        if self.y_min >= self.y_max or self.lane_width <= 0:
            raise ValueError("road bounds/width invalid")
        if self.boundaries:
            points = np.asarray(self.boundaries, dtype=float)
            if (
                points.ndim != 2
                or points.shape[1] != 3
                or len(points) < 2
                or not np.isfinite(points).all()
                or np.any(np.diff(points[:, 0]) <= 0)
                or np.any(points[:, 1] >= points[:, 2])
                or np.any(points[:, 1] < self.y_min)
                or np.any(points[:, 2] > self.y_max)
            ):
                raise ValueError("road boundary points must be ordered within the road envelope")

    def bounds_at(self, x):
        x = np.asarray(x)
        if not self.boundaries:
            return np.full_like(x, self.y_min, dtype=float), np.full_like(
                x, self.y_max, dtype=float
            )
        points = np.asarray(self.boundaries)
        return np.interp(x, points[:, 0], points[:, 1]), np.interp(x, points[:, 0], points[:, 2])

    @property
    def maximum_boundary_slope(self):
        if not self.boundaries:
            return 0.0
        points = np.asarray(self.boundaries)
        return float(
            np.max(np.abs(np.diff(points[:, 1:], axis=0) / np.diff(points[:, :1], axis=0)))
        )


@dataclass(frozen=True)
class Route:
    """An x-monotone reference polyline, separate from the drivable corridor."""

    points: tuple[tuple[float, float], ...]

    def __post_init__(self):
        points = np.asarray(self.points, dtype=float)
        if (
            points.ndim != 2
            or points.shape[1] != 2
            or len(points) < 2
            or not np.isfinite(points).all()
            or np.any(np.diff(points[:, 0]) <= 0)
        ):
            raise ValueError("route requires finite, strictly x-ordered points")

    def reference_at(self, x):
        points = np.asarray(self.points)
        segments = np.clip(np.searchsorted(points[:, 0], x, side="right") - 1, 0, len(points) - 2)
        slopes = np.diff(points[:, 1]) / np.diff(points[:, 0])
        return np.interp(x, points[:, 0], points[:, 1]), np.arctan(slopes[segments])


@dataclass(frozen=True)
class GoalRegion:
    x_min: float
    x_max: float
    y_min: float
    y_max: float

    def __post_init__(self):
        if (
            not np.isfinite([self.x_min, self.x_max, self.y_min, self.y_max]).all()
            or self.x_min >= self.x_max
            or self.y_min >= self.y_max
        ):
            raise ValueError("goal region must have finite, ordered bounds")

    def contains(self, state):
        return bool(self.x_min <= state[0] <= self.x_max and self.y_min <= state[1] <= self.y_max)

    def contains_footprint(self, state, vehicle):
        c, s = abs(np.cos(state[2])), abs(np.sin(state[2]))
        dx = vehicle.length_m / 2 * c + vehicle.width_m / 2 * s
        dy = vehicle.length_m / 2 * s + vehicle.width_m / 2 * c
        return bool(
            state[0] - dx >= self.x_min
            and state[0] + dx <= self.x_max
            and state[1] - dy >= self.y_min
            and state[1] + dy <= self.y_max
        )


@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    length: float
    width: float
    yaw: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    actor_id: str | None = None

    def __post_init__(self):
        if not np.isfinite(
            [self.x, self.y, self.length, self.width, self.yaw, self.vx, self.vy]
        ).all():
            raise ValueError("obstacle geometry must be finite")
        if min(self.length, self.width) <= 0:
            raise ValueError("obstacle dimensions must be positive")

    def at_offset(self, seconds):
        """Constant-velocity prediction using only this observation."""
        return replace(self, x=self.x + self.vx * seconds, y=self.y + self.vy * seconds)


@dataclass(frozen=True)
class Observation:
    state: np.ndarray
    road: Road
    obstacles: tuple[Obstacle, ...]
    sim_time_s: float
    target_speed_m_s: float
    goal_x_m: float
    route: Route | None = None
    goal_region: GoalRegion | None = None


class PlannerStatus(StrEnum):
    VALID = "VALID"
    VERIFIED_STOP = "VERIFIED_STOP"
    NO_VALID_CANDIDATE = "NO_VALID_CANDIDATE"
    DEADLINE_EXCEEDED = "DEADLINE_EXCEEDED"


@dataclass(frozen=True)
class PlannerOutput:
    command: np.ndarray
    generated_at_s: float  # host monotonic clock at emission
    observation_time_s: float  # simulation clock, separate from host clock
    predicted_states: np.ndarray
    controls: np.ndarray
    status: PlannerStatus
    compute_time_s: float
    fallback: bool
    stop_verified: bool
    diagnostics: dict = field(default_factory=dict)
    prediction_dt_s: float = 0.05


class PlannerInterface(Protocol):
    def plan(self, observation: Observation) -> PlannerOutput: ...

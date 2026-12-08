"""Strict, editable development defaults; none is a calibrated or frozen M0 value."""

from dataclasses import dataclass
from math import isclose, isfinite
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Timing:
    planner_dt_s: float
    simulator_dt_s: float
    horizon_steps: int
    episode_duration_s: float

    def __post_init__(self) -> None:
        for name in ("planner_dt_s", "simulator_dt_s", "episode_duration_s"):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if type(self.horizon_steps) is not int or self.horizon_steps <= 0:
            raise ValueError("horizon_steps must be a positive integer")
        ratio = self.planner_dt_s / self.simulator_dt_s
        if not isfinite(ratio) or ratio < 1 or not isclose(ratio, round(ratio), abs_tol=1e-9):
            raise ValueError("planner_dt_s must be an integer multiple of simulator_dt_s")
        if not isfinite(self.horizon_s) or self.horizon_s > self.episode_duration_s:
            raise ValueError("horizon must be finite and fit within the episode")

    @property
    def simulator_ticks_per_plan(self) -> int:
        return round(self.planner_dt_s / self.simulator_dt_s)

    @property
    def horizon_s(self) -> float:
        return self.planner_dt_s * self.horizon_steps


@dataclass(frozen=True)
class Runtime:
    device: str
    seed: int
    plant: str = "local"
    profile: str = "reference"
    cpu_kernel: str = "numpy"

    def __post_init__(self) -> None:
        if self.device not in ("cpu", "cuda", "auto"):
            raise ValueError("device must be cpu, cuda, or auto")
        if self.cpu_kernel not in ("numpy", "cpp", "auto"):
            raise ValueError("cpu_kernel must be numpy, cpp, or auto")
        if self.plant not in ("local", "carla"):
            raise ValueError("plant must be local or carla")
        if self.profile not in ("smoke", "reference", "benchmark"):
            raise ValueError("profile must be smoke, reference, or benchmark")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must be an integer in [0, 2**32)")


@dataclass(frozen=True)
class CarlaConnection:
    host: str
    port: int
    timeout_s: float
    expected_version: str

    def __post_init__(self) -> None:
        if not isinstance(self.host, str) or not self.host.strip():
            raise ValueError("host must be a nonempty string")
        if type(self.port) is not int or not 1 <= self.port <= 65535:
            raise ValueError("port must be an integer in [1, 65535]")
        if (
            type(self.timeout_s) not in (int, float)
            or not isfinite(self.timeout_s)
            or self.timeout_s <= 0
        ):
            raise ValueError("timeout_s must be finite and positive")
        if not isinstance(self.expected_version, str) or not self.expected_version.strip():
            raise ValueError("expected_version must be a nonempty string")


@dataclass(frozen=True)
class CarlaPhysics:
    enabled: bool = True
    max_substep_delta_time_s: float = 0.005
    max_substeps: int = 1

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError("physics enabled must be boolean")
        if (
            type(self.max_substep_delta_time_s) not in (int, float)
            or not isfinite(self.max_substep_delta_time_s)
            or self.max_substep_delta_time_s <= 0
        ):
            raise ValueError("physics substep time must be finite and positive")
        if type(self.max_substeps) is not int or self.max_substeps < 1:
            raise ValueError("physics max_substeps must be a positive integer")


def _positive(instance, names):
    for name in names:
        value = getattr(instance, name)
        if type(value) not in (int, float) or not isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")


def _finite(instance, names):
    for name in names:
        value = getattr(instance, name)
        if type(value) not in (int, float) or not isfinite(value):
            raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class Vehicle:
    mass_kg: float = 1500.0
    inertia_kgm2: float = 2400.0
    lf_m: float = 1.2
    lr_m: float = 1.5
    cornering_front_n_rad: float = 80000.0
    cornering_rear_n_rad: float = 100000.0
    length_m: float = 4.6
    width_m: float = 1.8
    friction: float = 0.9
    gravity_m_s2: float = 9.81
    ax_min_m_s2: float = -7.0
    ax_max_m_s2: float = 3.0
    steering_max_rad: float = 0.5
    steering_rate_max_rad_s: float = 0.6
    low_speed_m_s: float = 1.0
    integration_dt_s: float = 0.005

    def __post_init__(self):
        _positive(self, [name for name in self.__dataclass_fields__ if name != "ax_min_m_s2"])
        if not isfinite(self.ax_min_m_s2) or self.ax_min_m_s2 >= 0:
            raise ValueError("ax_min_m_s2 must be finite and negative")
        if self.steering_max_rad >= 1.3:
            raise ValueError("steering_max_rad must be below 1.3 rad")


@dataclass(frozen=True)
class Validation:
    collision_margin_m: float = 0.15
    road_margin_m: float = 0.05
    stop_speed_m_s: float = 0.1
    stop_yaw_rate_rad_s: float = 0.05
    braking_max_time_s: float = 10.0

    def __post_init__(self):
        _positive(self, ["stop_speed_m_s", "stop_yaw_rate_rad_s", "braking_max_time_s"])
        _finite(self, ["collision_margin_m", "road_margin_m"])
        if min(self.collision_margin_m, self.road_margin_m) < 0:
            raise ValueError("validation margins must be nonnegative")


@dataclass(frozen=True)
class Planner:
    samples: int = 512
    iterations: int = 1
    final_candidates: int = 3
    temperature: float = 15.0
    update_rate: float = 0.3
    noise_ax_m_s2: float = 2.0
    noise_steering_rate_rad_s: float = 0.12
    noise_correlation: float = 0.8
    antithetic_steering: bool = True
    deadline_s: float | None = None
    exploration_fraction: float = 0.1
    quota_profile: str = "uniform"
    mode_terminal_cost: float = 5.0
    prior_ax_m_s2: float = 2.0
    prior_steering_rate_rad_s: float = 0.12
    broad_ax_m_s2: float = 4.0
    broad_steering_rate_rad_s: float = 0.3

    def __post_init__(self):
        if type(self.antithetic_steering) is not bool:
            raise ValueError("antithetic_steering must be boolean")
        for name in ("samples", "iterations", "final_candidates"):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        _positive(self, ["temperature", "noise_ax_m_s2", "noise_steering_rate_rad_s"])
        _finite(self, ["noise_correlation"])
        if not 0 <= self.noise_correlation < 1:
            raise ValueError("noise_correlation must be in [0, 1)")
        if type(self.update_rate) not in (int, float) or not 0 < self.update_rate <= 1:
            raise ValueError("update_rate must be in (0, 1]")
        if self.deadline_s is not None:
            _positive(self, ["deadline_s"])
        if not 0 < self.exploration_fraction < 1:
            raise ValueError("exploration_fraction must lie strictly between zero and one")
        if self.quota_profile not in ("uniform", "lateral_focus"):
            raise ValueError("unknown mode quota_profile")
        _positive(
            self,
            [
                "mode_terminal_cost",
                "prior_ax_m_s2",
                "prior_steering_rate_rad_s",
                "broad_ax_m_s2",
                "broad_steering_rate_rad_s",
            ],
        )


@dataclass(frozen=True)
class Costs:
    progress: float = 1.0
    speed: float = 10.0
    lateral: float = 1.0
    heading: float = 40.0
    road: float = 30.0
    obstacle: float = 45.0
    ax: float = 0.08
    steering_rate: float = 0.5
    control_change: float = 0.1
    terminal_speed: float = 10.0
    road_clearance_m: float = 1.0
    obstacle_longitudinal_padding_m: float = 3.0
    obstacle_lateral_padding_m: float = 0.4
    # Separate v5 development ablation; zero preserves the v1 objective.
    goal_footprint_lateral: float = 0.0
    goal_footprint_approach_m: float = 30.0

    def __post_init__(self):
        _finite(self, self.__dataclass_fields__)
        if any(getattr(self, name) < 0 for name in self.__dataclass_fields__):
            raise ValueError("cost weights must be nonnegative")


@dataclass(frozen=True)
class ScenarioDefaults:
    lane_width_m: float = 3.5
    initial_speed_m_s: float = 12.0
    target_speed_m_s: float = 12.0
    goal_x_m: float = 70.0
    obstacle_x_m: float = 32.0
    obstacle_y_m: float = 0.0
    obstacle_length_m: float = 4.0
    obstacle_width_m: float = 1.8
    hazard_time_s: float = 1.0
    blocked_width_m: float = 12.0
    near_stop_speed_m_s: float = 0.05

    def __post_init__(self):
        _positive(
            self,
            [
                "lane_width_m",
                "target_speed_m_s",
                "goal_x_m",
                "obstacle_x_m",
                "obstacle_length_m",
                "obstacle_width_m",
                "blocked_width_m",
            ],
        )
        _finite(self, ["obstacle_y_m", "initial_speed_m_s", "hazard_time_s", "near_stop_speed_m_s"])
        if min(self.initial_speed_m_s, self.hazard_time_s, self.near_stop_speed_m_s) < 0:
            raise ValueError("scenario speed/time must be nonnegative")


@dataclass(frozen=True)
class CarlaMapping:
    blueprint: str = "vehicle.tesla.model3"
    throttle_ax_full_m_s2: float = 3.0
    brake_ax_full_m_s2: float = 7.0
    max_steer_rad: float = 0.5
    actor_origin_to_cg_forward_m: float = 0.0
    actor_origin_to_cg_left_m: float = 0.0

    def __post_init__(self):
        _positive(self, ["throttle_ax_full_m_s2", "brake_ax_full_m_s2", "max_steer_rad"])
        _finite(self, ["actor_origin_to_cg_forward_m", "actor_origin_to_cg_left_m"])
        if not isinstance(self.blueprint, str) or not self.blueprint:
            raise ValueError("blueprint must be a nonempty string")


@dataclass(frozen=True)
class CarlaBrakingResponse:
    """Development stress case for transitions into longitudinal braking."""

    delay_s: float = 0.15
    deceleration_m_s2: float = 5.0

    def __post_init__(self):
        _finite(self, ["delay_s"])
        _positive(self, ["deceleration_m_s2"])
        if self.delay_s < 0:
            raise ValueError("braking response delay_s must be nonnegative")

    def stopping_distance(self, speed_m_s, vehicle):
        """Straight-line lookahead, allowing positive acceleration through the delay."""
        acceleration = vehicle.ax_max_m_s2
        brake = min(self.deceleration_m_s2, -vehicle.ax_min_m_s2)
        speed_after_delay = speed_m_s + acceleration * self.delay_s
        return ((speed_m_s + speed_after_delay) * self.delay_s / 2
                + speed_after_delay**2 / (2 * brake))


@dataclass(frozen=True)
class DevelopmentConfig:
    timing: Timing
    runtime: Runtime
    carla: CarlaConnection
    vehicle: Vehicle = Vehicle()
    validation: Validation = Validation()
    planner: Planner = Planner()
    costs: Costs = Costs()
    scenario: ScenarioDefaults = ScenarioDefaults()
    carla_mapping: CarlaMapping = CarlaMapping()
    carla_physics: CarlaPhysics = CarlaPhysics()
    carla_braking_response: CarlaBrakingResponse = CarlaBrakingResponse()

    def __post_init__(self):
        if self.vehicle.integration_dt_s > self.timing.simulator_dt_s:
            raise ValueError("integration_dt_s must not exceed simulator_dt_s")
        ratio = self.timing.simulator_dt_s / self.vehicle.integration_dt_s
        if not isclose(ratio, round(ratio), rel_tol=0, abs_tol=1e-9):
            raise ValueError("simulator_dt_s must be an integer multiple of integration_dt_s")
        if self.carla_physics.enabled and self.timing.simulator_dt_s > (
            self.carla_physics.max_substep_delta_time_s * self.carla_physics.max_substeps + 1e-12
        ):
            raise ValueError("CARLA world tick exceeds physics substep capacity")


def load_config(path: str | Path) -> DevelopmentConfig:
    try:
        with Path(path).open(encoding="utf-8") as stream:
            data = yaml.safe_load(stream)
    except yaml.YAMLError as exc:
        raise ValueError(f"invalid YAML: {exc}") from exc
    required = {"schema_version", "stage", "timing", "runtime", "carla"}
    optional = {
        "vehicle",
        "validation",
        "planner",
        "costs",
        "scenario",
        "carla_mapping",
        "carla_physics",
        "carla_braking_response",
    }
    if not isinstance(data, dict) or not required <= set(data) or set(data) - required - optional:
        raise ValueError(f"config requires {sorted(required)}; optional: {sorted(optional)}")
    if type(data["schema_version"]) is not int or data["schema_version"] != 1:
        raise ValueError("unsupported schema_version")
    if data["stage"] != "development":
        raise ValueError("only development configs are supported; M0 is not frozen")
    classes = {
        "timing": Timing,
        "runtime": Runtime,
        "carla": CarlaConnection,
        "vehicle": Vehicle,
        "validation": Validation,
        "planner": Planner,
        "costs": Costs,
        "scenario": ScenarioDefaults,
        "carla_mapping": CarlaMapping,
        "carla_physics": CarlaPhysics,
        "carla_braking_response": CarlaBrakingResponse,
    }
    try:
        return DevelopmentConfig(
            **{key: cls(**data[key]) for key, cls in classes.items() if key in data}
        )
    except TypeError as exc:
        raise ValueError(f"invalid configuration keys or types: {exc}") from exc

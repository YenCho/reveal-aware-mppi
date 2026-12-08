"""Uncalibrated physical-input CARLA adapter for a dedicated, idle server.

This module does not infer a three-lane road from a CARLA map. A caller must supply
and validate road/obstacle geometry separately before connecting the B0 planner.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from highway_mppi.carla_check import CarlaCheckError, fixed_step_settings
from highway_mppi.config import CarlaMapping, DevelopmentConfig, Vehicle


class NonPlanarPoseError(CarlaCheckError):
    """The actor pose is outside the planar model's pitch and roll envelope."""


def _angle(value: float) -> float:
    return (value + math.pi) % (2 * math.pi) - math.pi


@dataclass(frozen=True)
class RoadFrame:
    """CARLA world origin in metres and road heading in CARLA degrees."""

    x_m: float = 0.0
    y_m: float = 0.0
    yaw_deg: float = 0.0

    def position(self, carla_x: float, carla_y: float) -> tuple[float, float]:
        theta = math.radians(self.yaw_deg)
        c, s = math.cos(theta), math.sin(theta)
        dx, dy = carla_x - self.x_m, carla_y - self.y_m
        return c * dx + s * dy, s * dx - c * dy


def state_from_carla(
    transform: Any,
    velocity: Any,
    angular_velocity: Any,
    steering_angle_rad: float,
    frame: RoadFrame,
    mapping: CarlaMapping,
    *,
    max_tilt_deg: float = 2.0,
) -> np.ndarray:
    """Convert a planar rigid-body sample to CG-referenced right-handed state.

    ``get_velocity`` is treated as the rigid-body COM velocity. The configurable
    origin-to-CG position offset is not inferred from the bounding-box centre or
    COMNudge. This convention still needs validation for the selected blueprint.
    """
    if abs(transform.rotation.pitch) > max_tilt_deg or abs(transform.rotation.roll) > max_tilt_deg:
        raise NonPlanarPoseError(f"Planar adapter requires pitch and roll within {max_tilt_deg:g} degrees")
    theta = math.radians(transform.rotation.yaw)
    c, s = math.cos(theta), math.sin(theta)
    forward = mapping.actor_origin_to_cg_forward_m
    left = mapping.actor_origin_to_cg_left_m
    x, y = frame.position(
        transform.location.x + c * forward + s * left,
        transform.location.y + s * forward - c * left,
    )
    state = np.array(
        [
            x,
            y,
            _angle(math.radians(frame.yaw_deg) - theta),
            c * velocity.x + s * velocity.y,
            s * velocity.x - c * velocity.y,
            -math.radians(angular_velocity.z),
            steering_angle_rad,
        ],
        dtype=np.float64,
    )
    if not np.isfinite(state).all():
        raise CarlaCheckError("CARLA returned a non-finite state")
    return state


@dataclass(frozen=True)
class AppliedCarlaControl:
    """Applied API fractions, not measured force or measured acceleration."""

    requested: tuple[float, float]
    bounded: tuple[float, float]
    steering_target_rad: float
    throttle: float
    brake: float
    steer: float


class InputMapper:
    """Linear development mapping; no system identification has been performed."""

    def __init__(self, vehicle: Vehicle, mapping: CarlaMapping):
        self.vehicle = vehicle
        self.mapping = mapping
        self.steering_target_rad = 0.0

    def map(self, command: np.ndarray, dt: float) -> AppliedCarlaControl:
        command = np.asarray(command, dtype=float)
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError("command must contain two finite values")
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        p, m = self.vehicle, self.mapping
        ax = float(np.clip(command[0], p.ax_min_m_s2, p.ax_max_m_s2))
        rate = float(np.clip(command[1], -p.steering_rate_max_rad_s, p.steering_rate_max_rad_s))
        previous = self.steering_target_rad
        self.steering_target_rad = float(
            np.clip(previous + rate * dt, -p.steering_max_rad, p.steering_max_rad)
        )
        rate = (self.steering_target_rad - previous) / dt
        return AppliedCarlaControl(
            requested=tuple(float(x) for x in command),
            bounded=(ax, rate),
            steering_target_rad=self.steering_target_rad,
            throttle=float(np.clip(ax / m.throttle_ax_full_m_s2, 0, 1)),
            brake=float(np.clip(-ax / m.brake_ax_full_m_s2, 0, 1)),
            steer=float(np.clip(-self.steering_target_rad / m.max_steer_rad, -1, 1)),
        )


class CarlaAdapter:
    """Own one vehicle and the world clock in a context manager.

    Spawn only sets the initial pose. Every driving step calls apply_control and
    world.tick; it never teleports the ego or imposes a velocity. Unknown road
    geometry is intentionally not supplied to the planner by this adapter.
    """

    def __init__(
        self,
        config: DevelopmentConfig,
        *,
        spawn_transform: Any = None,
        frame: RoadFrame | None = None,
        carla_module: Any = None,
    ):
        self.config = config
        self.spawn_transform = spawn_transform
        self.frame = frame
        self.carla = carla_module
        self.mapper = InputMapper(config.vehicle, config.carla_mapping)
        self.world = None
        self.ego = None
        self.original_settings = None
        self._settings_may_have_changed = False
        self.metadata: dict[str, Any] = {
            "kind": "carla_adapter",
            "mapping_calibrated": False,
            "mapping": asdict(config.carla_mapping),
            "simulator_dt_s": config.timing.simulator_dt_s,
            "world_ticks_per_plan": config.timing.simulator_ticks_per_plan,
            "steering_observation": "mean_front_physics_wheel_angle",
            "velocity_reference_assumption": "CARLA rigid-body COM velocity",
            "cg_offset_calibrated": False,
        }

    def __enter__(self) -> CarlaAdapter:
        if self.carla is None:
            import carla

            self.carla = carla
        connection = self.config.carla
        self.client = self.carla.Client(connection.host, connection.port)
        self.client.set_timeout(connection.timeout_s)
        client_version = self.client.get_client_version()
        server_version = self.client.get_server_version()
        if client_version != server_version or server_version != connection.expected_version:
            raise CarlaCheckError(
                f"CARLA version mismatch: client={client_version}, server={server_version}, "
                f"expected={connection.expected_version}"
            )
        self.world = self.client.get_world()
        self.original_settings = self.world.get_settings()
        if self.original_settings.synchronous_mode:
            raise CarlaCheckError(
                "Dedicated idle asynchronous server required; already synchronous"
            )
        try:
            self._settings_may_have_changed = True
            self.world.apply_settings(
                fixed_step_settings(
                    self.world.get_settings(), self.config.timing, self.config.carla_physics
                )
            )
            transform = self.spawn_transform
            if transform is None:
                spawns = self.world.get_map().get_spawn_points()
                if not spawns:
                    raise CarlaCheckError(
                        "Map has no spawn points; pass spawn_transform explicitly"
                    )
                transform = spawns[0]
            if self.frame is None:
                self.frame = RoadFrame(
                    transform.location.x, transform.location.y, transform.rotation.yaw
                )
            blueprint = self.world.get_blueprint_library().find(self.config.carla_mapping.blueprint)
            if blueprint.has_attribute("role_name"):
                blueprint.set_attribute("role_name", "highway_mppi_ego")
            self.ego = self.world.try_spawn_actor(blueprint, transform)
            if self.ego is None:
                raise CarlaCheckError("Ego spawn blocked; no vehicle was created")
            self.ego.set_simulate_physics(True)
            physics = self.ego.get_physics_control()
            self.metadata.update(
                map=self.world.get_map().name,
                client_version=client_version,
                server_version=server_version,
                actor_id=self.ego.id,
                frame=asdict(self.frame),
                carla_mass_kg=physics.mass,
                # Informational only: this is COMNudge, not a calibrated CG position.
                carla_center_of_mass_reported=[
                    physics.center_of_mass.x,
                    physics.center_of_mass.y,
                    physics.center_of_mass.z,
                ],
                bounding_box_extent_m=[
                    self.ego.bounding_box.extent.x,
                    self.ego.bounding_box.extent.y,
                    self.ego.bounding_box.extent.z,
                ],
            )
            self.mapper.steering_target_rad = self.observe()[6]
            return self
        except BaseException as exc:
            try:
                self.close()
            except Exception as cleanup_error:
                exc.add_note(f"Adapter cleanup also failed: {cleanup_error}")
            raise

    def observe(self) -> np.ndarray:
        if self.ego is None:
            raise CarlaCheckError("Adapter has no active ego vehicle")
        wheels = self.carla.VehicleWheelLocation
        delta = -math.radians(
            0.5
            * (
                self.ego.get_wheel_steer_angle(wheels.FL_Wheel)
                + self.ego.get_wheel_steer_angle(wheels.FR_Wheel)
            )
        )
        return state_from_carla(
            self.ego.get_transform(),
            self.ego.get_velocity(),
            self.ego.get_angular_velocity(),
            delta,
            self.frame,
            self.config.carla_mapping,
        )

    def step(self, command: np.ndarray) -> AppliedCarlaControl:
        """Apply bounded physical fractions and advance exactly one world tick."""
        if self.ego is None:
            raise CarlaCheckError("Adapter has no active ego vehicle")
        dt = self.config.timing.simulator_dt_s
        applied = self.mapper.map(command, dt)
        self.ego.apply_control(
            self.carla.VehicleControl(
                throttle=applied.throttle,
                brake=applied.brake,
                steer=applied.steer,
                reverse=False,
                hand_brake=False,
                manual_gear_shift=False,
            )
        )
        previous = self.world.get_snapshot()
        tick_frame = self.world.tick(self.config.carla.timeout_s)
        current = self.world.get_snapshot()
        if current.frame != tick_frame or tick_frame != previous.frame + 1:
            raise CarlaCheckError("Unexpected CARLA frame sequence; possible competing tick client")
        elapsed = current.timestamp.elapsed_seconds - previous.timestamp.elapsed_seconds
        if not math.isclose(elapsed, dt, rel_tol=0, abs_tol=1e-6) or not math.isclose(
            current.timestamp.delta_seconds, dt, rel_tol=0, abs_tol=1e-6
        ):
            raise CarlaCheckError("CARLA world tick differs from configured simulator_dt_s")
        return applied

    def advance(self, command: np.ndarray) -> list[AppliedCarlaControl]:
        """Hold the model input for one planner interval (10 default world ticks)."""
        return [self.step(command) for _ in range(self.config.timing.simulator_ticks_per_plan)]

    def close(self) -> None:
        errors = []
        if self.ego is not None:
            try:
                if self.ego.destroy() is False:
                    raise CarlaCheckError("Ego actor destroy returned False")
            except Exception as exc:
                errors.append(f"ego cleanup: {exc}")
            finally:
                self.ego = None
        if self._settings_may_have_changed:
            try:
                self.world.apply_settings(self.original_settings)
            except Exception as exc:
                errors.append(f"world settings restore: {exc}")
            finally:
                self._settings_may_have_changed = False
        if errors:
            raise CarlaCheckError("; ".join(errors))

    def __exit__(self, exc_type: Any, exc: BaseException | None, traceback: Any) -> bool:
        try:
            self.close()
        except Exception as cleanup_error:
            if exc is None:
                raise
            exc.add_note(f"Adapter cleanup also failed: {cleanup_error}")
        return False

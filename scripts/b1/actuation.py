"""Track B1 physical inputs with CARLA vehicle controls and measured feedback.

The speed reference integrates the planner's acceleration, never the episode
cruise target. This layer compensates drivetrain drag/lag; it does not choose
an avoidance action or relax the planner's geometry and stopping checks.
"""

from __future__ import annotations

from dataclasses import replace
import math

import numpy as np

from highway_mppi.carla_adapter import AppliedCarlaControl, InputMapper


class CarlaInputTracker:
    """Bounded feedforward and PI tracking of a requested acceleration profile.

    The actuator gains are development defaults, not an identified CARLA
    dynamics model. Measured-speed feedback compensates their steady error.
    Negative acceleration always inhibits throttle; maximum braking remains
    a full-brake command even when a previous speed reference was higher.
    """

    def __init__(
        self, vehicle, mapping, *, throttle_acceleration_m_s2=6.0,
        brake_acceleration_m_s2=8.0, speed_kp=0.45, speed_ki=0.12,
        max_tracking_gap_m_s=1.5, steering_curve=(),
    ):
        for name, value in (
            ("throttle_acceleration_m_s2", throttle_acceleration_m_s2),
            ("brake_acceleration_m_s2", brake_acceleration_m_s2),
            ("speed_kp", speed_kp), ("speed_ki", speed_ki),
            ("max_tracking_gap_m_s", max_tracking_gap_m_s),
        ):
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
        self.vehicle, self.mapping = vehicle, mapping
        self._steering = InputMapper(vehicle, mapping)
        self.throttle_acceleration_m_s2 = float(throttle_acceleration_m_s2)
        self.brake_acceleration_m_s2 = float(brake_acceleration_m_s2)
        self.speed_kp, self.speed_ki = float(speed_kp), float(speed_ki)
        self.max_tracking_gap_m_s = float(max_tracking_gap_m_s)
        self._steering_curve = tuple(sorted((float(speed), float(scale))
                                           for speed, scale in steering_curve))
        if any(not math.isfinite(speed) or not math.isfinite(scale) or speed < 0 or scale <= 0
               for speed, scale in self._steering_curve):
            raise ValueError("steering_curve requires finite nonnegative speeds and positive scales")
        if any(after[0] <= before[0] for before, after in
               zip(self._steering_curve, self._steering_curve[1:])):
            raise ValueError("steering_curve speeds must be distinct")
        self._speed = 0.0
        self._acceleration = 0.0
        self._filtered_acceleration = 0.0
        self._reference = None
        self._integral = 0.0
        self._time = None
        self._steering_scale = 1.0
        self._last = {}

    @property
    def steering_target_rad(self):
        return self._steering.steering_target_rad

    @steering_target_rad.setter
    def steering_target_rad(self, value):
        if not math.isfinite(value):
            raise ValueError("steering target must be finite")
        self._steering.steering_target_rad = float(value)

    def observe(
        self, speed_m_s, acceleration_m_s2, steering_angle_rad, sim_time_s,
        steering_scale=None,
    ):
        """Update measured state without consuming a planner control interval."""
        values = (speed_m_s, acceleration_m_s2, steering_angle_rad, sim_time_s)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("actuator observations must be finite")
        if self._time is not None and sim_time_s < self._time - 1e-8:
            raise ValueError("actuator observation time moved backwards")
        if steering_scale is not None:
            if not math.isfinite(steering_scale) or steering_scale <= 0:
                raise ValueError("steering_scale must be finite and positive")
            self._steering_scale = float(steering_scale)
        elif self._steering_curve:
            self._steering_scale = float(np.interp(
                max(0.0, float(speed_m_s)) * 3.6,
                [point[0] for point in self._steering_curve],
                [point[1] for point in self._steering_curve],
            ))
        if self._time is None:
            self._reference = max(0.0, float(speed_m_s))
            self._filtered_acceleration = float(acceleration_m_s2)
        elif sim_time_s > self._time + 1e-8:
            dt = sim_time_s - self._time
            alpha = dt / (0.2 + dt)
            self._filtered_acceleration += alpha * (
                acceleration_m_s2 - self._filtered_acceleration
            )
        self._speed = max(0.0, float(speed_m_s))
        self._acceleration = float(acceleration_m_s2)
        self._time = float(sim_time_s)
        self.steering_target_rad = steering_angle_rad

    def checkpoint(self):
        """Save mutable command state before an output may be discarded."""
        return {
            "steering_target_rad": self.steering_target_rad,
            "reference": self._reference,
            "integral": self._integral,
            "last": dict(self._last),
        }

    def restore(self, state):
        self.steering_target_rad = state["steering_target_rad"]
        self._reference = state["reference"]
        self._integral = state["integral"]
        self._last = dict(state["last"])

    def map(self, command, dt):
        """Prepare fractions for one held input; no vehicle/world access occurs."""
        if self._reference is None:
            raise RuntimeError("Observe the vehicle before mapping a B1 input")
        applied = self._steering.map(command, dt)
        ax = applied.bounded[0]
        # Keep the reference close to actual motion after a gear shift or
        # prolonged saturation. It cannot accumulate an unbounded speed demand.
        gap = self.max_tracking_gap_m_s
        reference = float(np.clip(self._reference, max(0.0, self._speed - gap),
                                  self._speed + gap))
        maximum_brake = ax <= self.vehicle.ax_min_m_s2 + 1e-9
        if ax < 0:
            reference = min(reference, self._speed)
        reference = max(0.0, reference + ax * dt)
        self._reference = reference
        error = reference - self._speed
        resistance = 0.6 + 0.008 * self._speed**2
        feedforward = (ax + resistance) / self.throttle_acceleration_m_s2
        feedback = 0.0
        if maximum_brake or (ax < 0 and self._speed < 0.1):
            throttle, brake = 0.0, 1.0
            self._reference = self._speed if maximum_brake and self._speed >= 0.1 else 0.0
            self._integral = 0.0
        elif ax < 0:
            # Natural engine drag supplies part of a mild deceleration. Never
            # use a positive speed error to override a braking decision.
            self._integral = 0.0
            throttle = 0.0
            brake = float(np.clip((-ax - resistance) / self.brake_acceleration_m_s2
                                  + self.speed_kp * max(0.0, -error), 0.0, 1.0))
        elif self._speed < 0.05 and ax <= 1e-9:
            # An explicit zero input at rest does not request a restart.
            throttle, brake = 0.0, 1.0
            self._reference, self._integral = 0.0, 0.0
        else:
            trial = float(np.clip(self._integral + error * dt, -2.0, 2.0))
            demand = feedforward + self.speed_kp * error + self.speed_ki * trial
            # Integrate only while unsaturated or driving back toward the
            # usable range. This prevents windup through engine/gear delays.
            if (0 < demand < 1 or (demand >= 1 and error < 0)
                    or (demand <= 0 and error > 0)):
                self._integral = trial
            feedback = self.speed_kp * error + self.speed_ki * self._integral
            throttle = float(np.clip(feedforward + feedback, 0.0, 1.0))
            brake = 0.0
        steer = float(np.clip(applied.steer / self._steering_scale, -1.0, 1.0))
        self._last = {
            "requested_ax_m_s2": ax,
            "reference_speed_m_s": self._reference,
            "tracking_error_m_s": self._reference - self._speed,
            "feedforward_throttle": feedforward,
            "feedback_throttle": feedback,
            "throttle": throttle, "brake": brake,
        }
        return replace(applied, throttle=throttle, brake=brake, steer=steer)

    @property
    def metadata(self):
        return {
            "kind": "planner_acceleration_feedback",
            "mapping_calibrated": False,
            "speed_m_s": self._speed,
            "acceleration_m_s2": self._acceleration,
            "filtered_acceleration_m_s2": self._filtered_acceleration,
            "reference_speed_m_s": self._reference,
            "steering_scale": self._steering_scale,
            "throttle_acceleration_m_s2": self.throttle_acceleration_m_s2,
            "brake_acceleration_m_s2": self.brake_acceleration_m_s2,
            "speed_kp": self.speed_kp, "speed_ki": self.speed_ki,
            "max_tracking_gap_m_s": self.max_tracking_gap_m_s,
            "steering_curve": [list(point) for point in self._steering_curve],
            **self._last,
        }

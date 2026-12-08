"""Held CARLA capture commands for snapshot cost and brake-delay validation."""

from collections import deque
from math import ceil


class CaptureInputs:
    """Record successful synchronous ticks in the scripted brake/coast capture."""

    def __init__(self, env, carla, config, dt):
        self.env = env
        self.carla = carla
        self.dt = dt
        self.full_brake_ax = max(config.vehicle.ax_min_m_s2, -config.carla_mapping.brake_ax_full_m_s2)
        self.brakes = deque(maxlen=max(1, ceil(config.carla_braking_response.delay_s / dt)))

    def step(self, *, brake=0.0):
        self.env.step(self.carla.VehicleControl(brake=brake))
        self.brakes.append(brake)

    def snapshot(self):
        return [{"start_offset_s": (index - len(self.brakes)) * self.dt, "duration_s": self.dt,
                 "control": [self.full_brake_ax * brake, 0.0], "carla_brake": brake}
                for index, brake in enumerate(self.brakes)]

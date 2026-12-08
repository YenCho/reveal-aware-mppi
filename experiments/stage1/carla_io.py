"""CARLA connection helpers shared by Stage 1 scripts (and later the Stage 2 harness).

- Synchronous mode, one tick = 50 ms (one planner cycle in the design doc).
  Physics is sub-stepped at 10 ms inside each tick.
- Town12/Town13 are large maps: tiles stream around the actor whose
  role_name is "hero". A spawned vehicle is kept frozen (physics off) for a
  few ticks so the road under it is loaded before it can fall.
- Everything spawned through Session is destroyed and the world settings
  are restored on exit, also on error.
"""
from __future__ import annotations

import math
import time

import carla

DT = 0.05                 # [s] fixed_delta_seconds = one control cycle
SUBSTEP_DT = 0.01         # [s] physics sub-step
EGO_BLUEPRINT = "vehicle.lincoln.mkz_2020"
EXPECTED_VERSION = "0.9.16"


class Session:
    def __init__(self, town: str, host: str = "localhost", port: int = 2000,
                 timeout: float = 600.0, render: bool = True):
        self.town, self.host, self.port = town, host, port
        self.timeout, self.render = timeout, render
        self.actors: list[carla.Actor] = []
        self._orig = None

    def __enter__(self) -> "Session":
        self.client = carla.Client(self.host, self.port)
        self.client.set_timeout(self.timeout)
        self.server_version = self.client.get_server_version()
        self.client_version = self.client.get_client_version()
        world = self.client.get_world()
        if world.get_map().name.split("/")[-1] != self.town:
            world = self.client.load_world(self.town)
        self.world = world
        self.map = world.get_map()
        self._orig = world.get_settings()
        s = world.get_settings()
        s.synchronous_mode = True
        s.fixed_delta_seconds = DT
        s.no_rendering_mode = not self.render
        s.substepping = True
        s.max_substep_delta_time = SUBSTEP_DT
        s.max_substeps = int(round(DT / SUBSTEP_DT))
        world.apply_settings(s)
        world.tick()
        return self

    def __exit__(self, *exc):
        try:
            if self.actors:
                self.client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in self.actors
                                              if a.is_alive])
                self.actors.clear()
        finally:
            if self._orig is not None:
                self._orig.synchronous_mode = False
                self._orig.fixed_delta_seconds = None
                self.world.apply_settings(self._orig)
        return False

    def tick(self) -> int:
        return self.world.tick()

    def settings_dict(self) -> dict:
        s = self.world.get_settings()
        return {k: getattr(s, k) for k in ("synchronous_mode", "fixed_delta_seconds", "no_rendering_mode",
                                           "substepping", "max_substep_delta_time", "max_substeps",
                                           "tile_stream_distance", "actor_active_distance")}

    def spawn_ego(self, tf: carla.Transform, settle_ticks: int = 60) -> carla.Vehicle:
        bp = self.world.get_blueprint_library().find(EGO_BLUEPRINT)
        bp.set_attribute("role_name", "hero")
        tf = carla.Transform(tf.location + carla.Location(z=0.5), tf.rotation)
        veh = self.world.try_spawn_actor(bp, tf)
        if veh is None:
            raise RuntimeError(f"could not spawn {EGO_BLUEPRINT} at {tf}")
        self.actors.append(veh)
        veh.set_simulate_physics(False)
        spec = self.world.get_spectator()
        for _ in range(settle_ticks):           # let large-map tiles stream in
            spec.set_transform(carla.Transform(tf.location + carla.Location(z=40), carla.Rotation(pitch=-90)))
            self.tick()
        veh.set_simulate_physics(True)
        for _ in range(20):
            self.tick()
        return veh

    def attach_collision(self, veh: carla.Vehicle, events: list) -> carla.Actor:
        bp = self.world.get_blueprint_library().find("sensor.other.collision")
        s = self.world.spawn_actor(bp, carla.Transform(), attach_to=veh)
        self.actors.append(s)
        s.listen(lambda e: events.append((e.frame, e.other_actor.type_id)))
        return s


def wait_for_server(host: str, port: int, limit_s: float = 300.0) -> str:
    t0 = time.time()
    while True:
        try:
            c = carla.Client(host, port)
            c.set_timeout(5.0)
            return c.get_server_version()
        except RuntimeError:
            if time.time() - t0 > limit_s:
                raise
            time.sleep(5.0)


def physics_dict(veh: carla.Vehicle) -> dict:
    pc = veh.get_physics_control()
    wheels = [{"max_steer_angle_deg": w.max_steer_angle, "radius_cm": w.radius,
               "max_brake_torque": w.max_brake_torque, "tire_friction": w.tire_friction,
               "position_cm": [w.position.x, w.position.y, w.position.z]} for w in pc.wheels]
    front = [(w.position.x, w.position.y) for w in pc.wheels[:2]]
    rear = [(w.position.x, w.position.y) for w in pc.wheels[2:]]
    fx, fy = sum(p[0] for p in front) / 2, sum(p[1] for p in front) / 2
    rx, ry = sum(p[0] for p in rear) / 2, sum(p[1] for p in rear) / 2
    bb = veh.bounding_box
    return {
        "blueprint": veh.type_id, "mass_kg": pc.mass, "drag_coefficient": pc.drag_coefficient,
        "max_rpm": pc.max_rpm, "final_ratio": pc.final_ratio,
        "use_gear_autobox": pc.use_gear_autobox,
        "gears": [{"ratio": g.ratio, "up": g.up_ratio, "down": g.down_ratio} for g in pc.forward_gears],
        "torque_curve": [[p.x, p.y] for p in pc.torque_curve],
        "steering_curve": [[p.x, p.y] for p in pc.steering_curve],
        "wheels": wheels,
        "wheelbase_m": math.hypot(fx - rx, fy - ry) / 100.0,
        "bbox_extent_m": [bb.extent.x, bb.extent.y, bb.extent.z],
    }


def fwd_speed(veh: carla.Vehicle) -> float:
    v = veh.get_velocity()
    f = veh.get_transform().get_forward_vector()
    return v.x * f.x + v.y * f.y + v.z * f.z


def pure_pursuit_steer(sess: Session, veh: carla.Vehicle, wheelbase: float, max_steer_deg: float,
                       lookahead_min: float = 15.0) -> float:
    """Lane keeping used only to hold the lane between test steps (not under test)."""
    tf = veh.get_transform()
    v = max(fwd_speed(veh), 1.0)
    wp = sess.map.get_waypoint(tf.location, project_to_road=True, lane_type=carla.LaneType.Driving)
    ld = max(lookahead_min, 1.5 * v)
    nxt = wp.next(ld)
    if not nxt:
        return 0.0
    tgt = nxt[0].transform.location
    d = tgt - tf.location
    r = tf.get_right_vector()
    f = tf.get_forward_vector()
    y = d.x * r.x + d.y * r.y          # + = target is to the right
    x = d.x * f.x + d.y * f.y
    dist2 = max(x * x + y * y, 1.0)
    kappa = 2.0 * y / dist2
    delta = math.atan(kappa * wheelbase)
    return max(-1.0, min(1.0, math.degrees(delta) / max_steer_deg))

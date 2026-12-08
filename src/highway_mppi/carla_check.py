"""Inspect CARLA, or check fixed-step ticks on a dedicated, idle server.

The default operation only reads server state. ``--ticks`` temporarily owns the
simulation clock; use it only with a dedicated server and no other clients.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from highway_mppi.config import CarlaPhysics, DevelopmentConfig, Timing, load_config

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs/development.yaml"


def fixed_step_settings(settings: Any, timing: Timing, physics: CarlaPhysics | None = None) -> Any:
    """World tick and CARLA physics substep settings have separate configured meanings."""
    physics = physics or CarlaPhysics()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = timing.simulator_dt_s
    settings.substepping = physics.enabled
    settings.max_substep_delta_time = physics.max_substep_delta_time_s
    settings.max_substeps = physics.max_substeps
    return settings


class CarlaCheckError(RuntimeError):
    """A server check failed without establishing a usable environment."""


def _settings_summary(settings: Any) -> dict[str, Any]:
    return {
        name: getattr(settings, name)
        for name in (
            "synchronous_mode",
            "fixed_delta_seconds",
            "substepping",
            "max_substep_delta_time",
            "max_substeps",
            "no_rendering_mode",
        )
    }


def check_connection(
    *,
    host: str | None = None,
    port: int | None = None,
    timeout: float | None = None,
    expected_version: str | None = None,
    ticks: int = 0,
    carla_module: Any = None,
    config: DevelopmentConfig | None = None,
) -> dict[str, Any]:
    """Check versions before any mutation; restore settings after tick mode.

    ``carla_module`` is an injection point for tests. No actors or maps are
    created, and the Traffic Manager is never modified.
    """
    config = config or load_config(DEFAULT_CONFIG_PATH)
    host = config.carla.host if host is None else host
    port = config.carla.port if port is None else port
    timeout = config.carla.timeout_s if timeout is None else timeout
    expected_version = (
        config.carla.expected_version if expected_version is None else expected_version
    )
    simulation_dt = config.timing.simulator_dt_s
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number of seconds")
    if not 1 <= port <= 65535:
        raise ValueError("port must be between 1 and 65535")
    if isinstance(ticks, bool) or not isinstance(ticks, int) or ticks < 0:
        raise ValueError("ticks must be a nonnegative integer")
    if carla_module is None:
        try:
            import carla as carla_module
        except ImportError as exc:
            raise CarlaCheckError(
                "CARLA Python client is unavailable. Install the project's CARLA "
                "client extra in this environment before connecting to a server."
            ) from exc

    client = carla_module.Client(host, port)
    client.set_timeout(timeout)
    client_version = client.get_client_version()
    server_version = client.get_server_version()
    if client_version != server_version or client_version != expected_version:
        raise CarlaCheckError(
            f"CARLA version mismatch: client={client_version!r}, "
            f"server={server_version!r}, expected={expected_version!r}. "
            "Install matching client/server versions; server settings were not changed."
        )

    world = client.get_world()
    original_settings = world.get_settings()
    result: dict[str, Any] = {
        "status": "ok",
        "host": host,
        "port": port,
        "client_version": client_version,
        "server_version": server_version,
        "map": world.get_map().name,
        "mode": "read_only" if ticks == 0 else "dedicated_server_ticks",
        "original_settings": _settings_summary(original_settings),
        "ticks_checked": 0,
        "settings_changed": False,
    }
    if ticks == 0:
        return result
    if original_settings.synchronous_mode:
        raise CarlaCheckError(
            "Tick mode requires a dedicated, idle asynchronous server. The world "
            "is already synchronous, so another client may own its clock; no "
            "settings were changed. Use the default read-only check instead."
        )

    # CARLA returns an independent WorldSettings value on each get_settings().
    # Retain the first, untouched value for restoration, including fields that
    # this tool does not know about.
    tick_settings = fixed_step_settings(world.get_settings(), config.timing, config.carla_physics)
    check_error: Exception | None = None
    try:
        world.apply_settings(tick_settings)
        previous = world.get_snapshot()
        increments = []
        for _ in range(ticks):
            frame = world.tick(timeout)
            snapshot = world.get_snapshot()
            if snapshot.frame != frame or frame != previous.frame + 1:
                raise CarlaCheckError(
                    "Unexpected frame sequence during tick check; another client "
                    "may be ticking this server."
                )
            increment = snapshot.timestamp.elapsed_seconds - previous.timestamp.elapsed_seconds
            delta = snapshot.timestamp.delta_seconds
            if not math.isclose(increment, simulation_dt, rel_tol=0, abs_tol=1e-6):
                raise CarlaCheckError(
                    f"Timestamp advanced by {increment!r} s; expected {simulation_dt} s."
                )
            if not math.isclose(delta, simulation_dt, rel_tol=0, abs_tol=1e-6):
                raise CarlaCheckError(f"Snapshot delta is {delta!r} s; expected {simulation_dt} s.")
            increments.append(increment)
            previous = snapshot
        result.update(
            ticks_checked=ticks,
            settings_changed=True,
            checked_delta_seconds=simulation_dt,
            observed_delta_min_seconds=min(increments),
            observed_delta_max_seconds=max(increments),
        )
    except Exception as exc:
        check_error = exc
        raise
    finally:
        try:
            world.apply_settings(original_settings)
        except Exception as restore_error:
            prior_error = f" Original check failure: {check_error}." if check_error else ""
            raise CarlaCheckError(
                "Could not restore the original CARLA world settings; inspect the "
                f"dedicated server manually. Restore failure: {restore_error}.{prior_error}"
            ) from restore_error
    result["settings_restored"] = True
    return result


def _nonnegative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be zero (read-only) or a positive integer")
    return number


class _JsonArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise ValueError(message)


def main(argv: list[str] | None = None) -> int:
    parser = _JsonArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--host")
    parser.add_argument("--port", type=int)
    parser.add_argument("--timeout", type=float, help="RPC timeout in seconds")
    parser.add_argument("--expected-version")
    parser.add_argument(
        "--ticks",
        type=_nonnegative_int,
        default=0,
        help="Check this many simulator_dt_s world ticks; requires a dedicated, idle server. "
        "Zero only reads server state (default).",
    )
    args = None
    try:
        args = parser.parse_args(argv)
        config = load_config(args.config)
        options = vars(args).copy()
        options["config"] = config
        result = check_connection(**options)
    except Exception as exc:
        message = str(exc)
        is_timeout = (
            isinstance(exc, TimeoutError)
            or "timeout" in message.lower()
            or "time-out" in message.lower()
        )
        if is_timeout and args is not None:
            message += (
                f" Check CARLA at the host/port in {args.config}; ensure the RPC "
                "port is reachable, and --timeout is sufficient for server startup."
            )
        print(json.dumps({"status": "error", "error_type": type(exc).__name__, "message": message}))
        return 1
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

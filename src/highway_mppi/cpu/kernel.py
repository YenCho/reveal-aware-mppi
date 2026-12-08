"""Optional, explicitly built FP64 CPU kernel; NumPy remains the reference.

No build is performed while a planner is being initialized or timed. The ABI
accepts only contiguous FP64 arrays and returns a status rather than throwing
across the C boundary. CPU device selection remains independent of this choice.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class CPUKernelSelection:
    requested: str
    selected: str
    fallback_reason: str | None = None


PARAMETERS = (
    "mass_kg",
    "inertia_kgm2",
    "lf_m",
    "lr_m",
    "cornering_front_n_rad",
    "cornering_rear_n_rad",
    "length_m",
    "width_m",
    "friction",
    "gravity_m_s2",
    "ax_min_m_s2",
    "ax_max_m_s2",
    "steering_max_rad",
    "steering_rate_max_rad_s",
    "low_speed_m_s",
    "integration_dt_s",
)
_PTR = ctypes.POINTER(ctypes.c_double)


def _pointer(array):
    return array.ctypes.data_as(_PTR)


class CompiledCPU:
    def __init__(self, vehicle):
        path = Path(
            os.environ.get(
                "HIGHWAY_MPPI_CPU_LIBRARY",
                str(Path(__file__).resolve().parents[1] / "_native" / "libhighway_cpu.so"),
            )
        )
        self.path = str(path.resolve())
        self.metadata = json.loads(path.with_suffix(".build.json").read_text())
        actual_source = hashlib.sha256(
            (Path(__file__).resolve().parents[1] / "_native" / "cpu_kernel.cpp").read_bytes()
        ).hexdigest()
        actual_binary = hashlib.sha256(path.read_bytes()).hexdigest()
        if (
            self.metadata.get("source_sha256") != actual_source
            or self.metadata.get("binary_sha256") != actual_binary
        ):
            raise RuntimeError("CPU kernel build/source hash differs; rebuild native kernel")
        self.library = ctypes.CDLL(self.path)
        self.library.highway_cpu_abi.restype = ctypes.c_int
        if self.library.highway_cpu_abi() != 1:
            raise RuntimeError("CPU kernel ABI differs; rebuild with scripts/build_kernel.py")
        self.library.highway_rollout.argtypes = [
            _PTR,
            _PTR,
            _PTR,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            _PTR,
        ]
        self.library.highway_rollout.restype = ctypes.c_int
        self.library.highway_braking.argtypes = [
            _PTR,
            _PTR,
            ctypes.c_double,
            ctypes.c_size_t,
            ctypes.c_size_t,
            ctypes.c_double,
            ctypes.c_double,
            _PTR,
            _PTR,
            ctypes.POINTER(ctypes.c_size_t),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        self.library.highway_braking.restype = ctypes.c_int
        self.parameters = np.array([getattr(vehicle, field) for field in PARAMETERS])

    def rollout(self, initial, controls, dt):
        batch_shape = controls.shape[:-2]
        count = 1 if not batch_shape else batch_shape[0]
        steps = controls.shape[-2]
        initial = np.ascontiguousarray(np.broadcast_to(initial, (*batch_shape, 7)))
        controls = np.ascontiguousarray(controls)
        result = np.empty((*batch_shape, steps + 1, 7), dtype=np.float64)
        status = self.library.highway_rollout(
            _pointer(self.parameters),
            _pointer(initial),
            _pointer(controls),
            count,
            steps,
            dt,
            _pointer(result),
        )
        if status:
            raise ValueError("compiled CPU rollout produced a nonfinite state")
        return result

    def braking(self, initial, dt, steps_per_plan, max_steps, stop_speed, stop_yaw_rate):
        initial = np.ascontiguousarray(initial, dtype=np.float64)
        states = np.empty((max_steps + 1, 7))
        controls = np.empty((max_steps, 2))
        count, stopped, at_rest = ctypes.c_size_t(), ctypes.c_int(), ctypes.c_int()
        self.library.highway_braking(
            _pointer(self.parameters),
            _pointer(initial),
            dt,
            steps_per_plan,
            max_steps,
            stop_speed,
            stop_yaw_rate,
            _pointer(states),
            _pointer(controls),
            ctypes.byref(count),
            ctypes.byref(stopped),
            ctypes.byref(at_rest),
        )
        return (
            states[: count.value + 1].copy(),
            controls[: count.value].copy(),
            bool(stopped.value),
            bool(at_rest.value),
        )


def select_cpu_kernel(requested, vehicle):
    if requested not in ("numpy", "cpp", "auto"):
        raise ValueError("cpu_kernel must be numpy, cpp, or auto")
    if requested == "numpy":
        return CPUKernelSelection(requested, "numpy"), None
    try:
        kernel = CompiledCPU(vehicle)
    except (OSError, RuntimeError, AttributeError, ValueError) as exc:
        reason = f"{type(exc).__name__}: {exc}"
        if requested == "cpp":
            raise RuntimeError(
                f"explicit cpp CPU kernel unavailable: {reason}. "
                "Build with python scripts/build_kernel.py"
            ) from exc
        return CPUKernelSelection(requested, "numpy", reason), None
    return CPUKernelSelection(requested, "cpp"), kernel


def preflight_compiled_cpu(vehicle):
    """Check the live planner's native build and execute one finite rollout."""
    _, kernel = select_cpu_kernel("cpp", vehicle)
    initial = np.zeros(7)
    initial[3] = 1.0
    try:
        states = kernel.rollout(initial, np.zeros((1, 1, 2)), vehicle.integration_dt_s)
    except ValueError as exc:
        raise RuntimeError("Native CPU preflight rollout failed") from exc
    if not np.isfinite(states).all() or states[0, -1, 0] <= initial[0]:
        raise RuntimeError("Native CPU preflight rollout did not advance a finite state")
    return kernel.metadata.copy()

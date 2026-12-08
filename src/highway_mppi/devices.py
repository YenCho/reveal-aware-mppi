"""Explicit startup device selection; runtime execution never silently falls back."""

from dataclasses import dataclass
from functools import lru_cache


@dataclass(frozen=True)
class DeviceSelection:
    requested: str
    selected: str
    reason: str
    details: dict


class DeviceUnavailableError(ValueError):
    """A requested execution device failed startup validation."""


@lru_cache(maxsize=1)
def _probe_cuda():
    details = {}
    try:
        import torch

        details.update(torch_version=torch.__version__, cuda_build=torch.version.cuda)
        if not torch.cuda.is_available():
            return False, "torch.cuda.is_available() is false", details
        probe = torch.tensor([1.0, 2.0], device="cuda", dtype=torch.float64)
        result = (probe * probe).sum()
        torch.cuda.synchronize()
        if result.item() != 5.0:
            return False, "CUDA basic operation returned an unexpected value", details
        details.update(device_name=torch.cuda.get_device_name(0), basic_operation_verified=True)
        return True, "CUDA availability and basic float64 operation verified", details
    except Exception as exc:
        details["probe_error"] = f"{type(exc).__name__}: {exc}"
        return False, "CUDA startup probe failed", details


def select_device(requested: str) -> DeviceSelection:
    if requested not in ("cpu", "cuda", "auto"):
        raise ValueError("device must be cpu, cuda, or auto")
    if requested == "cpu":
        return DeviceSelection(requested, "cpu", "CPU explicitly requested", {})
    usable, reason, details = _probe_cuda()
    if usable:
        return DeviceSelection(requested, "cuda", reason, dict(details))
    if requested == "auto":
        return DeviceSelection(requested, "cpu", f"startup auto selection: {reason}", dict(details))
    raise DeviceUnavailableError(
        f"CUDA explicitly requested but unavailable: {reason}; {details}. "
        "Check the NVIDIA driver and install a CUDA-enabled PyTorch build matching the host; "
        "use --device cpu for an explicit CPU run. No runtime fallback was performed."
    )


def synchronize(device: str) -> None:
    if str(device).startswith("cuda"):
        import torch

        torch.cuda.synchronize()

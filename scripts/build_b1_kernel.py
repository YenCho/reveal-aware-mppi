"""Compatibility alias for scripts.b1.build_kernel; prefer its organized script path."""

from importlib import import_module
from pathlib import Path
import sys

_PROJECT = Path(__file__).resolve().parents[1]
for _path in (_PROJECT, _PROJECT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_module = import_module("scripts.b1.build_kernel")
if __name__ == "__main__" and hasattr(_module, "main"):
    raise SystemExit(_module.main())
sys.modules[__name__] = _module

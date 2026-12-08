"""L2 scripts and reusable control helpers."""

from pathlib import Path
import sys

_PROJECT = Path(__file__).resolve().parents[2]
for _path in (_PROJECT, _PROJECT / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

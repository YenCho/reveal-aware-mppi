"""Build the optional, single-worker C++ CPU kernel without network dependencies."""

import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cxx", default=os.environ.get("CXX", "c++"))
    args = parser.parse_args(argv)
    root = Path(__file__).resolve().parents[2]
    native = root / "src" / "highway_mppi" / "_native"
    command = [
        args.cxx,
        "-std=c++17",
        "-O3",
        "-fno-fast-math",
        "-ffp-contract=off",
        "-fPIC",
        "-shared",
        str(native / "cpu_kernel.cpp"),
        "-o",
        str(native / "libhighway_cpu.so"),
    ]
    print(" ".join(command), flush=True)
    subprocess.run(command, check=True)
    binary = native / "libhighway_cpu.so"
    manifest = {
        "abi": 1,
        "source_sha256": hashlib.sha256((native / "cpu_kernel.cpp").read_bytes()).hexdigest(),
        "binary_sha256": hashlib.sha256(binary.read_bytes()).hexdigest(),
        "command": command,
        "compiler": subprocess.check_output([args.cxx, "--version"], text=True).splitlines()[0],
        "fast_math": False,
        "fp_contract": "off",
        "threads": 1,
    }
    binary.with_suffix(".build.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

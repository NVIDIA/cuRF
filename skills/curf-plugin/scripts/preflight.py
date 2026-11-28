#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that this machine can build and check a cuRF plug-in.

Usage: preflight.py [--sdk <prefix>] [--deps <prefix>] [--dest <new project path>]

Prints one line per requirement and exits 1 if any is missing. It changes
nothing and never builds the SDK: without an installed SDK, stop and follow
the SDK's getting-started guide first.
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def version_of(command, pattern):
    """The first version number `pattern` finds in a command's output, as a tuple, or None."""
    try:
        text = subprocess.run(command, capture_output=True, text=True, timeout=60).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    match = re.search(pattern, text)
    return tuple(int(part) for part in match.group(1).split(".")) if match else None


def main():
    """Run every check and report."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--sdk", default=None)
    parser.add_argument("--deps", default=None)
    parser.add_argument("--dest", default=None, help="where the new project will go")
    args = parser.parse_args()
    failures = 0

    def report(ok, text, fix=""):
        nonlocal failures
        failures += 0 if ok else 1
        print(
            f"{'ok  ' if ok else 'FAIL'}  {text}" + (f"\n      -> {fix}" if fix and not ok else "")
        )

    missing = []
    for module in ("numpy", "yaml"):
        try:
            __import__(module)
        except ImportError:
            missing.append(module)
    report(
        not missing,
        "Python modules numpy and yaml",
        "install: python3 -m pip install "
        + " ".join("pyyaml" if module == "yaml" else module for module in missing),
    )
    if missing:
        print("PREFLIGHT FAILED")
        return 1
    import _common as common

    sdk = None
    try:
        sdk = common.find_sdk(args.sdk)
        report(True, f"installed SDK: {sdk}")
    except common.StepError as failure:
        report(False, "installed SDK", str(failure))
    if sdk:
        runs = subprocess.run([str(sdk / "bin/curf-run"), "--help"], capture_output=True)
        report(
            runs.returncode == 0,
            "curf-run starts",
            "its CUDA runtime or dependency libraries are not found by the dynamic loader",
        )
        report(
            (sdk / "lib/cmake/cuRF/cuRFConfig.cmake").is_file(),
            "SDK CMake package (lib/cmake/cuRF)",
            "the SDK install is incomplete",
        )
        try:
            common.shipped_plugins(sdk)
            report(True, "shipped simulation and signal_io plug-ins")
        except common.StepError as failure:
            report(False, "shipped simulation and signal_io plug-ins", str(failure))
        deps = common.find_deps(args.deps)
        prefixes = [sdk, *deps]
        prefixes += [Path(p) for p in os.environ.get("CMAKE_PREFIX_PATH", "").split(":") if p]
        for package in ("cccl", "matx"):
            found = any((prefix / "lib/cmake" / package).is_dir() for prefix in prefixes)
            report(
                found,
                f"{package.upper()} CMake package",
                "pass --deps <prefix> or set CURF_DEPS to the prefix that holds "
                f"lib/cmake/{package}",
            )

    cmake = version_of(["cmake", "--version"], r"version (\d+\.\d+)")
    report(
        bool(cmake) and cmake >= (3, 30),
        f"CMake 3.30 or newer (found {cmake})",
        "install CMake 3.30 or newer",
    )
    compiler = shutil.which("g++-13") or shutil.which("g++")
    gcc = version_of([compiler, "-dumpversion"], r"(\d+)") if compiler else None
    report(
        gcc == (13,),
        f"GCC 13 (found {compiler}, major version {gcc})",
        "the SDK and its plug-ins need g++ 13",
    )
    nvcc = version_of(["nvcc", "--version"], r"release (\d+\.\d+)")
    report(
        bool(nvcc) and nvcc[0] == 13,
        f"CUDA Toolkit 13 compiler nvcc (found {nvcc})",
        "put the CUDA 13 toolkit's bin directory on PATH",
    )
    gpus = (
        subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True)
        if shutil.which("nvidia-smi")
        else None
    )
    report(
        bool(gpus) and gpus.returncode == 0 and "GPU" in gpus.stdout,
        "a visible NVIDIA GPU",
        "the checks run curf-run, which needs a GPU",
    )

    if args.dest:
        problems = common.path_problems(Path(args.dest))
        parent = Path(args.dest).parent
        report(
            not problems and parent.is_dir() and os.access(parent, os.W_OK),
            f"project location {args.dest}",
            "; ".join(problems)
            or f"{parent} must exist and be writable. The plug-in loader "
            "refuses directories that every user can write (such as /tmp) and symbolic links",
        )

    print("PREFLIGHT PASSED" if failures == 0 else f"PREFLIGHT FAILED ({failures} missing)")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

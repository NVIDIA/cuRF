# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Run the custom-cfar example's pipelines with curf-run and check them.

Usage: run_example.py SDK_PREFIX EXAMPLE_DIR WORK_DIR

WORK_DIR holds the example plug-in's out-of-tree install (made by the build
test); the runs go to WORK_DIR/runs/<run>/ and EXAMPLE_DIR/check.py judges them.
Every run must exit with status 0.
"""

import subprocess
import sys
from pathlib import Path

SHIPPED = ("simulation", "dsp_pc_rd", "dsp_cluster", "dsp_cfar", "signal_io")

# (run, config, plug-in to load after the shipped ones, load it as an override)
RUNS = [
    ("baseline", "baseline", None, False),
    ("swap", "swap", "libcustom_cfar_plugin.so", False),
    ("swap-gate", "swap-gate", "libcustom_cfar_plugin.so", False),
    ("swap-planned", "swap-planned", "libcustom_cfar_plugin.so", False),
    ("swap-gate-split", "swap-gate-split", "libcustom_cfar_plugin.so", False),
    ("noise-only", "noise-only", "libcustom_cfar_plugin.so", False),
    ("override", "baseline", "libcustom_cfar_override_plugin.so", True),
]


def main(sdk, example, work):
    """Run every example configuration, then the example's check.py; return its exit status."""
    sdk, example, work = Path(sdk), Path(example), Path(work)
    shipped = sdk / "lib" / "curf" / "plugins"
    mine = work / "install" / "lib" / "curf" / "plugins"
    runs = work / "runs"
    for name, config, plugin, override in RUNS:
        out = runs / name
        command = [
            str(sdk / "bin" / "curf-run"),
            str(example / "config" / f"{config}.yaml"),
        ]
        for stem in SHIPPED:
            command += ["--plugin", str(shipped / f"libcurf_{stem}_plugin.so")]
        if plugin:
            command += ["--plugin", str(mine / plugin)]
            if override:
                command.append("--plugin-override")
        command += [
            "--set",
            f"stages.pd_output.params.output_dir={out / 'raw'}",
            "--set",
            f"stages.detections.params.output_dir={out / 'detections'}",
        ]
        out.mkdir(parents=True, exist_ok=True)
        print(f"run {name}", flush=True)
        done = subprocess.run(command, capture_output=True, text=True)
        if done.returncode != 0:
            sys.exit(f"run {name} failed ({done.returncode}):\n{done.stdout}\n{done.stderr}")
    check = subprocess.run([sys.executable, "-I", str(example / "check.py"), str(runs), "--all"])
    return check.returncode


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    sys.exit(main(*sys.argv[1:]))

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Exercise ownership discovery through the real command-line entry point."""

import subprocess
import sys
import tempfile
from pathlib import Path

from check_ownership import COMPACT_FFT_OWNER, REQUIRED_SOURCES

checker = Path(__file__).with_name("check_ownership.py")
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    for relative in REQUIRED_SOURCES:
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("// cufftMakePlan1d(ignored);\n")

    def run():
        """Invoke the real checker with a synthetic source tree."""
        return subprocess.run(
            [sys.executable, str(checker), str(root)], capture_output=True, text=True
        )

    result = run()
    assert result.returncode == 0, result.stderr
    # The canonical planner is allowed; new helpers elsewhere must still be found.
    (root / COMPACT_FFT_OWNER).write_text("cufftXtMakePlanMany(handle);\n")
    result = run()
    assert result.returncode == 0, result.stderr
    for relative in (
        "src/signal/fmcw/new_planner.cu",
        "src/signal/fft/nested/new_planner.hpp",
        "src/signal/sar/two_leg/nested/new_planner.cuh",
    ):
        helper = root / relative
        helper.parent.mkdir(parents=True, exist_ok=True)
        helper.write_text('// cufftMakePlan1d(ignored);\nauto s = "window_value(x)";\n')
        result = run()
        assert result.returncode == 0, result.stderr
        helper.write_text("cufftMakePlan1d(handle, n, type, batch, &size);\n")
        result = run()
        assert result.returncode == 1 and relative in result.stderr
        assert "compact planning" in result.stderr
        helper.unlink()

    planted = root / "src/signal/fmcw/fmcw_fft.cu"
    planted.write_text("cufftMakePlan1d(handle, n, type, batch, &size);\n")
    result = run()
    assert result.returncode == 1 and "src/signal/fmcw/fmcw_fft.cu" in result.stderr
    assert "compact planning" in result.stderr
    planted.unlink()
    result = run()
    assert result.returncode == 1 and "missing ownership scan inputs" in result.stderr
print("DSP ownership entry-point fixture: PASS")

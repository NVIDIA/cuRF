# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Apply the ORIGINAL code to a sample file. DO NOT EDIT.

Usage:
  python3 original/harness.py
      check/input.c64 -> check/reference.c64
  python3 original/harness.py <input.c64> <input.txt> <out.c64>
      any sample file (used by check.py)

The call into the original code is in original/call_original.py, which is
yours. The skill's check.py compares the port and the plug-in with what this
writes, so call_original.py must call the original code itself, never the
port. If the original is not Python, write a program with the same three
arguments in that language and name it in check/harness.txt; the file layout
is in the skill's references/receiver.md.
"""

import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import call_original  # noqa: E402  (yours: original/call_original.py)


def read_values(path):
    """The 'name: value' lines of a file as text values."""
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, value = line.partition(":")
        values[name.strip()] = value.strip().strip("\"'")
    return values


def main():
    """Read the samples, apply the original code and write the result."""
    if len(sys.argv) == 1:
        source, layout_file, out = (
            PROJECT / "check/input.c64",
            PROJECT / "check/input.txt",
            PROJECT / "check/reference.c64",
        )
    elif len(sys.argv) == 4:
        source, layout_file, out = (Path(argument) for argument in sys.argv[1:])
    else:
        sys.exit("usage: harness.py [<input.c64> <input.txt> <out.c64>]")
    case = read_values(PROJECT / "check/case.yaml")
    text = read_values(layout_file)
    shape = tuple(int(text[name]) for name in ("n_ch", "n_pulse", "n_samp"))
    layout = {
        "first_pulse": int(text["first_pulse"]),
        "axis0_s": float(text["axis0_s"]),
        "sample_rate_hz": float(text["sample_rate_hz"]),
    }
    samples = np.fromfile(source, dtype="<c8").reshape(shape)
    result = np.asarray(call_original.apply_original(case, samples, layout))
    if result.shape != shape:
        sys.exit(f"the original returned shape {result.shape}, expected {shape}")
    result.astype("<c8").tofile(out)
    print(f"wrote {out}: {shape[0]} channels, {shape[1]} pulses, {shape[2]} samples")


if __name__ == "__main__":
    main()

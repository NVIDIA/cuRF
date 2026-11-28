# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Write the ORIGINAL code's scatterers for a case. DO NOT EDIT.

Usage:
  python3 original/harness.py
      check/case.yaml and check/transmissions.csv -> check/reference.csv
  python3 original/harness.py <case.yaml> <transmissions.csv> <out.csv>
      any case (used by check.py)

The call into the original code is in original/call_original.py, which is
yours. The skill's check.py compares the port and the plug-in with what this
writes, so call_original.py must call the original code itself, never the
port. If the original is not Python, write a program with the same three
arguments in that language and name it in check/harness.txt; the file layout
is in the skill's references/scatterer.md.
"""

import csv
import sys
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))

import call_original  # noqa: E402  (yours: original/call_original.py)


def read_case(path):
    """The 'name: value' lines of a case file as text values."""
    values = {}
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, _, value = line.partition(":")
        values[name.strip()] = value.strip().strip("\"'")
    return values


def read_transmissions(path):
    """Rows of check/transmissions.csv as dicts of numbers."""
    with Path(path).open() as file:
        rows = list(csv.DictReader(file))
    return [
        {
            "epoch_gps_ns": int(row["epoch_gps_ns"]),
            "time_s": float(row["time_s"]),
            "position_m": [float(row[key]) for key in ("x_m", "y_m", "z_m")],
            "velocity_m_s": [float(row[key]) for key in ("vx_m_s", "vy_m_s", "vz_m_s")],
        }
        for row in rows
    ]


def write_reference(path, per_transmission):
    """Write [transmission][scatterer] (position_m, velocity_m_s, complex amplitude) rows."""
    with Path(path).open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            [
                "transmission",
                "scatterer",
                "x_m",
                "y_m",
                "z_m",
                "vx_m_s",
                "vy_m_s",
                "vz_m_s",
                "amplitude_re",
                "amplitude_im",
            ]
        )
        for t, scatterers in enumerate(per_transmission):
            for i, (position, velocity, amplitude) in enumerate(scatterers):
                amplitude = complex(amplitude)
                values = [*position, *velocity, amplitude.real, amplitude.imag]
                writer.writerow([t, i, *(repr(float(value)) for value in values)])


def main():
    """Write the original code's scatterers for the case named on the command line."""
    if len(sys.argv) == 1:
        case_file, transmission_file, out = (
            PROJECT / "check/case.yaml",
            PROJECT / "check/transmissions.csv",
            PROJECT / "check/reference.csv",
        )
    elif len(sys.argv) == 4:
        case_file, transmission_file, out = (Path(argument) for argument in sys.argv[1:])
    else:
        sys.exit("usage: harness.py [<case.yaml> <transmissions.csv> <out.csv>]")
    case = read_case(case_file)
    transmissions = read_transmissions(transmission_file)
    rows = [call_original.scatterers_of(case, transmission) for transmission in transmissions]
    write_reference(out, rows)
    print(f"wrote {out}: {len(rows)} transmissions, {len(rows[0])} scatterers each")


if __name__ == "__main__":
    main()

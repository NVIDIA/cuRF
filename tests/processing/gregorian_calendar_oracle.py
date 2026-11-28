# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent date-construction fixtures for private Gregorian month/day arithmetic."""

import argparse
import datetime
import random
from pathlib import Path


def main():
    """Run the gregorian calendar oracle qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    cases = {(year, month) for year in (1900, 2000) for month in range(15)}
    boundary_years = (
        -(1 << 31),
        -(1 << 31) + 1,
        -2000,
        -400,
        -100,
        -4,
        -1,
        0,
        1,
        4,
        100,
        400,
        1900,
        2000,
        2100,
        2400,
        9999,
        10000,
        (1 << 31) - 2,
        (1 << 31) - 1,
    )
    for year in boundary_years:
        for month in (2,):
            cases.add((year, month))
    cases.update(((0, 0), (0, 13), (0, (1 << 32) - 1)))
    rng = random.Random(255)
    for _ in range(16):
        cases.add((rng.randrange(-(1 << 31), 1 << 31), rng.choice((*range(15), (1 << 32) - 1))))
    rows = []
    for year, month in sorted(cases):
        # Gregorian dates repeat every 400 years. Mapping lets datetime independently
        # construct dates for the private calculator's full signed-year domain; this
        # does not select the public epoch's year-numbering or supported range.
        equivalent_year = 2000 + (year - 2000) % 400
        valid_days = []
        for day in range(34):
            try:
                datetime.date(equivalent_year, month, day)
            except (ValueError, OverflowError):
                continue
            valid_days.append(day)
        mask = sum(1 << day for day in valid_days)
        rows.append(f"{year} {month} {max(valid_days, default=0)} {mask}")
    args.output.write_text(f"{len(rows)}\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

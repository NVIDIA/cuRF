# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Arbitrary-precision mathematical products for compact requirements storage."""

import argparse
import math
import random
from pathlib import Path


def fixtures():
    """Generate independent valid, boundary and invalid reference cases."""
    limit = (1 << 63) - 1
    for shape in (
        (),
        (0,),
        (1,),
        (-1,),
        (2, 3),
        (2, 0, 3),
        (limit,),
        (limit, 2),
        (limit, limit),
        (0, -1),
        (-1, 0),
    ):
        for width in (0, 1, 4, 16, (1 << 64) - 1):
            yield shape, width
    yield (1,) * 64, 16
    yield (limit, limit, 0, limit), 16
    rng = random.Random(249)
    for _ in range(24):
        rank = rng.randrange(0, 12)
        yield (
            tuple(rng.choice((0, 1, 2, 3, -1, limit, 1 << 32)) for _ in range(rank)),
            rng.choice((0, 1, 2, 4, 8, 16, (1 << 64) - 1)),
        )


def main():
    """Run the requirements oracle qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = []
    for shape, width in fixtures():
        value = math.prod(shape) * width
        invalid = width == 0 or any(extent < 0 for extent in shape)
        outcome = 1 if invalid else 2 if value >= 1 << 64 else 0
        rows.append(
            " ".join(map(str, (outcome, len(shape), width, 0 if outcome else value, *shape)))
        )
    args.output.write_text(f"{len(rows)}\n" + "\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

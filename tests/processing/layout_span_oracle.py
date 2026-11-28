# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Independent integer-address enumeration for the private layout-span helper."""

import argparse
import itertools
import math
import random
from pathlib import Path

U64_MAX = (1 << 64) - 1
I64_MAX = (1 << 63) - 1
I64_MIN = -(1 << 63)


def reference(shape, strides, element_bytes, full):
    """Find the address hull using arbitrary-precision logical-index enumeration."""
    if element_bytes == 0 or any(extent < 0 for extent in shape):
        return 1, 0, 0
    if 0 in shape:
        return 0, 0, 0
    if full:
        axes = [range(extent) for extent in shape]
    else:
        # A linear address map reaches its extrema at box corners. Collapse axes
        # whose endpoints produce the same address; do not use checked uint64 math.
        axes = [
            (0,) if extent == 1 or stride == 0 else (0, extent - 1)
            for extent, stride in zip(shape, strides, strict=False)
        ]
    addresses = [
        sum(index * stride for index, stride in zip(indices, strides, strict=False)) * element_bytes
        for indices in itertools.product(*axes)
    ]
    lower = min(addresses)
    upper = max(addresses) + element_bytes
    if upper - lower > U64_MAX:
        return 2, 0, 0
    return 0, -lower, upper


def fixtures():
    # Scalars, empty axes, broadcast, reversed and physically permuted small views.
    """Generate independent valid, boundary and invalid reference cases."""
    layouts = (
        ((), ()),
        ((0,), (1,)),
        ((1,), (0,)),
        ((2,), (1,)),
        ((2,), (-1,)),
        ((2, 3), (3, 1)),
        ((2, 3), (1, 2)),
        ((2, 0, 3), (0, 3, 1)),
        ((1, 1, 1), (-6, 0, 4)),
        ((3, 2, 4), (8, 4, 1)),
        ((2, 3), (0, 1)),
        ((2, 3), (1, 1)),
    )
    for shape, strides in layouts:
        for element_bytes in (1, 4, 16):
            yield shape, strides, element_bytes, True
    boundaries = (I64_MIN, -I64_MAX, -16, -1, 0, 1, 16, I64_MAX)
    for extent in (0, 1, 2, 3, I64_MAX):
        for stride in boundaries:
            for element_bytes in (0, 1, 8, 16, U64_MAX):
                yield (extent,), (stride,), element_bytes, False
    # Each side fits separately, but their combined hull may overflow.
    for strides in ((I64_MAX, -I64_MAX), (I64_MAX, I64_MAX), (I64_MIN, I64_MIN)):
        yield (2, 2), strides, 1, False
        yield (2, 2), strides, 2, False
    yield (I64_MAX,) * 64, (0,) * 64, 16, False
    yield (1,) * 64, (I64_MIN,) * 64, 16, False
    yield (0, -1), (I64_MAX, I64_MIN), 8, False
    yield (-1, 0), (I64_MAX, I64_MIN), 8, False
    rng = random.Random(240)
    for _ in range(24):
        rank = rng.randrange(7)
        shape = tuple(rng.randrange(5) for _ in range(rank))
        strides = tuple(rng.randrange(-64, 65) for _ in range(rank))
        yield shape, strides, rng.choice((1, 2, 4, 8, 16)), True
    for _ in range(24):
        rank = rng.randrange(8)
        shape = tuple(rng.choice((-1, 0, 1, 2, 3, I64_MAX)) for _ in range(rank))
        strides = tuple(rng.choice(boundaries) for _ in range(rank))
        yield shape, strides, rng.choice((0, 1, 2, 4, 8, 16, U64_MAX)), False


def main():
    """Run the layout span oracle qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compact-output", type=Path, required=True)
    parser.add_argument("--payload-output", type=Path, required=True)
    args = parser.parse_args()
    cases = list(fixtures())
    with args.output.open("w", encoding="ascii") as output:
        output.write(f"{len(cases)}\n")
        for shape, strides, element_bytes, full in cases:
            status, before, after = reference(shape, strides, element_bytes, full)
            fields = [status, len(shape), element_bytes, *shape, *strides, before, after]
            output.write(" ".join(map(str, fields)) + "\n")
    shapes = [
        (),
        (0,),
        (1,),
        (I64_MAX,),
        (2, 0, 3),
        (0, I64_MAX, 2),
        (I64_MAX, I64_MAX),
        (I64_MAX, I64_MAX, I64_MAX),
        (-1, 0),
        (0, -1),
        (1,) * 64,
        (2,) * 63,
        (2,) * 64,
    ]
    rng = random.Random(241)
    for _ in range(24):
        shapes.append(tuple(rng.choice((0, 1, 2, 3, 16, I64_MAX)) for _ in range(rng.randrange(9))))
    with args.compact_output.open("w", encoding="ascii") as output:
        output.write(f"{len(shapes)}\n")
        for shape in shapes:
            # Compute each suffix independently with unbounded integers rather than
            # reproducing the implementation's right-to-left running product.
            strides = [
                math.prod(max(extent, 1) for extent in shape[i + 1 :]) for i in range(len(shape))
            ]
            status = (
                1
                if any(extent < 0 for extent in shape)
                else (2 if any(stride > I64_MAX for stride in strides) else 0)
            )
            fields = [status, len(shape), *shape, *(strides if status == 0 else [0] * len(shape))]
            output.write(" ".join(map(str, fields)) + "\n")
    payloads = [
        (1, 0, 0, 1),
        (1, 0, 1, 1),
        (4, 2, 3, 2),
        (4, 2, 7, 2),
        (0, 1, 0, 1),
        (1, 0, 0, 0),
        (U64_MAX, 0, 0, 1),
        (U64_MAX, 1, 0, 1),
        (2, 0, 1, U64_MAX),
    ]
    rng = random.Random(243)
    edges = (0, 1, 2, 7, (1 << 63), U64_MAX - 1, U64_MAX)
    for _ in range(24):
        payloads.append(tuple(rng.choice(edges) for _ in range(4)))
    with args.payload_output.open("w", encoding="ascii") as output:
        # Test every address case both as a nonempty interval and an empty tensor.
        output.write(f"{len(payloads) * 2}\n")
        for data, offset, before, after in payloads:
            for empty in (0, 1):
                status = 0
                normalized_data = normalized_offset = lower = upper = 0
                if not empty:
                    if data == 0 or after == 0:
                        status = 1
                    else:
                        origin = data + offset
                        if before + after <= 32:
                            addresses = [origin + delta for delta in range(-before, after)]
                            low, high = min(addresses), max(addresses)
                        else:
                            low, high = origin - before, origin + after - 1
                        if (
                            before + after > U64_MAX
                            or origin > U64_MAX
                            or low < 0
                            or high > U64_MAX
                        ):
                            status = 2
                        else:
                            normalized_data, normalized_offset, lower, upper = (
                                data,
                                offset,
                                low,
                                high,
                            )
                fields = [
                    status,
                    data,
                    offset,
                    empty,
                    before,
                    after,
                    normalized_data,
                    normalized_offset,
                    lower,
                    upper,
                ]
                output.write(" ".join(map(str, fields)) + "\n")


if __name__ == "__main__":
    main()

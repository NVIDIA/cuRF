# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Generate exact scalar-conversion expectations without a binary64-to-binary32 cast."""

import argparse
import math
import random
import struct
from fractions import Fraction
from pathlib import Path


def double_bits(value):
    """Return the exact IEEE binary64 bit pattern."""
    return struct.unpack(">Q", struct.pack(">d", value))[0]


def float_value(bits):
    """Decode an IEEE binary32 bit pattern as a Python value."""
    return struct.unpack(">f", struct.pack(">I", bits))[0]


def expected(bits):
    """Determine checked binary32 conversion using exact rational distances."""
    magnitude = bits & ((1 << 63) - 1)
    sign = (bits >> 32) & 0x80000000
    if magnitude >= 0x7FF0000000000000:
        return 1, 0  # Non-finite input.
    value = struct.unpack(">d", struct.pack(">Q", magnitude))[0]
    if value > float_value(0x7F7FFFFF):
        return 2, 0  # Outside the target finite range, even if rounding could hide it.
    low, high = 0, 0x7F7FFFFF
    # Binary search the ordered representable values, independently of the implementation's
    # exponent/significand rounding. Every binary32 value is exact as a Python binary64.
    while low < high:
        middle = (low + high + 1) // 2
        if float_value(middle) <= value:
            low = middle
        else:
            high = middle - 1
    candidates = [low]
    if low < 0x7F7FFFFF:
        candidates.append(low + 1)
    exact = Fraction.from_float(value)
    nearest = min(
        candidates,
        key=lambda candidate: (
            abs(Fraction.from_float(float_value(candidate)) - exact),
            candidate & 1,
        ),
    )
    return 0, sign | nearest


def vectors():
    """Generate deterministic edge cases and sampled binary64 inputs."""
    cases = {0, 1, 0x000FFFFFFFFFFFFF, 0x0010000000000000, 0x7FEFFFFFFFFFFFFF}
    cases.update((0x7FF0000000000000, 0x7FF0000000000001, 0x7FF8000000000000))
    fractions = (0, 1, 2, (1 << 22) - 1, 1 << 22, (1 << 23) - 2, (1 << 23) - 1)
    for exponent in (0, 1, 126, 127, 128, 253, 254):
        for fraction in fractions:
            bits = (exponent << 23) | fraction
            value = float_value(bits)
            cases.add(double_bits(value))
            if bits < 0x7F7FFFFF:
                midpoint = (value + float_value(bits + 1)) / 2
                for sample in (
                    midpoint,
                    math.nextafter(midpoint, -math.inf),
                    math.nextafter(midpoint, math.inf),
                ):
                    cases.add(double_bits(sample))
    maximum = float_value(0x7F7FFFFF)
    cases.add(double_bits(math.nextafter(maximum, math.inf)))
    rng = random.Random(233)
    cases.update(rng.getrandbits(63) for _ in range(24))
    # Include both signs, preserving negative zero and all non-finite encodings.
    return sorted(cases | {value | (1 << 63) for value in cases})


def main():
    """Run the scalar control oracle qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = []
    for bits in vectors():
        status, output = expected(bits)
        rows.append(f"{bits:016x} {status} {output:08x}\n")
    args.output.write_text("".join(rows))
    print(f"Generated {len(rows)} exact conversion vectors.")


if __name__ == "__main__":
    main()

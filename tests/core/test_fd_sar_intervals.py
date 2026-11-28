# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Independent exact-rational and 160-digit geometry oracle for FD SAR intervals."""

import itertools
import math
import random
import subprocess
import sys
from decimal import Decimal, localcontext
from fractions import Fraction


def main(driver):
    """Check native enclosures without reusing their arithmetic or formulas."""
    rng = random.Random(1979)
    cases = []

    def append(operation, operands, expected=None, refuse=False):
        cases.append((operation, operands, expected, refuse))

    tiny = math.ulp(0.0)
    normal = sys.float_info.min
    edge = [
        0.0,
        -0.0,
        tiny,
        -tiny,
        2 * tiny,
        normal,
        -normal,
        math.nextafter(normal, 0.0),
        1.0,
        -1.0,
        math.nextafter(1.0, 0.0),
        math.nextafter(1.0, math.inf),
        2.0,
        -2.0,
    ]
    pairs = list(itertools.product(edge, repeat=2))
    pairs += [
        (
            math.ldexp(rng.uniform(-1, 1), rng.randint(-450, 450)),
            math.ldexp(rng.uniform(-1, 1), rng.randint(-450, 450)),
        )
        for _ in range(1800)
    ]
    # Singleton operands stress subnormals, cancellation, ties and exponent gaps.
    # Non-singleton operands verify both extrema and sign-changing intervals.
    intervals = [(a, a, b, b) for a, b in pairs]
    intervals += [
        tuple(sorted((a, b))) + tuple(sorted((c, d)))
        for (a, b), (c, d) in zip(pairs[::2], pairs[1::2], strict=True)
    ]
    for operands in intervals:
        a, b, c, d = map(Fraction.from_float, operands)
        for operation in ("add", "sub", "mul", "divide"):
            if operation == "add":
                expected = a + c, b + d
            elif operation == "sub":
                expected = a - d, b - c
            elif operation == "mul":
                products = [x * y for x in (a, b) for y in (c, d)]
                expected = min(products), max(products)
            else:
                if c <= 0:
                    continue
                ratios = [x / y for x in (a, b) for y in (c, d)]
                expected = min(ratios), max(ratios)
                if any(abs(x) > Fraction.from_float(sys.float_info.max / 2) for x in expected):
                    continue
            append(operation, operands, expected)
        squares = [a * a, b * b]
        expected = (Fraction(0) if a <= 0 <= b else min(squares), max(squares))
        append("square", operands, expected)
        if a >= 0:
            append("root", operands, (a, b))

    for operation in ("add", "sub", "mul", "divide", "square", "root"):
        append(operation, (2.0, 1.0, 1.0, 2.0), refuse=True)
        append(operation, (math.nan, 1.0, 1.0, 2.0), refuse=True)
        append(operation, (1.0, math.inf, 1.0, 2.0), refuse=True)
    append("divide", (1.0, 1.0, 0.0, 1.0), refuse=True)
    append("root", (-1.0, 1.0, 1.0, 1.0), refuse=True)
    append("mul", (sys.float_info.max, sys.float_info.max, 2.0, 2.0), refuse=True)

    # This reference uses direct range subtraction at 160 decimal digits,
    # independently of the implementation's difference-of-squares intervals.
    with localcontext() as context:
        context.prec = 160
        light = Decimal(299792458)

        def norm(vector):
            return sum(x * x for x in vector).sqrt()

        for i in range(240):
            origin = 1e7 if i % 2 else 0.0
            tx = [origin + rng.uniform(-30000, -10000), rng.uniform(-1000, 1000), 7000.0]
            rx = tx if i % 3 == 0 else [origin + 15000.0, -2000.0, 9000.0]
            srp = [origin, 0.0, 0.0]
            tv = [rng.uniform(-250, 250) for _ in range(3)]
            rv = tv if i % 3 == 0 else [rng.uniform(-250, 250) for _ in range(3)]
            if i % 11 == 0:
                tv = rv = [0.0, 0.0, 0.0]
            point = (
                srp
                if i % 7 == 0
                else [origin + rng.uniform(-100, 100), rng.uniform(-100, 100), rng.uniform(-10, 10)]
            )
            values = tx + rx + srp + tv + rv + point
            dt, dr, ds, vt, vr, dp = [
                list(map(Decimal.from_float, v)) for v in (tx, rx, srp, tv, rv, point)
            ]
            delay = (
                sum(
                    norm([p - a for p, a in zip(dp, platform, strict=True)])
                    - norm([s - a for s, a in zip(ds, platform, strict=True)])
                    for platform in (dt, dr)
                )
                / light
            )
            doppler = (
                -sum(
                    sum(v * (a - s) for v, a, s in zip(velocity, platform, ds, strict=True))
                    / norm([a - s for a, s in zip(platform, ds, strict=True)])
                    for platform, velocity in ((dt, vt), (dr, vr))
                )
                / light
            )
            append("delay", values, (delay, delay))
            append("doppler", values, (doppler, doppler))

    source = "".join(
        operation + " " + " ".join(x.hex() for x in operands) + "\n"
        for operation, operands, _, _ in cases
    )
    result = subprocess.run([driver], input=source, text=True, capture_output=True, check=True)
    rows = result.stdout.splitlines()
    assert len(rows) == len(cases), (len(rows), len(cases), result.stderr)
    for index, ((operation, operands, expected, refuse), row) in enumerate(
        zip(cases, rows, strict=True)
    ):
        code, lo, hi = row.split()
        lo, hi = float.fromhex(lo), float.fromhex(hi)
        if refuse:
            assert code != "0" and (lo, hi) == (7, 11), (index, operation, operands, row)
            continue
        assert code == "0" and math.isfinite(lo) and math.isfinite(hi) and lo <= hi, (
            index,
            operation,
            operands,
            row,
        )
        if operation in ("delay", "doppler"):
            low, high = Decimal.from_float(lo), Decimal.from_float(hi)
        else:
            low, high = Fraction.from_float(lo), Fraction.from_float(hi)
        if operation == "root":
            assert low >= 0 and low * low <= expected[0] and high * high >= expected[1], (
                index,
                operands,
                row,
            )
        else:
            assert low <= expected[0] and high >= expected[1], (index, operation, operands, row)
    print(f"{len(cases)} independent interval/refusal checks passed, including 480 geometry cases")


if __name__ == "__main__":
    main(sys.argv[1])

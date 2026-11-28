# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Regenerate independent symmetric window coefficients with SciPy 1.16.3 (test tooling only)."""

import argparse
import math
import warnings
from pathlib import Path

import mpmath as mp
from scipy.signal import windows
from scipy.special import i0e


def main():
    """Run the window reference qualification."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    names = (
        "boxcar",
        "hann",
        "hamming",
        "blackman",
        "blackmanharris",
        "kaiser",
        "chebwin",
        "taylor",
        "flattop",
        "tukey",
    )
    parameters = {
        "kaiser": {"beta": 6.0},
        "chebwin": {"at": 60.0},
        "taylor": {"nbar": 4, "sll": 40.0},
        "tukey": {"alpha": 0.5},
    }
    rows = []
    for name in names:
        values = getattr(windows, name)(17, **parameters.get(name, {}))
        values *= 17.0 / values.sum()
        rows.append("  {{" + ",".join(format(value, ".17g") for value in values) + "}},")
    prefix = (
        "// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.\n// SPDX-License-Identifier: Apache-2.0\n\n"
        "#ifndef CURF_TESTS_WINDOW_REFERENCE_HPP_\n"
        "#define CURF_TESTS_WINDOW_REFERENCE_HPP_\n#include <array>\n\n"
        "namespace curf_test {\n"
        "// Independent SciPy symmetric windows, length 17 and unit coherent gain.\n"
        "// Kaiser beta=6; Chebyshev attenuation=60 dB; Taylor nbar=4, sll=40 dB; Tukey "
        "alpha=0.5.\n"
        "inline constexpr std::array<std::array<double,17>,10> window_reference{{\n"
    )
    suffix = "}};\n}  // namespace curf_test\n#endif  // CURF_TESTS_WINDOW_REFERENCE_HPP_\n"
    cases = []
    for family, name in enumerate(names, 1):
        for n in (1, 2, 16, 17):
            for normalize in (False, True):
                cases.append((family, name, n, parameters.get(name, {}), normalize))
    for beta in (
        0.0,
        30.0,
        30.000001,
        50.0,
        400.0,
        500.0,
        745.0,
        800.0,
        1e6,
        float.fromhex("0x1.fffffffffffffp+1023"),
    ):
        for n in (5, 16):
            for normalize in (False, True):
                cases.append((6, "kaiser", n, {"beta": beta}, normalize))
    for attenuation in (60.0, 120.0):
        for n in (16, 17):
            cases.append((7, "chebwin", n, {"at": attenuation}, False))
            cases.append((8, "taylor", n, {"nbar": 16, "sll": attenuation}, False))
    for alpha in (0.0, 1.0):
        cases.append((10, "tukey", 16, {"alpha": alpha}, False))
    fixture_rows = []
    for family, name, n, params, normalize in cases:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if name == "kaiser" and n > 1:
                beta = params["beta"]
                values = []
                for i in range(n):
                    r = 2 * i / (n - 1) - 1
                    radius = math.sqrt(max(0.0, 1 - r * r))
                    exponent = -beta * (r * r / (1 + radius))
                    values.append(
                        math.exp(exponent + math.log(i0e(beta * radius)) - math.log(i0e(beta)))
                    )
            else:
                values = list(getattr(windows, name)(n, **params))
        if normalize and name == "kaiser":
            with mp.workdps(80):
                beta = mp.mpf(params["beta"])
                if n == 1:
                    exact = [mp.mpf(1)]
                else:
                    exact = [
                        mp.besseli(0, beta * mp.sqrt(1 - (mp.mpf(2 * i - (n - 1)) / (n - 1)) ** 2))
                        for i in range(n)
                    ]
                total = mp.fsum(exact)
                values = [float(value * n / total) for value in exact]
        elif normalize:
            mean = math.fsum(values) / n
            if mean == 0:
                continue
            values = [v / mean for v in values]
        fields = (
            family,
            n,
            int(normalize),
            params.get("beta", 6.0),
            params.get("at", params.get("sll", 40.0)),
            params.get("nbar", 4),
            params.get("alpha", 0.5),
        )
        fixture_rows.append(
            "  {"
            + ",".join(str(v) for v in fields)
            + ",{"
            + ",".join(format(v, ".17g") for v in values)
            + "}},"
        )
    extra = (
        "struct WindowReferenceCase {\n"
        "int family, length, normalized; double beta, attenuation; int nbar; double alpha;\n"
        "std::array<double,17> values;\n};\n"
        "inline constexpr WindowReferenceCase window_domain_reference[]{\n"
        + "\n".join(fixture_rows)
        + "\n};\n"
    )
    args.output.write_text(
        prefix + "\n".join(rows) + "\n}};\n" + extra + suffix.removeprefix("}};\n")
    )


if __name__ == "__main__":
    main()

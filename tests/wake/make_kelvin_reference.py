# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Generates the stored Kelvin reference data from the wake study's FP64 evaluator.

The wake study's spectral (polar-ray) evaluator
(examples/simulation/scenarios/maritime/wake-sar/study/kelvin_spectral.py) evaluates the continuous
parabolic Wigley hull (L = 100 m, Fn 0.3, k_max = pi/8) on:

  steady_w100_fn030_pi8      the four Kelvin cuts at 2 m (steady kernel, T -> infinity):
                             wake.kelvin.steady;
  steadyfar_w100_fn030_pi8   the transverse cut X = -5 L, |y| <= 250 m (steady):
                             the far-field check of wake.kelvin.reference;
  finite60_w100_fn030_pi8    the cut y = 0.5 L, X in [-3 L, 0] for a 60 s history (finite kernel,
                             dt 0.02 s, midpoint emission): the finite-history check of
                             wake.kelvin.reference.

Writes tests/wake/kelvin_data/kelvin_cuts.csv (case, cut, X, y, eta, eta_X, eta_y; X along the
heading from midship, y to port, m) and kelvin_cuts.provenance.json (generator and study module
SHA-256, parameters, Python/numpy/scipy versions, CSV SHA-256). numpy/scipy only, no GPU; at
most 8 workers.
Run in the development container from the repository root:

    python tests/wake/make_kelvin_reference.py --workers 8
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import scipy

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
STUDY = ROOT / "examples" / "simulation" / "scenarios" / "maritime" / "wake-sar" / "study"
sys.path.insert(0, str(STUDY))

import kelvin_spectral as ksp  # noqa: E402
import w0_common as wc  # noqa: E402

L = 100.0
FN = 0.3
KMAX = math.pi / 8.0
STUDY_MODULES = ("kelvin_spectral.py", "kelvin_green.py", "kelvin_steady.py", "w0_common.py")


def a2_points(h: float = 2.0):
    """The Kelvin cuts (same as kelvin_support.hpp kelvin_cuts(L, 2))."""
    rows = []
    for yc in (0.5, 1.0):
        for X in np.arange(-3.0 * L, 1e-9, h):
            rows.append((f"y={yc:g}L", float(X), yc * L))
    for xc in (-1.0, -2.0):
        for y in np.arange(0.0, 2.0 * L + 1e-9, h):
            rows.append((f"X={xc:g}L", xc * L, float(y)))
    return rows


def sha256(path: Path) -> str:
    """Hex SHA-256 digest of the file at path."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run_case(name, hull, speed_m_s, points, kernel, workers):
    """Evaluate eta and its slopes at the case's points; return the CSV rows and run info."""
    X = np.array([p[1] for p in points])
    y = np.array([p[2] for p in points])
    extra = {}
    if kernel["kind"] == "finite":
        # The study's settings for a finite history (kelvin_spectral.item_k4): the kernel's peaks
        # have width ~1/T in phi, so the kappa step and the alpha panels follow speed_m_s * T.
        T = (kernel["steps"] + kernel["delta"]) * kernel["dt"]
        extra = {
            "dkappa": 0.05 / (speed_m_s * T + hull.L),
            "extra_rate": KMAX * speed_m_s * T,
        }
    res, info = ksp.evaluate(
        hull, speed_m_s, KMAX, X, y, kernel, outputs=("eta", "ex", "ey"), workers=workers, **extra
    )
    rows = [
        (name, p[0], p[1], p[2], float(res["eta"][i]), float(res["ex"][i]), float(res["ey"][i]))
        for i, p in enumerate(points)
    ]
    return rows, info


def main() -> int:
    """Evaluate the Kelvin cases and write kelvin_cuts.csv with its provenance JSON."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out", type=Path, default=HERE / "kelvin_data")
    args = parser.parse_args()
    workers = min(args.workers, 8)
    hull = wc.wigley(L)
    U = FN * math.sqrt(wc.G * L)
    dt = 0.02
    steps = int(round(60.0 / dt)) - 1
    cases = [
        ("steady_w100_fn030_pi8", a2_points(), {"kind": "steady"}),
        (
            "steadyfar_w100_fn030_pi8",
            [("X=-5L", -5.0 * L, float(v)) for v in np.arange(-250.0, 250.0 + 1e-9, 2.0)],
            {"kind": "steady"},
        ),
        (
            "finite60_w100_fn030_pi8",
            [p for p in a2_points() if p[0] == "y=0.5L"],
            {"kind": "finite", "dt": dt, "delta": 1.0, "steps": steps},
        ),
    ]
    args.out.mkdir(parents=True, exist_ok=True)
    all_rows, infos = [], {}
    started = time.time()
    for name, points, kernel in cases:
        t0 = time.time()
        rows, info = run_case(name, hull, U, points, kernel, workers)
        all_rows += rows
        infos[name] = dict(info, kernel=kernel, points=len(points))
        print(f"{name}: {len(points)} points in {time.time() - t0:.1f} s", flush=True)
    csv_path = args.out / "kelvin_cuts.csv"
    with open(csv_path, "w", newline="") as handle:
        handle.write(
            "# Kelvin reference cuts from the wake study's FP64 evaluator; "
            "provenance in kelvin_cuts.provenance.json\n"
        )
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["case", "cut", "X", "y", "eta", "eta_X", "eta_y"])
        for row in all_rows:
            writer.writerow([row[0], row[1], *(repr(value) for value in row[2:7])])
    provenance = {
        "generator": "tests/wake/make_kelvin_reference.py",
        "generator_sha256": sha256(Path(__file__)),
        "study_modules": "examples/simulation/scenarios/maritime/wake-sar/study",
        "study_modules_sha256": {
            p.name: sha256(p) for p in sorted(STUDY.glob("*.py")) if p.name in STUDY_MODULES
        },
        "hull": "parabolic Wigley (continuous), L 100 m, B 10 m, T 6.25 m",
        "U_mps": U,
        "Fn": FN,
        "k_max_rad_m": KMAX,
        "g": wc.G,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "cases": infos,
        "csv_sha256": sha256(csv_path),
    }
    (args.out / "kelvin_cuts.provenance.json").write_text(
        json.dumps(provenance, indent=1, default=str) + "\n"
    )
    print(f"wrote {csv_path} in {time.time() - started:.1f} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

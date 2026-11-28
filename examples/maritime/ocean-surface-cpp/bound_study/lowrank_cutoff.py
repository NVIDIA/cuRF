# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The correction band cutoff kappa and the gradient method of the low-rank correction,
measured against a fixed selection rule.

For each study case, rank R = 8 and cutoff K = min(k_max, kappa k_p):
  - the expansion is built on the nodes with k <= K only; pairs with a mode above K keep
    the choppy kernel C;
  - the realized kernel is C + Delta_R inside the band and C outside; errors are against B
    over every pair (lowrank.py), the height and slope errors over pairs of ratio <= 4;
  - gradient method "spectral": three transforms per term and tile on a grid whose band
    edge is 0.6 of its Nyquist (the tile-field rule); "spline-phi": one transform per term
    and tile on a grid with the band edge at phi of its Nyquist, the gradient read as the
    derivative of the prefiltered cubic B-spline. Its relative derivative error eps(u)
    (u = k dx, RMS over the cell, 1-D, computed here) adds 4 sum Delta^2 v v (k_m^2 eps_m^2
    + k_n^2 eps_n^2) to the slope error (incoherent model).
The cost is reported as transform work per time, sum over tiles of transforms x N^2 log2 N^2,
relative to the full-grid method (three transforms on every tile's full grid). Run inside the
development container, on the GPU that CUDA_VISIBLE_DEVICES selects:

  python examples/maritime/ocean-surface-cpp/bound_study/lowrank_cutoff.py CASES_DIR OUTPUT_DIR
"""

import argparse
import json
import math
import sys
from pathlib import Path

import cupy as cp
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import budget  # noqa: E402
import lowrank  # noqa: E402

RANK = 8
KAPPAS = [4, 6, 8, 12, 16, 24, 32, math.inf]
PHIS = [0.3, 0.4, 0.5, 0.6]
SKEWNESS_FLOOR = 0.98
HEIGHT_CEILING = 0.06
SLOPE_CEILING = 0.02


def spline_derivative_error(u):
    """RMS over the cell of |f'/(i u e^{iux}) - 1| for the prefiltered cubic B-spline
    interpolant f of e^{iux} on unit-spaced nodes (1-D)."""
    if u == 0.0:
        return 0.0
    beta = 2.0 / 3.0 + math.cos(u) / 3.0
    t = (np.arange(256) + 0.5) / 256.0
    s = 1.0 - t
    # B-spline basis derivatives at taps -1, 0, +1, +2 (periodic_spline.hpp weights, d/dt).
    d = np.stack([-0.5 * s * s, (9.0 * t - 12.0) * t / 6.0 * 1.0, (-9.0 * t * t + 6.0 * t + 3.0) / 6.0, 0.5 * t * t])
    taps = np.exp(1j * u * np.array([-1.0, 0.0, 1.0, 2.0]))[:, None]
    derivative = (d * taps).sum(axis=0) / beta
    exact = 1j * u * np.exp(1j * u * t)
    return float(np.sqrt(np.mean(np.abs(derivative / exact - 1.0) ** 2)))


def grid_size(k_top, size_m, phi):
    """The smallest power-of-two N >= 16 with k_top <= phi * pi * N / L."""
    n = 16
    while k_top > phi * math.pi * n / size_m:
        n *= 2
    return n


def tile_work(tiles, k_cut, phi, transforms):
    """Transform work per term and the grids, over the tiles that hold part of the band."""
    work = 0.0
    grids = []
    points = 0
    for tile in tiles:
        if tile["k_lo_rad_m"] >= k_cut:
            grids.append(0)
            continue
        k_top = min(tile["k_hi_rad_m"], k_cut)
        n = grid_size(k_top, tile["size_m"], phi)
        grids.append(n)
        work += transforms * n * n * math.log2(n * n)
        points += n * n
    return work, grids, points


def case(meta, k_nodes, theta_nodes):
    p = meta["parameters"]
    sea = budget.Sea(p["hs_m"], p["tp_s"], p["gamma"], p["spreading_s_max"], p["direction_rad"])
    tiles = meta["plan"]["tiles"]
    segments = [(tiles[0]["k_lo_rad_m"], tiles[0]["k_hi_rad_m"], k_nodes, False)]
    if len(tiles) > 1:
        segments.append((tiles[-1]["k_lo_rad_m"], tiles[-1]["k_hi_rad_m"], k_nodes, True))
    grid = budget.nodes(sea, segments, theta_nodes)
    keep = grid["v"] > 1e-12 * grid["v"].max()
    kx, ky, v = (cp.asarray(grid[key][keep]) for key in ("kx", "ky", "v"))
    k = cp.hypot(kx, ky)
    sigma2 = float(v.sum())
    slope2 = float((v * k**2).sum())
    plus, minus, cplus, cminus, q2p, q2m, ratio = lowrank.kernels(kx, ky)
    vv = v[:, None] * v[None, :]
    near = ratio <= 4.0
    exact_kappa3 = float(6.0 * ((plus + minus) * vv).sum())
    exact_near = float(4.0 * (((plus**2 + minus**2) * vv)[near]).sum())
    weight = cp.sqrt(v)
    k_peak = sea.omega_p**2 / budget.GRAVITY
    k_max = tiles[-1]["k_hi_rad_m"]
    # The full-grid method: three transforms per term on every tile's full grid.
    prototype_work = sum(3 * t["n"] ** 2 * math.log2(t["n"] ** 2) for t in tiles)

    rows = []
    for kappa in KAPPAS:
        k_cut = min(k_max, kappa * k_peak) if math.isfinite(kappa) else k_max
        inside = k <= k_cut * (1 + 1e-12)
        index = cp.flatnonzero(inside)
        delta_plus = (plus - cplus)[cp.ix_(index, index)] * weight[index][:, None] * weight[index][None, :]
        delta_minus = (minus - cminus)[cp.ix_(index, index)] * weight[index][:, None] * weight[index][None, :]
        approx_plus = lowrank.truncate(delta_plus, RANK) / (weight[index][:, None] * weight[index][None, :])
        approx_minus = lowrank.truncate(delta_minus, RANK) / (weight[index][:, None] * weight[index][None, :])
        realized_plus = cplus.copy()
        realized_minus = cminus.copy()
        realized_plus[cp.ix_(index, index)] += approx_plus
        realized_minus[cp.ix_(index, index)] += approx_minus
        error_plus = realized_plus - plus
        error_minus = realized_minus - minus
        height = 4.0 * (error_plus**2 + error_minus**2) * vv
        slope = 4.0 * (error_plus**2 * q2p + error_minus**2 * q2m) * vv
        kappa3 = float(6.0 * ((realized_plus + realized_minus) * vv).sum())
        height_near = math.sqrt(float(height[near].sum()) / exact_near)
        slope_near = float(slope[near].sum())
        # The correction's own kernel, for the spline-gradient error model.
        correction = cp.zeros_like(plus)
        correction[cp.ix_(index, index)] = approx_plus**2 + approx_minus**2
        row = {"kappa": kappa, "k_cut_rad_m": k_cut, "nodes_in_band": int(index.size),
               "skewness_over_exact": kappa3 / exact_kappa3,
               "rms_error_r4_over_rms_eta2_r4": height_near, "methods": {}}
        work, grids, points = tile_work(tiles, k_cut, 0.6, 3)
        row["methods"]["spectral"] = {
            "slope_error_r4": math.sqrt(slope_near / slope2), "grids": grids,
            "relative_work": work / prototype_work, "transforms_per_time": 3 * 2 * RANK * sum(1 for g in grids if g),
            "resident_mib": 3 * 2 * RANK * points * 8 / 2**20}
        for phi in PHIS:
            work, grids, points = tile_work(tiles, k_cut, phi, 1)
            # u = k dx per node, dx of the grid of the node's tile.
            node_tile = cp.asarray(grid["fine"][keep]).astype(cp.int32) if len(tiles) > 1 else cp.zeros(v.size, dtype=cp.int32)
            spacing = []
            for tile_index, tile in enumerate(tiles):
                n = grids[tile_index] if grids[tile_index] else tile["n"]
                spacing.append(tile["size_m"] / n)
            dx = cp.asarray(spacing)[node_tile]
            u = cp.asnumpy(k * dx)
            eps = cp.asarray([spline_derivative_error(float(x)) for x in u])
            extra = 4.0 * correction * vv * ((k**2 * eps**2)[:, None] + (k**2 * eps**2)[None, :])
            slope_total = slope_near + float(extra[near].sum())
            row["methods"][f"spline-{phi}"] = {
                "slope_error_r4": math.sqrt(slope_total / slope2), "grids": grids,
                "relative_work": work / prototype_work, "transforms_per_time": 2 * RANK * sum(1 for g in grids if g),
                "resident_mib": 2 * RANK * points * 8 / 2**20}
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--k-nodes", type=int, default=64)
    parser.add_argument("--theta-nodes", type=int, default=64)
    args = parser.parse_args()
    if args.output_dir.exists():
        sys.exit(f"{args.output_dir} exists; choose a new output directory")
    args.output_dir.mkdir(parents=True)
    report = {"rank": RANK, "criteria": {"skewness_floor": SKEWNESS_FLOOR, "height_ceiling": HEIGHT_CEILING,
                                         "slope_ceiling": SLOPE_CEILING},
              "spline_derivative_error": {f"{u:.3f}": spline_derivative_error(u) for u in np.linspace(0.1, 0.6 * math.pi, 12)},
              "cases": {}}
    for meta_path in sorted(args.cases_dir.glob("*/meta.json")):
        name = meta_path.parent.name
        report["cases"][name] = case(json.loads(meta_path.read_text()), args.k_nodes, args.theta_nodes)
        cp.get_default_memory_pool().free_all_blocks()
        print(f"{name} done", flush=True)

    # The selection rule: the cheapest (kappa, method) that passes in every case.
    candidates = []
    first = next(iter(report["cases"].values()))
    for i, row in enumerate(first):
        for method in row["methods"]:
            passes = True
            work = 0.0
            for rows in report["cases"].values():
                r = rows[i]
                m = r["methods"][method]
                passes &= (r["skewness_over_exact"] >= SKEWNESS_FLOOR and
                           r["rms_error_r4_over_rms_eta2_r4"] <= HEIGHT_CEILING and
                           m["slope_error_r4"] <= SLOPE_CEILING)
                work = max(work, m["relative_work"])
            candidates.append({"kappa": row["kappa"], "method": method, "passes_all": bool(passes),
                               "worst_relative_work": work})
    report["candidates"] = candidates
    passing = [c for c in candidates if c["passes_all"]]
    report["selected"] = min(passing, key=lambda c: c["worst_relative_work"]) if passing else None
    (args.output_dir / "cutoff.json").write_text(json.dumps(report, indent=1, default=str))
    print("selected:", report["selected"])


if __name__ == "__main__":
    main()

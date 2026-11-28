# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound-wave coverage study, stage 1b: low-rank separable correction kernels.

The choppy geometry already gives every pair the kernel C (budget.py). A correction field
adds Delta = B - C. With the variance-weighted matrices M+- = W Delta+- W, W = diag(sqrt(v)),
symmetric, the eigen-expansion M = sum_r lambda_r u_r u_r^T truncated to R terms gives
  eta2_corr = Re sum_r lambda_r Z_r^2 + sum_r mu_r |Y_r|^2,
with Z_r = sum_m u_r(m) / sqrt(v_m) A_m e^(i k_m . x): one complex field (one FFT) per term,
squared pointwise. The truncation's mean-square height error is 4 ||M - M_R||_F^2 exactly.
This script reports, against the exact second order, the height error over pairs of ratio
<= 4, the slope error over the same pairs, and the skewness, for R terms of each kernel, on a
coarser quadrature than budget.py so that the matrices fit on one GPU. Run inside the
development container, on the GPU that CUDA_VISIBLE_DEVICES selects:

  python examples/maritime/ocean-surface-cpp/bound_study/lowrank.py CASES_DIR OUTPUT_DIR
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

RANKS = [2, 4, 8, 16, 32, 64, 128]
CASES = ["2km-sea3", "2km-sea5", "10km-sea3", "10km-sea5", "10km-sea7", "20km-sea3",
         "20km-sea5", "10km-sea1"]


def kernels(kx, ky):
    """Exact B+-, choppy C+- and |k_m +- k_n|^2 on every node pair, on the GPU."""
    mx, my = kx[:, None], ky[:, None]
    nx, ny = kx[None, :], ky[None, :]
    m, n = cp.hypot(mx, my), cp.hypot(nx, ny)
    s, r = cp.sqrt(m), cp.sqrt(n)
    dot = mx * nx + my * ny
    root = cp.sqrt(m * n)
    sum_mag = cp.hypot(mx + nx, my + ny)
    diff_mag = cp.hypot(mx - nx, my - ny)
    dplus = 2.0 * (s + r) ** 2 * (dot - m * n) / ((s + r) ** 2 - sum_mag)
    plus = 0.25 * ((dplus - (dot - m * n)) / root + m + n)
    same = (mx == nx) & (my == ny)
    denominator = cp.where(same, 1.0, (s - r) ** 2 - diff_mag)
    dminus = 2.0 * (s - r) ** 2 * (dot + m * n) / denominator
    minus = cp.where(same, 0.0, 0.25 * ((dminus - (dot + m * n)) / root + m + n))
    choppy = 0.25 * dot * (1.0 / m + 1.0 / n)
    ratio = cp.maximum(m, n) / cp.minimum(m, n)
    return plus, minus, choppy, -choppy, sum_mag**2, diff_mag**2, ratio


def truncate(matrix, rank):
    """The rank-R truncation of a symmetric matrix by eigenvalue magnitude."""
    values, vectors = cp.linalg.eigh(matrix)
    order = cp.argsort(-cp.abs(values))[:rank]
    return (vectors[:, order] * values[order]) @ vectors[:, order].T


def case_lowrank(meta, k_nodes, theta_nodes):
    p = meta["parameters"]
    sea = budget.Sea(p["hs_m"], p["tp_s"], p["gamma"], p["spreading_s_max"], p["direction_rad"])
    tiles = meta["plan"]["tiles"]
    segments = [(tiles[0]["k_lo_rad_m"], tiles[0]["k_hi_rad_m"], k_nodes, False)]
    if len(tiles) > 1:
        segments.append((tiles[-1]["k_lo_rad_m"], tiles[-1]["k_hi_rad_m"], k_nodes, True))
    grid = budget.nodes(sea, segments, theta_nodes)
    keep = grid["v"] > 1e-12 * grid["v"].max()  # nodes with no energy carry no pairs
    kx, ky, v = (cp.asarray(grid[key][keep]) for key in ("kx", "ky", "v"))
    sigma2 = float(v.sum())
    slope2 = float((v * (kx**2 + ky**2)).sum())
    plus, minus, cplus, cminus, q2p, q2m, ratio = kernels(kx, ky)
    vv = v[:, None] * v[None, :]
    near = ratio <= 4.0
    weight = cp.sqrt(v)
    exact_kappa3 = float(6.0 * ((plus + minus) * vv).sum())
    exact_near = float(4.0 * (((plus**2 + minus**2) * vv)[near]).sum())
    result = {"nodes": int(v.size), "exact_skewness": exact_kappa3 / sigma2**1.5, "ranks": {}}
    delta_plus = (plus - cplus) * weight[:, None] * weight[None, :]
    delta_minus = (minus - cminus) * weight[:, None] * weight[None, :]
    for rank in RANKS + [None]:
        if rank is None:
            approx_plus, approx_minus = delta_plus, delta_minus
        else:
            approx_plus, approx_minus = truncate(delta_plus, rank), truncate(delta_minus, rank)
        # Realized kernels R = C + Delta_R; errors against B.
        error_plus = (delta_plus - approx_plus) / (weight[:, None] * weight[None, :])
        error_minus = (delta_minus - approx_minus) / (weight[:, None] * weight[None, :])
        height = 4.0 * (error_plus**2 + error_minus**2) * vv
        slope = 4.0 * (error_plus**2 * q2p + error_minus**2 * q2m) * vv
        realized_plus = cplus + approx_plus / (weight[:, None] * weight[None, :])
        realized_minus = cminus + approx_minus / (weight[:, None] * weight[None, :])
        kappa3 = float(6.0 * ((realized_plus + realized_minus) * vv).sum())
        result["ranks"]["all" if rank is None else str(rank)] = {
            "skewness_over_exact": kappa3 / exact_kappa3,
            "rms_error_r4_over_rms_eta2_r4": math.sqrt(float(height[near].sum()) / exact_near),
            "rms_slope_error_r4_over_rms_slope1": math.sqrt(float(slope[near].sum()) / slope2),
            "rms_error_all_over_sigma": math.sqrt(float(height.sum()) / sigma2),
        }
    # The choppy geometry alone, for reference.
    height = 4.0 * ((plus - cplus) ** 2 + (minus - cminus) ** 2) * vv
    slope = 4.0 * ((plus - cplus) ** 2 * q2p + (minus - cminus) ** 2 * q2m) * vv
    result["choppy_only"] = {
        "skewness_over_exact": 0.0,
        "rms_error_r4_over_rms_eta2_r4": math.sqrt(float(height[near].sum()) / exact_near),
        "rms_slope_error_r4_over_rms_slope1": math.sqrt(float(slope[near].sum()) / slope2),
    }
    return result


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
    report = {"k_nodes": args.k_nodes, "theta_nodes": args.theta_nodes, "cases": {}}
    for name in CASES:
        meta = json.loads((args.cases_dir / name / "meta.json").read_text())
        base = case_lowrank(meta, args.k_nodes, args.theta_nodes)
        refined = case_lowrank(meta, int(1.5 * args.k_nodes), int(1.5 * args.theta_nodes))
        report["cases"][name] = {"base": base, "refined": refined}
        cells = [f"R{r}: skew {base['ranks'][r]['skewness_over_exact']:.2f} "
                 f"err {base['ranks'][r]['rms_error_r4_over_rms_eta2_r4']:.2f} "
                 f"slope {100 * base['ranks'][r]['rms_slope_error_r4_over_rms_slope1']:.1f}%"
                 for r in ("8", "16", "32", "64", "all")]
        print(f"{name} ({base['nodes']} nodes): " + "; ".join(cells), flush=True)
        drift = max(abs(base["ranks"][r][key] - refined["ranks"][r][key])
                    for r in base["ranks"] for key in base["ranks"][r])
        print(f"  largest change on the 1.5x quadrature: {drift:.4f}", flush=True)
        cp.get_default_memory_pool().free_all_blocks()
    (args.output_dir / "lowrank.json").write_text(json.dumps(report, indent=1))
    print(f"low-rank results written to {args.output_dir}")


if __name__ == "__main__":
    main()

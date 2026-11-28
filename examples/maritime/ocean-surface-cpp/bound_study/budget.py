# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Bound-wave coverage study, stage 1: the ensemble budget of the second-order surface.

Every pair of free modes gets some second-order kernel from the composed surface
(z = eta1 + eta2 + c D_P . grad eta1_P at a = x - c D):
  - pair-set pairs with the sum target on the coarse grid: the exact kernels B+-;
  - pair-set sums beyond the coarse grid: 0 (eta2 drops them, the compensation removes them);
  - every other pair: the choppy kernel of -c D . grad eta1,
        C+ = (k_m . k_n)(1/|k_m| + 1/|k_n|) / 4,  C- = -C+  (c = 1).
Options change which pairs get which kernel; the collinear FFT kernel is
  F+ = (|k_m| + |k_n|) / 4,  F- = -|k_m - k_n| / 4.
For independent Gaussian modes of variance v, over ordered pairs, a
realized kernel R has the mean-square error 4 sum (R+ - B+)^2 v v + 4 sum (R- - B-)^2 v v
against the exact second-order elevation, |k_m +- k_n|^2 times that for the slope, and the
third cumulant 6 sum (R+ + R-) v v. The sums are a polar midpoint quadrature of the expected
spectrum on the GPU. The pair set is the expected set of bins whose realized |h0|^2
(exponentially scattered about Phi) ranks in the top max_modes. The spectrum and the kernels
are written here independently of the plugin. Run inside the development container, on the
GPU that CUDA_VISIBLE_DEVICES selects:

  python examples/maritime/ocean-surface-cpp/bound_study/budget.py CASES_DIR OUTPUT_DIR
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import cupy as cp
import numpy as np
from scipy import integrate, optimize, special

GRAVITY = 9.80665
ENERGY_FRACTION = 0.995
# Options: realized kernel per pair class (see KERNEL_SOURCE).
OPTIONS = ["choppy_only", "pair_set", "pair_set_padded", "difference_coarse",
           "difference_all", "hybrid_coarse", "fft_coarse", "block_coarse"]
OPTION_TEXT = {
    "choppy_only": "second order off: choppy kernel everywhere",
    "pair_set": "now / option 1: exact on the pair set (sums on the coarse grid), choppy elsewhere",
    "pair_set_padded": "pair_set with the sum targets beyond the coarse grid kept",
    "difference_coarse": "pair_set_padded; other coarse pairs keep the choppy sum kernel and get "
                         "the FFT difference kernel",
    "difference_all": "difference_coarse plus the FFT difference kernel on fine-fine pairs",
    "hybrid_coarse": "option 3 hybrid: pair_set_padded, FFT sum and difference kernels on the "
                     "other coarse pairs",
    "fft_coarse": "option 3 alone: FFT kernels on every coarse pair, no gather",
    "block_coarse": "pair_set_padded; other coarse pairs get the exact kernel at the centers of "
                    "their (log k, theta) blocks, a sum of block-pair field products",
}
CLASSES = ["PP", "PR", "RR", "CF", "FF", "PP-out"]
# E: height error, EG: slope error, K: kappa3; _r2 and _r4: only pairs whose wavenumber ratio
# is at most 2 or 4, where the Eulerian expansion is the right reference (short waves riding
# long waves are the choppy geometry's regime).
PER_OPTION = ["E+", "E-", "EG+", "EG-", "K", "E_r2", "EG_r2", "E_r4", "EG_r4"]
TRUTH = ["V", "G", "K", "V_r2", "G_r2", "V_r4", "G_r4"]
SLOTS = len(OPTIONS) * len(PER_OPTION) + len(TRUTH) + 2 * len(CLASSES)

KERNEL_SOURCE = r"""
// Deep-water B+ and B- in the raw Forristall (2000) form (bound_kernels.hpp header comment).
__device__ void exact_kernels(double kmx, double kmy, double knx, double kny, double* plus,
                              double* minus) {
  const double m = hypot(kmx, kmy), n = hypot(knx, kny);
  if (m == 0.0 || n == 0.0) { *plus = 0.0; *minus = 0.0; return; }
  const double s = sqrt(m), r = sqrt(n), dot = kmx * knx + kmy * kny;
  const double root = sqrt(m * n);
  const double sum_mag = hypot(kmx + knx, kmy + kny);
  const double diff_mag = hypot(kmx - knx, kmy - kny);
  const double dplus = 2.0 * (s + r) * (s + r) * (dot - m * n) / ((s + r) * (s + r) - sum_mag);
  *plus = 0.25 * ((dplus - (dot - m * n)) / root + m + n);
  if (kmx == knx && kmy == kny) { *minus = 0.0; return; }
  const double dminus = 2.0 * (s - r) * (s - r) * (dot + m * n) / ((s - r) * (s - r) - diff_mag);
  *minus = 0.25 * ((dminus - (dot + m * n)) / root + m + n);
}

extern "C" __global__ void kernel_values(const double* kx1, const double* ky1, const double* kx2,
                                         const double* ky2, int count, double* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  double plus, minus;
  exact_kernels(kx1[i], ky1[i], kx2[i], ky2[i], &plus, &minus);
  const double m = hypot(kx1[i], ky1[i]), n = hypot(kx2[i], ky2[i]);
  const double dot = kx1[i] * kx2[i] + ky1[i] * ky2[i];
  const double choppy = 0.25 * dot * (1.0 / m + 1.0 / n);
  out[6 * i + 0] = plus;
  out[6 * i + 1] = minus;
  out[6 * i + 2] = 0.25 * (m + n);
  out[6 * i + 3] = -0.25 * hypot(kx1[i] - kx2[i], ky1[i] - ky2[i]);
  out[6 * i + 4] = choppy;
  out[6 * i + 5] = -choppy;
}

// Realized kernels of each option (OPTIONS) for a pair class: 0 PP, 1 PR, 2 RR, 3 CF, 4 FF;
// out = the sum target lies beyond the coarse grid. b exact, f FFT, c choppy.
__device__ void realized(int option, int pair_class, bool out, double bp, double bm, double fp,
                         double fm, double cp, double cm, double xp, double xm, double* rp,
                         double* rm) {
  *rp = cp;
  *rm = cm;
  if (option == 0 || pair_class == 3) return;
  if (pair_class == 0) {
    if (option == 6) { *rp = fp; *rm = fm; return; }
    *rp = (option == 1 && out) ? 0.0 : bp;
    *rm = bm;
    return;
  }
  if (pair_class == 4) {
    if (option == 4) *rm = fm;
    return;
  }
  // PR and RR.
  if (option == 3 || option == 4) *rm = fm;
  if (option == 5 || option == 6) { *rp = fp; *rm = fm; }
  if (option == 7) { *rp = xp; *rm = xm; }
}

// One thread per mode m, summing over every n into out[m][slot]. vp, vr: the expected pair-set
// and rest parts of a coarse node's variance; vf: a fine node's variance.
// bx, by: the center of each node's block.
extern "C" __global__ void budget(const double* kx, const double* ky, const double* vp,
                                  const double* vr, const double* vf, const double* bx,
                                  const double* by, int count, double grid_edge, double* out) {
  const int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= count) return;
  double acc[SLOTS];
  for (int i = 0; i < SLOTS; ++i) acc[i] = 0.0;
  const double mx = kx[m], my = ky[m];
  const double pm = vp[m], rm_ = vr[m], fm_ = vf[m], cm_ = pm + rm_;
  const double km = hypot(mx, my);
  for (int n = 0; n < count; ++n) {
    const double nx = kx[n], ny = ky[n];
    const double pn = vp[n], rn = vr[n], fn = vf[n], cn = pn + rn;
    double w[5];
    w[0] = pm * pn;
    w[1] = pm * rn + rm_ * pn;
    w[2] = rm_ * rn;
    w[3] = cm_ * fn + fm_ * cn;
    w[4] = fm_ * fn;
    const double total = w[0] + w[1] + w[2] + w[3] + w[4];
    if (total == 0.0) continue;
    double bp, bm;
    exact_kernels(mx, my, nx, ny, &bp, &bm);
    const double kn = hypot(nx, ny);
    const double sx = mx + nx, sy = my + ny, dx = mx - nx, dy = my - ny;
    const double q2p = sx * sx + sy * sy, q2m = dx * dx + dy * dy;
    const bool out_of_grid = sqrt(q2p) > grid_edge;
    const double fp = 0.25 * (km + kn), fmk = -0.25 * sqrt(q2m);
    const double cp = (km == 0.0 || kn == 0.0) ? 0.0 : 0.25 * (mx * nx + my * ny) * (1.0 / km + 1.0 / kn);
    const double cmk = -cp;
    double xp = 0.0, xm = 0.0;
    if (w[1] != 0.0 || w[2] != 0.0) exact_kernels(bx[m], by[m], bx[n], by[n], &xp, &xm);
    const double ratio = km > kn ? km / kn : kn / km;
    const double r2 = ratio <= 2.0 ? 1.0 : 0.0, r4 = ratio <= 4.0 ? 1.0 : 0.0;
    int slot = 0;
    for (int option = 0; option < NOPTIONS; ++option, slot += 9) {
      for (int c = 0; c < 5; ++c) {
        if (w[c] == 0.0) continue;
        double rp, rmk;
        realized(option, c, out_of_grid, bp, bm, fp, fmk, cp, cmk, xp, xm, &rp, &rmk);
        const double ep = rp - bp, em = rmk - bm;
        const double height = 4.0 * (ep * ep + em * em) * w[c];
        const double slope = 4.0 * (ep * ep * q2p + em * em * q2m) * w[c];
        acc[slot + 0] += 4.0 * ep * ep * w[c];
        acc[slot + 1] += 4.0 * em * em * w[c];
        acc[slot + 2] += 4.0 * ep * ep * q2p * w[c];
        acc[slot + 3] += 4.0 * em * em * q2m * w[c];
        acc[slot + 4] += 6.0 * (rp + rmk) * w[c];
        acc[slot + 5] += r2 * height;
        acc[slot + 6] += r2 * slope;
        acc[slot + 7] += r4 * height;
        acc[slot + 8] += r4 * slope;
      }
    }
    acc[slot + 0] += 4.0 * (bp * bp + bm * bm) * total;
    acc[slot + 1] += 4.0 * (bp * bp * q2p + bm * bm * q2m) * total;
    acc[slot + 2] += 6.0 * (bp + bm) * total;
    const double exact_height = 4.0 * (bp * bp + bm * bm) * total;
    const double exact_slope = 4.0 * (bp * bp * q2p + bm * bm * q2m) * total;
    acc[slot + 3] += r2 * exact_height;
    acc[slot + 4] += r2 * exact_slope;
    acc[slot + 5] += r4 * exact_height;
    acc[slot + 6] += r4 * exact_slope;
    slot += 7;
    for (int c = 0; c < 5; ++c) {
      const int target = (c == 0 && out_of_grid) ? 5 : c;
      acc[slot + target] += 4.0 * (bp * bp + bm * bm) * w[c];
      acc[slot + 6 + target] += 6.0 * (bp + bm) * w[c];
    }
  }
  for (int i = 0; i < SLOTS; ++i) out[static_cast<long long>(m) * SLOTS + i] = acc[i];
}
""".replace("NOPTIONS", str(len(OPTIONS))).replace("SLOTS", str(SLOTS))

_module = cp.RawModule(code=KERNEL_SOURCE, options=("--std=c++17",))
_budget = _module.get_function("budget")
_kernel_values = _module.get_function("kernel_values")


class Sea:
    """JONSWAP with cos-2s spreading, normalized to hs^2 / 16."""

    def __init__(self, hs_m, tp_s, gamma, s_max, direction_rad):
        self.hs_m, self.gamma, self.s_max, self.direction_rad = hs_m, gamma, s_max, direction_rad
        self.omega_p = 2.0 * math.pi / tp_s
        self.scale = 1.0
        self.scale = (hs_m * hs_m / 16.0) / self.frequency_integral(1e-6 * self.omega_p, math.inf)

    def _shape(self, omega):
        if omega <= 0.0:
            return 0.0
        exponent = -1.25 * (self.omega_p / omega) ** 4
        if exponent < -700.0:
            return 0.0
        sigma = 0.07 if omega <= self.omega_p else 0.09
        peak = math.exp(-((omega - self.omega_p) ** 2) / (2.0 * sigma**2 * self.omega_p**2))
        return omega**-5 * math.exp(exponent) * self.gamma**peak

    def frequency(self, omega):
        """S(omega), m^2 s, vectorized over numpy arrays."""
        omega = np.asarray(omega, dtype=np.float64)
        sigma = np.where(omega <= self.omega_p, 0.07, 0.09)
        peak = np.exp(-((omega - self.omega_p) ** 2) / (2.0 * sigma**2 * self.omega_p**2))
        exponent = np.maximum(-1.25 * (self.omega_p / omega) ** 4, -745.0)
        return self.scale * omega**-5 * np.exp(exponent) * self.gamma**peak

    def frequency_integral(self, omega_low, omega_high):
        parts = [omega_low, omega_high]
        if omega_low < self.omega_p < omega_high:
            parts = [omega_low, self.omega_p, omega_high]
        return sum(integrate.quad(self._shape, a, b, limit=500, epsabs=0.0, epsrel=1e-12)[0]
                   for a, b in zip(parts[:-1], parts[1:])) * self.scale

    def spreading(self, omega, theta):
        """D(theta; omega) = G(s) cos^(2s)((theta - theta0) / 2), 1/rad, with
        G(s) = Gamma(s + 1) / (2 sqrt(pi) Gamma(s + 1/2)) so that D integrates to 1."""
        x = np.asarray(omega, dtype=np.float64) / self.omega_p
        s = np.where(x <= 1.0, self.s_max * x**5, self.s_max * x**-2.5)
        log_g = special.gammaln(s + 1.0) - math.log(2.0 * math.sqrt(math.pi)) - \
            special.gammaln(s + 0.5)
        c = np.abs(np.cos(0.5 * (theta - self.direction_rad)))
        with np.errstate(divide="ignore"):
            log_c = np.where(c > 0.0, np.log(c), -np.inf)
        return np.exp(log_g + 2.0 * s * log_c)


def nodes(sea, segments, theta_count, single_direction=False):
    """Polar midpoint nodes, log-spaced in k per segment (k_low, k_high, k count, fine),
    uniform in theta. Returns kx, ky, variance v (m^2), density Phi (m^4), area (rad^2/m^2)
    and a fine flag per node."""
    columns = {key: [] for key in ("kx", "ky", "v", "phi", "area", "fine")}
    if single_direction:
        theta, dtheta = np.array([sea.direction_rad]), np.array([1.0])
    else:
        step = 2.0 * math.pi / theta_count
        theta = sea.direction_rad - math.pi + (np.arange(theta_count) + 0.5) * step
        dtheta = np.full(theta_count, step)
    for k_low, k_high, k_count, fine in segments:
        edges = np.geomspace(k_low, k_high, k_count + 1)
        k, dk = 0.5 * (edges[:-1] + edges[1:]), np.diff(edges)
        kk, tt = np.meshgrid(k, theta, indexing="ij")
        dkk, dtt = np.meshgrid(dk, dtheta, indexing="ij")
        omega = np.sqrt(GRAVITY * kk)
        spread = np.ones_like(kk) if single_direction else sea.spreading(omega, tt)
        polar = sea.frequency(omega) * spread * (0.5 * np.sqrt(GRAVITY / kk))  # per dk dtheta
        columns["kx"].append((kk * np.cos(tt)).ravel())
        columns["ky"].append((kk * np.sin(tt)).ravel())
        columns["v"].append((polar * dkk * dtt).ravel())
        columns["phi"].append((polar / kk).ravel())
        columns["area"].append((kk * dkk * dtt).ravel())
        columns["fine"].append(np.full(kk.size, fine))
    return {key: np.concatenate(value) for key, value in columns.items()}


def pair_set_parts(grid, coarse_step, mode_limit):
    """Expected pair-set part of each coarse node's variance. A bin's realized power is
    Phi * dk^2 * e / 2 with e ~ Exp(1); the code keeps the bins above a power threshold tau
    (in units of Phi), so a node keeps the fraction g(u) = (1 + u) e^-u of its variance with
    u = tau / Phi, and holds area / dk^2 * e^-u kept bins. tau is the larger of the
    threshold for mode_limit bins and the threshold for ENERGY_FRACTION of the coarse energy.
    Returns (vp, vr, expected captured fraction)."""
    coarse = ~grid["fine"]
    phi, v, area = grid["phi"][coarse], grid["v"][coarse], grid["area"][coarse]
    total = v.sum()
    positive = phi > 0.0

    def kept(tau):
        u = np.where(positive, tau / np.where(positive, phi, 1.0), np.inf)
        return u

    def count_excess(log_tau):
        return (area * np.exp(-kept(math.exp(log_tau)))).sum() / coarse_step**2 - mode_limit

    def energy_excess(log_tau):
        u = kept(math.exp(log_tau))
        return (v * (1.0 + u) * np.exp(-u)).sum() - ENERGY_FRACTION * total

    low, high = math.log(phi[positive].max()) - 60.0, math.log(phi[positive].max()) + 5.0
    def threshold(excess):
        # 0 when the limit does not bind even with every bin kept.
        if excess(low) <= 0.0:
            return 0.0
        return math.exp(optimize.brentq(excess, low, high, xtol=1e-12))

    tau = max(threshold(count_excess), threshold(energy_excess))
    u = kept(tau)
    fraction = (1.0 + u) * np.exp(-u)
    vp = np.zeros_like(grid["v"])
    vr = np.zeros_like(grid["v"])
    vp[coarse] = v * fraction
    vr[coarse] = v * (1.0 - fraction)
    return vp, vr, vp.sum() / total


def block_centers(grid, k_low, direction_rad, block):
    """The center of each node's block of width block in log k and in theta."""
    k = np.hypot(grid["kx"], grid["ky"])
    theta = np.arctan2(grid["ky"], grid["kx"])
    log_index = np.floor(np.log(k / k_low) / block)
    relative = np.mod(theta - direction_rad + math.pi, 2.0 * math.pi)
    theta_index = np.floor(relative / block)
    center_k = k_low * np.exp((log_index + 0.5) * block)
    center_theta = direction_rad - math.pi + np.minimum((theta_index + 0.5) * block, 2.0 * math.pi)
    return center_k * np.cos(center_theta), center_k * np.sin(center_theta)


def run_budget(grid, vp, vr, grid_edge, centers=None):
    count = grid["kx"].size
    vf = np.where(grid["fine"], grid["v"], 0.0)
    if centers is None:
        centers = (grid["kx"], grid["ky"])
    arrays = [cp.asarray(np.ascontiguousarray(a, dtype=np.float64))
              for a in (grid["kx"], grid["ky"], vp, vr, vf, centers[0], centers[1])]
    out = cp.zeros((count, SLOTS), dtype=cp.float64)
    threads = 128
    _budget(((count + threads - 1) // threads,), (threads,),
            (*arrays, np.int32(count), np.float64(grid_edge), out))
    return cp.asnumpy(out.sum(axis=0))


def kernel_pairs(k1, k2):
    """Rows of (B+, B-, F+, F-, C+, C-) for wavevector pairs."""
    k1, k2 = np.asarray(k1, float), np.asarray(k2, float)
    count = k1.shape[0]
    args = [cp.asarray(np.ascontiguousarray(a)) for a in (k1[:, 0], k1[:, 1], k2[:, 0], k2[:, 1])]
    out = cp.zeros((count, 6))
    _kernel_values(((count + 127) // 128,), (128,), (*args, np.int32(count), out))
    return cp.asnumpy(out)


def summarize(sums, sigma2, slope2, block_sums=None):
    """Per option: RMS error of eta2 and of its slope against the exact second order, and the
    skewness; the exact second order and the share of each pair class."""
    truth_at = len(OPTIONS) * len(PER_OPTION)
    variance, slope, kappa3, v_r2, g_r2, v_r4, g_r4 = sums[truth_at:truth_at + len(TRUTH)]
    class_at = truth_at + len(TRUTH)
    class_v = sums[class_at:class_at + len(CLASSES)]
    class_k = sums[class_at + len(CLASSES):class_at + 2 * len(CLASSES)]
    sigma = math.sqrt(sigma2)
    result = {"exact": {"rms_eta2_m": math.sqrt(variance), "rms_eta2_over_sigma": math.sqrt(variance) / sigma,
                        "rms_slope2_over_rms_slope1": math.sqrt(slope / slope2),
                        "rms_eta2_r2_over_sigma": math.sqrt(v_r2) / sigma,
                        "rms_eta2_r4_over_sigma": math.sqrt(v_r4) / sigma,
                        "rms_slope2_r2_over_rms_slope1": math.sqrt(g_r2 / slope2),
                        "rms_slope2_r4_over_rms_slope1": math.sqrt(g_r4 / slope2),
                        "skewness": kappa3 / sigma**3,
                        "variance_share": dict(zip(CLASSES, (class_v / variance).tolist())),
                        "kappa3_share": dict(zip(CLASSES, (class_k / kappa3).tolist()))},
              "options": {}}
    for index, option in enumerate(OPTIONS):
        source = block_sums if (option.startswith("block") and block_sums is not None) else sums
        e = source[index * len(PER_OPTION):(index + 1) * len(PER_OPTION)]
        error, slope_error = e[0] + e[1], e[2] + e[3]
        result["options"][option] = {
            "rms_error_m": math.sqrt(error),
            "rms_error_over_sigma": math.sqrt(error) / sigma,
            "rms_error_over_rms_eta2": math.sqrt(error / variance),
            "rms_slope_error_over_rms_slope1": math.sqrt(slope_error / slope2),
            "skewness": e[4] / sigma**3,
            "skewness_over_exact": e[4] / kappa3,
            "rms_error_r2_over_rms_eta2_r2": math.sqrt(e[5] / v_r2),
            "rms_error_r4_over_rms_eta2_r4": math.sqrt(e[7] / v_r4),
            "rms_slope_error_r2_over_rms_slope1": math.sqrt(e[6] / slope2),
            "rms_slope_error_r4_over_rms_slope1": math.sqrt(e[8] / slope2),
        }
    return result


def case_budget(meta, k_nodes, theta_count, mode_limits, blocks=(0.2, 0.1, 0.05)):
    p = meta["parameters"]
    sea = Sea(p["hs_m"], p["tp_s"], p["gamma"], p["spreading_s_max"], p["direction_rad"])
    tiles = meta["plan"]["tiles"]
    coarse, fine = tiles[0], tiles[-1]
    segments = [(coarse["k_lo_rad_m"], coarse["k_hi_rad_m"], k_nodes, False)]
    if len(tiles) > 1:
        segments.append((fine["k_lo_rad_m"], fine["k_hi_rad_m"], k_nodes, True))
    grid = nodes(sea, segments, theta_count)
    step = 2.0 * math.pi / coarse["size_m"]
    sigma2 = grid["v"].sum()
    slope2 = (grid["v"] * (grid["kx"] ** 2 + grid["ky"] ** 2)).sum()
    coarse_v = grid["v"][~grid["fine"]].sum()
    out = {"sigma2_m2": sigma2, "coarse_share_of_sigma2": coarse_v / sigma2,
           "band_integral_m2": sea.frequency_integral(math.sqrt(GRAVITY * segments[0][0]),
                                                      math.sqrt(GRAVITY * segments[-1][1])),
           "by_mode_limit": {}}
    for limit in mode_limits:
        vp, vr, captured = pair_set_parts(grid, step, limit)
        sums = run_budget(grid, vp, vr, coarse["k_hi_rad_m"])
        summary = summarize(sums, sigma2, slope2)
        summary["expected_captured_fraction"] = captured
        for block in blocks:
            centers = block_centers(grid, coarse["k_lo_rad_m"], p["direction_rad"], block)
            block_sums = run_budget(grid, vp, vr, coarse["k_hi_rad_m"], centers)
            summary["options"][f"block_coarse_{block:g}"] = \
                summarize(block_sums, sigma2, slope2, block_sums)["options"]["block_coarse"]
        del summary["options"]["block_coarse"]
        out["by_mode_limit"][str(limit)] = summary
    return out


def flatten(summary):
    """Every reported number of one mode limit, keyed by path, for S6."""
    flat = {}

    def walk(prefix, value):
        if isinstance(value, dict):
            for key, inner in value.items():
                walk(f"{prefix}/{key}", inner)
        else:
            flat[prefix] = value

    walk("", summary)
    return flat


def checks(cases_dir, k_nodes, theta_count):
    """Checks S1-S4 of the study; S5 and S6 come from the case runs."""
    results = []
    # S3: B+(k, k) = k / 2, B-(k, k) = 0; collinear B+ = (m + n) / 4, B- = -|m - n| / 4; the
    # choppy kernel gives Stokes for one wave, C+(k, k) = k / 2.
    rng = np.random.default_rng(3)
    k = rng.uniform(0.01, 5.0, 64)
    angle = rng.uniform(-math.pi, math.pi, 64)
    vec = np.stack([k * np.cos(angle), k * np.sin(angle)], axis=1)
    same = kernel_pairs(vec, vec)
    worst = max(np.max(np.abs(same[:, 0] - k / 2) / (k / 2)), np.max(np.abs(same[:, 1])),
                np.max(np.abs(same[:, 4] - k / 2) / (k / 2)))
    k2 = rng.uniform(0.01, 5.0, 64)
    vec2 = np.stack([k2 * np.cos(angle), k2 * np.sin(angle)], axis=1)
    pair = kernel_pairs(vec, vec2)
    worst = max(worst, np.max(np.abs(pair[:, 0] - (k + k2) / 4) / ((k + k2) / 4)),
                np.max(np.abs(pair[:, 1] + np.abs(k - k2) / 4) / (np.abs(k - k2) / 4)),
                np.max(np.abs(pair[:, 0] - pair[:, 2]) / pair[:, 2]),
                np.max(np.abs(pair[:, 1] - pair[:, 3]) / np.abs(pair[:, 3])))
    results.append(("S3 kernel limits, worst relative error", worst, 1e-12, worst <= 1e-12))

    meta = json.loads((cases_dir / "10km-sea5" / "meta.json").read_text())
    p = meta["parameters"]
    sea = Sea(p["hs_m"], p["tp_s"], p["gamma"], p["spreading_s_max"], p["direction_rad"])
    # S1: the full-range quadrature against hs^2 / 16, and the band against a 1-D integral.
    k_p = sea.omega_p**2 / GRAVITY
    full = nodes(sea, [(1e-3 * k_p, 1e3 * k_p, 4 * k_nodes, False)], theta_count)
    error = abs(full["v"].sum() / (p["hs_m"] ** 2 / 16.0) - 1.0)
    results.append(("S1 quadrature m0 / (hs^2 / 16) - 1", error, 2e-3, error <= 2e-3))
    tiles = meta["plan"]["tiles"]
    band = nodes(sea, [(tiles[0]["k_lo_rad_m"], tiles[-1]["k_hi_rad_m"], 2 * k_nodes, False)],
                 theta_count)
    band_1d = sea.frequency_integral(math.sqrt(GRAVITY * tiles[0]["k_lo_rad_m"]),
                                     math.sqrt(GRAVITY * tiles[-1]["k_hi_rad_m"]))
    error = abs(band["v"].sum() / band_1d - 1.0)
    results.append(("S1 band quadrature / 1-D integral - 1", error, 2e-3, error <= 2e-3))

    # S2: a narrow sea about k_p = 0.1, relative widths 1e-3 in k and theta, all pair set.
    narrow_k, width, sigma = 0.1, 1e-3, 0.5
    kk = narrow_k * (1.0 + width * np.linspace(-3, 3, 41))
    tt = width * np.linspace(-3, 3, 41)
    K, T = np.meshgrid(kk, tt, indexing="ij")
    weight = np.exp(-0.5 * ((K / narrow_k - 1.0) / width) ** 2 - 0.5 * (T / width) ** 2)
    v = (weight / weight.sum() * sigma**2).ravel()
    grid = {"kx": (K * np.cos(T)).ravel(), "ky": (K * np.sin(T)).ravel(), "v": v,
            "fine": np.zeros(v.size, dtype=bool)}
    sums = run_budget(grid, v, np.zeros_like(v), 1e9)
    truth_at = len(OPTIONS) * len(PER_OPTION)
    error_v = abs(sums[truth_at] / (narrow_k**2 * sigma**4) - 1.0)
    error_k = abs((sums[truth_at + 2] / sigma**3) / (3.0 * narrow_k * sigma) - 1.0)
    results.append(("S2 narrow-band Var eta2 / (k^2 sigma^4) - 1", error_v, 2e-2, error_v <= 2e-2))
    results.append(("S2 narrow-band skewness / (3 k sigma) - 1", error_k, 2e-2, error_k <= 2e-2))

    # S4: a unidirectional sea has no collinear-FFT error.
    uni = nodes(sea, [(tiles[0]["k_lo_rad_m"], tiles[0]["k_hi_rad_m"], k_nodes, False)],
                theta_count, single_direction=True)
    sums = run_budget(uni, np.zeros_like(uni["v"]), uni["v"], 1e9)
    fft_at = OPTIONS.index("fft_coarse") * len(PER_OPTION)
    error = (sums[fft_at] + sums[fft_at + 1]) / sums[truth_at]
    results.append(("S4 unidirectional FFT error / Var eta2", error, 1e-12, error <= 1e-12))
    return results


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("cases_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--k-nodes", type=int, default=160)
    parser.add_argument("--theta-nodes", type=int, default=128)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        sys.exit(f"{args.output_dir} exists; choose a new output directory")
    args.output_dir.mkdir(parents=True)

    report = {"k_nodes": args.k_nodes, "theta_nodes": args.theta_nodes, "options": OPTION_TEXT,
              "checks": [], "cases": {}}
    for name, value, tolerance, passed in checks(args.cases_dir, args.k_nodes, args.theta_nodes):
        print(f"{'PASS' if passed else 'FAIL'} {name}: {value:.3e} (tolerance {tolerance:g})")
        report["checks"].append({"name": name, "value": value, "tolerance": tolerance,
                                 "passed": bool(passed)})

    mode_limits = [32768, 65536, 2**17, 2**18, 2**20]
    for meta_path in sorted(args.cases_dir.glob("*/meta.json")):
        name = meta_path.parent.name
        meta = json.loads(meta_path.read_text())
        base = case_budget(meta, args.k_nodes, args.theta_nodes, mode_limits)
        refined = case_budget(meta, 2 * args.k_nodes, 2 * args.theta_nodes, mode_limits)
        realized = meta["second_order"]["captured_fraction"]
        expected = base["by_mode_limit"]["32768"]["expected_captured_fraction"]
        drift, drift_key = 0.0, ""
        for limit in map(str, mode_limits):
            a, b = flatten(base["by_mode_limit"][limit]), flatten(refined["by_mode_limit"][limit])
            for key in a:
                if key.endswith("_m"):
                    continue  # dimensional; compared through the ratios
                change = abs(a[key] - b[key])
                if change > drift:
                    drift, drift_key = change, f"{limit}{key}"
        base["checks"] = {"S5_expected_captured": expected, "S5_realized_captured": realized,
                          "S5_passed": bool(abs(expected - realized) <= 0.03),
                          "S6_largest_change": drift, "S6_where": drift_key,
                          "S6_passed": bool(drift <= 0.01)}
        report["cases"][name] = {"base": base, "refined": refined}
        print(f"{name}: S5 expected {expected:.3f} realized {realized:.3f} "
              f"{'PASS' if abs(expected - realized) <= 0.03 else 'FAIL'}; "
              f"S6 largest change {drift:.4f} at {drift_key} "
              f"{'PASS' if drift <= 0.01 else 'FAIL'}", flush=True)
    (args.output_dir / "budget.json").write_text(json.dumps(report, indent=1))
    print(f"budget written to {args.output_dir}")


if __name__ == "__main__":
    main()

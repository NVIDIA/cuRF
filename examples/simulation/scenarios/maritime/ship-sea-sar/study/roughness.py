# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The coherent roughness factors of Ament and Miller-Brown against grazing, with
sigma_h from the sea's band above k_max, and the numbers of the sea-patch Monte Carlo design.

With x = k_r sigma_h sin psi:
  Ament         rho_A  = exp(-2 x^2)
  Miller-Brown  rho_MB = I0e(2 x^2)
multiply the field of each sea reflection. sigma_h^2 is spectral moment [5] over
[k_max, 1000 k_max), k_max = pi / spacing.

    python roughness.py --output-dir DIR
    python roughness.py --smoke
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
from scipy.special import i0e
from ss0_common import (
    GRAVITY_MPS2,
    STUDY_BANDS_HZ,
    Checks,
    fmt,
    markdown_table,
    sea_preset,
    sea_spectrum,
    wavenumber_rad_m,
    write_outputs,
)

SEA_STATES = (3, 5, 7)
SPACINGS_M = (0.5, 1.0, 2.0)
GRAZING_DEG = np.arange(0.0, 90.0 + 1e-9, 0.5)
BAND_TOP_FACTOR = 1000.0  # K = 1000 k_max


def ament(x):
    return np.exp(-2.0 * np.asarray(x, dtype=float) ** 2)


def miller_brown(x):
    """exp(-2x^2) I0(2x^2) in the exponentially scaled form (no overflow)."""
    return i0e(2.0 * np.asarray(x, dtype=float) ** 2)


def i0e_series(z: float) -> float:
    """e^-z I0(z) from the power series sum (z/2)^(2k)/(k!)^2, summed to 1e-17 (z <= 20)."""
    term, total, k = 1.0, 1.0, 0
    quarter = 0.25 * z * z
    while term > 1e-17 * total:
        k += 1
        term *= quarter / (k * k)
        total += term
    return math.exp(-z) * total


def i0e_asymptotic(z: float) -> float:
    """(2 pi z)^-1/2 sum_{k=0..8} ((2k-1)!!)^2 / (k! 8^k z^k) (z >= 50)."""
    total, term = 1.0, 1.0
    for k in range(1, 9):
        term *= (2 * k - 1) ** 2 / (k * 8.0 * z)
        total += term
    return total / math.sqrt(2.0 * math.pi * z)


def peak_wavenumber_rad_m(sea) -> float:
    return sea.peak_rad_s ** 2 / GRAVITY_MPS2


def band_variance_closed_form(sea, k_low: float, k_high: float) -> float:
    """Moment [5] over [k_low, k_high) when gamma^r = 1 there (k_low far above the peak):
    A_gamma (Hs^2/16) [exp(-1.25 (k_p/k_high)^2) - exp(-1.25 (k_p/k_low)^2)]."""
    kp = peak_wavenumber_rad_m(sea)
    return (sea_spectrum.jonswap_normalization(sea.gamma) * sea.hs_m ** 2 / 16.0
            * (math.exp(-1.25 * (kp / k_high) ** 2) - math.exp(-1.25 * (kp / k_low) ** 2)))


def band_variance(sea, k_low: float, k_high: float) -> float:
    """Moment [5] over [k_low, k_high) for any band: the 1-D integral of S (D integrates to 1)."""
    return sea_spectrum.frequency_spectrum_integral(sea, math.sqrt(GRAVITY_MPS2 * k_low),
                                                    math.sqrt(GRAVITY_MPS2 * k_high))


def band_variance_polar(sea, k_low: float, k_high: float, panels: int = 600) -> float:
    """The polar quadrature of Phi over the band (check R3): integral of k^2 Phi d(ln k) d(theta)."""
    grid = sea_spectrum.polar_grid(k_low, k_high, panels=panels)
    return grid.integrate(grid.k ** 2 * sea_spectrum.polar_density(sea, grid.k, grid.angle + sea.direction_rad))


def peak_excess_at(sea, k_max: float) -> float:
    """gamma^r - 1 at k_max, the largest value above it (r falls off above the peak). The
    closed form is exact in FP64 when this is below 2^-53."""
    x = math.sqrt(k_max / peak_wavenumber_rad_m(sea))
    return math.expm1(float(sea_spectrum.peak_shape(x)) * math.log(sea.gamma))


def subgrid_sigma_m(sea, spacing_m: float) -> float:
    k_max = math.pi / spacing_m
    return math.sqrt(band_variance_closed_form(sea, k_max, BAND_TOP_FACTOR * k_max))


def grazing_at_half(x_per_sin: float):
    """psi (deg) where rho_MB = 0.5, by bisection in sin psi; None when rho_MB(90) > 0.5."""
    if miller_brown(x_per_sin) > 0.5:
        return None
    low, high = 0.0, 1.0
    for _ in range(200):
        middle = 0.5 * (low + high)
        if miller_brown(x_per_sin * middle) > 0.5:
            low = middle
        else:
            high = middle
    return math.degrees(math.asin(0.5 * (low + high)))


def study_grid() -> list[dict]:
    entries = []
    for state in SEA_STATES:
        sea = sea_preset(state, 0.0)
        for spacing in SPACINGS_M:
            sigma = subgrid_sigma_m(sea, spacing)
            for band, frequency in STUDY_BANDS_HZ.items():
                per_sin = wavenumber_rad_m(frequency) * sigma
                x = per_sin * np.sin(np.radians(GRAZING_DEG))
                entry = {"sea_state": state, "spacing_m": spacing, "band": band,
                         "sigma_h_m": sigma, "k_max_over_k_p": math.pi / spacing / peak_wavenumber_rad_m(sea),
                         "x_per_sin_psi": per_sin, "rho_mb": miller_brown(x), "rho_a": ament(x)}
                for psi in (10.0, 30.0):
                    xv = per_sin * math.sin(math.radians(psi))
                    entry[f"x_{psi:g}"] = xv
                    entry[f"rho2_mb_db_{psi:g}"] = 20.0 * math.log10(float(miller_brown(xv)))
                    entry[f"rho2_a_db_{psi:g}"] = 20.0 * math.log10(float(ament(xv)))
                entry["psi_mb_half_deg"] = grazing_at_half(per_sin)
                entries.append(entry)
    return entries


def monte_carlo_design() -> dict:
    """The sea-patch Monte Carlo numbers (the fixed design)."""
    sea = sea_preset(3, 0.0, tp_s=10.0, gamma=3.3, spreading_s_max=75.0)
    spacing, psi, seeds = 0.5, math.radians(30.0), 1000
    k_min, k_max = sea_spectrum.band_limits(sea, spacing)
    unit = sea_spectrum.sea_parameters(3, hs_m=1.0, tp_s=10.0, gamma=3.3, spreading_s_max=75.0)
    resolved_per_hs = math.sqrt(band_variance(unit, k_min, k_max))
    subgrid_per_hs = math.sqrt(band_variance_closed_form(unit, k_max, BAND_TOP_FACTOR * k_max))
    slope_per_hs = math.sqrt(sea_spectrum.slope_variance_1d(unit, k_min, k_max))
    cases = []
    for band, frequency in STUDY_BANDS_HZ.items():
        kr = wavenumber_rad_m(frequency)
        for x_res in (0.25, 0.5, 1.0):
            hs = x_res / (kr * resolved_per_hs * math.sin(psi))
            x_sub = kr * subgrid_per_hs * hs * math.sin(psi)
            rho_a = float(ament(x_res))
            variance = (1.0 + rho_a ** 4) / 2.0 - rho_a ** 2
            standard_error = math.sqrt(variance / seeds)
            rho_sub = float(miller_brown(x_sub))
            cases.append({"band": band, "x_res": x_res, "hs_m": hs, "x_sub": x_sub,
                          "x_sub_over_x_res": x_sub / x_res, "rho_a": rho_a,
                          "rho_mb": float(miller_brown(x_res)), "rho_sub_mb": rho_sub,
                          "rho_th": rho_a * rho_sub, "standard_error": standard_error,
                          "tolerance": 4.0 * standard_error + 0.01,
                          "rms_slope_rad": slope_per_hs * hs})
    return {"sea": {"tp_s": sea.tp_s, "gamma": sea.gamma, "spreading_s_max": sea.spreading_s_max,
                    "peak_wavelength_m": 2.0 * math.pi / peak_wavenumber_rad_m(sea),
                    "k_min_rad_m": k_min, "k_max_rad_m": k_max},
            "spacing_m": spacing, "grazing_deg": 30.0, "seeds": seeds,
            "resolved_sigma_per_hs": resolved_per_hs, "subgrid_sigma_per_hs": subgrid_per_hs,
            "cases": cases}


def run_checks(checks: Checks, grid=None) -> dict:
    results = {}
    # Properties of the closed forms.
    checks.check("rho(0) = 1 for both", float(ament(0.0)) == 1.0 and float(miller_brown(0.0)) == 1.0)
    small = np.array([1e-3, 3e-3, 1e-2])
    series = 1.0 - 2.0 * small ** 2 + 3.0 * small ** 4 - (10.0 / 3.0) * small ** 6
    error = float(np.max(np.abs(miller_brown(small) - series)))
    checks.check("small x: rho_MB = 1 - 2x^2 + 3x^4 - (10/3)x^6 + O(x^8)", error <= 1e-15,
                 f"largest difference {error:.1e}")
    large = np.array([5.0, 10.0, 30.0])
    leading = (4.0 * math.pi * large ** 2) ** -0.5 * (1.0 + 1.0 / (16.0 * large ** 2))
    error = float(np.max(np.abs(miller_brown(large) / leading - 1.0) * large ** 4))
    checks.check("large x: rho_MB = (4 pi x^2)^-1/2 (1 + 1/(16x^2) + O(x^-4))", error < 1.0,
                 f"largest relative remainder x x^4 {error:.3f}")

    # R1: independent evaluations of I0e.
    worst = 0.0
    z_values = list(np.linspace(0.0, 20.0, 401)) + list(np.geomspace(50.0, 1e6, 200))
    if grid is not None:
        for entry in grid:
            z = 2.0 * (entry["x_per_sin_psi"] * np.sin(np.radians(GRAZING_DEG))) ** 2
            z_values += [float(v) for v in z if v <= 20.0 or v >= 50.0]
    for z in z_values:
        reference = i0e_series(z) if z <= 20.0 else i0e_asymptotic(z)
        worst = max(worst, abs(float(i0e(z)) - reference) / reference)
    checks.check(f"R1: rho_MB against the series / asymptotic sums ({len(z_values)} points)",
                 worst <= 1e-12, f"largest relative difference {worst:.1e}")
    results["R1"] = {"points": len(z_values), "largest_relative_difference": worst}

    # R2 over the study grid.
    if grid is not None:
        ok = all(np.all(e["rho_a"] <= e["rho_mb"]) and np.all(e["rho_mb"] <= 1.0) for e in grid)
        checks.check("R2: rho_A <= rho_MB <= 1 over the whole grid", ok)
        results["R2"] = ok

    # R3: polar quadrature of Phi against the closed form, every study sea and spacing.
    worst, largest_excess, smallest_ratio = 0.0, 0.0, math.inf
    for state in SEA_STATES:
        sea = sea_preset(state, 30.0)
        for spacing in SPACINGS_M:
            k_max = math.pi / spacing
            largest_excess = max(largest_excess, peak_excess_at(sea, k_max))
            smallest_ratio = min(smallest_ratio, math.sqrt(k_max / peak_wavenumber_rad_m(sea)))
            closed = band_variance_closed_form(sea, k_max, BAND_TOP_FACTOR * k_max)
            polar = band_variance_polar(sea, k_max, BAND_TOP_FACTOR * k_max)
            one_d = band_variance(sea, k_max, BAND_TOP_FACTOR * k_max)
            worst = max(worst, abs(polar - closed) / closed, abs(one_d - closed) / closed)
    checks.check("closed form exact in FP64: gamma^r - 1 < 2^-53 at every k_max", largest_excess < 2.0 ** -53,
                 f"largest gamma^r - 1 = {largest_excess:.1e}")
    checks.report("smallest sqrt(k_max/k_p) (the sufficient condition is >= 3.4)",
                  f"{smallest_ratio:.3f}")
    checks.check("R3: polar quadrature of Phi over [k_max, K) = closed form", worst <= 1e-9,
                 f"largest relative difference {worst:.1e}")
    results["R3"] = {"largest_relative_difference": worst, "largest_peak_excess": largest_excess,
                     "smallest_sqrt_kmax_over_kp": smallest_ratio}
    return results


def markdown(grid, design) -> str:
    parts = ["# Roughness factors\n",
             "sigma_h: moment [5] over [pi/spacing, 1000 pi/spacing). rho^2 in dB = 20 log10 rho.\n"]
    rows = []
    for e in grid:
        half = e["psi_mb_half_deg"]
        rows.append([str(e["sea_state"]), fmt(e["spacing_m"]), e["band"], f"{e['sigma_h_m']:.4f}",
                     f"{e['x_10']:.3f}", f"{e['x_30']:.3f}",
                     f"{e['rho2_mb_db_10']:.2f}", f"{e['rho2_a_db_10']:.2f}",
                     f"{e['rho2_mb_db_30']:.2f}", f"{e['rho2_a_db_30']:.2f}",
                     "none" if half is None else f"{half:.2f}"])
    parts.append(markdown_table(["SS", "spacing (m)", "band", "sigma_h (m)", "x 10", "x 30",
                                 "MB 10 (dB)", "A 10 (dB)", "MB 30 (dB)", "A 30 (dB)",
                                 "psi(rho_MB = 0.5) (deg)"], rows))
    parts.append("\n## Sea-patch Monte Carlo design\n")
    parts.append(f"Sea: SS3, T_p 10 s, gamma 3.3, s_max 75, lambda_p "
                 f"{design['sea']['peak_wavelength_m']:.1f} m; spacing 0.5 m; psi 30 deg; N = 1000. "
                 f"sigma_res / Hs = {design['resolved_sigma_per_hs']:.6f}, "
                 f"sigma_sub / Hs = {design['subgrid_sigma_per_hs']:.3e}.\n")
    rows = [[c["band"], fmt(c["x_res"]), f"{c['hs_m']:.4f}", f"{c['x_sub']:.2e}",
             f"{c['x_sub_over_x_res']:.4f}", f"{c['rms_slope_rad']:.2e}", f"{c['rho_a']:.4f}",
             f"{c['rho_mb']:.4f}", f"{c['rho_th']:.4f}", f"{c['standard_error']:.4f}",
             f"{c['tolerance']:.4f}"] for c in design["cases"]]
    parts.append(markdown_table(["band", "x_res", "hs_m", "x_sub", "x_sub/x_res", "rms slope (rad)",
                                 "rho_A", "rho_MB", "rho_th", "SE", "tolerance"], rows))
    return "\n".join(parts)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    arguments = parser.parse_args()
    checks = Checks("roughness")
    grid = study_grid()
    results = run_checks(checks, grid)
    status = checks.finish()
    if arguments.smoke:
        return status
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    design = monte_carlo_design()
    summary = [{k: v for k, v in e.items() if k not in ("rho_mb", "rho_a")} for e in grid]
    curves = {f"ss{e['sea_state']}_{e['spacing_m']:g}m_{e['band']}": {"rho_mb": e["rho_mb"], "rho_a": e["rho_a"]}
              for e in grid}
    write_outputs(arguments.output_dir, "roughness", markdown(grid, design),
                  {"checks": results, "grazing_deg": GRAZING_DEG, "cases": summary, "curves": curves,
                   "monte_carlo": design})
    return status


if __name__ == "__main__":
    sys.exit(main())

# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sea's expected directional spectrum exactly as the C++ ocean_surface plugin defines it.

A numpy FP64 port of src/simulator/plugins/ocean_surface/spectrum/ (spectrum.cpp, sea_inputs.cpp,
constants.hpp):
  - sea-state presets (U10, Hs, Tp), gamma 3.3 and s_max 10;
  - JONSWAP S(omega) with the quadrature normalization A_gamma (no 1 - 0.287 ln gamma);
  - cos-2s spreading with the Mitsuyasu/Goda s(omega);
  - the deep-water wavenumber density Phi(kx, ky) and the band limits [k_min, pi/spacing].
Only the numerical quadrature differs (composite Gauss-Legendre instead of adaptive G7-K15);
both reach the 1e-9 normalization the C++ requires.

The wind of a sea is the preset U10 (or the override) blowing toward the sea's travel
direction; the C++ records it without using it (sea_inputs.hpp:34).

    python sea_spectrum.py --output-dir DIR     # tables of the presets used by the study
    python sea_spectrum.py --smoke              # internal-consistency checks only
"""

from __future__ import annotations

import argparse
import functools
import math
import sys
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
from study_common import (
    GRAVITY_MPS2,
    Checks,
    angle_nodes,
    fmt,
    log_k_nodes,
    markdown_table,
    polar_grid,
    wrap_angle,
    write_outputs,
)

# U10 (m/s), Hs (m), Tp (s) for sea states 0..9: the reference sea-state preset table
# (sea_inputs.cpp:26-35).
SEA_STATE_PRESETS = {0: (0.5, 0.02, 2.0), 1: (2.0, 0.10, 2.5), 2: (4.0, 0.35, 3.5),
                     3: (6.5, 0.85, 5.0), 4: (9.0, 1.75, 6.5), 5: (12.0, 3.0, 8.0),
                     6: (15.5, 5.0, 10.0), 7: (19.0, 7.5, 12.0), 8: (23.0, 11.5, 14.0),
                     9: (28.0, 16.0, 16.0)}
PRESET_GAMMA = 3.3              # sea_inputs.cpp:39
PRESET_SPREADING_S_MAX = 10.0   # sea_inputs.cpp:40

SIGMA_BELOW_PEAK = 0.07         # spectrum.cpp:29
SIGMA_ABOVE_PEAK = 0.09         # spectrum.cpp:30
PEAK_WINDOW_SIGMAS = 12.0       # spectrum.cpp:34
EXP_UNDERFLOW_ARGUMENT = 745.0  # spectrum.cpp:37
ENERGY_FRACTION_BELOW_K_MIN = 2.0e-9  # spectrum.cpp:42


@dataclass(frozen=True)
class SeaParameters:
    """The resolved inputs the C++ SeaParameters carries (sea_inputs.hpp:71-88) that the
    spectrum reads."""

    sea_state: int
    hs_m: float
    tp_s: float
    gamma: float
    spreading_s_max: float
    wind_speed_mps: float
    direction_rad: float  # travel direction, counterclockwise from +x

    @property
    def peak_rad_s(self) -> float:
        return 2.0 * math.pi / self.tp_s  # sea_inputs.cpp:159


def wrapped_direction_rad(direction_deg: float) -> float:
    """sea_inputs.cpp:59-69: wrap in degrees to (-180, 180], then convert."""
    wrapped = math.fmod(direction_deg, 360.0)
    if wrapped > 180.0:
        wrapped -= 360.0
    if wrapped <= -180.0:
        wrapped += 360.0
    direction = wrapped * (math.pi / 180.0)
    return math.pi if (direction > math.pi or direction <= -math.pi) else direction


def sea_parameters(sea_state: int, direction_deg: float = 0.0, hs_m: float | None = None,
                   tp_s: float | None = None, gamma: float | None = None,
                   spreading_s_max: float | None = None,
                   wind_speed_mps: float | None = None) -> SeaParameters:
    """resolve_sea_parameters (sea_inputs.cpp:145-174): preset, then each override."""
    wind, hs, tp = SEA_STATE_PRESETS[sea_state]
    return SeaParameters(sea_state=sea_state,
                         hs_m=hs if hs_m is None else hs_m,
                         tp_s=tp if tp_s is None else tp_s,
                         gamma=PRESET_GAMMA if gamma is None else gamma,
                         spreading_s_max=PRESET_SPREADING_S_MAX if spreading_s_max is None
                         else spreading_s_max,
                         wind_speed_mps=wind if wind_speed_mps is None else wind_speed_mps,
                         direction_rad=wrapped_direction_rad(direction_deg))


def sea_for_wind(wind_speed_mps: float, direction_deg: float = 0.0) -> SeaParameters:
    """The sea for a wind speed: the preset whose
    wind_speed_mps is nearest, with the wind override set to the speed. The override is
    recorded only, so Hs, Tp, gamma and s_max are the preset's."""
    distances = [abs(SEA_STATE_PRESETS[n][0] - wind_speed_mps) for n in range(10)]
    nearest = int(np.argmin(distances))
    if sorted(distances)[0] == sorted(distances)[1]:
        raise ValueError(f"U10 {wind_speed_mps} m/s is equidistant from two presets")
    return sea_parameters(nearest, direction_deg, wind_speed_mps=wind_speed_mps)


# --- frequency spectrum (spectrum.cpp:51-208) ------------------------------------------

def pierson_moskowitz_shape(x):
    """p(x) = 5 x^-5 exp(-1.25 x^-4); 0 where the exponential underflows (spectrum.cpp:53-60)."""
    x = np.asarray(x, dtype=float)
    positive = x > 0.0
    safe_x = np.where(positive, x, 1.0)
    inverse_x4 = safe_x ** -4
    exponent = 1.25 * inverse_x4
    keep = positive & (exponent < EXP_UNDERFLOW_ARGUMENT)
    value = 5.0 * inverse_x4 / safe_x * np.exp(-np.where(keep, exponent, 0.0))
    return np.where(keep, value, 0.0)


def pierson_moskowitz_cumulative(x: float) -> float:
    """Integral of p from 0 to x: exp(-1.25 x^-4) (spectrum.cpp:63-67)."""
    if not x > 0.0:
        return 0.0
    if math.isinf(x):
        return 1.0
    return math.exp(-1.25 * x ** -4)


def peak_shape(x):
    """r(x) = exp(-(x - 1)^2 / (2 sigma^2)), sigma 0.07 at and below the peak (spectrum.cpp:70-74)."""
    x = np.asarray(x, dtype=float)
    sigma = np.where(x <= 1.0, SIGMA_BELOW_PEAK, SIGMA_ABOVE_PEAK)
    return np.exp(-(x - 1.0) ** 2 / (2.0 * sigma ** 2))


def _excess_integral(low: float, high: float, log_gamma: float) -> float:
    """Integral of p(x)(gamma^r - 1) over [low, high], composite Gauss-Legendre
    (the C++ uses adaptive G7-K15 to 1e-13, spectrum.cpp:108-134)."""
    nodes, weights = np.polynomial.legendre.leggauss(20)
    edges = np.linspace(low, high, 257)
    half = 0.5 * np.diff(edges)
    x = (0.5 * (edges[:-1] + edges[1:]))[:, None] + half[:, None] * nodes[None, :]
    values = pierson_moskowitz_shape(x) * np.expm1(peak_shape(x) * log_gamma)
    return float(np.sum(values * weights[None, :] * half[:, None]))


def shape_integral(gamma: float, low: float, high: float) -> float:
    """Integral of p(x) gamma^r(x) over [low, high]: the PM part in closed form plus the peak
    excess inside +-12 sigma, split at the peak (spectrum.cpp:139-155)."""
    if not high > low:
        return 0.0
    pm_part = pierson_moskowitz_cumulative(high) - pierson_moskowitz_cumulative(low)
    log_gamma = math.log(gamma)
    if log_gamma == 0.0:
        return pm_part
    excess = 0.0
    windows = ((1.0 - PEAK_WINDOW_SIGMAS * SIGMA_BELOW_PEAK, 1.0),
               (1.0, 1.0 + PEAK_WINDOW_SIGMAS * SIGMA_ABOVE_PEAK))
    for window_low, window_high in windows:
        a, b = max(low, window_low), min(high, window_high)
        if b > a:
            excess += _excess_integral(a, b, log_gamma)
    return pm_part + excess


@functools.lru_cache(maxsize=None)
def jonswap_normalization(gamma: float) -> float:
    """A_gamma = 1 / shape_integral(0, inf); exactly 1 for gamma = 1 (spectrum.cpp:174-186)."""
    return 1.0 / shape_integral(gamma, 0.0, math.inf)


def frequency_spectrum(sea: SeaParameters, omega_rad_s):
    """S(omega) in m^2 s = A_gamma (hs^2/16) / omega_p p(x) gamma^r(x) (spectrum.cpp:188-198)."""
    omega = np.asarray(omega_rad_s, dtype=float)
    x = omega / sea.peak_rad_s
    enhancement = np.exp(peak_shape(x) * math.log(sea.gamma))
    return (jonswap_normalization(sea.gamma) * sea.hs_m ** 2 / 16.0 / sea.peak_rad_s
            * pierson_moskowitz_shape(x) * enhancement)


def frequency_spectrum_integral(sea: SeaParameters, omega_low: float, omega_high: float) -> float:
    """Integral of S over [omega_low, omega_high] in m^2 (spectrum.cpp:200-208)."""
    low = max(omega_low, 0.0)
    if not omega_high > low:
        return 0.0
    return (jonswap_normalization(sea.gamma) * sea.hs_m ** 2 / 16.0
            * shape_integral(sea.gamma, low / sea.peak_rad_s, omega_high / sea.peak_rad_s))


def spreading_exponent(sea: SeaParameters, omega_rad_s):
    """s = s_max x^5 at and below the peak, s_max x^-2.5 above (spectrum.cpp:210-216)."""
    x = np.asarray(omega_rad_s, dtype=float) / sea.peak_rad_s
    safe = np.where(x > 0.0, x, 1.0)
    s = np.where(x <= 1.0, sea.spreading_s_max * safe ** 5, sea.spreading_s_max * safe ** -2.5)
    return np.where(x > 0.0, s, 0.0)


_lgamma = np.vectorize(math.lgamma, otypes=[float])


def spreading(sea: SeaParameters, omega_rad_s, theta_rad):
    """D(theta; omega) = G(s) |cos((theta - theta0)/2)|^(2s), G in logs (spectrum.cpp:218-230)."""
    s = spreading_exponent(sea, omega_rad_s)
    log_normalization = ((2.0 * s - 1.0) * math.log(2.0) + 2.0 * _lgamma(s + 1.0)
                         - _lgamma(2.0 * s + 1.0) - math.log(math.pi))
    delta = wrap_angle(np.asarray(theta_rad, dtype=float) - sea.direction_rad)
    return np.exp(log_normalization) * np.abs(np.cos(0.5 * delta)) ** (2.0 * s)


def polar_density(sea: SeaParameters, k_rad_m, theta_rad):
    """Phi(k, theta) in m^4 with omega = sqrt(g k): S D (g / 2 omega) / k (spectrum.cpp:232-243).
    theta is the absolute wave direction."""
    k = np.asarray(k_rad_m, dtype=float)
    omega = np.sqrt(GRAVITY_MPS2 * k)
    group_factor = GRAVITY_MPS2 / (2.0 * np.where(omega > 0.0, omega, 1.0))
    value = (frequency_spectrum(sea, omega) * spreading(sea, omega, theta_rad) * group_factor
             / np.where(k > 0.0, k, 1.0))
    return np.where(k > 0.0, value, 0.0)


def wavenumber_density(sea: SeaParameters, kx_rad_m, ky_rad_m):
    """Phi(kx, ky), as the C++ wavenumber_density."""
    return polar_density(sea, np.hypot(kx_rad_m, ky_rad_m), np.arctan2(ky_rad_m, kx_rad_m))


def saturation(sea: SeaParameters, k_rad_m, angle_from_wind_rad):
    """B(k, phi) = k^4 Phi: the curvature (saturation) spectrum, phi measured from the wind
    (= the sea's travel direction). Its integral over d(ln k) d(phi) is the slope variance."""
    k = np.asarray(k_rad_m, dtype=float)
    return k ** 4 * polar_density(sea, k, np.asarray(angle_from_wind_rad) + sea.direction_rad)


def band_limits(sea: SeaParameters, spacing_m: float) -> tuple[float, float]:
    """(k_min, k_max) as the C++ band_limits (spectrum.cpp:245-283): k_min holds 2e-9 of m0
    below it (bisection on x = omega / omega_p), k_max = pi / spacing."""
    gamma = sea.gamma
    low_x, high_x = 0.0, 1.0
    for _ in range(200):
        if high_x - low_x <= 1.0e-15:
            break
        middle = 0.5 * (low_x + high_x)
        fraction = jonswap_normalization(gamma) * shape_integral(gamma, 0.0, middle)
        if fraction <= ENERGY_FRACTION_BELOW_K_MIN:
            low_x = middle
        else:
            high_x = middle
    omega_min = low_x * sea.peak_rad_s
    k_min = omega_min ** 2 / GRAVITY_MPS2
    k_max = math.pi / spacing_m
    if not k_max > k_min:
        raise ValueError("the raster spacing is too coarse for the sea (pi / spacing_m <= k_min)")
    return k_min, k_max


def slope_variances(sea: SeaParameters, k_low: float, k_high: float,
                    panels: int = 400) -> dict[str, float]:
    """Slope variance of the band [k_low, k_high): total, along the wind (up) and across it
    (cross), from the 2-D quadrature of B over d(ln k) d(phi)."""
    if not k_high > k_low:
        return {"total": 0.0, "up": 0.0, "cross": 0.0}
    grid = polar_grid(k_low, k_high, panels=panels)
    b = saturation(sea, grid.k, grid.angle)
    return {"total": grid.integrate(b),
            "up": grid.integrate(b * np.cos(grid.angle) ** 2),
            "cross": grid.integrate(b * np.sin(grid.angle) ** 2)}


def slope_variance_1d(sea: SeaParameters, k_low: float, k_high: float) -> float:
    """Total slope variance from the 1-D integral of k^2 S(omega) d omega (D integrates to 1)."""
    if not k_high > k_low:
        return 0.0
    omega, w = log_k_nodes(math.sqrt(GRAVITY_MPS2 * k_low), math.sqrt(GRAVITY_MPS2 * k_high))
    k = omega ** 2 / GRAVITY_MPS2
    return float(np.sum(w * omega * k ** 2 * frequency_spectrum(sea, omega)))


def band_moments(sea: SeaParameters, edges: list[float], look_rad: float, incidence_rad: float,
                 panels: int = 400) -> list[dict[str, float]]:
    """Moments of the linear sea over consecutive bands [edges[i], edges[i+1]), from one
    quadrature of B = k^4 Phi over d(ln k) d(phi) split at the edges (phi from the wind,
    omega^2 = g k, linear deep-water Airy waves):
      slope_up, slope_cross, slope_total: int B cos^2 phi, sin^2 phi, 1;
      velocity_vertical:   E[w^2]   = int (g/k) B;
      velocity_up, _cross: E[u_x^2], E[u_y^2] = int (g/k) B cos^2 phi, sin^2 phi;
      velocity_los:  int (g/k) B [cos^2 theta + sin^2 theta cos^2(phi - phi_h)]
                     (the sigma_v^2 integrand, g k Phi d^2k);
      tilt_velocity: int sqrt(g/k) B cos(phi - phi_h) (= int omega k cos(phi_k - phi_h) Phi d^2k,
                     the integral of the tilt-correlation shift V_n)."""
    edges = sorted(edges)
    grid_k_parts, weight_parts, labels = [], [], []
    for index, (low, high) in enumerate(zip(edges[:-1], edges[1:])):
        count = max(8, int(round(panels * math.log(high / low) / math.log(edges[-1] / edges[0])))) \
            if high > low else 0
        k, w = log_k_nodes(low, high, count) if count else (np.zeros(0), np.zeros(0))
        grid_k_parts.append(k)
        weight_parts.append(w)
        labels.append(np.full(k.size, index))
    k = np.concatenate(grid_k_parts)[:, None]
    w_k = np.concatenate(weight_parts)[:, None]
    label = np.concatenate(labels)
    angle, w_angle = angle_nodes()
    angle = angle[None, :]
    weight = w_k * w_angle[None, :]
    b = saturation(sea, k, angle)
    cos2, sin2 = np.cos(angle) ** 2, np.sin(angle) ** 2
    velocity_factor = GRAVITY_MPS2 / k
    los = math.cos(incidence_rad) ** 2 + math.sin(incidence_rad) ** 2 * np.cos(angle - look_rad) ** 2
    integrands = {"slope_total": b, "slope_up": b * cos2, "slope_cross": b * sin2,
                  "velocity_vertical": velocity_factor * b,
                  "velocity_up": velocity_factor * b * cos2, "velocity_cross": velocity_factor * b * sin2,
                  "velocity_los": velocity_factor * b * los,
                  "tilt_velocity": np.sqrt(velocity_factor) * b * np.cos(angle - look_rad)}
    results = []
    for index in range(len(edges) - 1):
        mask = (label == index)[:, None]
        results.append({name: float(np.sum(np.where(mask, weight * value, 0.0)))
                        for name, value in integrands.items()})
    return results


def spreading_moment(sea: SeaParameters, omega_rad_s, order: int):
    """E[cos(order * delta)] of the cos-2s spreading: s/(s+1) for order 1 and
    s(s-1)/((s+1)(s+2)) for order 2 (closed form)."""
    s = spreading_exponent(sea, omega_rad_s)
    if order == 1:
        return s / (s + 1.0)
    if order == 2:
        return s * (s - 1.0) / ((s + 1.0) * (s + 2.0))
    raise ValueError("order 1 or 2")


def band_moments_1d(sea: SeaParameters, k_low: float, k_high: float, look_rad: float,
                    incidence_rad: float) -> dict[str, float]:
    """velocity_los and tilt_velocity of band_moments by an independent 1-D quadrature in
    omega with the closed-form spreading moments (check E5)."""
    omega, w = log_k_nodes(math.sqrt(GRAVITY_MPS2 * k_low), math.sqrt(GRAVITY_MPS2 * k_high),
                           panels=2000, order=10)
    k = omega ** 2 / GRAVITY_MPS2
    weight = w * omega * frequency_spectrum(sea, omega)  # S d omega
    relative_look = look_rad  # both measured from the wind (= sea) direction
    horizontal = 0.5 + 0.5 * math.cos(2.0 * relative_look) * spreading_moment(sea, omega, 2)
    los = math.cos(incidence_rad) ** 2 + math.sin(incidence_rad) ** 2 * horizontal
    return {"velocity_los": float(np.sum(weight * omega ** 2 * los)),
            "tilt_velocity": float(np.sum(weight * omega * k * math.cos(relative_look)
                                          * spreading_moment(sea, omega, 1)))}


# --- outputs ----------------------------------------------------------------------------

def preset_table(spacings_m=(0.5, 1.0, 2.0, 4.0)):
    rows, data = [], []
    for state in range(10):
        sea = sea_parameters(state)
        k_min, _ = band_limits(sea, 1.0)
        entry = {"sea_state": state, "wind_speed_mps": sea.wind_speed_mps, "hs_m": sea.hs_m,
                 "tp_s": sea.tp_s, "gamma": sea.gamma, "spreading_s_max": sea.spreading_s_max,
                 "jonswap_normalization": jonswap_normalization(sea.gamma),
                 "k_min_rad_m": k_min, "k_peak_rad_m": sea.peak_rad_s ** 2 / GRAVITY_MPS2,
                 "slope_variance_to_k_cut": {}}
        for spacing in spacings_m:
            k_cut = math.pi / spacing
            entry["slope_variance_to_k_cut"][str(spacing)] = (
                slope_variances(sea, k_min, k_cut) if k_cut > k_min else None)
        data.append(entry)
        rows.append([str(state), fmt(sea.wind_speed_mps), fmt(sea.hs_m), fmt(sea.tp_s),
                     fmt(entry["k_peak_rad_m"]), fmt(k_min)]
                    + [fmt(entry["slope_variance_to_k_cut"][str(s)]["total"])
                       if entry["slope_variance_to_k_cut"][str(s)] else "n/a" for s in spacings_m])
    header = ["Sea state", "U10 (m/s)", "Hs (m)", "Tp (s)", "k_p (rad/m)", "k_min (rad/m)"] + [
        f"mss to pi/{s:g} m" for s in spacings_m]
    markdown = ("# The sea's spectrum (C++ ocean_surface port)\n\n"
                f"JONSWAP gamma {PRESET_GAMMA}, A_gamma {jonswap_normalization(PRESET_GAMMA):.10f}, "
                f"cos-2s spreading with s_max {PRESET_SPREADING_S_MAX}. mss: total slope variance "
                "of the sea from k_min to k_cut = pi / spacing.\n\n" + markdown_table(header, rows))
    return markdown, {"presets": data}


def smoke() -> int:
    checks = Checks("sea_spectrum")
    sea = sea_parameters(5, direction_deg=30.0)
    m0 = sea.hs_m ** 2 / 16.0
    checks.relative("PM normalization A_1 = 1", jonswap_normalization(1.0), 1.0, 1e-15)
    checks.relative("integral of S over omega = Hs^2/16 (closed form + quadrature)",
                    frequency_spectrum_integral(sea, 0.0, math.inf), m0, 1e-9)
    omega, w = log_k_nodes(0.05 * sea.peak_rad_s, 200.0 * sea.peak_rad_s, panels=2000, order=10)
    checks.relative("integral of S over omega = Hs^2/16 (direct quadrature of S)",
                    float(np.sum(w * omega * frequency_spectrum(sea, omega))), m0, 1e-8)
    angle, w_angle = angle_nodes()
    for omega_value in (0.3 * sea.peak_rad_s, sea.peak_rad_s, 30.0 * sea.peak_rad_s):
        s = float(spreading_exponent(sea, omega_value))
        integral = float(np.sum(w_angle * spreading(sea, omega_value, angle + sea.direction_rad)))
        checks.relative(f"spreading integrates to 1 over 2 pi (s = {s:.3g})", integral, 1.0, 1e-9)
    big = replace(sea, spreading_s_max=100.0)
    integral = float(np.sum(w_angle * spreading(big, big.peak_rad_s, angle + big.direction_rad)))
    checks.relative("spreading stays normalized at s = 100 (lgamma form)", integral, 1.0, 1e-9)
    delta = 0.37
    symmetric = np.allclose(spreading(sea, 1.0, sea.direction_rad + delta),
                            spreading(sea, 1.0, sea.direction_rad - delta), rtol=1e-14)
    checks.check("spreading symmetric about the travel direction", symmetric)
    k_min, k_max = band_limits(sea, 0.25)
    below = frequency_spectrum_integral(sea, 0.0, math.sqrt(GRAVITY_MPS2 * k_min)) / m0
    checks.check("band_limits: fraction of m0 below k_min is at most 2e-9",
                 below <= ENERGY_FRACTION_BELOW_K_MIN * (1 + 1e-6), f"{below:.3e}")
    checks.relative("band_limits: k_max = pi / spacing", k_max, math.pi / 0.25, 1e-15)
    grid = polar_grid(k_min, 1.0e4, panels=600)
    variance = grid.integrate(grid.k ** 2 * polar_density(sea, grid.k, grid.angle + sea.direction_rad))
    full = frequency_spectrum_integral(sea, math.sqrt(GRAVITY_MPS2 * k_min),
                                       math.sqrt(GRAVITY_MPS2 * 1.0e4))
    checks.relative("integral of Phi over the plane = integral of S over the band", variance, full,
                    1e-7)
    kx, ky = 0.3, -0.2
    checks.relative("wavenumber_density(kx, ky) = polar_density(k, theta)",
                    float(wavenumber_density(sea, kx, ky)),
                    float(polar_density(sea, math.hypot(kx, ky), math.atan2(ky, kx))), 1e-14)
    two_d = slope_variances(sea, k_min, math.pi)
    checks.relative("slope variance: 2-D quadrature of B = 1-D integral of k^2 S",
                    two_d["total"], slope_variance_1d(sea, k_min, math.pi), 1e-8)
    checks.relative("slope variance: up + cross = total", two_d["up"] + two_d["cross"],
                    two_d["total"], 1e-12)
    split = (slope_variances(sea, k_min, 1.0)["total"] + slope_variances(sea, 1.0, math.pi)["total"])
    checks.relative("slope variance is additive over bands", split, two_d["total"], 1e-8)
    mapped = [(sea_for_wind(u).sea_state, sea_for_wind(u).hs_m, sea_for_wind(u).wind_speed_mps)
              for u in (5.0, 10.0, 15.0)]
    checks.check("sea_for_wind: nearest presets 2, 4, 6 with the wind override recorded",
                 mapped == [(2, 0.35, 5.0), (4, 1.75, 10.0), (6, 5.0, 15.0)])
    checks.check("wrapped_direction_rad(540) = pi", wrapped_direction_rad(540.0) == math.pi)
    preset_table(spacings_m=(1.0,))  # exercises the output path without writing
    checks.check("preset table builds", True)
    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, help="write sea_spectrum.md and .json here")
    parser.add_argument("--smoke", action="store_true", help="internal-consistency checks only")
    arguments = parser.parse_args()
    if arguments.smoke:
        return smoke()
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    markdown, data = preset_table()
    write_outputs(arguments.output_dir, "sea_spectrum", markdown, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())

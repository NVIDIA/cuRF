# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Kudryavtsev short-wave spectrum B_K and the KHCC sigma0 components, numpy FP64.

The model: the constant mean growth rate C_beta bar = 0.024, the breaking fraction
q = q_S = kappa_q q_T, and the breaking zones' azimuthal tilt term with theta_wb = 0.05. Every
KHCC equation used here was confirmed from 300/600-dpi renders of the scan; none needed a
correction. Equation numbers refer to (page numbers are the JGR page labels of the Archimer
scan 10182/9580):
  KHCC  Kudryavtsev, Hauser, Caudal and Chapron (2003), JGR 108(C3) 8054,
        doi:10.1029/2001JC001003.
  J05   Johannessen, Kudryavtsev et al. (2005), JGR 110 C07017 (open copy): eq. (1), the
        composite sum, and eq. (2a), the dividing parameter d = 1/4.
The K05 model paper (JGR 110 C07016) itself was not reachable; nothing here is taken from it.

Contents:
  - friction velocity from U10 (log profile, KHCC eq. 21 roughness);
  - B_K(k, phi) with parasitic capillaries (KHCC eqs. 12-26), phi from the wind; its
    spreading at k is B_K(k, phi) / int B_K dphi;
  - sigma0: pure Bragg (eqs. 1-4), the second-order tilt coefficient g_p (eq. 32, without
    the cross-polarization term of eq. 33), quasi-specular
    (eq. 8), breaking zones sigma_wb = sigma_wb0 (1 + M_wb theta_wb <cos>_Lambda cos phi_h)
    (eqs. 55, 60) and the breaking fraction q (eqs. 56-57), combined as
    sigma0 = (sigma_br + sigma_sp)(1 - q) + sigma_wb q (J05 eq. 1);
  - the breaking fraction q_S = kappa_q q_T, the default, beside q_T as transcribed
    (Study 1 keeps both variants), and the tilt and specular band edge k_t = k_r/4.

Angles: phi_h is the horizontal look direction (radar to cell) from the direction the
wind blows toward: 0 looks downwind, pi upwind (KHCC [23]).

    python kudryavtsev.py --output-dir DIR     # spectrum and sigma0 reference tables
    python kudryavtsev.py --smoke              # internal-consistency checks and anchors P1-P3
"""

from __future__ import annotations

import argparse
import functools
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from study_common import (
    GRAVITY_MPS2,
    Checks,
    angle_nodes,
    fmt,
    markdown_table,
    radar_wavenumber_rad_m,
    split_polar_grid,
    wrap_angle,
    write_outputs,
)

# --- constants read in the KHCC scan, confirmed at 300/600 dpi ----------------------------
VON_KARMAN = 0.4                  # KHCC eq. (19) text, p. FET 2-5
CHARNOCK = 0.018                  # a*, KHCC eq. (21) text, p. 2-5
SMOOTH_FLOW_COEFFICIENT = 0.1     # a_nu, KHCC eq. (21) text, p. 2-5
GROWTH_COEFFICIENT = 1.5          # KHCC eq. (19), p. 2-5 (Stewart 1974)
N_GRAVITY = 5.0                   # n_g, KHCC [26], p. 2-6
SATURATION_CONSTANT = 2.5e-3      # a, KHCC [27], p. 2-6
K_BREAKING_RAD_M = 2.0 * math.pi / 0.15  # k_wb, KHCC [21], [24], [56]
FILTER_LOW = 1.5                  # k_l hat, KHCC eq. (24) text, p. 2-6
BREAKING_CQ = 10.5                # c_q, KHCC [64], p. 2-17
BREAKER_MSS = 0.19                # s_wb^2, KHCC [64], p. 2-17
BREAKER_SIDE_EPSILON = 0.005      # eps_wb, KHCC [64], p. 2-17
BREAKER_TILT_RAD = 0.05           # theta_wb, KHCC eq. (55) and [64], pp. 2-16, 2-17
BREAKER_RADAR_RATIO = 0.1         # b_r, KHCC [56], p. 2-16
BREAKER_LOWER_RATIO = 0.01        # breaker density on k_wb/100 <= k <= k_wb
SPECULAR_REFLECTIVITY = 0.64      # |R(0)|^2, Fresnel for eps = 81
TILT_DIVIDING = 0.25              # d: tilting and specular waves k < d k_r (J05 eq. 2a)

# Published breaking fractions, KHCC [65], p. 2-17: q = 3% at U10 = 10 m/s and 18% at 20 m/s,
# referred to k_wb = 2 pi/0.15 (anchor P1). They fit the q_S scale.
PUBLISHED_BREAKING_FRACTIONS = ((10.0, 0.03), (20.0, 0.18))

# KHCC Fig. 2 (left, p. 2-7), the model mss curve of B_K (eq. 29), digitized for anchor P2.
# Method: the page rendered at 400 dpi; the plot frame is the axis box, x 0..20 m/s
# at pixel columns 61.5..905.5 and mss 0..0.15 at rows 882.5..41 of the panel crop; the
# line center (mid row of its 4-pixel stroke) was fitted by straight segments on 3-4.3,
# 5.7-9.3, 11-14.6 and 15.4-18.5 m/s (the curve is piecewise linear with vertices at the
# computed winds), and each value is the mean of the two segments meeting at that wind.
# Reading error about +-0.0005, well inside the +-0.003 tolerance.
KHCC_FIGURE2_MSS = {5.0: 0.0285, 10.0: 0.0599, 15.0: 0.0886}
FIGURE2_TOLERANCE = 0.003

# C_beta bar of eq. (26), p. 2-6: the paper prints no value or measure for the average over
# the transitional interval. The wind-independent constant 0.024 is set from KHCC
# Figs. 2-4; the same authors' Y13 eq. (A14) also uses a constant mean growth rate.
MEAN_GROWTH_PARAMETER = 0.024

# --- physical constants KHCC does not print: standard values ------------------------------
AIR_WATER_DENSITY_RATIO = 1.225 / 1025.0  # rho_a / rho_w, eq. (19)
AIR_KINEMATIC_VISCOSITY_M2_S = 1.5e-5     # nu_a, eq. (21)
WATER_KINEMATIC_VISCOSITY_M2_S = 1.0e-6   # nu, eq. (20)
SURFACE_TENSION_M3_S2 = 7.4e-5            # gamma = sigma / rho_w, eq. (12)
K_GAMMA_RAD_M = math.sqrt(GRAVITY_MPS2 / SURFACE_TENSION_M3_S2)  # k_gamma, eq. (13) text

# f(x) of eq. (25) is normalized by its value at x = F_NORMALIZATION_X (k = 2 k_gamma), not
# at infinity: the erf steps of eq. (24) leave a 1e-5 tail, so the integral to infinity
# diverges. Eqs. (23)-(25) are confirmed as printed (pp. 2-6, 2-7), so this normalization
# stays.
F_NORMALIZATION_X = 2.0

# Wavenumber range where B_K is integrated: it vanishes below (C_beta < 0) and above
# (viscosity) well inside.
K_LOWER_RAD_M = 1.0e-2
K_UPPER_RAD_M = 3.0e4


# --- wind --------------------------------------------------------------------------------

@dataclass(frozen=True)
class Wind:
    speed_mps: float               # U10
    friction_velocity_mps: float   # u*
    roughness_m: float             # z0


def roughness_length(friction_mps: float) -> float:
    """z0 = a* u*^2 / g + a_nu nu_a / u* (KHCC eq. 21)."""
    return (CHARNOCK * friction_mps ** 2 / GRAVITY_MPS2
            + SMOOTH_FLOW_COEFFICIENT * AIR_KINEMATIC_VISCOSITY_M2_S / friction_mps)


def wind_from_speed(speed_mps: float) -> Wind:
    """u* from U10 = (u*/kappa) ln(10 / z0), by fixed-point iteration."""
    if speed_mps <= 0.0:
        return Wind(0.0, 0.0, 0.0)
    friction = 0.035 * speed_mps
    for _ in range(500):
        updated = VON_KARMAN * speed_mps / math.log(10.0 / roughness_length(friction))
        converged = abs(updated - friction) <= 1e-15 * speed_mps
        friction = updated
        if converged:
            break
    return Wind(speed_mps, friction, roughness_length(friction))


def wind_at_height(wind: Wind, height_m: float) -> float:
    """U(z) = U10 ln(z / z0) / ln(10 / z0) (Cox-Munk U12.5)."""
    return wind.speed_mps * math.log(height_m / wind.roughness_m) / math.log(10.0 / wind.roughness_m)


# --- dispersion --------------------------------------------------------------------------

def angular_frequency(k_rad_m):
    """omega^2 = g k + gamma k^3 (KHCC eq. 12)."""
    k = np.asarray(k_rad_m, dtype=float)
    return np.sqrt(GRAVITY_MPS2 * k + SURFACE_TENSION_M3_S2 * k ** 3)


def phase_speed(k_rad_m):
    k = np.asarray(k_rad_m, dtype=float)
    return angular_frequency(k) / k


# --- tuning functions of KHCC eqs. (22)-(26) ----------------------------------------------

_erf = np.vectorize(math.erf, otypes=[float])


def _step(x):
    """U(x) = (erf(2x) + 1) / 2 (KHCC eq. 24 text)."""
    return 0.5 * (_erf(2.0 * np.asarray(x, dtype=float)) + 1.0)


def capillary_filter(k_hat):
    """phi(k hat) = U(k hat - k_l) - U(k hat - k_h), k_l = 1.5, k_h = k_gamma / k_wb
    (KHCC eq. 24); k hat = k / k_gamma."""
    k_high = K_GAMMA_RAD_M / K_BREAKING_RAD_M
    return _step(np.asarray(k_hat) - FILTER_LOW) - _step(np.asarray(k_hat) - k_high)


@functools.lru_cache(maxsize=1)
def _f_table():
    """f(x) = integral_0^x phi(1/x') dx' / normalization: KHCC eq. (25), p. 2-6, confirmed as
    printed, with f'(x) = phi(1/x) (eq. 23)."""
    x = np.linspace(0.0, F_NORMALIZATION_X, 40001)
    integrand = np.zeros_like(x)
    integrand[1:] = capillary_filter(1.0 / x[1:])
    cumulative = np.concatenate([[0.0], np.cumsum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(x))])
    return x, cumulative / cumulative[-1]


def transition_function(k_rad_m):
    """f(k / k_gamma): 0 at k < k_wb, 1 from about k_gamma on; normalized at 2 k_gamma and
    clamped to [0, 1], so 1 <= n <= n_g."""
    x, f = _f_table()
    return np.clip(np.interp(np.asarray(k_rad_m, dtype=float) / K_GAMMA_RAD_M, x, f, right=1.0), 0.0, 1.0)


def inverse_n(k_rad_m):
    """1/n = (1 - 1/n_g) f(k/k_gamma) + 1/n_g (KHCC eq. 22)."""
    return (1.0 - 1.0 / N_GRAVITY) * transition_function(k_rad_m) + 1.0 / N_GRAVITY


# --- the short-wave spectrum B_K -----------------------------------------------------------

class ShortWaveSpectrum:
    """B_K(k, phi) of KHCC eq. (17) for one wind; phi from the wind direction."""

    def __init__(self, wind: Wind):
        self.wind = wind
        self.mean_growth_parameter = MEAN_GROWTH_PARAMETER  # C_beta bar

    @functools.cached_property
    def breakpoints(self) -> tuple[float, ...]:
        """Wavenumbers where B_K has a kink: the zero crossings k_0 of beta_nu (the same for
        every phi), and k_gamma^2 / k_0, where the parasitic source switches on. Quadrature
        panels end there."""
        if self.wind.speed_mps <= 0.0:
            return ()
        k = np.logspace(-3.0, 5.0, 4001)
        sign = np.sign(self.effective_growth(k, 0.0))
        roots = []
        for index in np.nonzero(sign[:-1] != sign[1:])[0]:
            low, high = k[index], k[index + 1]
            low_sign = sign[index]
            for _ in range(80):
                middle = math.sqrt(low * high)
                if np.sign(self.effective_growth(middle, 0.0)) == low_sign:
                    low = middle
                else:
                    high = middle
            roots.append(math.sqrt(low * high))
        return tuple(sorted(roots + [K_GAMMA_RAD_M ** 2 / root for root in roots]))

    def growth_parameter(self, k_rad_m):
        """C_beta = 1.5 (rho_a/rho_w)(kappa^-1 ln(pi/(k z0)) - c/u*) (KHCC eq. 19, p. 2-5)."""
        k = np.asarray(k_rad_m, dtype=float)
        return GROWTH_COEFFICIENT * AIR_WATER_DENSITY_RATIO * (
            np.log(math.pi / (k * self.wind.roughness_m)) / VON_KARMAN
            - phase_speed(k) / self.wind.friction_velocity_mps)

    def effective_growth(self, k_rad_m, phi_rad):
        """beta_nu = (C_beta u*^2/c^2 - 4 nu k^2/omega) exp(-dphi^2) (KHCC eq. 20), dphi
        wrapped to [-pi, pi]."""
        k = np.asarray(k_rad_m, dtype=float)
        wind_term = self.growth_parameter(k) * (self.wind.friction_velocity_mps / phase_speed(k)) ** 2
        viscous = 4.0 * WATER_KINEMATIC_VISCOSITY_M2_S * k ** 2 / angular_frequency(k)
        return (wind_term - viscous) * np.exp(-wrap_angle(np.asarray(phi_rad, dtype=float)) ** 2)

    def alpha(self, k_rad_m):
        """ln alpha = ln a - (1/n) ln C_beta bar (KHCC eq. 26), C_beta bar = 0.024."""
        return np.exp(math.log(SATURATION_CONSTANT)
                      - inverse_n(k_rad_m) * math.log(self.mean_growth_parameter))

    def _no_capillary_source(self, k_rad_m, phi_rad):
        """eq. (17) with I_pc = 0: alpha beta_nu^(1/n) where beta_nu > 0."""
        beta = np.maximum(self.effective_growth(k_rad_m, phi_rad), 0.0)
        return self.alpha(k_rad_m) * beta ** inverse_n(k_rad_m)

    def parasitic_source(self, k_rad_m, phi_rad):
        """I_pc(k) = beta_nu(k_g) B(k_g) phi(k/k_gamma), k_g = k_gamma^2 / k (KHCC eqs. 14,
        16). B(k_g) is taken without its own parasitic source (k_g lies outside the filter)."""
        k = np.asarray(k_rad_m, dtype=float)
        k_generating = K_GAMMA_RAD_M ** 2 / k
        beta_generating = np.maximum(self.effective_growth(k_generating, phi_rad), 0.0)
        return (beta_generating * self._no_capillary_source(k_generating, phi_rad)
                * capillary_filter(k / K_GAMMA_RAD_M))

    def saturation(self, k_rad_m, phi_rad):
        """B_K = alpha/2^(1/n) [beta_nu + (beta_nu^2 + 4 I_pc/alpha)^(1/2)]^(1/n) (KHCC eq. 17)."""
        if self.wind.speed_mps <= 0.0:
            return np.zeros(np.broadcast(np.asarray(k_rad_m), np.asarray(phi_rad)).shape)
        k = np.asarray(k_rad_m, dtype=float)
        alpha = self.alpha(k)
        exponent = inverse_n(k)
        beta = self.effective_growth(k, phi_rad)
        source = self.parasitic_source(k, phi_rad)
        bracket = np.maximum(beta + np.sqrt(beta ** 2 + 4.0 * source / alpha), 0.0)
        return alpha / 2.0 ** exponent * bracket ** exponent

    def folded(self, k_rad_m, phi_rad):
        """B_K,f = (B(phi) + B(phi + pi)) / 2 (KHCC eq. 2)."""
        return 0.5 * (self.saturation(k_rad_m, phi_rad) + self.saturation(k_rad_m, phi_rad + math.pi))

    def omnidirectional(self, k_rad_m):
        """B(k) = int B(k, phi) dphi."""
        angle, w = angle_nodes()
        k = np.atleast_1d(np.asarray(k_rad_m, dtype=float))
        return np.sum(w[None, :] * self.saturation(k[:, None], angle[None, :]), axis=1)

    def spreading(self, k_rad_m: float, phi_rad):
        """The angular distribution at k: B_K(k, phi) / int B_K(k, phi') dphi'."""
        total = float(self.omnidirectional(k_rad_m)[0])
        return self.saturation(k_rad_m, phi_rad) / total if total > 0 else np.zeros_like(phi_rad)

    def slope_variances(self, k_low: float, k_high: float, panels: int = 200) -> dict[str, float]:
        """Slope variance over [k_low, k_high): total, up(wind) and cross (KHCC eqs. 29, 36-37)."""
        if not k_high > k_low:
            return {"total": 0.0, "up": 0.0, "cross": 0.0}
        grid = split_polar_grid(k_low, k_high, self.breakpoints, panels=panels)
        b = self.saturation(grid.k, grid.angle)
        return {"total": grid.integrate(b), "up": grid.integrate(b * np.cos(grid.angle) ** 2),
                "cross": grid.integrate(b * np.sin(grid.angle) ** 2)}


# --- Bragg weights at k_B: spreading variants -------------------------------------------

def bragg_weight_toward(spectrum: ShortWaveSpectrum, k_bragg: float, phi_h: float,
                        variant: str) -> float:
    """w+ = B(k_B, phi_h + pi) / [B(k_B, phi_h + pi) + B(k_B, phi_h)]: the share of the Bragg
    power from waves traveling toward the radar (Y19 eq. 4).
      V1: B_K as transcribed (viscosity included);
      V2: the gravity-range bound B proportional to exp(-dphi^2 / n_g), no viscosity;
      Y19: sech^2(dphi), reported only."""
    toward, away = phi_h + math.pi, phi_h
    if variant == "V1":
        b_toward = float(spectrum.saturation(k_bragg, toward))
        b_away = float(spectrum.saturation(k_bragg, away))
    elif variant == "V2":
        b_toward = math.exp(-wrap_angle(toward) ** 2 / N_GRAVITY)
        b_away = math.exp(-wrap_angle(away) ** 2 / N_GRAVITY)
    elif variant == "Y19":
        b_toward = 1.0 / math.cosh(wrap_angle(toward)) ** 2
        b_away = 1.0 / math.cosh(wrap_angle(away)) ** 2
    else:
        raise ValueError(f"unknown spreading variant {variant}")
    total = b_toward + b_away
    return b_toward / total if total > 0 else 0.5


# --- sigma0 components (KHCC sections 2 and 4) --------------------------------------------

def bragg_coefficients(incidence_rad):
    """|G_v|^2 and |G_h|^2 of KHCC eqs. (3)-(4) (Plant 1986, eps = 81)."""
    theta = np.asarray(incidence_rad, dtype=float)
    cos_theta, sin_theta = np.cos(theta), np.sin(theta)
    vertical = cos_theta ** 4 * (1.0 + sin_theta ** 2) ** 2 / (cos_theta + 0.111) ** 4
    horizontal = cos_theta ** 4 / (0.111 * cos_theta + 1.0) ** 4
    return vertical, horizontal


def sigma0_bragg_pure(spectrum: ShortWaveSpectrum, k_radar: float, incidence_rad: float,
                      phi_h: float, polarization: str) -> float:
    """sigma_br0 = pi |G_p|^2 B_K,f(k_B, phi_h) / sin^4 theta, k_B = 2 k_r sin theta: KHCC
    eq. (1), 16 pi k_r^4 |G_p|^2 F_r with F = B / k^4."""
    vertical, horizontal = bragg_coefficients(incidence_rad)
    coefficient = float(vertical if polarization == "VV" else horizontal)
    k_bragg = 2.0 * k_radar * math.sin(incidence_rad)
    return (math.pi * coefficient * float(spectrum.folded(k_bragg, phi_h))
            / math.sin(incidence_rad) ** 4)


def tilt_coefficient(spectrum: ShortWaveSpectrum, k_radar: float, incidence_rad: float, phi_h: float,
                     polarization: str, step_rad: float = 1e-3) -> float:
    """g_p = (d^2 sigma_br0 / d theta^2) / (2 sigma_br0), central difference with step 1e-3 rad,
    k_B(theta) included (KHCC eq. 32; eq. 33's cross-polarization term excluded)."""
    def sigma(theta):
        return sigma0_bragg_pure(spectrum, k_radar, theta, phi_h, polarization)
    center = sigma(incidence_rad)
    second = (sigma(incidence_rad + step_rad) - 2.0 * center + sigma(incidence_rad - step_rad)) / step_rad ** 2
    return second / (2.0 * center)


def sigma0_bragg(spectrum: ShortWaveSpectrum, k_radar: float, incidence_rad: float, phi_h: float,
                 polarization: str, slope_variance_in_plane: float) -> float:
    """sigma_br = sigma_br0 (1 + g_p s_i^2) (KHCC eq. 31, pure tilt)."""
    return (sigma0_bragg_pure(spectrum, k_radar, incidence_rad, phi_h, polarization)
            * (1.0 + tilt_coefficient(spectrum, k_radar, incidence_rad, phi_h, polarization)
               * slope_variance_in_plane))


def sigma0_specular(incidence_rad: float, slope_variance_in_plane: float, slope_variance_cross: float,
                    reflectivity: float = SPECULAR_REFLECTIVITY) -> float:
    """|R|^2 sec^4 theta / (2 s_i s_perp) exp(-tan^2 theta / (2 s_i^2)) (KHCC eq. 8)."""
    if slope_variance_in_plane <= 0.0 or slope_variance_cross <= 0.0:
        return 0.0
    return (reflectivity / math.cos(incidence_rad) ** 4
            / (2.0 * math.sqrt(slope_variance_cross * slope_variance_in_plane))
            * math.exp(-math.tan(incidence_rad) ** 2 / (2.0 * slope_variance_in_plane)))


def sigma0_breaker(incidence_rad):
    """sigma_wb0 = (sec^4 theta exp(-tan^2 theta / s_wb^2) + eps_wb) / s_wb^2 (KHCC eq. 60,
    p. 2-17)."""
    theta = np.asarray(incidence_rad, dtype=float)
    return (np.cos(theta) ** -4 * np.exp(-np.tan(theta) ** 2 / BREAKER_MSS)
            + BREAKER_SIDE_EPSILON) / BREAKER_MSS


def breaker_incidence_slope(incidence_rad):
    """M_wb = d ln sigma_wb0 / d theta of eq. (60), in closed form (KHCC eq. 55, p. 2-16):
    sec^4 exp(-tan^2/s^2) tan theta (4 - 2 sec^2 theta / s^2) / (sec^4 exp(..) + eps_wb)."""
    theta = np.asarray(incidence_rad, dtype=float)
    tangent, secant2 = np.tan(theta), np.cos(theta) ** -2
    specular = secant2 ** 2 * np.exp(-tangent ** 2 / BREAKER_MSS)
    return specular * tangent * (4.0 - 2.0 * secant2 / BREAKER_MSS) / (specular + BREAKER_SIDE_EPSILON)


def sigma0_breaker_azimuthal(incidence_rad, phi_h, mean_cosine: float,
                             tilt_rad: float = BREAKER_TILT_RAD):
    """sigma_wb = sigma_wb0 (1 + M_wb theta_wb <cos>_Lambda cos phi_h) (KHCC eq. 55, p. 2-16),
    theta_wb = 0.05. With M_wb < 0 and <cos> > 0, the
    upwind look (phi_h = pi) sees the breakers' forward faces and the larger sigma_wb."""
    return sigma0_breaker(incidence_rad) * (1.0 + breaker_incidence_slope(incidence_rad) * tilt_rad
                                            * mean_cosine * np.cos(np.asarray(phi_h, dtype=float)))


def breaking_wavenumber_limit(k_radar: float) -> float:
    """k_wb = min(b_r k_r, 2 pi / 0.15) (KHCC [56])."""
    return min(BREAKER_RADAR_RATIO * k_radar, K_BREAKING_RAD_M)


@dataclass(frozen=True)
class BreakerNodes:
    """Quadrature of the breaker density over (ln k, phi) on k_wb/100 <= k <= k_wb."""

    k: np.ndarray            # (n_k, 1)
    angle: np.ndarray        # (1, n_angle), from the wind
    lengths: np.ndarray      # Lambda(k, phi) k times the quadrature weight (eq. 57)
    density: np.ndarray      # beta+ B_K times the quadrature weight w


@functools.lru_cache(maxsize=64)
def _breaker_nodes(speed_mps: float, k_upper: float, panels: int) -> BreakerNodes:
    spectrum = ShortWaveSpectrum(wind_from_speed(speed_mps))
    grid = split_polar_grid(BREAKER_LOWER_RATIO * k_upper, k_upper, spectrum.breakpoints, panels=panels)
    b = spectrum.saturation(grid.k, grid.angle)
    n = 1.0 / inverse_n(grid.k)
    lengths = 0.5 * (b / spectrum.alpha(grid.k)) ** (n + 1.0)       # Lambda k, eq. (57)
    density = np.maximum(spectrum.effective_growth(grid.k, grid.angle), 0.0) * b
    return BreakerNodes(grid.k, grid.angle, lengths * grid.weight, density * grid.weight)


def breaker_nodes(wind: Wind, k_upper: float, panels: int = 50) -> BreakerNodes:
    """50 Gauss-Legendre panels of order 8 = 400 nodes in ln k, 848 in angle (>= 400 x 720)."""
    return _breaker_nodes(wind.speed_mps, k_upper, panels)


def breaking_fraction(wind: Wind, k_upper: float, panels: int = 50) -> float:
    """q_T = c_q int int Lambda(k, phi) dphi dk, Lambda = (1/2k)(B/alpha)^(n+1) (KHCC eqs.
    56-57, p. 2-16, confirmed), over k_wb/100 <= k <= k_wb."""
    if wind.speed_mps <= 0.0:
        return 0.0
    return BREAKING_CQ * float(np.sum(breaker_nodes(wind, k_upper, panels).lengths))


def breaker_mean_cosine(wind: Wind, k_upper: float, panels: int = 50) -> float:
    """<cos>_Lambda = int int cos(phi) Lambda dphi dk / int int Lambda dphi dk over
    k_wb/100 <= k <= k_wb (KHCC eq. 55): the breakers' mean direction relative to the wind."""
    if wind.speed_mps <= 0.0:
        return 0.0
    nodes = breaker_nodes(wind, k_upper, panels)
    return float(np.sum(nodes.lengths * np.cos(nodes.angle)) / np.sum(nodes.lengths))


@functools.lru_cache(maxsize=1)
def breaking_fraction_scale() -> float:
    """kappa_q = sum q_T,i Q_i / sum q_T,i^2: least squares of q_S = kappa_q q_T on the published
    (3%, 18%) at U10 = (10, 20) m/s, with q_T at k_wb = 2 pi/0.15 (the
    model's normalization of c_q)."""
    transcribed = [breaking_fraction(wind_from_speed(speed), K_BREAKING_RAD_M)
                   for speed, _ in PUBLISHED_BREAKING_FRACTIONS]
    published = [value for _, value in PUBLISHED_BREAKING_FRACTIONS]
    return (sum(t * p for t, p in zip(transcribed, published)) / sum(t * t for t in transcribed))


def breaking_fraction_variant(wind: Wind, k_upper: float, variant: str = "q_S") -> float:
    """q_S = kappa_q q_T, the model's breaking fraction (the default), or q_T as
    transcribed, at the given k_wb."""
    transcribed = breaking_fraction(wind, k_upper)
    if variant == "q_T":
        return transcribed
    if variant == "q_S":
        return breaking_fraction_scale() * transcribed
    raise ValueError(f"unknown breaking-fraction variant {variant}")


def tilt_wavenumber(k_radar: float) -> float:
    """k_t = d k_r: the upper edge of the tilting and specular waves."""
    return TILT_DIVIDING * k_radar


@dataclass(frozen=True)
class Sigma0Components:
    """Linear sigma0 of each component and its share of the total (J05 eq. 1):
    total = (bragg + specular)(1 - q) + breaking_zone q."""

    bragg: float          # sigma_br (two-scale), before the (1 - q) factor
    specular: float
    breaking_zone: float  # sigma_wb (with the eq. 55 tilt term in sigma0_components)
    breaking_fraction: float

    @property
    def total(self) -> float:
        q = self.breaking_fraction
        return (self.bragg + self.specular) * (1.0 - q) + self.breaking_zone * q

    def shares(self) -> dict[str, float]:
        q, total = self.breaking_fraction, self.total
        return {"bragg": self.bragg * (1.0 - q) / total, "specular": self.specular * (1.0 - q) / total,
                "breaking": self.breaking_zone * q / total}


def sigma0_components(spectrum: ShortWaveSpectrum, k_radar: float, incidence_rad: float, phi_h: float,
                      polarization: str, slope_variance_in_plane: float, slope_variance_cross: float,
                      breaking_fraction_value: float, breaker_mean_cosine_value: float) -> Sigma0Components:
    return Sigma0Components(
        bragg=sigma0_bragg(spectrum, k_radar, incidence_rad, phi_h, polarization, slope_variance_in_plane),
        specular=sigma0_specular(incidence_rad, slope_variance_in_plane, slope_variance_cross),
        breaking_zone=float(sigma0_breaker_azimuthal(incidence_rad, phi_h, breaker_mean_cosine_value)),
        breaking_fraction=breaking_fraction_value)


def project_slope_variances(up: float, cross: float, phi_h: float) -> tuple[float, float]:
    """In-plane s_i^2 and cross-plane s_perp^2 (KHCC eqs. 34-35)."""
    cos2, sin2 = math.cos(phi_h) ** 2, math.sin(phi_h) ** 2
    return up * cos2 + cross * sin2, up * sin2 + cross * cos2


def cox_munk_clean(speed_12p5_mps: float) -> dict[str, float]:
    """Cox and Munk (1954) clean-surface fits and their scatter."""
    return {"up": 3.16e-3 * speed_12p5_mps, "cross": 0.003 + 1.92e-3 * speed_12p5_mps,
            "total": 0.003 + 5.12e-3 * speed_12p5_mps,
            "scatter_up": 0.004, "scatter_cross": 0.002, "scatter_total": 0.004}


# --- outputs ----------------------------------------------------------------------------

LOOKS = {"upwind": math.pi, "crosswind": 0.5 * math.pi, "downwind": 0.0}


def reference_tables(wind_speeds=(5.0, 10.0, 15.0, 20.0), incidences_deg=(20.0, 35.0, 50.0),
                     bands=("X", "C"), wavenumbers=(10.0, 30.0, 100.0, 300.0, 1000.0)):
    """B_K and the KHCC sigma0 on their own: tilt and specular slopes from B_K over
    k < k_r/4 (no long-wave part; the Doppler study also uses the sea's spectrum); q_T."""
    spectrum_rows, sigma_rows, data = [], [], []
    scale = breaking_fraction_scale()
    for speed in wind_speeds:
        wind = wind_from_speed(speed)
        spectrum = ShortWaveSpectrum(wind)
        mss = spectrum.slope_variances(K_LOWER_RAD_M, K_UPPER_RAD_M)
        cox_munk = cox_munk_clean(wind_at_height(wind, 12.5))
        omni = spectrum.omnidirectional(np.array(wavenumbers))
        q_by_band = {band: breaking_fraction(wind, breaking_wavenumber_limit(radar_wavenumber_rad_m(band)))
                     for band in bands}
        cosine_by_band = {band: breaker_mean_cosine(wind, breaking_wavenumber_limit(radar_wavenumber_rad_m(band)))
                          for band in bands}
        q_short = breaking_fraction(wind, K_BREAKING_RAD_M)
        entry = {"wind_speed_mps": speed, "friction_velocity_mps": wind.friction_velocity_mps,
                 "roughness_m": wind.roughness_m, "mean_growth_parameter": spectrum.mean_growth_parameter,
                 "mss": mss, "cox_munk": cox_munk, "khcc_figure2_mss": KHCC_FIGURE2_MSS.get(speed),
                 "omnidirectional_saturation": dict(zip(map(str, wavenumbers), omni)),
                 "breaking_fraction_q_T": q_by_band,
                 "breaking_fraction_q_S": {band: scale * q for band, q in q_by_band.items()},
                 "breaker_mean_cosine": cosine_by_band, "breaker_tilt_rad": BREAKER_TILT_RAD,
                 "breaking_fraction_q_T_k_wb_2pi_0p15": q_short, "sigma0": []}
        figure = KHCC_FIGURE2_MSS.get(speed)
        spectrum_rows.append([fmt(speed), fmt(wind.friction_velocity_mps), fmt(mss["total"]),
                              fmt(figure) if figure else "n/a", fmt(cox_munk["total"]),
                              fmt(mss["cross"] / mss["up"])]
                             + [fmt(value) for value in omni]
                             + [f"{fmt(q_by_band[b])} / {fmt(scale * q_by_band[b])}" for b in bands]
                             + [fmt(q_short)])
        for band in bands:
            k_radar = radar_wavenumber_rad_m(band)
            tilt = spectrum.slope_variances(K_LOWER_RAD_M, tilt_wavenumber(k_radar))
            for incidence_deg in incidences_deg:
                theta = math.radians(incidence_deg)
                for look, phi_h in LOOKS.items():
                    in_plane, cross = project_slope_variances(tilt["up"], tilt["cross"], phi_h)
                    for polarization in ("VV", "HH"):
                        components = sigma0_components(spectrum, k_radar, theta, phi_h, polarization,
                                                       in_plane, cross, scale * q_by_band[band],
                                                       cosine_by_band[band])
                        shares = components.shares()
                        entry["sigma0"].append({"band": band, "incidence_deg": incidence_deg, "look": look,
                                                "polarization": polarization, "bragg": components.bragg,
                                                "specular": components.specular,
                                                "breaking_zone": components.breaking_zone,
                                                "total": components.total, "shares": shares})
                        sigma_rows.append([fmt(speed), band, fmt(incidence_deg), look, polarization,
                                           fmt(10 * math.log10(components.total)), fmt(shares["bragg"]),
                                           fmt(shares["specular"]), fmt(shares["breaking"])])
        data.append(entry)
    anchors = [{"wind_speed_mps": speed, "published": value,
                "q_T": breaking_fraction(wind_from_speed(speed), K_BREAKING_RAD_M)}
               for speed, value in PUBLISHED_BREAKING_FRACTIONS]
    for anchor in anchors:
        anchor["q_S"] = scale * anchor["q_T"]
        anchor["residual_q_S"] = anchor["q_S"] - anchor["published"]
    markdown = (
        "# Kudryavtsev short-wave spectrum B_K and KHCC sigma0 (reference)\n\n"
        f"C_beta bar = {MEAN_GROWTH_PARAMETER}; q = q_S; theta_wb = {BREAKER_TILT_RAD}.\n\n"
        "## Breaking-fraction anchor P1 (calibration identity) and the q_S scale\n\n"
        f"kappa_q = {scale:.6g} (least squares on 3% and 18% with q_T at k_wb = 2 pi/0.15).\n\n"
        + markdown_table(["U10 (m/s)", "Published", "q_T", "q_S", "q_S residual"],
                         [[fmt(a["wind_speed_mps"]), fmt(a["published"]), fmt(a["q_T"], 4), fmt(a["q_S"], 4),
                           f"{a['residual_q_S']:+.4f}"] for a in anchors])
        + "\n\n## Spectrum\n\nmss: B_K over all k (KHCC eq. 29); Fig. 2: KHCC's model curve, digitized "
        "(anchor P2, +-0.003); CM: Cox-Munk clean total at U12.5; B(k): omnidirectional saturation; "
        "q_T / q_S at the band's k_wb = min(0.1 k_r, 2 pi/0.15), and q_T at 2 pi/0.15.\n\n"
        + markdown_table(["U10 (m/s)", "u* (m/s)", "mss B_K", "Fig. 2", "mss CM", "cross/up"]
                         + [f"B({k:g})" for k in wavenumbers] + [f"q_T / q_S {b}" for b in bands]
                         + ["q_T 2pi/0.15"], spectrum_rows)
        + "\n\n## sigma0 components\n\nShares of the linear total with q = q_S and the breaking zones' "
        "eq. (55) tilt term. Tilt and specular slopes from B_K over k < k_r/4.\n\n"
        + markdown_table(["U10", "Band", "Incidence", "Look", "Pol", "sigma0 (dB)", "Bragg", "Specular",
                          "Breaking"], sigma_rows))
    return markdown, {"breaking_fraction_scale": scale, "breaking_fraction_anchors": anchors,
                      "khcc_figure2_mss": {str(k): v for k, v in KHCC_FIGURE2_MSS.items()}, "winds": data}


def smoke() -> int:
    checks = Checks("kudryavtsev")
    wind = wind_from_speed(10.0)
    profile = wind.friction_velocity_mps / VON_KARMAN * math.log(10.0 / wind.roughness_m)
    checks.relative("u* solves the log profile with the eq. (21) roughness", profile, 10.0, 1e-12)
    x, f = _f_table()
    checks.check("f rises monotonically from 0 to 1",
                 f[0] == 0.0 and abs(f[-1] - 1.0) < 1e-15 and bool(np.all(np.diff(f) >= -1e-15)))
    checks.check("f is 0 below k_wb, near 1 at k_gamma and 1 at 2 k_gamma",
                 float(transition_function(0.9 * K_BREAKING_RAD_M)) < 1e-3
                 and float(transition_function(K_GAMMA_RAD_M)) > 0.95
                 and float(transition_function(2.0 * K_GAMMA_RAD_M)) == 1.0)
    spectrum = ShortWaveSpectrum(wind)
    k_gravity, phi = 5.0, 0.3
    expected = spectrum.alpha(k_gravity) * spectrum.effective_growth(k_gravity, phi) ** inverse_n(k_gravity)
    checks.relative("eq. (17) reduces to alpha beta^(1/n) without parasitic capillaries",
                    float(spectrum.saturation(k_gravity, phi)), float(expected), 1e-12)
    checks.check("parasitic source vanishes in the gravity range (k = 5, 40 rad/m)",
                 float(np.max(spectrum.parasitic_source(np.array([5.0, 40.0]), 0.0))) < 1e-12)
    k_values = np.array([1.0, 30.0, 300.0, 1500.0])[:, None]
    angles = np.array([0.2, 1.1, 2.5])[None, :]
    checks.check("B_K(k, phi) = B_K(k, -phi): symmetric about the wind axis",
                 np.allclose(spectrum.saturation(k_values, angles), spectrum.saturation(k_values, -angles),
                             rtol=1e-13, atol=0.0))
    checks.check("B_K >= 0 everywhere",
                 bool(np.all(spectrum.saturation(np.logspace(-2, 4.5, 200)[:, None],
                                                 np.linspace(-math.pi, math.pi, 73)[None, :]) >= 0.0)))
    angle, w = angle_nodes()
    checks.relative("spreading at k integrates to 1", float(np.sum(w * spectrum.spreading(300.0, angle))),
                    1.0, 1e-12)
    mss = spectrum.slope_variances(K_LOWER_RAD_M, K_UPPER_RAD_M)
    checks.relative("mss: up + cross = total", mss["up"] + mss["cross"], mss["total"], 1e-12)
    finer = spectrum.slope_variances(K_LOWER_RAD_M, K_UPPER_RAD_M, panels=400)
    checks.relative("mss converged in the quadrature (200 vs 400 panels)", mss["total"], finer["total"], 1e-6)
    split = (spectrum.slope_variances(K_LOWER_RAD_M, 50.0)["total"]
             + spectrum.slope_variances(50.0, K_UPPER_RAD_M)["total"])
    checks.relative("mss additive over bands", split, mss["total"], 1e-6)
    for variant in ("V1", "V2", "Y19"):
        crosswind = bragg_weight_toward(spectrum, 232.0, 0.5 * math.pi, variant)
        checks.check(f"{variant}: crosswind Bragg weights are equal", abs(crosswind - 0.5) < 1e-12)
    upwind_v2 = bragg_weight_toward(spectrum, 232.0, math.pi, "V2")
    checks.relative("V2 upwind weak/strong ratio = exp(-pi^2/5)", (1 - upwind_v2) / upwind_v2,
                    math.exp(-math.pi ** 2 / 5.0), 1e-12)
    k_radar = radar_wavenumber_rad_m("X")
    theta = math.radians(35.0)
    for polarization in ("VV", "HH"):
        pure = sigma0_bragg_pure(spectrum, k_radar, theta, math.pi, polarization)
        checks.relative(f"{polarization}: sigma_br at zero tilt = pure Bragg",
                        sigma0_bragg(spectrum, k_radar, theta, math.pi, polarization, 0.0), pure, 1e-15)
        g_fine = tilt_coefficient(spectrum, k_radar, theta, math.pi, polarization, step_rad=5e-4)
        g = tilt_coefficient(spectrum, k_radar, theta, math.pi, polarization)
        checks.relative(f"{polarization}: g_p converged in the difference step (1e-3 vs 5e-4)", g, g_fine, 1e-4)
    vertical, horizontal = bragg_coefficients(0.0)
    checks.relative("|G_v(0)|^2 = |G_h(0)|^2 at normal incidence", float(vertical), float(horizontal), 1e-15)
    nodes = breaker_nodes(wind, K_BREAKING_RAD_M)
    alpha_gravity = float(spectrum.alpha(10.0))
    # Equal where n = n_g exactly; the erf tail of f makes n depart from 5 by ~1e-4 near k_wb.
    checks.relative("breakers: Lambda k = beta+ B / (2 alpha) in the gravity range (equilibrium form)",
                    float(np.sum(nodes.lengths)), float(np.sum(nodes.density)) / (2.0 * alpha_gravity), 1e-3)
    finer = breaking_fraction(wind, K_BREAKING_RAD_M, panels=100)
    checks.relative("q converged in the quadrature (400 vs 800 k nodes)",
                    breaking_fraction(wind, K_BREAKING_RAD_M), finer, 1e-6)
    calm = Wind(0.0, 0.0, 0.0)
    checks.check("no wind: zero spectrum and q = 0",
                 float(np.max(ShortWaveSpectrum(calm).saturation(np.array([1.0, 100.0]), 0.0))) == 0.0
                 and breaking_fraction(calm, K_BREAKING_RAD_M) == 0.0)
    # Published anchors P1-P3.
    scale = breaking_fraction_scale()
    transcribed = [breaking_fraction(wind_from_speed(s), K_BREAKING_RAD_M) for s, _ in PUBLISHED_BREAKING_FRACTIONS]
    published = [value for _, value in PUBLISHED_BREAKING_FRACTIONS]
    normal_equation = sum(t * (p - scale * t) for t, p in zip(transcribed, published))
    checks.check("kappa_q solves the least-squares normal equation", abs(normal_equation) <= 1e-15)
    checks.relative("q_S = kappa_q q_T", breaking_fraction_variant(wind, 20.0, "q_S"),
                    scale * breaking_fraction_variant(wind, 20.0, "q_T"), 1e-15)
    checks.relative("q defaults to q_S", breaking_fraction_variant(wind, 20.0),
                    breaking_fraction_variant(wind, 20.0, "q_S"), 0.0)
    for (speed, value), q_t in zip(PUBLISHED_BREAKING_FRACTIONS, transcribed):
        checks.check(f"P1 (calibration identity): q_S at U10 = {speed:g} m/s, k_wb = 2 pi/0.15, "
                     f"published {100 * value:.0f}% +- 0.5 point", abs(scale * q_t - value) <= 0.005,
                     f"q_S = {100 * scale * q_t:.2f}% (residual {scale * q_t - value:+.4f}), "
                     f"q_T = {100 * q_t:.2f}%, kappa_q = {scale:.4f}")
    checks.check("C_beta bar = 0.024 at every wind",
                 all(ShortWaveSpectrum(wind_from_speed(s)).mean_growth_parameter == 0.024 for s in (5.0, 15.0)))
    for speed, figure in KHCC_FIGURE2_MSS.items():
        total = ShortWaveSpectrum(wind_from_speed(speed)).slope_variances(K_LOWER_RAD_M, K_UPPER_RAD_M)["total"]
        checks.check(f"P2: mss of B_K at U10 = {speed:g} m/s against KHCC Fig. 2 (digitized) +- 0.003",
                     abs(total - figure) <= FIGURE2_TOLERANCE, f"mss {total:.4f}, Fig. 2 {figure:.4f}")
    k_bragg = 2.0 * radar_wavenumber_rad_m("X") * math.sin(math.radians(35.0))
    checks.report("f(k_B), n(k_B) at X 35 deg (reported per case in the Doppler study)",
                  f"f = {float(transition_function(k_bragg)):.4f}, n = {1.0 / float(inverse_n(k_bragg)):.4f}")
    checks.check("tilt band k_t = k_r/4: 50.56 (X), 28.32 (C) rad/m",
                 abs(tilt_wavenumber(radar_wavenumber_rad_m("X")) - 50.56) < 5e-3
                 and abs(tilt_wavenumber(radar_wavenumber_rad_m("C")) - 28.32) < 5e-3)
    breaker_db = 10.0 * math.log10(float(sigma0_breaker(math.radians(45.0))))
    checks.check("P3: sigma_wb0(45 deg) = -8.8 dB +- 0.15 dB", abs(breaker_db + 8.8) <= 0.15,
                 f"{breaker_db:.2f} dB")
    # Breaking zones' azimuthal tilt term (KHCC eq. 55, theta_wb = 0.05).
    for incidence_deg in (20.0, 45.0):
        angle, step = math.radians(incidence_deg), 1e-5
        numeric = (math.log(float(sigma0_breaker(angle + step)))
                   - math.log(float(sigma0_breaker(angle - step)))) / (2.0 * step)
        checks.relative(f"M_wb closed form = d ln sigma_wb0 / d theta at {incidence_deg:g} deg",
                        float(breaker_incidence_slope(angle)), numeric, 1e-7)
    mean_cosine = breaker_mean_cosine(wind, breaking_wavenumber_limit(k_radar))
    checks.check("breakers move downwind: <cos>_Lambda > 0", 0.0 < mean_cosine <= 1.0, f"<cos> = {mean_cosine:.4f}")
    upwind_wb = float(sigma0_breaker_azimuthal(theta, math.pi, mean_cosine))
    downwind_wb = float(sigma0_breaker_azimuthal(theta, 0.0, mean_cosine))
    base_wb = float(sigma0_breaker(theta))
    checks.check("sigma_wb: upwind > downwind, crosswind = sigma_wb0, up/down mean = sigma_wb0",
                 upwind_wb > downwind_wb
                 and abs(float(sigma0_breaker_azimuthal(theta, 0.5 * math.pi, mean_cosine)) - base_wb) <= 1e-15 * base_wb
                 and abs(0.5 * (upwind_wb + downwind_wb) - base_wb) <= 1e-14 * base_wb,
                 f"upwind/downwind {10 * math.log10(upwind_wb / downwind_wb):.3f} dB at 35 deg")
    reference_tables(wind_speeds=(10.0,), incidences_deg=(35.0,), bands=("X",), wavenumbers=(100.0,))
    checks.check("reference tables build", True)
    return checks.finish()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output-dir", type=Path, help="write kudryavtsev.md and .json here")
    parser.add_argument("--smoke", action="store_true", help="internal-consistency checks only")
    arguments = parser.parse_args()
    if arguments.smoke:
        return smoke()
    if arguments.output_dir is None:
        parser.error("--output-dir is required without --smoke")
    markdown, data = reference_tables()
    write_outputs(arguments.output_dir, "kudryavtsev", markdown, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())

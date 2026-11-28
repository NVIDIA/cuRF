# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reference values for the sea-clutter review, in numpy.

- The empirical mean sigma0 the clutter mechanism is calibrated to: VV from
  CMOD5.N (C band, Hersbach 2008, ECMWF TM 554) and XMOD2 (X band, Li and Lehner 2014), and
  HH = VV / PR with the Mouche et al. (2005) ratio at C band and the TerraSAR-X Thompson ratio
  (alpha = 1.65) at X band. Transcribed from src/simulation/sea_clutter/physics/empirical_mean.cuh,
  whose coefficients are checked against the papers, with the same validity boxes.
- The K-distribution amplitude density and three estimators of its shape nu.
- The empirical K shape model of Ward, Tough and Watts (Sea Clutter: Scattering, the K
  Distribution and Radar Performance, IET, 2006; 2nd ed. 2013):
  log10 nu = (2/3) log10(grazing_deg) + (5/8) log10(A_c) - k_pol - cos(2 theta_sw) / 3,
  k_pol = 1.39 (VV) or 2.09 (HH). It was fitted to low-grazing data (0.1-10 deg), so at the
  review's 40-75 deg grazing it is an extrapolation, reported only as an indication.

Azimuth convention: azimuth_rad is the horizontal look direction (radar to cell) minus the
direction the wind blows toward, so 0 looks downwind and pi upwind (as in the mechanism).
"""

import math

import numpy as np
from scipy import optimize, special

# Validity boxes (incidence low, high in deg; wind low, high in m/s), empirical_mean.cuh.
CMOD5N_VALIDITY = (18.0, 65.0, 2.0, 35.0)
XMOD2_VALIDITY = (20.0, 45.0, 2.0, 20.0)
MOUCHE_VALIDITY = (10.0, 43.0, 4.0, 16.0)
TSX_RATIO_VALIDITY = (20.0, 45.0, 2.0, 20.0)


def validity_box(band, horizontal):
    vv = CMOD5N_VALIDITY if band == "c" else XMOD2_VALIDITY
    if not horizontal:
        return vv
    ratio = MOUCHE_VALIDITY if band == "c" else TSX_RATIO_VALIDITY
    return (max(vv[0], ratio[0]), min(vv[1], ratio[1]), max(vv[2], ratio[2]), min(vv[3], ratio[3]))


def inside_validity(band, horizontal, wind_mps, incidence_low_deg, incidence_high_deg):
    box = validity_box(band, horizontal)
    return box[0] <= incidence_low_deg and incidence_high_deg <= box[1] and box[2] <= wind_mps <= box[3]


def cmod5n(wind, cos_phi, cos_2phi, incidence_deg):
    c = [0.0, -0.6878, -0.7957, 0.3380, -0.1728, 0.0000, 0.0040, 0.1103, 0.0159, 6.7329, 2.7713,
         -2.2885, 0.4971, -0.7250, 0.0450, 0.0066, 0.3222, 0.0120, 22.7000, 2.0813, 3.0000,
         8.3659, -3.3428, 1.3236, 6.2437, 2.3893, 0.3249, 4.1590, 1.6930]
    x = (np.asarray(incidence_deg, float) - 40.0) / 25.0
    xx = x * x
    a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx
    a1 = c[5] + c[6] * x
    a2 = c[7] + c[8] * x
    gamma = c[9] + c[10] * x + c[11] * xx
    s0 = c[12] + c[13] * x
    s = a2 * wind
    a3 = 1.0 / (1.0 + np.exp(-np.maximum(s, s0)))
    a3 = np.where(s < s0, a3 * np.power(np.abs(s / s0), s0 * (1.0 - a3)), a3)
    b0 = np.power(a3, gamma) * np.power(10.0, a0 + a1 * wind)
    b1 = c[15] * wind * (0.5 + x - np.tanh(4.0 * (x + c[16] + c[17] * wind)))
    b1 = (c[14] * (1.0 + x) - b1) / (np.exp(0.34 * (wind - c[18])) + 1.0)
    y0, exponent = c[19], c[20]
    a = y0 - (y0 - 1.0) / exponent
    b = 1.0 / (exponent * (y0 - 1.0) ** (exponent - 1.0))
    v0 = c[21] + c[22] * x + c[23] * xx
    d1 = c[24] + c[25] * x + c[26] * xx
    d2 = c[27] + c[28] * x
    v2 = wind / v0 + 1.0
    v2 = np.where(v2 < y0, a + b * np.power(np.maximum(v2 - 1.0, 0.0), exponent), v2)
    b2 = (-d1 + d2 * v2) * np.exp(-v2)
    return b0 * np.power(1.0 + b1 * cos_phi + b2 * cos_2phi, 1.6)


def xmod2(wind, cos_phi, cos_2phi, incidence_deg):
    c = [0.0, -1.3434, -0.7179, 0.2562, -0.2612, 0.0312, 0.0094, 0.2527, 0.0515, 4.3308, 0.2745,
         -2.0974, -5.0261, -0.4141, -0.0004, 0.0417, -0.0197, 0.0184, 0.0085, -0.0145, -0.0009,
         -0.0004, 0.0011, 7.4878, 0.8279, 19.6282, -14.6501, 14.4326, -0.0314, 0.1610, 0.1393,
         0.6362, -0.0291]
    p = 0.625
    v = wind
    x = (np.asarray(incidence_deg, float) - 36.0) / 17.0
    xx = x * x
    a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx
    a1 = c[5] + c[6] * x
    a2 = c[7] + c[8] * x
    gamma = c[9] + c[10] * x + c[11] * xx
    s0 = c[12] + c[13] * x
    s = a2 * v
    g0 = 1.0 / (1.0 + np.exp(-s0))
    f = np.where(s >= s0, 1.0 / (1.0 + np.exp(-s)), np.power(np.abs(s / s0), s0 * (1.0 - g0)) * g0)
    b0 = np.power(10.0, a0 + a1 * v) * np.power(f, gamma)
    b1 = (c[14] + c[15] * x + c[16] * xx) + (c[17] + c[18] * x + c[19] * xx) * v + (
        c[20] + c[21] * x + c[22] * xx) * v * v
    y0, exponent = c[23], c[24]
    a = y0 - (y0 - 1.0) / exponent
    b = 1.0 / (exponent * (y0 - 1.0) ** (exponent - 1.0))
    v0 = c[25] + c[26] * x + c[27] * xx
    d1 = c[28] + c[29] * x + c[30] * xx
    d2 = c[31] + c[32] * x
    y = (v + v0) / v0
    v2 = np.where(y < y0, a + b * np.power(np.maximum(y - 1.0, 0.0), exponent), y)
    b2 = (-d1 + d2 * v2) * np.exp(-v2)
    z = np.power(b0, p) * (1.0 + b1 * cos_phi + b2 * cos_2phi)
    return np.power(z, 1.0 / p)


def mouche_ratio(cos_phi, cos_2phi, incidence_deg):
    incidence_deg = np.asarray(incidence_deg, float)
    upwind = 6.50704e-3 * np.exp(1.28983e-1 * incidence_deg) + 9.92839e-1
    crosswind = 7.82194e-3 * np.exp(1.21405e-1 * incidence_deg) + 9.92839e-1
    downwind = 5.98416e-3 * np.exp(1.40952e-1 * incidence_deg) + 9.92885e-1
    c0 = (upwind + downwind + 2.0 * crosswind) / 4.0
    c1 = (upwind - downwind) / 2.0
    c2 = (upwind + downwind - 2.0 * crosswind) / 4.0
    return c0 + c1 * cos_phi + c2 * cos_2phi


def tsx_ratio(incidence_deg):
    t2 = np.tan(np.radians(incidence_deg)) ** 2
    return ((1.0 + 2.0 * t2) / (1.0 + 1.65 * t2)) ** 2


def empirical_sigma0(band, horizontal, wind_mps, incidence_deg, azimuth_rad):
    """The empirical mean sigma0 (linear); azimuth from the wind's "toward" direction."""
    cos_phi = -np.cos(azimuth_rad)
    cos_2phi = np.cos(2.0 * np.asarray(azimuth_rad, float))
    if band == "c":
        vv = cmod5n(wind_mps, cos_phi, cos_2phi, incidence_deg)
        return vv / mouche_ratio(cos_phi, cos_2phi, incidence_deg) if horizontal else vv
    vv = xmod2(wind_mps, cos_phi, cos_2phi, incidence_deg)
    return vv / tsx_ratio(incidence_deg) if horizontal else vv


# --- K distribution ---------------------------------------------------------------------------


def k_amplitude_pdf(amplitude, nu):
    """K amplitude density for unit mean intensity: 4 nu^((nu+1)/2) a^nu K_(nu-1)(2 a sqrt nu)
    / Gamma(nu)."""
    a = np.asarray(amplitude, float)
    log = (math.log(4.0) + 0.5 * (nu + 1.0) * math.log(nu) + nu * np.log(np.maximum(a, 1e-300))
           - special.gammaln(nu) + log_bessel_k(nu - 1.0, np.maximum(2.0 * a * math.sqrt(nu), 1e-300)))
    return np.where(a > 0, np.exp(log), 0.0)


def rayleigh_pdf(amplitude):
    """Amplitude density of unit-mean-intensity complex Gaussian speckle."""
    a = np.asarray(amplitude, float)
    return 2.0 * a * np.exp(-a * a)


def k_shape_estimates(intensity):
    """Shape nu of unit-normalized intensity samples: moments, z log z and maximum likelihood.

    Moments: <I^2>/<I>^2 = 2 (1 + 1/nu). z log z (Blacknell and Tough 2001): <I ln I>/<I> -
    <ln I> = 1 + 1/nu for gamma texture times exponential speckle. ML: the K intensity
    likelihood maximized over ln nu in [ln 0.05, ln 1000]. Infinite or 1000 means no texture
    the estimator can resolve."""
    i = np.asarray(intensity, float)
    i = i[i > 0] / np.mean(i)
    ratio = np.mean(i * i) / 2.0 - 1.0
    moments = 1.0 / ratio if ratio > 0 else math.inf
    u = np.mean(i * np.log(i)) - np.mean(np.log(i)) - 1.0
    zlogz = 1.0 / u if u > 0 else math.inf

    def negative_log_likelihood(log_nu):
        nu = math.exp(log_nu)
        # Intensity density 2 nu^((nu+1)/2) I^((nu-1)/2) K_(nu-1)(2 sqrt(nu I)) / Gamma(nu).
        root = 2.0 * np.sqrt(nu * i)
        log_pdf = (math.log(2.0) + 0.5 * (nu + 1.0) * math.log(nu) + 0.5 * (nu - 1.0) * np.log(i)
                   + log_bessel_k(nu - 1.0, root) - special.gammaln(nu))
        value = -float(np.sum(log_pdf))
        return value if math.isfinite(value) else math.inf

    # A coarse grid first (the likelihood is smooth in ln nu), then a bounded refinement around
    # the best node; the best node at the upper end means no resolvable texture.
    grid = np.linspace(math.log(0.05), math.log(1000.0), 121)
    values = np.array([negative_log_likelihood(g) for g in grid])
    best = int(np.argmin(values))
    low, high = grid[max(best - 1, 0)], grid[min(best + 1, grid.size - 1)]
    result = optimize.minimize_scalar(negative_log_likelihood, bounds=(low, high), method="bounded",
                                      options={"xatol": 1e-5})
    ml = math.exp(result.x) if result.fun <= values[best] else math.exp(grid[best])
    return {"moments": moments, "zlogz": zlogz, "ml": ml}


def log_bessel_k(order, argument):
    """ln K_order(argument) for argument > 0: from the scaled kve where it is finite and positive.
    Where kve overflows (large order, small argument), the Debye uniform expansion for orders
    of 5 and more, K_v(v t) ~ sqrt(pi / (2 v)) exp(-v eta) (1 + t^2)^(-1/4),
    eta = sqrt(1 + t^2) + ln(t / (1 + sqrt(1 + t^2))) (DLMF 10.41.4), relative error O(1/v);
    below order 5 the small-argument form ln(Gamma(v) / 2) + v ln(2 / z)."""
    v = abs(order)
    z = np.asarray(argument, float)
    with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
        scaled = special.kve(v, z)
        direct = np.log(scaled) - z
        if v >= 5.0:
            t = z / v
            root = np.sqrt(1.0 + t * t)
            fallback = 0.5 * math.log(math.pi / (2.0 * v)) - v * (root + np.log(t / (1.0 + root))) - 0.25 * np.log1p(t * t)
        elif v > 0:
            fallback = special.gammaln(v) - math.log(2.0) + v * np.log(2.0 / z)
        else:
            fallback = np.log(-np.log(z / 2.0))
    return np.where(np.isfinite(direct) & (scaled > 0), direct, fallback)


def wtw_shape(grazing_deg, cell_area_m2, polarization, swell_aspect_rad=math.pi / 4):
    """Ward, Tough and Watts' empirical K shape (low-grazing fit, extrapolated here). The swell
    term is 0 at the default 45 deg aspect (no swell direction)."""
    k_pol = 1.39 if polarization == "vv" else 2.09
    log_nu = ((2.0 / 3.0) * math.log10(grazing_deg) + (5.0 / 8.0) * math.log10(cell_area_m2) - k_pol
              - math.cos(2.0 * swell_aspect_rad) / 3.0)
    return 10.0**log_nu

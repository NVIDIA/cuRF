# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Study 1a: water reference R6, numpy port of tests/sea_clutter/published_references.hpp.

Ported without change from that file (namespace sea_clutter_test::published), which records the
transcription and its checks (tests sea_clutter.sigma0_reference.*):

- cmod5n: CMOD5.N, C-band VV, neutral wind; H. Hersbach, ECMWF Tech. Memo. 554 (2008), Table 1 p. 8.
- xmod2: XMOD2, X-band VV; X.-M. Li and S. Lehner, IEEE TGRS 52(5) 2928-2939 (2014), accepted
  manuscript Appendix eqs. (A1)-(A13) and Table A, pp. 11-12.
- mouche_ratio: C-band VV/HH, Mouche et al. (2005), NWPSAF-KN-VS-009 eqs. (4)-(6), Table 1 pp. 7-8.
- tsx_thompson_ratio: X-band VV/HH, XMOD2 manuscript eq. (8), Table I, alpha = 1.65, p. 8.
- Validity boxes (incidence deg, wind m/s): CMOD5.N 18-65, 2-35; XMOD2 20-45, 2-20; Mouche 10-43,
  4-16; TS-X ratio 20-45, 2-20.

phi is the wind-to-look angle, 0 when the radar looks upwind. The terrain reference (R6 header,
1a) is the azimuthal mean of linear sigma0 over phi, HH = VV/PR(phi) before averaging.
"""

from __future__ import annotations

import math

import numpy as np

VALIDITY = {
    "cmod5n": (18.0, 65.0, 2.0, 35.0),
    "xmod2": (20.0, 45.0, 2.0, 20.0),
    "mouche": (10.0, 43.0, 4.0, 16.0),
    "tsx_ratio": (20.0, 45.0, 2.0, 20.0),
}

_CMOD5N_C = np.array([0.0, -0.6878, -0.7957, 0.3380, -0.1728, 0.0000, 0.0040, 0.1103, 0.0159, 6.7329,
                      2.7713, -2.2885, 0.4971, -0.7250, 0.0450, 0.0066, 0.3222, 0.0120, 22.7000,
                      2.0813, 3.0000, 8.3659, -3.3428, 1.3236, 6.2437, 2.3893, 0.3249, 4.1590, 1.6930])

_XMOD2_C = np.array([0.0, -1.3434, -0.7179, 0.2562, -0.2612, 0.0312, 0.0094, 0.2527, 0.0515, 4.3308,
                     0.2745, -2.0974, -5.0261, -0.4141, -0.0004, 0.0417, -0.0197, 0.0184, 0.0085,
                     -0.0145, -0.0009, -0.0004, 0.0011, 7.4878, 0.8279, 19.6282, -14.6501, 14.4326,
                     -0.0314, 0.1610, 0.1393, 0.6362, -0.0291])


def cmod5n(wind, phi_deg, incidence_deg):
    c = _CMOD5N_C
    wind = np.asarray(wind, float)
    phi = np.radians(phi_deg)
    cos_phi = np.cos(phi)
    cos_2phi = 2.0 * cos_phi**2 - 1.0
    y0, pn = c[19], c[20]
    a = c[19] - (c[19] - 1.0) / c[20]
    b = 1.0 / (c[20] * (c[19] - 1.0) ** (pn - 1.0))
    x = (incidence_deg - 40.0) / 25.0
    xx = x * x
    a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx
    a1 = c[5] + c[6] * x
    a2 = c[7] + c[8] * x
    gamma = c[9] + c[10] * x + c[11] * xx
    s0 = c[12] + c[13] * x
    s = a2 * wind
    a3 = 1.0 / (1.0 + np.exp(-np.maximum(s, s0)))
    with np.errstate(invalid="ignore"):  # the unused branch of where() may be evaluated at s/s0 < 0
        a3 = np.where(s < s0, a3 * (s / s0) ** (s0 * (1.0 - a3)), a3)
    b0 = a3**gamma * 10.0 ** (a0 + a1 * wind)
    b1 = c[15] * wind * (0.5 + x - np.tanh(4.0 * (x + c[16] + c[17] * wind)))
    b1 = (c[14] * (1.0 + x) - b1) / (np.exp(0.34 * (wind - c[18])) + 1.0)
    v0 = c[21] + c[22] * x + c[23] * xx
    d1 = c[24] + c[25] * x + c[26] * xx
    d2 = c[27] + c[28] * x
    v2 = wind / v0 + 1.0
    v2 = np.where(v2 < y0, a + b * (v2 - 1.0) ** pn, v2)
    b2 = (-d1 + d2 * v2) * np.exp(-v2)
    return b0 * (1.0 + b1 * cos_phi + b2 * cos_2phi) ** 1.6


def xmod2(wind, phi_deg, incidence_deg):
    c = _XMOD2_C
    v = np.asarray(wind, float)
    x = (incidence_deg - 36.0) / 17.0
    xx = x * x
    a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx
    a1 = c[5] + c[6] * x
    a2 = c[7] + c[8] * x
    gamma = c[9] + c[10] * x + c[11] * xx
    s0 = c[12] + c[13] * x

    def g(s):
        return 1.0 / (1.0 + np.exp(-s))

    s = a2 * v
    with np.errstate(invalid="ignore"):  # the s < s0 branch is unreachable here (header note)
        f = np.where(s >= s0, g(s), (s / s0) ** (s0 * (1.0 - g(s0))) * g(s0))
    b0 = 10.0 ** (a0 + a1 * v) * f**gamma
    b1 = (c[14] + c[15] * x + c[16] * xx) + (c[17] + c[18] * x + c[19] * xx) * v + (
        c[20] + c[21] * x + c[22] * xx) * v * v
    v0 = c[25] + c[26] * x + c[27] * xx
    d1 = c[28] + c[29] * x + c[30] * xx
    d2 = c[31] + c[32] * x
    y0, n = c[23], c[24]
    a = y0 - (y0 - 1.0) / n
    b = 1.0 / (n * (y0 - 1.0) ** (n - 1.0))
    y = (v + v0) / v0
    v2 = np.where(y < y0, a + b * (y - 1.0) ** n, y)
    b2 = (-d1 + d2 * v2) * np.exp(-v2)
    phi = np.radians(phi_deg)
    z = b0**0.625 * (1.0 + b1 * np.cos(phi) + b2 * np.cos(2.0 * phi))
    return z ** (1.0 / 0.625)


def mouche_ratio(phi_deg, incidence_deg):
    def p(a, b, c):
        return a * math.exp(b * incidence_deg) + c

    up = p(6.50704e-3, 1.28983e-1, 9.92839e-1)
    cross = p(7.82194e-3, 1.21405e-1, 9.92839e-1)
    down = p(5.98416e-3, 1.40952e-1, 9.92885e-1)
    c0 = (up + down + 2.0 * cross) / 4.0
    c1 = (up - down) / 2.0
    c2 = (up + down - 2.0 * cross) / 4.0
    phi = np.radians(phi_deg)
    return c0 + c1 * np.cos(phi) + c2 * np.cos(2.0 * phi)


def tsx_thompson_ratio(incidence_deg):
    t2 = math.tan(math.radians(incidence_deg)) ** 2
    return ((1.0 + 2.0 * t2) / (1.0 + 1.65 * t2)) ** 2


N_AZIMUTH = 720  # uniform phi grid; the mean converges to < 1e-10 relative (smooth periodic)


def water_sigma0(band: str, pol: str, wind: float, incidence_deg: float) -> float:
    """Azimuthal mean of linear sigma0 (R6 reference case)."""
    phi = np.arange(N_AZIMUTH) * 360.0 / N_AZIMUTH
    if band == "X":
        vv = xmod2(wind, phi, incidence_deg)
        values = vv if pol == "VV" else vv / tsx_thompson_ratio(incidence_deg)
    else:
        vv = cmod5n(wind, phi, incidence_deg)
        values = vv if pol == "VV" else vv / mouche_ratio(phi, incidence_deg)
    return float(np.mean(values))


def water_theta_range(band: str, pol: str) -> tuple[float, float]:
    """Incidence range of the reference (1a table)."""
    if band == "X":
        return VALIDITY["xmod2"][0], VALIDITY["xmod2"][1]
    if pol == "VV":
        return 20.0, 60.0
    return 20.0, VALIDITY["mouche"][1]


def check_against_published():
    """Spot values of the digitized XMOD2 Fig. 6.3 (10 m/s, reading 0.15 dB): port check."""
    cases = [(20.0, 0, -0.62), (30.0, 0, -7.52), (40.0, 0, -10.97), (20.0, 90, -2.07),
             (30.0, 90, -11.03), (40.0, 90, -14.69), (20.0, 180, -0.17), (30.0, 180, -8.21),
             (40.0, 180, -12.31)]
    worst = 0.0
    for theta, phi, ref in cases:
        worst = max(worst, abs(10.0 * math.log10(float(xmod2(10.0, phi, theta))) - ref))
    return worst

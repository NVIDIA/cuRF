// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The empirical water geophysical model functions in device FP64: CMOD5.N and XMOD2 VV
 * sigma0 (linear) and Mouche's C-band VV/HH polarization ratio. CUDA only.
 *
 * phi is phi_gmf, 0 when the radar looks upwind; cos_phi and cos_2phi are its cosines. The
 * results round as the including translation unit's floating-point flags dictate, so callers
 * that need bitwise-reproducible tables compile without contraction or flush-to-zero.
 */
#pragma once

namespace curf::internal::gmf {
  // CMOD5.N (Hersbach 2008, ECMWF Tech. Memo. 554, Table 1): sigma0 = B0 (1 + B1 cos phi +
  // B2 cos 2 phi)^1.6.
  __device__ inline double cmod5n(double wind_mps,
                                  double cos_phi,
                                  double cos_2phi,
                                  double incidence_deg) {
    constexpr double c[29] = {0.0,    -0.6878, -0.7957, 0.3380,  -0.1728, 0.0000,  0.0040,  0.1103,
                              0.0159, 6.7329,  2.7713,  -2.2885, 0.4971,  -0.7250, 0.0450,  0.0066,
                              0.3222, 0.0120,  22.7000, 2.0813,  3.0000,  8.3659,  -3.3428, 1.3236,
                              6.2437, 2.3893,  0.3249,  4.1590,  1.6930};
    const double x = (incidence_deg - 40.0) / 25.0;
    const double xx = x * x;
    const double a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx;
    const double a1 = c[5] + c[6] * x;
    const double a2 = c[7] + c[8] * x;
    const double gamma = c[9] + c[10] * x + c[11] * xx;
    const double s0 = c[12] + c[13] * x;
    const double s = a2 * wind_mps;
    double a3 = 1.0 / (1.0 + exp(-fmax(s, s0)));
    if (s < s0) a3 *= pow(s / s0, s0 * (1.0 - a3));
    const double b0 = pow(a3, gamma) * pow(10.0, a0 + a1 * wind_mps);

    double b1 = c[15] * wind_mps * (0.5 + x - tanh(4.0 * (x + c[16] + c[17] * wind_mps)));
    b1 = (c[14] * (1.0 + x) - b1) / (exp(0.34 * (wind_mps - c[18])) + 1.0);

    const double y0 = c[19];
    const double exponent = c[20];
    const double a = y0 - (y0 - 1.0) / exponent;
    const double b = 1.0 / (exponent * pow(y0 - 1.0, exponent - 1.0));
    const double v0 = c[21] + c[22] * x + c[23] * xx;
    const double d1 = c[24] + c[25] * x + c[26] * xx;
    const double d2 = c[27] + c[28] * x;
    double v2 = wind_mps / v0 + 1.0;
    if (v2 < y0) v2 = a + b * pow(v2 - 1.0, exponent);
    const double b2 = (-d1 + d2 * v2) * exp(-v2);
    return b0 * pow(1.0 + b1 * cos_phi + b2 * cos_2phi, 1.6);
  }

  // XMOD2 (Li and Lehner 2014, IEEE TGRS 52(5); accepted manuscript TGRS-2012-00997, eqs.
  // A1-A13 and Table A): z = B0^p (1 + B1 cos phi + B2 cos 2 phi), p = 0.625, and
  // sigma0 = z^(1/p), z being the CMOD z-space value. The (A4) branch for s < s0 is unreachable
  // with these coefficients (s0 < -4 at every incidence).
  __device__ inline double xmod2(double wind_mps,
                                 double cos_phi,
                                 double cos_2phi,
                                 double incidence_deg) {
    constexpr double c[33] = {0.0,     -1.3434, -0.7179, 0.2562, -0.2612, 0.0312,   0.0094,
                              0.2527,  0.0515,  4.3308,  0.2745, -2.0974, -5.0261,  -0.4141,
                              -0.0004, 0.0417,  -0.0197, 0.0184, 0.0085,  -0.0145,  -0.0009,
                              -0.0004, 0.0011,  7.4878,  0.8279, 19.6282, -14.6501, 14.4326,
                              -0.0314, 0.1610,  0.1393,  0.6362, -0.0291};
    constexpr double p = 0.625;
    const double v = wind_mps;
    const double x = (incidence_deg - 36.0) / 17.0;
    const double xx = x * x;
    const double a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx;
    const double a1 = c[5] + c[6] * x;
    const double a2 = c[7] + c[8] * x;
    const double gamma = c[9] + c[10] * x + c[11] * xx;
    const double s0 = c[12] + c[13] * x;
    const double s = a2 * v;
    const double g0 = 1.0 / (1.0 + exp(-s0));
    const double f = s >= s0 ? 1.0 / (1.0 + exp(-s)) : pow(s / s0, s0 * (1.0 - g0)) * g0;
    const double b0 = pow(10.0, a0 + a1 * v) * pow(f, gamma);

    const double b1 = (c[14] + c[15] * x + c[16] * xx) + (c[17] + c[18] * x + c[19] * xx) * v +
                      (c[20] + c[21] * x + c[22] * xx) * v * v;

    const double y0 = c[23];
    const double exponent = c[24];
    const double a = y0 - (y0 - 1.0) / exponent;
    const double b = 1.0 / (exponent * pow(y0 - 1.0, exponent - 1.0));
    const double v0 = c[25] + c[26] * x + c[27] * xx;
    const double d1 = c[28] + c[29] * x + c[30] * xx;
    const double d2 = c[31] + c[32] * x;
    const double y = (v + v0) / v0;
    const double v2 = y < y0 ? a + b * pow(y - 1.0, exponent) : y;
    const double b2 = (-d1 + d2 * v2) * exp(-v2);

    const double z = pow(b0, p) * (1.0 + b1 * cos_phi + b2 * cos_2phi);
    return pow(z, 1.0 / p);
  }

  // Mouche et al. (2005) C-band VV/HH (NWPSAF-KN-VS-009, eqs. 4-6 and Table 1):
  // PR = C0 + C1 cos phi + C2 cos 2 phi from P(phi) = A exp(B theta_deg) + C at phi = 0, 90 and
  // 180 deg. Wind-independent.
  __device__ inline double mouche_ratio(double cos_phi, double cos_2phi, double incidence_deg) {
    const double upwind = 6.50704e-3 * exp(1.28983e-1 * incidence_deg) + 9.92839e-1;
    const double crosswind = 7.82194e-3 * exp(1.21405e-1 * incidence_deg) + 9.92839e-1;
    const double downwind = 5.98416e-3 * exp(1.40952e-1 * incidence_deg) + 9.92885e-1;
    const double c0 = (upwind + downwind + 2.0 * crosswind) / 4.0;
    const double c1 = (upwind - downwind) / 2.0;
    const double c2 = (upwind + downwind - 2.0 * crosswind) / 4.0;
    return c0 + c1 * cos_phi + c2 * cos_2phi;
  }
}  // namespace curf::internal::gmf

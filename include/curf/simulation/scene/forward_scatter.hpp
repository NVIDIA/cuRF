// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Forward-scatter RCS law shared by host and CUDA callers.
 *
 * A target of silhouette area A seen at bistatic angle beta adds a forward
 * lobe to its monostatic RCS (an incoherent sum):
 *
 *   theta = pi - beta,  a = sqrt(A / pi),  k = 2 pi / lambda,  x = k a theta
 *   F(x) = [2 J1(x) / x]^2  (F(0) = 1),  sigma_FS = 4 pi A^2 / lambda^2
 *   mean sigma(beta) = sigma_mono + sigma_FS F(x)
 *
 * Everything is FP64 and uses only basic arithmetic, sqrt, atan2, cos and
 * sin, so the host and device evaluate the same expressions. Without FMA
 * contraction the arithmetic, sqrt and division round identically (both are
 * correctly rounded); the math-library atan2, cos and sin (x > 25) may differ
 * between host and device by a few ulp.
 */
#pragma once

#include <cmath>
#include <curf/core/constants.hpp>

#if defined(__CUDACC__)
#define CURF_SCENE_HD __host__ __device__
#else
#define CURF_SCENE_HD
#endif

namespace curf::scene {
  /** Series helper of bessel_j1 and airy_power; not for direct use. */
  namespace forward_scatter_detail {
    /**
     * 2 J1(x) / x = sum_m (-q)^m / (m! (m + 1)!), q = x^2 / 4, for |x| < 1:
     * each term is below the previous by q / (m (m + 1)) < 1 / 8, so twelve
     * terms reach the rounding of the leading one.
     */
    CURF_SCENE_HD inline double jinc_series(double x) noexcept {
      const double q = x * x / 4;
      double term = 1, sum = 1;
      for (int m = 1; m <= 12; ++m) {
        term *= -q / (m * (m + 1));
        sum += term;
      }
      return sum;
    }
  }  // namespace forward_scatter_detail

  /**
   * The Bessel function of the first kind J1(x) in FP64. |x| < 1: the power
   * series. 1 <= |x| <= 25: Miller's backward recurrence from an even order
   * above |x| + 44, normalized by J0 + 2 (J2 + J4 + ...) = 1 (absolute error
   * near 1e-16, also at the zeros). |x| > 25: Hankel's asymptotic expansion,
   * sqrt(2 / (pi x)) (P cos chi - Q sin chi) with chi = x - 3 pi / 4, summed
   * to a term below 1e-17. Against a 500-digit power series the absolute error
   * is below 3e-16 on 0 < x <= 3000. J1 is odd.
   */
  CURF_SCENE_HD inline double bessel_j1(double x) noexcept {
    const double ax = ::fabs(x);
    double value = 0;
    if (ax < 1) {
      value = ax / 2 * forward_scatter_detail::jinc_series(ax);
    } else if (ax <= 25) {
      const int order = 2 * (static_cast<int>(ax / 2) + 23);
      double above = 0, current = 1, j1 = 0, norm = 2;  // J_order = 1 (even order)
      for (int k = order; k > 0; --k) {
        const double below = 2.0 * k / ax * current - above;  // J_{k-1}
        above = current;
        current = below;
        if (k == 2) j1 = current;
        if (k > 1 && (k - 1) % 2 == 0) norm += 2 * current;
      }
      value = j1 / (norm + current);  // current is J0
    } else {
      // Terms t_k = prod_j (4 - (2j - 1)^2) / (k! (8x)^k); P = t0 - t2 + t4 - ...,
      // Q = t1 - t3 + t5 - ...; they shrink until k is near 2x > 50.
      double term = 1, p = 1, q = 0;
      for (int k = 1; k <= 60; ++k) {
        const double odd = 2.0 * k - 1;
        term *= (4 - odd * odd) / (k * 8 * ax);
        const double sign = (k / 2) % 2 ? -1 : 1;
        if (k % 2)
          q += sign * term;
        else
          p += sign * term;
        if (::fabs(term) < 1e-17) break;
      }
      // cos(chi) = (sin x - cos x) / sqrt(2) and sin(chi) = -(sin x + cos x) / sqrt(2)
      // keep the trigonometric argument exact (x - 3 pi / 4 would round it).
      const double s = ::sin(ax), c = ::cos(ax);
      value = ::sqrt(1 / (kPi * ax)) * (p * (s - c) + q * (s + c));
    }
    return x < 0 ? -value : value;
  }

  /** The Airy power pattern F(x) = [2 J1(x) / x]^2, with F(0) = 1. */
  CURF_SCENE_HD inline double airy_power(double x) noexcept {
    const double ax = ::fabs(x);
    const double amplitude =
        ax < 1 ? forward_scatter_detail::jinc_series(ax) : 2 * bessel_j1(ax) / ax;
    return amplitude * amplitude;
  }

  /**
   * The bistatic angle (rad, 0..pi) between two looks, atan2(|t x r|, t . r):
   * accurate near 0 and near pi, and 0 when the looks coincide. Neither look
   * needs unit length.
   */
  CURF_SCENE_HD inline double bistatic_angle(const double* tx_look,
                                             const double* rx_look) noexcept {
    const double cx = tx_look[1] * rx_look[2] - tx_look[2] * rx_look[1];
    const double cy = tx_look[2] * rx_look[0] - tx_look[0] * rx_look[2];
    const double cz = tx_look[0] * rx_look[1] - tx_look[1] * rx_look[0];
    const double dot = tx_look[0] * rx_look[0] + tx_look[1] * rx_look[1] + tx_look[2] * rx_look[2];
    return ::atan2(::sqrt(cx * cx + cy * cy + cz * cz), dot);
  }

  /** The forward-scatter peak sigma_FS = 4 pi A^2 / lambda^2 (m^2) of area A (m^2). */
  CURF_SCENE_HD inline double forward_scatter_peak_sqm(double area_m2,
                                                       double wavelength_m) noexcept {
    return 4 * kPi * area_m2 * area_m2 / (wavelength_m * wavelength_m);
  }

  /** The Airy argument x = k a (pi - beta) of area A (m^2) at bistatic angle beta (rad). */
  CURF_SCENE_HD inline double forward_scatter_argument(double area_m2,
                                                       double wavelength_m,
                                                       double beta_rad) noexcept {
    const double wavenumber = 2 * kPi / wavelength_m;
    const double radius = ::sqrt(area_m2 / kPi);
    return wavenumber * radius * (kPi - beta_rad);
  }

  /**
   * The mean RCS (m^2) sigma_mono + sigma_FS F(x) of a target of monostatic
   * RCS sigma_mono and silhouette area A seen along the looks toward the
   * transmitter and the receiver, at wavelength lambda (m).
   */
  CURF_SCENE_HD inline double forward_scatter_rcs(double monostatic_sqm,
                                                  double area_m2,
                                                  double wavelength_m,
                                                  const double* tx_look,
                                                  const double* rx_look) noexcept {
    const double x =
        forward_scatter_argument(area_m2, wavelength_m, bistatic_angle(tx_look, rx_look));
    return monostatic_sqm + forward_scatter_peak_sqm(area_m2, wavelength_m) * airy_power(x);
  }
}  // namespace curf::scene
#undef CURF_SCENE_HD

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Sea-water relative permittivity: the Meissner-Wentz (2004) double Debye model with
 *        the 2012 Appendix A update of eps_s and nu_1, in FP64
 *        (docs/explanation/simulation/physics/ship-motion-and-ship-sea.md).
 *        Host only: sea clutter and complex_scene evaluate it once at prepare.
 */
#pragma once

#include <cmath>
#include <complex>

namespace curf::sea_surface {

  // The sea the consumers assume when no temperature or salinity is given.
  /** Default sea temperature, deg C. */
  inline constexpr double kSeaTemperature_c = 15.0;
  /** Default sea salinity, psu. */
  inline constexpr double kSeaSalinity_psu = 35.0;

  namespace meissner_wentz {

    /** Pure water, MW04 Table 3. */
    inline constexpr double kA[11] = {5.7230e0,
                                      2.2379e-2,
                                      -7.1237e-4,
                                      5.0478e0,
                                      -7.0315e-2,
                                      6.0059e-4,
                                      3.6143e0,
                                      2.8841e-2,
                                      1.3652e-1,
                                      1.4825e-3,
                                      2.4166e-4};
    /** Sea water, MW04 Table 6. */
    inline constexpr double kB[13] = {-3.56417e-3,
                                      4.74868e-6,
                                      1.15574e-5,
                                      2.39357e-3,
                                      -3.13530e-5,
                                      2.52477e-7,
                                      -6.28908e-3,
                                      1.76032e-4,
                                      -9.22144e-5,
                                      -1.99723e-2,
                                      1.81176e-4,
                                      -2.04265e-3,
                                      1.57883e-4};
    /// @{
    /** MW12 Appendix A: eps_s and nu_1 (d3 with its corrected sign). */
    inline constexpr double kBPrime[3] = {-3.33330e-3, 4.74868e-6, 0.0};
    inline constexpr double kD[5] = {0.23232e-2, -0.79208e-4, 0.36764e-5, -0.35594e-6, 0.89795e-8};
    /// @}
    /** 1 / (2 pi eps_0) in GHz m/S, MW04 eq. (6). */
    inline constexpr double kConductivityFactor = 17.97510;

    /** Stogryn (1995) conductivity (S/m), MW04 eqs. (11)-(16); t in deg C, s in psu. */
    inline double conductivity_s_m(double t, double s) {
      const double sigma_35 = 2.903602 + 8.607e-2 * t + 4.738817e-4 * (t * t) -
                              2.991e-6 * (t * t * t) + 4.3047e-9 * (t * t * t * t);
      const double r15 =
          s * (37.5109 + 5.45216 * s + 1.4409e-2 * (s * s)) / (1004.75 + 182.283 * s + s * s);
      const double alpha0 =
          (6.9431 + 3.2841 * s - 9.9486e-2 * (s * s)) / (84.850 + 69.024 * s + s * s);
      const double alpha1 = 49.843 - 0.2276 * s + 0.198e-2 * (s * s);
      const double rt_over_r15 = 1.0 + alpha0 * (t - 15.0) / (alpha1 + t);
      return sigma_35 * r15 * rt_over_r15;
    }

  }  // namespace meissner_wentz

  /**
   * eps' - j eps'' (exp(+j omega t)) of sea water at frequency_hz, temperature_c (deg C) and
   * salinity_psu, the model's validity being -2..29 deg C and 0..40 psu. Inputs are not
   * checked.
   */
  inline std::complex<double> sea_water_permittivity(double frequency_hz,
                                                     double temperature_c,
                                                     double salinity_psu) {
    using namespace meissner_wentz;
    const double t = temperature_c;
    const double s = salinity_psu;
    // Pure water, MW04 eqs. (7)-(8).
    const double eps_s0 = (3.70886e4 - 8.2168e1 * t) / (4.21854e2 + t);
    const double eps_10 = kA[0] + kA[1] * t + kA[2] * (t * t);
    const double nu_10 = (45.0 + t) / (kA[3] + kA[4] * t + kA[5] * (t * t));
    const double eps_inf0 = kA[6] + kA[7] * t;
    const double nu_20 = (45.0 + t) / (kA[8] + kA[9] * t + kA[10] * (t * t));
    // Sea water: MW12 eps_s and nu_1, MW04 eq. (17) for the rest.
    const double eps_s =
        eps_s0 * std::exp(kBPrime[0] * s + kBPrime[1] * (s * s) + kBPrime[2] * t * s);
    const double nu_1 = nu_10 * (1.0 + s * (kD[0] + kD[1] * t + kD[2] * (t * t) +
                                            kD[3] * (t * t * t) + kD[4] * (t * t * t * t)));
    const double eps_1 = eps_10 * std::exp(kB[6] * s + kB[7] * (s * s) + kB[8] * t * s);
    const double nu_2 = nu_20 * (1.0 + s * (kB[9] + kB[10] * t));
    const double eps_inf = eps_inf0 * (1.0 + s * (kB[11] + kB[12] * t));
    const double sigma = conductivity_s_m(t, s);

    // MW04 eq. (6).
    const double nu_ghz = frequency_hz / 1e9;
    const std::complex<double> j(0.0, 1.0);
    return (eps_s - eps_1) / (1.0 + j * (nu_ghz / nu_1)) +
           (eps_1 - eps_inf) / (1.0 + j * (nu_ghz / nu_2)) + eps_inf -
           j * (sigma * kConductivityFactor / nu_ghz);
  }

}  // namespace curf::sea_surface

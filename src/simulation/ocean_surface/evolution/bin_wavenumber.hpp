// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Wavevector, intrinsic frequency and phases of a tile bin in FFT order, shared by
 * the GPU evaluator and the tests' host references so all form the same FP64 phases.
 */
#pragma once

#include <math.h>

#include <cmath>
#include <curf/core/constants.hpp>

#include "cascade/initial_spectrum.hpp"
#include "spectrum/constants.hpp"

#if defined(__CUDACC__)
#define CURF_OCEAN_HD __host__ __device__
#else
#define CURF_OCEAN_HD
#endif

namespace curf::ocean_surface {

  struct BinWavenumber {
    double kx_rad_m;
    double ky_rad_m;
    double k_rad_m;
    double omega_rad_s;  // intrinsic, sqrt(g |k|)
  };

  inline BinWavenumber bin_wavenumber(int ix, int jy, int n, double step_rad_m) {
    BinWavenumber bin{};
    bin.kx_rad_m = signed_wavenumber_index(ix, n) * step_rad_m;
    bin.ky_rad_m = signed_wavenumber_index(jy, n) * step_rad_m;
    bin.k_rad_m = std::hypot(bin.kx_rad_m, bin.ky_rad_m);
    bin.omega_rad_s = std::sqrt(curf::kStandardGravity * bin.k_rad_m);
    return bin;
  }

  // Position of -k in FFT order; the Nyquist index maps to itself.
  constexpr int negated_bin_index(int index, int n) noexcept { return (n - index) % n; }

  // k = 0 and the Nyquist row and column, where h0 is zero by definition.
  constexpr bool is_excluded_bin(int ix, int jy, int n) noexcept {
    return (ix == 0 && jy == 0) || ix == n / 2 || jy == n / 2;
  }

  struct BinPhases {
    double plus_rad;   // Omega(k) t
    double minus_rad;  // Omega(-k) t
  };

  // Omega(+-k) = omega +- k.U, times t in FP64, each reduced exactly to [-pi, pi]. The
  // host and the device evaluate this same expression.
  CURF_OCEAN_HD inline BinPhases bin_phases(double kx_rad_m,
                                            double ky_rad_m,
                                            double omega_rad_s,
                                            double current_x_mps,
                                            double current_y_mps,
                                            double t_s) {
    const double doppler_rad_s = kx_rad_m * current_x_mps + ky_rad_m * current_y_mps;
    return {::remainder((omega_rad_s + doppler_rad_s) * t_s, 2.0 * kPi),
            ::remainder((omega_rad_s - doppler_rad_s) * t_s, 2.0 * kPi)};
  }

}  // namespace curf::ocean_surface

#undef CURF_OCEAN_HD

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host entry points of the second-order kernels, the realized choppy mean drop and
 * the FP64 direct double-sum oracle for eta2 (host references).
 */
#include "bound_exact.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <curf/core/constants.hpp>
#include <vector>

#include "evolution/bin_wavenumber.hpp"
#include "second_order/bound_kernels.hpp"
#include "spectrum/constants.hpp"

namespace curf::ocean_surface {

  double sum_kernel(double kmx, double kmy, double knx, double kny) {
    return sum_kernel_of(make_wave_vector(kmx, kmy), make_wave_vector(knx, kny));
  }

  double difference_kernel(double kmx, double kmy, double knx, double kny) {
    return difference_kernel_of(make_wave_vector(kmx, kmy), make_wave_vector(knx, kny));
  }

  double choppy_mean_drop_m(const TileBand& tile, const std::vector<std::complex<double>>& h0) {
    const int n = tile.n;
    const double step_rad_m = 2.0 * kPi / tile.size_m;
    double total_m = 0.0;
    for (int jy = 0; jy < n; ++jy) {
      for (int ix = 0; ix < n; ++ix) {
        if (is_excluded_bin(ix, jy, n)) continue;
        const std::size_t bin = static_cast<std::size_t>(jy) * n + ix;
        total_m += bin_wavenumber(ix, jy, n, step_rad_m).k_rad_m * 2.0 * std::norm(h0[bin]);
      }
    }
    return total_m;
  }

  Status bound_elevation_exact(const std::vector<std::array<double, 2>>& wavevectors,
                               const std::vector<std::complex<double>>& amplitudes_at_t0,
                               double x_m,
                               double y_m,
                               double t_s,
                               double& value) {
    if (wavevectors.size() != amplitudes_at_t0.size())
      return failure(StatusCode::invalid_argument,
                     "bound oracle: one amplitude per wavevector is required");
    if (!std::isfinite(x_m) || !std::isfinite(y_m) || !std::isfinite(t_s))
      return failure(StatusCode::invalid_argument, "bound oracle: x, y and t must be finite");

    const std::size_t mode_count = wavevectors.size();
    std::vector<WaveVector> waves(mode_count);
    std::vector<std::complex<double>> amplitudes(mode_count);
    for (std::size_t mode = 0; mode < mode_count; ++mode) {
      const std::array<double, 2>& k = wavevectors[mode];
      if (!std::isfinite(k[0]) || !std::isfinite(k[1]) ||
          !std::isfinite(amplitudes_at_t0[mode].real()) ||
          !std::isfinite(amplitudes_at_t0[mode].imag()))
        return failure(StatusCode::invalid_argument, "bound oracle: modes must be finite");
      waves[mode] = make_wave_vector(k[0], k[1]);
      const double omega_rad_s = std::sqrt(curf::kStandardGravity * waves[mode].magnitude_rad_m);
      const double phase_rad = std::remainder(omega_rad_s * t_s, 2.0 * kPi);
      amplitudes[mode] = amplitudes_at_t0[mode] * std::polar(1.0, -phase_rad);
    }

    double total = 0.0;
    for (std::size_t m = 0; m < mode_count; ++m) {
      double row_total = 0.0;
      for (std::size_t n = 0; n < mode_count; ++n) {
        const WaveVector& first = waves[m];
        const WaveVector& second = waves[n];
        const double sum_phase_rad =
            (first.x_rad_m + second.x_rad_m) * x_m + (first.y_rad_m + second.y_rad_m) * y_m;
        const double difference_phase_rad =
            (first.x_rad_m - second.x_rad_m) * x_m + (first.y_rad_m - second.y_rad_m) * y_m;
        const std::complex<double> sum_term = amplitudes[m] * amplitudes[n] *
                                              sum_kernel_of(first, second) *
                                              std::polar(1.0, sum_phase_rad);
        const std::complex<double> difference_term = amplitudes[m] * std::conj(amplitudes[n]) *
                                                     difference_kernel_of(first, second) *
                                                     std::polar(1.0, difference_phase_rad);
        row_total += sum_term.real() + difference_term.real();
      }
      total += row_total;
    }
    value = total;
    return success();
  }

}  // namespace curf::ocean_surface

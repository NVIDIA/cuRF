// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The film fields' formulas that the host setup and the GPU kernels share: the element
 * width, the bubble-to-film exchange, and the cubic Hermite reading of a track table.
 */
#pragma once

#include <math.h>

#include <curf/core/constants.hpp>
#include <curf/core/host_device.hpp>

namespace curf::wake::film {

  inline constexpr double kSqrtTwoPi = 2.5066282746310002;

  // sigma(a) = sqrt(sigma0^2 + 2 K a) + w_e a, m.
  CURF_HOST_DEVICE inline double element_width_m(double sigma0_m,
                                                 double diffusivity_m2_s,
                                                 double entrainment_m_s,
                                                 double age_s) {
    return sqrt(sigma0_m * sigma0_m + 2.0 * diffusivity_m2_s * age_s) + entrainment_m_s * age_s;
  }

  // The bubble-to-film exchange per unit Y_s M_b0: (e^(-a/tau_b) - e^(-a/tau_f)) /
  // (tau_b/tau_f - 1), written so that it stays exact as tau_f -> tau_b, where it is
  // (a / tau_b) e^(-a / tau_b).
  CURF_HOST_DEVICE inline double exchange_shape(double age_s,
                                                double film_lifetime_s,
                                                double bubble_lifetime_s) {
    const double rate_difference = 1.0 / bubble_lifetime_s - 1.0 / film_lifetime_s;
    if (rate_difference == 0.0) return age_s / bubble_lifetime_s * exp(-age_s / bubble_lifetime_s);
    return exp(-age_s / film_lifetime_s) * expm1(-age_s * rate_difference) /
           (-bubble_lifetime_s * rate_difference);
  }

  struct PlanePoint {
    double x = 0.0;
    double y = 0.0;
  };

  // The interval of a table with nodes at first_time_s + j step_s that holds `time`, clamped
  // to the table, and the fraction of it.
  CURF_HOST_DEVICE inline int table_interval(double first_time_s,
                                             double step_s,
                                             int node_count,
                                             double time,
                                             double& fraction) {
    const double position = (time - first_time_s) / step_s;
    const double last = fmax(static_cast<double>(node_count) - 2.0, 0.0);
    const double floor_position = fmin(fmax(floor(position), 0.0), last);
    fraction = fmin(fmax(position - floor_position, 0.0), 1.0);
    return static_cast<int>(floor_position);
  }

  // The cubic Hermite curve through nodes j and j + 1 of [n, 2] values with their rates.
  CURF_HOST_DEVICE inline PlanePoint hermite_point(const double* values,
                                                   const double* rates,
                                                   int interval,
                                                   double fraction,
                                                   double step) {
    const double u2 = fraction * fraction;
    const double u3 = u2 * fraction;
    const double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
    const double h10 = (u3 - 2.0 * u2 + fraction) * step;
    const double h01 = -2.0 * u3 + 3.0 * u2;
    const double h11 = (u3 - u2) * step;
    const int j = 2 * interval;
    return {h00 * values[j] + h10 * rates[j] + h01 * values[j + 2] + h11 * rates[j + 2],
            h00 * values[j + 1] + h10 * rates[j + 1] + h01 * values[j + 3] + h11 * rates[j + 3]};
  }

  // The curve's rate of change with time.
  CURF_HOST_DEVICE inline PlanePoint hermite_rate(const double* values,
                                                  const double* rates,
                                                  int interval,
                                                  double fraction,
                                                  double step) {
    const double u2 = fraction * fraction;
    const double d00 = (6.0 * u2 - 6.0 * fraction) / step;
    const double d10 = 3.0 * u2 - 4.0 * fraction + 1.0;
    const double d11 = 3.0 * u2 - 2.0 * fraction;
    const int j = 2 * interval;
    return {d00 * (values[j] - values[j + 2]) + d10 * rates[j] + d11 * rates[j + 2],
            d00 * (values[j + 1] - values[j + 3]) + d10 * rates[j + 1] + d11 * rates[j + 3]};
  }

  // The scalar Hermite curve through nodes j and j + 1 of [n] values with their rates.
  CURF_HOST_DEVICE inline double hermite_scalar(const double* values,
                                                const double* rates,
                                                int interval,
                                                double fraction,
                                                double step) {
    const double u2 = fraction * fraction;
    const double u3 = u2 * fraction;
    return (2.0 * u3 - 3.0 * u2 + 1.0) * values[interval] +
           (u3 - 2.0 * u2 + fraction) * step * rates[interval] +
           (-2.0 * u3 + 3.0 * u2) * values[interval + 1] + (u3 - u2) * step * rates[interval + 1];
  }

}  // namespace curf::wake::film

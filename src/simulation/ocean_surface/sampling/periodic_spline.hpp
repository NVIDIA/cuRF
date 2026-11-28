// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Periodic uniform cubic B-spline reading of one tile's fields, and the spectral
 * prefilter that makes the tile fields B-spline coefficients.
 *
 * The tile is anchored at the scene origin: coefficient (ix, jy) sits at (ix, jy) * L / N
 * and repeats with period L. Dividing h0 by beta(kx dx) beta(ky dx), beta(u) =
 * 2/3 + cos(u)/3, turns the evaluated fields into coefficients whose spline passes through
 * the field at every grid node; the reading's frequency response is sinc^4(u/2pi)/beta(u).
 */
#pragma once

#include <math.h>

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "cascade/initial_spectrum.hpp"
#include "sampling/host_device.hpp"

namespace curf::ocean_surface {

  // The four coefficient indices (wrapped into [0, n)) around one position along one axis
  // and their B-spline weights; taps are at offsets -1, 0, +1, +2 from the cell's first node.
  struct AxisTaps {
    int index[4];
    double weight[4];
  };

  // position_m is any scene coordinate; nodes_per_m is N / L. The cell comes from the grid
  // coordinate position * N / L, so the wrap adds no rounding: floor and fmod are exact.
  CURF_OCEAN_HD inline AxisTaps periodic_axis_taps(double position_m, double nodes_per_m, int n) {
    const double grid_coordinate = position_m * nodes_per_m;
    const double cell = ::floor(grid_coordinate);
    const double t = grid_coordinate - cell;
    double wrapped_cell = ::fmod(cell, static_cast<double>(n));
    if (wrapped_cell < 0.0) wrapped_cell += n;

    AxisTaps taps{};
    const int first = static_cast<int>(wrapped_cell) - 1;
    for (int tap = 0; tap < 4; ++tap) {
      int index = first + tap;
      if (index < 0) index += n;
      if (index >= n) index -= n;
      taps.index[tap] = index;
    }

    // Uniform cubic B-spline basis at distances 1 + t, t, 1 - t and 2 - t.
    const double s = 1.0 - t;
    taps.weight[0] = s * s * s / 6.0;
    taps.weight[1] = ((3.0 * t - 6.0) * t * t + 4.0) / 6.0;
    taps.weight[2] = (((-3.0 * t + 3.0) * t + 3.0) * t + 1.0) / 6.0;
    taps.weight[3] = t * t * t / 6.0;
    return taps;
  }

  // The taps of periodic_axis_taps with the weights of the basis derivative, so the same
  // sum gives d/dposition of the spline: the uniform cubic B-spline derivative at the cell
  // fraction t, times N / L.
  CURF_OCEAN_HD inline AxisTaps periodic_axis_derivative_taps(double position_m,
                                                              double nodes_per_m,
                                                              int n) {
    AxisTaps taps = periodic_axis_taps(position_m, nodes_per_m, n);
    const double grid_coordinate = position_m * nodes_per_m;
    const double t = grid_coordinate - ::floor(grid_coordinate);
    const double s = 1.0 - t;
    taps.weight[0] = -0.5 * s * s * nodes_per_m;
    taps.weight[1] = (9.0 * t - 12.0) * t / 6.0 * nodes_per_m;
    taps.weight[2] = ((-9.0 * t + 6.0) * t + 3.0) / 6.0 * nodes_per_m;
    taps.weight[3] = 0.5 * t * t * nodes_per_m;
    return taps;
  }

  // The spline value of an n*n coefficient array, [jy][ix], summed row by row in FP64.
  CURF_OCEAN_HD inline double interpolate_periodic(const float* coefficients,
                                                   int n,
                                                   const AxisTaps& x_taps,
                                                   const AxisTaps& y_taps) {
    double total = 0.0;
    for (int row = 0; row < 4; ++row) {
      const float* values = coefficients + static_cast<std::int64_t>(y_taps.index[row]) * n;
      double row_total = 0.0;
      for (int column = 0; column < 4; ++column)
        row_total += x_taps.weight[column] * static_cast<double>(values[x_taps.index[column]]);
      total += y_taps.weight[row] * row_total;
    }
    return total;
  }

  // The B-spline sampling response at u = k dx: the spline through coefficients c samples
  // to c * [1/6, 4/6, 1/6], whose transform is beta(u).
  CURF_OCEAN_HD inline double spline_sampling_response(double u_rad) {
    return 2.0 / 3.0 + ::cos(u_rad) / 3.0;
  }

  // h0 (FFT order, N*N) divided per bin by beta(kx dx) beta(ky dx), with kx dx = 2 pi i / N
  // for the signed bin index i. beta is even, so h0(-k) is scaled alike and fields stay real.
  inline std::vector<std::complex<double>> spline_prefiltered_spectrum(
      const TileBand& tile,
      const std::vector<std::complex<double>>& h0) {
    const int n = tile.n;
    std::vector<double> response(static_cast<std::size_t>(n));
    for (int position = 0; position < n; ++position) {
      const double u_rad = 2.0 * kPi * signed_wavenumber_index(position, n) / n;
      response[static_cast<std::size_t>(position)] = spline_sampling_response(u_rad);
    }
    std::vector<std::complex<double>> prefiltered(h0.size());
    for (int jy = 0; jy < n; ++jy) {
      for (int ix = 0; ix < n; ++ix) {
        const std::size_t bin = static_cast<std::size_t>(jy) * n + ix;
        prefiltered[bin] = h0[bin] / (response[static_cast<std::size_t>(ix)] *
                                      response[static_cast<std::size_t>(jy)]);
      }
    }
    return prefiltered;
  }

}  // namespace curf::ocean_surface

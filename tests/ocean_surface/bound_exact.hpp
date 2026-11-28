// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief FP64 host references for the second order: the deep-water kernels at host
 * wavevectors, the realized choppy mean drop of a tile, and a direct double-sum oracle for
 * eta2.
 *
 * eta2 = Re sum_m sum_n [A_m A_n B+(k_m, k_n) e^(i (k_m + k_n).x)
 *                        + A_m conj(A_n) B-(k_m, k_n) e^(i (k_m - k_n).x)],
 * over ordered pairs of free modes, with A_m(t) = 2 h0(k_m) e^(-i Omega(k_m) t), so that
 * eta1 = Re sum_m A_m e^(i k_m.x).
 */
#pragma once

#include <array>
#include <complex>
#include <curf/core/status.hpp>
#include <vector>

#include "cascade/cascade_plan.hpp"

namespace curf::ocean_surface {

  // Deep-water second-order kernels, FP64, in the convention where one wave of amplitude a
  // gives eta2 = 0.5 k a^2 cos(2 psi); second_order/bound_kernels.hpp gives the formulas.
  // k_m, k_n in rad/m. Symmetric in (k_m, k_n); 0 when either wavevector is zero.
  double sum_kernel(double kmx, double kmy, double knx, double kny);         // B+
  double difference_kernel(double kmx, double kmy, double knx, double kny);  // B-

  // sum over the tile's bins of |k| 2 |h0|^2 (m), k = 0 and the Nyquist row and column
  // excluded: the choppy mean drop mu1 of its modes per unit choppiness.
  double choppy_mean_drop_m(const TileBand& tile, const std::vector<std::complex<double>>& h0);

  // FP64 host oracle: eta2 at (x, y, t), a direct double sum over the given modes, with
  // A_m(t) = amplitudes_at_t0[m] e^(-i omega_m t), omega_m = sqrt(g |k_m|) (no current),
  // the phase reduced by remainder(omega t, 2 pi). invalid_argument for mismatched sizes or
  // nonfinite inputs.
  Status bound_elevation_exact(const std::vector<std::array<double, 2>>& wavevectors,
                               const std::vector<std::complex<double>>& amplitudes_at_t0,
                               double x_m,
                               double y_m,
                               double t_s,
                               double& value);

}  // namespace curf::ocean_surface

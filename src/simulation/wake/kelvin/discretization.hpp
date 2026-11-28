// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The fitted discretization rule of the Kelvin source: panel counts from L k0, T k0 and
 * k/k0, and the history step from the aliasing bound, with the kelvin_refinement factors
 * applied after the caps.
 */
#pragma once

#include <vector>

#include "model/wake_values.hpp"

namespace curf::wake::kelvin {

  inline constexpr int kMaxPanelsX = 1024;
  inline constexpr int kMaxPanelsZ = 256;

  // kelvin_refinement: powers of two applied after the rule, N_x 2^x, N_z 2^z, dt / 2^t.
  using Refinement = KelvinRefinement;

  struct RuleCounts {
    int nx = 0;
    int nz = 0;
    double time_step_s = 0.0;
  };

  // The rule at L = length_m, T = draft_m, k = k_cap and U = speed_mps; all zero for U <= 0.
  RuleCounts rule_counts(double length_m,
                         double draft_m,
                         double speed_mps,
                         double k_cap_rad_m,
                         const Refinement& refinement);

  // The unrefined history step of the rule for the band [0, k_rad_m] at speed U: the largest
  // 2 pi / (8 omega_ref) / 2^n not above 0.9 * 2 pi / (k U + sqrt(g k)).
  double rule_time_step(double k_rad_m, double speed_mps);

  // Gauss-Legendre nodes and weights on [-1, 1].
  void gauss_legendre(int count, std::vector<double>& nodes, std::vector<double>& weights);

}  // namespace curf::wake::kelvin

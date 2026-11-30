// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The fitted rule: log2 N = ceil(c0 + a log2(L k0) + b log2(T k0) + c log2(k/k0)).
 */
#include "kelvin/discretization.hpp"

#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>

namespace curf::wake::kelvin {
  namespace {
    // Coefficients [c0, a, b, c] of the panel-count fit made by the wake study
    // (examples/simulation/scenarios/maritime/wake-sar/study/kelvin_spectral.py, item rule2) on the
    // Wigley hull and three study hulls whose meshes are not distributed; the study's refit is not
    // this rule.
    constexpr double kPanelsX[4] = {0.735051599039903,
                                    1.3577548563786623,
                                    -0.3509416274192164,
                                    0.2612430736216086};
    // N_z's intercept is one octave above the fit: two validation hulls changed by more than half
    // the cut bound on N_z doubling at pi / 0.5.
    constexpr double kPanelsZ[4] = {-2.222022741519888 + 1.0,
                                    0.9396229904998274,
                                    -0.0480913034225536,
                                    0.8934860016700276};

    int fitted_count(const double (&coefficients)[4],
                     double length_k0,
                     double draft_k0,
                     double band_k0,
                     int cap) {
      const double exponent =
          std::ceil(coefficients[0] + coefficients[1] * std::log2(length_k0) +
                    coefficients[2] * std::log2(draft_k0) + coefficients[3] * std::log2(band_k0));
      return static_cast<int>(std::min<double>(std::exp2(std::max(0.0, exponent)), cap));
    }
  }  // namespace

  double rule_time_step(double k_rad_m, double speed_mps) {
    const double k0 = kStandardGravity / (speed_mps * speed_mps);
    const double omega_ref = std::sqrt(kStandardGravity * std::min(k_rad_m, 4.0 * k0));
    const double alias_s =
        0.9 * 2.0 * kPi / (k_rad_m * speed_mps + std::sqrt(kStandardGravity * k_rad_m));
    double step_s = 2.0 * kPi / (8.0 * omega_ref);
    while (step_s > alias_s) step_s *= 0.5;
    return step_s;
  }

  RuleCounts rule_counts(double length_m,
                         double draft_m,
                         double speed_mps,
                         double k_cap_rad_m,
                         const Refinement& refinement) {
    RuleCounts counts;
    if (!(speed_mps > 0.0)) return counts;
    const double k0 = kStandardGravity / (speed_mps * speed_mps);
    counts.nx = fitted_count(kPanelsX, length_m * k0, draft_m * k0, k_cap_rad_m / k0, kMaxPanelsX)
                << refinement.x;
    counts.nz = fitted_count(kPanelsZ, length_m * k0, draft_m * k0, k_cap_rad_m / k0, kMaxPanelsZ)
                << refinement.z;
    counts.time_step_s = rule_time_step(k_cap_rad_m, speed_mps) / std::exp2(refinement.t);
    return counts;
  }

  void gauss_legendre(int count, std::vector<double>& nodes, std::vector<double>& weights) {
    nodes.resize(static_cast<std::size_t>(count));
    weights.resize(static_cast<std::size_t>(count));
    for (int i = 0; i < count; ++i) {
      double x = std::cos(kPi * (i + 0.75) / (count + 0.5));
      double derivative = 1.0;
      for (int iteration = 0; iteration < 100; ++iteration) {
        double previous = 1.0, current = x;  // P_0, P_1, then the recurrence to P_count
        for (int n = 2; n <= count; ++n) {
          const double next = ((2.0 * n - 1.0) * x * current - (n - 1.0) * previous) / n;
          previous = current;
          current = next;
        }
        derivative = count * (x * current - previous) / (x * x - 1.0);
        const double step = current / derivative;
        x -= step;
        if (std::abs(step) < 1e-15) break;
      }
      nodes[static_cast<std::size_t>(i)] = x;
      weights[static_cast<std::size_t>(i)] = 2.0 / ((1.0 - x * x) * derivative * derivative);
    }
  }

}  // namespace curf::wake::kelvin

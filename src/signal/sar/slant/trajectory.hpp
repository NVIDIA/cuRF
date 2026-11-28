// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief ECEF aperture-reference trajectory fitting for SAR product geometry. */
#ifndef CURF_SRC_SIGNAL_SAR_SLANT_TRAJECTORY_HPP_
#define CURF_SRC_SIGNAL_SAR_SLANT_TRAJECTORY_HPP_

#include <algorithm>
#include <array>
#include <cstddef>
#include <numeric>
#include <span>
#include <vector>

#include "curf/signal/sar_slant_plane.h"
#include "signal/sar/slant/projection.hpp"

namespace curf::signal {
  /// @brief A fifth-degree ECEF position polynomial about time_origin_s, with residuals in metres.
  struct SarTrajectory {
    double time_origin_s{};
    int order = 5;
    std::array<Vec3, 6> coefficients{};
    double max_position_residual_m{};

    /// @brief Evaluate position or its first or second derivative at collection-relative time.
    Vec3 evaluate(double time_s, unsigned derivative = 0) const {
      using namespace projection_detail;  // NOLINT(build/namespaces)
      if (derivative > static_cast<unsigned>(order)) return {};
      Vec3 value{};
      for (int i = order; i >= static_cast<int>(derivative); --i) {
        double factor = 1;
        for (unsigned d = 0; d < derivative; ++d) factor *= i - static_cast<int>(d);
        value = add(scale(value, time_s - time_origin_s), scale(coefficients[i], factor));
      }
      return value;
    }

    /// @brief Express the same polynomial with collection start as the time origin.
    std::array<Vec3, 6> collection_coefficients() const {
      std::array<Vec3, 6> result{};
      double factorial = 1;
      for (unsigned i = 0; i < result.size(); ++i) {
        if (i > 0) factorial *= i;
        result[i] = projection_detail::scale(evaluate(0, i), 1 / factorial);
      }
      return result;
    }
  };

  inline SarTrajectory published_trajectory(const curf_sar_arp_poly& polynomial) {
    if (polynomial.order < 1 || polynomial.order > CURF_SAR_ARP_MAX_ORDER)
      throw std::invalid_argument("Invalid slant-plane ARP polynomial order");
    SarTrajectory trajectory{};
    trajectory.order = polynomial.order;
    for (int term = 0; term <= trajectory.order; ++term) {
      const double* xyz = polynomial.coefficients[term];
      if (!(std::isfinite(xyz[0]) && std::isfinite(xyz[1]) && std::isfinite(xyz[2])))
        throw std::invalid_argument("Nonfinite slant-plane ARP coefficient");
      trajectory.coefficients[term] = {xyz[0], xyz[1], xyz[2]};
    }
    return trajectory;
  }

  /// @brief Fit strictly increasing reference times to ECEF positions using normalized QR.
  inline SarTrajectory fit_sar_trajectory(std::span<const double> times,
                                          std::span<const Vec3> positions,
                                          int order) {
    using namespace projection_detail;  // NOLINT(build/namespaces)
    SarTrajectory result{};
    constexpr int capacity = 6;
    if (order < 1 || order >= capacity)
      throw std::invalid_argument("Aperture trajectory order is outside the supported range");
    const auto terms = static_cast<std::size_t>(order + 1);
    result.order = order;
    if (times.size() < terms || times.size() != positions.size())
      throw std::invalid_argument(
          "Aperture trajectory needs matching time and position arrays with at least order + 1 "
          "samples");
    for (std::size_t i = 0; i < times.size(); ++i) {
      if (!std::isfinite(times[i]) || !std::isfinite(norm(positions[i])) ||
          (i && !(times[i] > times[i - 1])))
        throw std::invalid_argument("Invalid or non-increasing aperture trajectory samples");
    }
    result.time_origin_s = std::midpoint(times.front(), times.back());
    const double time_scale = (times.back() - times.front()) / 2;
    const Vec3 position_origin = positions[times.size() / 2];
    std::array<std::vector<double>, capacity> basis;
    std::array<std::array<double, capacity>, capacity> upper{};
    std::array<Vec3, capacity> projected{};
    for (std::size_t j = 0; j < terms; ++j) {
      auto& column = basis[j];
      column.resize(times.size());
      for (std::size_t i = 0; i < times.size(); ++i)
        column[i] = std::pow((times[i] - result.time_origin_s) / time_scale, static_cast<int>(j));
      for (std::size_t k = 0; k < j; ++k) {
        const double weight =
            std::inner_product(column.begin(), column.end(), basis[k].begin(), 0.);
        upper[k][j] = weight;
        for (std::size_t i = 0; i < times.size(); ++i) column[i] -= weight * basis[k][i];
      }
      const double length =
          std::sqrt(std::inner_product(column.begin(), column.end(), column.begin(), 0.));
      if (!(length > 1e-10)) throw std::invalid_argument("Ill-conditioned aperture trajectory fit");
      upper[j][j] = length;
      for (std::size_t i = 0; i < times.size(); ++i) {
        column[i] /= length;
        projected[j] = add(projected[j], scale(subtract(positions[i], position_origin), column[i]));
      }
    }
    for (std::size_t j = terms; j-- > 0;) {
      for (std::size_t k = j + 1; k < terms; ++k)
        projected[j] = subtract(projected[j], scale(projected[k], upper[j][k]));
      projected[j] = scale(projected[j], 1 / upper[j][j]);
      result.coefficients[j] = scale(projected[j], 1 / std::pow(time_scale, static_cast<int>(j)));
    }
    result.coefficients[0] = add(result.coefficients[0], position_origin);
    result.coefficients = result.collection_coefficients();
    result.time_origin_s = 0;
    for (std::size_t i = 0; i < times.size(); ++i)
      result.max_position_residual_m =
          std::max(result.max_position_residual_m,
                   norm(subtract(result.evaluate(times[i]), positions[i])));
    return result;
  }
}  // namespace curf::signal
#endif  // CURF_SRC_SIGNAL_SAR_SLANT_TRAJECTORY_HPP_

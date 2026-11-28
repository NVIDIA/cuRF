// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host helpers of the analytic kinematics models (track, oscillation, seakeeping): the
 * entity parameter, row views, finiteness and output, and the chunked base query that a
 * model moving relative to a bound base composes each row onto.
 */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>

#include "radio/radio_models.hpp"

namespace curf::scene::detail {
  // The entity_id parameter (default 1), which must be positive.
  inline std::uint64_t positive_entity(const Params& params) {
    const std::int64_t id = integer(params, "entity_id", 1);
    require(id > 0, "kinematics entity must be positive");
    return static_cast<std::uint64_t>(id);
  }

  // Rows [first, first + count) of a dense [N, width] (or [N]) f64 view.
  inline TensorView rows(TensorView view,
                         std::int64_t first,
                         std::int64_t count,
                         int width) noexcept {
    if (view.empty()) return view;
    view.data = static_cast<double*>(view.data) + first * width;
    view.shape[0] = count;
    return view;
  }

  inline bool finite(const RigidPose& pose) noexcept {
    for (int j = 0; j < 3; ++j)
      if (!std::isfinite(pose.position[j]) || !std::isfinite(pose.velocity[j]) ||
          !std::isfinite(pose.angular_velocity[j]))
        return false;
    for (const double component : pose.attitude)
      if (!std::isfinite(component)) return false;
    return true;
  }

  inline void write(const RigidPose& pose,
                    std::int64_t row,
                    const TensorView& position,
                    const TensorView& velocity,
                    const TensorView& attitude,
                    const TensorView& angular_velocity) noexcept {
    std::copy(pose.position.begin(), pose.position.end(), host_data<double>(position) + 3 * row);
    std::copy(pose.velocity.begin(), pose.velocity.end(), host_data<double>(velocity) + 3 * row);
    std::copy(pose.attitude.begin(), pose.attitude.end(), host_data<double>(attitude) + 4 * row);
    if (!angular_velocity.empty())
      std::copy(pose.angular_velocity.begin(),
                pose.angular_velocity.end(),
                host_data<double>(angular_velocity) + 3 * row);
  }

  // The base pose fills the outputs, then motion(row, base, out) replaces each row with the
  // composed pose. Rows go in chunks so the base angular velocity, needed for the lever-arm
  // velocity, stages on the stack when the caller does not want it. The views must have
  // passed pose_views and every time must be finite. On a failure the outputs hold partial
  // results: earlier chunks are finished and the failing chunk may hold base poses.
  template <class Motion>
  Status pose_on_base(const IKinematics& base,
                      Epoch epoch,
                      const TensorView& time,
                      TensorView position,
                      TensorView velocity,
                      TensorView attitude,
                      TensorView angular_velocity,
                      Motion&& motion) noexcept {
    const std::int64_t count = time.shape[0];
    constexpr std::int64_t chunk = 64;
    std::array<double, 3 * chunk> staged_rates{};
    for (std::int64_t first = 0; first < count; first += chunk) {
      const std::int64_t rows_here = std::min(chunk, count - first);
      TensorView rates = rows(angular_velocity, first, rows_here, 3);
      if (rates.empty()) {
        rates = rows(position, first, rows_here, 3);
        rates.data = staged_rates.data();
      }
      Status status = base.pose(epoch,
                                rows(time, first, rows_here, 1),
                                rows(position, first, rows_here, 3),
                                rows(velocity, first, rows_here, 3),
                                rows(attitude, first, rows_here, 4),
                                rates);
      if (!is_ok(status)) return status;

      const double* p = host_data<double>(position) + 3 * first;
      const double* v = host_data<double>(velocity) + 3 * first;
      const double* q = host_data<double>(attitude) + 4 * first;
      const auto* w = static_cast<const double*>(rates.data);
      for (std::int64_t i = 0; i < rows_here; ++i) {
        const RigidPose base_pose{{p[3 * i], p[3 * i + 1], p[3 * i + 2]},
                                  {v[3 * i], v[3 * i + 1], v[3 * i + 2]},
                                  {q[4 * i], q[4 * i + 1], q[4 * i + 2], q[4 * i + 3]},
                                  {w[3 * i], w[3 * i + 1], w[3 * i + 2]}};
        RigidPose row{};
        status = motion(first + i, base_pose, row);
        if (!is_ok(status)) return status;
        write(row, first + i, position, velocity, attitude, angular_velocity);
      }
    }
    return success();
  }
}  // namespace curf::scene::detail

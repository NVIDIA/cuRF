// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host block checks of the complex-scene mechanisms (see carrier_checks.hpp).
 */
#include "stage/carrier_checks.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <utility>

#include "stage/stage_support.hpp"

namespace curf::complex_scene {

  bool has_receive_history(const PulseBlock& pulse) noexcept {
    const int n_win = pulse.header.window_count, n_tx = pulse.header.tx_count;
    const auto per_window = static_cast<int>(transmitters_per_ramp(pulse));
    if (static_cast<std::int64_t>(n_win) * per_window != n_tx) return true;
    const auto* nominal_ids = static_cast<const std::int64_t*>(pulse.windows.NominalTx.data);
    const auto* transmission_ids = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
    const auto* times = static_cast<const double*>(pulse.tx.TxTime.data);
    for (int window = 0; window < n_win; ++window) {
      const int first = window * per_window;
      if (nominal_ids[window] >= 0 && nominal_ids[window] != transmission_ids[first]) return true;
      for (int tx = 1; tx < per_window; ++tx)
        if (times[first + tx] != times[first]) return true;
    }
    return false;
  }

  fd_sar::Row sar_row(const PulseBlock& pulse, int tx_row) noexcept {
    fd_sar::Row row{};
    const std::pair<const TensorView*, fd_sar::Vector*> vectors[]{
        {&pulse.tx.TxPos, &row.tx},
        {&pulse.windows.RcvPos, &row.rx},
        {&pulse.sar.SRPPos, &row.srp},
        {&pulse.tx.TxVel, &row.tx_velocity},
        {&pulse.windows.RcvVel, &row.rx_velocity}};
    for (const auto& [source, destination] : vectors)
      std::copy_n(static_cast<const double*>(source->data) + 3 * std::ptrdiff_t{tx_row},
                  3,
                  destination->begin());
    return row;
  }

  double sar_scalar(const TensorView& view, int tx_row) noexcept {
    return static_cast<const double*>(view.data)[tx_row];
  }

  Status check_sar_row(const PulseBlock& pulse,
                       int tx_row,
                       bool empty_scene,
                       fd_sar::Row& row,
                       double& lower_s,
                       double& upper_s) noexcept {
    row = sar_row(pulse, tx_row);
    lower_s = sar_scalar(pulse.sar.TOA1, tx_row);
    upper_s = sar_scalar(pulse.sar.TOA2, tx_row);
    const Status status = fd_sar::validate_row(row,
                                               sar_scalar(pulse.sar.aFDOP, tx_row),
                                               lower_s,
                                               upper_s,
                                               sar_scalar(pulse.sar.aFRR1, tx_row),
                                               sar_scalar(pulse.sar.aFRR2, tx_row),
                                               sar_scalar(pulse.sar.TDTropoSRP, tx_row));
    if (!is_ok(status) || !empty_scene) return status;
    return fd_sar::validate_empty(lower_s, upper_s);
  }

  double distance_m(const double* a_m, const double* b_m) noexcept {
    double squared_m2 = 0.0;
    for (int j = 0; j < 3; ++j) squared_m2 += (a_m[j] - b_m[j]) * (a_m[j] - b_m[j]);
    return std::sqrt(squared_m2);
  }

  double body_lever_m(const MeshRowPose& pose, const ScenePoint& point_m) noexcept {
    return std::hypot(point_m.x_m - pose.body_origin_m[0],
                      point_m.y_m - pose.body_origin_m[1],
                      point_m.z_m - pose.body_origin_m[2]);
  }

  double rigid_speed_bound_m_s(const MeshRowPose& pose, double lever_m) noexcept {
    return std::hypot(pose.velocity_m_s[0], pose.velocity_m_s[1], pose.velocity_m_s[2]) +
           std::hypot(pose.angular_velocity[0],
                      pose.angular_velocity[1],
                      pose.angular_velocity[2]) *
               lever_m;
  }

  double checked_radius_m(const ScenePoint& center_m, double radius_m) noexcept {
    const double largest_m =
        std::max({std::abs(center_m.x_m), std::abs(center_m.y_m), std::abs(center_m.z_m)});
    return radius_m + 1e-12 * (radius_m + largest_m + 1.0);
  }

  Status check_path_support(const fd_sar::Row& row,
                            const ScenePoint& toward_m,
                            const SbrRowSummary& summary,
                            double lower_s,
                            double upper_s) noexcept {
    const double* tx_m = row.tx.data();
    const double toward[3] = {toward_m.x_m - tx_m[0],
                              toward_m.y_m - tx_m[1],
                              toward_m.z_m - tx_m[2]};
    const double length_m =
        std::sqrt(toward[0] * toward[0] + toward[1] * toward[1] + toward[2] * toward[2]);
    const double middle_m = 0.25 * (summary.shortest_path_m + summary.longest_path_m);
    const fd_sar::Vector center_m = {tx_m[0] + toward[0] * middle_m / length_m,
                                     tx_m[1] + toward[1] * middle_m / length_m,
                                     tx_m[2] + toward[2] * middle_m / length_m};
    const double radius_m = 0.25 * (summary.longest_path_m - summary.shortest_path_m) +
                            distance_m(tx_m, row.rx.data()) + 1e-9 * summary.longest_path_m;
    return fd_sar::validate_sphere(row, center_m, radius_m, lower_s, upper_s);
  }

  Status check_path_points(const double* tx_m,
                           const double* rx_m,
                           const SbrRowSummary& summary,
                           const ScenePoint& reference_anchor_m) noexcept {
    const double anchor_m[3] = {reference_anchor_m.x_m,
                                reference_anchor_m.y_m,
                                reference_anchor_m.z_m};
    const double reach_m = 0.5 * summary.longest_path_m * (1.0 + 1e-9);
    for (int j = 0; j < 3; ++j)
      if (!std::isfinite(tx_m[j]) || !std::isfinite(rx_m[j]) ||
          !(std::abs(tx_m[j] - anchor_m[j]) + reach_m <= std::numeric_limits<float>::max()))
        return invalid("complex scene carrier position or velocity is not representable");
    if (!(0.5 * summary.shortest_path_m * (1.0 - 1e-9) > distance_m(tx_m, rx_m)))
      return invalid("complex scene propagation legs must be positive and finite");
    return success();
  }

  Status check_mesh_point(const ScenePoint& position_m,
                          double reach_m,
                          const double* tx_m,
                          const double* rx_m,
                          const ScenePoint& reference_anchor_m) noexcept {
    const double point_m[3] = {position_m.x_m, position_m.y_m, position_m.z_m};
    const double anchor_m[3] = {reference_anchor_m.x_m,
                                reference_anchor_m.y_m,
                                reference_anchor_m.z_m};
    double tx_squared_m2 = 0;
    double rx_squared_m2 = 0;
    for (int j = 0; j < 3; ++j) {
      const double relative_m = point_m[j] - anchor_m[j];
      if (!std::isfinite(point_m[j]) || !std::isfinite(tx_m[j]) ||
          !(std::abs(relative_m) + reach_m <= std::numeric_limits<float>::max()))
        return invalid("complex scene carrier position or velocity is not representable");
      tx_squared_m2 += (point_m[j] - tx_m[j]) * (point_m[j] - tx_m[j]);
      rx_squared_m2 += (point_m[j] - rx_m[j]) * (point_m[j] - rx_m[j]);
    }
    if (!std::isfinite(tx_squared_m2) || !std::isfinite(rx_squared_m2) ||
        !(std::sqrt(tx_squared_m2) > reach_m) || !(std::sqrt(rx_squared_m2) > reach_m))
      return invalid("complex scene propagation legs must be positive and finite");
    return success();
  }

}  // namespace curf::complex_scene

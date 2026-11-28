// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Resolve native monostatic spotlight geometry and processing support. */
#ifndef CURF_SRC_SAR_SLANT_PLANE_HPP_
#define CURF_SRC_SAR_SLANT_PLANE_HPP_

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "common/processing/cuda_tensor.hpp"
#include "curf/signal/sar_setup.hpp"
#include "curf/signal/sar_slant_plane.h"
#include "signal/sar/slant/slant_plane_geometry.hpp"

namespace curf::signal {
  /// @brief Image intent and approximation limits for a fixed-SRP monostatic slant plane.
  struct SlantPlaneRequest {
    Vec3 reference_m;  ///< Fixed ECEF scene reference in metres.
    std::int64_t rows, columns;
    double row_spacing_m, column_spacing_m;
    BackprojectionModel model = BackprojectionModel::effective_center;
    double approximation_phase_rad = CURF_SAR_SETUP_DEFAULT_PHASE_LIMIT_RAD;
    double projection_limit_pixels = 0.1;
  };

  /// @brief Resolved geometry and aperture shared by formation and product metadata.
  struct ResolvedSlantPlane {
    SlantPlaneGeometry product;
    coordinates::ImageGrid formation_grid;  ///< The product grid rebased in local ENU.
    curf_sar_range_profile_sampling sampling;
    std::vector<double> tx_or_center_m, receive_m, references_m;  ///< ENU.
    std::vector<std::int64_t> valid_fx;  ///< Half-open native sample bounds.
    double common_axis_phase_bound_rad;
    curf_backprojection_assessment assessment;
    double max_velocity_residual_mps, sampled_projection_error_pixels;
  };

  /**
   * @brief Resolve one monostatic, fixed-SRP aperture and affine slant-plane image.
   * @details Synchronously reads host tensors and per-pulse support, then returns owned
   * values. The position fit and sampled projection checks use the specified pixel
   * tolerance. Both propagation modes enforce the common-axis phase limit. The midpoint
   * mode also charges its two-leg approximation against the same limit. No GPU work is
   * submitted. The caller owns selection, stream and payload allocation.
   */
  inline ResolvedSlantPlane resolve_slant_plane_internal(const SarApertureInputs& inputs,
                                                         const curf_sar_spotlight_support& aperture,
                                                         const SlantPlaneRequest& request) {
    using namespace projection_detail;  // NOLINT(build/namespaces)
    const auto model = static_cast<curf_backprojection_model>(request.model);
    const bool explicit_tx_rx = model == CURF_BACKPROJECTION_EXPLICIT_TX_RX;
    if ((!explicit_tx_rx && model != CURF_BACKPROJECTION_EFFECTIVE_CENTER) ||
        !(request.rows > 0 && request.columns > 0) ||
        !(request.row_spacing_m > 0 && request.column_spacing_m > 0) ||
        !std::isfinite(request.row_spacing_m) || !std::isfinite(request.column_spacing_m) ||
        !std::isfinite(request.approximation_phase_rad) || request.approximation_phase_rad < 0 ||
        !std::isfinite(request.projection_limit_pixels) || request.projection_limit_pixels < 0)
      throw std::invalid_argument("Invalid SAR slant-plane request");
    const auto native = inputs.native();
    const DLTensor* transmit = native.transmit_position_m;
    if (!transmit || transmit->ndim != 2 || !transmit->shape || transmit->shape[0] < 6 ||
        transmit->shape[0] > INT32_MAX)
      throw std::invalid_argument("Slant-plane setup requires at least six timed pulses");
    const std::int64_t pulses = transmit->shape[0];
    const auto count = static_cast<std::size_t>(pulses);
    const auto support_view = [&](const DLTensor* tensor, int rank) {
      const curf::detail::TensorView view =
          curf::detail::tensor_view(tensor, rank, kDLFloat, 64, true);
      if (view.n0 != pulses || (rank == 2 && view.n1 != 3))
        throw std::invalid_argument("Slant-plane support must match the selected pulse count");
      return view;
    };
    const curf::detail::TensorView tx_times = support_view(aperture.tx_time_s, 1);
    const curf::detail::TensorView rx_times = support_view(aperture.rx_time_s, 1);
    const curf::detail::TensorView fx_min = support_view(aperture.fx_min_hz, 1);
    const curf::detail::TensorView fx_max = support_view(aperture.fx_max_hz, 1);
    const curf::detail::TensorView tx_velocity = support_view(aperture.tx_velocity_mps, 2);
    const curf::detail::TensorView rx_velocity = support_view(aperture.rx_velocity_mps, 2);
    const auto sample = [](const curf::detail::TensorView& view, std::int64_t pulse, int axis = 0) {
      return static_cast<const double*>(view.data)[pulse * view.s0 + axis * view.s1];
    };
    const auto velocity = [&](const curf::detail::TensorView& view, std::int64_t pulse) -> Vec3 {
      return {sample(view, pulse, 0), sample(view, pulse, 1), sample(view, pulse, 2)};
    };

    std::vector<double> effective(count * 3);
    std::int64_t shape[]{pulses, 3}, strides[]{3, 1};
    const DLTensor
        positions{effective.data(), {kDLCPU, 0}, 2, {kDLFloat, 64, 1}, shape, strides, 0};
    // The checked setup validates all five native host tensors before the reads below.
    const auto axis = prepare_midpoint_sar_aperture(inputs, positions);
    const auto value = [](const DLTensor* tensor, std::int64_t p, std::int64_t j = 0) {
      const auto* bytes = static_cast<const std::byte*>(tensor->data) + tensor->byte_offset;
      const auto* values = reinterpret_cast<const double*>(bytes);
      const std::int64_t width = tensor->ndim == 2 ? tensor->shape[1] : 1;
      const std::int64_t row_stride = tensor->strides ? tensor->strides[0] : width;
      const std::int64_t column_stride =
          tensor->ndim == 2 && tensor->strides ? tensor->strides[1] : 1;
      return values[p * row_stride + j * column_stride];
    };
    const auto position = [&](const DLTensor* tensor, std::int64_t p) -> Vec3 {
      return {value(tensor, p, 0), value(tensor, p, 1), value(tensor, p, 2)};
    };
    const Vec3 scp = request.reference_m;
    if (!std::isfinite(norm(scp))) throw std::invalid_argument("Nonfinite scene reference");
    std::vector<double> reference_times(pulses);
    std::vector<Vec3> midpoints(pulses);
    std::vector<SarFrequencyLine> frequency_lines;
    frequency_lines.reserve(pulses);
    std::vector<std::int64_t> valid(2 * count);
    double processed_min = std::numeric_limits<double>::infinity(), processed_max = 0;
    double native_max = 0, reference_offset = 0;
    const auto finite_velocity = [](Vec3 value) {
      return std::isfinite(value.x) && std::isfinite(value.y) && std::isfinite(value.z);
    };
    for (std::int64_t p = 0; p < pulses; ++p) {
      if (!finite_velocity(velocity(tx_velocity, p)) || !finite_velocity(velocity(rx_velocity, p)))
        throw std::invalid_argument("Nonfinite aperture trajectory velocity");
      const Vec3 pulse_srp = position(native.reference_position_m, p);
      const double offset = norm(subtract(scp, pulse_srp));
      if (offset > 1e-6)
        throw std::invalid_argument(
            "Aperture reference positions disagree with the fixed scene reference");
      reference_offset = std::max(reference_offset, offset);
      const double tx_range = norm(subtract(position(native.transmit_position_m, p), scp));
      const double rx_range = norm(subtract(position(native.receive_position_m, p), scp));
      const double tx_time = sample(tx_times, p), rx_time = sample(rx_times, p);
      if (!(tx_range > 0 && rx_range > 0 && tx_time >= 0 && rx_time >= tx_time) ||
          (p && !(tx_time > sample(tx_times, p - 1))))
        throw std::invalid_argument("Invalid aperture Tx/Rx timing or geometry");
      reference_times[p] = tx_time + (rx_time - tx_time) * tx_range / (tx_range + rx_range);
      midpoints[p] = position(&positions, p);
      const double first = value(native.frequency_origin_hz, p),
                   step = value(native.frequency_step_hz, p);
      const double last = std::fma(native.frequency_samples - 1, step, first);
      const double lower = std::max(value(native.frequency_origin_hz, p), sample(fx_min, p));
      const double upper = std::min(last, sample(fx_max, p));
      if (!(lower < upper) || !std::isfinite(sample(fx_min, p)) ||
          !std::isfinite(sample(fx_max, p)))
        throw std::invalid_argument("Invalid processed frequency support");
      auto* interval = valid.data() + 2 * p;
      interval[0] =
          lower == first ? 0 : static_cast<std::int64_t>(std::ceil((lower - first) / step));
      interval[1] = upper == last ? native.frequency_samples - 1
                                  : static_cast<std::int64_t>(std::floor((upper - first) / step));
      if (interval[1] <= interval[0])
        throw std::invalid_argument(
            "Slant-plane formation needs at least two valid FX samples per pulse");
      const double first_valid = std::fma(interval[0], step, first);
      const double last_valid = std::fma(interval[1], step, first);
      processed_min = std::min(processed_min, first_valid);
      processed_max = std::max(processed_max, last_valid);
      const Vec3 gradient = add(unit(subtract(scp, position(native.transmit_position_m, p))),
                                unit(subtract(scp, position(native.receive_position_m, p))));
      frequency_lines.push_back({gradient, first_valid, step, interval[1] - interval[0] + 1});
      ++interval[1];
      native_max = std::max(native_max, last);
    }

    const double row_spacing = request.row_spacing_m;
    const double column_spacing = request.column_spacing_m;
    const double time = std::midpoint(reference_times.front(), reference_times.back());
    const coordinates::EcefEnuTransform enu(array(scp));
    const double scp_height = enu.frame().anchor()->ellipsoid_height_m;
    SarTrajectory trajectory{};
    double projection_error = 0, velocity_residual = 0;
    const coordinates::ImageGrid grid = [&] {
      for (int order = 1; order <= CURF_SAR_ARP_MAX_ORDER; ++order) {
        trajectory = fit_sar_trajectory(reference_times, midpoints, order);
        if (!(trajectory.max_position_residual_m <=
              request.projection_limit_pixels * std::min(row_spacing, column_spacing)))
          continue;
        const MonostaticProjection projection{trajectory.evaluate(time),
                                              trajectory.evaluate(time, 1)};
        try {
          const auto grid = make_slant_plane(scp,
                                             projection,
                                             request.rows,
                                             request.columns,
                                             row_spacing,
                                             column_spacing);
          const std::array<std::array<std::int64_t, 2>, 5> probes{
              {{0, 0},
               {0, grid.columns() - 1},
               {grid.rows() - 1, 0},
               {grid.rows() - 1, grid.columns() - 1},
               {grid.rows() / 2, grid.columns() / 2}}};
          projection_error = 0;
          velocity_residual = 0;
          for (std::int64_t p = 0; p < pulses; ++p) {
            const Vec3 native_velocity =
                add(scale(velocity(tx_velocity, p), 0.5), scale(velocity(rx_velocity, p), 0.5));
            const MonostaticProjection observed{midpoints[p], native_velocity};
            const MonostaticProjection fitted{trajectory.evaluate(reference_times[p]),
                                              trajectory.evaluate(reference_times[p], 1)};
            const double residual = norm(subtract(native_velocity, fitted.velocity_mps));
            if (!std::isfinite(residual))
              throw std::invalid_argument("Nonfinite fitted ARP velocity residual");
            velocity_residual = std::max(velocity_residual, residual);
            // Compare a native and fitted range/range-rate contour at each probe. The published
            // time-of-aperture uses the same polynomial and constant-time projection convention.
            for (const auto& probe : probes) {
              const Vec3 point = vec(grid.position(probe[0], probe[1]));
              const auto fitted_pixel = fitted.to_image(point, grid, scp);
              const auto native_pixel =
                  fitted.to_image(vec(observed.to_height(point, scp, scp_height)), grid, scp);
              projection_error = std::max(
                  projection_error,
                  std::hypot(fitted_pixel[0] - native_pixel[0], fitted_pixel[1] - native_pixel[1]));
            }
          }
          if (projection_error <= request.projection_limit_pixels) return grid;
        } catch (const std::invalid_argument&) {
          if (order == CURF_SAR_ARP_MAX_ORDER) throw;
        }
      }
      throw std::invalid_argument("Published ARP polynomial exceeds the slant-plane fit tolerance");
    }();

    const double radius =
        std::hypot((request.rows / 2) * row_spacing, (request.columns / 2) * column_spacing) +
        reference_offset;
    for (std::int64_t p = 0; p < pulses; ++p) {
      if (std::min(norm(subtract(position(native.transmit_position_m, p), scp)),
                   norm(subtract(position(native.receive_position_m, p), scp))) <= radius)
        throw std::invalid_argument(
            "Slant-plane footprint intersects the aperture distance domain");
    }
    const double limit = request.approximation_phase_rad;
    const double common_phase = 4 * kPi * axis.frequency_deviation_hz * radius / kSpeedOfLight;
    if (common_phase > limit)
      throw std::invalid_argument("Slant-plane common-axis phase bound exceeds the setup limit");
    curf_backprojection_assessment assessment{};
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_assess_affine_backprojection(native.transmit_position_m,
                                                          native.receive_position_m,
                                                          native.reference_position_m,
                                                          &grid.c_record(),
                                                          native_max,
                                                          axis.sampling.range_spacing_m,
                                                          limit - common_phase,
                                                          model,
                                                          &assessment,
                                                          &error);
    if (status != CURF_SUCCESS) throw Error(status, error);
    if (!explicit_tx_rx && !(assessment.midpoint_phase_bound_rad <= limit - common_phase))
      throw std::invalid_argument(
          "Slant-plane midpoint phase bound exceeded; select explicit_tx_rx");

    constexpr auto to_local = coordinates::TransformDirection::ecef_to_enu;
    const auto row = spotlight_axis_spectrum(frequency_lines, vec(grid.row_step_m()));
    const auto column = spotlight_axis_spectrum(frequency_lines, vec(grid.column_step_m()));
    const coordinates::ImageGrid local_grid(enu.frame(),
                                            enu.position(grid.origin_m(), to_local),
                                            enu.vector(grid.row_step_m(), to_local),
                                            enu.vector(grid.column_step_m(), to_local),
                                            grid.rows(),
                                            grid.columns());
    std::vector<double> tx_or_center(3 * count), receive, references(3 * count);
    if (explicit_tx_rx) receive.resize(3 * count);
    for (std::int64_t p = 0; p < pulses; ++p) {
      const auto store = [&](std::vector<double>& output, Vec3 point) {
        const auto local = enu.position(array(point), to_local);
        std::copy(local.begin(), local.end(), output.data() + 3 * p);
      };
      const Vec3 tx = explicit_tx_rx ? position(native.transmit_position_m, p) : midpoints[p];
      store(tx_or_center, tx);
      if (explicit_tx_rx) store(receive, position(native.receive_position_m, p));
      store(references, position(native.reference_position_m, p));
    }
    return {{grid,
             trajectory,
             time,
             row,
             column,
             scp_height,
             processed_min,
             processed_max,
             reference_times.front(),
             reference_times.back()},
            local_grid,
            axis.sampling,
            std::move(tx_or_center),
            std::move(receive),
            std::move(references),
            std::move(valid),
            common_phase,
            assessment,
            velocity_residual,
            projection_error};
  }
}  // namespace curf::signal
#endif  // CURF_SRC_SAR_SLANT_PLANE_HPP_

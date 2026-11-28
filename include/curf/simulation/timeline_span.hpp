// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The earliest and latest receive times of a bounded timeline, read window by window in
 * fixed chunks. Models that sample a track over the whole collection (the seakeeping table, the
 * wake's run span) share this scan.
 */
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <limits>
#include <new>
#include <vector>

namespace curf {

  /** Receive windows read per ITimeline::windows() call of receive_time_range(). */
  inline constexpr std::int32_t kTimelineScanChunkWindows = 4096;

  /**
   * The earliest and latest RcvTime of the timeline's windows [description.first_window,
   * description.first_window + window_count), in seconds after description.collection_epoch.
   * A host call; window_count <= 0 succeeds with earliest_s = +inf and latest_s = -inf. A
   * failed ITimeline::windows() status is returned unchanged; out_of_memory when the host
   * buffers cannot be allocated, internal for any other exception.
   */
  inline Status receive_time_range(const ITimeline& timeline,
                                   const TimelineDescription& description,
                                   std::int32_t window_count,
                                   double& earliest_s,
                                   double& latest_s) noexcept {
    const auto host_view = [](void* data, DType dtype, std::int64_t rows, std::int64_t width) {
      TensorView
          view{data, dtype, Device::host, static_cast<std::uint8_t>(width ? 2 : 1), 0, -1, {rows}};
      if (width) view.shape[1] = width;
      return view;
    };
    earliest_s = std::numeric_limits<double>::infinity();
    latest_s = -earliest_s;
    if (window_count <= 0) return success();
    try {
      const auto chunk =
          static_cast<std::size_t>(std::min(window_count, kTimelineScanChunkWindows));
      std::vector<std::int64_t> nominal(chunk);
      std::vector<double> receive_s(chunk), axis0(chunk), axis_step(chunk), srp(3 * chunk);
      std::vector<std::vector<double>> sar_columns(6, std::vector<double>(chunk));
      std::vector<std::uint32_t> beam(chunk), phase_reference(chunk);
      for (std::int32_t first = 0; first < window_count; first += kTimelineScanChunkWindows) {
        const std::int32_t rows = std::min(kTimelineScanChunkWindows, window_count - first);
        Windows windows{};
        windows.NominalTx = host_view(nominal.data(), DType::i64, rows, 0);
        windows.RcvTime = host_view(receive_s.data(), DType::f64, rows, 0);
        windows.SC0 = host_view(axis0.data(), DType::f64, rows, 0);
        windows.SCSS = host_view(axis_step.data(), DType::f64, rows, 0);
        windows.RxBeamId = host_view(beam.data(), DType::u32, rows, 0);
        windows.RxPhaseRefId = host_view(phase_reference.data(), DType::u32, rows, 0);
        WindowSar sar{};
        sar.SRPPos = host_view(srp.data(), DType::f64, rows, 3);
        TensorView* sar_views[6] =
            {&sar.aFDOP, &sar.aFRR1, &sar.aFRR2, &sar.TOA1, &sar.TOA2, &sar.TDTropoSRP};
        for (int column = 0; column < 6; ++column)
          *sar_views[column] = host_view(sar_columns[column].data(), DType::f64, rows, 0);
        const Status status = timeline.windows(description.first_window + first,
                                               rows,
                                               description.collection_epoch,
                                               windows,
                                               sar);
        if (!is_ok(status)) return status;
        for (std::int32_t row = 0; row < rows; ++row) {
          earliest_s = std::min(earliest_s, receive_s[static_cast<std::size_t>(row)]);
          latest_s = std::max(latest_s, receive_s[static_cast<std::size_t>(row)]);
        }
      }
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "timeline receive-time scan allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "timeline receive-time scan failed");
    }
    return success();
  }

}  // namespace curf

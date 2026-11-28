// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Reads and checks the transmit antenna sequence of a dechirped timeline.
 */
#include "synthesis/transmit_antennas.hpp"

#include <curf/core/diagnostics.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/radio/processing.hpp>
#include <new>
#include <string>
#include <utility>

#include "common/model_support.hpp"

namespace curf::scene::detail {
  namespace {
    // "1, 2" for the antennas flagged in `listed`.
    std::string antenna_list(const std::vector<bool>& listed) {
      std::string text;
      for (std::size_t antenna = 0; antenna < listed.size(); ++antenna)
        if (listed[antenna]) text += (text.empty() ? "" : ", ") + std::to_string(antenna);
      return text;
    }
  }  // namespace

  Status transmit_antenna_order(const ITimeline& timeline,
                                const TimelineDescription& timing,
                                std::size_t antennas,
                                bool array_bound,
                                std::vector<std::uint32_t>& order) noexcept {
    try {
      if (timing.ddm_transmitters) {
        if (static_cast<std::size_t>(timing.ddm_transmitters) != antennas)
          return invalid("FMCW DDM num_tx must match the transmit antenna array");
        order.resize(antennas);
        for (std::size_t tx = 0; tx < antennas; ++tx) order[tx] = static_cast<std::uint32_t>(tx);
        return success();
      }
      if (!timing.bounded || timing.planned_windows < 1) {
        // execute still checks the rows of each block.
        if (antennas > 1)
          return unsupported(
              "an array with several transmit antennas needs a bounded dechirped timeline");
        order.assign(1, 0);
        return success();
      }
      radio::TransmitRows rows;
      Status status = rows.reserve(static_cast<std::int32_t>(kMaximumHistory));
      if (!is_ok(status)) return status;
      std::vector<bool> used(antennas, false), absent;
      std::vector<std::uint32_t> nominal;
      nominal.reserve(static_cast<std::size_t>(timing.planned_windows));
      for (std::int64_t window = 0; window < timing.planned_windows; ++window) {
        TransmitSlice slice = rows.slice();
        status = timeline.transmit_history(timing.first_window + window,
                                           1,
                                           timing.collection_epoch,
                                           slice);
        if (!is_ok(status)) return status;
        if (slice.count < 1) return invalid("schedule window has no transmission");
        for (std::int32_t row = 0; row < slice.count; ++row) {
          const std::uint32_t antenna = rows.tx_config_id[static_cast<std::size_t>(row)];
          if (antenna < antennas) {
            used[antenna] = true;
          } else {
            if (absent.size() <= antenna) absent.resize(std::size_t{antenna} + 1, false);
            absent[antenna] = true;
          }
        }
        // Rows are chronological, so the window's own ramp is the last.
        nominal.push_back(rows.tx_config_id[static_cast<std::size_t>(slice.count - 1)]);
      }
      if (!absent.empty()) {
        log(LogLevel::error,
            "schedule: the timeline's fmcw.tx_sequence names transmit antenna " +
                antenna_list(absent) + ", but the array has " + std::to_string(antennas) +
                (array_bound ? " (tx_offsets_body_m; indices start at 0)"
                             : " (no array is bound)"));
        return invalid(
            "the timeline's fmcw.tx_sequence names a transmit antenna the "
            "schedule's array does not have");
      }
      used.flip();
      if (const std::string unused = antenna_list(used); !unused.empty()) {
        log(LogLevel::error,
            "schedule: transmit antenna " + unused + " of the array's " + std::to_string(antennas) +
                " never transmits; list every antenna in the timeline's fmcw.tx_sequence "
                "(its default [0] uses antenna 0 only)");
        return invalid(
            "the schedule's array has a transmit antenna that the timeline's "
            "fmcw.tx_sequence never uses");
      }

      // Shortest period p with nominal[i] == nominal[i % p] for every window.
      std::size_t period = 1;
      for (; period < nominal.size(); ++period) {
        std::size_t i = period;
        while (i < nominal.size() && nominal[i] == nominal[i % period]) ++i;
        if (i == nominal.size()) break;
      }
      nominal.resize(period);
      order = std::move(nominal);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "schedule antenna sequence allocation failed");
    } catch (...) {
      return failure(StatusCode::internal, "schedule antenna sequence check failed");
    }
  }

  void log_array(std::size_t receive_elements,
                 std::size_t transmit_antennas,
                 const std::vector<std::uint32_t>& order) noexcept {
    try {
      std::string line = "array: " + std::to_string(receive_elements) + " receive element" +
                         (receive_elements == 1 ? "" : "s") + ", " +
                         std::to_string(transmit_antennas) + " transmit antenna" +
                         (transmit_antennas == 1 ? "" : "s") + ", order ";
      for (std::size_t i = 0; i < order.size(); ++i)
        line += (i ? "," : "") + std::to_string(order[i]);
      log(LogLevel::info, line);
    } catch (...) {
      // The line is informational; a failed allocation drops it.
    }
  }
}  // namespace curf::scene::detail

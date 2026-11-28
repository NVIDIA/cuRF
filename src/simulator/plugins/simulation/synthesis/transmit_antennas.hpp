// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The schedule stage's check of a timeline's transmit antenna sequence.
 *
 * Host-only and kept out of schedule_stage.cu, whose device math headers call
 * the unqualified math log() that curf::log (diagnostics.hpp) would hide.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <curf/simulation/interfaces.hpp>
#include <vector>

namespace curf::scene::detail {
  /**
   * Time-division transmit antennas of a dechirped timeline. Reads every
   * window's transmissions (TransmitSlice::tx_config_id) and refuses an
   * antenna index that is not below `antennas` and an antenna that never
   * transmits; an error log line names the antennas, the status text is
   * static. On success `order` is the antenna of each window's own ramp,
   * reduced to its shortest repetition. An unbounded timeline cannot be read
   * ahead: it is accepted with one antenna (order {0}) and refused with more.
   * `order` changes only on success.
   */
  Status transmit_antenna_order(const ITimeline& timeline,
                                const TimelineDescription& timing,
                                std::size_t antennas,
                                bool array_bound,
                                std::vector<std::uint32_t>& order) noexcept;

  /**
   * One info line with the resolved array, for example
   * "array: 4 receive elements, 3 transmit antennas, order 0,1,2".
   */
  void log_array(std::size_t receive_elements,
                 std::size_t transmit_antennas,
                 const std::vector<std::uint32_t>& order) noexcept;
}  // namespace curf::scene::detail

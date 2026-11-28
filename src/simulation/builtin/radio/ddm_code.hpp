// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file @brief Internal FMCW DDM schedule validation, sizing and phase evaluation. */
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <limits>
#include <numbers>
#include <span>

namespace curf::scene::detail {

  // The caller validates the TX count and dwell size. A nonpositive result
  // means that the row budget cannot hold even one window and its history.
  inline std::int64_t ddm_block_windows(std::int64_t transmitters,
                                        std::int64_t ramps,
                                        std::int64_t history,
                                        std::int64_t maximum_windows,
                                        bool meshes) noexcept {
    const std::int64_t source_budget = meshes ? maximum_windows : 2 * maximum_windows;
    const std::int64_t ramp_budget = source_budget / transmitters;
    // If the dwell fits the row budget, every block's look-back is also inside it.
    if (ramps <= ramp_budget) return std::min(maximum_windows, ramps);
    return std::min(maximum_windows, ramp_budget - std::clamp<std::int64_t>(history, 0, ramps - 1));
  }

  // Offsets are cycles per code sample. An explicit phase table is TX-major,
  // with one column per sawtooth ramp or up/down pair. All angles are radians.
  struct DdmCode {
    std::span<const double> offsets;
    std::span<const double> initial_phase_rad;
    std::span<const double> phase_codes_rad;
  };

  // Validate the code against the dwell and TX array independently of how
  // the configuration was authored. The caller owns the coefficient storage.
  inline Status validate_ddm_code(const DdmCode& code,
                                  std::int32_t transmitters,
                                  std::int32_t ramps,
                                  bool pairs) noexcept {
    if (transmitters < 1 || ramps < 1 || (pairs && ramps % 2 != 0))
      return invalid("DDM needs a nonempty TX array and complete FMCW ramps or pairs");

    const bool linear = !code.offsets.empty();
    const bool explicit_codes = !code.phase_codes_rad.empty();
    if (linear == explicit_codes)
      return invalid("DDM requires either linear offsets or explicit phase codes");
    const auto tx_count = static_cast<std::size_t>(transmitters);
    const auto samples = static_cast<std::size_t>(pairs ? ramps / 2 : ramps);
    if (linear) {
      if (code.offsets.size() != tx_count ||
          (!code.initial_phase_rad.empty() && code.initial_phase_rad.size() != tx_count))
        return invalid("DDM offsets and supplied initial phases must match the TX array");
      for (double offset : code.offsets)
        if (!std::isfinite(offset) || offset < 0 || offset >= 1)
          return invalid("DDM offsets must be finite cycles per code sample in [0, 1)");
    } else {
      if (!code.initial_phase_rad.empty())
        return invalid("DDM explicit phase codes already include initial phase");
      if (code.phase_codes_rad.size() / samples != tx_count ||
          code.phase_codes_rad.size() % samples != 0)
        return invalid("DDM explicit phase codes must have one sample per TX and chirp or pair");
    }

    for (double phase : linear ? code.initial_phase_rad : code.phase_codes_rad)
      if (!std::isfinite(phase)) return invalid("DDM phase angles must be finite");
    return success();
  }

  // Evaluate a validated schedule at a dwell-relative *emission* ramp and TX.
  // Look-back echoes therefore use the earlier ramp's code. The two ramps
  // of a triangle pair share one sample even if delivered in different blocks.
  inline double ddm_phase_cycles(const DdmCode& code,
                                 std::int32_t ramps,
                                 bool pairs,
                                 std::int32_t emission_ramp,
                                 std::int32_t tx) noexcept {
    constexpr double turn = 2 * std::numbers::pi_v<double>;
    const auto sample = static_cast<std::size_t>(pairs ? emission_ramp / 2 : emission_ramp);
    if (code.offsets.empty()) {
      const auto samples = static_cast<std::size_t>(pairs ? ramps / 2 : ramps);
      return std::remainder(code.phase_codes_rad[static_cast<std::size_t>(tx) * samples + sample],
                            turn) /
             turn;
    }
    const double offset = code.offsets[tx];
    const auto index = static_cast<double>(sample);
    // Keep the fractional cycles that are rounded out of a large product.
    const double high = offset * index;
    const double low = std::fma(offset, index, -high);
    const double initial = code.initial_phase_rad.empty()
                               ? 0
                               : std::remainder(code.initial_phase_rad[tx], turn) / turn;
    return std::remainder(std::remainder(high, 1.0) + low + initial, 1.0);
  }

  // Scale a contiguous range of ramp rows to its contiguous range of source
  // emission rows. Rows are ramp-major with TX as the inner dimension.
  // Work limits are checked before the results become visible to the caller.
  inline Status ddm_emission_span(std::int32_t first_ramp_row,
                                  std::int32_t ramp_rows,
                                  std::int32_t transmitters,
                                  std::int32_t& first,
                                  std::int32_t& count) noexcept {
    if (first_ramp_row < 0 || ramp_rows < 0 || transmitters < 1)
      return invalid("invalid DDM emission span");
    const auto tx = static_cast<std::int64_t>(transmitters);
    const std::int64_t begin = first_ramp_row * tx;
    const std::int64_t size = ramp_rows * tx;
    if (begin + size > std::numeric_limits<std::int32_t>::max())
      return failure(StatusCode::work_limit, "DDM emission span exceeds the source-row limit");
    first = static_cast<std::int32_t>(begin);
    count = static_cast<std::int32_t>(size);
    return success();
  }

}  // namespace curf::scene::detail

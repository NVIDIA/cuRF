// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Private host setup for the PC taper and the RD window, on the shared
 *        radio taper (curf/signal/taper.hpp).
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/signal/taper.hpp>
#include <new>
#include <vector>

namespace curf::dsp::pc_rd_detail {
  using radio::check_taper;

  // FP64 weights over length samples, their record and, when keep is set, the
  // f32 weights the device applies. table is unchanged on failure.
  inline Status taper_table(const radio::Taper& taper,
                            std::int64_t length,
                            bool keep,
                            TaperRecord& record,
                            std::vector<float>& table) noexcept {
    if (length < 0) return failure(StatusCode::invalid_argument, "PC/RD taper length is negative");
    try {
      std::vector<double> weights(static_cast<std::size_t>(length));
      TaperRecord value{};
      const Status status = radio::taper_weights(taper, weights, &value);
      if (!is_ok(status)) return status;
      std::vector<float> values;
      if (keep) values.assign(weights.begin(), weights.end());
      record = value;
      table = std::move(values);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "PC/RD taper setup allocation failed");
    }
  }
}  // namespace curf::dsp::pc_rd_detail

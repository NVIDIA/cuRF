// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The receive pose paired with each transmission row of a pulse block.
 *
 * The carrier link evaluates the RX antenna and beam at this pose, and Points
 * gives it to the RCS model as the receive end of each echo's geometry.
 */
#pragma once

#include "common/kernel_limits.hpp"

namespace curf::scene::detail {
  // The receive pose each transmission row uses for its RX antenna direction
  // and RX beam: the window nominally paired with the transmission, else the
  // first window received at or after it, else the last window; -1 only for
  // a block without windows (the TX pose is used then).
  struct ReceiveRows {
    std::int32_t window[kMaximumHistory];
    std::uint32_t beam[kMaximumHistory];
  };

  // Fill `rows` for the block's T transmissions from its host rows.
  inline Status receive_rows(const PulseBlock& pulse, ReceiveRows& rows) noexcept {
    const std::int32_t transmissions = pulse.header.tx_count, windows = pulse.header.window_count;
    if (transmissions < 0 || transmissions > static_cast<std::int32_t>(kMaximumHistory) ||
        windows < 0)
      return unsupported("carrier link transmission count exceeds its bound");
    const auto* ids = static_cast<const std::int64_t*>(pulse.tx.transmission_id.data);
    const auto* tx_times = static_cast<const double*>(pulse.tx.TxTime.data);
    const auto* tx_beams = static_cast<const std::uint32_t*>(pulse.tx.beam_cmd_id.data);
    const auto* nominal = static_cast<const std::int64_t*>(pulse.windows.NominalTx.data);
    const auto* receive_times = static_cast<const double*>(pulse.windows.RcvTime.data);
    const auto* rx_beams = static_cast<const std::uint32_t*>(pulse.windows.RxBeamId.data);
    for (std::int32_t row = 0; row < transmissions; ++row) {
      std::int32_t window = -1;
      for (std::int32_t w = 0; w < windows && window < 0; ++w)
        if (nominal[w] == ids[row]) window = w;
      for (std::int32_t w = 0; w < windows && window < 0; ++w)
        if (receive_times[w] >= tx_times[row]) window = w;
      if (window < 0 && windows) window = windows - 1;
      rows.window[row] = window;
      rows.beam[row] = window >= 0 ? rx_beams[window] : tx_beams[row];
    }
    return success();
  }

}  // namespace curf::scene::detail

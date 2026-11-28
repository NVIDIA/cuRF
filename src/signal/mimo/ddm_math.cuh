// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Shared centered DDM band mapping.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "curf/signal/ddm.h"

namespace curf::detail {
  struct DdmBands {
    std::int64_t doppler, width;
    std::vector<std::int64_t> band_by_tx, tx_by_band;
  };

  inline DdmBands ddm_bands(curf_ddm_band_spec spec, std::int64_t doppler) {
    if (doppler < 1 || !spec.offsets || !spec.num_tx ||
        spec.num_tx > static_cast<std::uint64_t>(doppler))
      throw std::invalid_argument("DDM needs one offset per transmitter and a positive spectrum");
    const auto tx = static_cast<std::int64_t>(spec.num_tx);
    const std::int64_t band_width = doppler / tx;
    if (doppler % tx || spec.guard_bins < 0 || spec.guard_bins >= band_width)
      throw std::invalid_argument("DDM Doppler extent or guard bins do not fit the TX bands");
    DdmBands result{doppler,
                    band_width - spec.guard_bins,
                    std::vector<std::int64_t>(tx),
                    std::vector<std::int64_t>(tx, -1)};
    for (std::int64_t m = 0; m < tx; ++m) {
      const double offset = spec.offsets[m];
      if (!(offset >= 0 && offset < 1))
        throw std::invalid_argument("DDM offsets must be in [0, 1)");
      const long double bins = static_cast<long double>(offset) * doppler;
      const long double rounded = std::round(bins);
      if (std::abs(bins - rounded) > 1e-8L || rounded >= doppler)
        throw std::invalid_argument("DDM offset is not an integer bin");
      const auto start = static_cast<std::int64_t>(rounded);
      const std::int64_t band = start / band_width;
      if (start % band_width || result.tx_by_band[band] >= 0)
        throw std::invalid_argument("DDM offsets must occupy each exact band origin once");
      result.band_by_tx[m] = band;
      result.tx_by_band[band] = m;
    }
    return result;
  }

  inline constexpr std::size_t kInlineDdmBands = 512;
  struct InlineDdmBands {
    std::uint16_t values[kInlineDdmBands]{};

    __device__ std::int64_t operator[](std::int64_t tx) const { return values[tx]; }
  };

  inline InlineDdmBands inline_ddm_bands(const DdmBands& bands) {
    InlineDdmBands result{};
    for (std::size_t tx = 0; tx < bands.band_by_tx.size(); ++tx)
      result.values[tx] = static_cast<std::uint16_t>(bands.band_by_tx[tx]);
    return result;
  }

  // The usable band spans [origin - floor(W/2), origin + ceil(W/2)).
  // Apply the signed bin on the full circular axis, then index centered storage.
  __host__ __device__ inline std::int64_t ddm_source_bin(std::int64_t band,
                                                         std::int64_t tx,
                                                         std::int64_t doppler,
                                                         std::int64_t width,
                                                         std::int64_t bin) {
    const std::int64_t origin = band * (doppler / tx);
    const std::int64_t center = doppler / 2;
    const std::int64_t centered_origin =
        origin >= doppler - center ? origin - (doppler - center) : origin + center;
    const std::int64_t delta = bin - width / 2;
    if (delta < -centered_origin) return doppler + (centered_origin + delta);
    if (delta >= doppler - centered_origin) return delta - (doppler - centered_origin);
    return centered_origin + delta;
  }
}  // namespace curf::detail

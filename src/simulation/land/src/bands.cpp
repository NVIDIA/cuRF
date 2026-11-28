// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Band table and band selection.
 */
#include <array>
#include <cmath>
#include <curf/simulation/land/bands.hpp>

namespace curf::land_clutter {

  namespace {
    // Edges: IEEE letter bands as listed for the Billingsley model by the MathWorks
    // `landreflectivity` reference page (VHF 0.03–0.3, UHF 0.3–1, L 1–2, S 2–4,
    // X 8–12 GHz). Nominal: Billingsley [B02] Phase One frequencies. L = 1230 MHz is
    // verified ([RSC09] slide 31); VHF 167, UHF 435, S 3240 and X 9200 MHz are
    // UNVERIFIED (from memory of [B02] Ch. 1) and only scale a preset's gamma.
    constexpr std::array<BandInfo, kBandCount> kBands{{
        {Band::vhf, "VHF", 30.0e6, 300.0e6, 167.0e6},
        {Band::uhf, "UHF", 300.0e6, 1.0e9, 435.0e6},
        {Band::l, "L", 1.0e9, 2.0e9, 1230.0e6},
        {Band::s, "S", 2.0e9, 4.0e9, 3240.0e6},
        {Band::x, "X", 8.0e9, 12.0e9, 9200.0e6},
    }};
  }  // namespace

  Status band_info(Band band, const BandInfo*& info) noexcept {
    const int index = static_cast<int>(band);
    if (index < 0 || index >= kBandCount)
      return failure(StatusCode::invalid_argument, "land-clutter band is out of range");
    info = &kBands[index];
    return success();
  }

  Status select_band(double carrier_hz, Band& band) noexcept {
    if (!std::isfinite(carrier_hz) || carrier_hz < kTabledLowHz || carrier_hz > kTabledHighHz)
      return failure(StatusCode::not_supported,
                     "carrier frequency is outside the tabled land-clutter bands "
                     "(30 MHz to 12 GHz); give gamma_db or a sigma0_table");
    // Highest band whose lower edge is at or below the carrier: shared edges go up.
    for (int index = kBandCount - 1; index >= 0; --index) {
      const BandInfo& info = kBands[index];
      if (carrier_hz < info.low_hz) continue;
      if (carrier_hz <= info.high_hz) {
        band = info.band;
        return success();
      }
      // Above this band's top: only the S-X gap reaches here. Nearer edge in log
      // frequency, so S up to sqrt(4 * 8) GHz inclusive.
      const BandInfo& upper = kBands[index + 1];
      const double to_lower = std::log(carrier_hz / info.high_hz);
      const double to_upper = std::log(upper.low_hz / carrier_hz);
      band = to_lower <= to_upper ? info.band : upper.band;
      return success();
    }
    return failure(StatusCode::internal, "land-clutter band table has no band for the carrier");
  }

}  // namespace curf::land_clutter

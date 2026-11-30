// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Radar bands of the land-clutter tables and the band rule.
 *
 * Sources and the rule are in docs/explanation/simulation/physics/land-clutter.md.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>

namespace curf::land_clutter {

  /** The five bands of Billingsley's Phase One measurements, low to high. */
  enum class Band : std::int32_t { vhf, uhf, l, s, x };

  inline constexpr int kBandCount = 5;

  /** A band's edges (IEEE letter bands) and the Billingsley measurement frequency, in Hz. */
  struct BandInfo {
    Band band;
    const char* name;
    double low_hz;
    double high_hz;
    double nominal_hz;
  };

  /** The tabled span of every band: carriers outside it are refused for presets and wind. */
  inline constexpr double kTabledLowHz = 30.0e6;
  inline constexpr double kTabledHighHz = 12.0e9;

  /** Edges and nominal frequency of a band; a value outside the enum is invalid_argument. */
  Status band_info(Band band, const BandInfo*& info) noexcept;

  /**
   * Select the tabled band for a carrier: the band whose edges contain it (a shared
   * edge goes to the upper band); in the 4–8 GHz gap, the nearer edge in log-frequency
   * (ties to the lower band). Outside [30 MHz, 12 GHz], or not finite: not_supported.
   */
  Status select_band(double carrier_hz, Band& band) noexcept;

}  // namespace curf::land_clutter

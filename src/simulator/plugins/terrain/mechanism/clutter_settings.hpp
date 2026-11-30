// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The parameter schema of curf.terrain.clutter
 * (docs/reference/simulation/plugins/terrain.md) and its validated settings. A key left out is
 * automatic: the patch spacing, the visibility interval and the trunk capacity are then derived.
 */
#pragma once

#include <cstdint>
#include <curf/simulator/config/schema.hpp>

namespace curf::terrain {
  inline constexpr std::int64_t kDefaultMaxTileCarriers = 4194304;
  inline constexpr std::int64_t kDefaultMaxBlockRows = 16;
  inline constexpr std::int64_t kMaxBlockRowsLimit = std::int64_t{1} << 20;
  // The rural example uses 6; the canopy class label holds the layer in 4 bits.
  inline constexpr std::int32_t kMaxCanopyLayers = 8;
  static_assert(kMaxCanopyLayers <= 16, "the canopy class label holds the layer in 4 bits");
  inline constexpr std::int64_t kAutoValue = -1;  // an integer key left to the auto rule

  struct ClutterSettings {
    std::uint64_t seed = 1;
    double origin_m[2] = {0.0, 0.0};  // the clutter region's lower-left corner, scene frame
    double extent_m[2] = {0.0, 0.0};
    double patch_spacing_m = 0.0;  // 0: auto
    std::int32_t canopy_layers = 2;
    bool ground = true;
    bool canopy = true;
    bool trunk = true;
    bool shadow = true;
    bool motion = true;
    double wind_mps = 4.0;  // Billingsley motion and the water sigma0
    std::int64_t visibility_interval_ns = kAutoValue;
    double footprint_radius_m = 0.0;  // 0: no footprint culling
    std::int64_t max_tile_carriers = kDefaultMaxTileCarriers;
    std::int64_t max_trunks = kAutoValue;  // auto: ceil(region area / 4 m^2)
    std::int64_t max_block_rows = kDefaultMaxBlockRows;
    // The GPS ns origin of the vegetation motion clock; without it, the timeline's collection
    // epoch.
    bool has_motion_reference = false;
    std::int64_t motion_reference_epoch_gps_ns = 0;
  };

  const ParamSchema& clutter_schema() noexcept;

  // Reads schema-normalized parameters; throws ParamError naming the refused key.
  ClutterSettings read_clutter_settings(const Params& params);
}  // namespace curf::terrain

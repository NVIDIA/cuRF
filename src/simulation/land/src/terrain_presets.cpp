// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Cited terrain preset tables.
 *
 * Billingsley sigma0 F^4 (dB), columns VHF, UHF, L, S, X: J. B. Billingsley,
 * "Low-Angle Radar Land Clutter", 2002 [B02], as reproduced in the Radar Systems
 * Course, Lecture 10 Part 1 "Radar Clutter", IEEE New Hampshire Section, 2009
 * [RSC09], slide 28 ("Median Value of sigma0 F^4 (dB)", adapted from Billingsley).
 * Row numbers below are the slide's rows 1-12. Anchor angles are the class
 * midpoints of the slide's depression-angle classes.
 *
 * Constant gamma at X-band: D. K. Barton, "Modern Radar System Analysis", 1988 [Ba88],
 * as reproduced in J. J. Strydom, UCT M.Eng. thesis, 2012 [S12], Table 1, p. 10:
 * urban or mountainous -5 dB; crops, bushes and trees -10 to -15 dB; desert,
 * grassland and marshy terrain -20 dB. Forest takes -10 and agriculture -15 (a
 * choice within the cited range).
 *
 * Default statistics: K with nu = 1 for every preset; a region may override it.
 */
#include <array>
#include <cmath>
#include <curf/simulation/land/terrain_presets.hpp>

namespace curf::land_clutter {

  namespace {
    constexpr std::array<PresetTable, kTerrainPresetCount> kPresets{{
        // [RSC09] row 1, Urban; no angle class. [S12] Table 1: urban -5 dB.
        {TerrainPreset::urban,
         "urban",
         1,
         {{kBillingsleyTopDeg, {-20.9, -16.0, -12.6, -10.1, -10.8}}},
         -5.0,
         kPresetDefaultDistribution},
        // Row 2, Mountains; no angle class. [S12] Table 1: mountainous -5 dB.
        {TerrainPreset::mountains,
         "mountains",
         1,
         {{kBillingsleyTopDeg, {-7.6, -10.6, -17.5, -21.4, -21.6}}},
         -5.0,
         kPresetDefaultDistribution},
        // Rows 4 (low, <= 0.2 deg -> 0.1) and 3 (high, > 1 deg -> 1.5), forest, slopes > 2 deg.
        // [S12] Table 1: trees, -10 dB end of the range.
        {TerrainPreset::forest_high_relief,
         "forest_high_relief",
         2,
         {{0.1, {-19.5, -16.8, -22.6, -24.6, -25.0}}, {1.5, {-10.5, -16.1, -18.2, -23.6, -19.9}}},
         -10.0,
         kPresetDefaultDistribution},
        // Rows 7 (low, <= 0.3 deg -> 0.15), 6 (intermediate, 0.4-1 deg -> 0.7) and
        // 5 (high, > 1 deg -> 1.5), forest, slopes < 2 deg. [S12] Table 1: -10 dB.
        {TerrainPreset::forest_low_relief,
         "forest_low_relief",
         3,
         {{0.15, {-43.6, -44.1, -41.4, -38.9, -35.4}},
          {0.7, {-26.2, -29.2, -28.6, -32.1, -29.7}},
          {1.5, {-14.2, -15.7, -20.8, -29.3, -26.5}}},
         -10.0,
         kPresetDefaultDistribution},
        // Row 8, agricultural, slopes >= 2 deg. [S12] Table 1: crops, -15 dB end.
        {TerrainPreset::agricultural_high_relief,
         "agricultural_high_relief",
         1,
         {{kBillingsleyTopDeg, {-32.4, -27.3, -26.9, -34.8, -28.8}}},
         -15.0,
         kPresetDefaultDistribution},
        // Row 9, agricultural, 1 deg < slopes < 2 deg. [S12] Table 1: -15 dB.
        {TerrainPreset::agricultural_moderate_relief,
         "agricultural_moderate_relief",
         1,
         {{kBillingsleyTopDeg, {-27.5, -30.9, -28.1, -32.5, -28.4}}},
         -15.0,
         kPresetDefaultDistribution},
        // Row 10, agricultural, slopes < 1 deg. [S12] Table 1: -15 dB.
        {TerrainPreset::agricultural_low_relief,
         "agricultural_low_relief",
         1,
         {{kBillingsleyTopDeg, {-56.0, -41.1, -31.6, -30.9, -31.5}}},
         -15.0,
         kPresetDefaultDistribution},
        // Rows 12 (low, <= 0.3 deg -> 0.15) and 11 (high, >= 1 deg -> 1.5), desert,
        // marsh, grassland (few discretes). [S12] Table 1: -20 dB.
        {TerrainPreset::desert_marsh_grassland,
         "desert_marsh_grassland",
         2,
         {{0.15, {-66.8, -74.0, -68.6, -54.4, -42.0}}, {1.5, {-38.2, -39.4, -39.6, -37.9, -25.6}}},
         -20.0,
         kPresetDefaultDistribution},
    }};
  }  // namespace

  Status preset_table(TerrainPreset preset, const PresetTable*& table) noexcept {
    const int index = static_cast<int>(preset);
    if (index < 0 || index >= kTerrainPresetCount)
      return failure(StatusCode::invalid_argument, "terrain preset is out of range");
    table = &kPresets[index];
    return success();
  }

  Status parse_terrain_preset(std::string_view name, TerrainPreset& preset) noexcept {
    for (const PresetTable& table : kPresets) {
      if (name == table.name) {
        preset = table.preset;
        return success();
      }
    }
    return failure(StatusCode::invalid_argument,
                   "unknown terrain preset; use urban, mountains, forest_high_relief, "
                   "forest_low_relief, agricultural_high_relief, agricultural_moderate_relief, "
                   "agricultural_low_relief or desert_marsh_grassland");
  }

  Status terrain_preset_name(TerrainPreset preset, const char*& name) noexcept {
    const PresetTable* table = nullptr;
    const Status status = preset_table(preset, table);
    if (is_ok(status)) name = table->name;
    return status;
  }

  Status preset_billingsley_db(TerrainPreset preset,
                               Band band,
                               int angle_class,
                               double& db) noexcept {
    const PresetTable* table = nullptr;
    Status status = preset_table(preset, table);
    if (!is_ok(status)) return status;
    const BandInfo* info = nullptr;
    status = band_info(band, info);
    if (!is_ok(status)) return status;
    if (angle_class < 0 || angle_class >= table->class_count)
      return failure(StatusCode::invalid_argument,
                     "depression-angle class is out of range for the terrain preset");
    db = table->classes[angle_class].sigma0f4_db[static_cast<int>(band)];
    return success();
  }

  Status preset_gamma_x_db(TerrainPreset preset, double& db) noexcept {
    const PresetTable* table = nullptr;
    const Status status = preset_table(preset, table);
    if (is_ok(status)) db = table->gamma_10ghz_db;
    return status;
  }

  Status preset_gamma_db(TerrainPreset preset, Band band, double& db) noexcept {
    double gamma_10ghz_db = 0.0;
    Status status = preset_gamma_x_db(preset, gamma_10ghz_db);
    if (!is_ok(status)) return status;
    const BandInfo* info = nullptr;
    status = band_info(band, info);
    if (!is_ok(status)) return status;
    // Barton's frequency rule, gamma = gamma_0 + 5 log10(f / f_0) with f_0 = 10 GHz [Ba85].
    db = gamma_10ghz_db + 5.0 * std::log10(info->nominal_hz / 10.0e9);
    return success();
  }

  Status preset_default_distribution(TerrainPreset preset,
                                     DistributionDefault& distribution) noexcept {
    const PresetTable* table = nullptr;
    const Status status = preset_table(preset, table);
    if (is_ok(status)) distribution = table->default_distribution;
    return status;
  }

}  // namespace curf::land_clutter

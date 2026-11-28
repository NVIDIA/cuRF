// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Terrain presets: Billingsley low-angle clutter strength and constant-gamma values.
 *
 * Every value is cited at its definition in terrain_presets.cpp.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/simulation/land/bands.hpp>
#include <string_view>

namespace curf::land_clutter {

  /** Terrain presets, named after the Billingsley terrain classes they use. */
  enum class TerrainPreset : std::int32_t {
    urban,
    mountains,
    forest_high_relief,
    forest_low_relief,
    agricultural_high_relief,
    agricultural_moderate_relief,
    agricultural_low_relief,
    desert_marsh_grassland,
  };

  inline constexpr int kTerrainPresetCount = 8;

  /** At most three depression-angle classes per preset (forest, low relief). */
  inline constexpr int kMaxAngleClasses = 3;

  /** One depression-angle class: its anchor angle (degrees) and its clutter strength. */
  struct AngleClass {
    double anchor_deg;  // class midpoint
    double sigma0f4_db[kBandCount];
  };

  /** Amplitude-statistics families. */
  enum class DistributionFamily : std::int32_t { k, weibull, lognormal, rayleigh };

  /** A family and its shape parameter (K: texture shape nu). */
  struct DistributionDefault {
    DistributionFamily family;
    double shape;
  };

  /**
   * Every terrain preset defaults to K with nu = 1; a region may override it. This is a
   * chosen default, not a Billingsley a_w value (none could be verified).
   */
  inline constexpr DistributionDefault kPresetDefaultDistribution{DistributionFamily::k, 1.0};

  /** A preset's Billingsley classes (increasing angle), X-band gamma and default statistics. */
  struct PresetTable {
    TerrainPreset preset;
    const char* name;
    int class_count;
    AngleClass classes[kMaxAngleClasses];
    double gamma_10ghz_db;
    DistributionDefault default_distribution;
  };

  /** Top of the Billingsley data (degrees) and start of constant gamma (degrees). */
  inline constexpr double kBillingsleyTopDeg = 2.0;
  inline constexpr double kConstantGammaStartDeg = 5.0;

  // Every lookup below refuses a preset, band or angle class outside its range with
  // invalid_argument and leaves its output unchanged.

  /** The cited table of a preset. */
  Status preset_table(TerrainPreset preset, const PresetTable*& table) noexcept;

  /** Exact API name; anything else is invalid_argument. */
  Status parse_terrain_preset(std::string_view name, TerrainPreset& preset) noexcept;

  /** The API name of a preset. */
  Status terrain_preset_name(TerrainPreset preset, const char*& name) noexcept;

  /** Billingsley mean sigma0 F^4 (dB) for a preset, band and angle class (0 = lowest). */
  Status preset_billingsley_db(TerrainPreset preset,
                               Band band,
                               int angle_class,
                               double& db) noexcept;

  /** Constant gamma (dB) at 10 GHz for a preset. */
  Status preset_gamma_x_db(TerrainPreset preset, double& db) noexcept;

  /** Gamma (dB) at a band: gamma_10GHz + 5 log10(f_nominal / 10 GHz) [Ba85]. */
  Status preset_gamma_db(TerrainPreset preset, Band band, double& db) noexcept;

  /** Default amplitude statistics of a preset (K, nu = 1); a region may override. */
  Status preset_default_distribution(TerrainPreset preset,
                                     DistributionDefault& distribution) noexcept;

}  // namespace curf::land_clutter

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Sea-state inputs and their resolution into checked physical parameters.
 *
 * A sea state selects wind speed, Hs and Tp from the preset table; overrides
 * replace preset values. Every later module reads only SeaParameters.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>
#include <optional>
#include <vector>

namespace curf::ocean_surface {
  // One row of the SDK's sea-state preset table (sea_inputs.cpp).
  struct SeaStatePreset {
    double wind_speed_mps;
    double hs_m;
    double tp_s;
  };

  // sea_state 0..9; invalid_argument otherwise.
  Status sea_state_preset(int sea_state, SeaStatePreset& preset);

  // Each override replaces its preset or default value only when set.
  struct SeaOverrides {
    std::optional<double> hs_m;             // (0, 30]
    std::optional<double> tp_s;             // [1, 30]
    std::optional<double> gamma;            // [1, 10]; 1 gives Pierson-Moskowitz
    std::optional<double> spreading_s_max;  // [1, 100]
    std::optional<double> wind_speed_mps;   // [0, 60]; recorded, no effect on the geometry
  };

  struct SeaRegion {
    double center_m[2] = {0.0, 0.0};
    double extent_m[2] = {2000.0, 2000.0};  // each in (0, 100000]
    double spacing_m = 0.25;                // finest raster spacing, (0, 100]
  };

  // One tile of an explicit cascade; an empty list means an automatic cascade.
  struct CascadeTileSpec {
    double size_m;  // > 0
    int n;          // even, 16..4096
  };

  // Second order: the low-rank correction of the choppy surface over
  // every pair of free modes of every tile (second_order/low_rank.hpp).
  struct SecondOrderInputs {
    bool enabled = true;
    int rank = 8;  // 1..64: terms per kernel
  };

  struct SeaInputs {
    std::int64_t epoch_gps_ns = 0;
    std::uint64_t seed = 0;
    int sea_state = 3;                   // 0..9
    double direction_deg = 0.0;          // travel direction, counterclockwise from +x; finite
    double current_mps[2] = {0.0, 0.0};  // each finite, |U| <= 5
    double choppiness = 1.0;             // [0, 1]
    double mean_level_m = 0.0;           // finite
    SeaOverrides overrides;
    SeaRegion region;
    std::vector<CascadeTileSpec> cascade;  // empty = automatic
    SecondOrderInputs second_order;
  };

  // The inputs with the preset applied, overrides applied, and units converted.
  struct SeaParameters {
    std::int64_t epoch_gps_ns;
    std::uint64_t seed;
    int sea_state;
    double hs_m;
    double tp_s;
    double peak_angular_frequency_rad_s;  // 2 pi / tp_s
    double gamma;                         // preset 3.3
    double spreading_s_max;               // preset 10
    double wind_speed_mps;
    double direction_rad;  // direction_deg in radians, wrapped to (-pi, pi]
    double current_mps[2];
    double choppiness;
    double mean_level_m;
    SeaRegion region;
    std::vector<CascadeTileSpec> cascade;
    SecondOrderInputs second_order;
  };

  // invalid_argument, with a message naming the field, for any value out of range or
  // nonfinite; otherwise fills parameters. The messages are static strings.
  Status resolve_sea_parameters(const SeaInputs& inputs, SeaParameters& parameters);
}  // namespace curf::ocean_surface

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sea-state preset table and the range checks of the sea inputs.
 *
 * Every range check is written so a NaN fails it.
 */
#include "spectrum/sea_inputs.hpp"

#include <cmath>
#include <curf/core/constants.hpp>
#include <iterator>
#include <utility>

#include "spectrum/constants.hpp"

namespace curf::ocean_surface {
  namespace {
    // U10 (m/s), Hs (m), Tp (s) for sea states 0..9: the SDK's preset values,
    // representative of each sea state, not an empirical calibration.
    constexpr SeaStatePreset kSeaStatePresets[] = {{0.5, 0.02, 2.0},
                                                   {2.0, 0.10, 2.5},
                                                   {4.0, 0.35, 3.5},
                                                   {6.5, 0.85, 5.0},
                                                   {9.0, 1.75, 6.5},
                                                   {12.0, 3.0, 8.0},
                                                   {15.5, 5.0, 10.0},
                                                   {19.0, 7.5, 12.0},
                                                   {23.0, 11.5, 14.0},
                                                   {28.0, 16.0, 16.0}};
    constexpr int kSeaStateCount = static_cast<int>(std::size(kSeaStatePresets));

    // A preset yields JONSWAP with this peak enhancement and spreading s_max.
    constexpr double kPresetGamma = 3.3;
    constexpr double kPresetSpreadingSMax = 10.0;

    constexpr double kMaximumCurrent_mps = 5.0;
    constexpr double kMaximumExtent_m = 100000.0;
    constexpr double kMaximumSpacing_m = 100.0;
    constexpr int kMinimumTileSamples = 16;
    constexpr int kMaximumSecondOrderRank = 64;

    bool in_closed_range(double value, double minimum, double maximum) noexcept {
      return value >= minimum && value <= maximum;
    }

    // (0, maximum]
    bool in_positive_range(double value, double maximum) noexcept {
      return value > 0.0 && value <= maximum;
    }

    // The travel direction in radians, wrapped to (-pi, pi]. Wrapping in degrees first
    // keeps whole turns exact, since fmod is exact.
    double wrapped_direction_rad(double direction_deg) noexcept {
      double wrapped_deg = std::fmod(direction_deg, 360.0);
      if (wrapped_deg > 180.0) wrapped_deg -= 360.0;
      if (wrapped_deg <= -180.0) wrapped_deg += 360.0;

      const double direction_rad = wrapped_deg * (kPi / 180.0);
      // Rounding of the conversion must not leave the half-open interval.
      if (direction_rad > kPi || direction_rad <= -kPi) return kPi;
      return direction_rad;
    }

    Status check_overrides(const SeaOverrides& overrides) noexcept {
      if (overrides.hs_m && !in_positive_range(*overrides.hs_m, 30.0))
        return invalid("ocean surface overrides.hs_m must be in (0, 30] m");
      if (overrides.tp_s && !in_closed_range(*overrides.tp_s, 1.0, 30.0))
        return invalid("ocean surface overrides.tp_s must be in [1, 30] s");
      if (overrides.gamma && !in_closed_range(*overrides.gamma, 1.0, 10.0))
        return invalid("ocean surface overrides.gamma must be in [1, 10]");
      if (overrides.spreading_s_max && !in_closed_range(*overrides.spreading_s_max, 1.0, 100.0))
        return invalid("ocean surface overrides.spreading_s_max must be in [1, 100]");
      if (overrides.wind_speed_mps && !in_closed_range(*overrides.wind_speed_mps, 0.0, 60.0))
        return invalid("ocean surface overrides.wind_speed_mps must be in [0, 60] m/s");
      return success();
    }

    Status check_region(const SeaRegion& region) noexcept {
      if (!std::isfinite(region.center_m[0]) || !std::isfinite(region.center_m[1]))
        return invalid("ocean surface region.center_m must be finite");
      if (!in_positive_range(region.extent_m[0], kMaximumExtent_m) ||
          !in_positive_range(region.extent_m[1], kMaximumExtent_m))
        return invalid("ocean surface region.extent_m must be in (0, 100000] m in x and y");
      if (!in_positive_range(region.spacing_m, kMaximumSpacing_m))
        return invalid("ocean surface region.spacing_m must be in (0, 100] m");
      return success();
    }

    Status check_cascade(const std::vector<CascadeTileSpec>& cascade) noexcept {
      for (const CascadeTileSpec& tile : cascade) {
        if (!std::isfinite(tile.size_m) || tile.size_m <= 0.0)
          return invalid("ocean surface cascade size_m must be finite and > 0");
        if (tile.n < kMinimumTileSamples || tile.n > kMaxTileSize || tile.n % 2 != 0)
          return invalid("ocean surface cascade n must be even and in 16..4096");
      }
      return success();
    }

    Status check_second_order(const SecondOrderInputs& second_order) noexcept {
      if (second_order.rank < 1 || second_order.rank > kMaximumSecondOrderRank)
        return invalid("ocean surface second_order.rank must be in 1..64");
      return success();
    }

    Status check_inputs(const SeaInputs& inputs) noexcept {
      if (!std::isfinite(inputs.direction_deg))
        return invalid("ocean surface direction_deg must be finite");

      const double current_x_mps = inputs.current_mps[0];
      const double current_y_mps = inputs.current_mps[1];
      if (!std::isfinite(current_x_mps) || !std::isfinite(current_y_mps))
        return invalid("ocean surface current_mps must be finite");
      if (!(std::hypot(current_x_mps, current_y_mps) <= kMaximumCurrent_mps))
        return invalid("ocean surface current_mps must have a magnitude of at most 5 m/s");

      if (!in_closed_range(inputs.choppiness, 0.0, 1.0))
        return invalid("ocean surface choppiness must be in [0, 1]");
      if (!std::isfinite(inputs.mean_level_m))
        return invalid("ocean surface mean_level_m must be finite");

      Status status = check_overrides(inputs.overrides);
      if (!is_ok(status)) return status;
      status = check_region(inputs.region);
      if (!is_ok(status)) return status;
      status = check_cascade(inputs.cascade);
      if (!is_ok(status)) return status;
      return check_second_order(inputs.second_order);
    }
  }  // namespace

  Status sea_state_preset(int sea_state, SeaStatePreset& preset) {
    if (sea_state < 0 || sea_state >= kSeaStateCount)
      return invalid("ocean surface sea_state must be an integer in 0..9");
    preset = kSeaStatePresets[sea_state];
    return success();
  }

  Status resolve_sea_parameters(const SeaInputs& inputs, SeaParameters& parameters) {
    SeaStatePreset preset{};
    Status status = sea_state_preset(inputs.sea_state, preset);
    if (!is_ok(status)) return status;
    status = check_inputs(inputs);
    if (!is_ok(status)) return status;

    const SeaOverrides& overrides = inputs.overrides;
    SeaParameters resolved{};
    resolved.epoch_gps_ns = inputs.epoch_gps_ns;
    resolved.seed = inputs.seed;
    resolved.sea_state = inputs.sea_state;
    resolved.hs_m = overrides.hs_m.value_or(preset.hs_m);
    resolved.tp_s = overrides.tp_s.value_or(preset.tp_s);
    resolved.peak_angular_frequency_rad_s = 2.0 * kPi / resolved.tp_s;
    resolved.gamma = overrides.gamma.value_or(kPresetGamma);
    resolved.spreading_s_max = overrides.spreading_s_max.value_or(kPresetSpreadingSMax);
    resolved.wind_speed_mps = overrides.wind_speed_mps.value_or(preset.wind_speed_mps);
    resolved.direction_rad = wrapped_direction_rad(inputs.direction_deg);
    resolved.current_mps[0] = inputs.current_mps[0];
    resolved.current_mps[1] = inputs.current_mps[1];
    resolved.choppiness = inputs.choppiness;
    resolved.mean_level_m = inputs.mean_level_m;
    resolved.region = inputs.region;
    resolved.cascade = inputs.cascade;
    resolved.second_order = inputs.second_order;

    parameters = std::move(resolved);
    return success();
  }
}  // namespace curf::ocean_surface

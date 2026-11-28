// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Elevation statistics of curf.terrain.surface for each terrain style preset: the exact range,
// Gaussian spectral amplitudes, the spectral shape, the slope statistics and the style metrics,
// over 16 seeds of the 2 km scene at L = 1 m, against the recipe's closed forms and the host Monte
// Carlo reference (elevation_reference.hpp).

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "device_support.hpp"
#include "elevation_reference.hpp"
#include "host_numerics.hpp"
#include "layer_files.hpp"
#include "terrain_spectrum.hpp"

namespace {

  using namespace terrain_test;

  constexpr std::uint64_t kFirstElevationSeed = 101;
  constexpr int kElevationSeeds = 16;         // M (the reference's tol_m16 column)
  constexpr double kSpectralZ = 3.0;          // amplitudes and shape
  constexpr int kAllowedSeedExceedances = 1;  // per seed: at most 1 of 16 beyond 3 SE

  int style_check(std::size_t style_index) {
    const StylePreset& style = kStylePresets[style_index];
    CheckLog log(std::string("terrain.elevation.") + style.style);
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const Psd psd = rolloff_power_law(style.beta, style.rolloff_length_m);
    std::vector<double> c_values;
    std::vector<double> c_errors;
    std::vector<double> b_values;
    std::vector<double> b_errors;
    std::array<std::vector<double>, 4> slope_samples;
    std::vector<double> relief_samples;
    std::vector<double> gentle_samples;
    std::vector<double> quadrant_relief;
    std::vector<double> quadrant_gentle;
    for (int s = 0; s < kElevationSeeds; ++s) {
      const std::uint64_t seed = kFirstElevationSeed + static_cast<std::uint64_t>(s);
      const std::string label = " (seed " + std::to_string(seed) + ")";
      const std::filesystem::path directory =
          fresh_directory(std::string("elevation_") + style.style + "_" + std::to_string(seed));
      HostLayers layers;
      if (!generate_layers(log,
                           setup,
                           style_scene(style.scene_preset, style.style, seed),
                           directory,
                           layers)) {
        return log.finish();
      }
      const LayerGrid& grid = layers.grid();
      if (!log.is_true("grid " + std::to_string(kElevationGridN) + " x " +
                           std::to_string(kElevationGridN) + " at 1 m" + label,
                       grid.nx == kElevationGridN && grid.ny == kElevationGridN &&
                           grid.spacing == kElevationGridSpacing_m)) {
        return log.finish();
      }
      const std::vector<float>& stored = layers.layer("elevation");
      std::vector<double> height(stored.begin(), stored.end());
      std::filesystem::remove_all(directory);  // 136 MB per seed; the values are now in memory
      const HeightGrid height_grid{grid.nx, grid.ny, grid.spacing};

      // Range: max - min = R, an identity up to FP32 storage.
      const auto [low, high] = std::minmax_element(height.begin(), height.end());
      const double largest = std::max(std::abs(*low), std::abs(*high));
      log.near_abs("elevation range" + label,
                   *high - *low,
                   style.range_m,
                   1e-6 * style.range_m + 4.0 * float_ulp(largest));

      // Amplitudes and spectral shape on the independent modes, with the FP32 noise guard.
      const Periodogram modes = periodogram(height_grid, height, psd, true);
      const AmplitudeStatistic amplitude = amplitude_statistic(modes);
      const ShapeStatistic shape = shape_statistic(modes);
      c_values.push_back(amplitude.c);
      c_errors.push_back(amplitude.standard_error);
      b_values.push_back(shape.slope);
      b_errors.push_back(shape.standard_error);
      log.note("amplitudes and shape" + label + ": c " + format(amplitude.c) + " (SE " +
               format(amplitude.standard_error) + ", " + std::to_string(amplitude.modes) +
               " modes, " + std::to_string(modes.excluded_noise) + " below the FP32 guard), b " +
               format(shape.slope) + " (SE " + format(shape.standard_error) + ", " +
               std::to_string(shape.bins) + " bins)");

      // Slope statistics and style metrics.
      const std::array<double, 4> slopes = slope_values(slope_statistics(height_grid, height));
      for (std::size_t k = 0; k < slopes.size(); ++k) {
        slope_samples[k].push_back(slopes[k]);
      }
      const StyleMetrics metrics = style_metrics(height_grid, height);
      relief_samples.push_back(metrics.relief_m);
      gentle_samples.push_back(metrics.gentle_fraction);
      quadrant_relief.insert(quadrant_relief.end(),
                             metrics.quadrant_relief_m.begin(),
                             metrics.quadrant_relief_m.end());
      quadrant_gentle.insert(quadrant_gentle.end(),
                             metrics.quadrant_gentle.begin(),
                             metrics.quadrant_gentle.end());
    }

    // Amplitudes: c = 1 (exponential periodogram): per seed 3 SE (at most one of 16 beyond), seed
    // mean 3 SE / sqrt(M).
    const double root_m = std::sqrt(static_cast<double>(kElevationSeeds));
    std::int64_t c_beyond = 0;
    std::int64_t b_beyond = 0;
    for (int s = 0; s < kElevationSeeds; ++s) {
      c_beyond += std::abs(c_values[s] - 1.0) <= kSpectralZ * c_errors[s] ? 0 : 1;
      b_beyond += std::abs(b_values[s]) <= kSpectralZ * b_errors[s] ? 0 : 1;
    }
    log.at_most("seeds with |c - 1| > 3 SE",
                static_cast<double>(c_beyond),
                kAllowedSeedExceedances);
    log.near_abs("seed-mean c", mean_of(c_values), 1.0, kSpectralZ * mean_of(c_errors) / root_m);
    // Spectral shape: b = 0, the same rule.
    log.at_most("seeds with |b| > 3 SE_b", static_cast<double>(b_beyond), kAllowedSeedExceedances);
    log.near_abs("seed-mean b", mean_of(b_values), 0.0, kSpectralZ * mean_of(b_errors) / root_m);

    // Slope statistics and style metrics against the host Monte Carlo reference
    // (tol_m16 = 3 s_MC (1/16 + 1/128)^(1/2)).
    const auto& reference = kElevationReference[style_index];
    for (std::size_t k = 0; k < 4; ++k) {
      log.near_abs(std::string("mean ") + reference[k].statistic,
                   mean_of(slope_samples[k]),
                   reference[k].mean,
                   reference[k].tol_m16);
    }
    log.near_abs("mean relief_1km_m",
                 mean_of(relief_samples),
                 reference[4].mean,
                 reference[4].tol_m16);
    if (reference[5].s_mc == 0.0) {
      // The flat preset's gentle share is an identity: every seed exactly 1.
      std::int64_t not_one = 0;
      for (const double gentle : gentle_samples) {
        not_one += gentle == reference[5].mean ? 0 : 1;
      }
      log.equal("seeds whose gentle_fraction_30m is not exactly 1 (identity)", not_one, 0);
    } else {
      log.near_abs("mean gentle_fraction_30m",
                   mean_of(gentle_samples),
                   reference[5].mean,
                   reference[5].tol_m16);
    }
    // R7 class of the medians of the pooled quadrant values (reported, not a gate).
    const double median_relief = quantile_of(quadrant_relief, 0.5);
    const double median_gentle = quantile_of(quadrant_gentle, 0.5);
    log.note("median quadrant relief " + format(median_relief) + " m, gentle share " +
             format(median_gentle) + ": class " + morap_class(median_gentle, median_relief) +
             " (allowed: " + style.allowed_classes + "; reported)");
    return log.finish();
  }

  int flat() { return style_check(0); }
  int rolling() { return style_check(1); }
  int hilly() { return style_check(2); }

}  // namespace

int main(int argc, char** argv) {
  static const std::array<NamedCheck, 3> checks{{
      {"flat", flat},
      {"rolling", rolling},
      {"hilly", hilly},
  }};
  return dispatch(argc, argv, checks, true);
}

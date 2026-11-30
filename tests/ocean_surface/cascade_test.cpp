// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the cascade plan: every cascade rule
// (docs/explanation/simulation/physics/ocean-surface.md, "Cascade") on the automatic plans for 2,
// 10 and 20 km scenes, the band and captured variances against independent quadrature and bin sums,
// and the rejection of explicit plans that break a rule. The first argument names the check; ctest
// registers each as ocean_surface.cascade.<check>.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"
#include "test_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using support::CheckLog;
  using support::format;
  using support::kPi;
  using support::kTwoPi;
  using support::QuadratureResult;

  constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();

  // Tolerances.
  constexpr double kBandEdgeRelativeTolerance = 1e-12;
  constexpr double kRuleRoundingAllowance = 1e-12;
  constexpr double kIntegerRatioDistance = 1e-3;
  constexpr double kBandIntegralRelativeTolerance = 1e-6;
  constexpr double kCapturedSumRelativeTolerance = 1e-10;
  constexpr double kCapturedFractionTolerance = 0.02;
  // A bin this close (relative) to a band edge may land on either side with either rounding.
  constexpr double kEdgeTieMargin = 1e-13;
  constexpr int kMaximumTiles = 4;
  // Band edges sit at most at this fraction of a tile's Nyquist, pi N / L.
  constexpr double kEdgeNyquistFraction = 0.6;
  // Automatic rule: the finest tile may use N up to 4096; the coarsest uses 2048,
  // or 4096 when 2048 cannot reach k_min at the 0.6 edge; every other tile at most 2048.
  constexpr int kAutomaticMaximumN = 2048;
  constexpr int kAutomaticFinestMaximumN = 4096;
  constexpr int kAutomaticCoarsestMaximumN = 4096;
  // Relative band around the coarsest-N threshold where either N is accepted.
  constexpr double kCoarsestThresholdMargin = 1e-3;
  // Relative slack on "largest finest tile" (L = 0.6 N spacing at N = 4096).
  constexpr double kFinestSizeRelativeTolerance = 1e-6;
  constexpr double kFrequencyIntegralRelativeTolerance = 1e-9;
  constexpr double kDirectionDeg = 30.0;

  struct Scene {
    double extent_x_m;
    double extent_y_m;
    double spacing_m;
  };

  std::string describe(const Scene& scene) {
    return format(scene.extent_x_m / 1000.0) + " x " + format(scene.extent_y_m / 1000.0) +
           " km @ " + format(scene.spacing_m) + " m";
  }

  std::string describe(const std::vector<os::CascadeTileSpec>& tiles) {
    std::string text = "[";
    for (const os::CascadeTileSpec& tile : tiles) {
      text += (text.size() > 1 ? ", " : "") + format(tile.size_m) + " m/" + std::to_string(tile.n);
    }
    return text + "]";
  }

  os::SeaInputs make_inputs(int sea_state,
                            const Scene& scene,
                            const std::vector<os::CascadeTileSpec>& tiles) {
    os::SeaInputs inputs;
    inputs.sea_state = sea_state;
    inputs.direction_deg = kDirectionDeg;
    inputs.region.extent_m[0] = scene.extent_x_m;
    inputs.region.extent_m[1] = scene.extent_y_m;
    inputs.region.spacing_m = scene.spacing_m;
    inputs.cascade = tiles;
    return inputs;
  }

  struct BinSums {
    support::CompensatedSum m0_definite_m2;
    support::CompensatedSum m0_tied_m2;
    support::CompensatedSum slope_definite;
    support::CompensatedSum slope_tied;
    std::int64_t band_bins = 0;
    std::int64_t tied_bins = 0;
  };

  // Phi dk^2 and k^2 Phi dk^2 over the tile's bins with k_lo <= |k| < k_hi; the Nyquist row
  // and column (index -N/2) are zero.
  void add_tile_bins(const os::SeaParameters& parameters, const os::TileBand& tile, BinSums& sums) {
    const double bin_rad_m = kTwoPi / tile.size_m;
    const double bin_area = bin_rad_m * bin_rad_m;
    const int half = tile.n / 2;
    for (int i = -half + 1; i < half; ++i) {
      for (int j = -half + 1; j < half; ++j) {
        const double k_rad_m = bin_rad_m * std::sqrt(static_cast<double>(i * i + j * j));
        const bool inside = k_rad_m >= tile.k_lo_rad_m && k_rad_m < tile.k_hi_rad_m;
        const bool tied = std::abs(k_rad_m - tile.k_lo_rad_m) <= kEdgeTieMargin * tile.k_lo_rad_m ||
                          std::abs(k_rad_m - tile.k_hi_rad_m) <= kEdgeTieMargin * tile.k_hi_rad_m;
        if (!inside && !tied) {
          continue;
        }
        const double weight_m2 =
            os::wavenumber_density(parameters, i * bin_rad_m, j * bin_rad_m) * bin_area;
        const double slope = k_rad_m * k_rad_m * weight_m2;
        if (tied) {
          sums.m0_tied_m2.add(weight_m2);
          sums.slope_tied.add(slope);
          ++sums.tied_bins;
        } else {
          sums.m0_definite_m2.add(weight_m2);
          sums.slope_definite.add(slope);
          ++sums.band_bins;
        }
      }
    }
  }

  void check_captured(CheckLog& log,
                      const std::string& what,
                      double measured,
                      double definite,
                      double tied,
                      std::int64_t tied_bins) {
    if (tied_bins == 0) {
      log.near_rel(what + " vs independent bin sum",
                   measured,
                   definite,
                   kCapturedSumRelativeTolerance);
      return;
    }
    log.note(what + ": " + std::to_string(tied_bins) +
             " bins lie within 1e-13 of a band edge and may count on either side");
    log.within(what + " vs independent bin sum (edge bins on either side)",
               measured,
               definite * (1.0 - kCapturedSumRelativeTolerance),
               (definite + tied) * (1.0 + kCapturedSumRelativeTolerance));
  }

  // Every cascade rule on a plan, then its variances. expected_tile_count 0 skips
  // the tile-count check.
  void check_plan(CheckLog& log,
                  const std::string& label,
                  const os::SeaParameters& parameters,
                  const os::CascadePlan& plan,
                  bool automatic,
                  std::int64_t expected_tile_count) {
    os::BandLimits limits{};
    if (!log.status_ok(label + " band_limits", os::band_limits(parameters, limits))) {
      return;
    }
    const std::vector<os::TileBand>& tiles = plan.tiles;
    const std::int64_t tile_count = static_cast<std::int64_t>(tiles.size());
    log.is_true(label + " tile count in 1..4",
                tile_count >= 1 && tile_count <= kMaximumTiles,
                std::to_string(tile_count));
    if (expected_tile_count > 0) {
      log.equal(label + " tile count (fewest feasible)", tile_count, expected_tile_count);
    }
    if (tile_count == 0) {
      return;
    }

    bool structure_ok = tile_count <= kMaximumTiles;
    for (std::int64_t index = 0; index < tile_count; ++index) {
      const os::TileBand& tile = tiles[index];
      const std::string tile_label = label + " tile " + std::to_string(index) + " (L " +
                                     format(tile.size_m, 9) + " m, N " + std::to_string(tile.n) +
                                     ", band [" + format(tile.k_lo_rad_m, 9) + ", " +
                                     format(tile.k_hi_rad_m, 9) + ") rad/m)";
      structure_ok = log.is_true(tile_label + " N even, 16..4096",
                                 tile.n % 2 == 0 && tile.n >= 16 && tile.n <= 4096) &&
                     structure_ok;
      if (automatic) {
        const bool finest = index + 1 == tile_count;
        const bool coarsest = index == 0;
        const int maximum_n = finest     ? kAutomaticFinestMaximumN
                              : coarsest ? kAutomaticCoarsestMaximumN
                                         : kAutomaticMaximumN;
        const std::string role = finest     ? " N (automatic, finest)"
                                 : coarsest ? " N (automatic, coarsest)"
                                            : " N (automatic, middle)";
        structure_ok = log.at_most(tile_label + role, tile.n, maximum_n) && structure_ok;
      }
      structure_ok = log.is_true(tile_label + " L finite and > 0",
                                 std::isfinite(tile.size_m) && tile.size_m > 0.0) &&
                     structure_ok;
      structure_ok = log.is_true(tile_label + " k_lo < k_hi, both finite",
                                 std::isfinite(tile.k_lo_rad_m) && std::isfinite(tile.k_hi_rad_m) &&
                                     tile.k_lo_rad_m < tile.k_hi_rad_m) &&
                     structure_ok;
      if (!structure_ok) {
        continue;
      }

      const double nyquist_ceiling_rad_m = kEdgeNyquistFraction * kPi * tile.n / tile.size_m;
      log.at_most(tile_label + " k_hi / (0.6 pi N / L)",
                  tile.k_hi_rad_m / nyquist_ceiling_rad_m,
                  1.0 + kRuleRoundingAllowance);
      if (index > 0) {
        const double sampling_floor_rad_m = 8.0 * kTwoPi / tile.size_m;
        log.at_least(tile_label + " k_lo / (8 * 2 pi / L)",
                     tile.k_lo_rad_m / sampling_floor_rad_m,
                     1.0 - kRuleRoundingAllowance);
      }
      if (index + 1 < tile_count) {
        const os::TileBand& next = tiles[index + 1];
        log.same(tile_label + " k_hi == next tile k_lo (contiguous, disjoint)",
                 tile.k_hi_rad_m,
                 next.k_lo_rad_m);
        // Each interior edge is as high as its coarser tile allows.
        const double highest_edge_rad_m = std::min(nyquist_ceiling_rad_m, limits.k_max_rad_m);
        log.near_rel(tile_label + " interior edge k_hi = min(0.6 pi N / L, k_max)",
                     tile.k_hi_rad_m,
                     highest_edge_rad_m,
                     kRuleRoundingAllowance);
        log.is_true(tile_label + " size decreases to the next tile",
                    tile.size_m > next.size_m,
                    format(tile.size_m, 12) + " m > " + format(next.size_m, 12) + " m");
        const double ratio =
            std::max(tile.size_m, next.size_m) / std::min(tile.size_m, next.size_m);
        const double integer_distance = std::abs(ratio - std::round(ratio));
        log.is_true(tile_label + " size ratio to next not within 1e-3 of an integer",
                    integer_distance > kIntegerRatioDistance,
                    "ratio " + format(ratio, 12) + ", distance " + format(integer_distance, 6));
      }
    }

    const os::TileBand& coarse = tiles.front();
    log.near_rel(label + " first band starts at k_min",
                 coarse.k_lo_rad_m,
                 limits.k_min_rad_m,
                 kBandEdgeRelativeTolerance);
    log.near_rel(label + " last band ends at k_max",
                 tiles.back().k_hi_rad_m,
                 limits.k_max_rad_m,
                 kBandEdgeRelativeTolerance);
    const double largest_extent_m =
        std::max(parameters.region.extent_m[0], parameters.region.extent_m[1]);
    log.at_least(label + " L0 / max(extent x, y)", coarse.size_m / largest_extent_m, 1.0);
    log.at_least(label + " L0 / (4 * 2 pi / k_min)",
                 coarse.size_m / (4.0 * kTwoPi / limits.k_min_rad_m),
                 1.0 - kRuleRoundingAllowance);
    if (automatic) {
      // The edge rule caps the finest tile at L = 0.6 N spacing, and in every automatic case
      // here a valid plan reaches that cap at N = 4096.
      const double largest_finest_size_m =
          kEdgeNyquistFraction * kAutomaticFinestMaximumN * parameters.region.spacing_m;
      log.at_least(label + " finest L / (0.6 * 4096 * spacing) (largest finest tile)",
                   tiles.back().size_m / largest_finest_size_m,
                   1.0 - kFinestSizeRelativeTolerance);
      // The coarsest N is 2048 when a 2048 tile of the smallest allowed size,
      // max(extent, 4 * 2 pi / k_min), still has its edge 0.6 pi 2048 / L0 above k_min;
      // otherwise 4096. Near the threshold either is accepted.
      if (tile_count >= 2) {
        const double smallest_coarse_m =
            std::max(largest_extent_m, 4.0 * kTwoPi / limits.k_min_rad_m);
        const double edge_over_k_min = kEdgeNyquistFraction * kPi * kAutomaticMaximumN /
                                       smallest_coarse_m / limits.k_min_rad_m;
        log.note(label + " 0.6 pi 2048 / L0_min over k_min: " + format(edge_over_k_min, 9));
        if (edge_over_k_min > 1.0 + kCoarsestThresholdMargin) {
          log.equal(label + " coarsest N (2048 reaches k_min)", coarse.n, kAutomaticMaximumN);
        } else if (edge_over_k_min < 1.0 - kCoarsestThresholdMargin) {
          log.equal(label + " coarsest N (2048 cannot reach k_min)",
                    coarse.n,
                    kAutomaticCoarsestMaximumN);
        } else {
          log.is_true(label + " coarsest N 2048 or 4096 (at the threshold)",
                      coarse.n == kAutomaticMaximumN || coarse.n == kAutomaticCoarsestMaximumN,
                      std::to_string(coarse.n));
        }
      }
    }
    if (!structure_ok) {
      return;
    }

    const double mean_direction_rad = support::degrees_to_radians(kDirectionDeg);
    const auto density = [&parameters](double kx_rad_m, double ky_rad_m) {
      return os::wavenumber_density(parameters, kx_rad_m, ky_rad_m);
    };
    support::PolarIntegrator integrator(density, parameters.tp_s, mean_direction_rad);
    const double k_lower_rad_m = coarse.k_lo_rad_m;
    const double k_upper_rad_m = tiles.back().k_hi_rad_m;
    const QuadratureResult band_m0 =
        integrator.annulus_integral(k_lower_rad_m, k_upper_rad_m, 0, 1e-9);
    const QuadratureResult band_slope =
        integrator.annulus_integral(k_lower_rad_m, k_upper_rad_m, 2, 1e-9);
    log.is_true(label + " band quadrature converged",
                band_m0.converged && band_slope.converged &&
                    integrator.unconverged_angular_integrals() == 0);
    log.near_rel(label + " band_m0_m2 vs independent integral of Phi over [k_min, k_max]",
                 plan.band_m0_m2,
                 band_m0.value,
                 kBandIntegralRelativeTolerance);

    BinSums sums;
    for (std::int64_t index = 0; index < tile_count; ++index) {
      const std::int64_t bins_before = sums.band_bins + sums.tied_bins;
      add_tile_bins(parameters, tiles[index], sums);
      log.at_least(label + " tile " + std::to_string(index) + " bins in its band (nonempty)",
                   static_cast<double>(sums.band_bins + sums.tied_bins - bins_before),
                   1.0);
    }
    log.note(label + " bins in bands: " + std::to_string(sums.band_bins));
    check_captured(log,
                   label + " captured_m0_m2",
                   plan.captured_m0_m2,
                   sums.m0_definite_m2.value(),
                   sums.m0_tied_m2.value(),
                   sums.tied_bins);
    check_captured(log,
                   label + " captured_slope_variance",
                   plan.captured_slope_variance,
                   sums.slope_definite.value(),
                   sums.slope_tied.value(),
                   sums.tied_bins);
    log.near_rel(label + " captured_m0_m2 vs band integral",
                 plan.captured_m0_m2,
                 band_m0.value,
                 kCapturedFractionTolerance);
    log.near_rel(label + " captured_slope_variance vs band integral of k^2 Phi",
                 plan.captured_slope_variance,
                 band_slope.value,
                 kCapturedFractionTolerance);
    log.note(label + " captured Hs " + format(4.0 * std::sqrt(plan.captured_m0_m2), 9) +
             " m of Hs " + format(parameters.hs_m) + " m; k_min " + format(limits.k_min_rad_m, 9) +
             ", k_max " + format(limits.k_max_rad_m, 9) + " rad/m");
  }

  // frequency_spectrum_integral against this test's quadrature of frequency_spectrum, over
  // intervals given as multiples of the peak frequency; (0, inf) against Hs^2/16.
  void check_frequency_spectrum_integral(CheckLog& log,
                                         const std::string& label,
                                         const os::SeaParameters& parameters) {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    const double peak_rad_s = support::peak_angular_frequency_rad_s(parameters.tp_s);
    log.near_rel(label + " frequency_spectrum_integral(0, inf) = Hs^2/16",
                 os::frequency_spectrum_integral(parameters, 0.0, kInfinity),
                 parameters.hs_m * parameters.hs_m / 16.0,
                 kFrequencyIntegralRelativeTolerance);

    const auto spectrum = [&parameters](double omega_rad_s) {
      return os::frequency_spectrum(parameters, omega_rad_s);
    };
    const std::vector<std::pair<double, double>> intervals =
        {{0.01, 1000.0}, {0.9, 1.1}, {0.5, 2.0}, {0.6, 1.0}, {1.0, 1.3}, {2.0, 10.0}};
    for (const auto& [low_ratio, high_ratio] : intervals) {
      const double omega_low_rad_s = low_ratio * peak_rad_s;
      const double omega_high_rad_s = high_ratio * peak_rad_s;
      const QuadratureResult expected = support::frequency_integral(spectrum,
                                                                    parameters.tp_s,
                                                                    omega_low_rad_s,
                                                                    omega_high_rad_s,
                                                                    1e-13);
      log.near_rel(label + " frequency_spectrum_integral(" + format(low_ratio) + " wp, " +
                       format(high_ratio) + " wp) vs independent quadrature",
                   os::frequency_spectrum_integral(parameters, omega_low_rad_s, omega_high_rad_s),
                   expected.value,
                   kFrequencyIntegralRelativeTolerance);
    }
  }

  // ---- Automatic plans ----

  int automatic_plan(int sea_state) {
    CheckLog log("ocean_surface.cascade.auto_sea_state_" + std::to_string(sea_state));
    const std::vector<Scene> scenes = {{2000.0, 2000.0, 0.25},
                                       {10000.0, 10000.0, 0.5},
                                       {20000.0, 20000.0, 1.0},
                                       {2000.0, 2000.0, 0.5}};
    for (const Scene& scene : scenes) {
      const std::string label = "sea state " + std::to_string(sea_state) + ", " + describe(scene);
      const bool first_scene = &scene == &scenes.front();
      os::SeaParameters parameters{};
      const curf::Status resolved =
          os::resolve_sea_parameters(make_inputs(sea_state, scene, {}), parameters);
      if (!log.status_ok(label + " resolve", resolved)) {
        continue;
      }
      if (first_scene) {
        const std::string sea_label = "sea state " + std::to_string(sea_state);
        check_frequency_spectrum_integral(log, sea_label, parameters);
      }
      os::CascadePlan plan{};
      if (!log.status_ok(label + " plan_cascade (automatic)", os::plan_cascade(parameters, plan))) {
        continue;
      }
      // A single tile is the finest, so L0 <= 0.6 * 4096 * spacing < extent; two tiles reach
      // the largest finest tile in every scene here.
      check_plan(log, label, parameters, plan, true, 2);
    }
    return log.finish();
  }

  // ---- Explicit plans ----

  // Sea state 3 (k_p = 0.161 rad/m, k_min in [0.0395, 0.0501] rad/m) unless stated.
  constexpr Scene kScene2km{2000.0, 2000.0, 0.25};

  void expect_accepted(CheckLog& log,
                       const std::string& name,
                       const Scene& scene,
                       const std::vector<os::CascadeTileSpec>& tiles,
                       int sea_state = 3) {
    const std::string label = name + " " + describe(tiles) + ", " + describe(scene) +
                              ", sea state " + std::to_string(sea_state);
    os::SeaParameters parameters{};
    const curf::Status resolved =
        os::resolve_sea_parameters(make_inputs(sea_state, scene, tiles), parameters);
    if (!log.status_ok(label + " resolve", resolved)) {
      return;
    }
    os::CascadePlan plan{};
    if (!log.status_ok(label + " plan_cascade accepted", os::plan_cascade(parameters, plan))) {
      return;
    }
    const std::int64_t tile_count = static_cast<std::int64_t>(plan.tiles.size());
    if (log.equal(label + " tile count", tile_count, static_cast<std::int64_t>(tiles.size()))) {
      for (std::size_t index = 0; index < tiles.size(); ++index) {
        log.same(label + " tile " + std::to_string(index) + " size kept",
                 plan.tiles[index].size_m,
                 tiles[index].size_m);
        log.equal(label + " tile " + std::to_string(index) + " N kept",
                  plan.tiles[index].n,
                  tiles[index].n);
      }
    }
    check_plan(log, label, parameters, plan, false, 0);
  }

  // Either resolve_sea_parameters or plan_cascade must return invalid_argument.
  void expect_rejected(CheckLog& log,
                       const std::string& name,
                       const Scene& scene,
                       const std::vector<os::CascadeTileSpec>& tiles,
                       int sea_state = 3) {
    const std::string label = name + " " + describe(tiles) + ", " + describe(scene) +
                              ", sea state " + std::to_string(sea_state);
    os::SeaParameters parameters{};
    const curf::Status resolved =
        os::resolve_sea_parameters(make_inputs(sea_state, scene, tiles), parameters);
    if (resolved.code == curf::StatusCode::invalid_argument) {
      log.status_code(label + " rejected by resolve_sea_parameters",
                      resolved,
                      curf::StatusCode::invalid_argument);
      return;
    }
    if (!log.status_ok(label + " resolve", resolved)) {
      return;
    }
    os::CascadePlan plan{};
    log.status_code(label + " rejected by plan_cascade",
                    os::plan_cascade(parameters, plan),
                    curf::StatusCode::invalid_argument);
  }

  // Per tile: floor 8 dk = 16 pi / L, ceiling 0.6 pi N / L; each interior edge is
  // min(ceiling, k_max) of the coarser tile.
  int explicit_valid() {
    CheckLog log("ocean_surface.cascade.explicit_valid");
    // Edge 1.930 >= floor 0.636; finest ceiling 24.43 >= k_max 12.57; ratio 25.32.
    expect_accepted(log, "two tiles", kScene2km, {{2000.0, 2048}, {79.0, 1024}});
    // Ceiling 3.860 >= k_max 3.142.
    expect_accepted(log, "one tile reaching k_max", {2000.0, 2000.0, 1.0}, {{2000.0, 4096}});
    return log.finish();
  }

  int explicit_rejects_aliasing() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_aliasing");
    // Edge 0.965 >= floor 0.335, but the finest ceiling 6.43 rad/m < k_max = 12.57 rad/m.
    expect_rejected(log, "aliasing", kScene2km, {{2000.0, 1024}, {150.0, 512}});
    // One tile: ceiling 1.93 rad/m < k_max = 12.57 rad/m.
    expect_rejected(log, "aliasing, one tile", kScene2km, {{2000.0, 2048}});
    return log.finish();
  }

  int explicit_rejects_overlap() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_overlap");
    // The middle tile's whole range [0.168, 0.402] rad/m lies inside the coarse band
    // [k_min, 0.965) fixed by the coarse edge, so it can own nothing of its own.
    expect_rejected(log, "overlap", kScene2km, {{2000.0, 1024}, {300.0, 64}, {41.3, 512}});
    return log.finish();
  }

  int explicit_rejects_gap() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_gap");
    // Coarse edge 0.241 rad/m; the finer tile's 8 dk = 1.226 rad/m.
    expect_rejected(log, "gap", kScene2km, {{2000.0, 256}, {41.0, 512}});
    return log.finish();
  }

  int explicit_rejects_undersampled() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_undersampled");
    // N = 16: 8 dk = 0.517 rad/m exceeds its own ceiling 0.310 rad/m (any N <= 26 does).
    expect_rejected(log, "undersampled", kScene2km, {{2000.0, 1024}, {97.3, 16}, {41.3, 512}});
    return log.finish();
  }

  int explicit_rejects_integer_ratio() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_integer_ratio");
    // Edge 0.965 >= floor 0.201; finest ceiling 7.72 >= k_max 6.28.
    const Scene scene{2000.0, 2000.0, 0.5};
    expect_rejected(log, "ratio 8", scene, {{2000.0, 1024}, {250.0, 1024}});
    expect_rejected(log,
                    "ratio 7.99936 (within 1e-3 of 8)",
                    scene,
                    {{2000.0, 1024}, {250.02, 1024}});
    expect_accepted(log, "ratio 7.99840 (1.6e-3 from 8)", scene, {{2000.0, 1024}, {250.05, 1024}});
    return log.finish();
  }

  int explicit_rejects_small_coarse_tile() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_small_coarse_tile");
    // Edges 1.609 and 1.544 >= floor 0.636; then edges 4.83 and 2.76 >= floor 1.217.
    const Scene wide_scene{2000.0, 2500.0, 0.25};
    expect_rejected(log, "L0 below the y extent", wide_scene, {{2400.0, 2048}, {79.0, 1024}});
    expect_accepted(log, "L0 equal to the y extent", wide_scene, {{2500.0, 2048}, {79.0, 1024}});
    // 4 * 2 pi / k_min is in [502, 637] m for sea state 3.
    const Scene small_scene{100.0, 100.0, 0.25};
    expect_rejected(log, "L0 below 4 longest waves", small_scene, {{400.0, 1024}, {41.3, 512}});
    expect_accepted(log, "L0 above 4 longest waves", small_scene, {{700.0, 1024}, {41.3, 512}});
    return log.finish();
  }

  int explicit_rejects_five_tiles() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_five_tiles");
    // Edges 0.965, 2.757, 8.392 against floors 0.072, 0.219, 0.824; last ceiling 31.6.
    const std::vector<os::CascadeTileSpec> four_tiles = {{2000.0, 1024},
                                                         {700.0, 1024},
                                                         {230.0, 1024},
                                                         {61.0, 1024}};
    expect_accepted(log, "four tiles", kScene2km, four_tiles);
    // Edges 0.965, 2.145, 4.826, 11.354 against floors 0.056, 0.126, 0.296, 0.838; last
    // ceiling 32.2; ratios 2.222, 2.25, 2.353, 2.833. Only "at most 4 tiles" breaks.
    const std::vector<os::CascadeTileSpec> five_tiles = {{2000.0, 1024},
                                                         {900.0, 1024},
                                                         {400.0, 1024},
                                                         {170.0, 1024},
                                                         {60.0, 1024}};
    expect_rejected(log, "five tiles", kScene2km, five_tiles);
    return log.finish();
  }

  int explicit_rejects_increasing_sizes() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_increasing_sizes");
    // Sea state 1 (4 * 2 pi / k_min <= 160 m). Edge 6.43 rad/m; the second tile's floor 0.126
    // and ceiling 19.3 rad/m fit, and the ratio 1.333 is not an integer: only the order fails.
    const Scene small_scene{100.0, 100.0, 0.25};
    expect_rejected(log, "increasing sizes", small_scene, {{300.0, 1024}, {400.0, 4096}}, 1);
    return log.finish();
  }

  int explicit_rejects_high_edge() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_high_edge");
    // The coarse edge min(0.6 pi 4096 / 2000, k_max) = 3.860 rad/m lies above the middle
    // tile's own ceiling 0.6 pi 512 / 520 = 1.856 rad/m. Lower edges would work (for example
    // 1.0 and 1.5 rad/m, above floors 0.097 and 1.217), so only the fixed high edge fails.
    expect_rejected(log, "high edge", kScene2km, {{2000.0, 4096}, {520.0, 512}, {41.3, 512}});
    return log.finish();
  }

  int explicit_rejects_empty_band() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_empty_band");
    // Sea state 1, k_max = 12.5664 rad/m, coarse edge 0.6 pi 3316 / 500 = 12.5010 rad/m.
    // At L = 4.025 m (dk 1.56104, floor 12.4883) the bin rings at radius 8 (12.4883) and
    // sqrt(65) (12.5855) both miss [12.5010, 12.5664): no bin. At L = 4.04 m (dk 1.55524,
    // floor 12.4420) the ring sqrt(65) sits at 12.5388 inside the band: 8 bins.
    const Scene small_scene{100.0, 100.0, 0.25};
    expect_rejected(log,
                    "finest band between bin rings",
                    small_scene,
                    {{500.0, 3316}, {4.025, 32}},
                    1);
    expect_accepted(log,
                    "finest band holding the sqrt(65) ring",
                    small_scene,
                    {{500.0, 3316}, {4.04, 32}},
                    1);
    return log.finish();
  }

  // Tiles with an invalid N or size handed straight to plan_cascade, past resolve.
  int explicit_rejects_bad_tile() {
    CheckLog log("ocean_surface.cascade.explicit_rejects_bad_tile");
    os::SeaParameters valid{};
    const curf::Status resolved =
        os::resolve_sea_parameters(make_inputs(3, kScene2km, {{2000.0, 2048}, {79.0, 1024}}),
                                   valid);
    if (!log.status_ok("valid two-tile plan resolve", resolved)) {
      return log.finish();
    }
    struct BadTile {
      std::string label;
      std::size_t tile;
      double size_m;
      int n;
    };
    const std::vector<BadTile> cases = {{"tile 1 N 1023 (odd)", 1, 79.0, 1023},
                                        {"tile 1 N 14", 1, 79.0, 14},
                                        {"tile 1 N 4098", 1, 79.0, 4098},
                                        {"tile 1 N 0", 1, 79.0, 0},
                                        {"tile 1 N -1024", 1, 79.0, -1024},
                                        {"tile 0 size 0", 0, 0.0, 2048},
                                        {"tile 0 size -2000", 0, -2000.0, 2048},
                                        {"tile 0 size NaN", 0, kNaN, 2048}};
    for (const BadTile& entry : cases) {
      os::SeaParameters parameters = valid;
      parameters.cascade[entry.tile] = {entry.size_m, entry.n};
      os::CascadePlan plan{};
      log.status_code(entry.label + " rejected by plan_cascade",
                      os::plan_cascade(parameters, plan),
                      curf::StatusCode::invalid_argument);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"auto_sea_state_0", [] { return automatic_plan(0); }},
      {"auto_sea_state_1", [] { return automatic_plan(1); }},
      {"auto_sea_state_3", [] { return automatic_plan(3); }},
      {"auto_sea_state_5", [] { return automatic_plan(5); }},
      {"auto_sea_state_7", [] { return automatic_plan(7); }},
      {"auto_sea_state_9", [] { return automatic_plan(9); }},
      {"explicit_valid", explicit_valid},
      {"explicit_rejects_aliasing", explicit_rejects_aliasing},
      {"explicit_rejects_overlap", explicit_rejects_overlap},
      {"explicit_rejects_gap", explicit_rejects_gap},
      {"explicit_rejects_undersampled", explicit_rejects_undersampled},
      {"explicit_rejects_integer_ratio", explicit_rejects_integer_ratio},
      {"explicit_rejects_small_coarse_tile", explicit_rejects_small_coarse_tile},
      {"explicit_rejects_five_tiles", explicit_rejects_five_tiles},
      {"explicit_rejects_bad_tile", explicit_rejects_bad_tile},
      {"explicit_rejects_increasing_sizes", explicit_rejects_increasing_sizes},
      {"explicit_rejects_high_edge", explicit_rejects_high_edge},
      {"explicit_rejects_empty_band", explicit_rejects_empty_band},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_cascade_test <check>\n";
    return 2;
  }
  return found->second();
}

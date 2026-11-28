// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Cascade tile sizing, band edges, the plan checks and the captured variance.
 *
 * Band edges of a list of tiles: each interior edge is as high as its coarser tile allows,
 * min(0.6 Nyquist_(i-1), k_max). That keeps the spectral peak, and most of the elevation
 * variance, in the coarse tile that does not repeat inside the scene, and it is the most
 * permissive edge for the finer tile's 8 dk inner-edge rule.
 */
#include "cascade/cascade_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <curf/core/constants.hpp>
#include <iterator>
#include <utility>

#include "spectrum/constants.hpp"
#include "spectrum/spectrum.hpp"

namespace curf::ocean_surface {
  namespace {

    constexpr std::size_t kMaxTiles = 4;
    constexpr int kMinPoints = 16;

    // A finer tile's band starts at least this many of its wavenumber steps from k = 0,
    // so even its longest waves are sampled finely in |k| and direction.
    constexpr double kInnerEdgeSteps = 8.0;
    // A band ends at or below this fraction of its tile's Nyquist wavenumber.
    constexpr double kOuterEdgeNyquistFraction = 0.6;
    // The coarsest tile holds at least this many of the longest waves, 2 pi / k_min.
    constexpr double kCoarseTileWavelengths = 4.0;
    // Consecutive tile sizes closer than this to an integer ratio line up their periods.
    constexpr double kIntegerRatioTolerance = 1.0e-3;

    // Automatic plans use power-of-two N: up to 4096 for the finest tile, up to 2048 for
    // the others, except a coarsest tile that needs 4096 to reach k_min.
    constexpr int kLargestAutomaticPoints = 2048;
    constexpr int kAutomaticPointCounts[] =
        {kLargestAutomaticPoints, 1024, 512, 256, 128, 64, 32, 16};
    constexpr std::size_t kAutomaticPointCountChoices = std::size(kAutomaticPointCounts);
    constexpr int kAutomaticFinestPointCounts[] = {4096, 2048, 1024, 512, 256, 128, 64, 32, 16};
    constexpr std::size_t kAutomaticFinestPointCountChoices =
        std::size(kAutomaticFinestPointCounts);
    // An automatic middle tile is (1 + stretch) times the size whose 8 dk inner edge meets
    // the coarser tile's 0.6 Nyquist edge; the stretch range leaves both limits a margin
    // and room to choose an incommensurate size ratio.
    constexpr double kMinimumStretch = 0.01;
    constexpr double kMaximumStretch = 0.06;
    constexpr int kStretchSamples = 61;
    // The finest automatic tile keeps k_max this far below its 0.6 Nyquist edge.
    constexpr double kFinestEdgeMargin = 1.0e-12;
    // An automatic size ratio within this of an integer is moved to this above it, by
    // shrinking the finer tile.
    constexpr double kRatioNudge = 2.0e-3;
    // Ratios are scored by their distance from fractions with denominators up to this.
    constexpr int kRatioScoreDenominators = 4;
    // Finest sizes this close (relative) count as equal when ranking automatic plans.
    constexpr double kFinestSizeTieTolerance = 1.0e-9;

    double wavenumber_step_rad_m(double size_m) { return 2.0 * curf::kPi / size_m; }

    double inner_edge_limit_rad_m(double size_m) {
      return kInnerEdgeSteps * wavenumber_step_rad_m(size_m);
    }

    double outer_edge_limit_rad_m(double size_m, int n) {
      return kOuterEdgeNyquistFraction * (curf::kPi * n / size_m);
    }

    double coarsest_size_limit_m(const BandLimits& limits) {
      return kCoarseTileWavelengths * (2.0 * curf::kPi / limits.k_min_rad_m);
    }

    double distance_to_integer(double value) { return std::abs(value - std::nearbyint(value)); }

    // Band edges by the rule of the file header: edges[i] and edges[i + 1] bound tile i.
    std::vector<double> band_edges(const std::vector<CascadeTileSpec>& tiles,
                                   const BandLimits& limits) {
      const std::size_t tile_count = tiles.size();
      std::vector<double> edges(tile_count + 1);
      edges[0] = limits.k_min_rad_m;
      edges[tile_count] = limits.k_max_rad_m;
      for (std::size_t tile = 1; tile < tile_count; ++tile)
        edges[tile] = std::fmin(outer_edge_limit_rad_m(tiles[tile - 1].size_m, tiles[tile - 1].n),
                                limits.k_max_rad_m);
      return edges;
    }

    // True when some bin (i, j), i and j in [-N/2 + 1, N/2 - 1], has k_lo <= |k| < k_hi
    // with |k| = hypot(i dk, j dk), the membership test of the captured sums and the
    // realization. |k| is symmetric in the signs of i and j, so only i, j >= 0 are tried:
    // per row, the few j around the inner edge.
    bool band_has_bin(const TileBand& band) {
      const double step_rad_m = wavenumber_step_rad_m(band.size_m);
      const int index_limit = band.n / 2 - 1;
      for (int i = 0; i <= index_limit; ++i) {
        const double kx_rad_m = i * step_rad_m;
        if (kx_rad_m >= band.k_hi_rad_m) break;
        const double inner_ky_squared =
            std::fmax(0.0, band.k_lo_rad_m * band.k_lo_rad_m - kx_rad_m * kx_rad_m);
        const int first_j = static_cast<int>(std::floor(std::sqrt(inner_ky_squared) / step_rad_m));
        for (int j = std::max(0, first_j - 1); j <= std::min(index_limit, first_j + 2); ++j) {
          const double k_rad_m = std::hypot(kx_rad_m, j * step_rad_m);
          if (k_rad_m >= band.k_lo_rad_m && k_rad_m < band.k_hi_rad_m) return true;
        }
      }
      return false;
    }

    // Every plan rule, in the order a reader would fix them. Fills bands on success.
    Status check_tiles(const std::vector<CascadeTileSpec>& tiles,
                       const SeaParameters& parameters,
                       const BandLimits& limits,
                       std::vector<TileBand>& bands) {
      if (tiles.empty() || tiles.size() > kMaxTiles)
        return invalid("cascade: a plan has 1 to 4 tiles");
      for (const CascadeTileSpec& tile : tiles) {
        if (!std::isfinite(tile.size_m) || !(tile.size_m > 0.0))
          return invalid("cascade: every tile size_m must be finite and > 0");
        if (tile.n < kMinPoints || tile.n > kMaxTileSize || tile.n % 2 != 0)
          return invalid("cascade: every tile n must be even and in [16, 4096]");
      }
      for (std::size_t tile = 1; tile < tiles.size(); ++tile) {
        if (!(tiles[tile].size_m < tiles[tile - 1].size_m))
          return invalid("cascade: tile sizes must decrease, coarsest first");
        const double size_ratio = tiles[tile - 1].size_m / tiles[tile].size_m;
        if (distance_to_integer(size_ratio) <= kIntegerRatioTolerance)
          return invalid(
              "cascade: consecutive tile sizes must not have a ratio within 1e-3 of an integer");
      }

      const double coarsest_size_m = tiles.front().size_m;
      const double extent_m =
          std::fmax(parameters.region.extent_m[0], parameters.region.extent_m[1]);
      if (!(coarsest_size_m >= extent_m))
        return invalid("cascade: the coarsest tile must be at least the region extent");
      if (!(coarsest_size_m >= coarsest_size_limit_m(limits)))
        return invalid(
            "cascade: the coarsest tile must hold at least 4 of the longest waves (4 * 2 pi / "
            "k_min)");

      const std::vector<double> edges = band_edges(tiles, limits);
      std::vector<TileBand> checked;
      checked.reserve(tiles.size());
      for (std::size_t tile = 0; tile < tiles.size(); ++tile) {
        const TileBand band{tiles[tile].size_m, tiles[tile].n, edges[tile], edges[tile + 1]};
        if (!(band.k_hi_rad_m <= outer_edge_limit_rad_m(band.size_m, band.n)))
          return invalid(
              "cascade: a band ends above 0.6 of its tile's Nyquist wavenumber (aliasing); the "
              "tile is undersampled for its band");
        if (tile > 0 && !(band.k_lo_rad_m >= inner_edge_limit_rad_m(band.size_m)))
          return invalid(
              "cascade: a finer tile's band starts below 8 of its wavenumber steps; the tile "
              "is too small for its band");
        if (!band_has_bin(band))
          return invalid(
              "cascade: every band must hold at least one bin of its tile's grid (an empty "
              "band)");
        checked.push_back(band);
      }
      bands = std::move(checked);
      return success();
    }

    // Neumaier compensated sum: the plans add millions of positive terms.
    struct CompensatedSum {
      double sum = 0.0;
      double compensation = 0.0;

      void add(double value) {
        const double total = sum + value;
        if (std::abs(sum) >= std::abs(value))
          compensation += (sum - total) + value;
        else
          compensation += (value - total) + sum;
        sum = total;
      }

      [[nodiscard]] double value() const { return sum + compensation; }
    };

    // Adds Phi dk^2 and k^2 Phi dk^2 over the tile's bins in its band.
    void add_captured_variance(const SeaParameters& parameters,
                               const TileBand& band,
                               CompensatedSum& m0_sum,
                               CompensatedSum& slope_sum) {
      const double step_rad_m = wavenumber_step_rad_m(band.size_m);
      const double bin_area_rad2_m2 = step_rad_m * step_rad_m;
      const int half_n = band.n / 2;
      // Bins beyond k_hi on either axis are outside the band; k_hi <= 0.3 N dk, so the
      // Nyquist rows -N/2 are always skipped.
      const int index_limit =
          std::min(half_n - 1, static_cast<int>(std::ceil(band.k_hi_rad_m / step_rad_m)));
      for (int i = -index_limit; i <= index_limit; ++i) {
        const double kx_rad_m = i * step_rad_m;
        for (int j = -index_limit; j <= index_limit; ++j) {
          const double ky_rad_m = j * step_rad_m;
          const double k_rad_m = std::hypot(kx_rad_m, ky_rad_m);
          if (!(k_rad_m >= band.k_lo_rad_m && k_rad_m < band.k_hi_rad_m)) continue;
          const double variance_m2 =
              wavenumber_density(parameters, kx_rad_m, ky_rad_m) * bin_area_rad2_m2;
          m0_sum.add(variance_m2);
          slope_sum.add(k_rad_m * k_rad_m * variance_m2);
        }
      }
    }

    // Distance of a size ratio from the fractions p/q, q <= 4, weighted by q: larger means
    // the two tiles' periods line up only after more repeats.
    double ratio_score(double size_ratio) {
      double score = 0.5;
      for (int denominator = 1; denominator <= kRatioScoreDenominators; ++denominator)
        score = std::fmin(score, distance_to_integer(denominator * size_ratio));
      return score;
    }

    // The largest size up to maximum_size_m whose ratio to coarser_size_m is clear of the
    // integers: a ratio within kRatioNudge of an integer m becomes m + kRatioNudge.
    double largest_clear_size_m(double coarser_size_m, double maximum_size_m) {
      const double size_ratio = coarser_size_m / maximum_size_m;
      if (distance_to_integer(size_ratio) > kRatioNudge) return maximum_size_m;
      return coarser_size_m / (std::nearbyint(size_ratio) + kRatioNudge);
    }

    // Sizes of an automatic plan with the given N per tile. A single tile is as large as
    // its 0.6 Nyquist edge allows at k_max. Otherwise the coarsest tile is coarsest_size_m;
    // each middle tile takes the stretch that best separates its size ratio from simple
    // fractions; the finest tile is as large as k_max allows, below its coarser neighbor
    // and nudged off integer ratios. False when no size fits.
    bool automatic_sizes(const std::vector<int>& point_counts,
                         double coarsest_size_m,
                         const BandLimits& limits,
                         std::vector<CascadeTileSpec>& tiles) {
      const std::size_t tile_count = point_counts.size();
      const double finest_size_limit_m = kOuterEdgeNyquistFraction * curf::kPi *
                                         point_counts[tile_count - 1] /
                                         (limits.k_max_rad_m * (1.0 + kFinestEdgeMargin));
      if (tile_count == 1) {
        if (!(finest_size_limit_m >= coarsest_size_m)) return false;
        tiles.assign(1, CascadeTileSpec{finest_size_limit_m, point_counts[0]});
        return true;
      }

      tiles.assign(1, CascadeTileSpec{coarsest_size_m, point_counts[0]});
      for (std::size_t tile = 1; tile < tile_count; ++tile) {
        const CascadeTileSpec& coarser = tiles.back();
        // The size whose 8 dk equals the coarser tile's 0.6 Nyquist: 16 L / (0.6 N).
        const double meeting_size_m =
            kInnerEdgeSteps * 2.0 * coarser.size_m / (kOuterEdgeNyquistFraction * coarser.n);
        const double minimum_size_m = meeting_size_m * (1.0 + kMinimumStretch);

        if (tile + 1 == tile_count) {
          const double maximum_size_m =
              std::fmin(finest_size_limit_m, coarser.size_m / (1.0 + kMinimumStretch));
          const double size_m = largest_clear_size_m(coarser.size_m, maximum_size_m);
          if (!(size_m >= minimum_size_m)) return false;
          tiles.push_back(CascadeTileSpec{size_m, point_counts[tile]});
          break;
        }

        double best_size_m = minimum_size_m;
        double best_score = -1.0;
        for (int sample = 0; sample < kStretchSamples; ++sample) {
          const double stretch = kMinimumStretch + (kMaximumStretch - kMinimumStretch) * sample /
                                                       (kStretchSamples - 1);
          const double size_m = meeting_size_m * (1.0 + stretch);
          const double score = ratio_score(coarser.size_m / size_m);
          if (score > best_score) {
            best_score = score;
            best_size_m = size_m;
          }
        }
        tiles.push_back(CascadeTileSpec{best_size_m, point_counts[tile]});
      }
      return true;
    }

    // A ranked automatic candidate.
    struct AutomaticPlan {
      std::vector<TileBand> bands;
      double total_points = 0.0;  // sum of N^2
    };

    // The finest tile holds nearly all the slope variance, so its period sets how visible
    // the repetition is: prefer the largest finest tile; then the fewest tiles; then the
    // largest coarsest N, which keeps the most of the sea in the tile that does not repeat
    // inside the scene; then the fewest total points.
    bool preferred(const AutomaticPlan& candidate, const AutomaticPlan& incumbent) {
      if (incumbent.bands.empty()) return true;
      const double candidate_finest_m = candidate.bands.back().size_m;
      const double incumbent_finest_m = incumbent.bands.back().size_m;
      if (candidate_finest_m > incumbent_finest_m * (1.0 + kFinestSizeTieTolerance)) return true;
      if (candidate_finest_m < incumbent_finest_m * (1.0 - kFinestSizeTieTolerance)) return false;
      if (candidate.bands.size() != incumbent.bands.size())
        return candidate.bands.size() < incumbent.bands.size();
      if (candidate.bands.front().n != incumbent.bands.front().n)
        return candidate.bands.front().n > incumbent.bands.front().n;
      return candidate.total_points < incumbent.total_points;
    }

    // Every combination of power-of-two N for 1 to 4 tiles, ranked by preferred().
    Status automatic_tiles(const SeaParameters& parameters,
                           const BandLimits& limits,
                           std::vector<TileBand>& bands) {
      // Whole meters keep the coarsest size clear of its 4-wavelength bound.
      const double coarsest_size_m =
          std::fmax(std::fmax(parameters.region.extent_m[0], parameters.region.extent_m[1]),
                    std::ceil(coarsest_size_limit_m(limits)));

      // A coarsest tile at N = 2048 whose 0.6 Nyquist edge does not pass k_min (a large
      // scene with a short-wave sea) uses N = 4096 instead.
      const int largest_coarsest_points =
          outer_edge_limit_rad_m(coarsest_size_m, kLargestAutomaticPoints) > limits.k_min_rad_m
              ? kLargestAutomaticPoints
              : kMaxTileSize;

      AutomaticPlan best;
      AutomaticPlan candidate;
      std::vector<int> point_counts;
      std::vector<CascadeTileSpec> tiles;
      for (std::size_t tile_count = 1; tile_count <= kMaxTiles; ++tile_count) {
        // The finest tile's N is the last, fastest-varying digit.
        std::size_t combinations = kAutomaticFinestPointCountChoices;
        for (std::size_t tile = 1; tile < tile_count; ++tile)
          combinations *= kAutomaticPointCountChoices;

        for (std::size_t combination = 0; combination < combinations; ++combination) {
          point_counts.assign(tile_count, 0);
          point_counts[tile_count - 1] =
              kAutomaticFinestPointCounts[combination % kAutomaticFinestPointCountChoices];
          std::size_t digits = combination / kAutomaticFinestPointCountChoices;
          for (std::size_t tile = tile_count - 1; tile-- > 0;) {
            point_counts[tile] = kAutomaticPointCounts[digits % kAutomaticPointCountChoices];
            digits /= kAutomaticPointCountChoices;
          }
          if (tile_count > 1 && point_counts[0] == kLargestAutomaticPoints)
            point_counts[0] = largest_coarsest_points;
          if (!automatic_sizes(point_counts, coarsest_size_m, limits, tiles)) continue;
          if (!is_ok(check_tiles(tiles, parameters, limits, candidate.bands))) continue;
          candidate.total_points = 0.0;
          for (const int n : point_counts) candidate.total_points += static_cast<double>(n) * n;
          if (preferred(candidate, best)) best = candidate;
        }
      }
      if (best.bands.empty())
        return invalid(
            "cascade: no automatic plan of at most 4 tiles (n <= 4096 for the finest, and for "
            "the coarsest when 2048 cannot reach k_min; <= 2048 otherwise) meets every rule; "
            "give a coarser spacing_m, a smaller region or an explicit cascade");
      bands = std::move(best.bands);
      return success();
    }

  }  // namespace

  Status plan_cascade(const SeaParameters& parameters, CascadePlan& plan) {
    plan = CascadePlan{};

    BandLimits limits{};
    if (const Status status = band_limits(parameters, limits); !is_ok(status)) return status;

    std::vector<TileBand> bands;
    const Status status = parameters.cascade.empty()
                              ? automatic_tiles(parameters, limits, bands)
                              : check_tiles(parameters.cascade, parameters, limits, bands);
    if (!is_ok(status)) return status;

    CompensatedSum m0_sum;
    CompensatedSum slope_sum;
    for (const TileBand& band : bands) add_captured_variance(parameters, band, m0_sum, slope_sum);

    // The band's variance equals the integral of S between the matching frequencies.
    plan.band_m0_m2 =
        frequency_spectrum_integral(parameters,
                                    std::sqrt(curf::kStandardGravity * limits.k_min_rad_m),
                                    std::sqrt(curf::kStandardGravity * limits.k_max_rad_m));
    plan.captured_m0_m2 = m0_sum.value();
    plan.captured_slope_variance = slope_sum.value();
    plan.tiles = std::move(bands);
    return success();
  }

}  // namespace curf::ocean_surface

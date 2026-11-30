// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of the first-order choppy surface over the cascade
// (docs/explanation/simulation/physics/ocean-surface.md, "Choppy surface"): the linear limit, every
// output against an FP64 prefiltered-spline interpolation and Newton inversion of the tile fields,
// the inversion residual and its convergence, the interpolation error against the exact modal sum
// and the spline transfer model, fold-over, the first-order choppy moments (Jacobian-weighted label
// moments and the mean level drop), points against grids, and windowed against one-shot evaluation.
// The first argument names the check; ctest registers each as ocean_surface.surface.<check>.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "evolution_support.hpp"
#include "sampling/sea_surface.hpp"
#include "spectrum/sea_inputs.hpp"
#include "spectrum/spectrum.hpp"
#include "surface_support.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using support::CheckLog;
  using support::CudaStream;
  using support::field_bit;
  using support::format;
  using support::HostOutputs;
  using support::index_of;
  using support::kAllSurfaceFields;
  using support::kAllTileFields;
  using support::kSurfaceFieldTotal;
  using support::Position;
  using support::ReferenceSolution;
  using support::ReferenceSurface;
  using support::Spectrum;
  using support::SurfaceCase;
  using support::SurfaceField;
  using support::SurfaceOutputs;
  using support::SurfaceValues;
  using support::TileField;

  // Tolerances.
  constexpr double kReferenceTolerance = 3e-5;       // of the field scale (slopes, normals: x J^2)
  constexpr double kMinimumReferenceJacobian = 0.5;  // slopes and normals compared where J >= 0.5
  constexpr double kResidualLimit_m = 1e-3;          // largest inversion residual, c <= 1
  constexpr double kResidualAgreement_m = 2e-6;      // plus kResidualAgreementRelative * max |c D|
  constexpr double kResidualAgreementRelative = 1e-5;
  constexpr double kUnitNormalTolerance = 1e-6;
  constexpr double kZScoreBound = 5.0;
  constexpr double kFloatFloorRelative = 2e-5;  // FP32 floor of an RMS error, of the field RMS
  constexpr double kGaussianBound = 6.0;   // largest interpolation error, in standard deviations
  constexpr double kMeanTolerance = 2e-3;  // of sigma
  constexpr double kVarianceTolerance = 3e-3;     // of sigma^2
  constexpr double kThirdMomentTolerance = 5e-3;  // of sigma^3
  constexpr double kExceedanceTolerance = 2e-3;   // absolute fraction
  constexpr double kJacobianMeanTolerance = 1e-5;

  constexpr int kResidualCurveLength = 8;  // residual printed after 0..8 Newton steps
  constexpr int kRandomPointCount = 512;
  constexpr int kInterpolationPointCount = 6000;
  constexpr int kInterpolationNodes = 12;  // Gauss-Legendre nodes per cell axis
  constexpr int kLargeTileNodes = 8;       // the same for 4096^2 tiles (runtime)
  constexpr int kExactPointCount = 6;
  constexpr int kFoldSampleCount = 4000000;

  const int kIterations = os::SeaSurface::kInversionIterations;

  // Not aligned to either tile grid of two_tile_case (spacings 2.148 m and 0.380 m).
  const curf::GridSpec kTwoTileGrid{{-40.3, 913.1}, {0.37, 0.41}, 160, 128};

  // ---- Setup ----

  // A surface, its plan's h0 and the reference tiles (B-spline coefficients) at one time. Not
  // movable (SeaSurface).
  struct SurfaceSetup {
    os::SeaParameters parameters{};
    os::SeaSurface surface;
    std::vector<Spectrum> h0_per_tile;
    std::vector<support::HostTile> tiles;
  };

  bool prepare(CheckLog& log,
               const SurfaceCase& sea,
               double t_s,
               std::uint32_t tile_mask,
               cudaStream_t stream,
               SurfaceSetup& setup) {
    if (!support::resolve_surface_parameters(log, sea, setup.parameters) ||
        !support::create_surface(log, setup.surface, setup.parameters, stream) ||
        !support::realize_plan(log, setup.parameters, setup.surface.plan(), setup.h0_per_tile)) {
      return false;
    }
    return tile_mask == 0 || support::download_tiles(log,
                                                     setup.parameters,
                                                     setup.surface.plan(),
                                                     setup.h0_per_tile,
                                                     t_s,
                                                     tile_mask,
                                                     true,
                                                     stream,
                                                     setup.tiles);
  }

  // Uniform points in [low, high)^2 from a fixed SplitMix64 sequence.
  std::vector<Position> random_positions(std::uint64_t seed,
                                         int count,
                                         double low_m,
                                         double high_m) {
    support::SplitMix64 numbers(seed);
    std::vector<Position> positions;
    positions.reserve(count);
    for (int point = 0; point < count; ++point) {
      const double x = low_m + 0.5 * (numbers.symmetric() + 1.0) * (high_m - low_m);
      const double y = low_m + 0.5 * (numbers.symmetric() + 1.0) * (high_m - low_m);
      positions.push_back({x, y});
    }
    return positions;
  }

  // A scene with an automatic plan.
  SurfaceCase scene_case(int sea_state, double extent_m, double spacing_m, double choppiness) {
    SurfaceCase sea;
    sea.sea_state = sea_state;
    sea.direction_deg = 30.0;
    sea.current_x_mps = 0.3;
    sea.current_y_mps = 0.0;
    sea.seed = 3;
    sea.choppiness = choppiness;
    sea.mean_level_m = 0.0;
    sea.extent_m = extent_m;
    sea.spacing_m = spacing_m;
    return sea;
  }

  std::string choppiness_label(double choppiness) { return "choppiness " + format(choppiness); }

  // ---- Every output against the reference, on a grid window and at random points ----

  void check_against_reference(CheckLog& log,
                               SurfaceSetup& setup,
                               double t_s,
                               const std::string& label,
                               cudaStream_t stream) {
    const double choppiness = setup.parameters.choppiness;
    const ReferenceSurface reference(setup.tiles, kAllTileFields, setup.parameters);
    for (const bool grid_pass : {true, false}) {
      const std::vector<Position> positions =
          grid_pass ? support::grid_positions(kTwoTileGrid)
                    : random_positions(77, kRandomPointCount, -3000.0, 3000.0);
      const std::string name = label + (grid_pass ? ", grid" : ", random points over 6 km");
      SurfaceOutputs outputs;
      HostOutputs host;
      os::SurfaceStatistics statistics{};
      if (!outputs.allocate(log, positions.size(), kAllSurfaceFields)) {
        return;
      }
      const bool evaluated =
          grid_pass ? support::evaluate_surface_grid(log,
                                                     setup.surface,
                                                     kTwoTileGrid,
                                                     t_s,
                                                     outputs,
                                                     statistics,
                                                     stream,
                                                     host)
                    : support::evaluate_surface_points(log,
                                                       setup.surface,
                                                       positions,
                                                       std::vector<double>(positions.size(), t_s),
                                                       outputs,
                                                       statistics,
                                                       stream,
                                                       host);
      if (!evaluated) {
        continue;
      }

      std::vector<ReferenceSolution> solutions;
      solutions.reserve(positions.size());
      double largest_residual_m = 0.0;
      double largest_displacement_m = 0.0;
      support::CompensatedSum label_shift;
      for (const Position& position : positions) {
        const ReferenceSolution solution = reference.solve(position[0], position[1], kIterations);
        largest_residual_m = std::max(largest_residual_m, solution.residual_m);
        largest_displacement_m =
            std::max(largest_displacement_m,
                     std::hypot(solution.surface[index_of(SurfaceField::displacement_x)],
                                solution.surface[index_of(SurfaceField::displacement_y)]));
        const double at_query =
            reference.label_values(position[0],
                                   position[1],
                                   field_bit(TileField::elevation))[index_of(TileField::elevation)];
        const double shift = solution.label[index_of(TileField::elevation)] - at_query;
        label_shift.add(shift * shift);
        solutions.push_back(solution);
      }
      const SurfaceValues scales = support::field_scales(solutions, setup.parameters);
      support::compare_with_reference(log,
                                      name,
                                      host,
                                      kAllSurfaceFields,
                                      solutions,
                                      scales,
                                      choppiness,
                                      kReferenceTolerance,
                                      kMinimumReferenceJacobian);
      support::check_statistics(log, name, statistics, positions.size(), host, kAllSurfaceFields);
      support::check_unit_normals(log, name, host, kUnitNormalTolerance);
      if (choppiness == 0.0) {
        log.same(name + ": max_inversion_residual_m with choppiness 0",
                 statistics.max_inversion_residual_m,
                 0.0);
        log.equal(name + ": folded_count with choppiness 0",
                  static_cast<std::int64_t>(statistics.folded_count),
                  0);
      } else {
        log.near_abs(name + ": max_inversion_residual_m vs the reference after " +
                         std::to_string(kIterations) + " steps",
                     statistics.max_inversion_residual_m,
                     largest_residual_m,
                     kResidualAgreement_m + kResidualAgreementRelative * largest_displacement_m);
        // What the check can see: eta at a* differs from eta at the query point by about
        // slope * |c D|, far above the tolerance.
        log.note(name + ": RMS of eta(a*) - eta(x) = " +
                 format(std::sqrt(label_shift.value() / positions.size())) +
                 " m (elevation tolerance " +
                 format(kReferenceTolerance * scales[index_of(SurfaceField::elevation)]) + " m)");
      }
    }
  }

  // ---- The linear limit ----

  int linear_limit() {
    CheckLog log("ocean_surface.surface.linear_limit");
    CudaStream stream;
    SurfaceSetup setup;
    const double t_s = support::kTwoTileTime_s;
    if (!stream.create(log) ||
        !prepare(log, support::two_tile_case(0.0), t_s, kAllTileFields, stream.get(), setup)) {
      return log.finish();
    }
    os::CascadePlan planned;
    if (support::quiet_status_ok(log,
                                 "plan_cascade",
                                 os::plan_cascade(setup.parameters, planned))) {
      log.is_true(
          "SeaSurface::plan() equals plan_cascade (" + support::describe_plan(planned) + ")",
          support::same_plan(setup.surface.plan(), planned));
    }
    check_against_reference(log, setup, t_s, choppiness_label(0.0), stream.get());
    return log.finish();
  }

  // One tile, sea state 1: k_min >= 0.158 rad/m, so 4 * 2 pi / k_min <= 159 m <= L = 256 m; the
  // ceiling 0.6 pi 512 / 256 = 3.77 rad/m is above k_max = pi / 0.9 = 3.49. Its spacing L / N =
  // 0.5 m and the query grid are exact in binary, so every query point is a tile node.
  SurfaceCase one_tile_case() {
    SurfaceCase sea;
    sea.sea_state = 1;
    sea.direction_deg = -60.0;
    sea.seed = 5;
    sea.choppiness = 0.0;
    sea.mean_level_m = 0.0;
    sea.extent_m = 256.0;
    sea.spacing_m = 0.9;
    sea.cascade = {{256.0, 512}};
    return sea;
  }

  // With choppiness 0 the label is the query point. The prefiltered spline is exact at the
  // nodes (G(0) = 1), so the elevation there is the linear field's node sample: the test's own
  // TileEvaluator with the unfiltered h0. They differ only by FP32 rounding of the two
  // transforms and the 3 x 3 spline sum.
  int node_values() {
    CheckLog log("ocean_surface.surface.node_values");
    CudaStream stream;
    SurfaceSetup setup;
    const double t_s = 12.5;
    std::vector<support::HostTile> samples;
    if (!stream.create(log) || !prepare(log, one_tile_case(), t_s, 0, stream.get(), setup) ||
        !support::download_tiles(log,
                                 setup.parameters,
                                 setup.surface.plan(),
                                 setup.h0_per_tile,
                                 t_s,
                                 field_bit(TileField::elevation),
                                 false,
                                 stream.get(),
                                 samples)) {
      return log.finish();
    }
    const support::HostTile& tile = samples.front();
    const double sample_rms =
        support::root_mean_square_of(tile.fields[index_of(TileField::elevation)]);
    const double node_spacing_m = tile.size_m / tile.n;
    const curf::GridSpec grid{{-64.0, 32.5}, {0.5, 1.0}, 300, 200};
    const std::vector<Position> positions = support::grid_positions(grid);
    std::vector<float> expected;
    expected.reserve(positions.size());
    for (const Position& position : positions) {
      const auto ix = static_cast<std::int64_t>(std::llround(position[0] / node_spacing_m));
      const auto jy = static_cast<std::int64_t>(std::llround(position[1] / node_spacing_m));
      const std::int64_t wrapped_x = ((ix % tile.n) + tile.n) % tile.n;
      const std::int64_t wrapped_y = ((jy % tile.n) + tile.n) % tile.n;
      expected.push_back(tile.fields[index_of(TileField::elevation)]
                                    [static_cast<std::size_t>(wrapped_y) * tile.n + wrapped_x]);
    }

    const std::uint32_t mask = support::surface_bit(SurfaceField::elevation) |
                               support::surface_bit(SurfaceField::displacement_x) |
                               support::surface_bit(SurfaceField::jacobian);
    for (const bool grid_pass : {true, false}) {
      const std::string name = grid_pass ? "grid on the tile nodes" : "points on the tile nodes";
      SurfaceOutputs outputs;
      HostOutputs host;
      os::SurfaceStatistics statistics{};
      const bool evaluated =
          outputs.allocate(log, positions.size(), mask) &&
          (grid_pass ? support::evaluate_surface_grid(log,
                                                      setup.surface,
                                                      grid,
                                                      t_s,
                                                      outputs,
                                                      statistics,
                                                      stream.get(),
                                                      host)
                     : support::evaluate_surface_points(log,
                                                        setup.surface,
                                                        positions,
                                                        std::vector<double>(positions.size(), t_s),
                                                        outputs,
                                                        statistics,
                                                        stream.get(),
                                                        host));
      if (!evaluated) {
        continue;
      }
      const std::vector<float>& elevation = host[index_of(SurfaceField::elevation)];
      double worst = 0.0;
      for (std::size_t point = 0; point < positions.size(); ++point) {
        worst =
            support::worst_of(worst,
                              std::abs(static_cast<double>(elevation[point]) - expected[point]));
      }
      log.at_most(
          name + ": max |elevation - linear node sample| / RMS (RMS " + format(sample_rms) + " m)",
          worst / sample_rms,
          kReferenceTolerance);
      support::compare_with_reference(log,
                                      name,
                                      host,
                                      support::surface_bit(SurfaceField::displacement_x) |
                                          support::surface_bit(SurfaceField::jacobian),
                                      {},
                                      SurfaceValues{},
                                      0.0,
                                      kReferenceTolerance,
                                      kMinimumReferenceJacobian);
      log.same(name + ": max_inversion_residual_m", statistics.max_inversion_residual_m, 0.0);
    }
    return log.finish();
  }

  // ---- Choppy outputs against the reference ----

  int choppy_matches_reference() {
    CheckLog log("ocean_surface.surface.choppy_matches_reference");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    const double t_s = support::kTwoTileTime_s;
    for (const double choppiness : {0.5, 1.0}) {
      SurfaceSetup setup;
      if (prepare(log,
                  support::two_tile_case(choppiness),
                  t_s,
                  kAllTileFields,
                  stream.get(),
                  setup)) {
        check_against_reference(log, setup, t_s, choppiness_label(choppiness), stream.get());
      }
    }
    return log.finish();
  }

  // ---- The inversion on the 2 km scene ----

  // At a few points of the window: solve a + c D(a) = x exactly (Newton on the exact modal sum),
  // then the GPU elevation must be eta(a*) and its displacement c D(a*). The allowance is the
  // interpolation error (kGaussianBound standard deviations of the spline model), plus the slope
  // times the label error |da| <= (residual + c |e_D|) / (1 - q), q = c |dD/da| at a*.
  void check_exact_labels(CheckLog& log,
                          const os::SeaParameters& parameters,
                          const os::CascadePlan& plan,
                          const std::vector<Spectrum>& h0_per_tile,
                          double t_s,
                          const curf::GridSpec& grid,
                          const HostOutputs& host,
                          const os::SurfaceStatistics& statistics) {
    const double choppiness = parameters.choppiness;
    const std::string name = "sea state " + std::to_string(parameters.sea_state) + ", " +
                             choppiness_label(choppiness) + ", exact modal sum";
    const support::ExactSea exact(parameters, plan, h0_per_tile, t_s);
    const std::vector<support::InterpolationError> error = support::cascade_interpolation_error(
        exact,
        {TileField::elevation, TileField::displacement_x, TileField::displacement_y},
        kLargeTileNodes);
    const double elevation_bound = kGaussianBound * std::sqrt(error[0].largest_variance);
    const double displacement_bound =
        kGaussianBound * std::sqrt(std::max(error[1].largest_variance, error[2].largest_variance));
    const double elevation_rms = std::sqrt(support::modal_variance(exact, TileField::elevation));
    const double displacement_rms =
        std::sqrt(support::modal_variance(exact, TileField::displacement_x) +
                  support::modal_variance(exact, TileField::displacement_y));
    log.note(name + ": spline model RMS error, elevation " +
             format(std::sqrt(error[0].mean_square)) + " m, displacement_x " +
             format(std::sqrt(error[1].mean_square)) + " m");

    for (int sample = 0; sample < kExactPointCount; ++sample) {
      const std::int32_t ix = (grid.nx - 1) * (2 * sample + 1) / (2 * kExactPointCount);
      const std::int32_t iy =
          (grid.ny - 1) * ((5 * sample + 2) % kExactPointCount) / kExactPointCount;
      const std::size_t point = static_cast<std::size_t>(iy) * grid.nx + ix;
      const double x_m = grid.origin[0] + ix * grid.spacing[0];
      const double y_m = grid.origin[1] + iy * grid.spacing[1];

      double ax_m = x_m;
      double ay_m = y_m;
      support::LabelValues values{};
      for (int step = 0;; ++step) {
        values = exact.evaluate(ax_m, ay_m);
        const double fx = ax_m + choppiness * values[index_of(TileField::displacement_x)] - x_m;
        const double fy = ay_m + choppiness * values[index_of(TileField::displacement_y)] - y_m;
        if (std::hypot(fx, fy) < 1e-10 || step == 12) {
          break;
        }
        const double a = 1.0 + choppiness * values[index_of(TileField::displacement_xx)];
        const double b = choppiness * values[index_of(TileField::displacement_xy)];
        const double c = 1.0 + choppiness * values[index_of(TileField::displacement_yy)];
        const double determinant = a * c - b * b;
        ax_m -= (c * fx - b * fy) / determinant;
        ay_m -= (a * fy - b * fx) / determinant;
      }
      const double dxx = values[index_of(TileField::displacement_xx)];
      const double dyy = values[index_of(TileField::displacement_yy)];
      const double dxy = values[index_of(TileField::displacement_xy)];
      const double spread = std::sqrt(0.25 * (dxx - dyy) * (dxx - dyy) + dxy * dxy);
      const double radius =
          std::max(std::abs(0.5 * (dxx + dyy) + spread), std::abs(0.5 * (dxx + dyy) - spread));
      const double contraction = choppiness * radius;
      const std::string where = name + ", point (" + format(x_m, 10) + ", " + format(y_m, 10) + ")";
      if (!(contraction < 1.0)) {
        log.note(where + ": c |dD/da| = " + format(contraction) + " >= 1, skipped");
        continue;
      }
      const double label_error_m =
          (statistics.max_inversion_residual_m + std::sqrt(2.0) * choppiness * displacement_bound) /
          (1.0 - contraction);
      const double slope =
          std::hypot(values[index_of(TileField::slope_x)], values[index_of(TileField::slope_y)]);
      const double elevation_measured =
          host[index_of(SurfaceField::elevation)][point] - parameters.mean_level_m;
      log.near_abs(where + ": elevation - mean level vs exact eta(a*)",
                   elevation_measured,
                   values[index_of(TileField::elevation)],
                   elevation_bound + slope * label_error_m + kReferenceTolerance * elevation_rms);
      const double displacement_allowance =
          choppiness * (radius * label_error_m + displacement_bound) +
          kReferenceTolerance * choppiness * displacement_rms;
      log.near_abs(where + ": displacement_x vs exact c Dx(a*)",
                   host[index_of(SurfaceField::displacement_x)][point],
                   choppiness * values[index_of(TileField::displacement_x)],
                   displacement_allowance);
      log.near_abs(where + ": displacement_y vs exact c Dy(a*)",
                   host[index_of(SurfaceField::displacement_y)][point],
                   choppiness * values[index_of(TileField::displacement_y)],
                   displacement_allowance);
      const double at_query = exact.evaluate(x_m, y_m)[index_of(TileField::elevation)];
      log.note(where + ": |eta(x) - eta(a*)| = " +
               format(std::abs(at_query - values[index_of(TileField::elevation)])) +
               " m (what reading eta at the query point would miss)");
    }
  }

  // One automatic scene (2 km at 0.25 m) at several choppiness values: the GPU residual after
  // kInversionIterations Newton steps, the reference's residual table, elevation and c D
  // against the reference, and at the largest choppiness six labels against the exact sum.
  void check_inversion_scene(CheckLog& log,
                             int sea_state,
                             const std::vector<double>& choppiness_values,
                             cudaStream_t stream) {
    const double t_s = 100.0;
    const curf::GridSpec grid{{-300.125, 412.375}, {0.25, 0.25}, 1024, 1024};
    const std::vector<Position> positions = support::grid_positions(grid);
    const std::uint32_t tile_mask =
        field_bit(TileField::elevation) | field_bit(TileField::displacement_x) |
        field_bit(TileField::displacement_y) | field_bit(TileField::displacement_xx) |
        field_bit(TileField::displacement_yy) | field_bit(TileField::displacement_xy);
    const std::uint32_t mask = support::surface_bit(SurfaceField::elevation) |
                               support::surface_bit(SurfaceField::displacement_x) |
                               support::surface_bit(SurfaceField::displacement_y) |
                               support::surface_bit(SurfaceField::jacobian);
    const std::string scene = "sea state " + std::to_string(sea_state) + ", ";

    os::CascadePlan plan;
    std::vector<os::CascadeTileSpec> tiles_of_plan;
    std::vector<Spectrum> h0_per_tile;
    std::vector<support::HostTile> host_tiles;
    for (const double choppiness : choppiness_values) {
      const std::string name = scene + choppiness_label(choppiness);
      SurfaceCase sea = scene_case(sea_state, 2000.0, 0.25, choppiness);
      sea.cascade = tiles_of_plan;
      os::SeaParameters parameters{};
      os::SeaSurface surface;
      if (!support::resolve_surface_parameters(log, sea, parameters) ||
          !support::create_surface(log, surface, parameters, stream)) {
        continue;
      }
      if (tiles_of_plan.empty()) {
        plan = surface.plan();
        tiles_of_plan = support::explicit_tiles(plan);
        log.note(scene + "2 km at 0.25 m, automatic plan: " + support::describe_plan(plan));
        if (!support::realize_plan(log, parameters, plan, h0_per_tile) ||
            !support::download_tiles(log,
                                     parameters,
                                     plan,
                                     h0_per_tile,
                                     t_s,
                                     tile_mask,
                                     true,
                                     stream,
                                     host_tiles)) {
          return;
        }
      } else {
        log.is_true(name + ": the explicit copy of the automatic plan plans the same bands",
                    support::same_plan(surface.plan(), plan));
      }

      SurfaceOutputs outputs;
      HostOutputs host;
      os::SurfaceStatistics statistics{};
      if (!outputs.allocate(log, positions.size(), mask) ||
          !support::evaluate_surface_grid(log,
                                          surface,
                                          grid,
                                          t_s,
                                          outputs,
                                          statistics,
                                          stream,
                                          host)) {
        continue;
      }

      const ReferenceSurface reference(host_tiles, tile_mask, parameters);
      std::vector<double> worst_curve(kResidualCurveLength + 1, 0.0);
      std::vector<double> curve;
      double largest_residual_m = 0.0;
      double largest_displacement_m = 0.0;
      double worst_elevation = 0.0;
      double worst_displacement = 0.0;
      support::CompensatedSum elevation_squares;
      support::CompensatedSum displacement_squares;
      for (std::size_t point = 0; point < positions.size(); ++point) {
        const ReferenceSolution solution = reference.solve(positions[point][0],
                                                           positions[point][1],
                                                           kIterations,
                                                           &curve,
                                                           kResidualCurveLength);
        for (int step = 0; step <= kResidualCurveLength; ++step) {
          worst_curve[step] = support::worst_of(worst_curve[step], curve[step]);
        }
        largest_residual_m = support::worst_of(largest_residual_m, solution.residual_m);
        const double elevation = solution.surface[index_of(SurfaceField::elevation)];
        const double dx = solution.surface[index_of(SurfaceField::displacement_x)];
        const double dy = solution.surface[index_of(SurfaceField::displacement_y)];
        largest_displacement_m = std::max(largest_displacement_m, std::hypot(dx, dy));
        elevation_squares.add(elevation * elevation);
        displacement_squares.add(dx * dx + dy * dy);
        worst_elevation =
            support::worst_of(worst_elevation,
                              std::abs(host[index_of(SurfaceField::elevation)][point] - elevation));
        worst_displacement = support::worst_of(
            worst_displacement,
            std::max(std::abs(host[index_of(SurfaceField::displacement_x)][point] - dx),
                     std::abs(host[index_of(SurfaceField::displacement_y)][point] - dy)));
      }

      std::string table;
      int required = -1;
      for (int step = 0; step <= kResidualCurveLength; ++step) {
        table +=
            (step == 0 ? "" : ", ") + std::to_string(step) + ": " + format(worst_curve[step], 3);
        if (required < 0 && worst_curve[step] <= kResidualLimit_m) {
          required = step;
        }
      }
      log.note(name + ": reference max residual (m) after n Newton steps, " + table);
      log.at_most(name + ": SeaSurface max_inversion_residual_m (limit 1 mm)",
                  statistics.max_inversion_residual_m,
                  kResidualLimit_m);
      log.is_true(name + ": kInversionIterations " + std::to_string(kIterations) +
                      " >= the steps the reference needs for 1 mm (" + std::to_string(required) +
                      ")",
                  required >= 0 && kIterations >= required);
      log.near_abs(name + ": max_inversion_residual_m vs the reference after " +
                       std::to_string(kIterations) + " steps",
                   statistics.max_inversion_residual_m,
                   largest_residual_m,
                   kResidualAgreement_m + kResidualAgreementRelative * largest_displacement_m);
      const double count = static_cast<double>(positions.size());
      log.at_most(name + ": elevation, max |GPU - reference| / RMS",
                  worst_elevation / std::sqrt(elevation_squares.value() / count),
                  kReferenceTolerance);
      log.at_most(name + ": displacement, max |GPU - reference| / RMS |c D|",
                  worst_displacement / std::sqrt(displacement_squares.value() / count),
                  kReferenceTolerance);
      support::check_statistics(log, name, statistics, positions.size(), host, mask);
      log.note(name + ": folded fraction " +
               format(static_cast<double>(statistics.folded_count) / count));

      if (choppiness == choppiness_values.back()) {
        check_exact_labels(log, parameters, plan, h0_per_tile, t_s, grid, host, statistics);
      }
    }
  }

  // The residual is at most 1 mm for c <= 1 at every sea state; checked on sea state 4 at
  // c = 0.5 and 1 and sea state 9 at c = 1.
  int inversion() {
    CheckLog log("ocean_surface.surface.inversion");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    log.note("SeaSurface::kInversionIterations = " + std::to_string(kIterations));
    check_inversion_scene(log, 4, {0.5, 1.0}, stream.get());
    check_inversion_scene(log, 9, {1.0}, stream.get());
    return log.finish();
  }

  // ---- Interpolation error against the exact modal sum ----

  struct InterpolatedField {
    SurfaceField surface;
    TileField tile;
  };

  const std::vector<InterpolatedField> kInterpolatedFields = {
      {SurfaceField::elevation, TileField::elevation},
      {SurfaceField::slope_x, TileField::slope_x},
      {SurfaceField::slope_y, TileField::slope_y},
      {SurfaceField::velocity_u, TileField::velocity_u},
      {SurfaceField::velocity_w, TileField::velocity_w},
  };

  // The predicted interpolation error of sea state 4 on 2 km at 0.25 m, printed as a note.
  void note_scene_interpolation_error(CheckLog& log, double t_s) {
    os::SeaParameters parameters{};
    os::CascadePlan plan;
    std::vector<Spectrum> h0_per_tile;
    if (!support::resolve_surface_parameters(log, scene_case(4, 2000.0, 0.25, 1.0), parameters) ||
        !support::quiet_status_ok(log,
                                  "plan_cascade (2 km at 0.25 m)",
                                  os::plan_cascade(parameters, plan)) ||
        !support::realize_plan(log, parameters, plan, h0_per_tile)) {
      return;
    }
    const support::ExactSea exact(parameters, plan, h0_per_tile, t_s);
    const std::vector<TileField> fields = {TileField::elevation,
                                           TileField::slope_x,
                                           TileField::slope_y};
    const std::vector<support::InterpolationError> error =
        support::cascade_interpolation_error(exact, fields, kLargeTileNodes);
    for (std::size_t field = 0; field < fields.size(); ++field) {
      const double rms = std::sqrt(support::modal_variance(exact, fields[field]));
      log.note("sea state 4, 2 km at 0.25 m (" + support::describe_plan(plan) + "): predicted " +
               support::field_name(fields[field]) + " interpolation RMS error / RMS = " +
               format(std::sqrt(error[field].mean_square) / rms));
    }
  }

  int interpolation_accuracy() {
    CheckLog log("ocean_surface.surface.interpolation_accuracy");
    CudaStream stream;
    SurfaceSetup setup;
    const double t_s = support::kTwoTileTime_s;
    if (!stream.create(log) ||
        !prepare(log, support::two_tile_case(0.0), t_s, 0, stream.get(), setup)) {
      return log.finish();
    }
    const support::ExactSea exact(setup.parameters, setup.surface.plan(), setup.h0_per_tile, t_s);
    std::vector<TileField> tile_fields;
    std::uint32_t mask = 0;
    for (const InterpolatedField& field : kInterpolatedFields) {
      tile_fields.push_back(field.tile);
      mask |= support::surface_bit(field.surface);
    }
    const std::vector<support::InterpolationError> model =
        support::cascade_interpolation_error(exact, tile_fields, kInterpolationNodes);

    // Uniform over one coarse period, so the coarse cell positions are uniform too.
    const double period_m = setup.surface.plan().tiles.front().size_m;
    const std::vector<Position> positions =
        random_positions(4242, kInterpolationPointCount, 0.0, period_m);
    SurfaceOutputs outputs;
    HostOutputs host;
    os::SurfaceStatistics statistics{};
    if (!outputs.allocate(log, positions.size(), mask) ||
        !support::evaluate_surface_points(log,
                                          setup.surface,
                                          positions,
                                          std::vector<double>(positions.size(), t_s),
                                          outputs,
                                          statistics,
                                          stream.get(),
                                          host)) {
      return log.finish();
    }
    std::vector<support::LabelValues> exact_values;
    exact_values.reserve(positions.size());
    for (const Position& position : positions) {
      exact_values.push_back(exact.evaluate(position[0], position[1]));
    }

    const double count = static_cast<double>(positions.size());
    for (std::size_t field = 0; field < kInterpolatedFields.size(); ++field) {
      const InterpolatedField& pair = kInterpolatedFields[field];
      const std::string name = support::surface_field_name(pair.surface);
      const double offset =
          pair.surface == SurfaceField::elevation ? setup.parameters.mean_level_m : 0.0;
      support::CompensatedSum squares;
      double largest = 0.0;
      for (std::size_t point = 0; point < positions.size(); ++point) {
        const double error =
            host[index_of(pair.surface)][point] - offset - exact_values[point][index_of(pair.tile)];
        squares.add(error * error);
        largest = support::worst_of(largest, std::abs(error));
      }
      const double measured = squares.value() / count;
      const double predicted = model[field].mean_square;
      const double spread = std::sqrt(
          std::max(3.0 * model[field].mean_variance_squared - predicted * predicted, 0.0) / count);
      const double rms = std::sqrt(support::modal_variance(exact, pair.tile));
      const double float_floor = (kFloatFloorRelative * rms) * (kFloatFloorRelative * rms);
      log.within(name + ": mean-square error vs the exact modal sum (spline model " +
                     format(predicted) + ", standard error " + format(spread) +
                     ", relative RMS error " + format(std::sqrt(predicted) / rms) + ")",
                 measured,
                 predicted - kZScoreBound * spread,
                 predicted + kZScoreBound * spread + float_floor);
      log.at_most(name + ": largest error / (" + format(kGaussianBound) +
                      " x the largest conditional standard deviation)",
                  largest / (kGaussianBound * std::sqrt(model[field].largest_variance) +
                             kFloatFloorRelative * rms),
                  1.0);
    }
    note_scene_interpolation_error(log, t_s);
    return log.finish();
  }

  // ---- Fold-over ----

  // Sea state 9, nearly long-crested (s_max 100), the automatic plan for 2 km at 0.25 m: the
  // steepest sea at the largest choppiness (1); any folds are reported, never hidden.
  SurfaceCase fold_case(double choppiness) {
    SurfaceCase sea = scene_case(9, 2000.0, 0.25, choppiness);
    sea.seed = 9;
    sea.spreading_s_max = 100.0;
    return sea;
  }

  // The worst query from the original four-window fold-over check. The independent
  // FP64 spline reference establishes the convergence shortfall without changing the
  // production iteration constant or the existing 1 mm acceptance limit.
  int steep_inversion() {
    CheckLog log("ocean_surface.surface.steep_inversion");
    CudaStream stream;
    if (!stream.create(log)) return log.finish();
    constexpr double t_s = 200.0;
    constexpr double x_m = -66.0;
    constexpr double y_m = 219.5;
    SurfaceSetup setup;
    if (!prepare(log, fold_case(1.0), t_s, kAllTileFields, stream.get(), setup)) {
      return log.finish();
    }
    const ReferenceSurface reference(setup.tiles, kAllTileFields, setup.parameters);
    const ReferenceSolution five = reference.solve(x_m, y_m, 5);
    const ReferenceSolution converged = reference.solve(x_m, y_m, 8);
    log.is_true("five-step reference exceeds the existing 1 mm limit",
                five.residual_m > kResidualLimit_m);
    log.at_most("eight-step reference residual (m)", converged.residual_m, 1e-8);
    log.note("five-step reference residual (m): " + format(five.residual_m));

    SurfaceOutputs outputs;
    HostOutputs host;
    os::SurfaceStatistics statistics{};
    if (!outputs.allocate(log, 1, kAllSurfaceFields) ||
        !support::evaluate_surface_points(log,
                                          setup.surface,
                                          {{x_m, y_m}},
                                          {t_s},
                                          outputs,
                                          statistics,
                                          stream.get(),
                                          host)) {
      return log.finish();
    }
    log.at_most("production inversion residual (m)",
                statistics.max_inversion_residual_m,
                kResidualLimit_m);
    for (const SurfaceField field :
         {SurfaceField::elevation, SurfaceField::displacement_x, SurfaceField::displacement_y}) {
      log.near_abs("converged reference: " + support::surface_field_name(field),
                   host[index_of(field)][0],
                   converged.surface[index_of(field)],
                   1e-5);
    }
    return log.finish();
  }

  // Lagrangian Gaussian estimate of P(J <= 0) at a label: (Dxx, Dyy, Dxy) are jointly Gaussian
  // with covariance sum_k m_a(k) m_b(k) |h~|^2 (real multipliers -k_a k_b / k), optionally with
  // each bin's interpolated power factor E|G_i|^2 E|G_j|^2. Monte Carlo with a fixed sequence.
  double lagrangian_fold_probability(const support::ExactSea& exact,
                                     double choppiness,
                                     bool interpolated) {
    std::array<std::array<double, 3>, 3> covariance{};
    const support::UnitQuadrature rule = support::gauss_legendre_unit(kInterpolationNodes);
    for (const support::ExactTile& tile : exact.tiles()) {
      std::vector<double> power(tile.n, 1.0);
      if (interpolated) {
        for (int index = -tile.n / 2; index < tile.n / 2; ++index) {
          power[index + tile.n / 2] = support::spline_power(index, tile.n, rule);
        }
      }
      for (const support::ExactBin& bin : tile.bins) {
        const double kx = bin.i * tile.bin_rad_m;
        const double ky = bin.j * tile.bin_rad_m;
        const double k = std::sqrt(kx * kx + ky * ky);
        const std::array<double, 3> multiplier = {-kx * kx / k, -ky * ky / k, -kx * ky / k};
        const double weight =
            std::norm(bin.sum) * power[bin.i + tile.n / 2] * power[bin.j + tile.n / 2];
        for (int a = 0; a < 3; ++a) {
          for (int b = 0; b < 3; ++b) {
            covariance[a][b] += multiplier[a] * multiplier[b] * weight;
          }
        }
      }
    }
    // Cholesky factor of the covariance.
    std::array<std::array<double, 3>, 3> factor{};
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column <= row; ++column) {
        double sum = covariance[row][column];
        for (int inner = 0; inner < column; ++inner) {
          sum -= factor[row][inner] * factor[column][inner];
        }
        factor[row][column] =
            row == column ? std::sqrt(std::max(sum, 0.0))
                          : (factor[column][column] > 0.0 ? sum / factor[column][column] : 0.0);
      }
    }
    support::SplitMix64 numbers(31337);
    std::int64_t folded = 0;
    for (int sample = 0; sample < kFoldSampleCount; ++sample) {
      std::array<double, 4> normals{};
      for (int pair = 0; pair < 2; ++pair) {
        const double u1 = 0.5 * (numbers.symmetric() + 1.0) + 0x1p-60;
        const double u2 = 0.5 * (numbers.symmetric() + 1.0);
        const double radius = std::sqrt(-2.0 * std::log(u1));
        normals[2 * pair] = radius * std::cos(support::kTwoPi * u2);
        normals[2 * pair + 1] = radius * std::sin(support::kTwoPi * u2);
      }
      std::array<double, 3> values{};
      for (int row = 0; row < 3; ++row) {
        for (int column = 0; column <= row; ++column) {
          values[row] += factor[row][column] * normals[column];
        }
      }
      const double jacobian = (1.0 + choppiness * values[0]) * (1.0 + choppiness * values[1]) -
                              choppiness * choppiness * values[2] * values[2];
      folded += jacobian <= 0.0 ? 1 : 0;
    }
    return static_cast<double>(folded) / kFoldSampleCount;
  }

  int fold_over() {
    CheckLog log("ocean_surface.surface.fold_over");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    const double t_s = 200.0;
    constexpr std::int32_t kWindowSide = 2048;
    const double spacing_m = 0.25;
    const std::uint32_t mask =
        support::surface_bit(SurfaceField::jacobian) | support::surface_bit(SurfaceField::normal_z);

    os::CascadePlan plan;
    std::vector<os::CascadeTileSpec> tiles_of_plan;
    std::vector<Spectrum> h0_per_tile;
    os::SeaParameters first_parameters{};
    for (const double choppiness : {0.0, 1.0}) {
      const std::string name = choppiness_label(choppiness);
      SurfaceCase sea = fold_case(choppiness);
      sea.cascade = tiles_of_plan;
      os::SeaParameters parameters{};
      os::SeaSurface surface;
      if (!support::resolve_surface_parameters(log, sea, parameters) ||
          !support::create_surface(log, surface, parameters, stream.get())) {
        continue;
      }
      if (tiles_of_plan.empty()) {
        plan = surface.plan();
        tiles_of_plan = support::explicit_tiles(plan);
        first_parameters = parameters;
        log.note("automatic plan, sea state 9, s_max 100, 2 km at 0.25 m: " +
                 support::describe_plan(plan));
      } else {
        log.is_true(name + ": the explicit copy of the automatic plan plans the same bands",
                    support::same_plan(surface.plan(), plan));
      }

      SurfaceOutputs outputs;
      if (!outputs.allocate(log, static_cast<std::size_t>(kWindowSide) * kWindowSide, mask)) {
        continue;
      }
      std::int64_t points = 0;
      std::int64_t folded = 0;
      std::int64_t folded_jacobians = 0;
      std::int64_t not_one = 0;
      std::int64_t downward = 0;
      double largest_residual_m = 0.0;
      bool ok = true;
      for (int window = 0; window < 4 && ok; ++window) {
        const curf::GridSpec grid{{-512.0 + (window % 2) * kWindowSide * spacing_m,
                                   -512.0 + (window / 2) * kWindowSide * spacing_m},
                                  {spacing_m, spacing_m},
                                  kWindowSide,
                                  kWindowSide};
        HostOutputs host;
        os::SurfaceStatistics statistics{};
        ok = support::evaluate_surface_grid(log,
                                            surface,
                                            grid,
                                            t_s,
                                            outputs,
                                            statistics,
                                            stream.get(),
                                            host);
        if (!ok) {
          break;
        }
        points += static_cast<std::int64_t>(statistics.point_count);
        folded += static_cast<std::int64_t>(statistics.folded_count);
        folded_jacobians += support::folded_outputs(host);
        for (const float value : host[index_of(SurfaceField::jacobian)]) {
          not_one += value == 1.0f ? 0 : 1;
        }
        for (const float value : host[index_of(SurfaceField::normal_z)]) {
          downward += value >= 0.0f ? 0 : 1;
        }
        largest_residual_m = std::max(largest_residual_m, statistics.max_inversion_residual_m);
      }
      if (!ok) {
        continue;
      }
      log.equal(name + ": point_count over the 4 windows", points, 4LL * kWindowSide * kWindowSide);
      log.equal(name + ": folded_count equals the jacobian outputs <= 0", folded, folded_jacobians);
      const double fraction = static_cast<double>(folded) / static_cast<double>(points);
      log.note(name + ": folded fraction " + format(fraction) + " (" + std::to_string(folded) +
               " points), max inversion residual " + format(largest_residual_m) + " m");
      log.equal(name + ": normal_z outputs < 0 (normals are flipped upward where J <= 0)",
                downward,
                0);
      if (choppiness == 0.0) {
        log.equal(name + ": folded_count", folded, 0);
        log.equal(name + ": jacobian outputs not exactly 1", not_one, 0);
        log.same(name + ": max_inversion_residual_m", largest_residual_m, 0.0);
      } else {
        // This bound qualifies this fixed realization; it is not a bound over all seeds.
        log.at_most(name + ": max_inversion_residual_m (limit 1 mm for this fixed seed)",
                    largest_residual_m,
                    kResidualLimit_m);
      }
    }

    if (!tiles_of_plan.empty() && support::realize_plan(log, first_parameters, plan, h0_per_tile)) {
      const support::ExactSea exact(first_parameters, plan, h0_per_tile, t_s);
      log.note("choppiness 1: Lagrangian Gaussian P(J <= 0) " +
               format(lagrangian_fold_probability(exact, 1.0, false)) + " exact fields, " +
               format(lagrangian_fold_probability(exact, 1.0, true)) + " with the spline power (" +
               std::to_string(kFoldSampleCount) + " samples)");
    }
    return log.finish();
  }

  // ---- First-order choppy moments: Eulerian vs Jacobian-weighted label moments ----

  // One tile oversampled 2.8x: L 1100 m, N 2048 (Nyquist pi N / L = 5.85 rad/m), k_max = pi / 1.5
  // = 2.09 rad/m, below the ceiling 0.6 pi N / L = 3.51. A product of up to five tile fields has
  // wavenumbers below 5 k_max = 10.5 < 2 pi N / L = 11.7 rad/m, so its grid mean over the node
  // samples (the unfiltered h0) is the exact integral over the period.
  SurfaceCase moments_case(double choppiness) {
    SurfaceCase sea;
    sea.sea_state = 4;
    sea.direction_deg = 30.0;
    sea.seed = 13;
    sea.choppiness = choppiness;
    sea.mean_level_m = 0.25;
    sea.extent_m = 1000.0;
    sea.spacing_m = 1.5;
    sea.cascade = {{1100.0, 2048}};
    return sea;
  }

  struct Moments {
    double mean = 0.0;
    double variance = 0.0;
    double third = 0.0;  // third central moment
    double exceedance = 0.0;
  };

  Moments central_moments(double first, double second, double third, double exceedance) {
    Moments moments;
    moments.mean = first;
    moments.variance = second - first * first;
    moments.third = third - 3.0 * first * second + 2.0 * first * first * first;
    moments.exceedance = exceedance;
    return moments;
  }

  // Closed-form sums over the tile's band bins from Phi (convention: E|h~|^2 =
  // (Phi(k) + Phi(-k)) dk^2 / 2): m0, mu1 = sum |k| Phi dk^2, M_ab = sum k_a k_b / |k| Phi dk^2,
  // and the standard error of the realized mu1 = sum |k| |h~|^2 (Var = 2 sum_all (|k| s_k)^2).
  struct SpectralSums {
    double m0 = 0.0;
    double mu1 = 0.0;
    double mu1_standard_error = 0.0;
    double mxx = 0.0;
    double myy = 0.0;
    double mxy = 0.0;
  };

  SpectralSums spectral_sums(const os::SeaParameters& parameters, const os::TileBand& tile) {
    SpectralSums sums;
    const double bin_rad_m = support::bin_spacing_rad_m(tile.size_m);
    const double area = bin_rad_m * bin_rad_m;
    support::CompensatedSum variance;
    support::CompensatedSum first;
    support::CompensatedSum spread;
    support::CompensatedSum xx;
    support::CompensatedSum yy;
    support::CompensatedSum xy;
    for (int j = -tile.n / 2 + 1; j < tile.n / 2; ++j) {
      for (int i = -tile.n / 2 + 1; i < tile.n / 2; ++i) {
        if (support::membership(tile, i, j) == support::Membership::outside) {
          continue;
        }
        const double kx = i * bin_rad_m;
        const double ky = j * bin_rad_m;
        const double k = std::hypot(kx, ky);
        const double phi = os::wavenumber_density(parameters, kx, ky) * area;
        const double mean_power = 0.5 * (phi + os::wavenumber_density(parameters, -kx, -ky) * area);
        variance.add(phi);
        first.add(k * phi);
        spread.add(2.0 * (k * mean_power) * (k * mean_power));
        xx.add(kx * kx / k * phi);
        yy.add(ky * ky / k * phi);
        xy.add(kx * ky / k * phi);
      }
    }
    sums.m0 = variance.value();
    sums.mu1 = first.value();
    sums.mu1_standard_error = std::sqrt(spread.value());
    sums.mxx = xx.value();
    sums.myy = yy.value();
    sums.mxy = xy.value();
    return sums;
  }

  int moments() {
    CheckLog log("ocean_surface.surface.moments");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    const double t_s = 60.0;
    const std::uint32_t tile_mask =
        field_bit(TileField::elevation) | field_bit(TileField::displacement_xx) |
        field_bit(TileField::displacement_yy) | field_bit(TileField::displacement_xy);
    const std::uint32_t mask = support::surface_bit(SurfaceField::elevation) |
                               support::surface_bit(SurfaceField::jacobian);

    os::CascadePlan plan;
    std::vector<Spectrum> h0_per_tile;
    std::vector<support::HostTile> host_tiles;
    SpectralSums spectral;
    double sigma = 0.0;
    double calm_exceedance = 0.0;
    for (const double choppiness : {0.0, 0.5, 1.0}) {
      const std::string name = choppiness_label(choppiness);
      os::SeaParameters parameters{};
      os::SeaSurface surface;
      if (!support::resolve_surface_parameters(log, moments_case(choppiness), parameters) ||
          !support::create_surface(log, surface, parameters, stream.get())) {
        continue;
      }
      if (host_tiles.empty()) {
        plan = surface.plan();
        spectral = spectral_sums(parameters, plan.tiles.front());
        if (!support::realize_plan(log, parameters, plan, h0_per_tile) ||
            !support::download_tiles(log,
                                     parameters,
                                     plan,
                                     h0_per_tile,
                                     t_s,
                                     tile_mask,
                                     false,
                                     stream.get(),
                                     host_tiles)) {
          return log.finish();
        }
      } else {
        log.is_true(name + ": same plan", support::same_plan(surface.plan(), plan));
      }
      const support::HostTile& tile = host_tiles.front();

      // Eulerian: the GPU surface on one full period of the tile.
      const double node_spacing_m = tile.size_m / tile.n;
      const curf::GridSpec grid{{0.0, 0.0}, {node_spacing_m, node_spacing_m}, tile.n, tile.n};
      SurfaceOutputs outputs;
      HostOutputs host;
      os::SurfaceStatistics statistics{};
      if (!outputs.allocate(log, support::grid_point_count(grid), mask) ||
          !support::evaluate_surface_grid(log,
                                          surface,
                                          grid,
                                          t_s,
                                          outputs,
                                          statistics,
                                          stream.get(),
                                          host)) {
        continue;
      }
      log.equal(name + ": folded_count (the identity needs a one-to-one map)",
                static_cast<std::int64_t>(statistics.folded_count),
                0);
      log.at_most(name + ": max_inversion_residual_m",
                  statistics.max_inversion_residual_m,
                  kResidualLimit_m);

      support::CompensatedSum eulerian[3];
      std::int64_t eulerian_above = 0;
      for (const float value : host[index_of(SurfaceField::elevation)]) {
        const double height = static_cast<double>(value) - parameters.mean_level_m;
        eulerian[0].add(height);
        eulerian[1].add(height * height);
        eulerian[2].add(height * height * height);
        eulerian_above += height > 0.0 ? 1 : 0;
      }
      const double eulerian_count =
          static_cast<double>(host[index_of(SurfaceField::elevation)].size());
      const Moments measured = central_moments(eulerian[0].value() / eulerian_count,
                                               eulerian[1].value() / eulerian_count,
                                               eulerian[2].value() / eulerian_count,
                                               eulerian_above / eulerian_count);

      // Labels: E_x[f(eta_E)] = mean_a(f(eta) J) / mean_a(J), J = 1 + c tr dD + c^2 det dD.
      const std::vector<float>& eta = tile.fields[index_of(TileField::elevation)];
      const std::vector<float>& dxx = tile.fields[index_of(TileField::displacement_xx)];
      const std::vector<float>& dyy = tile.fields[index_of(TileField::displacement_yy)];
      const std::vector<float>& dxy = tile.fields[index_of(TileField::displacement_xy)];
      support::CompensatedSum weighted[5];  // J, eta J, eta^2 J, eta^3 J, [eta > 0] J
      support::CompensatedSum eta_determinant;
      for (std::size_t point = 0; point < eta.size(); ++point) {
        const double height = eta[point];
        const double determinant = static_cast<double>(dxx[point]) * dyy[point] -
                                   static_cast<double>(dxy[point]) * dxy[point];
        const double jacobian = 1.0 + choppiness * (static_cast<double>(dxx[point]) + dyy[point]) +
                                choppiness * choppiness * determinant;
        weighted[0].add(jacobian);
        weighted[1].add(height * jacobian);
        weighted[2].add(height * height * jacobian);
        weighted[3].add(height * height * height * jacobian);
        weighted[4].add(height > 0.0 ? jacobian : 0.0);
        eta_determinant.add(height * determinant);
      }
      const double label_count = static_cast<double>(eta.size());
      const double total_weight = weighted[0].value();
      const Moments predicted = central_moments(weighted[1].value() / total_weight,
                                                weighted[2].value() / total_weight,
                                                weighted[3].value() / total_weight,
                                                weighted[4].value() / total_weight);
      if (choppiness == 0.0) {
        sigma = std::sqrt(predicted.variance);
        calm_exceedance = measured.exceedance;
      }
      log.at_most(name + ": |mean_a(J) - 1| (the map has degree 1)",
                  std::abs(total_weight / label_count - 1.0),
                  kJacobianMeanTolerance);
      log.near_abs(name + ": Eulerian mean of eta vs the Jacobian-weighted label mean",
                   measured.mean,
                   predicted.mean,
                   kMeanTolerance * sigma);
      log.near_abs(name + ": Eulerian variance vs label prediction",
                   measured.variance,
                   predicted.variance,
                   kVarianceTolerance * sigma * sigma);
      log.near_abs(name + ": Eulerian third central moment vs label prediction",
                   measured.third,
                   predicted.third,
                   kThirdMomentTolerance * sigma * sigma * sigma);
      log.near_abs(name + ": Eulerian fraction above the mean level vs label prediction",
                   measured.exceedance,
                   predicted.exceedance,
                   kExceedanceTolerance);

      const double measured_skewness = measured.third / std::pow(measured.variance, 1.5);
      const double determinant_m = spectral.mxx * spectral.myy - spectral.mxy * spectral.mxy;
      const double ensemble_skewness = choppiness * choppiness * choppiness * spectral.mu1 *
                                       (6.0 * determinant_m - 2.0 * spectral.mu1 * spectral.mu1) /
                                       std::pow(spectral.m0, 1.5);
      const double narrow_band = 3.0 * std::sqrt(spectral.m0) *
                                 std::pow(parameters.peak_angular_frequency_rad_s, 2) /
                                 curf::kStandardGravity;
      log.note(name + ": skewness measured " + format(measured_skewness) + ", label prediction " +
               format(predicted.third / std::pow(predicted.variance, 1.5)) +
               ", ensemble c^3 mu1 (6 det M - 2 mu1^2) / sigma^3 = " + format(ensemble_skewness) +
               " (first order; the bound waves add about 3 sigma k_p = " + format(narrow_band) +
               ")");

      if (choppiness > 0.0) {
        // The mean level drops by c mu1: E_x[eta_E] = c E[eta div D] = -c sum |k| Phi dk^2.
        const double drop_per_choppiness = -measured.mean / choppiness;
        const double allowance = kZScoreBound * spectral.mu1_standard_error +
                                 choppiness * std::abs(eta_determinant.value() / label_count) +
                                 kMeanTolerance * sigma / choppiness;
        log.near_abs(name + ": mean level drop / c vs mu1 = sum |k| Phi dk^2 (standard error " +
                         format(spectral.mu1_standard_error) + ")",
                     drop_per_choppiness,
                     spectral.mu1,
                     allowance);
        log.note(name + ": fraction above the mean level " + format(measured.exceedance) +
                 ", change from choppiness 0 " + format(measured.exceedance - calm_exceedance) +
                 ", ensemble -c mu1 / (sigma sqrt(2 pi)) = " +
                 format(-choppiness * spectral.mu1 /
                        (std::sqrt(spectral.m0) * std::sqrt(support::kTwoPi))));
      }
    }
    return log.finish();
  }

  // ---- Points against grids ----

  // Positions exact in binary, so every route forms the same doubles.
  const curf::GridSpec kBinaryGrid{{-40.25, 913.125}, {0.375, 0.3125}, 96, 64};

  int points_match_grid() {
    CheckLog log("ocean_surface.surface.points_match_grid");
    CudaStream stream;
    SurfaceSetup setup;
    const double first_s = support::kTwoTileTime_s;
    const double second_s = first_s + 3.5;
    if (!stream.create(log) ||
        !prepare(log, support::two_tile_case(1.0), first_s, 0, stream.get(), setup)) {
      return log.finish();
    }
    const std::vector<Position> positions = support::grid_positions(kBinaryGrid);
    const std::size_t count = positions.size();
    SurfaceOutputs grid_outputs;
    HostOutputs first_grid;
    HostOutputs second_grid;
    os::SurfaceStatistics first_statistics{};
    os::SurfaceStatistics second_statistics{};
    if (!grid_outputs.allocate(log, count, kAllSurfaceFields) ||
        !support::evaluate_surface_grid(log,
                                        setup.surface,
                                        kBinaryGrid,
                                        first_s,
                                        grid_outputs,
                                        first_statistics,
                                        stream.get(),
                                        first_grid) ||
        !support::evaluate_surface_grid(log,
                                        setup.surface,
                                        kBinaryGrid,
                                        second_s,
                                        grid_outputs,
                                        second_statistics,
                                        stream.get(),
                                        second_grid)) {
      return log.finish();
    }

    // One time.
    SurfaceOutputs point_outputs;
    HostOutputs points;
    os::SurfaceStatistics point_statistics{};
    if (point_outputs.allocate(log, 2 * count, kAllSurfaceFields) &&
        support::evaluate_surface_points(log,
                                         setup.surface,
                                         positions,
                                         std::vector<double>(count, first_s),
                                         point_outputs,
                                         point_statistics,
                                         stream.get(),
                                         points)) {
      for (int field = 0; field < kSurfaceFieldTotal; ++field) {
        log.is_true("one time: " + support::surface_field_name(support::surface_field_at(field)) +
                        " of the points equals the grid bit for bit",
                    support::same_bits(points[field], first_grid[field]));
      }
      log.equal("one time: point_count",
                static_cast<std::int64_t>(point_statistics.point_count),
                static_cast<std::int64_t>(count));
      log.equal("one time: folded_count equals the grid's",
                static_cast<std::int64_t>(point_statistics.folded_count),
                static_cast<std::int64_t>(first_statistics.folded_count));
      log.same("one time: max_inversion_residual_m equals the grid's",
               point_statistics.max_inversion_residual_m,
               first_statistics.max_inversion_residual_m);
    }

    // Mixed times: point 2p is grid point p at the second time, point 2p + 1 is grid point
    // count - 1 - p at the first time.
    std::vector<Position> mixed_positions;
    std::vector<double> mixed_times;
    for (std::size_t point = 0; point < count; ++point) {
      mixed_positions.push_back(positions[point]);
      mixed_times.push_back(second_s);
      mixed_positions.push_back(positions[count - 1 - point]);
      mixed_times.push_back(first_s);
    }
    HostOutputs mixed;
    os::SurfaceStatistics mixed_statistics{};
    if (support::evaluate_surface_points(log,
                                         setup.surface,
                                         mixed_positions,
                                         mixed_times,
                                         point_outputs,
                                         mixed_statistics,
                                         stream.get(),
                                         mixed)) {
      for (int field = 0; field < kSurfaceFieldTotal; ++field) {
        std::vector<float> expected;
        for (std::size_t point = 0; point < count; ++point) {
          expected.push_back(second_grid[field][point]);
          expected.push_back(first_grid[field][count - 1 - point]);
        }
        log.is_true(
            "mixed times: " + support::surface_field_name(support::surface_field_at(field)) +
                " equals the per-time grids bit for bit",
            support::same_bits(mixed[field], expected));
      }
      log.equal("mixed times: point_count",
                static_cast<std::int64_t>(mixed_statistics.point_count),
                static_cast<std::int64_t>(2 * count));
      log.equal("mixed times: folded_count is the sum of the grids'",
                static_cast<std::int64_t>(mixed_statistics.folded_count),
                static_cast<std::int64_t>(first_statistics.folded_count +
                                          second_statistics.folded_count));
      log.same("mixed times: max_inversion_residual_m is the larger of the grids'",
               mixed_statistics.max_inversion_residual_m,
               std::max(first_statistics.max_inversion_residual_m,
                        second_statistics.max_inversion_residual_m));
    }
    return log.finish();
  }

  // ---- Windowed against one-shot ----

  int windowed_matches_one_shot() {
    CheckLog log("ocean_surface.surface.windowed_matches_one_shot");
    CudaStream stream;
    SurfaceSetup setup;
    const double t_s = support::kTwoTileTime_s;
    if (!stream.create(log) ||
        !prepare(log, support::two_tile_case(1.0), t_s, 0, stream.get(), setup)) {
      return log.finish();
    }
    const curf::GridSpec whole{{-40.25, 913.125}, {0.375, 0.3125}, 300, 220};
    const std::size_t count = support::grid_point_count(whole);
    SurfaceOutputs outputs;
    HostOutputs one_shot;
    HostOutputs again;
    os::SurfaceStatistics one_shot_statistics{};
    os::SurfaceStatistics again_statistics{};
    if (!outputs.allocate(log, count, kAllSurfaceFields) ||
        !support::evaluate_surface_grid(log,
                                        setup.surface,
                                        whole,
                                        t_s,
                                        outputs,
                                        one_shot_statistics,
                                        stream.get(),
                                        one_shot) ||
        !support::evaluate_surface_grid(log,
                                        setup.surface,
                                        whole,
                                        t_s,
                                        outputs,
                                        again_statistics,
                                        stream.get(),
                                        again)) {
      return log.finish();
    }
    for (int field = 0; field < kSurfaceFieldTotal; ++field) {
      log.is_true(
          "repeated one-shot: " + support::surface_field_name(support::surface_field_at(field)) +
              " bit-identical",
          support::same_bits(one_shot[field], again[field]));
    }

    // Windows of 1, 76 and 223 columns by 131, 88 and 1 rows; origins exact in binary.
    const std::vector<std::int32_t> column_cuts = {0, 1, 77, 300};
    const std::vector<std::int32_t> row_cuts = {0, 131, 219, 220};
    HostOutputs assembled(kSurfaceFieldTotal, std::vector<float>(count, 0.0f));
    std::int64_t points = 0;
    std::int64_t folded = 0;
    double largest_residual_m = 0.0;
    for (std::size_t row = 0; row + 1 < row_cuts.size(); ++row) {
      for (std::size_t column = 0; column + 1 < column_cuts.size(); ++column) {
        const curf::GridSpec window{{whole.origin[0] + column_cuts[column] * whole.spacing[0],
                                     whole.origin[1] + row_cuts[row] * whole.spacing[1]},
                                    {whole.spacing[0], whole.spacing[1]},
                                    column_cuts[column + 1] - column_cuts[column],
                                    row_cuts[row + 1] - row_cuts[row]};
        HostOutputs part;
        os::SurfaceStatistics statistics{};
        if (!support::evaluate_surface_grid(log,
                                            setup.surface,
                                            window,
                                            t_s,
                                            outputs,
                                            statistics,
                                            stream.get(),
                                            part)) {
          return log.finish();
        }
        points += static_cast<std::int64_t>(statistics.point_count);
        folded += static_cast<std::int64_t>(statistics.folded_count);
        largest_residual_m = std::max(largest_residual_m, statistics.max_inversion_residual_m);
        for (int field = 0; field < kSurfaceFieldTotal; ++field) {
          for (std::int32_t iy = 0; iy < window.ny; ++iy) {
            for (std::int32_t ix = 0; ix < window.nx; ++ix) {
              const std::size_t target = static_cast<std::size_t>(row_cuts[row] + iy) * whole.nx +
                                         (column_cuts[column] + ix);
              assembled[field][target] = part[field][static_cast<std::size_t>(iy) * window.nx + ix];
            }
          }
        }
      }
    }
    for (int field = 0; field < kSurfaceFieldTotal; ++field) {
      log.is_true("9 windows: " + support::surface_field_name(support::surface_field_at(field)) +
                      " equals one-shot bit for bit",
                  support::same_bits(assembled[field], one_shot[field]));
    }
    log.equal("9 windows: point_count sum", points, static_cast<std::int64_t>(count));
    log.equal("9 windows: folded_count sum",
              folded,
              static_cast<std::int64_t>(one_shot_statistics.folded_count));
    log.same("9 windows: max_inversion_residual_m",
             largest_residual_m,
             one_shot_statistics.max_inversion_residual_m);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"linear_limit", linear_limit},
      {"node_values", node_values},
      {"choppy_matches_reference", choppy_matches_reference},
      {"inversion", inversion},
      {"interpolation_accuracy", interpolation_accuracy},
      {"fold_over", fold_over},
      {"steep_inversion", steep_inversion},
      {"moments", moments},
      {"points_match_grid", points_match_grid},
      {"windowed_matches_one_shot", windowed_matches_one_shot},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_surface_test <check>\n";
    return 2;
  }
  return found->second();
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of the cascade as one surface: the evaluate_label_exact oracle against the test's own
// modal sum, the cascade sum against the exact sum of both tiles on a grid of common nodes,
// continuity across every tile's period boundary, the autocorrelation at the tile periods, the
// coarse tile covering 2, 10 and 20 km scenes, and the time and device memory per instant on the
// GPU. ctest registers each as ocean_surface.cascade_surface.<check>.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "evolution_support.hpp"
#include "label_exact.hpp"
#include "sampling/sea_surface.hpp"
#include "spectrum/sea_inputs.hpp"
#include "surface_support.hpp"
#include "test_support.hpp"
#include "tile_support.hpp"

namespace {

  namespace os = curf::ocean_surface;
  namespace support = ocean_surface_test;
  using support::CheckLog;
  using support::CudaStream;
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
  constexpr double kOracleRelative = 1e-10;          // of the L1 amplitude sum |m h~|
  constexpr double kPhaseRoundingPerRadian = 1e-14;  // of the L1 amplitude, per radian of phase
  constexpr double kCascadeSumTolerance = 1e-5;      // of the sum of the tiles' RMS
  constexpr double kReferenceTolerance = 3e-5;       // of the field scale (slopes, normals: x J^2)
  constexpr double kMinimumReferenceJacobian = 0.5;
  constexpr double kZScoreBound = 5.0;
  constexpr double kCorrelationFloor = 2e-3;
  constexpr double kCreateSecondsLimit = 120.0;
  constexpr double kWindowSecondsLimit = 5.0;
  constexpr double kRasterSecondsLimit = 100.0;
  constexpr double kMemoryLimitBytes = 16.0 * 1024.0 * 1024.0 * 1024.0;

  constexpr double kSeamOffset_m = 1e-3;
  constexpr int kSplinePowerNodes = 12;

  const int kIterations = os::SeaSurface::kInversionIterations;

  // ---- evaluate_label_exact against the test's modal sum (host) ----

  int label_exact_oracle() {
    CheckLog log("ocean_surface.cascade_surface.label_exact_oracle");
    os::SeaParameters parameters{};
    os::CascadePlan plan;
    std::vector<Spectrum> h0_per_tile;
    if (!support::resolve_surface_parameters(log, support::two_tile_case(1.0), parameters) ||
        !support::quiet_status_ok(log, "plan_cascade", os::plan_cascade(parameters, plan)) ||
        !support::realize_plan(log, parameters, plan, h0_per_tile)) {
      return log.finish();
    }
    std::vector<Position> positions = {{0.0, 0.0},
                                       {1100.0, 97.3},
                                       {-2999.5, 2500.25},
                                       {48.65, -550.0}};
    support::SplitMix64 numbers(99);
    while (positions.size() < 12) {
      positions.push_back({3000.0 * numbers.symmetric(), 3000.0 * numbers.symmetric()});
    }
    double largest_coordinate_m = 0.0;
    for (const Position& position : positions) {
      largest_coordinate_m =
          std::max({largest_coordinate_m, std::abs(position[0]), std::abs(position[1])});
    }
    const double speed_mps = std::hypot(parameters.current_mps[0], parameters.current_mps[1]);

    for (const double t_s : {support::kTwoTileTime_s, 1.0e6 + 0.5}) {
      const support::ExactSea exact(parameters, plan, h0_per_tile, t_s);
      double largest_phase_rad = 0.0;
      for (const support::ExactTile& tile : exact.tiles()) {
        const double k_max = tile.bin_rad_m * std::sqrt(2.0) * (tile.n / 2);
        largest_phase_rad =
            std::max(largest_phase_rad,
                     (std::sqrt(curf::kStandardGravity * k_max) + k_max * speed_mps) * t_s +
                         k_max * std::sqrt(2.0) * largest_coordinate_m);
      }
      for (int index = 0; index < support::kFieldCount; ++index) {
        const TileField field = support::field_at(index);
        support::CompensatedSum amplitude;
        for (const support::ExactTile& tile : exact.tiles()) {
          for (const support::ExactBin& bin : tile.bins) {
            amplitude.add(std::sqrt(support::modal_power(field, bin, tile.bin_rad_m)));
          }
        }
        const double tolerance =
            (kOracleRelative + kPhaseRoundingPerRadian * largest_phase_rad) * amplitude.value() +
            (field == TileField::velocity_u || field == TileField::velocity_v ? 1e-15 : 0.0);
        double worst = 0.0;
        bool ok = true;
        for (const Position& position : positions) {
          double value = 0.0;
          ok = support::quiet_status_ok(log,
                                        "evaluate_label_exact " + support::field_name(field),
                                        os::evaluate_label_exact(parameters,
                                                                 plan,
                                                                 h0_per_tile,
                                                                 position[0],
                                                                 position[1],
                                                                 t_s,
                                                                 field,
                                                                 value));
          if (!ok) {
            break;
          }
          worst =
              support::worst_of(worst,
                                std::abs(value - exact.evaluate(position[0], position[1])[index]));
        }
        if (ok) {
          log.at_most("t " + format(t_s, 12) + " s, " + support::field_name(field) +
                          ": max |evaluate_label_exact - test modal sum| (12 points)",
                      worst,
                      tolerance);
        }
      }
    }
    return log.finish();
  }

  // ---- The cascade sum against the exact sum of both tiles ----

  // Commensurate grids: L0 256 m / 512 (node spacing 0.5 m) and L1 96 m / 384 (0.25 m). Every
  // multiple of 0.5 m is a node of both tiles, where the prefiltered spline returns the node
  // sample (G(0) = 1), so the cascade there is the sum of the two linear tile fields: one
  // periodic FFT of period 768 m = 3 L0 = 8 L1 would give the same values. Sea state 1:
  // 4 * 2 pi / k_min <= 159 m <= 256 m; the coarse ceiling 0.6 pi 512 / 256 = 3.77 rad/m is above
  // the fine floor 16 pi / 96 = 0.524 and below k_max = pi / 0.45 = 6.98, which is below the
  // fine ceiling 0.6 pi 384 / 96 = 7.54; ratio 2.667.
  SurfaceCase commensurate_case() {
    SurfaceCase sea;
    sea.sea_state = 1;
    sea.direction_deg = 30.0;
    sea.current_x_mps = 0.2;
    sea.current_y_mps = 0.1;
    sea.seed = 17;
    sea.choppiness = 0.0;
    sea.mean_level_m = 0.0;
    sea.extent_m = 256.0;
    sea.spacing_m = 0.45;
    sea.cascade = {{256.0, 512}, {96.0, 384}};
    return sea;
  }

  struct ComparedField {
    SurfaceField surface;
    TileField tile;
  };

  int matches_exact_sum() {
    CheckLog log("ocean_surface.cascade_surface.matches_exact_sum");
    CudaStream stream;
    os::SeaParameters parameters{};
    os::SeaSurface surface;
    std::vector<Spectrum> h0_per_tile;
    const double t_s = 1000.5;
    if (!stream.create(log) ||
        !support::resolve_surface_parameters(log, commensurate_case(), parameters) ||
        !support::create_surface(log, surface, parameters, stream.get()) ||
        !support::realize_plan(log, parameters, surface.plan(), h0_per_tile)) {
      return log.finish();
    }
    log.note("plan: " + support::describe_plan(surface.plan()));
    const std::vector<ComparedField> fields = {{SurfaceField::elevation, TileField::elevation},
                                               {SurfaceField::slope_x, TileField::slope_x},
                                               {SurfaceField::slope_y, TileField::slope_y},
                                               {SurfaceField::velocity_u, TileField::velocity_u},
                                               {SurfaceField::velocity_v, TileField::velocity_v},
                                               {SurfaceField::velocity_w, TileField::velocity_w}};
    std::uint32_t mask = 0;
    for (const ComparedField& field : fields) {
      mask |= support::surface_bit(field.surface);
    }
    // Multiples of 0.5 m on both axes, negative and positive.
    const curf::GridSpec grid{{-17.5, 40.0}, {1.5, 2.5}, 48, 48};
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
      return log.finish();
    }
    const support::ExactSea exact(parameters, surface.plan(), h0_per_tile, t_s);
    const std::vector<Position> positions = support::grid_positions(grid);
    std::vector<support::LabelValues> exact_values;
    for (const Position& position : positions) {
      exact_values.push_back(exact.evaluate(position[0], position[1]));
    }
    for (const ComparedField& field : fields) {
      double tile_rms_sum = 0.0;
      for (const support::ExactTile& tile : exact.tiles()) {
        support::CompensatedSum power;
        for (const support::ExactBin& bin : tile.bins) {
          power.add(support::modal_power(field.tile, bin, tile.bin_rad_m));
        }
        tile_rms_sum += std::sqrt(power.value());
      }
      double worst = 0.0;
      for (std::size_t point = 0; point < positions.size(); ++point) {
        worst = support::worst_of(worst,
                                  std::abs(host[index_of(field.surface)][point] -
                                           exact_values[point][index_of(field.tile)]));
      }
      log.at_most(support::surface_field_name(field.surface) +
                      ": max |cascade - exact sum| / sum of the tiles' RMS (" +
                      format(tile_rms_sum) + ")",
                  worst / tile_rms_sum,
                  kCascadeSumTolerance);
    }
    return log.finish();
  }

  // ---- Continuity across every tile's period boundary ----

  int seams() {
    CheckLog log("ocean_surface.cascade_surface.seams");
    CudaStream stream;
    os::SeaParameters parameters{};
    os::SeaSurface surface;
    std::vector<Spectrum> h0_per_tile;
    std::vector<support::HostTile> tiles;
    const double t_s = support::kTwoTileTime_s;
    if (!stream.create(log) ||
        !support::resolve_surface_parameters(log, support::two_tile_case(1.0), parameters) ||
        !support::create_surface(log, surface, parameters, stream.get()) ||
        !support::realize_plan(log, parameters, surface.plan(), h0_per_tile) ||
        !support::download_tiles(log,
                                 parameters,
                                 surface.plan(),
                                 h0_per_tile,
                                 t_s,
                                 kAllTileFields,
                                 true,
                                 stream.get(),
                                 tiles)) {
      return log.finish();
    }
    // Pairs (p - offset, p + offset) across x = m L, y = m L and the corners, for every tile.
    std::vector<Position> positions;
    const std::vector<double> sizes = {surface.plan().tiles[0].size_m,
                                       surface.plan().tiles.back().size_m};
    for (const double size_m : sizes) {
      for (const int multiple : {-2, -1, 0, 1, 2, 7}) {
        const double boundary_m = multiple * size_m;
        positions.push_back({boundary_m - kSeamOffset_m, 123.456});
        positions.push_back({boundary_m + kSeamOffset_m, 123.456});
        positions.push_back({-77.7, boundary_m - kSeamOffset_m});
        positions.push_back({-77.7, boundary_m + kSeamOffset_m});
      }
    }
    for (const int first : {-1, 1}) {
      for (const int second : {-1, 1}) {
        const double x_m = first * sizes[0];
        const double y_m = second * sizes[1];
        positions.push_back({x_m - kSeamOffset_m, y_m - kSeamOffset_m});
        positions.push_back({x_m + kSeamOffset_m, y_m + kSeamOffset_m});
      }
    }

    SurfaceOutputs outputs;
    HostOutputs host;
    os::SurfaceStatistics statistics{};
    if (!outputs.allocate(log, positions.size(), kAllSurfaceFields) ||
        !support::evaluate_surface_points(log,
                                          surface,
                                          positions,
                                          std::vector<double>(positions.size(), t_s),
                                          outputs,
                                          statistics,
                                          stream.get(),
                                          host)) {
      return log.finish();
    }
    const ReferenceSurface reference(tiles, kAllTileFields, parameters);
    std::vector<ReferenceSolution> solutions;
    for (const Position& position : positions) {
      solutions.push_back(reference.solve(position[0], position[1], kIterations));
    }
    const SurfaceValues scales = support::field_scales(solutions, parameters);
    support::compare_with_reference(log,
                                    "boundary points",
                                    host,
                                    kAllSurfaceFields,
                                    solutions,
                                    scales,
                                    parameters.choppiness,
                                    kReferenceTolerance,
                                    kMinimumReferenceJacobian);
    // Each pair straddles a boundary 2 mm wide: the GPU's jump may exceed the reference's own
    // change over 2 mm only by the two points' tolerances.
    for (int field = 0; field < kSurfaceFieldTotal; ++field) {
      const SurfaceField which = support::surface_field_at(field);
      double worst = 0.0;
      for (std::size_t pair = 0; pair + 1 < positions.size(); pair += 2) {
        const double weight =
            support::is_geometric(which)
                ? std::min(
                      std::pow(solutions[pair].surface[index_of(SurfaceField::jacobian)], 2),
                      std::pow(solutions[pair + 1].surface[index_of(SurfaceField::jacobian)], 2))
                : 1.0;
        const double jump =
            std::abs(static_cast<double>(host[field][pair + 1]) - host[field][pair]);
        const double reference_jump =
            std::abs(solutions[pair + 1].surface[field] - solutions[pair].surface[field]);
        worst = support::worst_of(worst, (jump - reference_jump) * weight / scales[field]);
      }
      log.at_most(support::surface_field_name(which) +
                      ": max (GPU jump - reference change) across a boundary / scale",
                  worst,
                  2.0 * kReferenceTolerance);
    }
    return log.finish();
  }

  // ---- Autocorrelation at the tile periods ----

  SurfaceCase repetition_case(double choppiness) {
    SurfaceCase sea;
    sea.sea_state = 4;
    sea.direction_deg = 30.0;
    sea.current_x_mps = 0.3;
    sea.seed = 4;
    sea.choppiness = choppiness;
    sea.extent_m = 2000.0;
    sea.spacing_m = 0.25;
    return sea;
  }

  double correlation(const std::vector<float>& first, const std::vector<float>& second) {
    support::CompensatedSum sum_first;
    support::CompensatedSum sum_second;
    for (std::size_t point = 0; point < first.size(); ++point) {
      sum_first.add(first[point]);
      sum_second.add(second[point]);
    }
    const double count = static_cast<double>(first.size());
    const double mean_first = sum_first.value() / count;
    const double mean_second = sum_second.value() / count;
    support::CompensatedSum product;
    support::CompensatedSum square_first;
    support::CompensatedSum square_second;
    for (std::size_t point = 0; point < first.size(); ++point) {
      const double a = first[point] - mean_first;
      const double b = second[point] - mean_second;
      product.add(a * b);
      square_first.add(a * a);
      square_second.add(b * b);
    }
    return product.value() / std::sqrt(square_first.value() * square_second.value());
  }

  // The linear, interpolated field's correlation at a lag: each bin's power |m h~|^2 times its
  // spline power E|G_i|^2 E|G_j|^2, weighted by cos(k . lag) (exactly 1 for the tile whose period
  // it is). Standard error of the window estimate: 2 sum_tiles max(1, L^2 / W^2) sum_k w_k^2 / V^2.
  struct CorrelationPrediction {
    double value = 0.0;
    double standard_error = 0.0;
    std::vector<double> tile_fraction;
  };

  CorrelationPrediction predict_correlation(const support::ExactSea& exact,
                                            TileField field,
                                            const Position& lag_m,
                                            double window_m) {
    const support::UnitQuadrature rule = support::gauss_legendre_unit(kSplinePowerNodes);
    CorrelationPrediction prediction;
    double total = 0.0;
    double covariance = 0.0;
    double spread = 0.0;
    std::vector<double> tile_power;
    for (const support::ExactTile& tile : exact.tiles()) {
      std::vector<double> spline(tile.n);
      for (int index = -tile.n / 2; index < tile.n / 2; ++index) {
        spline[index + tile.n / 2] = support::spline_power(index, tile.n, rule);
      }
      support::CompensatedSum power;
      support::CompensatedSum shifted;
      support::CompensatedSum squares;
      for (const support::ExactBin& bin : tile.bins) {
        const double weight = support::modal_power(field, bin, tile.bin_rad_m) *
                              spline[bin.i + tile.n / 2] * spline[bin.j + tile.n / 2];
        power.add(weight);
        shifted.add(weight * std::cos(tile.bin_rad_m * (bin.i * lag_m[0] + bin.j * lag_m[1])));
        squares.add(weight * weight);
      }
      total += power.value();
      covariance += shifted.value();
      spread += 2.0 * std::max(1.0, (tile.size_m * tile.size_m) / (window_m * window_m)) *
                squares.value();
      tile_power.push_back(power.value());
    }
    prediction.value = covariance / total;
    prediction.standard_error = std::sqrt(spread) / total;
    for (const double power : tile_power) {
      prediction.tile_fraction.push_back(power / total);
    }
    return prediction;
  }

  int repetition() {
    CheckLog log("ocean_surface.cascade_surface.repetition");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    const double t_s = 50.0;
    constexpr std::int32_t kWindowSide = 2048;
    const double spacing_m = 1.0;
    const double window_m = kWindowSide * spacing_m;
    const std::uint32_t mask =
        support::surface_bit(SurfaceField::elevation) | support::surface_bit(SurfaceField::slope_x);
    const std::vector<std::pair<SurfaceField, TileField>> fields = {
        {SurfaceField::elevation, TileField::elevation},
        {SurfaceField::slope_x, TileField::slope_x}};

    os::CascadePlan plan;
    std::vector<os::CascadeTileSpec> tiles_of_plan;
    for (const double choppiness : {0.0, 1.0}) {
      const std::string name = "choppiness " + format(choppiness);
      SurfaceCase sea = repetition_case(choppiness);
      sea.cascade = tiles_of_plan;
      os::SeaParameters parameters{};
      os::SeaSurface surface;
      std::vector<Spectrum> h0_per_tile;
      if (!support::resolve_surface_parameters(log, sea, parameters) ||
          !support::create_surface(log, surface, parameters, stream.get()) ||
          !support::realize_plan(log, parameters, surface.plan(), h0_per_tile)) {
        continue;
      }
      if (tiles_of_plan.empty()) {
        plan = surface.plan();
        tiles_of_plan = support::explicit_tiles(plan);
        log.note("automatic plan, sea state 4, 2 km at 0.25 m: " + support::describe_plan(plan));
      } else {
        log.is_true(name + ": same plan", support::same_plan(surface.plan(), plan));
      }
      const support::ExactSea exact(parameters, plan, h0_per_tile, t_s);

      // Every period lag of a repeating tile (all but the coarsest), and one control lag.
      std::vector<std::pair<std::string, Position>> lags;
      for (std::size_t index = 1; index < plan.tiles.size(); ++index) {
        const double size_m = plan.tiles[index].size_m;
        lags.push_back({"lag L" + std::to_string(index) + " = " + format(size_m, 8) + " m along x",
                        {size_m, 0.0}});
        lags.push_back({"lag L" + std::to_string(index) + " along y", {0.0, size_m}});
      }
      const double control_m = 0.5 * plan.tiles.back().size_m + 3.7;
      lags.push_back({"control lag " + format(control_m, 8) + " m along x", {control_m, 0.0}});

      const curf::GridSpec base{{-1024.0, -1024.0},
                                {spacing_m, spacing_m},
                                kWindowSide,
                                kWindowSide};
      SurfaceOutputs outputs;
      HostOutputs base_values;
      os::SurfaceStatistics statistics{};
      if (!outputs.allocate(log, support::grid_point_count(base), mask) ||
          !support::evaluate_surface_grid(log,
                                          surface,
                                          base,
                                          t_s,
                                          outputs,
                                          statistics,
                                          stream.get(),
                                          base_values)) {
        continue;
      }
      for (std::size_t lag_index = 0; lag_index < lags.size(); ++lag_index) {
        const auto& [lag_name, lag] = lags[lag_index];
        const bool control = lag_index + 1 == lags.size();
        const curf::GridSpec shifted{{base.origin[0] + lag[0], base.origin[1] + lag[1]},
                                     {spacing_m, spacing_m},
                                     kWindowSide,
                                     kWindowSide};
        HostOutputs shifted_values;
        if (!support::evaluate_surface_grid(log,
                                            surface,
                                            shifted,
                                            t_s,
                                            outputs,
                                            statistics,
                                            stream.get(),
                                            shifted_values)) {
          continue;
        }
        for (const auto& [surface_field, tile_field] : fields) {
          const std::string label =
              name + ", " + support::surface_field_name(surface_field) + ", " + lag_name;
          const double measured = correlation(base_values[index_of(surface_field)],
                                              shifted_values[index_of(surface_field)]);
          const CorrelationPrediction prediction =
              predict_correlation(exact, tile_field, lag, window_m);
          std::string fractions;
          for (std::size_t tile = 0; tile < prediction.tile_fraction.size(); ++tile) {
            fractions += (tile == 0 ? "" : ", ") + format(prediction.tile_fraction[tile], 4);
          }
          const double allowance = kZScoreBound * prediction.standard_error + kCorrelationFloor;
          log.note(label + ": correlation " + format(measured, 5) + ", linear prediction " +
                   format(prediction.value, 5) + " (standard error " +
                   format(prediction.standard_error, 3) + "), variance fraction per tile " +
                   fractions);
          if (choppiness == 0.0) {
            log.near_abs(label + ": correlation vs the linear prediction",
                         measured,
                         prediction.value,
                         allowance);
          } else if (!control) {
            log.at_most(label + ": correlation below the threshold (linear prediction + allowance)",
                        measured,
                        prediction.value + allowance);
          }
        }
      }
    }
    return log.finish();
  }

  // ---- The coarse tile covers the scene (host) ----

  struct Scene {
    double extent_m;
    double spacing_m;
  };

  const std::vector<Scene> kScenes = {{2000.0, 0.25}, {10000.0, 0.5}, {20000.0, 1.0}};

  std::string describe_scene(const Scene& scene) {
    return format(scene.extent_m / 1000.0) + " km at " + format(scene.spacing_m) + " m";
  }

  int coarse_no_repeat() {
    CheckLog log("ocean_surface.cascade_surface.coarse_no_repeat");
    for (const int sea_state : {1, 9}) {
      for (const Scene& scene : kScenes) {
        SurfaceCase sea = repetition_case(1.0);
        sea.sea_state = sea_state;
        sea.extent_m = scene.extent_m;
        sea.spacing_m = scene.spacing_m;
        os::SeaParameters parameters{};
        os::CascadePlan plan;
        const std::string name =
            "sea state " + std::to_string(sea_state) + ", " + describe_scene(scene);
        if (!support::resolve_surface_parameters(log, sea, parameters) ||
            !support::quiet_status_ok(log,
                                      name + ": plan_cascade",
                                      os::plan_cascade(parameters, plan)) ||
            plan.tiles.empty()) {
          continue;
        }
        double largest_m = 0.0;
        for (const os::TileBand& tile : plan.tiles) {
          largest_m = std::max(largest_m, tile.size_m);
        }
        log.at_least(
            name + ": coarse period L0 >= scene extent (" + support::describe_plan(plan) + ")",
            plan.tiles.front().size_m,
            scene.extent_m);
        log.is_true(name + ": the coarse tile is the largest",
                    plan.tiles.front().size_m == largest_m);
        log.note(name + ": the finest tile repeats " +
                 format(scene.extent_m / plan.tiles.back().size_m, 4) + " times across the scene");
      }
    }
    return log.finish();
  }

  // ---- Time and device memory per instant ----

  int performance() {
    CheckLog log("ocean_surface.cascade_surface.performance");
    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    constexpr std::int32_t kWindowSide = 2048;
    const double t_s = 120.0;
    const double mebibyte = 1024.0 * 1024.0;
    const std::uint32_t raster_mask = support::surface_bit(SurfaceField::elevation) |
                                      support::surface_bit(SurfaceField::slope_x) |
                                      support::surface_bit(SurfaceField::slope_y);
    for (const Scene& scene : kScenes) {
      const std::string name = "sea state 4, choppiness 1, " + describe_scene(scene);
      SurfaceCase sea = repetition_case(1.0);
      sea.extent_m = scene.extent_m;
      sea.spacing_m = scene.spacing_m;
      os::SeaParameters parameters{};
      if (!support::resolve_surface_parameters(log, sea, parameters)) {
        continue;
      }
      os::SeaSurface surface;
      const std::size_t free_before = support::free_device_bytes();
      const auto create_start = std::chrono::steady_clock::now();
      if (!support::create_surface(log, surface, parameters, stream.get())) {
        continue;
      }
      const double create_s = support::seconds_since(create_start);
      const std::size_t free_created = support::free_device_bytes();
      log.at_least(name + ": coarse period L0 >= scene extent (" +
                       support::describe_plan(surface.plan()) + ")",
                   surface.plan().tiles.front().size_m,
                   scene.extent_m);

      SurfaceOutputs outputs;
      if (!outputs.allocate(log,
                            static_cast<std::size_t>(kWindowSide) * kWindowSide,
                            kAllSurfaceFields)) {
        continue;
      }
      const std::size_t free_outputs = support::free_device_bytes();
      const std::array<float*, kSurfaceFieldTotal> pointers = outputs.table();
      const double origin_m = -0.5 * kWindowSide * scene.spacing_m;
      const curf::GridSpec window{{origin_m, origin_m},
                                  {scene.spacing_m, scene.spacing_m},
                                  kWindowSide,
                                  kWindowSide};

      // One window, all 12 fields: a warm-up, then three instants.
      std::vector<double> window_s;
      bool ok = true;
      for (int run = 0; run < 4 && ok; ++run) {
        os::SurfaceStatistics statistics{};
        const auto start = std::chrono::steady_clock::now();
        ok = support::quiet_status_ok(log,
                                      name + ": evaluate_grid",
                                      surface.evaluate_grid(window,
                                                            t_s + 0.1 * run,
                                                            kAllSurfaceFields,
                                                            pointers.data(),
                                                            &statistics,
                                                            stream.get())) &&
             support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream.get()));
        if (run > 0) {
          window_s.push_back(support::seconds_since(start));
        }
      }
      if (!ok) {
        continue;
      }
      const std::size_t free_evaluated = support::free_device_bytes();
      std::sort(window_s.begin(), window_s.end());

      // The whole scene raster at one instant (elevation and slopes), in windows.
      const auto side = static_cast<std::int64_t>(std::llround(scene.extent_m / scene.spacing_m));
      std::int64_t points = 0;
      std::int64_t folded = 0;
      double largest_residual_m = 0.0;
      const auto raster_start = std::chrono::steady_clock::now();
      for (std::int64_t row = 0; row < side && ok; row += kWindowSide) {
        for (std::int64_t column = 0; column < side && ok; column += kWindowSide) {
          const curf::GridSpec part{
              {-0.5 * scene.extent_m + column * scene.spacing_m,
               -0.5 * scene.extent_m + row * scene.spacing_m},
              {scene.spacing_m, scene.spacing_m},
              static_cast<std::int32_t>(std::min<std::int64_t>(kWindowSide, side - column)),
              static_cast<std::int32_t>(std::min<std::int64_t>(kWindowSide, side - row))};
          os::SurfaceStatistics statistics{};
          // The statistics are read after the stream is idle.
          ok = support::quiet_status_ok(log,
                                        name + ": evaluate_grid (raster window)",
                                        surface.evaluate_grid(part,
                                                              t_s,
                                                              raster_mask,
                                                              pointers.data(),
                                                              &statistics,
                                                              stream.get())) &&
               support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream.get()));
          points += static_cast<std::int64_t>(statistics.point_count);
          folded += static_cast<std::int64_t>(statistics.folded_count);
          largest_residual_m = std::max(largest_residual_m, statistics.max_inversion_residual_m);
        }
      }
      ok = ok && support::cuda_ok(log, "synchronize", cudaStreamSynchronize(stream.get()));
      const double raster_s = support::seconds_since(raster_start);
      if (!ok) {
        continue;
      }

      const double surface_bytes =
          static_cast<double>(free_before) - static_cast<double>(free_created);
      const double evaluate_bytes =
          static_cast<double>(free_outputs) - static_cast<double>(free_evaluated);
      log.note(name + ": plan " + support::describe_plan(surface.plan()));
      log.note(
          name + ": create " + format(create_s, 4) + " s; device memory after create " +
          format(surface_bytes / mebibyte, 5) + " MiB, held after evaluating " +
          format(evaluate_bytes / mebibyte, 5) + " MiB more; 2048^2 outputs (12 fields) " +
          format((static_cast<double>(free_created) - static_cast<double>(free_outputs)) / mebibyte,
                 5) +
          " MiB");
      log.note(name + ": one instant, 2048^2 window, all 12 fields: median " +
               format(window_s[1] * 1e3, 4) + " ms (min " + format(window_s[0] * 1e3, 4) +
               ", max " + format(window_s[2] * 1e3, 4) + ")");
      log.note(name + ": one instant, whole " + std::to_string(side) +
               "^2 raster, elevation and slopes, " + "2048^2 windows: " + format(raster_s, 4) +
               " s (" + format(points / raster_s / 1e6, 4) + " Mpoints/s); folded fraction " +
               format(static_cast<double>(folded) / points) + ", max inversion residual " +
               format(largest_residual_m) + " m");
      log.equal(name + ": raster point_count", points, side * side);
      log.at_most(name + ": create seconds (sanity)", create_s, kCreateSecondsLimit);
      log.at_most(name + ": median window seconds (sanity)", window_s[1], kWindowSecondsLimit);
      log.at_most(name + ": raster seconds (sanity)", raster_s, kRasterSecondsLimit);
      log.at_most(name + ": device bytes held by the surface (sanity)",
                  surface_bytes + std::max(evaluate_bytes, 0.0),
                  kMemoryLimitBytes);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"label_exact_oracle", label_exact_oracle},
      {"matches_exact_sum", matches_exact_sum},
      {"seams", seams},
      {"repetition", repetition},
      {"coarse_no_repeat", coarse_no_repeat},
      {"performance", performance},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_ocean_surface_cascade_surface_test <check>\n";
    return 2;
  }
  return found->second();
}

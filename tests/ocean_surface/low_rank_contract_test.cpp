// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Determinism and the error paths of the low-rank correction.
 *
 * - determinism: bitwise repeatability of the composed surface.
 * - error_paths: invalid ranks, inputs and calls are refused.
 */

#include "low_rank_checks.hpp"

namespace low_rank_checks {

  namespace {

    constexpr double kNodeRelative = 3e-5;  // FP32 surface at nodes, of max |eta1|

    constexpr std::uint32_t kAllSurfaceFields = (1u << os::kSurfaceFieldCount) - 1u;

    // Surface fields after these twelve are labeled by index.
    const char* surface_field_label(int index) {
      constexpr int kNamed = 12;
      if (index >= kNamed) {
        return "a field after the named twelve";
      }
      static const char* const kNames[kNamed] = {"elevation",
                                                 "slope_x",
                                                 "slope_y",
                                                 "normal_x",
                                                 "normal_y",
                                                 "normal_z",
                                                 "displacement_x",
                                                 "displacement_y",
                                                 "velocity_u",
                                                 "velocity_v",
                                                 "velocity_w",
                                                 "jacobian"};
      return kNames[index];
    }

    bool same_fields(const SurfaceHost& first, const SurfaceHost& second, std::uint32_t mask) {
      for (int index = 0; index < os::kSurfaceFieldCount; ++index) {
        if (((mask >> index) & 1u) && !bound::same_bits(first[index], second[index])) {
          return false;
        }
      }
      return true;
    }

    // ======================================================================================
    // determinism and error paths
    // ======================================================================================

    bool automatic_parameters(CheckLog& log,
                              bool second_order,
                              int rank,
                              os::SeaParameters& parameters) {
      os::SeaInputs inputs;
      inputs.sea_state = 4;
      inputs.seed = 3;
      inputs.direction_deg = 30.0;
      inputs.current_mps[0] = 0.3;
      inputs.current_mps[1] = 0.1;
      inputs.choppiness = 1.0;
      inputs.region.extent_m[0] = 600.0;
      inputs.region.extent_m[1] = 600.0;
      inputs.region.spacing_m = 0.5;
      inputs.second_order.enabled = second_order;
      inputs.second_order.rank = rank;
      return support::quiet_status_ok(log,
                                      "resolve_sea_parameters",
                                      os::resolve_sea_parameters(inputs, parameters));
    }

    // Points evaluated in the given order; results returned in the original order.
    bool evaluate_permuted(CheckLog& log,
                           os::SeaSurface& surface,
                           const std::vector<double>& points_xy,
                           const std::vector<double>& times_s,
                           const std::vector<std::size_t>& order,
                           cudaStream_t stream,
                           SurfaceHost& host) {
      std::vector<double> permuted_points;
      std::vector<double> permuted_times;
      for (const std::size_t index : order) {
        permuted_points.push_back(points_xy[2 * index]);
        permuted_points.push_back(points_xy[2 * index + 1]);
        permuted_times.push_back(times_s[index]);
      }
      SurfaceHost permuted;
      if (!evaluate_surface_points(log,
                                   surface,
                                   permuted_points,
                                   permuted_times,
                                   kAllSurfaceFields,
                                   stream,
                                   permuted,
                                   nullptr)) {
        return false;
      }
      for (int field = 0; field < os::kSurfaceFieldCount; ++field) {
        host[field].assign(times_s.size(), 0.0f);
        for (std::size_t position = 0; position < order.size(); ++position) {
          host[field][order[position]] = permuted[field][position];
        }
      }
      return true;
    }

  }  // namespace

  int determinism() {
    CheckLog log("low_rank.determinism");
    CudaStream stream;
    os::SeaParameters parameters{};
    if (!stream.create(log) || !automatic_parameters(log, true, kDefaultRank, parameters)) {
      return log.finish();
    }
    os::SeaSurface first;
    os::SeaSurface second;
    if (!create_surface(log, first, parameters, stream.get()) ||
        !create_surface(log, second, parameters, stream.get())) {
      return log.finish();
    }
    const os::LowRankDiagnostics* first_diagnostics = first.low_rank_diagnostics();
    const os::LowRankDiagnostics* second_diagnostics = second.low_rank_diagnostics();
    if (!log.is_true("low_rank_diagnostics() set on both surfaces",
                     first_diagnostics != nullptr && second_diagnostics != nullptr)) {
      return log.finish();
    }
    log.is_true(
        "two creates give the same expansion (eigenvalues and offset bitwise)",
        same_doubles(first_diagnostics->sum_eigenvalues, second_diagnostics->sum_eigenvalues) &&
            same_doubles(first_diagnostics->difference_eigenvalues,
                         second_diagnostics->difference_eigenvalues) &&
            first_diagnostics->mean_offset_m == second_diagnostics->mean_offset_m);

    const double t_s = 12.5;
    const double later_s = 1.0e6 + 0.25;
    const curf::GridSpec grid{{-96.0, 48.5}, {0.5, 0.5}, 256, 192};
    SurfaceHost one_shot;
    SurfaceHost repeat;
    SurfaceHost other;
    SurfaceHost later;
    SurfaceHost revisited;
    if (!evaluate_surface_grid(log,
                               first,
                               grid,
                               t_s,
                               kAllSurfaceFields,
                               stream.get(),
                               one_shot,
                               nullptr) ||
        !evaluate_surface_grid(log,
                               first,
                               grid,
                               t_s,
                               kAllSurfaceFields,
                               stream.get(),
                               repeat,
                               nullptr) ||
        !evaluate_surface_grid(log,
                               second,
                               grid,
                               t_s,
                               kAllSurfaceFields,
                               stream.get(),
                               other,
                               nullptr) ||
        !evaluate_surface_grid(log,
                               first,
                               grid,
                               later_s,
                               kAllSurfaceFields,
                               stream.get(),
                               later,
                               nullptr) ||
        !evaluate_surface_grid(log,
                               first,
                               grid,
                               t_s,
                               kAllSurfaceFields,
                               stream.get(),
                               revisited,
                               nullptr)) {
      return log.finish();
    }
    log.note("plan: " + std::to_string(first.plan().tiles.size()) +
             " tiles; elevation fingerprint " + std::to_string(bound::fingerprint(one_shot[0])));
    log.is_true("repeat on one surface, all 12 fields bitwise",
                same_fields(one_shot, repeat, kAllSurfaceFields));
    log.is_true("a second surface, all 12 fields bitwise",
                same_fields(one_shot, other, kAllSurfaceFields));
    log.is_true("after another time, all 12 fields bitwise",
                same_fields(one_shot, revisited, kAllSurfaceFields));

    // Window splits: 2 x 2 windows, and rows split 1 + 95 + 96.
    auto window_matches = [&](const curf::GridSpec& window, int first_column, int first_row) {
      SurfaceHost part;
      if (!evaluate_surface_grid(log,
                                 first,
                                 window,
                                 t_s,
                                 kAllSurfaceFields,
                                 stream.get(),
                                 part,
                                 nullptr)) {
        return false;
      }
      bool same = true;
      for (int field = 0; field < os::kSurfaceFieldCount; ++field) {
        for (int row = 0; row < window.ny; ++row) {
          const float* expected = one_shot[field].data() +
                                  static_cast<std::size_t>(first_row + row) * grid.nx +
                                  first_column;
          const float* measured = part[field].data() + static_cast<std::size_t>(row) * window.nx;
          same = same && std::memcmp(expected, measured, window.nx * sizeof(float)) == 0;
        }
      }
      return same;
    };
    bool quadrants = true;
    for (int window_y = 0; window_y < 2; ++window_y) {
      for (int window_x = 0; window_x < 2; ++window_x) {
        const curf::GridSpec window{
            {grid.origin[0] + 64.0 * window_x, grid.origin[1] + 48.0 * window_y},
            {0.5, 0.5},
            128,
            96};
        quadrants = window_matches(window, 128 * window_x, 96 * window_y) && quadrants;
      }
    }
    log.is_true("windowed (2 x 2) equals one-shot, all 12 fields bitwise", quadrants);
    const std::array<std::pair<int, int>, 3> row_splits{std::pair<int, int>{0, 1},
                                                        std::pair<int, int>{1, 95},
                                                        std::pair<int, int>{96, 96}};
    bool rows = true;
    for (const auto& [first_row, row_count] : row_splits) {
      const curf::GridSpec window{{grid.origin[0], grid.origin[1] + 0.5 * first_row},
                                  {0.5, 0.5},
                                  grid.nx,
                                  row_count};
      rows = window_matches(window, 0, first_row) && rows;
    }
    log.is_true("rows split 1 + 95 + 96 equal one-shot, all 12 fields bitwise", rows);

    // Points at the grid nodes, half at each time, against the grids.
    std::vector<double> points_xy;
    std::vector<double> times_s;
    for (int row = 0; row < grid.ny; ++row) {
      for (int column = 0; column < grid.nx; ++column) {
        points_xy.push_back(grid.origin[0] + column * grid.spacing[0]);
        points_xy.push_back(grid.origin[1] + row * grid.spacing[1]);
        times_s.push_back((row + column) % 2 == 0 ? t_s : later_s);
      }
    }
    SurfaceHost points;
    if (!evaluate_surface_points(log,
                                 first,
                                 points_xy,
                                 times_s,
                                 kAllSurfaceFields,
                                 stream.get(),
                                 points,
                                 nullptr)) {
      return log.finish();
    }
    bool points_same = true;
    for (int field = 0; field < os::kSurfaceFieldCount; ++field) {
      for (std::size_t index = 0; index < times_s.size(); ++index) {
        const float expected = times_s[index] == t_s ? one_shot[field][index] : later[field][index];
        points_same =
            points_same && std::memcmp(&expected, &points[field][index], sizeof(float)) == 0;
      }
    }
    log.is_true(
        "evaluate_points at two interleaved times equals evaluate_grid at the nodes, "
        "all 12 fields bitwise",
        points_same);

    // Batches: three calls of a third each.
    {
      const std::size_t total = times_s.size();
      const std::array<std::size_t, 4> edges{0, total / 3, 2 * total / 3, total};
      bool batches_same = true;
      for (std::size_t batch = 0; batch < 3; ++batch) {
        const std::vector<double> batch_points(points_xy.begin() + 2 * edges[batch],
                                               points_xy.begin() + 2 * edges[batch + 1]);
        const std::vector<double> batch_times(times_s.begin() + edges[batch],
                                              times_s.begin() + edges[batch + 1]);
        SurfaceHost part;
        if (!evaluate_surface_points(log,
                                     first,
                                     batch_points,
                                     batch_times,
                                     kAllSurfaceFields,
                                     stream.get(),
                                     part,
                                     nullptr)) {
          return log.finish();
        }
        for (int field = 0; field < os::kSurfaceFieldCount; ++field) {
          batches_same =
              batches_same && std::memcmp(points[field].data() + edges[batch],
                                          part[field].data(),
                                          (edges[batch + 1] - edges[batch]) * sizeof(float)) == 0;
        }
      }
      log.is_true("points in three batches equal one call, all 12 fields bitwise", batches_same);
    }

    // Time-group order: the later time first, then all points in reverse order.
    {
      std::vector<std::size_t> later_first;
      for (std::size_t index = 0; index < times_s.size(); ++index) {
        if (times_s[index] == later_s) {
          later_first.push_back(index);
        }
      }
      for (std::size_t index = 0; index < times_s.size(); ++index) {
        if (times_s[index] == t_s) {
          later_first.push_back(index);
        }
      }
      std::vector<std::size_t> reversed(times_s.size());
      for (std::size_t index = 0; index < reversed.size(); ++index) {
        reversed[index] = reversed.size() - 1 - index;
      }
      SurfaceHost grouped;
      SurfaceHost backward;
      if (!evaluate_permuted(log, first, points_xy, times_s, later_first, stream.get(), grouped) ||
          !evaluate_permuted(log, first, points_xy, times_s, reversed, stream.get(), backward)) {
        return log.finish();
      }
      log.is_true(
          "points grouped later time first equal one interleaved call, all 12 fields "
          "bitwise",
          same_fields(points, grouped, kAllSurfaceFields));
      log.is_true("points in reverse order equal one call, all 12 fields bitwise",
                  same_fields(points, backward, kAllSurfaceFields));
    }

    // Single-point calls.
    {
      bool singles_same = true;
      for (const std::size_t index : {std::size_t{0},
                                      std::size_t{1},
                                      std::size_t{4097},
                                      std::size_t{20000},
                                      times_s.size() - 1}) {
        SurfaceHost single;
        if (!evaluate_surface_points(log,
                                     first,
                                     {points_xy[2 * index], points_xy[2 * index + 1]},
                                     {times_s[index]},
                                     kAllSurfaceFields,
                                     stream.get(),
                                     single,
                                     nullptr)) {
          return log.finish();
        }
        for (int field = 0; field < os::kSurfaceFieldCount; ++field) {
          singles_same =
              singles_same &&
              std::memcmp(&points[field][index], single[field].data(), sizeof(float)) == 0;
        }
      }
      log.is_true("single-point calls equal one call, all 12 fields bitwise", singles_same);
    }
    return log.finish();
  }

  int error_paths() {
    CheckLog log("low_rank.error_paths");

    // resolve_sea_parameters: rank in 1..64.
    for (const int rank : {0, 65}) {
      os::SeaInputs inputs;
      inputs.second_order.rank = rank;
      os::SeaParameters parameters{};
      log.status_code("resolve_sea_parameters rejects second_order.rank " + std::to_string(rank),
                      os::resolve_sea_parameters(inputs, parameters),
                      curf::StatusCode::invalid_argument);
    }
    for (const int rank : {1, 64}) {
      os::SeaInputs inputs;
      inputs.second_order.rank = rank;
      os::SeaParameters parameters{};
      log.status_ok("resolve_sea_parameters accepts second_order.rank " + std::to_string(rank),
                    os::resolve_sea_parameters(inputs, parameters));
    }

    CudaStream stream;
    if (!stream.create(log)) {
      return log.finish();
    }
    os::SeaParameters on_parameters{};
    os::SeaParameters off_parameters{};
    os::SeaParameters off_other_parameters{};
    if (!automatic_parameters(log, true, kDefaultRank, on_parameters) ||
        !automatic_parameters(log, false, kDefaultRank, off_parameters) ||
        !automatic_parameters(log, false, kMaxRank, off_other_parameters)) {
      return log.finish();
    }
    os::SeaSurface on;
    os::SeaSurface off;
    os::SeaSurface off_other;
    if (!create_surface(log, on, on_parameters, stream.get()) ||
        !create_surface(log, off, off_parameters, stream.get()) ||
        !create_surface(log, off_other, off_other_parameters, stream.get())) {
      return log.finish();
    }
    log.is_true("second order off: low_rank_diagnostics() is null",
                off.low_rank_diagnostics() == nullptr);
    log.is_true("second order off: SecondOrderReport enabled false",
                !off.second_order_report().enabled);
    const os::LowRankDiagnostics* diagnostics = on.low_rank_diagnostics();
    if (log.is_true("second order on: low_rank_diagnostics() is set", diagnostics != nullptr)) {
      const os::SecondOrderReport report = on.second_order_report();
      log.is_true("second order on: SecondOrderReport enabled", report.enabled);
      log.equal("SecondOrderReport rank", report.rank, kDefaultRank);
      log.equal("SecondOrderReport node_count equals the diagnostics'",
                report.node_count,
                diagnostics->node_count);
      log.same("SecondOrderReport mean_offset_m equals the diagnostics'",
               report.mean_offset_m,
               diagnostics->mean_offset_m);
    }
    const curf::GridSpec grid{{-96.0, 48.5}, {0.5, 0.5}, 256, 192};
    SurfaceHost on_fields;
    SurfaceHost off_fields;
    SurfaceHost off_other_fields;
    if (!evaluate_surface_grid(log,
                               on,
                               grid,
                               12.5,
                               kAllSurfaceFields,
                               stream.get(),
                               on_fields,
                               nullptr) ||
        !evaluate_surface_grid(log,
                               off,
                               grid,
                               12.5,
                               kAllSurfaceFields,
                               stream.get(),
                               off_fields,
                               nullptr) ||
        !evaluate_surface_grid(log,
                               off_other,
                               grid,
                               12.5,
                               kAllSurfaceFields,
                               stream.get(),
                               off_other_fields,
                               nullptr)) {
      return log.finish();
    }
    log.note("off elevation fingerprint " + std::to_string(bound::fingerprint(off_fields[0])) +
             " (" + std::to_string(off.plan().tiles.size()) + " tiles)");
    log.is_true("off: second_order.rank has no effect, all 12 fields bitwise",
                same_fields(off_fields, off_other_fields, kAllSurfaceFields));
    const std::uint32_t first_order_fields =
        surface_bit(os::SurfaceField::displacement_x) |
        surface_bit(os::SurfaceField::displacement_y) | surface_bit(os::SurfaceField::velocity_u) |
        surface_bit(os::SurfaceField::velocity_v) | surface_bit(os::SurfaceField::velocity_w) |
        surface_bit(os::SurfaceField::jacobian);
    for (int index = 0; index < os::kSurfaceFieldCount; ++index) {
      if ((first_order_fields >> index) & 1u) {
        log.is_true(std::string("on vs off: ") + surface_field_label(index) +
                        " bitwise (the correction changes only z, its slopes and normals)",
                    bound::same_bits(on_fields[index], off_fields[index]));
      }
    }
    log.is_true("on vs off: elevation differs", !bound::same_bits(on_fields[0], off_fields[0]));

    // Off on one tile at c = 0: the first-order surface at the nodes.
    SingleTileCase sea_case;
    sea_case.sea_state = 4;
    sea_case.seed = 5;
    sea_case.n = 256;
    sea_case.k_max_over_peak = 2.0;
    sea_case.choppiness = 0.0;
    sea_case.second_order = false;
    RealizedSea sea;
    if (!realize(log, sea_case, sea)) {
      return log.finish();
    }
    const double t_s = 77.7;
    os::SeaSurface tile_off;
    SurfaceHost tile_fields;
    if (!create_surface(log, tile_off, sea.sea.parameters, stream.get()) ||
        !evaluate_surface_grid(log,
                               tile_off,
                               period_grid(sea.sea.tile, sea.sea.tile.n),
                               t_s,
                               kElevationAndSlopes,
                               stream.get(),
                               tile_fields,
                               nullptr)) {
      return log.finish();
    }
    static const char* const kNames[3] = {"elevation", "slope_x", "slope_y"};
    for (int field = 0; field < 3; ++field) {
      std::vector<double> eta1 = bound::free_field_on_nodes(sea.modes,
                                                            sea.sea.parameters.current_mps,
                                                            t_s,
                                                            sea.sea.tile.n,
                                                            field);
      if (field == 0) {
        for (double& value : eta1) {
          value += sea.sea.parameters.mean_level_m;
        }
      }
      log.at_most(
          std::string("off, one tile, c 0, nodes: ") + kNames[field] + " vs eta1 (of max |eta1|)",
          support::largest_difference(tile_fields[field], eta1) / max_abs(eta1),
          kNodeRelative);
    }

    // LowRankCorrection: bad h0, plan or rank, and the hook before create.
    {
      os::LowRankCorrection uncreated;
      std::vector<double> out;
      const std::vector<std::array<double, 2>> probe{std::array<double, 2>{0.1, 0.0}};
      log.is_true(
          "expansion_at before create fails",
          uncreated.expansion_at(probe, true, out, stream.get()).code != curf::StatusCode::ok);
      const std::vector<Spectrum> h0_per_tile{sea.h0};
      os::LowRankCorrection correction;
      Spectrum short_h0(sea.h0.begin(), sea.h0.end() - 1);
      log.status_code("create with an h0 of the wrong size",
                      correction.create(sea.sea.parameters, sea.plan, {short_h0}, stream.get()),
                      curf::StatusCode::invalid_argument);
      log.status_code(
          "create with h0 for two tiles of a one-tile plan",
          correction.create(sea.sea.parameters, sea.plan, {sea.h0, sea.h0}, stream.get()),
          curf::StatusCode::invalid_argument);
      for (const int rank : {0, 65}) {
        os::SeaParameters parameters = sea.sea.parameters;
        parameters.second_order.rank = rank;
        log.status_code("create with rank " + std::to_string(rank),
                        correction.create(parameters, sea.plan, h0_per_tile, stream.get()),
                        curf::StatusCode::invalid_argument);
      }
    }
    return log.finish();
  }

}  // namespace low_rank_checks

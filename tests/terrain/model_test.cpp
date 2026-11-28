// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Contract and sampling checks of curf.terrain.surface: the registration and fields, the
// schema refusals, sample() and grid() against an FP64 host evaluation of the exported layers,
// column packing, static time, NaN rows for invalid device inputs and points outside the
// rectangle, capacity and shape errors, spectral_moments not_supported, and graph capture of
// sample() with no host work. The model is made by the built plug-in's registered factory from
// YAML.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <limits>
#include <string>
#include <vector>

#include "device_support.hpp"
#include "host_numerics.hpp"
#include "layer_reference.hpp"

namespace {

  using namespace terrain_test;

  constexpr double kSwitchMarginCells = 0.01;  // points kept this far from switch lines
  constexpr double kFirstTime_s = 0.0;
  constexpr double kSecondTime_s = 3600.5;

  // The provided fields, each alone.
  constexpr std::array<std::uint32_t, 7> kFieldBits{kBitElevation,
                                                    kBitSlope,
                                                    kBitWetness,
                                                    kBitLandCover,
                                                    kBitCanopy,
                                                    kBitSoilRoughness,
                                                    kBitRowDirection};

  // Bits the terrain does not provide.
  const std::vector<std::uint32_t> kUnprovidedBits{curf::kEnvOrbitalVelocity,
                                                   curf::kEnvWindVelocity,
                                                   curf::kEnvRainRate,
                                                   curf::kEnvDisplacement,
                                                   curf::kEnvJacobian,
                                                   curf::kEnvVelocityDivergence,
                                                   1u << 13,
                                                   1u << 31};

  // A prepared contract scene with its exported layers on the host.
  struct PreparedScene {
    ModelSetup setup;
    CreatedModel model;
    HostLayers layers;
    std::filesystem::path directory;
  };

  bool prepare_contract_scene(CheckLog& log,
                              PreparedScene& scene,
                              const std::string& name,
                              const curf::EnvSampleCapacity& capacity) {
    scene.directory = fresh_directory(name);
    TerrainScene parameters = contract_scene();
    parameters.layers_export = scene.directory.string();
    return start(log, scene.setup) && create_prepared(log, scene.setup, parameters, scene.model) &&
           read_layers(log, scene.directory, scene.layers) &&
           reserve_samples(log, *scene.model.environment(), scene.setup.runtime, capacity);
  }

  // `count` points uniform inside the rectangle, each >= kSwitchMarginCells from every
  // nearest-cell and stencil switch line, relative to an anchor with bits below a float ulp.
  PointQuery inside_points(const LayerGrid& grid, int count, std::uint64_t seed) {
    PointQuery query;
    query.anchor = {(grid.x0 + 0.5 * grid.nx * grid.spacing + 0x1p-18),
                    (grid.y0 + 0.5 * grid.ny * grid.spacing - 0x1p-18),
                    0.0};
    const Point anchor{query.anchor[0], query.anchor[1]};
    SplitMix64 numbers(seed);
    while (static_cast<int>(query.points.size()) < count) {
      const double x = grid.x0 + numbers.uniform() * grid.nx * grid.spacing;
      const double y = grid.y0 + numbers.uniform() * grid.ny * grid.spacing;
      const std::array<float, 3> relative{static_cast<float>(x - anchor.x),
                                          static_cast<float>(y - anchor.y),
                                          static_cast<float>(numbers.uniform() * 50.0)};
      const double ax = anchor.x + relative[0];
      const double ay = anchor.y + relative[1];
      if (!inside_rectangle(grid, ax, ay) ||
          switch_margin_cells(grid, ax, ay) < kSwitchMarginCells) {
        continue;
      }
      query.points.push_back(relative);
    }
    return query;
  }

  // Appends `count` points outside the rectangle by 0.1 to 50 m.
  void add_outside_points(PointQuery& query, const LayerGrid& grid, int count, std::uint64_t seed) {
    SplitMix64 numbers(seed);
    const Point anchor{query.anchor[0], query.anchor[1]};
    const double width = grid.nx * grid.spacing;
    const double height = grid.ny * grid.spacing;
    for (int k = 0; k < count; ++k) {
      const double gap = 0.1 + 49.9 * numbers.uniform();
      double x = grid.x0 + numbers.uniform() * width;
      double y = grid.y0 + numbers.uniform() * height;
      switch (k % 4) {
        case 0:
          x = grid.x0 - gap;
          break;
        case 1:
          x = grid.x0 + width + gap;
          break;
        case 2:
          y = grid.y0 - gap;
          break;
        default:
          y = grid.y0 + height + gap;
      }
      query.points.push_back(
          {static_cast<float>(x - anchor.x), static_cast<float>(y - anchor.y), 0.0F});
    }
  }

  void alternate_times(PointQuery& query) {
    query.times_s = {kFirstTime_s, kSecondTime_s};
    query.time_index.clear();
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      query.time_index.push_back(static_cast<std::uint32_t>(point % 2));
    }
  }

  // Compares out [N, K] of `mask` with the FP64 reference row by row; slope near the border is
  // only required finite. Prints per-field failure counts and the largest error / tolerance.
  void compare_with_reference(CheckLog& log,
                              const std::string& what,
                              const HostLayers& layers,
                              std::uint32_t mask,
                              const std::vector<Point>& positions,
                              const std::vector<float>& measured,
                              bool candidates_near_switch) {
    const int columns = terrain_columns(mask);
    const LayerGrid& grid = layers.grid();
    std::vector<std::int64_t> failures(static_cast<std::size_t>(columns), 0);
    std::vector<double> worst(static_cast<std::size_t>(columns), 0.0);
    const int slope_column = terrain_column_of(mask, kBitSlope);
    for (std::size_t point = 0; point < positions.size(); ++point) {
      const Point& p = positions[point];
      const std::vector<Expected> row = expected_row(layers, mask, p.x, p.y);
      std::vector<std::vector<Expected>> alternatives;
      if (candidates_near_switch && inside_rectangle(grid, p.x, p.y) &&
          switch_margin_cells(grid, p.x, p.y) < kSwitchMarginCells) {
        const double offset = 2.0 * kSwitchMarginCells * grid.spacing;
        for (const auto& [dx, dy] : std::array<std::pair<double, double>, 4>{
                 {{offset, 0.0}, {-offset, 0.0}, {0.0, offset}, {0.0, -offset}}}) {
          alternatives.push_back(expected_row(layers, mask, p.x + dx, p.y + dy));
        }
      }
      for (int column = 0; column < columns; ++column) {
        const float value = measured[point * columns + column];
        const bool is_slope =
            slope_column >= 0 && (column == slope_column || column == slope_column + 1);
        bool pass = false;
        if (is_slope && inside_rectangle(grid, p.x, p.y) && near_border(grid, p.x, p.y)) {
          pass = std::isfinite(value);
        } else {
          pass = row[column].accepts(value);
          for (const auto& alternative : alternatives) {
            pass = pass || alternative[column].accepts(value);
          }
          if (!row[column].exact && std::isfinite(row[column].value) &&
              row[column].tolerance > 0.0) {
            worst[column] = std::max(worst[column],
                                     std::abs(value - row[column].value) / row[column].tolerance);
          }
        }
        failures[column] += pass ? 0 : 1;
      }
    }
    for (int column = 0; column < columns; ++column) {
      log.equal(what + ": column " + std::to_string(column) + " values outside the reference",
                failures[column],
                0);
      if (worst[column] > 0.0) {
        log.note(what + ": column " + std::to_string(column) + " largest error / tolerance " +
                 format(worst[column]));
      }
    }
  }

  std::vector<Point> positions_of(const PointQuery& query) {
    std::vector<Point> positions;
    for (std::size_t point = 0; point < query.points.size(); ++point) {
      positions.push_back(query.position(point));
    }
    return positions;
  }

  // ======================================================================================
  // factory: registration, info(), fields(), and the valid configurations
  // ======================================================================================

  int factory() {
    CheckLog log("terrain.model.factory");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const curf::ModelInfo& registered = setup.plugin.registration().info;
    log.is_true("registered type name",
                std::strcmp(registered.type_name, kSurfaceModelName) == 0,
                registered.type_name);
    log.is_true("registered interface IEnvironmentModel 1.0",
                std::strcmp(registered.interface_id, "IEnvironmentModel") == 0 &&
                    registered.interface_major == 1 && registered.interface_minor == 0,
                registered.interface_id);
    log.equal("registered capabilities", registered.capabilities, kTerrainFields);

    struct ValidCase {
      std::string name;
      std::string yaml;
      bool prepare;
    };
    std::vector<ValidCase> cases{{"empty params (defaults)", "{}\n", false}};
    for (const char* preset : {"flat_farmland", "rolling_mixed", "hilly_forest"}) {
      cases.push_back(
          {std::string("preset ") + preset, std::string("preset: ") + preset + "\n", false});
    }
    cases.push_back({"the contract scene", scene_yaml(contract_scene()), true});
    for (const ValidCase& valid : cases) {
      CreatedModel model;
      if (!create_model(log, setup, valid.yaml, model)) {
        continue;
      }
      const curf::ModelInfo info = model.handle.object->info();
      log.is_true(valid.name + ": info() matches the registration",
                  std::strcmp(info.type_name, registered.type_name) == 0 &&
                      std::strcmp(info.interface_id, registered.interface_id) == 0 &&
                      info.capabilities == registered.capabilities);
      log.equal(valid.name + ": fields()", model.environment()->fields(), kTerrainFields);
      if (valid.prepare) {
        log.status_ok(valid.name + ": prepare",
                      model.handle.object->prepare(setup.runtime.run_context()));
      }
    }
    return log.finish();
  }

  // ======================================================================================
  // schema_refusals: each case refused at normalization or by the factory; edges accepted
  // ======================================================================================

  int schema_refusals() {
    CheckLog log("terrain.model.schema_refusals");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    struct Case {
      std::string name;
      TerrainScene scene;
      bool accepted;
    };
    std::vector<Case> cases;
    const auto with = [&](const std::string& name, bool accepted, auto&& change) {
      TerrainScene scene = contract_scene();
      change(scene);
      cases.push_back({name, scene, accepted});
    };
    // Extent: each side 1..2000 m, and a whole number of cells.
    with("extent 2000.5 x 100", false, [](TerrainScene& s) { s.extent_m = {2000.5, 100.0}; });
    with("extent 100 x 2000.5", false, [](TerrainScene& s) { s.extent_m = {100.0, 2000.5}; });
    with("extent 0.5 x 100", false, [](TerrainScene& s) { s.extent_m = {0.5, 100.0}; });
    with("extent 0 x 100", false, [](TerrainScene& s) { s.extent_m = {0.0, 100.0}; });
    with("extent -100 x 100", false, [](TerrainScene& s) { s.extent_m = {-100.0, 100.0}; });
    with("extent 100.25 x 100 at 0.5 m (not whole cells)", false, [](TerrainScene& s) {
      s.extent_m = {100.25, 100.0};
    });
    with("extent 2000 x 2000 (edge)", true, [](TerrainScene& s) { s.extent_m = {2000.0, 2000.0}; });
    with("extent 1 x 1 (edge)", true, [](TerrainScene& s) { s.extent_m = {1.0, 1.0}; });
    // Spacing 0.25..1 m.
    with("spacing 0.24", false, [](TerrainScene& s) {
      s.spacing_m = 0.24;
      s.extent_m = {120.0, 120.0};
    });
    with("spacing 1.01", false, [](TerrainScene& s) {
      s.spacing_m = 1.01;
      s.extent_m = {101.0, 101.0};
    });
    with("spacing 0", false, [](TerrainScene& s) { s.spacing_m = 0.0; });
    with("spacing 0.25 (edge)", true, [](TerrainScene& s) { s.spacing_m = 0.25; });
    with("spacing 1.0 (edge)", true, [](TerrainScene& s) { s.spacing_m = 1.0; });
    // Fractions: refused when |sum - 1| > 1e-6, or any fraction outside [0, 1].
    with("fractions sum 1 + 2e-6", false, [](TerrainScene& s) { (*s.fractions)[7] += 2e-6; });
    with("fractions sum 1 - 2e-6", false, [](TerrainScene& s) { (*s.fractions)[7] -= 2e-6; });
    with("fractions sum 1 + 5e-7 (accepted)", true, [](TerrainScene& s) {
      (*s.fractions)[7] += 5e-7;
    });
    with("a negative fraction", false, [](TerrainScene& s) {
      (*s.fractions)[0] = -0.01;
      (*s.fractions)[1] += 0.01;
    });
    with("a fraction above 1", false, [](TerrainScene& s) {
      *s.fractions = ClassFractions{1.5, -0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};
    });
    // Soil inputs inside the soil prior (refused outside, never clamped): mv 0.09..0.31,
    // s 0.0025..0.029 m, l 0.013..0.097 m.
    with("moisture_mean 0.0899", false, [](TerrainScene& s) { s.moisture_mean = 0.0899; });
    with("moisture_mean 0.3101", false, [](TerrainScene& s) { s.moisture_mean = 0.3101; });
    with("moisture_mean 0.09 (edge)", true, [](TerrainScene& s) { s.moisture_mean = 0.09; });
    with("moisture_mean 0.31 (edge)", true, [](TerrainScene& s) { s.moisture_mean = 0.31; });
    with("rms_height_m [0.0024, 0.02]", false, [](TerrainScene& s) {
      s.rms_height_m = std::array<double, 2>{0.0024, 0.02};
    });
    with("rms_height_m [0.005, 0.0291]", false, [](TerrainScene& s) {
      s.rms_height_m = std::array<double, 2>{0.005, 0.0291};
    });
    with("rms_height_m [0.02, 0.005] (low above high)", false, [](TerrainScene& s) {
      s.rms_height_m = std::array<double, 2>{0.02, 0.005};
    });
    with("rms_height_m [0.0025, 0.029] (edges)", true, [](TerrainScene& s) {
      s.rms_height_m = std::array<double, 2>{0.0025, 0.029};
    });
    with("correlation_length_m [0.0129, 0.05]", false, [](TerrainScene& s) {
      s.correlation_length_m = std::array<double, 2>{0.0129, 0.05};
    });
    with("correlation_length_m [0.02, 0.0971]", false, [](TerrainScene& s) {
      s.correlation_length_m = std::array<double, 2>{0.02, 0.0971};
    });
    with("correlation_length_m [0.013, 0.097] (edges)", true, [](TerrainScene& s) {
      s.correlation_length_m = std::array<double, 2>{0.013, 0.097};
    });
    // Strengths in [0, 1].
    with("valley_wetness -0.1", false, [](TerrainScene& s) { s.valley_wetness = -0.1; });
    with("valley_wetness 1.1", false, [](TerrainScene& s) { s.valley_wetness = 1.1; });
    with("forest_clumping 1.5", false, [](TerrainScene& s) { s.forest_clumping = 1.5; });
    with("terrain_preference -0.5", false, [](TerrainScene& s) { s.terrain_preference = -0.5; });
    with("hedgerow gap_fraction 1.2", false, [](TerrainScene& s) {
      s.hedgerow_gap_fraction = 1.2;
    });
    // Positive sizes and counts.
    with("elevation_range_m 0", false, [](TerrainScene& s) { s.elevation_range_m = 0.0; });
    with("elevation_range_m -5", false, [](TerrainScene& s) { s.elevation_range_m = -5.0; });
    with("parcel_size_m 0", false, [](TerrainScene& s) { s.parcel_size_m = 0.0; });
    with("isolated_trees_per_km2 -1", false, [](TerrainScene& s) {
      s.isolated_trees_per_km2 = -1.0;
    });
    with("stand_spacing 0", false, [](TerrainScene& s) { s.stand_spacing = 0.0; });
    with("height_correlation_m 0", false, [](TerrainScene& s) { s.height_correlation_m = 0.0; });
    // Templates: crown_scale in [0.5, 2.5]; foliage spreads in [0, 10] dB; clump
    // lattice in [0.25, 10] m.
    with("crown_scale 0.49", false, [](TerrainScene& s) { s.crown_scale = 0.49; });
    with("crown_scale 2.51", false, [](TerrainScene& s) { s.crown_scale = 2.51; });
    with("crown_scale 0.5 (edge)", true, [](TerrainScene& s) { s.crown_scale = 0.5; });
    with("crown_scale 2.5 (edge)", true, [](TerrainScene& s) { s.crown_scale = 2.5; });
    with("foliage tree_db -0.1", false, [](TerrainScene& s) { s.tree_db = -0.1; });
    with("foliage tree_db 10.1", false, [](TerrainScene& s) { s.tree_db = 10.1; });
    with("foliage clump_db -0.1", false, [](TerrainScene& s) { s.clump_db = -0.1; });
    with("foliage clump_db 10.1", false, [](TerrainScene& s) { s.clump_db = 10.1; });
    with("foliage tree_db 0, clump_db 10 (edges)", true, [](TerrainScene& s) {
      s.tree_db = 0.0;
      s.clump_db = 10.0;
    });
    with("foliage clump_scale_m 0.24", false, [](TerrainScene& s) { s.clump_scale_m = 0.24; });
    with("foliage clump_scale_m 10.1", false, [](TerrainScene& s) { s.clump_scale_m = 10.1; });
    with("foliage clump_scale_m 0", false, [](TerrainScene& s) { s.clump_scale_m = 0.0; });
    with("foliage clump_scale_m 0.25 (edge)", true, [](TerrainScene& s) {
      s.clump_scale_m = 0.25;
    });
    with("foliage clump_scale_m 10 (edge)", true, [](TerrainScene& s) { s.clump_scale_m = 10.0; });
    // A user beta below 4 is accepted (the model warns).
    with("roughness 3.5 (beta < 4, accepted with a warning)", true, [](TerrainScene& s) {
      s.roughness = 3.5;
      s.rolloff_length_m = 500.0;
    });
    // Names.
    with("preset mountains", false, [](TerrainScene& s) { s.preset = "mountains"; });
    with("style alpine", false, [](TerrainScene& s) { s.style = "alpine"; });

    for (const Case& refusal : cases) {
      CreatedModel model;
      const CreateOutcome outcome = setup.plugin.create(scene_yaml(refusal.scene), model);
      if (refusal.accepted) {
        log.is_true(refusal.name + ": accepted", outcome.created(), outcome.detail());
      } else {
        log.is_true(refusal.name + ": refused",
                    !outcome.created(),
                    outcome.normalized ? "at the factory" : "at normalization");
      }
    }
    // An unknown key is refused by the schema.
    {
      CreatedModel model;
      const CreateOutcome outcome =
          setup.plugin.create(scene_yaml(contract_scene()) + "bogus_key: 1\n", model);
      log.is_true("unknown top-level key refused", !outcome.created());
    }
    {
      CreatedModel model;
      const CreateOutcome outcome = setup.plugin.create(
          scene_yaml(contract_scene()) + "templates: {foliage_variation: {bogus_db: 1.0}}\n",
          model);
      log.is_true("unknown templates.foliage_variation key refused", !outcome.created());
    }
    // A missing import directory is refused at create or prepare.
    {
      TerrainScene scene = contract_scene();
      scene.layers_import =
          (std::filesystem::current_path() / "terrain_test_output" / "no_such_directory").string();
      CreatedModel model;
      const CreateOutcome outcome = setup.plugin.create(scene_yaml(scene), model);
      const bool refused = !outcome.created() ||
                           !curf::is_ok(model.handle.object->prepare(setup.runtime.run_context()));
      log.is_true("missing layers_import directory refused at create or prepare", refused);
    }
    return log.finish();
  }

  // ======================================================================================
  // node_values: grid() and sample() at layer cell centers return the stored values bitwise
  // ======================================================================================

  int node_values() {
    CheckLog log("terrain.model.node_values");
    PreparedScene scene;
    const std::int64_t capacity = 512 * 384;
    if (!prepare_contract_scene(log, scene, "node_values", {capacity, 2, kTerrainFields})) {
      return log.finish();
    }
    const LayerGrid& grid = scene.layers.grid();
    // Every cell center but the last column and row (whose clamped stencil weight is 1 on the
    // neighbor's side, where a lerp form need not be exact).
    curf::GridSpec spec{};
    spec.origin[0] = grid.x0 + 0.5 * grid.spacing;
    spec.origin[1] = grid.y0 + 0.5 * grid.spacing;
    spec.spacing[0] = grid.spacing;
    spec.spacing[1] = grid.spacing;
    spec.nx = grid.nx - 1;
    spec.ny = grid.ny - 1;

    // sample() of the same centers, anchor 0, binary-exact float offsets.
    PointQuery query;
    query.anchor = {0.0, 0.0, 0.0};
    for (int j = 0; j < spec.ny; ++j) {
      for (int i = 0; i < spec.nx; ++i) {
        query.points.push_back({static_cast<float>(spec.origin[0] + i * grid.spacing),
                                static_cast<float>(spec.origin[1] + j * grid.spacing),
                                0.0F});
      }
    }
    std::vector<float> sampled;
    if (!sample_query(log,
                      *scene.model.environment(),
                      scene.setup.runtime,
                      query,
                      kTerrainFields,
                      "sample at the cell centers",
                      sampled)) {
      return log.finish();
    }
    const int columns = terrain_columns(kTerrainFields);

    // The stored value of (field column, cell): the layer cell, or (for a stencil with a NaN
    // neighbor in a bilinear field) that value or NaN.
    struct Stored {
      std::uint32_t bit;
      int component;
      const char* layer;  // nullptr: land cover or template (u8)
      bool bilinear;
    };
    const std::vector<Stored> stored{
        {kBitElevation, 0, "elevation", true},
        {kBitWetness, 0, "soil_moisture", true},
        {kBitLandCover, 0, nullptr, false},
        {kBitCanopy, 0, "canopy_top", true},
        {kBitCanopy, 1, "canopy_base", true},
        {kBitCanopy, 2, "canopy_density", true},
        {kBitCanopy, 3, nullptr, false},
        {kBitSoilRoughness, 0, "soil_rms_height", true},
        {kBitSoilRoughness, 1, "soil_correlation_length", true},
        {kBitRowDirection, 0, "row_direction", false},
    };
    for (const Stored& field : stored) {
      std::vector<float> gridded;
      if (!grid_field(log,
                      *scene.model.environment(),
                      scene.setup.runtime,
                      field.bit,
                      spec,
                      gridded)) {
        continue;
      }
      const int k = terrain_components(field.bit);
      const int sample_column = terrain_column_of(kTerrainFields, field.bit) + field.component;
      std::int64_t grid_mismatch = 0;
      std::int64_t sample_mismatch = 0;
      for (int j = 0; j < spec.ny; ++j) {
        for (int i = 0; i < spec.nx; ++i) {
          const std::size_t cell = cell_index(grid, i, j);
          float expected = 0.0F;
          bool nan_neighbor = false;
          if (field.layer != nullptr) {
            const std::vector<float>& values = scene.layers.layer(field.layer);
            expected = values[cell];
            if (field.bilinear) {
              nan_neighbor = std::isnan(values[cell_index(grid, i + 1, j)]) ||
                             std::isnan(values[cell_index(grid, i, j + 1)]) ||
                             std::isnan(values[cell_index(grid, i + 1, j + 1)]);
            }
          } else if (field.bit == kBitLandCover) {
            expected = static_cast<float>(scene.layers.classes()[cell]);
          } else {
            const std::uint8_t id = scene.layers.templates()[cell];
            expected = id == kNoTemplate ? -1.0F : static_cast<float>(id);
          }
          const auto same = [&](float measured) {
            return std::memcmp(&measured, &expected, sizeof(float)) == 0 ||
                   (std::isnan(measured) && (std::isnan(expected) || nan_neighbor));
          };
          const std::size_t node = static_cast<std::size_t>(j) * spec.nx + i;
          grid_mismatch += same(gridded[node * k + field.component]) ? 0 : 1;
          sample_mismatch += same(sampled[node * columns + sample_column]) ? 0 : 1;
        }
      }
      const std::string name = std::string(
          field.layer != nullptr ? field.layer
                                 : (field.bit == kBitLandCover ? "land_cover" : "canopy_template"));
      log.equal("grid() nodes differing from " + name, grid_mismatch, 0);
      log.equal("sample() at centers differing from " + name, sample_mismatch, 0);
    }
    // Slope at the centers: the FP64 central differences within the sampling tolerance.
    std::vector<Point> positions;
    for (int j = 0; j < spec.ny; ++j) {
      for (int i = 0; i < spec.nx; ++i) {
        positions.push_back({spec.origin[0] + i * grid.spacing, spec.origin[1] + j * grid.spacing});
      }
    }
    std::vector<float> slope(positions.size() * 2);
    const int slope_column = terrain_column_of(kTerrainFields, kBitSlope);
    for (std::size_t point = 0; point < positions.size(); ++point) {
      slope[point * 2] = sampled[point * columns + slope_column];
      slope[point * 2 + 1] = sampled[point * columns + slope_column + 1];
    }
    compare_with_reference(log,
                           "slope at the centers",
                           scene.layers,
                           kBitSlope,
                           positions,
                           slope,
                           false);
    remove_if_passed(log, scene.directory);
    return log.finish();
  }

  // ======================================================================================
  // sample_matches_reference: every field against the FP64 host evaluation; NaN outside
  // ======================================================================================

  int sample_matches_reference() {
    CheckLog log("terrain.model.sample_matches_reference");
    PreparedScene scene;
    if (!prepare_contract_scene(log,
                                scene,
                                "sample_matches_reference",
                                {4400, 2, kTerrainFields})) {
      return log.finish();
    }
    PointQuery query = inside_points(scene.layers.grid(), 4000, 401);
    add_outside_points(query, scene.layers.grid(), 200, 402);
    alternate_times(query);
    std::vector<float> measured;
    if (sample_query(log,
                     *scene.model.environment(),
                     scene.setup.runtime,
                     query,
                     kTerrainFields,
                     "sample every field",
                     measured)) {
      compare_with_reference(log,
                             "every field",
                             scene.layers,
                             kTerrainFields,
                             positions_of(query),
                             measured,
                             false);
    }
    // Coverage of the comparison: classes and canopy rule branches met by the inside points.
    std::array<std::int64_t, kClassCount> classes{};
    std::int64_t mixed_stencils = 0;
    for (std::size_t point = 0; point < 4000; ++point) {
      const Point p = query.position(point);
      const auto [i, j] = nearest_cell(scene.layers.grid(), p.x, p.y);
      ++classes[scene.layers.classes()[cell_index(scene.layers.grid(), i, j)]];
      const Stencil stencil = bilinear_stencil(scene.layers.grid(), p.x, p.y);
      const auto& templates = scene.layers.templates();
      const std::uint8_t first =
          templates[cell_index(scene.layers.grid(), stencil.i[0], stencil.j[0])];
      bool mixed = false;
      for (const int a : stencil.i) {
        for (const int b : stencil.j) {
          mixed = mixed || templates[cell_index(scene.layers.grid(), a, b)] != first;
        }
      }
      mixed_stencils += mixed ? 1 : 0;
    }
    for (int c = 0; c < kClassCount; ++c) {
      log.at_least(std::string("inside points on class ") + kClassKeys[c],
                   static_cast<double>(classes[c]),
                   1.0);
    }
    log.at_least("inside points on a mixed-template stencil (nearest canopy rule)",
                 static_cast<double>(mixed_stencils),
                 1.0);
    remove_if_passed(log, scene.directory);
    return log.finish();
  }

  // ======================================================================================
  // grid_matches_reference: grid() of each field on off-cell grids, one partly outside
  // ======================================================================================

  int grid_matches_reference() {
    CheckLog log("terrain.model.grid_matches_reference");
    PreparedScene scene;
    if (!prepare_contract_scene(log, scene, "grid_matches_reference", {16, 1, kTerrainFields})) {
      return log.finish();
    }
    const LayerGrid& grid = scene.layers.grid();
    struct GridCase {
      const char* name;
      curf::GridSpec spec;
    };
    const std::vector<GridCase> cases{
        {"inside, 0.73 x 0.61 m", {{grid.x0 + 0.37, grid.y0 + 0.81}, {0.73, 0.61}, 340, 300}},
        {"partly outside, 1 m", {{grid.x0 - 10.25, grid.y0 - 5.5}, {1.0, 1.0}, 280, 210}},
    };
    for (const GridCase& grid_case : cases) {
      std::vector<Point> positions;
      for (int j = 0; j < grid_case.spec.ny; ++j) {
        for (int i = 0; i < grid_case.spec.nx; ++i) {
          positions.push_back({grid_case.spec.origin[0] + i * grid_case.spec.spacing[0],
                               grid_case.spec.origin[1] + j * grid_case.spec.spacing[1]});
        }
      }
      for (const std::uint32_t bit : kFieldBits) {
        std::vector<float> values;
        if (grid_field(log,
                       *scene.model.environment(),
                       scene.setup.runtime,
                       bit,
                       grid_case.spec,
                       values)) {
          compare_with_reference(log,
                                 std::string(grid_case.name) + ", field " + std::to_string(bit),
                                 scene.layers,
                                 bit,
                                 positions,
                                 values,
                                 true);
        }
      }
    }
    remove_if_passed(log, scene.directory);
    return log.finish();
  }

  // ======================================================================================
  // multi_field_columns: packed columns equal single-field calls bitwise
  // ======================================================================================

  int multi_field_columns() {
    CheckLog log("terrain.model.multi_field_columns");
    PreparedScene scene;
    if (!prepare_contract_scene(log, scene, "multi_field_columns", {1000, 2, kTerrainFields})) {
      return log.finish();
    }
    PointQuery query = inside_points(scene.layers.grid(), 900, 501);
    add_outside_points(query, scene.layers.grid(), 100, 502);
    alternate_times(query);
    const std::size_t n = query.points.size();
    std::array<std::vector<float>, 32> single;
    for (const std::uint32_t bit : kFieldBits) {
      sample_query(log,
                   *scene.model.environment(),
                   scene.setup.runtime,
                   query,
                   bit,
                   "sample field " + std::to_string(bit),
                   single[static_cast<std::size_t>(std::countr_zero(bit))]);
    }
    log.equal("K of every field", terrain_columns(kTerrainFields), 12);
    const std::vector<std::uint32_t> masks{kTerrainFields,
                                           kBitLandCover | kBitRowDirection,
                                           kBitSlope | kBitCanopy,
                                           kBitElevation | kBitSoilRoughness,
                                           kBitWetness | kBitCanopy | kBitRowDirection};
    for (const std::uint32_t mask : masks) {
      std::vector<float> packed;
      if (!sample_query(log,
                        *scene.model.environment(),
                        scene.setup.runtime,
                        query,
                        mask,
                        "sample mask " + std::to_string(mask),
                        packed)) {
        continue;
      }
      const int columns = terrain_columns(mask);
      for (const std::uint32_t bit : kFieldBits) {
        if ((mask & bit) == 0) {
          continue;
        }
        const int k = terrain_components(bit);
        const int first = terrain_column_of(mask, bit);
        std::vector<float> from_packed;
        for (std::size_t point = 0; point < n; ++point) {
          for (int c = 0; c < k; ++c) {
            from_packed.push_back(packed[point * columns + first + c]);
          }
        }
        same_bits(log,
                  "mask " + std::to_string(mask) + ", field " + std::to_string(bit) + " columns",
                  from_packed,
                  single[static_cast<std::size_t>(std::countr_zero(bit))]);
      }
    }
    remove_if_passed(log, scene.directory);
    return log.finish();
  }

  // ======================================================================================
  // static_in_time: the epoch and the times do not change the result (bitwise)
  // ======================================================================================

  int static_in_time() {
    CheckLog log("terrain.model.static_in_time");
    PreparedScene scene;
    if (!prepare_contract_scene(log, scene, "static_in_time", {500, 3, kTerrainFields})) {
      return log.finish();
    }
    PointQuery query = inside_points(scene.layers.grid(), 500, 601);
    DeviceQuery device;
    std::vector<float> base;
    if (!device.upload_query(log, query, scene.setup.runtime.stream()) ||
        !sample_device(log,
                       *scene.model.environment(),
                       scene.setup.runtime,
                       device,
                       kTerrainFields,
                       "epoch 0 offset, time 0",
                       base)) {
      return log.finish();
    }
    PointQuery later = query;
    later.times_s = {0.0, 7200.25, -31.5};
    later.time_index.clear();
    for (std::size_t point = 0; point < later.points.size(); ++point) {
      later.time_index.push_back(static_cast<std::uint32_t>(point % 3));
    }
    DeviceQuery later_device;
    std::vector<float> moved;
    if (later_device.upload_query(log, later, scene.setup.runtime.stream()) &&
        sample_device(log,
                      *scene.model.environment(),
                      scene.setup.runtime,
                      later_device,
                      kTerrainFields,
                      "epoch + 10^9 s, three times",
                      moved,
                      curf::Epoch{kModelEpoch_ns + 1000000000000000000})) {
      same_bits(log, "a later epoch and other times", moved, base);
    }
    remove_if_passed(log, scene.directory);
    return log.finish();
  }

  // ======================================================================================
  // invalid_device_inputs: NaN rows for a NaN time, time_index >= M, a nonfinite anchor or a
  // nonfinite point; other rows bitwise unchanged
  // ======================================================================================

  void expect_rows(CheckLog& log,
                   const std::string& what,
                   const std::vector<float>& measured,
                   const std::vector<float>& base,
                   int columns,
                   const std::vector<bool>& invalid) {
    std::int64_t not_nan = 0;
    std::int64_t changed = 0;
    for (std::size_t row = 0; row < invalid.size(); ++row) {
      for (int column = 0; column < columns; ++column) {
        const std::size_t at = row * columns + column;
        if (invalid[row]) {
          not_nan += std::isnan(measured[at]) ? 0 : 1;
        } else {
          changed += std::memcmp(&measured[at], &base[at], sizeof(float)) == 0 ? 0 : 1;
        }
      }
    }
    log.equal(what + ": values not NaN in the invalid rows", not_nan, 0);
    log.equal(what + ": values of the other rows that differ from the valid call", changed, 0);
  }

  int invalid_device_inputs() {
    CheckLog log("terrain.model.invalid_device_inputs");
    PreparedScene scene;
    if (!prepare_contract_scene(log, scene, "invalid_device_inputs", {400, 3, kTerrainFields})) {
      return log.finish();
    }
    const auto& model = *scene.model.environment();
    auto& runtime = scene.setup.runtime;
    const int columns = terrain_columns(kTerrainFields);
    PointQuery query = inside_points(scene.layers.grid(), 270, 701);
    add_outside_points(query, scene.layers.grid(), 30, 702);
    alternate_times(query);
    const std::size_t n = query.points.size();
    std::vector<float> base;
    if (!sample_query(log, model, runtime, query, kTerrainFields, "valid call", base)) {
      return log.finish();
    }
    // The outside points are NaN rows in the valid call itself.
    {
      std::int64_t not_nan = 0;
      for (std::size_t row = 270; row < n; ++row) {
        for (int column = 0; column < columns; ++column) {
          not_nan += std::isnan(base[row * columns + column]) ? 0 : 1;
        }
      }
      log.equal("points outside the rectangle: values not NaN", not_nan, 0);
    }
    const float nan = std::numeric_limits<float>::quiet_NaN();
    const float infinity = std::numeric_limits<float>::infinity();
    // A NaN entry in the time table (M = 3), used by every 7th point.
    {
      PointQuery bad = query;
      bad.times_s.push_back(nan);
      std::vector<bool> invalid(n, false);
      for (std::size_t point = 0; point < n; point += 7) {
        bad.time_index[point] = 2;
        invalid[point] = true;
      }
      std::vector<float> measured;
      if (sample_query(log, model, runtime, bad, kTerrainFields, "NaN time", measured)) {
        expect_rows(log, "a NaN time for every 7th point", measured, base, columns, invalid);
      }
    }
    // time_index >= M (M = 2) for every 11th point.
    {
      PointQuery bad = query;
      std::vector<bool> invalid(n, false);
      for (std::size_t point = 0; point < n; point += 11) {
        bad.time_index[point] = point % 2 == 0 ? 2u : 0xFFFFFFFFu;
        invalid[point] = true;
      }
      std::vector<float> measured;
      if (sample_query(log, model, runtime, bad, kTerrainFields, "time_index >= M", measured)) {
        expect_rows(log, "time_index 2 or 2^32 - 1 with M = 2", measured, base, columns, invalid);
      }
    }
    // A nonfinite point coordinate: x NaN for every 13th point, y +inf for every 17th.
    {
      PointQuery bad = query;
      std::vector<bool> invalid(n, false);
      for (std::size_t point = 0; point < n; point += 13) {
        bad.points[point][0] = nan;
        invalid[point] = true;
      }
      for (std::size_t point = 5; point < n; point += 17) {
        bad.points[point][1] = infinity;
        invalid[point] = true;
      }
      std::vector<float> measured;
      if (sample_query(log, model, runtime, bad, kTerrainFields, "nonfinite points", measured)) {
        expect_rows(log, "nonfinite point coordinates", measured, base, columns, invalid);
      }
    }
    // A nonfinite anchor: every row NaN.
    struct AnchorCase {
      std::string name;
      int axis;
      float value;
    };
    for (const AnchorCase& anchor_case : std::vector<AnchorCase>{{"x NaN", 0, nan},
                                                                 {"y +inf", 1, infinity},
                                                                 {"z -inf", 2, -infinity}}) {
      PointQuery bad = query;
      bad.anchor[anchor_case.axis] = anchor_case.value;
      std::vector<float> measured;
      if (sample_query(log,
                       model,
                       runtime,
                       bad,
                       kTerrainFields,
                       "anchor " + anchor_case.name,
                       measured)) {
        expect_rows(log,
                    "anchor " + anchor_case.name,
                    measured,
                    base,
                    columns,
                    std::vector<bool>(n, true));
      }
    }
    std::vector<float> again;
    if (sample_query(log, model, runtime, query, kTerrainFields, "valid call again", again)) {
      same_bits(log, "valid call after the invalid ones", again, base);
    }
    remove_if_passed(log, scene.directory);
    return log.finish();
  }

  // ======================================================================================
  // capacity_errors: the status of each capacity or shape error; a refused call writes nothing
  // ======================================================================================

  int capacity_errors() {
    CheckLog log("terrain.model.capacity_errors");
    ModelSetup setup;
    CreatedModel model;
    if (!start(log, setup) || !create_prepared(log, setup, contract_scene(), model)) {
      return log.finish();
    }
    curf::IEnvironmentModel& terrain = *model.environment();
    auto& runtime = setup.runtime;
    const LayerGrid grid{-300.0, 200.0, 0.5, 512, 384};
    PointQuery query = inside_points(grid, 101, 801);
    query.times_s = {0.0, 1.0, 2.0};
    query.time_index.assign(query.points.size(), 0u);

    const float sentinel = -12345.0F;
    const auto call = [&](std::uint32_t mask,
                          std::int64_t points,
                          std::int64_t times,
                          int columns,
                          curf::TensorView* override_out,
                          bool* untouched) {
      DeviceQuery device;
      PointQuery sized = query;
      sized.points.resize(static_cast<std::size_t>(points));
      sized.time_index.assign(static_cast<std::size_t>(points), 0u);
      sized.times_s.resize(static_cast<std::size_t>(times));
      DeviceArray<float> output;
      const std::size_t values = static_cast<std::size_t>(points) * std::max(columns, 1);
      if (!device.upload_query(log, sized, runtime.stream()) || !output.allocate(log, values)) {
        return curf::Status{curf::StatusCode::internal, "setup"};
      }
      std::vector<float> fill(values, sentinel);
      cudaMemcpyAsync(output.data(),
                      fill.data(),
                      values * sizeof(float),
                      cudaMemcpyHostToDevice,
                      runtime.stream());
      curf::TensorView out = output_view(output, points, columns);
      if (override_out != nullptr) {
        override_out->data = output.data();
        out = *override_out;
      }
      const curf::Status status = terrain.sample(mask,
                                                 curf::Epoch{kModelEpoch_ns},
                                                 device.points_view(),
                                                 device.anchor_view(),
                                                 device.times_view(),
                                                 device.index_view(),
                                                 {},
                                                 out,
                                                 runtime.context());
      cudaStreamSynchronize(runtime.stream());
      if (untouched != nullptr) {
        std::vector<float> host(values);
        cudaMemcpy(host.data(), output.data(), values * sizeof(float), cudaMemcpyDeviceToHost);
        *untouched = std::all_of(host.begin(), host.end(), [&](float v) { return v == sentinel; });
      }
      return status;
    };
    const auto refused_with = [&](const std::string& what,
                                  const curf::Status& status,
                                  std::initializer_list<curf::StatusCode> codes) {
      bool pass = false;
      for (const curf::StatusCode code : codes) {
        pass = pass || status.code == code;
      }
      log.is_true(what + ": status " + std::to_string(static_cast<int>(status.code)),
                  pass,
                  status.message != nullptr ? status.message : "");
    };

    // Before reserve_samples.
    {
      bool untouched = false;
      refused_with("sample before reserve_samples",
                   call(kBitElevation, 10, 1, 1, nullptr, &untouched),
                   {curf::StatusCode::invalid_argument});
      log.is_true("nothing written before reserve", untouched);
    }
    // reserve_samples refusals.
    refused_with("reserve max_points < 0",
                 terrain.reserve_samples({-1, 1, kBitElevation}, runtime.context()),
                 {curf::StatusCode::invalid_argument});
    refused_with("reserve max_times < 0",
                 terrain.reserve_samples({10, -1, kBitElevation}, runtime.context()),
                 {curf::StatusCode::invalid_argument});
    refused_with("reserve fields 0",
                 terrain.reserve_samples({10, 1, 0u}, runtime.context()),
                 {curf::StatusCode::invalid_argument});
    refused_with("reserve an unprovided field",
                 terrain.reserve_samples({10, 1, kBitElevation | curf::kEnvOrbitalVelocity},
                                         runtime.context()),
                 {curf::StatusCode::invalid_argument, curf::StatusCode::not_supported});

    if (!reserve_samples(log, terrain, runtime, {100, 2, kBitElevation | kBitSlope})) {
      return log.finish();
    }
    bool untouched = false;
    refused_with("101 points",
                 call(kBitElevation, 101, 1, 1, nullptr, &untouched),
                 {curf::StatusCode::work_limit});
    log.is_true("101 points: nothing written", untouched);
    refused_with("3 times",
                 call(kBitElevation, 10, 3, 1, nullptr, &untouched),
                 {curf::StatusCode::work_limit});
    log.is_true("3 times: nothing written", untouched);
    refused_with("canopy outside the reserved fields",
                 call(kBitCanopy, 10, 1, 4, nullptr, &untouched),
                 {curf::StatusCode::invalid_argument});
    log.is_true("canopy: nothing written", untouched);
    for (const std::uint32_t bit : kUnprovidedBits) {
      refused_with("unprovided field " + std::to_string(bit),
                   call(bit, 10, 1, 1, nullptr, &untouched),
                   {curf::StatusCode::invalid_argument, curf::StatusCode::not_supported});
    }
    refused_with("fields 0",
                 call(0u, 10, 1, 1, nullptr, &untouched),
                 {curf::StatusCode::invalid_argument});
    log.status_ok("100 points, 2 times, elevation | slope",
                  call(kBitElevation | kBitSlope, 100, 2, 3, nullptr, nullptr));
    log.status_ok("a subset of the reserved fields", call(kBitSlope, 100, 2, 2, nullptr, nullptr));
    log.status_ok("N = 0", call(kBitElevation, 0, 1, 1, nullptr, nullptr));
    // Shape errors.
    {
      curf::TensorView wrong{};
      wrong.dtype = curf::DType::f32;
      wrong.device = curf::Device::cuda;
      wrong.rank = 2;
      wrong.device_id = 0;
      wrong.shape[0] = 10;
      wrong.shape[1] = 2;  // K = 3 expected for elevation | slope
      refused_with("K != sum k",
                   call(kBitElevation | kBitSlope, 10, 1, 3, &wrong, &untouched),
                   {curf::StatusCode::invalid_argument});
      wrong.shape[1] = 3;
      wrong.dtype = curf::DType::f64;
      refused_with("out dtype f64",
                   call(kBitElevation | kBitSlope, 10, 1, 3, &wrong, &untouched),
                   {curf::StatusCode::invalid_argument});
      wrong.dtype = curf::DType::f32;
      wrong.device = curf::Device::host;
      wrong.device_id = -1;
      refused_with("out on the host",
                   call(kBitElevation | kBitSlope, 10, 1, 3, &wrong, &untouched),
                   {curf::StatusCode::invalid_argument});
      wrong.device = curf::Device::cuda;
      wrong.device_id = 0;
      wrong.shape[0] = 9;
      refused_with("out rows != N",
                   call(kBitElevation | kBitSlope, 10, 1, 3, &wrong, &untouched),
                   {curf::StatusCode::invalid_argument});
    }
    refused_with("M = 0 with N > 0",
                 call(kBitElevation, 10, 0, 1, nullptr, &untouched),
                 {curf::StatusCode::invalid_argument});
    // A second reserve grows the capacity (max of the counts, union of the fields).
    if (reserve_samples(log, terrain, runtime, {50, 3, kBitCanopy})) {
      log.status_ok("after growth: 100 points, 3 times, canopy | elevation",
                    call(kBitCanopy | kBitElevation, 100, 3, 5, nullptr, nullptr));
      refused_with("after growth: 101 points",
                   call(kBitElevation, 101, 1, 1, nullptr, &untouched),
                   {curf::StatusCode::work_limit});
      refused_with("after growth: soil roughness",
                   call(kBitSoilRoughness, 10, 1, 2, nullptr, &untouched),
                   {curf::StatusCode::invalid_argument});
    }
    // grid() errors.
    {
      DeviceArray<float> output;
      output.allocate(log, 64);
      curf::TensorView view{};
      view.data = output.data();
      view.dtype = curf::DType::f32;
      view.device = curf::Device::cuda;
      view.rank = 3;
      view.device_id = 0;
      view.shape[0] = 4;
      view.shape[1] = 4;
      view.shape[2] = 1;
      curf::GridSpec spec{{-290.0, 210.0}, {1.0, 1.0}, 4, 4};
      refused_with("grid of an unprovided field",
                   terrain.grid(curf::kEnvOrbitalVelocity,
                                spec,
                                {kModelEpoch_ns},
                                0.0,
                                view,
                                runtime.context()),
                   {curf::StatusCode::invalid_argument, curf::StatusCode::not_supported});
      view.shape[2] = 2;
      refused_with(
          "grid out k != field k",
          terrain.grid(curf::kEnvElevation, spec, {kModelEpoch_ns}, 0.0, view, runtime.context()),
          {curf::StatusCode::invalid_argument});
      view.shape[2] = 1;
      spec.nx = 0;
      refused_with(
          "grid nx 0 with a 4 x 4 out",
          terrain.grid(curf::kEnvElevation, spec, {kModelEpoch_ns}, 0.0, view, runtime.context()),
          {curf::StatusCode::invalid_argument});
    }
    return log.finish();
  }

  // ======================================================================================
  // spectral_moments_not_supported
  // ======================================================================================

  int spectral_moments_not_supported() {
    CheckLog log("terrain.model.spectral_moments_not_supported");
    ModelSetup setup;
    CreatedModel model;
    if (!start(log, setup) || !create_prepared(log, setup, contract_scene(), model)) {
      return log.finish();
    }
    DeviceArray<double> output;
    if (!output.allocate(log, 6)) {
      return log.finish();
    }
    const std::vector<double> sentinel(6, -7.0);
    cudaMemcpyAsync(output.data(),
                    sentinel.data(),
                    6 * sizeof(double),
                    cudaMemcpyHostToDevice,
                    setup.runtime.stream());
    curf::TensorView view{};
    view.data = output.data();
    view.dtype = curf::DType::f64;
    view.device = curf::Device::cuda;
    view.rank = 1;
    view.device_id = 0;
    view.shape[0] = 6;
    log.status_code(
        "spectral_moments over [0.1, 1) rad/m",
        model.environment()->spectral_moments({0.1, 1.0}, view, setup.runtime.context()),
        curf::StatusCode::not_supported);
    cudaStreamSynchronize(setup.runtime.stream());
    std::vector<double> host(6);
    cudaMemcpy(host.data(), output.data(), 6 * sizeof(double), cudaMemcpyDeviceToHost);
    log.is_true("out untouched", host == sentinel);
    return log.finish();
  }

  // ======================================================================================
  // capture: after reserve_samples, sample() is captured in global mode with no host work and
  // replays bitwise like a direct call, on new device data too; nothing is allocated
  // ======================================================================================

  int capture() {
    CheckLog log("terrain.model.capture");
    PreparedScene scene;
    constexpr std::int64_t kPoints = 2000;
    if (!prepare_contract_scene(log, scene, "capture", {kPoints, 4, kTerrainFields})) {
      return log.finish();
    }
    const curf::IEnvironmentModel& terrain = *scene.model.environment();
    const cudaStream_t stream = scene.setup.runtime.stream();
    const int columns = terrain_columns(kTerrainFields);
    PointQuery query = inside_points(scene.layers.grid(), static_cast<int>(kPoints), 901);
    alternate_times(query);
    DeviceQuery device;
    DeviceArray<float> direct;
    DeviceArray<float> replayed;
    const std::size_t values = static_cast<std::size_t>(kPoints) * columns;
    if (!device.upload_query(log, query, stream) || !direct.allocate(log, values) ||
        !replayed.allocate(log, values)) {
      return log.finish();
    }
    CountingAllocator counter(scene.setup.runtime.context().alloc);
    curf::ExecCtx context = scene.setup.runtime.context();
    context.alloc = &counter;
    const auto call = [&](DeviceArray<float>& output) {
      return terrain.sample(kTerrainFields,
                            curf::Epoch{kModelEpoch_ns},
                            device.points_view(),
                            device.anchor_view(),
                            device.times_view(),
                            device.index_view(),
                            curf::EnvSampleOptions{},
                            output_view(output, kPoints, columns),
                            context);
    };
    std::vector<float> direct_first;
    if (!log.status_ok("direct sample", call(direct)) ||
        !download(log, direct, values, stream, direct_first)) {
      return log.finish();
    }
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    if (!cuda_ok(log,
                 "begin capture (global mode)",
                 cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal))) {
      return log.finish();
    }
    const curf::Status captured = call(replayed);
    const cudaError_t ended = cudaStreamEndCapture(stream, &graph);
    log.status_ok("sample under global stream capture", captured);
    log.is_true("end capture", ended == cudaSuccess, cudaGetErrorString(ended));
    if (ended != cudaSuccess || !curf::is_ok(captured) || graph == nullptr) {
      cudaGetLastError();
      if (graph != nullptr) {
        cudaGraphDestroy(graph);
      }
      return log.finish();
    }
    GraphCensus census;
    take_census(graph, census);
    log.is_true("every graph node inspected", census.inspected);
    log.at_least("kernel nodes", static_cast<double>(census.kernels), 1.0);
    log.equal("host function nodes", census.host_nodes, 0);
    log.equal("memory allocation or free nodes", census.allocation_nodes, 0);
    log.equal("copies to or from host memory", census.host_copies, 0);
    log.equal("copies with unresolved endpoints", census.unknown_copies, 0);

    std::vector<float> graph_first;
    if (cuda_ok(log, "instantiate", cudaGraphInstantiate(&executable, graph, 0)) &&
        cuda_ok(log,
                "clear the replay output",
                cudaMemsetAsync(replayed.data(), 0xA5, values * sizeof(float), stream)) &&
        cuda_ok(log, "launch", cudaGraphLaunch(executable, stream)) &&
        download(log, replayed, values, stream, graph_first)) {
      same_bits(log, "graph replay vs the direct call", graph_first, direct_first);
    }
    // New points written into the same device buffers: the replay reads them on the device.
    PointQuery moved = inside_points(scene.layers.grid(), static_cast<int>(kPoints), 902);
    moved.anchor = query.anchor;
    std::vector<float> flat;
    for (const auto& point : moved.points) {
      flat.insert(flat.end(), point.begin(), point.end());
    }
    std::vector<float> graph_moved;
    std::vector<float> direct_moved;
    if (executable != nullptr &&
        cuda_ok(log,
                "write the new points",
                cudaMemcpyAsync(device.points.data(),
                                flat.data(),
                                flat.size() * sizeof(float),
                                cudaMemcpyHostToDevice,
                                stream)) &&
        cuda_ok(log, "launch again", cudaGraphLaunch(executable, stream)) &&
        download(log, replayed, values, stream, graph_moved) &&
        log.status_ok("direct sample of the new points", call(direct)) &&
        download(log, direct, values, stream, direct_moved)) {
      same_bits(log, "graph replay on new device data vs a direct call", graph_moved, direct_moved);
      std::size_t differing = 0;
      for (std::size_t index = 0; index < values; ++index) {
        differing +=
            std::memcmp(&graph_moved[index], &graph_first[index], sizeof(float)) != 0 ? 1 : 0;
      }
      log.at_least("fraction of values the new points change",
                   static_cast<double>(differing) / static_cast<double>(values),
                   0.5);
    }
    log.equal("allocator calls during sample (direct and captured)", counter.allocations(), 0);
    log.equal("deallocator calls during sample", counter.deallocations(), 0);
    if (executable != nullptr) {
      cudaGraphExecDestroy(executable);
    }
    cudaGraphDestroy(graph);
    remove_if_passed(log, scene.directory);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  static const std::array<NamedCheck, 11> checks{{
      {"factory", factory},
      {"schema_refusals", schema_refusals},
      {"node_values", node_values},
      {"sample_matches_reference", sample_matches_reference},
      {"grid_matches_reference", grid_matches_reference},
      {"multi_field_columns", multi_field_columns},
      {"static_in_time", static_in_time},
      {"invalid_device_inputs", invalid_device_inputs},
      {"capacity_errors", capacity_errors},
      {"spectral_moments_not_supported", spectral_moments_not_supported},
      {"capture", capture},
  }};
  return dispatch(argc, argv, checks, true);
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Layer-format and determinism checks of curf.terrain.surface: the exported manifest, the
// export -> import round trip, partial imports, an imported analytic plane sampled against its
// closed form, the import refusals, same-seed bit identity and seed independence.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <string>
#include <vector>

#include "device_support.hpp"
#include "host_numerics.hpp"
#include "layer_files.hpp"
#include "layer_reference.hpp"
#include "point_patterns.hpp"

namespace {

  using namespace terrain_test;

  // The contract scene's grid (scenes.hpp contract_scene).
  const LayerGrid kContractGrid{-300.0, 200.0, 0.5, 512, 384};

  // 1000 cell-interior points of the contract grid, anchor 0, for sampling comparisons.
  PointQuery comparison_points(std::uint64_t seed) {
    PointQuery query;
    query.anchor = {0.0, 0.0, 0.0};
    SplitMix64 numbers(seed);
    for (int k = 0; k < 1000; ++k) {
      query.points.push_back(
          {static_cast<float>(kContractGrid.x0 +
                              numbers.uniform() * kContractGrid.nx * kContractGrid.spacing),
           static_cast<float>(kContractGrid.y0 +
                              numbers.uniform() * kContractGrid.ny * kContractGrid.spacing),
           0.0F});
    }
    return query;
  }

  // Every layer file and the instance table of two exports, bitwise.
  void same_files(CheckLog& log,
                  const std::string& what,
                  const HostLayers& a,
                  const HostLayers& b,
                  const std::vector<std::string>& names,
                  bool instances) {
    for (const std::string& name : names) {
      const auto first = a.raw.find(name);
      const auto second = b.raw.find(name);
      if (first == a.raw.end() || second == b.raw.end()) {
        log.is_true(what + ": layer " + name + " present in both", false);
        continue;
      }
      same_bits(log, what + ": layer " + name, second->second, first->second);
    }
    if (instances) {
      same_bits(log, what + ": instances.bin", b.instances_raw, a.instances_raw);
    }
  }

  std::vector<std::string> all_layer_names() {
    std::vector<std::string> names;
    for (const LayerSpec& spec : kLayerSpecs) {
      names.emplace_back(spec.name);
    }
    return names;
  }

  // Share of cells whose bytes differ between two layers.
  double differing_fraction(const std::vector<std::uint8_t>& a,
                            const std::vector<std::uint8_t>& b,
                            std::size_t width) {
    if (a.size() != b.size() || a.empty()) {
      return kNaN;
    }
    std::size_t differing = 0;
    for (std::size_t offset = 0; offset < a.size(); offset += width) {
      differing += std::memcmp(a.data() + offset, b.data() + offset, width) != 0 ? 1 : 0;
    }
    return static_cast<double>(differing) / static_cast<double>(a.size() / width);
  }

  // Instances whose stem cell (nearest) holds water or road in `classes`; and the row-direction
  // rule (finite exactly on crop cells) of a layer set.
  void exclusions_and_rows(CheckLog& log,
                           const std::string& what,
                           const HostLayers& layers,
                           const std::vector<std::uint8_t>& classes) {
    const LayerGrid& grid = layers.grid();
    const auto& x = layers.instances.at("x_m");
    const auto& y = layers.instances.at("y_m");
    std::int64_t on_water = 0;
    std::int64_t on_road = 0;
    for (std::size_t k = 0; k < layers.instances.count; ++k) {
      const auto [i, j] = nearest_cell(grid, x[k], y[k]);
      const std::uint8_t c = classes[cell_index(grid, i, j)];
      on_water += c == kWater ? 1 : 0;
      on_road += c == kRoad ? 1 : 0;
    }
    log.equal(what + ": instances on water", on_water, 0);
    log.equal(what + ": instances on road", on_road, 0);
    const auto& rows = layers.layer("row_direction");
    std::int64_t wrong = 0;
    for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
      const bool crop = layers.classes()[cell] == kCrop;
      wrong += (crop == std::isfinite(rows[cell])) ? 0 : 1;
    }
    log.equal(what + ": cells where row_direction is finite off crop or NaN on crop", wrong, 0);
  }

  // ======================================================================================
  // manifest: the exported layers.json
  // ======================================================================================

  int manifest() {
    CheckLog log("terrain.layers.manifest");
    ModelSetup setup;
    HostLayers layers;
    const std::filesystem::path directory = fresh_directory("manifest");
    const TerrainScene scene = contract_scene();
    if (!start(log, setup) || !generate_layers(log, setup, scene, directory, layers)) {
      return log.finish();
    }
    const Manifest& m = layers.manifest;
    log.is_true("format", m.format == "curf.terrain.layers", m.format);
    log.equal("version", m.version, 1);
    log.is_true("georeference echoes the parameters",
                m.latitude_deg == scene.latitude_deg && m.longitude_deg == scene.longitude_deg &&
                    m.height_m == scene.height_m && m.crs == scene.crs,
                format(m.latitude_deg, 17) + ", " + format(m.longitude_deg, 17) + ", " +
                    format(m.height_m, 17) + ", " + m.crs);
    log.is_true("origin_m and spacing_m",
                m.grid.x0 == scene.origin_m[0] && m.grid.y0 == scene.origin_m[1] &&
                    m.grid.spacing == scene.spacing_m);
    log.equal("nx = extent / spacing", m.grid.nx, 512);
    log.equal("ny = extent / spacing", m.grid.ny, 384);
    log.equal("layer count",
              static_cast<std::int64_t>(m.layers.size()),
              static_cast<std::int64_t>(kLayerSpecs.size()));
    for (const LayerSpec& spec : kLayerSpecs) {
      int found = 0;
      for (const LayerEntry& entry : m.layers) {
        if (entry.name == spec.name) {
          ++found;
          log.is_true(std::string(spec.name) + ": dtype " + spec.dtype,
                      entry.dtype == spec.dtype,
                      entry.dtype);
          log.is_true(std::string(spec.name) + ": units " + spec.units,
                      entry.units == spec.units,
                      entry.units);
        }
      }
      log.equal(std::string("entries named ") + spec.name, found, 1);
    }
    log.is_true("instances listed", m.has_instances);
    for (const char* column : kInstanceColumns) {
      bool present = false;
      for (const InstanceColumn& entry : m.columns) {
        present = present || entry.name == column;
      }
      log.is_true(std::string("instance column ") + column, present);
    }
    log.at_least("instance count", static_cast<double>(m.instances_count), 1.0);
    std::uint64_t seed = 0;
    const Json* generator_seed = m.generator.find("seed");
    log.is_true("generator.seed equals the parameter",
                generator_seed != nullptr && generator_seed->as_u64(seed) && seed == scene.seed);
    // Instance ids are unique.
    std::vector<std::uint64_t> ids = layers.instances.instance_id;
    std::sort(ids.begin(), ids.end());
    log.is_true("instance ids unique", std::adjacent_find(ids.begin(), ids.end()) == ids.end());
    remove_if_passed(log, directory);
    return log.finish();
  }

  // ======================================================================================
  // round_trip: export A, import every layer and the instances into a model of another seed,
  // export B: B's files equal A's bitwise and sample() of B equals sample() of A
  // ======================================================================================

  int round_trip() {
    CheckLog log("terrain.layers.round_trip");
    ModelSetup setup;
    const std::filesystem::path first = fresh_directory("round_trip_a");
    const std::filesystem::path second = fresh_directory("round_trip_b");
    if (!start(log, setup)) {
      return log.finish();
    }
    TerrainScene scene_a = contract_scene(11);
    scene_a.layers_export = first.string();
    TerrainScene scene_b = contract_scene(99);
    scene_b.layers_import = first.string();
    scene_b.layers_export = second.string();
    CreatedModel model_a;
    CreatedModel model_b;
    HostLayers layers_a;
    HostLayers layers_b;
    if (!create_prepared(log, setup, scene_a, model_a) || !read_layers(log, first, layers_a) ||
        !create_prepared(log, setup, scene_b, model_b) || !read_layers(log, second, layers_b)) {
      return log.finish();
    }
    same_files(log, "B (imported) vs A", layers_a, layers_b, all_layer_names(), true);
    log.is_true("manifest grid and georeference",
                layers_b.manifest.grid.nx == layers_a.manifest.grid.nx &&
                    layers_b.manifest.grid.ny == layers_a.manifest.grid.ny &&
                    layers_b.manifest.grid.x0 == layers_a.manifest.grid.x0 &&
                    layers_b.manifest.grid.y0 == layers_a.manifest.grid.y0 &&
                    layers_b.manifest.grid.spacing == layers_a.manifest.grid.spacing &&
                    layers_b.manifest.latitude_deg == layers_a.manifest.latitude_deg &&
                    layers_b.manifest.crs == layers_a.manifest.crs);
    const PointQuery query = comparison_points(1101);
    std::vector<float> sampled_a;
    std::vector<float> sampled_b;
    if (reserve_samples(log, *model_a.environment(), setup.runtime, {1000, 1, kTerrainFields}) &&
        reserve_samples(log, *model_b.environment(), setup.runtime, {1000, 1, kTerrainFields}) &&
        sample_query(log,
                     *model_a.environment(),
                     setup.runtime,
                     query,
                     kTerrainFields,
                     "sample A",
                     sampled_a) &&
        sample_query(log,
                     *model_b.environment(),
                     setup.runtime,
                     query,
                     kTerrainFields,
                     "sample B",
                     sampled_b)) {
      same_bits(log, "sample() of B vs A, every field", sampled_b, sampled_a);
    }
    remove_if_passed(log, first);
    remove_if_passed(log, second);
    return log.finish();
  }

  // ======================================================================================
  // partial_import: only the named layers are replaced; the rest is generated (seeded,
  // deterministic) and follows the imported layers
  // ======================================================================================

  int partial_import() {
    CheckLog log("terrain.layers.partial_import");
    ModelSetup setup;
    const std::filesystem::path source = fresh_directory("partial_source");
    const std::filesystem::path subset = fresh_directory("partial_subset");
    const std::filesystem::path cover_only = fresh_directory("partial_land_cover");
    const std::filesystem::path out_b = fresh_directory("partial_b");
    const std::filesystem::path out_c = fresh_directory("partial_c");
    const std::filesystem::path out_d = fresh_directory("partial_d");
    const std::filesystem::path out_e = fresh_directory("partial_e");
    HostLayers a;
    if (!start(log, setup) || !generate_layers(log, setup, contract_scene(11), source, a) ||
        !write_subset(log, source, subset, {"elevation", "soil_moisture"}, false) ||
        !write_subset(log, source, cover_only, {"land_cover"}, false)) {
      return log.finish();
    }
    const auto generated_with_import = [&](const std::filesystem::path& import,
                                           const std::filesystem::path& out,
                                           HostLayers& layers) {
      TerrainScene scene = contract_scene(12);
      scene.layers_import = import.string();
      return generate_layers(log, setup, scene, out, layers);
    };
    HostLayers b;
    HostLayers c;
    HostLayers d;
    HostLayers e;
    if (!generated_with_import(subset, out_b, b) || !generated_with_import(subset, out_c, c) ||
        !generate_layers(log, setup, contract_scene(12), out_d, d) ||
        !generated_with_import(cover_only, out_e, e)) {
      return log.finish();
    }
    // Elevation and soil moisture imported: equal to A's.
    same_files(log, "imported layers vs the source", a, b, {"elevation", "soil_moisture"}, false);
    // The rest generated from seed 12, deterministically.
    std::vector<std::string> rest;
    for (const LayerSpec& spec : kLayerSpecs) {
      if (std::string(spec.name) != "elevation" && std::string(spec.name) != "soil_moisture") {
        rest.emplace_back(spec.name);
      }
    }
    same_files(log, "the generated rest, twice", b, c, rest, true);
    log.at_least("land_cover cells differing from the source (generated, not copied)",
                 differing_fraction(a.raw.at("land_cover"), b.raw.at("land_cover"), 1),
                 0.05);
    log.at_least("elevation cells differing from seed 12 without import (the import took effect)",
                 differing_fraction(d.raw.at("elevation"), b.raw.at("elevation"), 4),
                 0.99);
    exclusions_and_rows(log, "elevation and moisture imported", b, b.classes());
    // Land cover imported alone: equal to A's; instances and rows follow it.
    same_files(log, "imported land_cover vs the source", a, e, {"land_cover"}, false);
    exclusions_and_rows(log, "land_cover imported", e, a.classes());
    // The canopy layers and the instance table imported without canopy_gain: the gain is
    // stamped from the imported table, so it equals the source's (a function of the table alone).
    const std::filesystem::path canopy_only = fresh_directory("partial_canopy");
    const std::filesystem::path out_f = fresh_directory("partial_f");
    HostLayers f;
    if (write_subset(log,
                     source,
                     canopy_only,
                     {"elevation",
                      "land_cover",
                      "canopy_top",
                      "canopy_base",
                      "canopy_density",
                      "canopy_template"},
                     true) &&
        generated_with_import(canopy_only, out_f, f)) {
      same_files(log,
                 "canopy imported without canopy_gain vs the source",
                 a,
                 f,
                 {"canopy_top", "canopy_base", "canopy_density", "canopy_template", "canopy_gain"},
                 true);
      const auto& gain = f.layer("canopy_gain");
      std::int64_t not_one = 0;
      std::int64_t varied = 0;
      for (std::size_t cell = 0; cell < f.grid().cells(); ++cell) {
        if (f.templates()[cell] == kNoTemplate) {
          not_one += gain[cell] == 1.0F ? 0 : 1;
        } else {
          varied += gain[cell] != 1.0F ? 1 : 0;
        }
      }
      log.equal("stamped canopy_gain != 1 where no instance wins", not_one, 0);
      log.at_least("stamped canopy_gain cells != 1 under a crown",
                   static_cast<double>(varied),
                   1000.0);
    }
    for (const auto& directory :
         {source, subset, cover_only, out_b, out_c, out_d, out_e, canopy_only, out_f}) {
      remove_if_passed(log, directory);
    }
    return log.finish();
  }

  // ======================================================================================
  // import_analytic_plane: a crafted plane z = a x + b y + c and a crafted land cover with a
  // water block; the plane is used as is (no range scaling) and sampled against the closed
  // form; instances avoid the water block; rows are NaN (no crop)
  // ======================================================================================

  constexpr double kPlaneA = 0.05;
  constexpr double kPlaneB = -0.02;
  constexpr double kPlaneC = 3.0;

  CraftedDirectory plane_directory() {
    CraftedDirectory crafted;
    crafted.latitude_deg = 47.25;
    crafted.longitude_deg = -122.5;
    crafted.height_m = 12.5;
    crafted.grid = kContractGrid;
    std::vector<float> elevation(kContractGrid.cells());
    std::vector<std::uint8_t> classes(kContractGrid.cells(), kGrass);
    for (int j = 0; j < kContractGrid.ny; ++j) {
      for (int i = 0; i < kContractGrid.nx; ++i) {
        const double x = kContractGrid.x0 + (i + 0.5) * kContractGrid.spacing;
        const double y = kContractGrid.y0 + (j + 0.5) * kContractGrid.spacing;
        elevation[cell_index(kContractGrid, i, j)] =
            static_cast<float>(kPlaneA * x + kPlaneB * y + kPlaneC);
        if (i >= 100 && i < 200 && j >= 100 && j < 200) {
          classes[cell_index(kContractGrid, i, j)] = kWater;
        }
      }
    }
    crafted.layers.push_back({"elevation", "f32", "m", bytes_of(elevation)});
    crafted.layers.push_back({"land_cover", "u8", "class", classes});
    return crafted;
  }

  int import_analytic_plane() {
    CheckLog log("terrain.layers.import_analytic_plane");
    ModelSetup setup;
    const std::filesystem::path crafted_path = fresh_directory("plane_import");
    const std::filesystem::path out = fresh_directory("plane_export");
    const CraftedDirectory crafted = plane_directory();
    if (!log.is_true("write the crafted directory", write_crafted(crafted_path, crafted)) ||
        !start(log, setup)) {
      return log.finish();
    }
    TerrainScene scene = contract_scene(13);
    scene.layers_import = crafted_path.string();
    scene.layers_export = out.string();
    CreatedModel model;
    HostLayers layers;
    if (!create_prepared(log, setup, scene, model) || !read_layers(log, out, layers)) {
      return log.finish();
    }
    same_bits(log,
              "exported elevation vs the crafted plane (used as is)",
              layers.raw.at("elevation"),
              crafted.layers[0].bytes);
    same_bits(log,
              "exported land_cover vs the crafted classes",
              layers.raw.at("land_cover"),
              crafted.layers[1].bytes);
    exclusions_and_rows(log, "crafted land cover", layers, crafted.layers[1].bytes);

    // Elevation and slope against the closed form: z = a x + b y + c, grad = (a, b). Bilinear
    // interpolation and central differences are exact for a plane; the tolerance is the
    // sampling tolerance plus the FP32 rounding of the stored cell values.
    if (!reserve_samples(log,
                         *model.environment(),
                         setup.runtime,
                         {3000, 1, kBitElevation | kBitSlope})) {
      return log.finish();
    }
    PointQuery query;
    query.anchor = {-170.0, 296.0, 0.0};
    SplitMix64 numbers(1201);
    std::vector<Point> positions;
    while (query.points.size() < 3000) {
      const double x =
          kContractGrid.x0 + numbers.uniform() * kContractGrid.nx * kContractGrid.spacing;
      const double y =
          kContractGrid.y0 + numbers.uniform() * kContractGrid.ny * kContractGrid.spacing;
      const std::array<float, 3> relative{static_cast<float>(x + 170.0),
                                          static_cast<float>(y - 296.0),
                                          0.0F};
      positions.push_back({-170.0 + relative[0], 296.0 + relative[1]});
      query.points.push_back(relative);
    }
    std::vector<float> measured;
    if (!sample_query(log,
                      *model.environment(),
                      setup.runtime,
                      query,
                      kBitElevation | kBitSlope,
                      "sample the plane",
                      measured)) {
      return log.finish();
    }
    std::int64_t elevation_failures = 0;
    std::int64_t slope_failures = 0;
    double worst = 0.0;
    for (std::size_t point = 0; point < positions.size(); ++point) {
      const Point& p = positions[point];
      const std::vector<Expected> row = expected_row(layers, kBitElevation | kBitSlope, p.x, p.y);
      // The plane at the position clamped to the cell-center rectangle (edge extension in the
      // half-cell border band).
      const double xc =
          std::clamp(p.x,
                     kContractGrid.x0 + 0.5 * kContractGrid.spacing,
                     kContractGrid.x0 + (kContractGrid.nx - 0.5) * kContractGrid.spacing);
      const double yc =
          std::clamp(p.y,
                     kContractGrid.y0 + 0.5 * kContractGrid.spacing,
                     kContractGrid.y0 + (kContractGrid.ny - 0.5) * kContractGrid.spacing);
      const double analytic = kPlaneA * xc + kPlaneB * yc + kPlaneC;
      const double storage = 2.0 * float_ulp(std::abs(analytic) + 1.0);
      const double elevation_tolerance = row[0].tolerance + storage;
      const double error = std::abs(measured[point * 3] - analytic);
      worst = std::max(worst, error / elevation_tolerance);
      elevation_failures += error <= elevation_tolerance ? 0 : 1;
      const double slope_storage = 2.0 * storage / kContractGrid.spacing;
      slope_failures +=
          std::abs(measured[point * 3 + 1] - kPlaneA) <= row[1].tolerance + slope_storage ? 0 : 1;
      slope_failures +=
          std::abs(measured[point * 3 + 2] - kPlaneB) <= row[2].tolerance + slope_storage ? 0 : 1;
    }
    log.equal("plane elevation outside the closed form +- tolerance", elevation_failures, 0);
    log.equal("plane slope components outside (a, b) +- tolerance (border included)",
              slope_failures,
              0);
    log.note("largest elevation error / tolerance " + format(worst));
    remove_if_passed(log, crafted_path);
    remove_if_passed(log, out);
    return log.finish();
  }

  // ======================================================================================
  // import_refusals: grid mismatch, bad files, bad names and values are refused at create or
  // prepare; the valid crafted directory is accepted
  // ======================================================================================

  int import_refusals() {
    CheckLog log("terrain.layers.import_refusals");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    struct Case {
      std::string name;
      CraftedDirectory crafted;
      bool accepted;
      bool drop_file = false;
    };
    std::vector<Case> cases;
    const CraftedDirectory valid = plane_directory();
    cases.push_back({"valid crafted directory", valid, true});
    {
      CraftedDirectory with_gain = valid;
      std::vector<float> gain(kContractGrid.cells(), 1.0F);
      gain[2345] = 1e-6F;
      gain[2346] = 1e6F;
      with_gain.layers.push_back({"canopy_gain", "f32", "1", bytes_of(gain)});
      cases.push_back({"canopy_gain finite and > 0 (1e-6 and 1e6 included)", with_gain, true});
    }
    const auto with = [&](const std::string& name, auto&& change, bool drop_file = false) {
      CraftedDirectory crafted = valid;
      change(crafted);
      cases.push_back({name, crafted, false, drop_file});
    };
    const auto resized = [](CraftedDirectory& c, int nx, int ny) {
      c.grid.nx = nx;
      c.grid.ny = ny;
      c.layers = {{"elevation",
                   "f32",
                   "m",
                   std::vector<std::uint8_t>(static_cast<std::size_t>(nx) * ny * 4, 0)}};
    };
    with("grid nx + 1", [&](CraftedDirectory& c) { resized(c, 513, 384); });
    with("grid ny - 1", [&](CraftedDirectory& c) { resized(c, 512, 383); });
    with("grid spacing 0.25 (1024 x 768)", [&](CraftedDirectory& c) {
      resized(c, 1024, 768);
      c.grid.spacing = 0.25;
    });
    with("grid origin x + 0.5 m", [](CraftedDirectory& c) { c.grid.x0 += 0.5; });
    with("grid origin y - 0.25 m", [](CraftedDirectory& c) { c.grid.y0 -= 0.25; });
    with("a truncated elevation file",
         [](CraftedDirectory& c) { c.layers[0].bytes.resize(c.layers[0].bytes.size() - 4); });
    with("elevation declared f64", [](CraftedDirectory& c) {
      c.layers[0].dtype = "f64";
      c.layers[0].bytes.resize(c.layers[0].bytes.size() * 2);
    });
    with("an unknown layer name", [](CraftedDirectory& c) { c.layers[0].name = "bogus_layer"; });
    with("format other.format", [](CraftedDirectory& c) { c.format = "other.format"; });
    with("version 2", [](CraftedDirectory& c) { c.version = 2; });
    with("land_cover with class 9", [](CraftedDirectory& c) { c.layers[1].bytes[777] = 9; });
    with("soil_moisture 0.35 in one cell (outside the soil prior)", [](CraftedDirectory& c) {
      std::vector<float> moisture(kContractGrid.cells(), 0.2F);
      moisture[1234] = 0.35F;
      c.layers.push_back({"soil_moisture", "f32", "m3/m3", bytes_of(moisture)});
    });
    with("soil_rms_height 0.001 m in one cell (outside the soil prior)", [](CraftedDirectory& c) {
      std::vector<float> rms(kContractGrid.cells(), 0.01F);
      rms[4321] = 0.001F;
      c.layers.push_back({"soil_rms_height", "f32", "m", bytes_of(rms)});
    });
    // canopy_gain: finite and > 0.
    for (const float bad : {0.0F,
                            -1.0F,
                            std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity()}) {
      with("canopy_gain " + format(bad) + " in one cell", [bad](CraftedDirectory& c) {
        std::vector<float> gain(kContractGrid.cells(), 1.0F);
        gain[2345] = bad;
        c.layers.push_back({"canopy_gain", "f32", "1", bytes_of(gain)});
      });
    }
    with("canopy_gain declared u8", [](CraftedDirectory& c) {
      c.layers.push_back(
          {"canopy_gain", "u8", "1", std::vector<std::uint8_t>(kContractGrid.cells(), 1)});
    });
    with("a listed layer file missing", [](CraftedDirectory&) {}, true);

    for (std::size_t index = 0; index < cases.size(); ++index) {
      const Case& refusal = cases[index];
      const std::filesystem::path directory =
          fresh_directory("import_refusal_" + std::to_string(index));
      write_crafted(directory, refusal.crafted);
      if (refusal.drop_file) {
        std::filesystem::remove(directory / "elevation.bin");
      }
      TerrainScene scene = contract_scene(14);
      scene.layers_import = directory.string();
      CreatedModel model;
      const CreateOutcome outcome = setup.plugin.create(scene_yaml(scene), model);
      bool created_and_prepared = outcome.created();
      if (created_and_prepared) {
        created_and_prepared =
            curf::is_ok(model.handle.object->prepare(setup.runtime.run_context()));
        cudaStreamSynchronize(setup.runtime.stream());
      }
      if (refusal.accepted) {
        log.is_true(refusal.name + ": accepted", created_and_prepared, outcome.detail());
      } else {
        log.is_true(refusal.name + ": refused at create or prepare", !created_and_prepared);
      }
      model.reset();
      std::filesystem::remove_all(directory);
    }
    return log.finish();
  }

  // ======================================================================================
  // determinism: the same scene twice (two runtimes, interleaved) gives bit-identical files,
  // manifests and samples
  // ======================================================================================

  int determinism() {
    CheckLog log("terrain.layers.determinism");
    ModelSetup first_setup;
    ModelSetup second_setup;
    const std::filesystem::path first = fresh_directory("determinism_a");
    const std::filesystem::path second = fresh_directory("determinism_b");
    const std::filesystem::path third = fresh_directory("determinism_c");
    if (!start(log, first_setup) || !start(log, second_setup)) {
      return log.finish();
    }
    TerrainScene scene = contract_scene(11);
    CreatedModel model_a;
    CreatedModel model_b;
    scene.layers_export = first.string();
    const std::string yaml_a = scene_yaml(scene);
    scene.layers_export = second.string();
    const std::string yaml_b = scene_yaml(scene);
    // Both created, then prepared in the reverse order on different streams and pools.
    if (!create_model(log, first_setup, yaml_a, model_a) ||
        !create_model(log, second_setup, yaml_b, model_b) ||
        !quiet_status_ok(log,
                         "prepare B",
                         model_b.handle.object->prepare(second_setup.runtime.run_context())) ||
        !quiet_status_ok(log,
                         "prepare A",
                         model_a.handle.object->prepare(first_setup.runtime.run_context())) ||
        !cuda_ok(log, "synchronize", cudaDeviceSynchronize())) {
      return log.finish();
    }
    first_setup.runtime.lease_workspace(log, *model_a.handle.object);
    second_setup.runtime.lease_workspace(log, *model_b.handle.object);
    HostLayers a;
    HostLayers b;
    HostLayers c;
    if (!read_layers(log, first, a) || !read_layers(log, second, b)) {
      return log.finish();
    }
    same_files(log, "two models, same seed", a, b, all_layer_names(), true);
    log.is_true("manifests equal", json_equal(a.manifest.document, b.manifest.document));
    // A third model after other GPU work (the two models above still hold their memory).
    if (generate_layers(log, first_setup, contract_scene(11), third, c)) {
      same_files(log, "a third model after other GPU work", a, c, all_layer_names(), true);
    }
    const PointQuery query = comparison_points(1301);
    std::vector<float> sampled_a;
    std::vector<float> sampled_b;
    if (reserve_samples(log,
                        *model_a.environment(),
                        first_setup.runtime,
                        {1000, 1, kTerrainFields}) &&
        reserve_samples(log,
                        *model_b.environment(),
                        second_setup.runtime,
                        {1000, 1, kTerrainFields}) &&
        sample_query(log,
                     *model_a.environment(),
                     first_setup.runtime,
                     query,
                     kTerrainFields,
                     "sample A",
                     sampled_a) &&
        sample_query(log,
                     *model_b.environment(),
                     second_setup.runtime,
                     query,
                     kTerrainFields,
                     "sample B",
                     sampled_b)) {
      same_bits(log, "sample() of the two models", sampled_b, sampled_a);
    }
    for (const auto& directory : {first, second, third}) {
      remove_if_passed(log, directory);
    }
    return log.finish();
  }

  // ======================================================================================
  // seed_independence: different seeds give different layers and instances
  // ======================================================================================

  int seed_independence() {
    CheckLog log("terrain.layers.seed_independence");
    ModelSetup setup;
    const std::filesystem::path first = fresh_directory("seeds_a");
    const std::filesystem::path second = fresh_directory("seeds_b");
    HostLayers a;
    HostLayers b;
    if (!start(log, setup) || !generate_layers(log, setup, contract_scene(11), first, a) ||
        !generate_layers(log, setup, contract_scene(12), second, b)) {
      return log.finish();
    }
    log.at_least("elevation cells differing",
                 differing_fraction(a.raw.at("elevation"), b.raw.at("elevation"), 4),
                 0.99);
    log.at_least("land_cover cells differing",
                 differing_fraction(a.raw.at("land_cover"), b.raw.at("land_cover"), 1),
                 0.05);
    log.at_least("canopy_top cells differing",
                 differing_fraction(a.raw.at("canopy_top"), b.raw.at("canopy_top"), 4),
                 0.01);
    // Stems of A with a stem of B within 1 mm.
    std::vector<Point> stems_b;
    for (std::size_t k = 0; k < b.instances.count; ++k) {
      stems_b.push_back({b.instances.at("x_m")[k], b.instances.at("y_m")[k]});
    }
    std::vector<Point> combined = stems_b;
    for (std::size_t k = 0; k < a.instances.count; ++k) {
      combined.push_back({a.instances.at("x_m")[k], a.instances.at("y_m")[k]});
    }
    NeighborGrid neighbors(combined, 1.0);
    std::int64_t coincident = 0;
    for (std::size_t k = stems_b.size(); k < combined.size(); ++k) {
      bool found = false;
      neighbors.for_each_within(k, 1e-3, [&](std::size_t other, double) {
        found = found || other < stems_b.size();
      });
      coincident += found ? 1 : 0;
    }
    log.at_most("share of A's stems within 1 mm of a stem of B",
                static_cast<double>(coincident) /
                    static_cast<double>(std::max<std::size_t>(a.instances.count, 1)),
                0.01);
    remove_if_passed(log, first);
    remove_if_passed(log, second);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  static const std::array<NamedCheck, 7> checks{{
      {"manifest", manifest},
      {"round_trip", round_trip},
      {"partial_import", partial_import},
      {"import_analytic_plane", import_analytic_plane},
      {"import_refusals", import_refusals},
      {"determinism", determinism},
      {"seed_independence", seed_independence},
  }};
  return dispatch(argc, argv, checks, true);
}

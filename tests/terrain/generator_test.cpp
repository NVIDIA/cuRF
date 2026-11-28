// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Generator statistics of curf.terrain.surface (land cover, soil, vegetation and crown
// variation): class fractions against the request, soil inside the soil prior and wetter in
// valleys, crop rows, the instance table and its exclusions, canopy layers against the instance
// table, Poisson-disk stand spacing, correlated stand heights, clustered isolated vegetation
// against a CSR envelope, the 2 % zero-mean crown area and volume rule, the canopy_gain layer
// and crown_scale. Every expected value comes from the inputs, closed forms or an independent
// host simulation; the model's layers are only measured.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <curf/core/rng.hpp>
#include <filesystem>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "device_support.hpp"
#include "host_numerics.hpp"
#include "layer_files.hpp"
#include "layer_reference.hpp"
#include "point_patterns.hpp"

namespace {

  using namespace terrain_test;

  // ---- Frozen constants ----

  constexpr std::uint64_t kFirstStatisticsSeed = 201;
  constexpr int kFractionSeeds = 8;    // land_cover
  constexpr int kVegetationSeeds = 4;  // instances to clustering
  constexpr std::uint64_t kFirstWetnessSeed = 251;
  constexpr int kWetnessSeeds = 4;
  constexpr std::uint64_t kFirstCrownSeed = 301;
  constexpr int kCrownSeeds = 4;

  constexpr double kFractionMeanZ = 5.0;        // seed mean: t with M - 1 = 7 dof, two-sided 0.16 %
  constexpr double kFractionScatterZ = 4.0;     // fraction per seed and class
  constexpr double kFractionAllowance = 0.005;  // fractions: half a percentage point of the scene
  constexpr double kVoronoiAreaFactor = 1.28;   // 1 + Var(A)/E[A]^2 of a Poisson-Voronoi cell
  constexpr double kCoverConsistency = 0.03;    // canopy: 2 % rule + overlap and supersampling
  constexpr double kStandCoverLow = 0.5;        // canopy stand cover
  constexpr double kSpacingMeanHigh = 2.0;      // mean NN / exclusion distance in [1, 2]
  constexpr int kCorrelogramBins = 16;          // height_correlation: bins of l/4 to 4 l
  constexpr int kPermutations = 199;            // height_correlation
  constexpr int kCsrSimulations = 199;          // clustering
  constexpr double kClusteringRadiusStep_m = 1.0;  // clustering: r = 1 .. 60 m
  constexpr int kClusteringRadii = 60;
  constexpr std::size_t kMinimumPattern = 30;  // clustering: points needed for a gated test
  constexpr double kCrownRule = 0.02;          // crown_variation: the 2 % rule
  constexpr double kCrownZ = 3.0;              // crown_variation: + 3 SE of the population mean
  constexpr double kCrownReach = 1.6;          // stamped crowns: cells within 1.6 a + lean + 2 L

  // The soil prior.
  constexpr double kMoistureLow = 0.09;
  constexpr double kMoistureHigh = 0.31;
  constexpr double kRmsLow_m = 0.0025;
  constexpr double kRmsHigh_m = 0.029;
  constexpr double kCorrelationLow_m = 0.013;
  constexpr double kCorrelationHigh_m = 0.097;

  // ---- The instance table as rows ----

  struct Tree {
    double x = 0.0;
    double y = 0.0;
    double ground = 0.0;
    double height = 0.0;
    double a = 0.0;  // crown semi-major, m
    double b = 0.0;  // crown semi-minor, m
    double rotation = 0.0;
    double base = 0.0;
    double lean_azimuth = 0.0;
    double lean = 0.0;
    double trunk = 0.0;
    int template_id = 0;
    int process = 0;

    double radius() const { return std::sqrt(a * b); }  // area-equivalent crown radius
    double reach() const { return kCrownReach * a + height * std::tan(std::abs(lean)); }
  };

  std::vector<Tree> trees_of(const Instances& table) {
    std::vector<Tree> trees(table.count);
    const auto column = [&](const char* name) { return table.at(name); };
    const auto x = column("x_m");
    const auto y = column("y_m");
    const auto ground = column("ground_elevation_m");
    const auto height = column("height_m");
    const auto a = column("crown_semi_major_m");
    const auto b = column("crown_semi_minor_m");
    const auto rotation = column("crown_rotation_rad");
    const auto base = column("crown_base_m");
    const auto lean_azimuth = column("lean_azimuth_rad");
    const auto lean = column("lean_angle_rad");
    const auto trunk = column("trunk_diameter_m");
    const auto template_id = column("template_id");
    const auto process = column("process_id");
    if (x.size() != table.count || process.size() != table.count) {
      return {};
    }
    for (std::size_t k = 0; k < table.count; ++k) {
      trees[k] = {x[k],
                  y[k],
                  ground[k],
                  height[k],
                  a[k],
                  b[k],
                  rotation[k],
                  base[k],
                  lean_azimuth[k],
                  lean[k],
                  trunk[k],
                  static_cast<int>(template_id[k]),
                  static_cast<int>(process[k])};
    }
    return trees;
  }

  bool is_tree_template(int id) { return id == kBroadleaf || id == kConifer; }

  // ---- Seeds ----

  // Generates `count` seeds of a scene from `first`, calling visit(seed index, layers) for each;
  // each export is deleted after its visit unless the log has failed.
  bool for_each_seed(CheckLog& log,
                     ModelSetup& setup,
                     const std::function<TerrainScene(std::uint64_t)>& scene_of,
                     std::uint64_t first,
                     int count,
                     const std::string& name,
                     const std::function<void(int, const HostLayers&)>& visit) {
    for (int s = 0; s < count; ++s) {
      const std::uint64_t seed = first + static_cast<std::uint64_t>(s);
      const std::filesystem::path directory = fresh_directory(name + "_" + std::to_string(seed));
      HostLayers layers;
      if (!generate_layers(log, setup, scene_of(seed), directory, layers)) {
        return false;
      }
      visit(s, layers);
      remove_if_passed(log, directory);
    }
    return true;
  }

  std::vector<std::size_t> cells_of_classes(const HostLayers& layers,
                                            const std::array<bool, kClassCount>& wanted) {
    std::vector<std::size_t> cells;
    for (std::size_t cell = 0; cell < layers.grid().cells(); ++cell) {
      if (wanted[layers.classes()[cell]]) {
        cells.push_back(cell);
      }
    }
    return cells;
  }

  std::uint8_t class_at(const HostLayers& layers, double x, double y) {
    const auto [i, j] = nearest_cell(layers.grid(), x, y);
    return layers.classes()[cell_index(layers.grid(), i, j)];
  }

  // ======================================================================================
  // land_cover: class fractions, class ids, soil prior, crop rows
  // ======================================================================================

  int land_cover() {
    CheckLog log("terrain.generator.land_cover");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const TerrainScene reference = statistics_scene(kFirstStatisticsSeed);
    const ClassFractions requested = *reference.fractions;
    const double parcel_area = *reference.parcel_size_m * *reference.parcel_size_m;
    std::array<std::vector<double>, kClassCount> measured;
    const bool generated = for_each_seed(
        log,
        setup,
        statistics_scene,
        kFirstStatisticsSeed,
        kFractionSeeds,
        "land_cover",
        [&](int s, const HostLayers& layers) {
          const LayerGrid& grid = layers.grid();
          const std::string seed = " (seed " + std::to_string(kFirstStatisticsSeed + s) + ")";
          std::array<std::int64_t, 256> counts{};
          for (const std::uint8_t c : layers.classes()) {
            ++counts[c];
          }
          std::int64_t unknown = 0;
          for (int c = kClassCount; c < 256; ++c) {
            unknown += counts[c];
          }
          log.equal("cells with a class id above 7" + seed, unknown, 0);
          const double cells = static_cast<double>(grid.cells());
          for (int c = 0; c < kClassCount; ++c) {
            const double fraction = static_cast<double>(counts[c]) / cells;
            measured[c].push_back(fraction);
            // Per seed, against the independent-parcel area-sampling SE.
            const double f = requested[c];
            const double sigma =
                std::sqrt(f * (1.0 - f) * kVoronoiAreaFactor * parcel_area / grid.area_m2());
            log.near_abs(std::string("fraction ") + kClassKeys[c] + seed,
                         fraction,
                         f,
                         kFractionScatterZ * sigma + kFractionAllowance);
          }
          // Soil layers inside the soil prior and the schema ranges on soil-bearing classes.
          const auto& moisture = layers.layer("soil_moisture");
          const auto& rms = layers.layer("soil_rms_height");
          const auto& correlation = layers.layer("soil_correlation_length");
          const auto& rows = layers.layer("row_direction");
          std::int64_t moisture_out = 0;
          std::int64_t rms_out = 0;
          std::int64_t correlation_out = 0;
          std::int64_t rows_wrong = 0;
          for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
            const std::uint8_t c = layers.classes()[cell];
            if (c <= kForestConifer) {
              moisture_out +=
                  moisture[cell] >= kMoistureLow && moisture[cell] <= kMoistureHigh ? 0 : 1;
              rms_out += rms[cell] >= std::max(kRmsLow_m, (*reference.rms_height_m)[0]) &&
                                 rms[cell] <= std::min(kRmsHigh_m, (*reference.rms_height_m)[1])
                             ? 0
                             : 1;
              correlation_out +=
                  correlation[cell] >=
                              std::max(kCorrelationLow_m, (*reference.correlation_length_m)[0]) &&
                          correlation[cell] <=
                              std::min(kCorrelationHigh_m, (*reference.correlation_length_m)[1])
                      ? 0
                      : 1;
            }
            // Finite in [0, pi) exactly on crop cells, NaN elsewhere.
            const bool crop = c == kCrop;
            const bool valid = crop ? (rows[cell] >= 0.0F && rows[cell] < static_cast<float>(kPi))
                                    : std::isnan(rows[cell]);
            rows_wrong += valid ? 0 : 1;
          }
          log.equal("soil_moisture outside [0.09, 0.31] on soil classes" + seed, moisture_out, 0);
          log.equal("soil_rms_height outside the schema range and prior" + seed, rms_out, 0);
          log.equal("soil_correlation_length outside the schema range and prior" + seed,
                    correlation_out,
                    0);
          log.equal("row_direction not in [0, pi) on crop or not NaN elsewhere" + seed,
                    rows_wrong,
                    0);
        });
    if (!generated) {
      return log.finish();
    }
    // The seed mean against the request, with the observed between-seed SE.
    for (int c = 0; c < kClassCount; ++c) {
      const double mean = mean_of(measured[c]);
      const double se = sd_of(measured[c]) / std::sqrt(static_cast<double>(kFractionSeeds));
      log.near_abs(std::string("mean fraction ") + kClassKeys[c],
                   mean,
                   requested[c],
                   kFractionMeanZ * se + kFractionAllowance);
    }
    return log.finish();
  }

  // ======================================================================================
  // valley_wetness: So2, wetter in valleys (paired valley_wetness 1 vs 0, same seed)
  // ======================================================================================

  // Mean moisture of the lowest-elevation quartile of soil cells minus that of the highest.
  double valley_contrast(const HostLayers& layers) {
    const auto& elevation = layers.layer("elevation");
    const auto& moisture = layers.layer("soil_moisture");
    std::vector<double> heights;
    for (std::size_t cell = 0; cell < layers.grid().cells(); ++cell) {
      if (layers.classes()[cell] <= kForestConifer) {
        heights.push_back(elevation[cell]);
      }
    }
    const double low = quantile_of(heights, 0.25);
    const double high = quantile_of(heights, 0.75);
    double wet = 0.0;
    double dry = 0.0;
    std::int64_t wet_count = 0;
    std::int64_t dry_count = 0;
    for (std::size_t cell = 0; cell < layers.grid().cells(); ++cell) {
      if (layers.classes()[cell] > kForestConifer) {
        continue;
      }
      if (elevation[cell] <= low) {
        wet += moisture[cell];
        ++wet_count;
      } else if (elevation[cell] >= high) {
        dry += moisture[cell];
        ++dry_count;
      }
    }
    return wet / static_cast<double>(wet_count) - dry / static_cast<double>(dry_count);
  }

  int valley_wetness() {
    CheckLog log("terrain.generator.valley_wetness");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    std::vector<double> contrast_on;
    std::vector<double> contrast_off;
    for_each_seed(
        log,
        setup,
        [](std::uint64_t seed) { return wetness_scene(seed, 1.0); },
        kFirstWetnessSeed,
        kWetnessSeeds,
        "wetness_on",
        [&](int, const HostLayers& layers) { contrast_on.push_back(valley_contrast(layers)); });
    for_each_seed(
        log,
        setup,
        [](std::uint64_t seed) { return wetness_scene(seed, 0.0); },
        kFirstWetnessSeed,
        kWetnessSeeds,
        "wetness_off",
        [&](int, const HostLayers& layers) { contrast_off.push_back(valley_contrast(layers)); });
    if (contrast_on.size() != static_cast<std::size_t>(kWetnessSeeds) ||
        contrast_off.size() != contrast_on.size()) {
      return log.finish();
    }
    for (int s = 0; s < kWetnessSeeds; ++s) {
      const std::string seed = " (seed " + std::to_string(kFirstWetnessSeed + s) + ")";
      log.at_least("So2 valley minus ridge moisture with valley_wetness 1" + seed,
                   contrast_on[s],
                   0.0);
      log.at_least("So2 contrast increase from valley_wetness 0 to 1" + seed,
                   contrast_on[s] - contrast_off[s],
                   0.0);
    }
    return log.finish();
  }

  // ======================================================================================
  // instances: instance table, exclusions and processes
  // ======================================================================================

  int instances() {
    CheckLog log("terrain.generator.instances");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    for_each_seed(
        log,
        setup,
        statistics_scene,
        kFirstStatisticsSeed,
        kVegetationSeeds,
        "instances",
        [&](int s, const HostLayers& layers) {
          const std::string seed = " (seed " + std::to_string(kFirstStatisticsSeed + s) + ")";
          const std::vector<Tree> trees = trees_of(layers.instances);
          log.equal("instance rows readable with every column" + seed,
                    static_cast<std::int64_t>(trees.size()),
                    static_cast<std::int64_t>(layers.instances.count));
          std::array<std::int64_t, 5> processes{};
          std::int64_t bad_values = 0;
          std::int64_t outside = 0;
          std::int64_t on_water = 0;
          std::int64_t on_road = 0;
          std::int64_t stand_off_forest = 0;
          std::int64_t isolated_on_forest = 0;
          std::int64_t ground_mismatch = 0;
          for (const Tree& tree : trees) {
            const bool finite = std::isfinite(tree.x) && std::isfinite(tree.y) &&
                                std::isfinite(tree.ground) && std::isfinite(tree.height) &&
                                std::isfinite(tree.a) && std::isfinite(tree.b) &&
                                std::isfinite(tree.rotation) && std::isfinite(tree.base) &&
                                std::isfinite(tree.lean) && std::isfinite(tree.lean_azimuth) &&
                                std::isfinite(tree.trunk);
            const bool valid =
                finite && tree.template_id >= 0 && tree.template_id <= kHedgerow &&
                tree.process >= 0 && tree.process <= kRiparian && tree.height > 0.0 &&
                tree.b > 0.0 && tree.a >= tree.b && tree.base >= 0.0 && tree.base < tree.height &&
                tree.lean >= 0.0 && tree.lean < kPi / 4.0 &&
                (is_tree_template(tree.template_id) ? tree.trunk > 0.0 : tree.trunk >= 0.0);
            bad_values += valid ? 0 : 1;
            if (!valid) {
              continue;
            }
            ++processes[static_cast<std::size_t>(tree.process)];
            if (!inside_rectangle(layers.grid(), tree.x, tree.y)) {
              ++outside;
              continue;
            }
            const std::uint8_t c = class_at(layers, tree.x, tree.y);
            on_water += c == kWater ? 1 : 0;
            on_road += c == kRoad ? 1 : 0;
            stand_off_forest += tree.process == kStand && !is_forest(c) ? 1 : 0;
            isolated_on_forest += tree.process == kIsolated && is_forest(c) ? 1 : 0;
            const Expected expected = expected_row(layers, kBitElevation, tree.x, tree.y)[0];
            ground_mismatch += std::abs(tree.ground - expected.value) <=
                                       expected.tolerance + float_ulp(expected.value)
                                   ? 0
                                   : 1;
          }
          log.equal("rows with an invalid value" + seed, bad_values, 0);
          log.equal("stems outside the rectangle" + seed, outside, 0);
          log.equal("E stems on water" + seed, on_water, 0);
          log.equal("E stems on road" + seed, on_road, 0);
          log.equal("stand trees off forest cells" + seed, stand_off_forest, 0);
          log.equal("isolated instances on forest cells" + seed, isolated_on_forest, 0);
          log.equal("ground elevation differing from the bilinear elevation at the stem" + seed,
                    ground_mismatch,
                    0);
          for (int process = 0; process <= kRiparian; ++process) {
            log.at_least("instances of process " + std::to_string(process) + seed,
                         static_cast<double>(processes[static_cast<std::size_t>(process)]),
                         1.0);
          }
          const double area_km2 = layers.grid().area_m2() * 1e-6;
          log.note("isolated instances per km2 of scene" + seed + ": " +
                   format(static_cast<double>(processes[kIsolated]) / area_km2) +
                   " (requested trees " + format(*statistics_scene(0).isolated_trees_per_km2) +
                   ", reported)");
        });
    return log.finish();
  }

  // ======================================================================================
  // canopy: canopy layers against the instance table, stand crown cover
  // ======================================================================================

  std::vector<Footprint> footprints_of(const std::vector<Tree>& trees) {
    std::vector<Footprint> crowns;
    for (const Tree& tree : trees) {
      crowns.push_back(
          {tree.x, tree.y, tree.a, tree.b, tree.rotation, tree.template_id == kHedgerow});
    }
    return crowns;
  }

  int canopy() {
    CheckLog log("terrain.generator.canopy");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    for_each_seed(
        log,
        setup,
        statistics_scene,
        kFirstStatisticsSeed,
        kVegetationSeeds,
        "canopy",
        [&](int s, const HostLayers& layers) {
          const std::string seed = " (seed " + std::to_string(kFirstStatisticsSeed + s) + ")";
          const LayerGrid& grid = layers.grid();
          const auto& top = layers.layer("canopy_top");
          const auto& base = layers.layer("canopy_base");
          const auto& density = layers.layer("canopy_density");
          const auto& templates = layers.templates();
          const auto& elevation = layers.layer("elevation");
          const std::vector<Tree> trees = trees_of(layers.instances);
          // Upper bound of canopy_top per cell: the highest instance top whose reach covers the
          // cell, measured from the cell's own ground: stem ground + h - cell elevation.
          std::vector<double> bound(grid.cells(), 0.0);
          for (const Tree& tree : trees) {
            const double reach = tree.reach() + 2.0 * grid.spacing;
            const int i_low =
                std::max(0,
                         static_cast<int>(std::floor((tree.x - reach - grid.x0) / grid.spacing)));
            const int i_high =
                std::min(grid.nx - 1,
                         static_cast<int>(std::floor((tree.x + reach - grid.x0) / grid.spacing)));
            const int j_low =
                std::max(0,
                         static_cast<int>(std::floor((tree.y - reach - grid.y0) / grid.spacing)));
            const int j_high =
                std::min(grid.ny - 1,
                         static_cast<int>(std::floor((tree.y + reach - grid.y0) / grid.spacing)));
            for (int j = j_low; j <= j_high; ++j) {
              for (int i = i_low; i <= i_high; ++i) {
                const double cx = grid.x0 + (i + 0.5) * grid.spacing;
                const double cy = grid.y0 + (j + 0.5) * grid.spacing;
                if (std::hypot(cx - tree.x, cy - tree.y) <= reach) {
                  const std::size_t cell = cell_index(grid, i, j);
                  double& value = bound[cell];
                  value =
                      std::max(value,
                               tree.ground + tree.height - static_cast<double>(elevation[cell]));
                }
              }
            }
          }
          std::int64_t empty_wrong = 0;
          std::int64_t canopy_wrong = 0;
          std::int64_t above_bound = 0;
          for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
            if (templates[cell] == kNoTemplate) {
              empty_wrong +=
                  top[cell] == 0.0F && base[cell] == 0.0F && density[cell] == 0.0F ? 0 : 1;
              continue;
            }
            canopy_wrong += templates[cell] <= kHedgerow && density[cell] > 0.0F &&
                                    density[cell] <= 1.0F && base[cell] >= 0.0F &&
                                    base[cell] < top[cell]
                                ? 0
                                : 1;
            above_bound += top[cell] <= bound[cell] * (1.0 + 1e-6) + 1e-4 ? 0 : 1;
          }
          log.equal("cells without canopy whose top, base or density is not 0" + seed,
                    empty_wrong,
                    0);
          log.equal("canopy cells with an invalid template, density or base >= top" + seed,
                    canopy_wrong,
                    0);
          log.equal("canopy cells above every instance in reach (or orphaned)" + seed,
                    above_bound,
                    0);
          // Crown cover: the density layer against the union of the instance crowns.
          const std::vector<double> cover = union_cover(grid, footprints_of(trees));
          double layer_all = 0.0;
          double union_all = 0.0;
          double layer_stand = 0.0;
          double union_stand = 0.0;
          std::int64_t stand_cells = 0;
          for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
            layer_all += density[cell];
            union_all += cover[cell];
            if (is_forest(layers.classes()[cell])) {
              layer_stand += density[cell];
              union_stand += cover[cell];
              ++stand_cells;
            }
          }
          log.near_rel("scene crown area: density layer / union of instance crowns" + seed,
                       layer_all / union_all,
                       1.0,
                       kCoverConsistency);
          log.near_rel("stand crown area: density layer / union of instance crowns" + seed,
                       layer_stand / union_stand,
                       1.0,
                       kCoverConsistency);
          log.within("stand crown-cover fraction (mean density over forest cells)" + seed,
                     layer_stand / static_cast<double>(stand_cells),
                     kStandCoverLow,
                     1.0);
        });
    return log.finish();
  }

  // ======================================================================================
  // poisson_disk: stand trees keep the exclusion distance; mean spacing within [1, 2] of it
  // ======================================================================================

  int poisson_disk() {
    CheckLog log("terrain.generator.poisson_disk");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const double spacing_factor = *statistics_scene(0).stand_spacing;
    for_each_seed(
        log,
        setup,
        statistics_scene,
        kFirstStatisticsSeed,
        kVegetationSeeds,
        "poisson_disk",
        [&](int s, const HostLayers& layers) {
          const std::string seed = " (seed " + std::to_string(kFirstStatisticsSeed + s) + ")";
          std::vector<Tree> stand;
          for (const Tree& tree : trees_of(layers.instances)) {
            if (tree.process == kStand && is_tree_template(tree.template_id)) {
              stand.push_back(tree);
            }
          }
          if (!log.at_least("stand trees" + seed, static_cast<double>(stand.size()), 100.0)) {
            return;
          }
          std::vector<Point> stems;
          double largest_radius = 0.0;
          double largest_coordinate = 0.0;
          for (const Tree& tree : stand) {
            stems.push_back({tree.x, tree.y});
            largest_radius = std::max(largest_radius, tree.radius());
            largest_coordinate = std::max({largest_coordinate, std::abs(tree.x), std::abs(tree.y)});
          }
          const double rounding = 4.0 * float_ulp(largest_coordinate);
          const double largest_exclusion = 2.0 * spacing_factor * largest_radius;
          NeighborGrid neighbors(stems, std::max(largest_exclusion, 1.0));
          std::int64_t violations = 0;
          for (std::size_t i = 0; i < stems.size(); ++i) {
            neighbors.for_each_within(i, largest_exclusion, [&](std::size_t j, double d) {
              if (j > i &&
                  d < spacing_factor * (stand[i].radius() + stand[j].radius()) - rounding) {
                ++violations;
              }
            });
          }
          log.equal("stand-tree pairs closer than stand_spacing (R_i + R_j)" + seed, violations, 0);
          // Interior trees: at least 2 x the largest exclusion distance from any non-forest cell.
          const LayerGrid& grid = layers.grid();
          std::vector<char> open(grid.cells(), 0);
          for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
            open[cell] = is_forest(layers.classes()[cell]) ? 0 : 1;
          }
          const std::vector<double> to_open = distance_transform(grid, open);
          std::vector<double> ratios;
          for (std::size_t i = 0; i < stems.size(); ++i) {
            const auto [ci, cj] = nearest_cell(grid, stems[i].x, stems[i].y);
            if (to_open[cell_index(grid, ci, cj)] < 2.0 * largest_exclusion) {
              continue;
            }
            const auto [nearest, d] = neighbors.nearest(i, 4.0 * largest_exclusion);
            if (nearest < stems.size()) {
              ratios.push_back(d /
                               (spacing_factor * (stand[i].radius() + stand[nearest].radius())));
            }
          }
          if (log.at_least("interior stand trees" + seed,
                           static_cast<double>(ratios.size()),
                           50.0)) {
            log.within("mean nearest-neighbor distance / exclusion distance" + seed,
                       mean_of(ratios),
                       1.0,
                       kSpacingMeanHigh);
            log.note("P95 of nearest-neighbor distance / exclusion distance" + seed + ": " +
                     format(quantile_of(ratios, 0.95)) + " (reported)");
          }
        });
    return log.finish();
  }

  // ======================================================================================
  // height_correlation: stand-tree heights are spatially correlated at the requested scale
  // ======================================================================================

  int height_correlation() {
    CheckLog log("terrain.generator.height_correlation");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const double length = *statistics_scene(0).height_correlation_m;
    for_each_seed(
        log,
        setup,
        statistics_scene,
        kFirstStatisticsSeed,
        kVegetationSeeds,
        "height_correlation",
        [&](int s, const HostLayers& layers) {
          const std::string seed = " (seed " + std::to_string(kFirstStatisticsSeed + s) + ")";
          std::vector<Point> stems;
          std::vector<double> heights;
          std::vector<int> templates;
          for (const Tree& tree : trees_of(layers.instances)) {
            if (tree.process == kStand && is_tree_template(tree.template_id)) {
              stems.push_back({tree.x, tree.y});
              heights.push_back(tree.height);
              templates.push_back(tree.template_id);
            }
          }
          // Standardize per template (broadleaf and conifer stands differ in mean height).
          for (const int id : {static_cast<int>(kBroadleaf), static_cast<int>(kConifer)}) {
            std::vector<double> group;
            for (std::size_t k = 0; k < heights.size(); ++k) {
              if (templates[k] == id) {
                group.push_back(heights[k]);
              }
            }
            const double mean = mean_of(group);
            const double sd = sd_of(group);
            for (std::size_t k = 0; k < heights.size(); ++k) {
              if (templates[k] == id) {
                heights[k] = sd > 0.0 ? (heights[k] - mean) / sd : 0.0;
              }
            }
          }
          if (!log.at_least("stand trees" + seed, static_cast<double>(stems.size()), 200.0)) {
            return;
          }
          const Correlogram correlogram = moran_correlogram(stems,
                                                            heights,
                                                            length / 4.0,
                                                            kCorrelogramBins,
                                                            kPermutations,
                                                            9000 + static_cast<std::uint64_t>(s));
          log.at_least("first-bin height correlation above every permutation" + seed,
                       correlogram.correlation[0],
                       std::nextafter(correlogram.first_bin_null_max,
                                      std::numeric_limits<double>::infinity()));
          log.within("1/e correlation distance (m)" + seed,
                     one_over_e_distance(correlogram),
                     0.5 * length,
                     2.0 * length);
          std::string curve;
          for (std::size_t bin = 0; bin < correlogram.correlation.size(); ++bin) {
            curve += (bin == 0 ? "" : " ") + format(correlogram.correlation[bin], 3);
          }
          log.note("correlogram per " + format(length / 4.0) + " m" + seed + ": " + curve);
        });
    return log.finish();
  }

  // ======================================================================================
  // clustering: isolated trees and shrubs are clustered, never CSR (Ripley's L envelope)
  // ======================================================================================

  int clustering() {
    CheckLog log("terrain.generator.clustering");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    std::vector<double> radii;
    for (int r = 1; r <= kClusteringRadii; ++r) {
      radii.push_back(r * kClusteringRadiusStep_m);
    }
    for_each_seed(
        log,
        setup,
        statistics_scene,
        kFirstStatisticsSeed,
        kVegetationSeeds,
        "clustering",
        [&](int s, const HostLayers& layers) {
          const std::string seed = " (seed " + std::to_string(kFirstStatisticsSeed + s) + ")";
          std::vector<Tree> isolated;
          for (const Tree& tree : trees_of(layers.instances)) {
            if (tree.process == kIsolated) {
              isolated.push_back(tree);
            }
          }
          struct Group {
            const char* name;
            std::function<bool(const Tree&)> member;
            bool gated_when_few;
          };
          const std::vector<Group> groups{
              {"isolated trees",
               [](const Tree& t) { return is_tree_template(t.template_id); },
               true},
              {"isolated trees and shrubs", [](const Tree&) { return true; }, true},
              {"isolated shrubs",
               [](const Tree& t) { return t.template_id == kShrubTemplate; },
               false},
          };
          for (const Group& group : groups) {
            std::vector<Point> points;
            std::array<std::int64_t, kClassCount> per_class{};
            for (const Tree& tree : isolated) {
              if (group.member(tree)) {
                points.push_back({tree.x, tree.y});
                ++per_class[class_at(layers, tree.x, tree.y)];
              }
            }
            if (points.size() < kMinimumPattern) {
              if (group.gated_when_few) {
                log.at_least(std::string(group.name) + " count" + seed,
                             static_cast<double>(points.size()),
                             static_cast<double>(kMinimumPattern));
              } else {
                log.note(std::string(group.name) + seed + ": " + std::to_string(points.size()) +
                         " points, too few for the test (reported)");
              }
              continue;
            }
            // The window: every cell of the classes that hold at least 5 % of the group's stems.
            std::array<bool, kClassCount> window_classes{};
            for (int c = 0; c < kClassCount; ++c) {
              window_classes[c] = per_class[c] >= 0.05 * static_cast<double>(points.size());
            }
            const std::vector<std::size_t> window = cells_of_classes(layers, window_classes);
            const ClusteringResult result = clustering_test(points,
                                                            layers.grid(),
                                                            window,
                                                            radii,
                                                            kCsrSimulations,
                                                            7000 + static_cast<std::uint64_t>(s));
            log.equal(
                std::string(
                    "CSR simulations with a maximum studentized L deviation >= the observed, ") +
                    group.name + " (n " + std::to_string(points.size()) + ")" + seed,
                result.exceeding,
                0);
            log.note(std::string(group.name) + seed + ": D_obs " + format(result.statistic) +
                     ", L(10 m) " + format(result.observed[9]) + " vs CSR " +
                     format(result.null_mean[9]) + " +- " + format(result.null_sd[9]));
          }
        });
    return log.finish();
  }

  // ======================================================================================
  // crown_variation: instance crowns and stamped crowns keep area and volume zero-mean within 2 %
  // (variations on against variations off, same seeds)
  // ======================================================================================

  // Nominal crown radius and crown base against height per template, from a variations-off
  // run: sorted samples with linear interpolation (never extrapolated).
  struct Nominal {
    std::vector<double> height;
    std::vector<double> radius;
    std::vector<double> base;

    bool covers(double h) const {
      return !height.empty() && h >= height.front() && h <= height.back();
    }

    std::pair<double, double> at(double h) const {
      const auto upper = std::lower_bound(height.begin(), height.end(), h);
      const std::size_t high =
          std::min<std::size_t>(static_cast<std::size_t>(upper - height.begin()),
                                height.size() - 1);
      const std::size_t low = high == 0 ? 0 : high - 1;
      const double span = height[high] - height[low];
      const double t = span > 0.0 ? (h - height[low]) / span : 0.0;
      return {radius[low] + t * (radius[high] - radius[low]),
              base[low] + t * (base[high] - base[low])};
    }
  };

  struct Stamped {
    double area_ratio = 0.0;    // sum density L^2 / (pi a b)
    double volume_ratio = 0.0;  // sum (top - base) density L^2 / (a b (h - base))
  };

  // Stamped area and volume of the isolated trees whose reach overlaps no other instance's.
  std::vector<Stamped> stamped_isolated(const HostLayers& layers, const std::vector<Tree>& trees) {
    const LayerGrid& grid = layers.grid();
    std::vector<Point> stems;
    double largest_reach = 0.0;
    for (const Tree& tree : trees) {
      stems.push_back({tree.x, tree.y});
      largest_reach = std::max(largest_reach, tree.reach());
    }
    NeighborGrid neighbors(stems, std::max(2.0 * largest_reach + 4.0 * grid.spacing, 1.0));
    const auto& top = layers.layer("canopy_top");
    const auto& base = layers.layer("canopy_base");
    const auto& density = layers.layer("canopy_density");
    std::vector<Stamped> result;
    for (std::size_t k = 0; k < trees.size(); ++k) {
      const Tree& tree = trees[k];
      if (tree.process != kIsolated || !is_tree_template(tree.template_id)) {
        continue;
      }
      const double reach = tree.reach() + 2.0 * grid.spacing;
      bool alone = true;
      neighbors.for_each_within(k,
                                2.0 * largest_reach + 4.0 * grid.spacing,
                                [&](std::size_t j, double d) {
                                  alone =
                                      alone && d > reach + trees[j].reach() + 2.0 * grid.spacing;
                                });
      if (!alone || !inside_rectangle(grid, tree.x - reach, tree.y - reach) ||
          !inside_rectangle(grid, tree.x + reach, tree.y + reach)) {
        continue;
      }
      double area = 0.0;
      double volume = 0.0;
      const int i_low = static_cast<int>(std::floor((tree.x - reach - grid.x0) / grid.spacing));
      const int i_high = static_cast<int>(std::floor((tree.x + reach - grid.x0) / grid.spacing));
      const int j_low = static_cast<int>(std::floor((tree.y - reach - grid.y0) / grid.spacing));
      const int j_high = static_cast<int>(std::floor((tree.y + reach - grid.y0) / grid.spacing));
      for (int j = std::max(j_low, 0); j <= std::min(j_high, grid.ny - 1); ++j) {
        for (int i = std::max(i_low, 0); i <= std::min(i_high, grid.nx - 1); ++i) {
          const double cx = grid.x0 + (i + 0.5) * grid.spacing;
          const double cy = grid.y0 + (j + 0.5) * grid.spacing;
          if (std::hypot(cx - tree.x, cy - tree.y) > reach) {
            continue;
          }
          const std::size_t cell = cell_index(grid, i, j);
          area += density[cell] * grid.spacing * grid.spacing;
          volume += (top[cell] - base[cell]) * density[cell] * grid.spacing * grid.spacing;
        }
      }
      result.push_back(
          {area / (kPi * tree.a * tree.b), volume / (tree.a * tree.b * (tree.height - tree.base))});
    }
    return result;
  }

  int crown_variation() {
    CheckLog log("terrain.generator.crown_variation");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    std::map<int, Nominal> nominal;
    std::vector<Stamped> stamped_off;
    std::vector<Tree> trees_on;
    std::vector<Stamped> stamped_on;
    // Variations off: the nominal allometry and the stamping's own discretization.
    std::map<int, std::vector<std::array<double, 3>>> samples;
    for_each_seed(
        log,
        setup,
        [](std::uint64_t seed) { return crown_scene(seed, false); },
        kFirstCrownSeed,
        kCrownSeeds,
        "crown_off",
        [&](int s, const HostLayers& layers) {
          const std::string seed = " (seed " + std::to_string(kFirstCrownSeed + s) + ")";
          const std::vector<Tree> trees = trees_of(layers.instances);
          std::int64_t varied = 0;
          for (const Tree& tree : trees) {
            varied += std::abs(tree.a - tree.b) <= 1e-6 * tree.a && tree.lean == 0.0 ? 0 : 1;
            samples[tree.template_id].push_back({tree.height, tree.radius(), tree.base});
          }
          log.equal("variations off: crowns with a != b or a lean" + seed, varied, 0);
          for (const Stamped& one : stamped_isolated(layers, trees)) {
            stamped_off.push_back(one);
          }
        });
    for (auto& [id, points] : samples) {
      std::sort(points.begin(), points.end());
      Nominal& curve = nominal[id];
      std::int64_t not_a_function = 0;
      for (std::size_t k = 0; k < points.size(); ++k) {
        // Radius and base are functions of height: neighbors within 0.5 m of height agree to 1 %.
        if (k > 0 && k + 1 < points.size() && points[k + 1][0] - points[k - 1][0] <= 0.5 &&
            points[k + 1][0] > points[k - 1][0]) {
          const double t =
              (points[k][0] - points[k - 1][0]) / (points[k + 1][0] - points[k - 1][0]);
          const double radius = points[k - 1][1] + t * (points[k + 1][1] - points[k - 1][1]);
          not_a_function += std::abs(points[k][1] - radius) <= 0.01 * points[k][1] ? 0 : 1;
        }
        if (curve.height.empty() || points[k][0] > curve.height.back()) {
          curve.height.push_back(points[k][0]);
          curve.radius.push_back(points[k][1]);
          curve.base.push_back(points[k][2]);
        }
      }
      log.equal("template " + std::to_string(id) + ": off-run radius not a function of height",
                not_a_function,
                0);
    }
    for_each_seed(
        log,
        setup,
        [](std::uint64_t seed) { return crown_scene(seed, true); },
        kFirstCrownSeed,
        kCrownSeeds,
        "crown_on",
        [&](int, const HostLayers& layers) {
          const std::vector<Tree> trees = trees_of(layers.instances);
          trees_on.insert(trees_on.end(), trees.begin(), trees.end());
          for (const Stamped& one : stamped_isolated(layers, trees)) {
            stamped_on.push_back(one);
          }
        });
    // Per template, the population means of a b / R_nom^2 and of the crown volume ratio.
    for (const int id : {static_cast<int>(kBroadleaf),
                         static_cast<int>(kConifer),
                         static_cast<int>(kShrubTemplate)}) {
      const Nominal& curve = nominal[id];
      std::vector<double> area;
      std::vector<double> volume;
      for (const Tree& tree : trees_on) {
        if (tree.template_id != id || !curve.covers(tree.height)) {
          continue;
        }
        const auto [radius, base] = curve.at(tree.height);
        area.push_back(tree.a * tree.b / (radius * radius));
        volume.push_back(tree.a * tree.b * (tree.height - tree.base) /
                         (radius * radius * (tree.height - base)));
      }
      const std::string name = "template " + std::to_string(id);
      if (id == kShrubTemplate && area.size() < 100) {
        log.note(name + ": " + std::to_string(area.size()) + " shrubs, too few to gate (reported)");
        continue;
      }
      if (!log.at_least(name + " instances inside the off-run height range",
                        static_cast<double>(area.size()),
                        100.0)) {
        continue;
      }
      const double root = std::sqrt(static_cast<double>(area.size()));
      log.near_abs(name + " mean crown area / nominal",
                   mean_of(area),
                   1.0,
                   kCrownRule + kCrownZ * sd_of(area) / root);
      log.near_abs(name + " mean crown volume / nominal",
                   mean_of(volume),
                   1.0,
                   kCrownRule + kCrownZ * sd_of(volume) / root);
    }
    // Stamped isolated crowns, on against off.
    if (log.at_least("isolated stamped crowns, variations off",
                     static_cast<double>(stamped_off.size()),
                     50.0) &&
        log.at_least("isolated stamped crowns, variations on",
                     static_cast<double>(stamped_on.size()),
                     50.0)) {
      for (const bool area : {true, false}) {
        std::vector<double> on;
        std::vector<double> off;
        for (const Stamped& one : stamped_on) {
          on.push_back(area ? one.area_ratio : one.volume_ratio);
        }
        for (const Stamped& one : stamped_off) {
          off.push_back(area ? one.area_ratio : one.volume_ratio);
        }
        const double mean_on = mean_of(on);
        const double mean_off = mean_of(off);
        const double se_on = sd_of(on) / std::sqrt(static_cast<double>(on.size()));
        const double se_off = sd_of(off) / std::sqrt(static_cast<double>(off.size()));
        const double se = std::sqrt(se_on * se_on / (mean_off * mean_off) +
                                    mean_on * mean_on * se_off * se_off /
                                        (mean_off * mean_off * mean_off * mean_off));
        log.near_abs(
            std::string("stamped crown ") + (area ? "area" : "volume") + " ratio, on / off",
            mean_on / mean_off,
            1.0,
            kCrownRule + kCrownZ * se);
      }
    }
    return log.finish();
  }

  // ======================================================================================
  // canopy_gain: the layer's rules, determinism and switch; every canopy cell against a
  // host FP64 evaluation of the frozen formula for an instance in reach; the unit mean and the
  // log spread over the trees
  // ======================================================================================

  constexpr std::uint64_t kGainSeed = 401;
  constexpr double kGainZ = 4.0;          // statistical gates: +- 4 standard errors
  constexpr double kGainRelative = 1e-6;  // f32 storage (6e-8) of an FP64 value, with margin
  constexpr std::size_t kGainTrees = 1000;
  // Stream ids of generator/vegetation_random.hpp (frozen: ids append, never renumber).
  constexpr std::uint64_t kGainTreeStream = 9;
  constexpr std::uint64_t kGainClumpStream = 10;

  // g of instance `id` at (x, y): exp(a_t z_t - a_t^2/2) exp(a_c z_c - a_c^2/2), a = dB ln(10)/10;
  // z_t keyed by the id, z_c the id's bilinear value noise on the clump lattice, normalized by
  // the root sum of the squared weights (vegetation_stamping.cu).
  struct GainReference {
    double tree_np;
    double clump_np;
    double clump_scale_m;
    std::uint64_t tree_key;
    std::uint64_t clump_key;

    GainReference(double tree_db, double clump_db, double scale_m)
        : tree_np(tree_db * std::log(10.0) / 10.0),
          clump_np(clump_db * std::log(10.0) / 10.0),
          clump_scale_m(scale_m),
          tree_key(key(kGainTreeStream)),
          clump_key(key(kGainClumpStream)) {}

    static std::uint64_t key(std::uint64_t stream) {
      constexpr std::uint64_t kNamespace = 0x4b8f2bb652eaee2eULL;
      return curf::rng::make_key(0, kNamespace, stream).k0;
    }

    // Box-Muller from the block's first two words: (0, 1) from 23 bits, [0, 1) from 24 bits.
    static double normal(std::uint64_t key,
                         std::uint32_t c0,
                         std::uint32_t c1,
                         std::uint32_t c2,
                         std::uint32_t c3) {
      const curf::rng::Words words = curf::rng::philox4x32_10({{c0, c1, c2, c3}}, key);
      const double open = (static_cast<double>(words.v[0] >> 9) + 0.5) * 0x1p-23;
      const double angle = 2.0 * kPi * static_cast<double>(words.v[1] >> 8) * 0x1p-24;
      return std::sqrt(-2.0 * std::log(open)) * std::cos(angle);
    }

    double at(std::uint64_t id, double x, double y) const {
      const auto low = static_cast<std::uint32_t>(id);
      const auto high = static_cast<std::uint32_t>(id >> 32);
      const double z_tree = normal(tree_key, low, high, 0, 0);
      const double u = x / clump_scale_m;
      const double v = y / clump_scale_m;
      const double fx = std::floor(u);
      const double fy = std::floor(v);
      double sum = 0.0;
      double squares = 0.0;
      for (int dj = 0; dj <= 1; ++dj) {
        for (int di = 0; di <= 1; ++di) {
          const double w =
              (di == 0 ? 1.0 - (u - fx) : u - fx) * (dj == 0 ? 1.0 - (v - fy) : v - fy);
          const auto node_i = static_cast<std::int32_t>(fx) + di;
          const auto node_j = static_cast<std::int32_t>(fy) + dj;
          sum += w * normal(clump_key,
                            low,
                            high,
                            static_cast<std::uint32_t>(node_i),
                            static_cast<std::uint32_t>(node_j));
          squares += w * w;
        }
      }
      const double z_clump = sum / std::sqrt(squares);
      return std::exp(tree_np * z_tree - 0.5 * tree_np * tree_np) *
             std::exp(clump_np * z_clump - 0.5 * clump_np * clump_np);
    }
  };

  struct GainMatch {
    std::int64_t canopy_cells = 0;
    std::int64_t unmatched = 0;      // canopy cells matching no instance in reach
    std::vector<double> stem_gains;  // per broadleaf or conifer tree that wins its own stem cell
  };

  // Matches every canopy cell against the host gain of the instances whose reach covers it.
  GainMatch match_gain(const HostLayers& layers, const GainReference& reference) {
    const LayerGrid& grid = layers.grid();
    const auto& gain = layers.layer("canopy_gain");
    const auto& templates = layers.templates();
    const std::vector<Tree> trees = trees_of(layers.instances);
    std::vector<char> matched(grid.cells(), 0);
    GainMatch result;
    for (std::size_t k = 0; k < trees.size(); ++k) {
      const Tree& tree = trees[k];
      const std::uint64_t id = layers.instances.instance_id[k];
      const auto [stem_i, stem_j] = nearest_cell(grid, tree.x, tree.y);
      const double reach = tree.reach() + 2.0 * grid.spacing;
      const int i_low =
          std::max(0, static_cast<int>(std::floor((tree.x - reach - grid.x0) / grid.spacing)));
      const int i_high =
          std::min(grid.nx - 1,
                   static_cast<int>(std::floor((tree.x + reach - grid.x0) / grid.spacing)));
      const int j_low =
          std::max(0, static_cast<int>(std::floor((tree.y - reach - grid.y0) / grid.spacing)));
      const int j_high =
          std::min(grid.ny - 1,
                   static_cast<int>(std::floor((tree.y + reach - grid.y0) / grid.spacing)));
      for (int j = j_low; j <= j_high; ++j) {
        for (int i = i_low; i <= i_high; ++i) {
          const std::size_t cell = cell_index(grid, i, j);
          // Only the winning crown supplies g, and the winner also sets the cell's template.
          if (templates[cell] == kNoTemplate || templates[cell] != tree.template_id) {
            continue;
          }
          const double cx = grid.x0 + (i + 0.5) * grid.spacing;
          const double cy = grid.y0 + (j + 0.5) * grid.spacing;
          const double expected = reference.at(id, cx, cy);
          if (std::abs(static_cast<double>(gain[cell]) - expected) > kGainRelative * expected) {
            continue;
          }
          matched[cell] = 1;
          if (i == stem_i && j == stem_j && is_tree_template(tree.template_id)) {
            result.stem_gains.push_back(gain[cell]);
          }
        }
      }
    }
    for (std::size_t cell = 0; cell < grid.cells(); ++cell) {
      if (templates[cell] != kNoTemplate) {
        ++result.canopy_cells;
        result.unmatched += matched[cell] != 0 ? 0 : 1;
      }
    }
    return result;
  }

  // Cells whose gain is not finite and > 0, and cells without canopy whose gain is not 1.
  void gain_rules(CheckLog& log, const std::string& what, const HostLayers& layers) {
    const auto& gain = layers.layer("canopy_gain");
    std::int64_t invalid = 0;
    std::int64_t empty_not_one = 0;
    for (std::size_t cell = 0; cell < layers.grid().cells(); ++cell) {
      invalid += std::isfinite(gain[cell]) && gain[cell] > 0.0F ? 0 : 1;
      empty_not_one += layers.templates()[cell] != kNoTemplate || gain[cell] == 1.0F ? 0 : 1;
    }
    log.equal(what + ": cells whose canopy_gain is not finite and > 0", invalid, 0);
    log.equal(what + ": cells without canopy whose canopy_gain is not 1", empty_not_one, 0);
  }

  std::int64_t cells_not_one(const HostLayers& layers) {
    std::int64_t count = 0;
    for (const float value : layers.layer("canopy_gain")) {
      count += value == 1.0F ? 0 : 1;
    }
    return count;
  }

  int canopy_gain() {
    CheckLog log("terrain.generator.canopy_gain");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    const TerrainScene scene = statistics_scene(kGainSeed);
    const auto run = [&](const std::string& name, const TerrainScene& variant, HostLayers& layers) {
      const std::filesystem::path directory = fresh_directory("canopy_gain_" + name);
      const bool ok = generate_layers(log, setup, variant, directory, layers);
      remove_if_passed(log, directory);
      return ok;
    };
    // The defaults: tree_db 3.5, clump_db 2, clump_scale_m 1.
    constexpr double kTreeDb = 3.5;
    constexpr double kClumpDb = 2.0;
    constexpr double kClumpScale_m = 1.0;
    HostLayers first;
    HostLayers second;
    if (!run("first", scene, first) || !run("second", scene, second)) {
      return log.finish();
    }
    same_bits(log,
              "canopy_gain of the same scene twice",
              second.raw.at("canopy_gain"),
              first.raw.at("canopy_gain"));
    gain_rules(log, "defaults", first);

    const GainMatch match = match_gain(first, GainReference(kTreeDb, kClumpDb, kClumpScale_m));
    log.at_least("canopy cells", static_cast<double>(match.canopy_cells), 1e4);
    log.equal("canopy cells whose gain matches no instance in reach (host FP64, rel 1e-6)",
              match.unmatched,
              0);
    const std::size_t n = match.stem_gains.size();
    if (log.at_least("trees winning their own stem cell",
                     static_cast<double>(n),
                     static_cast<double>(kGainTrees))) {
      // ln g ~ N(-a^2/2, a^2), a^2 = a_t^2 + a_c^2: E g = 1, Var g = e^(a^2) - 1.
      const double spread_db = std::hypot(kTreeDb, kClumpDb);
      const double a = spread_db * std::log(10.0) / 10.0;
      std::vector<double> gain_db;
      for (const double g : match.stem_gains) {
        gain_db.push_back(10.0 * std::log10(g));
      }
      const double root = std::sqrt(static_cast<double>(n));
      log.near_abs("mean g over the trees (unit mean)",
                   mean_of(match.stem_gains),
                   1.0,
                   kGainZ * std::sqrt(std::expm1(a * a)) / root);
      log.near_abs("mean 10 log10 g over the trees (-a^2/2 in dB)",
                   mean_of(gain_db),
                   -0.5 * a * a * 10.0 / std::log(10.0),
                   kGainZ * spread_db / root);
      log.near_abs("SD of 10 log10 g over the trees = sqrt(tree_db^2 + clump_db^2)",
                   sd_of(gain_db),
                   spread_db,
                   kGainZ * spread_db / std::sqrt(2.0 * static_cast<double>(n - 1)));
    }

    // clump_db 0: g is the winning tree's factor alone, constant over its crown.
    TerrainScene per_tree = scene;
    per_tree.clump_db = 0.0;
    HostLayers trees_only;
    if (run("per_tree", per_tree, trees_only)) {
      gain_rules(log, "clump_db 0", trees_only);
      const GainMatch only = match_gain(trees_only, GainReference(kTreeDb, 0.0, kClumpScale_m));
      log.equal(
          "clump_db 0: canopy cells whose gain is not the per-tree factor of an instance in reach",
          only.unmatched,
          0);
      // Per tree a single value: distinct gains at most the instance count.
      std::vector<float> distinct;
      for (std::size_t cell = 0; cell < trees_only.grid().cells(); ++cell) {
        if (trees_only.templates()[cell] != kNoTemplate) {
          distinct.push_back(trees_only.layer("canopy_gain")[cell]);
        }
      }
      std::sort(distinct.begin(), distinct.end());
      distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
      log.at_most("clump_db 0: distinct canopy_gain values / instances",
                  static_cast<double>(distinct.size()),
                  static_cast<double>(trees_only.instances.count));
    }
    // The switch: variations false, and both spreads 0, give 1 everywhere.
    TerrainScene off = scene;
    off.variations = false;
    HostLayers layers_off;
    if (run("variations_off", off, layers_off)) {
      log.equal("variations false: cells whose canopy_gain is not 1", cells_not_one(layers_off), 0);
    }
    TerrainScene flat = scene;
    flat.tree_db = 0.0;
    flat.clump_db = 0.0;
    HostLayers layers_flat;
    if (run("spreads_zero", flat, layers_flat)) {
      log.equal("tree_db 0 and clump_db 0: cells whose canopy_gain is not 1",
                cells_not_one(layers_flat),
                0);
      same_bits(log,
                "spreads 0: canopy_template unchanged",
                layers_flat.raw.at("canopy_template"),
                first.raw.at("canopy_template"));
    }
    return log.finish();
  }

  // ======================================================================================
  // crown_scale: broadleaf and conifer crown diameters scale by crown_scale against the
  // crown_scale 1 allometry, shrub and hedgerow crowns do not; the J17 stem diameter and the
  // stand spacing follow
  // ======================================================================================

  constexpr double kCrownScale = 1.8;
  constexpr double kAllometryRelative =
      0.01;  // as crown_variation: neighbors in height agree to 1 %
  // J17 Appendix S4 Table S4 stem exponents: D ~ (H CD)^beta.
  constexpr double kStemBetaBroadleaf = 0.730;
  constexpr double kStemBetaConifer = 0.748;

  // Crown radius and trunk diameter against height per template (variations off), sorted.
  struct Allometry {
    std::vector<std::array<double, 3>> points;  // height, radius, trunk

    bool covers(double h) const {
      return !points.empty() && h >= points.front()[0] && h <= points.back()[0];
    }

    std::array<double, 2> at(double h) const {
      const auto upper =
          std::lower_bound(points.begin(), points.end(), std::array<double, 3>{h, -1.0, -1.0});
      const std::size_t high =
          std::min<std::size_t>(static_cast<std::size_t>(upper - points.begin()),
                                points.size() - 1);
      const std::size_t low = high == 0 ? 0 : high - 1;
      const double span = points[high][0] - points[low][0];
      const double t = span > 0.0 ? (h - points[low][0]) / span : 0.0;
      return {points[low][1] + t * (points[high][1] - points[low][1]),
              points[low][2] + t * (points[high][2] - points[low][2])};
    }
  };

  int crown_scale() {
    CheckLog log("terrain.generator.crown_scale");
    ModelSetup setup;
    if (!start(log, setup)) {
      return log.finish();
    }
    TerrainScene unit = statistics_scene(kGainSeed);
    unit.variations = false;
    TerrainScene scaled = unit;
    scaled.crown_scale = kCrownScale;
    HostLayers unit_layers;
    HostLayers scaled_layers;
    const std::filesystem::path unit_directory = fresh_directory("crown_scale_1");
    const std::filesystem::path scaled_directory = fresh_directory("crown_scale_1p8");
    if (!generate_layers(log, setup, unit, unit_directory, unit_layers) ||
        !generate_layers(log, setup, scaled, scaled_directory, scaled_layers)) {
      return log.finish();
    }
    std::map<int, Allometry> nominal;
    std::vector<double> hedgerow_unit;
    for (const Tree& tree : trees_of(unit_layers.instances)) {
      if (tree.template_id == kHedgerow) {
        hedgerow_unit.push_back(tree.b);
      } else {
        nominal[tree.template_id].points.push_back({tree.height, tree.radius(), tree.trunk});
      }
    }
    for (auto& [id, curve] : nominal) {
      std::sort(curve.points.begin(), curve.points.end());
    }
    struct Ratios {
      std::int64_t count = 0;
      std::int64_t radius_off = 0;
      std::int64_t trunk_off = 0;
    };
    std::map<int, Ratios> ratios;
    std::vector<double> hedgerow_scaled;
    std::vector<Tree> stand;
    for (const Tree& tree : trees_of(scaled_layers.instances)) {
      if (tree.template_id == kHedgerow) {
        hedgerow_scaled.push_back(tree.b);
        continue;
      }
      if (tree.process == kStand && is_tree_template(tree.template_id)) {
        stand.push_back(tree);
      }
      const Allometry& curve = nominal[tree.template_id];
      if (!curve.covers(tree.height)) {
        continue;
      }
      const bool is_tree = is_tree_template(tree.template_id);
      const double scale = is_tree ? kCrownScale : 1.0;
      const auto [radius, trunk] = curve.at(tree.height);
      Ratios& r = ratios[tree.template_id];
      ++r.count;
      r.radius_off +=
          std::abs(tree.radius() / radius - scale) <= kAllometryRelative * scale ? 0 : 1;
      if (is_tree) {
        const double trunk_scale =
            std::pow(kCrownScale,
                     tree.template_id == kBroadleaf ? kStemBetaBroadleaf : kStemBetaConifer);
        r.trunk_off +=
            std::abs(tree.trunk / trunk - trunk_scale) <= kAllometryRelative * trunk_scale ? 0 : 1;
      } else {
        r.trunk_off += tree.trunk == 0.0 ? 0 : 1;
      }
    }
    for (const int id : {static_cast<int>(kBroadleaf),
                         static_cast<int>(kConifer),
                         static_cast<int>(kShrubTemplate)}) {
      const std::string name = "template " + std::to_string(id);
      const Ratios& r = ratios[id];
      if (!log.at_least(name + ": instances inside the crown_scale 1 height range",
                        static_cast<double>(r.count),
                        id == kShrubTemplate ? 20.0 : 100.0)) {
        continue;
      }
      log.equal(name + ": crown radius / crown_scale 1 radius at the height off " +
                    format(id == kShrubTemplate ? 1.0 : kCrownScale) + " by > 1 %",
                r.radius_off,
                0);
      log.equal(
          name + (id == kShrubTemplate
                      ? ": trunk diameter not 0"
                      : ": trunk diameter / crown_scale 1 trunk off crown_scale^beta by > 1 %"),
          r.trunk_off,
          0);
    }
    const auto all_equal = [](const std::vector<double>& values, double value) {
      return std::all_of(values.begin(), values.end(), [&](double v) { return v == value; });
    };
    if (log.at_least("hedgerow segments", static_cast<double>(hedgerow_scaled.size()), 20.0) &&
        log.at_least("hedgerow segments, crown_scale 1",
                     static_cast<double>(hedgerow_unit.size()),
                     20.0)) {
      log.is_true("hedgerow semi-minor axes equal at crown_scale 1 and 1.8",
                  all_equal(hedgerow_scaled, hedgerow_unit.front()) &&
                      all_equal(hedgerow_unit, hedgerow_unit.front()));
    }
    // The stand Poisson-disk radius follows the scaled crowns: d >= s (R_i + R_j) with R scaled.
    const double spacing_factor = *unit.stand_spacing;
    if (log.at_least("stand trees at crown_scale 1.8", static_cast<double>(stand.size()), 100.0)) {
      std::vector<Point> stems;
      double largest_radius = 0.0;
      double largest_coordinate = 0.0;
      for (const Tree& tree : stand) {
        stems.push_back({tree.x, tree.y});
        largest_radius = std::max(largest_radius, tree.radius());
        largest_coordinate = std::max({largest_coordinate, std::abs(tree.x), std::abs(tree.y)});
      }
      const double rounding = 4.0 * float_ulp(largest_coordinate);
      const double largest_exclusion = 2.0 * spacing_factor * largest_radius;
      NeighborGrid neighbors(stems, std::max(largest_exclusion, 1.0));
      std::int64_t violations = 0;
      for (std::size_t i = 0; i < stems.size(); ++i) {
        neighbors.for_each_within(i, largest_exclusion, [&](std::size_t j, double d) {
          if (j > i && d < spacing_factor * (stand[i].radius() + stand[j].radius()) - rounding) {
            ++violations;
          }
        });
      }
      log.equal("crown_scale 1.8: stand-tree pairs closer than stand_spacing (R_i + R_j)",
                violations,
                0);
      std::int64_t unit_stand = 0;
      for (const Tree& tree : trees_of(unit_layers.instances)) {
        unit_stand += tree.process == kStand && is_tree_template(tree.template_id) ? 1 : 0;
      }
      log.note("stand trees at crown_scale 1 / 1.8: " + std::to_string(unit_stand) + " / " +
               std::to_string(stand.size()) + " (reported; 1.8^2 = 3.24 for a full packing)");
    }
    remove_if_passed(log, unit_directory);
    remove_if_passed(log, scaled_directory);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  static const std::array<NamedCheck, 10> checks{{
      {"land_cover", land_cover},
      {"valley_wetness", valley_wetness},
      {"instances", instances},
      {"canopy", canopy},
      {"poisson_disk", poisson_disk},
      {"height_correlation", height_correlation},
      {"clustering", clustering},
      {"crown_variation", crown_variation},
      {"canopy_gain", canopy_gain},
      {"crown_scale", crown_scale},
  }};
  return dispatch(argc, argv, checks, true);
}

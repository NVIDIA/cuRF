// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Forest stands: thresholded correlated noise with a terrain preference, matched to the
 * forest fraction exactly, split into broadleaf and conifer by a second field.
 */
#include <algorithm>
#include <cmath>

#include "generator/land_cover_scratch.hpp"
#include "generator/raster_ops.cuh"
#include "generator/spectral_field.hpp"
#include "generator/stands.hpp"

namespace curf::terrain {
  namespace {
    constexpr std::uint64_t kStandStage = 0x038266290ba0544aULL;
    constexpr std::uint64_t kSplitStage = 0xa674a6432c26a60eULL;

    // Stand noise scale: parcel_size_m * (kClumpingBase + kClumpingSlope * clumping).
    constexpr double kClumpingBase = 0.25;
    constexpr double kClumpingSlope = 2.75;
    constexpr double kDetailScale = 0.2;  // edge detail at a fifth of the stand scale
    constexpr double kDetailRatio = 0.3;  // its standard deviation against the main one
    constexpr double kSplitScale = 1.5;   // the broadleaf/conifer field, against the stand scale
    constexpr double kMinimumScaleCells = 4.0;
    // Terrain preference weights: valleys (standardized elevation), gentle slopes (slope against
    // the scene rms slope) and north-facing aspect.
    constexpr double kValleyWeight = 0.7;
    constexpr double kGentleWeight = 0.5;
    constexpr double kAspectWeight = 0.3;

    // Central differences, one-sided on the border cells (dz/dx, dz/dy).
    __device__ inline void gradient(const float* elevation,
                                    std::int64_t i,
                                    std::int64_t j,
                                    std::int64_t nx,
                                    std::int64_t ny,
                                    double spacing,
                                    double& slope_x,
                                    double& slope_y) {
      const std::int64_t west = i > 0 ? i - 1 : i;
      const std::int64_t east = i < nx - 1 ? i + 1 : i;
      const std::int64_t south = j > 0 ? j - 1 : j;
      const std::int64_t north = j < ny - 1 ? j + 1 : j;
      slope_x = east > west
                    ? (static_cast<double>(elevation[j * nx + east]) - elevation[j * nx + west]) /
                          (spacing * (east - west))
                    : 0.0;
      slope_y = north > south
                    ? (static_cast<double>(elevation[north * nx + i]) - elevation[south * nx + i]) /
                          (spacing * (north - south))
                    : 0.0;
    }

    struct ElevationValue {
      const float* elevation;
      __device__ bool operator()(std::size_t cell, double& value) const {
        value = elevation[cell];
        return true;
      }
    };

    struct SlopeSquared {
      const float* elevation;
      std::int32_t nx;
      std::int32_t ny;
      double spacing;
      __device__ bool operator()(std::size_t cell, double& value) const {
        const std::int64_t j = static_cast<std::int64_t>(cell / static_cast<std::size_t>(nx));
        const std::int64_t i = static_cast<std::int64_t>(cell) - j * nx;
        double slope_x = 0.0;
        double slope_y = 0.0;
        gradient(elevation, i, j, nx, ny, spacing, slope_x, slope_y);
        value = slope_x * slope_x + slope_y * slope_y;
        return true;
      }
    };

    using raster::clamp_to;

    // Stand candidates (unassigned cells) by descending score n + p T, ties by the cell
    // index. The noise keeps its full weight at every preference, so forest_clumping shapes the
    // stands whatever terrain_preference is. The forest cells are an exact rank of the score,
    // so its scale does not change the forest fraction.
    struct StandKey {
      const std::uint8_t* land_cover;
      const float* elevation;
      const float* noise;  // padded rows of `stride` floats
      std::int64_t stride;
      std::int32_t nx;
      std::int32_t ny;
      double spacing;
      double mean_elevation;
      double inverse_elevation_sd;  // 0 for a flat field
      double inverse_rms_slope;     // 0 for a flat field
      double preference;
      __device__ bool operator()(std::size_t cell, std::uint64_t& key) const {
        if (land_cover[cell] != raster::kUnassigned) return false;
        const std::int64_t j = static_cast<std::int64_t>(cell / static_cast<std::size_t>(nx));
        const std::int64_t i = static_cast<std::int64_t>(cell) - j * nx;
        double slope_x = 0.0;
        double slope_y = 0.0;
        gradient(elevation, i, j, nx, ny, spacing, slope_x, slope_y);
        const double standardized_height =
            (static_cast<double>(elevation[cell]) - mean_elevation) * inverse_elevation_sd;
        const double gentle =
            1.0 - ::sqrt(slope_x * slope_x + slope_y * slope_y) * inverse_rms_slope;
        const double aspect = -slope_y * inverse_rms_slope;  // downslope toward +y (north)
        const double terrain = -kValleyWeight * clamp_to(standardized_height, -3.0, 3.0) +
                               kGentleWeight * clamp_to(gentle, -3.0, 1.0) +
                               kAspectWeight * clamp_to(aspect, -1.0, 1.0);
        const double score = static_cast<double>(noise[j * stride + i]) + preference * terrain;
        key = raster::cell_key(static_cast<float>(-score), cell);
        return true;
      }
    };

    // Forest cells (marked conifer so far) by the split field, ties by the cell index.
    struct SplitKey {
      const std::uint8_t* land_cover;
      const float* noise;
      std::int64_t stride;
      std::int32_t nx;
      __device__ bool operator()(std::size_t cell, std::uint64_t& key) const {
        if (land_cover[cell] != id_of(LandClass::conifer_forest)) return false;
        const std::size_t j = cell / static_cast<std::size_t>(nx);
        const std::size_t i = cell - j * static_cast<std::size_t>(nx);
        key = raster::cell_key(noise[j * static_cast<std::size_t>(stride) + i], cell);
        return true;
      }
    };

    struct NotForest {
      const std::uint8_t* land_cover;
      __device__ bool operator()(std::size_t cell) const {
        return !is_forest(static_cast<LandClass>(land_cover[cell]));
      }
    };

    struct WriteStandKind {
      const std::uint8_t* land_cover;
      std::uint8_t* stand_kind;
      float edge_width_m;
      __device__ void operator()(std::size_t cell, float distance_m) const {
        const bool forest = is_forest(static_cast<LandClass>(land_cover[cell]));
        stand_kind[cell] =
            !forest ? kNoStand : (distance_m <= edge_width_m ? kStandEdge : kStandInterior);
      }
    };
  }  // namespace

  Status generate_stands(const SurfaceParams& params,
                         LayerSet& layers,
                         const GenerationContext& context) noexcept {
    const LayerGrid& grid = layers.grid();
    const std::size_t cells = grid.cell_count();
    const auto& fractions = params.land_cover.fractions;
    const double broadleaf_fraction = fractions[id_of(LandClass::broadleaf_forest)];
    const double conifer_fraction = fractions[id_of(LandClass::conifer_forest)];
    std::uint64_t forest_cells = raster::cells_of(broadleaf_fraction + conifer_fraction, cells);
    if (forest_cells == 0) return success();
    std::uint8_t* land_cover = layers.u8(LayerId::land_cover);
    const float* elevation = layers.f32(LayerId::elevation);

    raster::Workspace workspace(context);
    Status status = workspace.allocate();
    std::uint64_t open_cells = 0;
    if (is_ok(status))
      status = raster::count_cells(workspace, raster::IsUnassigned{land_cover}, cells, open_cells);
    raster::Moments height{};
    raster::Moments slope{};
    if (is_ok(status))
      status = raster::reduce_moments(workspace, ElevationValue{elevation}, cells, height);
    if (is_ok(status))
      status = raster::reduce_moments(workspace,
                                      SlopeSquared{elevation, grid.nx, grid.ny, grid.spacing_m},
                                      cells,
                                      slope);
    if (!is_ok(status)) return status;
    forest_cells = std::min(forest_cells, open_cells);
    if (forest_cells == 0) return success();
    const std::uint64_t broadleaf_cells =
        std::min(raster::cells_of(broadleaf_fraction, cells), forest_cells);

    const double scale_m =
        std::max(params.land_cover.parcel_size_m *
                     (kClumpingBase + kClumpingSlope * params.land_cover.forest_clumping),
                 kMinimumScaleCells * grid.spacing_m);
    SpectralField field(context);
    status = field.create(grid);
    if (is_ok(status))
      status = field.synthesize_smooth(raster::stage_key(params.seed, kStandStage),
                                       scale_m,
                                       kDetailScale * scale_m,
                                       kDetailRatio);
    if (!is_ok(status)) return status;
    const double rms_slope = std::sqrt(std::max(slope.mean, 0.0));
    const StandKey stand{land_cover,
                         elevation,
                         field.data(),
                         field.stride(),
                         grid.nx,
                         grid.ny,
                         grid.spacing_m,
                         height.mean,
                         height.standard_deviation > 0.0 ? 1.0 / height.standard_deviation : 0.0,
                         rms_slope > 0.0 ? 1.0 / rms_slope : 0.0,
                         params.land_cover.terrain_preference};
    std::uint64_t threshold = 0;
    status = raster::select_key(workspace, stand, cells, forest_cells - 1, threshold);
    if (is_ok(status))
      status = raster::mark_selected(workspace,
                                     stand,
                                     cells,
                                     threshold,
                                     id_of(LandClass::conifer_forest),
                                     land_cover);
    if (!is_ok(status) || broadleaf_cells == 0) return status;

    // Broadleaf: the lowest values of a coarser field among the stands; the rest stay conifer.
    status = field.synthesize_smooth(raster::stage_key(params.seed, kSplitStage),
                                     kSplitScale * scale_m,
                                     kDetailScale * kSplitScale * scale_m,
                                     kDetailRatio);
    const SplitKey split{land_cover, field.data(), field.stride(), grid.nx};
    if (is_ok(status))
      status = raster::select_key(workspace, split, cells, broadleaf_cells - 1, threshold);
    if (!is_ok(status)) return status;
    return raster::mark_selected(workspace,
                                 split,
                                 cells,
                                 threshold,
                                 id_of(LandClass::broadleaf_forest),
                                 land_cover);
  }

  Status compute_stand_kind(const LayerSet& layers,
                            const GenerationContext& context,
                            std::uint8_t* stand_kind) noexcept {
    const LayerGrid& grid = layers.grid();
    const auto* land_cover = static_cast<const std::uint8_t*>(layers.data(LayerId::land_cover));
    // Distances beyond the edge width only need to exceed it.
    return raster::distance_transform(
        context,
        NotForest{land_cover},
        WriteStandKind{land_cover, stand_kind, static_cast<float>(kStandEdgeWidth_m)},
        grid.nx,
        grid.ny,
        grid.spacing_m,
        kStandEdgeWidth_m + 2.0 * grid.spacing_m);
  }
}  // namespace curf::terrain

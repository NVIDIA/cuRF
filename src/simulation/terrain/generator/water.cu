// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Water to the requested fraction: an optional river along the steepest-descent path,
 * then the lowest cells filled to one flood level; and the distance to water.
 */
#include <algorithm>
#include <cmath>

#include "generator/land_cover_scratch.hpp"
#include "generator/raster_ops.cuh"
#include "generator/water.hpp"

namespace curf::terrain {
  namespace {
    constexpr std::uint32_t kNoLevel = 0xffffffffu;

    // The highest cell: maximum of (ordered elevation, complement of the cell index), so the
    // lowest index wins a tie. Order-independent (integer maximum).
    __global__ void highest_cell_kernel(const float* elevation,
                                        std::size_t cells,
                                        unsigned long long* best) {
      unsigned long long local = 0;
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        const unsigned long long key =
            (static_cast<unsigned long long>(raster::ordered_bits(elevation[cell])) << 32) |
            static_cast<unsigned long long>(0xffffffffu - static_cast<std::uint32_t>(cell));
        local = key > local ? key : local;
      }
      atomicMax(best, local);
    }

    // One thread: the D8 steepest-descent path (largest drop per unit distance; the first
    // neighbor in scan order on a tie) from the highest cell until no neighbor is lower.
    // Elevation strictly decreases along the path, so it never revisits a cell.
    __global__ void trace_river_kernel(const float* elevation,
                                       std::int32_t nx,
                                       std::int32_t ny,
                                       const unsigned long long* highest,
                                       std::int32_t max_steps,
                                       std::int32_t* path,
                                       std::int32_t* length) {
      if (blockIdx.x != 0 || threadIdx.x != 0) return;
      std::int64_t cell = 0xffffffffu - static_cast<std::uint32_t>(*highest & 0xffffffffull);
      std::int32_t steps = 0;
      path[steps++] = static_cast<std::int32_t>(cell);
      constexpr double kDiagonal = 1.4142135623730951;
      while (steps < max_steps) {
        const std::int64_t j = cell / nx;
        const std::int64_t i = cell - j * nx;
        const double here = elevation[cell];
        double best_drop = 0.0;
        std::int64_t best = -1;
        for (int dj = -1; dj <= 1; ++dj) {
          for (int di = -1; di <= 1; ++di) {
            if (di == 0 && dj == 0) continue;
            const std::int64_t ii = i + di;
            const std::int64_t jj = j + dj;
            if (ii < 0 || ii >= nx || jj < 0 || jj >= ny) continue;
            const std::int64_t neighbor = jj * nx + ii;
            const double drop =
                (here - elevation[neighbor]) / (di != 0 && dj != 0 ? kDiagonal : 1.0);
            if (drop > best_drop) {
              best_drop = drop;
              best = neighbor;
            }
          }
        }
        if (best < 0) break;
        cell = best;
        path[steps++] = static_cast<std::int32_t>(cell);
      }
      *length = steps;
    }

    // One thread per (path vertex, disc offset): the last `keep` vertices are stamped as water
    // discs of `radius` cells; each river cell keeps the lowest stamping vertex elevation
    // (integer minimum, order-independent).
    __global__ void stamp_river_kernel(const float* elevation,
                                       std::int32_t nx,
                                       std::int32_t ny,
                                       const std::int32_t* path,
                                       const std::int32_t* length,
                                       std::int32_t max_steps,
                                       std::int32_t keep,
                                       std::int32_t radius,
                                       std::uint8_t* land_cover,
                                       std::uint32_t* level) {
      const std::int64_t side = 2 * static_cast<std::int64_t>(radius) + 1;
      const std::size_t total =
          static_cast<std::size_t>(max_steps) * static_cast<std::size_t>(side * side);
      const std::int32_t steps = *length;
      const std::int32_t first = steps > keep ? steps - keep : 0;
      for (std::size_t t = raster::first_index(); t < total; t += raster::index_stride()) {
        const std::int64_t vertex =
            static_cast<std::int64_t>(t / static_cast<std::size_t>(side * side));
        if (vertex < first || vertex >= steps) continue;
        const std::int64_t offset = static_cast<std::int64_t>(t) - vertex * side * side;
        const std::int64_t oy = offset / side - radius;
        const std::int64_t ox = offset - (offset / side) * side - radius;
        if (ox * ox + oy * oy > static_cast<std::int64_t>(radius) * radius) continue;
        const std::int64_t center = path[vertex];
        const std::int64_t j = center / nx + oy;
        const std::int64_t i = center - (center / nx) * nx + ox;
        if (i < 0 || i >= nx || j < 0 || j >= ny) continue;
        const std::size_t cell = static_cast<std::size_t>(j * nx + i);
        land_cover[cell] = id_of(LandClass::water);
        atomicMin(&level[cell], raster::ordered_bits(elevation[center]));
      }
    }

    struct IsWater {
      const std::uint8_t* land_cover;
      __device__ bool operator()(std::size_t cell) const {
        return land_cover[cell] == id_of(LandClass::water);
      }
    };

    // Lake candidates: every cell not yet water, by elevation then cell index.
    struct LakeKey {
      const std::uint8_t* land_cover;
      const float* elevation;
      __device__ bool operator()(std::size_t cell, std::uint64_t& key) const {
        if (land_cover[cell] == id_of(LandClass::water)) return false;
        key = raster::cell_key(elevation[cell], cell);
        return true;
      }
    };

    // Marks the lake (keys <= threshold) and flattens the generated elevation.
    // Each thread reads and writes only its own cell.
    __global__ void fill_kernel(LakeKey lake,
                                std::size_t cells,
                                bool fill_lake,
                                std::uint64_t threshold,
                                float lake_level,
                                const std::uint32_t* river_level,
                                std::uint8_t* land_cover,
                                float* flatten) {
      for (std::size_t cell = raster::first_index(); cell < cells; cell += raster::index_stride()) {
        if (river_level[cell] != kNoLevel) {
          if (flatten != nullptr) flatten[cell] = raster::from_ordered_bits(river_level[cell]);
          continue;
        }
        std::uint64_t key = 0;
        if (fill_lake && lake(cell, key) && key <= threshold) {
          land_cover[cell] = id_of(LandClass::water);
          if (flatten != nullptr) flatten[cell] = lake_level;
        }
      }
    }

    struct WriteDistance {
      float* distance;
      __device__ void operator()(std::size_t cell, float value) const { distance[cell] = value; }
    };
  }  // namespace

  Status generate_water(const SurfaceParams& params,
                        LayerSet& layers,
                        const GenerationContext& context,
                        std::uint32_t* level) noexcept {
    const LayerGrid& grid = layers.grid();
    const std::size_t cells = grid.cell_count();
    const std::uint64_t water_cells =
        raster::cells_of(params.land_cover.fractions[id_of(LandClass::water)], cells);
    if (water_cells == 0) return success();
    const float* elevation = layers.f32(LayerId::elevation);
    std::uint8_t* land_cover = layers.u8(LayerId::land_cover);
    Status status =
        cuda_status(cudaMemsetAsync(level, 0xff, cells * sizeof(std::uint32_t), context.stream));
    if (!is_ok(status)) return status;

    // The river: its downstream part, about kRiverShare of the water area at most (each path
    // step adds about one river width of cells). A budget below kMinimumRiverSteps steps
    // leaves the river out, so the disc caps stay small against the budget.
    constexpr std::int64_t kMinimumRiverSteps = 8;
    const std::int32_t radius = std::max<std::int32_t>(
        1,
        static_cast<std::int32_t>(std::lround(0.5 * kRiverWidth_m / grid.spacing_m)));
    const std::int64_t keep =
        static_cast<std::int64_t>(kRiverShare * static_cast<double>(water_cells)) /
        (2 * radius + 1);
    if (params.land_cover.river && keep >= kMinimumRiverSteps) {
      const std::int32_t max_steps = 4 * (grid.nx + grid.ny);
      raster::DeviceBuffer path(context);
      status = path.allocate((static_cast<std::size_t>(max_steps) + 4) * sizeof(std::int32_t));
      raster::Workspace workspace(context);
      if (is_ok(status)) status = workspace.allocate();
      unsigned long long* highest = workspace.histogram();
      if (is_ok(status))
        status =
            cuda_status(cudaMemsetAsync(highest, 0, sizeof(unsigned long long), context.stream));
      if (is_ok(status)) {
        highest_cell_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(
            elevation,
            cells,
            highest);
        status = launch_status();
      }
      std::int32_t* vertices = path.as<std::int32_t>();
      std::int32_t* length = vertices + max_steps;
      if (is_ok(status)) {
        trace_river_kernel<<<1, 1, 0, context.stream>>>(elevation,
                                                        grid.nx,
                                                        grid.ny,
                                                        highest,
                                                        max_steps,
                                                        vertices,
                                                        length);
        status = launch_status();
      }
      const std::size_t stamps =
          static_cast<std::size_t>(max_steps) * (2 * radius + 1) * (2 * radius + 1);
      if (is_ok(status)) {
        stamp_river_kernel<<<raster::blocks_for(stamps), raster::kThreads, 0, context.stream>>>(
            elevation,
            grid.nx,
            grid.ny,
            vertices,
            length,
            max_steps,
            static_cast<std::int32_t>(std::min<std::int64_t>(keep, max_steps)),
            radius,
            land_cover,
            level);
        status = launch_status();
      }
      if (!is_ok(status)) return status;
    }

    raster::Workspace workspace(context);
    status = workspace.allocate();
    std::uint64_t river_cells = 0;
    if (is_ok(status))
      status = raster::count_cells(workspace, IsWater{land_cover}, cells, river_cells);
    if (!is_ok(status)) return status;
    const std::uint64_t lake_cells = water_cells > river_cells ? water_cells - river_cells : 0;
    const LakeKey lake{land_cover, elevation};
    std::uint64_t threshold = 0;
    if (lake_cells > 0)
      status = raster::select_key(workspace, lake, cells, lake_cells - 1, threshold);
    if (!is_ok(status)) return status;
    float* flatten =
        layers.layer_imported(LayerId::elevation) ? nullptr : layers.f32(LayerId::elevation);
    fill_kernel<<<raster::blocks_for(cells), raster::kThreads, 0, context.stream>>>(
        lake,
        cells,
        lake_cells > 0,
        threshold,
        raster::from_ordered_bits(static_cast<std::uint32_t>(threshold >> 32)),
        level,
        land_cover,
        flatten);
    return launch_status();
  }

  Status compute_water_distance(const LayerSet& layers,
                                const GenerationContext& context,
                                float* water_distance_m) noexcept {
    const LayerGrid& grid = layers.grid();
    const auto* land_cover = static_cast<const std::uint8_t*>(layers.data(LayerId::land_cover));
    return raster::distance_transform(context,
                                      IsWater{land_cover},
                                      WriteDistance{water_distance_m},
                                      grid.nx,
                                      grid.ny,
                                      grid.spacing_m,
                                      kWaterDistanceCap_m);
  }
}  // namespace curf::terrain

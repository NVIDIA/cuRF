// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The parcel and road steps of the generator: the field-parcel layout (a jittered
 * Voronoi tessellation), roads along a subset of its boundaries, the parcel classes, the crop
 * row directions and the parcel ids handed to the vegetation stage.
 */
#pragma once

#include <cstdint>
#include <curf/core/status.hpp>

#include "generator/device_buffer.hpp"
#include "generator/generator.hpp"

namespace curf::terrain {
  // Seeds of the parcel tessellation: one per lattice cell of spacing_m, jittered inside the
  // central 80 % of it, with a margin of two lattice cells around the layer rectangle.
  // Coordinates are relative to the layer origin.
  struct ParcelSeeds {
    const float2* seeds;  // [rows, columns]; the parcel id is row * columns + column
    std::int32_t columns;
    std::int32_t rows;
    float spacing_m;
  };

  class ParcelLayout {
   public:
    explicit ParcelLayout(const GenerationContext& context) noexcept
        : context_(context), seeds_(context) {}

    // The lattice spacing is max(parcel_size_m, 4 L), keeping the parcel count bounded.
    Status create(const SurfaceParams& params, const LayerGrid& grid) noexcept;
    ParcelSeeds seeds() const noexcept {
      return {seeds_.as<float2>(), columns_, rows_, spacing_m_};
    }
    std::int64_t parcel_count() const noexcept {
      return static_cast<std::int64_t>(columns_) * rows_;
    }

   private:
    const GenerationContext& context_;
    raster::DeviceBuffer seeds_;
    std::int32_t columns_ = 0;
    std::int32_t rows_ = 0;
    float spacing_m_ = 0.0f;
  };

  // The parcel (nearest seed) of every cell, whatever its class.
  Status assign_parcels(const ParcelLayout& layout,
                        const LayerGrid& grid,
                        const GenerationContext& context,
                        std::int32_t* parcel_id) noexcept;

  /**
   * On the cells still raster::kUnassigned, marks round(f_road N) cells as road (all the
   * candidates when fewer exist, with a warning in the log): cells within road_width_m / 2 of a
   * parcel boundary, taken in the lexicographic order (lattice line, boundary edge, position
   * along the line) of seeded priorities, so roads follow whole lattice lines and only
   * the last line taken is cut along its length. invalid_argument for a grid side above
   * kMaximumCellsPerSide cells.
   */
  Status generate_roads(const SurfaceParams& params,
                        LayerSet& layers,
                        const ParcelLayout& layout,
                        const GenerationContext& context) noexcept;

  /**
   * Gives each parcel one of bare soil, grass, crop and shrub so the class areas over the
   * cells still raster::kUnassigned meet round(f_c N), scaled to the area left: the parcels in
   * a seeded random order, each taking the class whose cumulative target its area midpoint
   * falls in (each class within half a parcel of its target).
   */
  Status assign_parcel_classes(const SurfaceParams& params,
                               LayerSet& layers,
                               const ParcelLayout& layout,
                               const std::int32_t* parcel_id,
                               const GenerationContext& context) noexcept;

  // Unless row_direction is imported: a seeded direction in [0, pi) per parcel on crop cells,
  // NaN elsewhere.
  Status generate_row_direction(const SurfaceParams& params,
                                LayerSet& layers,
                                const std::int32_t* parcel_id,
                                const GenerationContext& context) noexcept;

  // Keeps the parcel id on bare-soil, grass, crop and shrub cells and sets -1 elsewhere.
  Status restrict_parcels(const LayerSet& layers,
                          const GenerationContext& context,
                          std::int32_t* parcel_id) noexcept;
}  // namespace curf::terrain

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The generator orchestrator: elevation, water, forest stands,
 * the parcel layout with its roads and classes, crop rows, the land-cover scratch, the
 * vegetation stage and the soil, each step skipped for an imported layer and following the
 * imported ones.
 */
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <curf/core/diagnostics.hpp>

#include "generator/elevation.hpp"
#include "generator/generator.hpp"
#include "generator/land_cover_scratch.hpp"
#include "generator/parcels.hpp"
#include "generator/raster_ops.cuh"
#include "generator/soil.hpp"
#include "generator/stands.hpp"
#include "generator/vegetation.hpp"
#include "generator/water.hpp"

namespace curf::terrain {
  namespace {
    // The land-cover classes when land_cover is generated: water first (it may flatten the
    // generated elevation), forest on the rest, roads along the boundaries of the parcel layout
    // outside water and forest, then a class per parcel. `parcel_id` receives the parcel of
    // every cell; it is also the water stage's scratch.
    Status generate_land_cover(const SurfaceParams& params,
                               LayerSet& layers,
                               const ParcelLayout& layout,
                               const GenerationContext& context,
                               std::int32_t* parcel_id) noexcept {
      const LayerGrid& grid = layers.grid();
      Status status = cuda_status(cudaMemsetAsync(layers.u8(LayerId::land_cover),
                                                  raster::kUnassigned,
                                                  grid.cell_count(),
                                                  context.stream));
      if (is_ok(status))
        status =
            generate_water(params, layers, context, reinterpret_cast<std::uint32_t*>(parcel_id));
      if (is_ok(status)) status = generate_stands(params, layers, context);
      if (is_ok(status)) status = assign_parcels(layout, grid, context, parcel_id);
      if (is_ok(status)) status = generate_roads(params, layers, layout, context);
      if (is_ok(status)) status = assign_parcel_classes(params, layers, layout, parcel_id, context);
      return status;
    }

    struct HasValue {
      const std::uint8_t* layer;
      std::uint8_t value;
      __device__ bool operator()(std::size_t cell) const { return layer[cell] == value; }
    };

    // Logs the road and hedgerow cell counts of the final layers at debug level.
    Status log_linear_features(const SurfaceParams& params,
                               const LayerSet& layers,
                               const GenerationContext& context) noexcept {
      const std::size_t cells = layers.grid().cell_count();
      const auto* land_cover = static_cast<const std::uint8_t*>(layers.data(LayerId::land_cover));
      const auto* templates =
          static_cast<const std::uint8_t*>(layers.data(LayerId::canopy_template));
      raster::Workspace workspace(context);
      Status status = workspace.allocate();
      std::uint64_t road_cells = 0;
      std::uint64_t hedgerow_cells = 0;
      if (is_ok(status))
        status = raster::count_cells(workspace,
                                     HasValue{land_cover, id_of(LandClass::road)},
                                     cells,
                                     road_cells);
      if (is_ok(status))
        status = raster::count_cells(workspace,
                                     HasValue{templates, id_of(VegetationTemplate::hedgerow)},
                                     cells,
                                     hedgerow_cells);
      if (!is_ok(status)) return status;
      char message[256];
      std::snprintf(message,
                    sizeof(message),
                    "curf.terrain.surface: preset %s, %zu cells: %llu road cells (%.4g), "
                    "%llu cells under a hedgerow crown (%.4g)",
                    preset_name(params.preset),
                    cells,
                    static_cast<unsigned long long>(road_cells),
                    static_cast<double>(road_cells) / static_cast<double>(cells),
                    static_cast<unsigned long long>(hedgerow_cells),
                    static_cast<double>(hedgerow_cells) / static_cast<double>(cells));
      log(LogLevel::debug, message);
      return success();
    }
  }  // namespace

  Status generate_layers(const SurfaceParams& params,
                         LayerSet& layers,
                         const GenerationContext& context) noexcept {
    const LayerGrid& grid = layers.grid();
    const std::size_t cells = grid.cell_count();
    Status status = generate_elevation(params, layers, context);
    if (!is_ok(status)) return status;

    // The land-cover scratch lives until the vegetation and soil stages are done.
    raster::DeviceBuffer parcel_id(context);
    raster::DeviceBuffer water_distance(context);
    raster::DeviceBuffer stand_kind(context);
    status = parcel_id.allocate(cells * sizeof(std::int32_t));
    if (is_ok(status)) status = water_distance.allocate(cells * sizeof(float));
    if (is_ok(status)) status = stand_kind.allocate(cells);
    ParcelLayout layout(context);
    if (is_ok(status)) status = layout.create(params, grid);
    if (!is_ok(status)) return status;

    if (layers.layer_imported(LayerId::land_cover)) {
      // Parcels of the imported bare-soil, grass, crop and shrub cells, for rows and hedgerows.
      status = assign_parcels(layout, grid, context, parcel_id.as<std::int32_t>());
    } else {
      status = generate_land_cover(params, layers, layout, context, parcel_id.as<std::int32_t>());
    }
    if (is_ok(status))
      status = generate_row_direction(params, layers, parcel_id.as<std::int32_t>(), context);
    if (is_ok(status)) status = restrict_parcels(layers, context, parcel_id.as<std::int32_t>());
    if (is_ok(status)) status = compute_water_distance(layers, context, water_distance.as<float>());
    if (is_ok(status)) status = compute_stand_kind(layers, context, stand_kind.as<std::uint8_t>());
    if (!is_ok(status)) return status;

    const LandCoverScratch scratch{parcel_id.as<std::int32_t>(),
                                   water_distance.as<float>(),
                                   stand_kind.as<std::uint8_t>()};
    status = generate_vegetation(params, layers, scratch, context);
    if (is_ok(status)) status = generate_soil(params, layers, scratch, context);
    if (is_ok(status)) status = log_linear_features(params, layers, context);
    return status;
  }
}  // namespace curf::terrain

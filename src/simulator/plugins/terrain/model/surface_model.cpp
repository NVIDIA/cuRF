// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Construction, prepare and registration of curf.terrain.surface. Configurations
 * arrive normalized against the schema; the constructor resolves and copies them (no YAML
 * storage is borrowed). The queries are in model/surface_queries.cpp.
 */
#include "model/surface_model.hpp"

#include <cuda_runtime_api.h>

#include <curf/simulator/config/params.hpp>
#include <curf/simulator/runtime/factory.hpp>
#include <curf_internal/device_scope.hpp>
#include <new>
#include <string>

#include "generator/generator.hpp"
#include "layers/layer_files.hpp"
#include "model/surface_sampling.hpp"
#include "model/surface_schema.hpp"

namespace curf::terrain {
  namespace {
    // sample() and grid() write only the caller's tensors, so calls may overlap freely.
    constexpr ModelInfo kSurfaceInfo{"curf.terrain.surface",
                                     "IEnvironmentModel",
                                     1,
                                     0,
                                     kTerrainFields,
                                     ReusePolicy::immutable_model};

    JsonValue pair_json(const double (&values)[2]) {
      JsonValue pair = JsonValue::array();
      pair.push(JsonValue::of_double(values[0]));
      pair.push(JsonValue::of_double(values[1]));
      return pair;
    }

    // The manifest's "generator" entry: the seed and every resolved parameter, or "imported"
    // when the import supplied every layer and the instance table. Paths are left out, so the
    // same scene gives the same manifest wherever it is written.
    JsonValue generator_record(const SurfaceParams& params, const LayerSet& layers) {
      if (layers.imported_layers() == kAllLayers && layers.instances_imported())
        return JsonValue::of_string("imported");
      JsonValue record = JsonValue::object();
      record.add("seed", JsonValue::of_u64(params.seed));
      record.add("preset", JsonValue::of_string(preset_name(params.preset)));

      const TerrainShape& shape = params.terrain;
      JsonValue terrain = JsonValue::object();
      terrain.add("style", JsonValue::of_string(style_name(shape.style)));
      terrain.add("elevation_range_m", JsonValue::of_double(shape.elevation_range_m));
      terrain.add("roughness", JsonValue::of_double(shape.roughness));
      terrain.add("rolloff_length_m", JsonValue::of_double(shape.rolloff_length_m));
      record.add("terrain", std::move(terrain));

      const LandCoverParams& cover = params.land_cover;
      JsonValue fractions = JsonValue::object();
      for (int c = 0; c < kLandClassCount; ++c)
        fractions.add(kLandClassKeys[c], JsonValue::of_double(cover.fractions[c]));
      JsonValue hedgerows = JsonValue::object();
      hedgerows.add("enabled", JsonValue::of_bool(cover.hedgerows_enabled));
      hedgerows.add("gap_fraction", JsonValue::of_double(cover.hedgerow_gap_fraction));
      JsonValue land_cover = JsonValue::object();
      land_cover.add("fractions", std::move(fractions));
      land_cover.add("parcel_size_m", JsonValue::of_double(cover.parcel_size_m));
      land_cover.add("road_width_m", JsonValue::of_double(cover.road_width_m));
      land_cover.add("forest_clumping", JsonValue::of_double(cover.forest_clumping));
      land_cover.add("terrain_preference", JsonValue::of_double(cover.terrain_preference));
      land_cover.add("isolated_trees_per_km2", JsonValue::of_double(cover.isolated_trees_per_km2));
      land_cover.add("stand_spacing", JsonValue::of_double(cover.stand_spacing));
      land_cover.add("height_correlation_m", JsonValue::of_double(cover.height_correlation_m));
      land_cover.add("hedgerows", std::move(hedgerows));
      land_cover.add("riparian", JsonValue::of_bool(cover.riparian));
      land_cover.add("river", JsonValue::of_bool(cover.river));
      record.add("land_cover", std::move(land_cover));

      JsonValue soil = JsonValue::object();
      soil.add("moisture_mean", JsonValue::of_double(params.soil.moisture_mean));
      soil.add("valley_wetness", JsonValue::of_double(params.soil.valley_wetness));
      soil.add("rms_height_m", pair_json(params.soil.rms_height_m));
      soil.add("correlation_length_m", pair_json(params.soil.correlation_length_m));
      record.add("soil", std::move(soil));

      JsonValue templates = JsonValue::object();
      templates.add("variations", JsonValue::of_bool(params.templates.variations));
      templates.add("crown_scale", JsonValue::of_double(params.templates.crown_scale));
      const FoliageVariation& variation = params.templates.foliage_variation;
      JsonValue foliage = JsonValue::object();
      foliage.add("tree_db", JsonValue::of_double(variation.tree_db));
      foliage.add("clump_db", JsonValue::of_double(variation.clump_db));
      foliage.add("clump_scale_m", JsonValue::of_double(variation.clump_scale_m));
      templates.add("foliage_variation", std::move(foliage));
      record.add("templates", std::move(templates));

      JsonValue imported = JsonValue::array();
      for (const LayerInfo& info : kLayerInfos)
        if (layers.layer_imported(info.id)) imported.push(JsonValue::of_string(info.name));
      record.add("imported_layers", std::move(imported));
      record.add("imported_instances", JsonValue::of_bool(layers.instances_imported()));
      return record;
    }
  }  // namespace

  TerrainSurfaceModel::TerrainSurfaceModel(const Params& params)
      : params_(resolve_surface_params(params)) {
    require(params_.layers_import.empty() || has_manifest(params_.layers_import),
            "terrain layers_import must be a directory holding layers.json");
  }

  ModelInfo TerrainSurfaceModel::info() const noexcept { return kSurfaceInfo; }

  std::uint32_t TerrainSurfaceModel::fields() const noexcept { return kTerrainFields; }

  Status TerrainSurfaceModel::build_layers(cudaStream_t stream, const RunContext& run) noexcept {
    Status status = layers_->allocate(params_.grid, params_.georeference);
    if (is_ok(status) && !params_.layers_import.empty())
      status = import_layers(params_.layers_import, *layers_, stream);
    if (is_ok(status)) status = generate_layers(params_, *layers_, {stream, run.device});
    if (is_ok(status) && !params_.layers_import.empty())
      status = check_imported_soil(params_.layers_import, *layers_, stream);
    if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream));
    if (!is_ok(status) || params_.layers_export.empty()) return status;
    try {
      return export_layers(params_.layers_export,
                           *layers_,
                           generator_record(params_, *layers_),
                           stream);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "terrain layers_export allocation failed");
    }
  }

  Status TerrainSurfaceModel::prepare(const RunContext& run) noexcept {
    if (layers_)
      return failure(StatusCode::invalid_argument, "terrain surface model is already prepared");
    if (run.device < 0)
      return failure(StatusCode::invalid_argument, "terrain surface model needs a CUDA device");

    internal::DeviceScope scope;
    Status status = scope.enter(run.device);
    if (!is_ok(status)) return status;
    try {
      layers_ = std::make_unique<LayerSet>();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "terrain surface model allocation failed");
    }

    // RunContext carries no stream; the layers are built on a private one. Its work is done
    // before the stream is destroyed and, on failure, before the layers are freed.
    cudaStream_t stream = nullptr;
    status = cuda_status(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    if (is_ok(status)) {
      status = build_layers(stream, run);
      const Status synchronized = cuda_status(cudaStreamSynchronize(stream));
      if (is_ok(status)) status = synchronized;
      const Status destroyed = cuda_status(cudaStreamDestroy(stream));
      if (is_ok(status)) status = destroyed;
    }
    if (!is_ok(status)) {
      layers_.reset();
      return status;
    }
    device_ = run.device;
    return success();
  }

  Status TerrainSurfaceModel::layer_views(LayerViews& out) const noexcept {
    if (device_ < 0)
      return failure(StatusCode::invalid_argument, "terrain surface model is not prepared");
    out = layers_->views(device_);
    return success();
  }

  Status register_models(Registry& registry) noexcept {
    return registry.add_model({kSurfaceInfo,
                               &surface_schema(),
                               {nullptr,
                                [](void*, const Params& params, IModel*& out) noexcept {
                                  return create_model<TerrainSurfaceModel>(out, params);
                                },
                                delete_model},
                               {}});
  }
}  // namespace curf::terrain

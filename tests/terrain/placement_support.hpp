// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Helpers of the placement checks (placement_test.cpp): the
// built plug-in loaded into a registry; curf.terrain.surface and curf.terrain.placement
// made from YAML normalized against their registered schemas; the placement bound to a surface
// through its `terrain` slot (found by name in the registration); crafted elevations imported
// by the surface (the layer format); pose queries on host f64 tensors. The model is only
// measured here; no expected value comes from it.

#pragma once

#include <cuda_runtime.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <curf/simulation/interfaces.hpp>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/runtime/plugin.hpp>
#include <curf/simulator/runtime/registry.hpp>
#include <curf/simulator/runtime/stage_io.hpp>
#include <curf/simulator/stage.hpp>
#include <filesystem>
#include <functional>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "device_support.hpp"
#include "layer_files.hpp"
#include "placement_reference.hpp"
#include "scenes.hpp"

namespace terrain_test::placement {

  inline constexpr char kPlacementName[] = "curf.terrain.placement";
  inline constexpr char kTerrainSlotName[] = "terrain";

  // ---- The plug-in: the surface and the placement from one registry ----

  class Models {
   public:
    Models() : loader_(registry_) {}
    Models(const Models&) = delete;
    Models& operator=(const Models&) = delete;

    bool load(CheckLog& log, const std::string& path) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({path.c_str()}, error);
      if (!curf::is_ok(loaded)) {
        return log.is_true("load the plug-in " + path, false, error.message);
      }
      return log.is_true(std::string("the plug-in registers ") + kSurfaceModelName,
                         registration(kSurfaceModelName) != nullptr) &&
             log.is_true(std::string("the plug-in registers ") + kPlacementName,
                         registration(kPlacementName) != nullptr);
    }

    const curf::ModelRegistration* registration(const char* name) const {
      curf::RegisteredType registered{};
      if (!curf::is_ok(registry_.find(name, registered)) ||
          registered.kind != curf::RegisteredKind::model) {
        return nullptr;
      }
      return registered.model;
    }

    // Normalize against the registered schema, then create; the outcome names the failing step.
    CreateOutcome create(const char* name, const std::string& yaml, CreatedModel& model) const {
      model.reset();
      CreateOutcome outcome;
      curf::RegisteredType registered{};
      outcome.status = registry_.find(name, registered);
      if (!curf::is_ok(outcome.status)) {
        return outcome;
      }
      outcome.status = curf::config::parse_yaml(*registered.schema,
                                                {yaml.data(), yaml.size()},
                                                model.document,
                                                outcome.error);
      if (!curf::is_ok(outcome.status)) {
        model.document = nullptr;
        return outcome;
      }
      outcome.normalized = true;
      outcome.status =
          registry_.create_model(name, curf::config::params(*model.document), model.handle);
      return outcome;
    }

   private:
    curf::Registry registry_;
    curf::PluginLoader loader_;
  };

  // Index of the named slot in a registration's slot list (the ModelBinding slot id), or -1.
  inline std::int32_t slot_index(const curf::ModelRegistration* registration, const char* name) {
    if (registration == nullptr || registration->models == nullptr) {
      return -1;
    }
    for (std::int32_t k = 0; k < registration->model_count; ++k) {
      if (registration->models[k].name != nullptr &&
          std::string(registration->models[k].name) == name) {
        return k;
      }
    }
    return -1;
  }

  // ---- Placement parameters ----

  struct PlacementSpec {
    std::optional<std::int64_t> entity_id;
    double x = 0.0;
    double y = 0.0;
    std::optional<double> heading_deg;
    std::optional<std::string> mode;  // upright | conform
    double length = 4.0;
    double width = 2.0;
    double height = 1.5;
    std::optional<double> base_offset_m;
    std::string extra;  // raw YAML lines appended (schema refusals)

    Footprint footprint() const {
      return {x, y, heading_deg.value_or(0.0) * kPi / 180.0, length, width};
    }
    bool conform() const { return mode.value_or("upright") == "conform"; }
  };

  inline std::string placement_yaml(const PlacementSpec& p) {
    std::string yaml;
    if (p.entity_id) yaml += "entity_id: " + std::to_string(*p.entity_id) + "\n";
    yaml += "position_m: [" + yaml_real(p.x) + ", " + yaml_real(p.y) + "]\n";
    if (p.heading_deg) yaml += "heading_deg: " + yaml_real(*p.heading_deg) + "\n";
    if (p.mode) yaml += "mode: " + *p.mode + "\n";
    yaml += "footprint_m: [" + yaml_real(p.length) + ", " + yaml_real(p.width) + "]\n";
    yaml += "height_m: " + yaml_real(p.height) + "\n";
    if (p.base_offset_m) yaml += "base_offset_m: " + yaml_real(*p.base_offset_m) + "\n";
    return yaml + p.extra;
  }

  // ---- A placement model: created, bound and prepared ----

  class Placement {
   public:
    // `Registry`: Models here, or the mechanism harness's PluginModels (same create and
    // registration).
    template <typename Registry>
    CreateOutcome create(const Registry& models, const std::string& yaml) {
      const CreateOutcome outcome = models.create(kPlacementName, yaml, model_);
      kinematics_ =
          outcome.created() ? dynamic_cast<curf::IKinematics*>(model_.handle.object) : nullptr;
      binder_ =
          outcome.created() ? dynamic_cast<curf::IModelBinder*>(model_.handle.object) : nullptr;
      slot_ = slot_index(models.registration(kPlacementName), kTerrainSlotName);
      return outcome;
    }

    // Bind `models` (each to the terrain slot; an empty list binds nothing).
    curf::Status bind(const std::vector<curf::IModel*>& bound) {
      if (binder_ == nullptr) {
        return curf::failure(curf::StatusCode::internal, "the placement is not an IModelBinder");
      }
      bindings_.clear();
      for (curf::IModel* model : bound) {
        bindings_.push_back({static_cast<std::uint32_t>(slot_ < 0 ? 0 : slot_), model});
      }
      curf::ModelBindings bindings;
      bindings.data = bindings_.empty() ? nullptr : bindings_.data();
      bindings.count = bindings_.size();
      return binder_->bind(bindings);
    }

    curf::IKinematics* kinematics() const { return kinematics_; }
    curf::IModelBinder* binder() const { return binder_; }
    curf::IModel* model() const { return model_.handle.object; }
    std::int32_t slot() const { return slot_; }

   private:
    CreatedModel model_;
    curf::IKinematics* kinematics_ = nullptr;
    curf::IModelBinder* binder_ = nullptr;
    std::int32_t slot_ = -1;
    std::vector<curf::ModelBinding> bindings_;
  };

  // ---- Pose queries on host f64 tensors ----

  inline curf::TensorView host_tensor(double* data, std::int64_t rows, std::int64_t width) {
    curf::TensorView v{};
    v.data = data;
    v.dtype = curf::DType::f64;
    v.device = curf::Device::host;
    v.rank = static_cast<std::uint8_t>(width == 0 ? 1 : 2);
    v.device_id = -1;
    v.shape[0] = rows;
    v.shape[1] = width;
    return v;
  }

  // Outputs start as a sentinel (a refusal must leave them untouched).
  inline constexpr double kSentinel = -12345.678;

  struct PoseRows {
    std::vector<double> times, position, velocity, attitude, angular_velocity;

    explicit PoseRows(const std::vector<double>& t = {0.0})
        : times(t),
          position(3 * t.size(), kSentinel),
          velocity(3 * t.size(), kSentinel),
          attitude(4 * t.size(), kSentinel),
          angular_velocity(3 * t.size(), kSentinel) {}

    std::int64_t count() const { return static_cast<std::int64_t>(times.size()); }
    Vec3 p(std::size_t r) const {
      return {position[3 * r], position[3 * r + 1], position[3 * r + 2]};
    }
    Quat q(std::size_t r) const {
      return {attitude[4 * r], attitude[4 * r + 1], attitude[4 * r + 2], attitude[4 * r + 3]};
    }
    bool untouched() const {
      const auto all = [](const std::vector<double>& v) {
        for (const double x : v) {
          if (std::memcmp(&x, &kSentinel, sizeof(double)) != 0) return false;
        }
        return true;
      };
      return all(position) && all(velocity) && all(attitude) && all(angular_velocity);
    }
  };

  inline curf::Status query_pose(const curf::IKinematics& kinematics,
                                 curf::Epoch epoch,
                                 PoseRows& rows,
                                 bool with_rates = true) {
    const std::int64_t n = rows.count();
    return kinematics.pose(
        epoch,
        host_tensor(rows.times.data(), n, 0),
        host_tensor(rows.position.data(), n, 3),
        host_tensor(rows.velocity.data(), n, 3),
        host_tensor(rows.attitude.data(), n, 4),
        with_rates ? host_tensor(rows.angular_velocity.data(), n, 3) : curf::TensorView{});
  }

  // ---- The test terrains: crafted elevations imported by the surface ----

  // 128 x 128 cells of 0.5 m around the anchor (small coordinates keep du small).
  inline LayerGrid crafted_grid() {
    LayerGrid grid;
    grid.x0 = -32.0;
    grid.y0 = -32.0;
    grid.spacing = 0.5;
    grid.nx = 128;
    grid.ny = 128;
    return grid;
  }

  // The surface scene that imports a crafted directory on `grid` (and exports to `out`).
  inline TerrainScene import_scene(const LayerGrid& grid,
                                   const std::filesystem::path& crafted,
                                   const std::filesystem::path& out,
                                   std::uint64_t seed = 401) {
    TerrainScene scene;
    scene.seed = seed;
    scene.origin_m = {grid.x0, grid.y0};
    scene.extent_m = {grid.nx * grid.spacing, grid.ny * grid.spacing};
    scene.spacing_m = grid.spacing;
    scene.preset = "rolling_mixed";
    scene.layers_import = crafted.string();
    scene.layers_export = out.string();
    return scene;
  }

  // A crafted elevation (FP32 at the cell centers) and an all-grass land cover (no water, so
  // nothing can flatten it).
  inline CraftedDirectory crafted_elevation(const LayerGrid& grid,
                                            const std::function<double(double, double)>& z) {
    CraftedDirectory crafted;
    crafted.latitude_deg = 47.25;
    crafted.longitude_deg = -122.5;
    crafted.height_m = 12.5;
    crafted.grid = grid;
    std::vector<float> elevation(grid.cells());
    std::vector<std::uint8_t> classes(grid.cells(), kGrass);
    for (int j = 0; j < grid.ny; ++j) {
      for (int i = 0; i < grid.nx; ++i) {
        elevation[cell_index(grid, i, j)] = static_cast<float>(
            z(grid.x0 + (i + 0.5) * grid.spacing, grid.y0 + (j + 0.5) * grid.spacing));
      }
    }
    crafted.layers.push_back({"elevation", "f32", "m", bytes_of(elevation)});
    crafted.layers.push_back({"land_cover", "u8", "class", classes});
    return crafted;
  }

  // A prepared surface and its exported layers (the elevation the placement reads).
  struct Terrain {
    CreatedModel surface;
    HostLayers layers;
    std::filesystem::path crafted_path, export_path;

    const std::vector<float>& elevation() const { return layers.layer("elevation"); }
    const LayerGrid& grid() const { return layers.grid(); }
  };

  inline bool prepare_surface(CheckLog& log,
                              ModelRuntime& runtime,
                              const Models& models,
                              const TerrainScene& scene,
                              Terrain& terrain) {
    const CreateOutcome outcome =
        models.create(kSurfaceModelName, scene_yaml(scene), terrain.surface);
    if (!outcome.created()) {
      return log.is_true("create the surface", false, outcome.detail() + "\n" + scene_yaml(scene));
    }
    return quiet_status_ok(log,
                           "prepare the surface",
                           terrain.surface.handle.object->prepare(runtime.run_context())) &&
           cuda_ok(log,
                   "synchronize after the surface prepare",
                   cudaStreamSynchronize(runtime.stream())) &&
           (!scene.layers_export || read_layers(log, *scene.layers_export, terrain.layers));
  }

  // Writes the crafted elevation, imports it into a surface, prepares it and reads it back.
  inline bool crafted_terrain(CheckLog& log,
                              ModelRuntime& runtime,
                              const Models& models,
                              const std::string& name,
                              const LayerGrid& grid,
                              const std::function<double(double, double)>& z,
                              Terrain& terrain) {
    terrain.crafted_path = fresh_directory(name + "_import");
    terrain.export_path = fresh_directory(name + "_export");
    if (!log.is_true("write the crafted directory " + name,
                     write_crafted(terrain.crafted_path, crafted_elevation(grid, z)))) {
      return false;
    }
    return prepare_surface(log,
                           runtime,
                           models,
                           import_scene(grid, terrain.crafted_path, terrain.export_path),
                           terrain);
  }

  inline void remove_terrain_if_passed(const CheckLog& log, const Terrain& terrain) {
    if (!terrain.crafted_path.empty()) remove_if_passed(log, terrain.crafted_path);
    if (!terrain.export_path.empty()) remove_if_passed(log, terrain.export_path);
  }

  // ---- An IEnvironmentModel that is not curf.terrain.surface (refused at bind) ----

  class OtherEnvironment final : public curf::IEnvironmentModel {
   public:
    curf::ModelInfo info() const noexcept override {
      return {"test.other_environment", "IEnvironmentModel", 1, 0, curf::kEnvElevation};
    }
    curf::Status prepare(const curf::RunContext&) noexcept override { return curf::success(); }
    std::uint32_t fields() const noexcept override { return curf::kEnvElevation; }
    curf::Status reserve_samples(const curf::EnvSampleCapacity&,
                                 const curf::ExecCtx&) noexcept override {
      return curf::success();
    }
    curf::Status sample(std::uint32_t,
                        curf::Epoch,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::TensorView&,
                        const curf::EnvSampleOptions&,
                        curf::TensorView,
                        const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "other environment");
    }
    curf::Status grid(curf::EnvField,
                      const curf::GridSpec&,
                      curf::Epoch,
                      double,
                      curf::TensorView,
                      const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "other environment");
    }
    curf::Status spectral_moments(const curf::SpectralBand&,
                                  curf::TensorView,
                                  const curf::ExecCtx&) const noexcept override {
      return curf::failure(curf::StatusCode::not_supported, "other environment");
    }
  };

  // ---- Expected poses from the exported elevation (the frozen definitions) ----

  struct ExpectedPose {
    Pose pose;
    double z_tolerance = 0.0;
    AngleBounds bounds;   // conform only
    double base_z = 0.0;  // upright: the exact minimum
    PlaneFit fit;         // conform: the lattice fit
  };

  // `storage`: an extra per-sample error, for comparisons against an analytic surface rather
  // than the stored FP32 nodes (2 FP32 ulps of |z| + 1, as terrain.layers.import_analytic_plane).
  inline ExpectedPose expected_pose(const Terrain& terrain,
                                    const PlacementSpec& spec,
                                    double storage = 0.0) {
    ExpectedPose e;
    const Footprint f = spec.footprint();
    const double eps = footprint_tolerance(terrain.grid(), terrain.elevation(), f) + storage;
    const double offset = spec.base_offset_m.value_or(0.0);
    if (spec.conform()) {
      e.fit = lattice_fit(terrain.grid(), terrain.elevation(), f);
      e.pose = conform_pose(f, e.fit.c0, e.fit.b, e.fit.c, offset);
      e.bounds = fit_bounds(e.fit, eps);
      e.z_tolerance = eps;
    } else {
      e.base_z = exact_min(terrain.grid(), terrain.elevation(), f);
      e.pose = upright_pose(f, e.base_z, offset);
      e.z_tolerance = eps;
    }
    return e;
  }

}  // namespace terrain_test::placement

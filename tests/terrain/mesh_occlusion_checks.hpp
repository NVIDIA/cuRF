// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Shared pieces of the mesh-occlusion checks (mesh_occlusion_*_test.cpp): the layer spacing and
// the road state, the stderr capture, the box mesh writer, the composition preconditions, the
// placement and shadow scenes used by more than one check, the in-process complex-scene mesh
// models, and the check declarations for the dispatcher (mesh_occlusion_test.cpp).

#pragma once

#include <dlfcn.h>
#include <unistd.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "device_support.hpp"
#include "mesh_occlusion_reference.hpp"
#include "objects_support.hpp"
#include "placement_reference.hpp"

namespace terrain_test::mesh_occlusion_checks {

  using namespace terrain_test;
  namespace mech = terrain_test::mechanism;
  namespace pl = terrain_test::placement;
  namespace ob = terrain_test::objects;

  inline constexpr double kSpacing = 0.5;
  inline constexpr float kRoadMoisture = 0.16240506329113924F;  // the O92 road state
  inline constexpr float kRoadRms = 0.0015108466342717866F;
  inline std::string digest_path;     // argv[5]
  inline std::string self_arguments;  // argv[0] and the plug-in arguments, for the child

  // ---- stderr capture (the composition logs there) ----

  class StderrCapture {
   public:
    StderrCapture() = default;
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;
    ~StderrCapture() { restore(); }
    bool begin() {
      std::fflush(stderr);
      file_ = std::tmpfile();
      if (file_ == nullptr) return false;
      saved_ = ::dup(2);
      return saved_ >= 0 && ::dup2(::fileno(file_), 2) >= 0;
    }
    std::string end() {
      std::fflush(stderr);
      restore();
      std::string text;
      if (file_ != nullptr) {
        std::rewind(file_);
        char buffer[4096];
        std::size_t read = 0;
        while ((read = std::fread(buffer, 1, sizeof(buffer), file_)) > 0) text.append(buffer, read);
        std::fclose(file_);
        file_ = nullptr;
      }
      return text;
    }

   private:
    void restore() {
      if (saved_ >= 0) {
        std::fflush(stderr);
        ::dup2(saved_, 2);
        ::close(saved_);
        saved_ = -1;
      }
    }
    std::FILE* file_ = nullptr;
    int saved_ = -1;
  };

  // A closed box mesh x [-hx, hx], y [-hy, hy], z [z0, z1] with outward winding.
  inline bool write_box_obj(CheckLog& log,
                            const std::filesystem::path& path,
                            double hx,
                            double hy,
                            double z0,
                            double z1) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream file(path);
    for (const double z : {z0, z1})
      for (const auto& [x, y] :
           std::array<std::array<double, 2>, 4>{{{-hx, -hy}, {hx, -hy}, {hx, hy}, {-hx, hy}}})
        file << "v " << yaml_real(x) << ' ' << yaml_real(y) << ' ' << yaml_real(z) << '\n';
    file << "f 1 3 2\nf 1 4 3\nf 5 6 7\nf 5 7 8\nf 1 2 6\nf 1 6 5\n"
            "f 4 8 7\nf 4 7 3\nf 1 5 8\nf 1 8 4\nf 2 3 7\nf 2 7 6\n";
    return log.is_true("write " + path.string(), static_cast<bool>(file));
  }

  inline bool preload_private_libraries(CheckLog& log) {
    bool loaded = true;
    for (const std::string& plugin :
         {ob::simulation_plugin_path, plugin_path, ob::complex_scene_plugin_path}) {
      std::error_code error;
      for (const auto& entry :
           std::filesystem::directory_iterator(std::filesystem::path(plugin).parent_path(),
                                               error)) {
        const std::string name = entry.path().filename().string();
        if (!name.starts_with("lib") || !name.ends_with(".so") || name.ends_with("_plugin.so"))
          continue;
        const bool opened = dlopen(entry.path().c_str(), RTLD_NOW | RTLD_LOCAL) != nullptr;
        loaded = log.is_true("preload the private library " + entry.path().string(),
                             opened,
                             opened ? "" : dlerror()) &&
                 loaded;
      }
    }
    return loaded;
  }

  inline bool composition_ready(CheckLog& log) {
    return log.is_true("the complex-scene plug-in is built",
                       ob::complex_scene_plugin_path != "none",
                       ob::complex_scene_plugin_path) &&
           log.is_true("the simulation plug-in is built", ob::simulation_plugin_path != "none") &&
           preload_private_libraries(log);
  }

  inline pl::PlacementSpec object(double x,
                                  double y,
                                  double heading,
                                  const char* mode,
                                  double length,
                                  double width,
                                  double height) {
    pl::PlacementSpec s;
    s.x = x;
    s.y = y;
    s.heading_deg = heading;
    s.mode = std::string(mode);
    s.length = length;
    s.width = width;
    s.height = height;
    return s;
  }

  // The shadow scene (objects_test.cpp shadow_length).
  inline mech::CraftedScene shadow_scene() {
    mech::CraftedScene scene(-24.0, -16.0, kSpacing, 96, 128);
    scene.set_class(kBareSoil, [](double, double) { return true; });
    scene.add_shrub(1, -22.0, 46.0);
    return scene;
  }

  // curf.complex_scene.mesh models created in process from the complex-scene plug-in, each
  // bound to one kinematics model and prepared. Declared before the ObjectsRun that binds them,
  // so they outlive its mechanism.
  class MeshModels {
   public:
    MeshModels() : loader_(registry_) {}
    MeshModels(const MeshModels&) = delete;
    MeshModels& operator=(const MeshModels&) = delete;

    bool load(CheckLog& log) {
      curf::PluginError error{};
      const curf::Status loaded = loader_.load({ob::complex_scene_plugin_path.c_str()}, error);
      return log.is_true("load the complex-scene plug-in " + ob::complex_scene_plugin_path,
                         curf::is_ok(loaded),
                         error.message);
    }

    // A mesh of `obj` with mesh id `id`, bound to `kinematics`; prepared when the bind succeeds.
    curf::Status add(const std::string& obj,
                     std::int64_t id,
                     curf::IModel* kinematics,
                     const curf::RunContext& run,
                     curf::IModel*& out) {
      out = nullptr;
      auto model = std::make_unique<CreatedModel>();
      curf::RegisteredType registered{};
      curf::Status status = registry_.find(kMeshName, registered);
      if (!curf::is_ok(status)) return status;
      const std::string yaml = "epoch_gps_ns: " + std::to_string(mech::kBlockEpochNs) +
                               "\nmesh: {obj: " + yaml_string(obj) + ", id: " + std::to_string(id) +
                               "}\n";
      curf::config::Error error{};
      status = curf::config::parse_yaml(*registered.schema,
                                        {yaml.data(), yaml.size()},
                                        model->document,
                                        error);
      if (!curf::is_ok(status)) {
        model->document = nullptr;
        return status;
      }
      status =
          registry_.create_model(kMeshName, curf::config::params(*model->document), model->handle);
      if (!curf::is_ok(status)) return status;
      auto* binder = dynamic_cast<curf::IModelBinder*>(model->handle.object);
      if (binder == nullptr)
        return curf::failure(curf::StatusCode::internal, "the mesh is not an IModelBinder");
      bindings_.push_back(std::make_unique<curf::ModelBinding>(curf::ModelBinding{0, kinematics}));
      curf::ModelBindings bindings;
      bindings.data = bindings_.back().get();
      bindings.count = 1;
      status = binder->bind(bindings);
      if (curf::is_ok(status)) status = model->handle.object->prepare(run);
      out = model->handle.object;
      models_.push_back(std::move(model));
      return status;
    }

    // Every mesh's triangles posed at time 0 of the clutter's collection epoch (scene frame).
    bool triangles(CheckLog& log, std::vector<mesh_occlusion::Triangle>& out) const {
      out.clear();
      for (const auto& model : models_) {
        const auto* mesh = dynamic_cast<const curf::IRigidMesh*>(model->handle.object);
        if (!log.is_true("the mesh model is an IRigidMesh", mesh != nullptr)) return false;
        const double time_s = 0.0;
        curf::RigidPose pose{};
        if (!log.status_ok("mesh_poses",
                           mesh->mesh_poses({mech::kBlockEpochNs}, &time_s, 1, &pose)))
          return false;
        const double* v = mesh->mesh_vertices_m();
        const std::uint32_t* t = mesh->mesh_triangles();
        const auto posed = [&](std::uint32_t index) {
          mesh_occlusion::Point p{};
          for (int i = 0; i < 3; ++i) {
            p[i] = pose.origin_m[i];
            for (int j = 0; j < 3; ++j) p[i] += pose.rotation[i][j] * v[3 * index + j];
          }
          return p;
        };
        for (std::int64_t k = 0; k < mesh->mesh_triangle_count(); ++k)
          out.push_back({posed(t[3 * k]), posed(t[3 * k + 1]), posed(t[3 * k + 2])});
      }
      return true;
    }

   private:
    static constexpr const char* kMeshName = "curf.complex_scene.mesh";
    curf::Registry registry_;
    curf::PluginLoader loader_;
    std::vector<std::unique_ptr<CreatedModel>> models_;
    std::vector<std::unique_ptr<curf::ModelBinding>> bindings_;
  };

  // A static radar's rows and the matching platform and planned timeline (the candidates).
  inline mech::Setup static_setup(const mech::Vec3& radar, int rows) {
    mech::Setup setup;
    setup.platform = {radar, {0.0, 0.0, 0.0}};
    setup.timeline.planned_windows = rows;
    setup.timeline.pri_s = 1e-3;
    return setup;
  }

  // The box of shadow_box and shadow_raised: 10 x 10 x 12 m, upright at the origin; raised by
  // base_offset.
  inline pl::PlacementSpec shadow_box(std::optional<double> base_offset = {}) {
    pl::PlacementSpec box = object(0.0, 0.0, 0.0, "upright", 10.0, 10.0, 12.0);
    box.base_offset_m = base_offset;
    return box;
  }

  inline mech::Vec3 shadow_radar() {
    return mech::tx_for(mech::deg(50.0), mech::deg(90.0), 2000.0 / std::cos(mech::deg(50.0)));
  }

  // The checks, by file.
  // mesh_occlusion_surface_test.cpp
  int reflectivity();
  int placement_source();
  // mesh_occlusion_sbr_test.cpp
  int other_terrain();
  int ridge();
  int materials_chain();
  // mesh_occlusion_shadow_test.cpp
  int shadow_box_mesh();
  int shadow_raised();
  int shadow_trunk();
  int shadow_clearing();
  int shadow_off();
  int determinism();
  int determinism_child();
  int knots();
  // mesh_occlusion_slot_test.cpp
  int mesh_refusals();
  int capture();

}  // namespace terrain_test::mesh_occlusion_checks

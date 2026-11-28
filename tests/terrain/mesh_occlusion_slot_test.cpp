// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The clutter's `meshes` slot, with complex-scene mesh models created in process:
// - mesh_refusals: the refused bindings (not a mesh, an open mesh, a mesh on a non-placement
//   kinematics, a placement on another terrain or not in objects) against a valid control;
// - capture: evaluate with meshes on a capturing stream is refused.

#include <array>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <vector>

#include "mesh_occlusion_checks.hpp"

namespace terrain_test::mesh_occlusion_checks {

  namespace {

    // The refusal scene (objects_test.cpp small_scene).
    mech::CraftedScene small_scene_for_refusals() {
      mech::CraftedScene scene(-16.0, -16.0, kSpacing, 64, 64);
      scene.add_shrub(1, -14.0, -14.0);
      return scene;
    }

  }  // namespace

  // ---- mesh_refusals and capture ----

  int mesh_refusals() {
    CheckLog log("terrain.mesh_occlusion.mesh_refusals");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
    const auto dir = fresh_directory("mesh_occlusion_mesh_refusals");
    if (!write_box_obj(log, dir / "box.obj", 2.0, 1.0, 0.0, 2.0)) return log.finish();
    {  // An open box: the closed box without its top (two triangles).
      std::ofstream file(dir / "open.obj");
      for (const double z : {0.0, 2.0})
        for (const auto& [x, y] :
             std::array<std::array<double, 2>, 4>{{{-2, -1}, {2, -1}, {2, 1}, {-2, 1}}})
          file << "v " << x << ' ' << y << ' ' << z << '\n';
      file << "f 1 3 2\nf 1 4 3\nf 1 2 6\nf 1 6 5\nf 4 8 7\nf 4 7 3\nf 1 5 8\nf 1 8 4\nf 2 3 7\nf "
              "2 7 6\n";
    }
    const mech::CraftedScene scene = small_scene_for_refusals();
    const mech::MechanismConfig config = mech::whole_scene(scene);
    const pl::PlacementSpec spec = object(2.0, 1.0, 20.0, "upright", 4.0, 2.0, 2.0);

    // Binds a clutter with `objects` (the run's placements by index) and one mesh on `kinematics`.
    struct Outcome {
      curf::Status status{curf::StatusCode::ok, nullptr};
      std::string text;
    };
    const auto attempt =
        [&](const std::string& name, const std::string& obj, bool in_objects, int kinematics_kind) {
          Outcome outcome;
          MeshModels models;
          ob::ObjectsRun run, other;
          mech::TestPlatform platform({0.0, -3000.0, 2000.0}, {100.0, 0.0, 0.0});
          const auto here = fresh_directory("mesh_occlusion_mesh_refusals_" + name);
          const auto there = fresh_directory("mesh_occlusion_mesh_refusals_" + name + "_other");
          if (!models.load(log) || !run.make_surface(log, runtime, plugin, here, scene))
            return outcome;
          curf::IModel* kinematics = nullptr;
          if (kinematics_kind == 1) {
            kinematics = &platform;
          } else if (kinematics_kind == 2) {
            if (!other.make_surface(log, runtime, plugin, there, scene) ||
                !log.status_ok(name + ": place on the other surface",
                               run.add_placement(plugin, spec, other.surface())))
              return outcome;
            kinematics = run.placement(0).model();
          } else {
            if (!log.status_ok(name + ": place", run.add_placement(plugin, spec))) return outcome;
            kinematics = run.placement(0).model();
          }
          curf::IModel* mesh = nullptr;
          if (kinematics_kind == 3) {
            mesh = run.placement(0).model();  // a placement, not a mesh, in meshes
          } else if (!log.status_ok(name + ": the mesh model",
                                    models.add(obj, 71, kinematics, run.run_context(), mesh))) {
            return outcome;
          }
          if (!run.make_clutter(log, plugin, config)) return outcome;
          std::vector<curf::IModel*> objects;
          if (in_objects && kinematics_kind != 1 && kinematics_kind != 2)
            objects.push_back(run.placement(0).model());
          StderrCapture capture;
          const bool captured = capture.begin();
          outcome.status = run.bind(objects, nullptr, {mesh});
          if (curf::is_ok(outcome.status)) outcome.status = run.prepare_clutter();
          outcome.text = (captured ? capture.end() : "") +
                         (outcome.status.message ? outcome.status.message : "");
          remove_if_passed(log, here);
          remove_if_passed(log, there);
          return outcome;
        };
    const auto refused = [&](const std::string& name,
                             const Outcome& o,
                             curf::StatusCode code,
                             const std::string& pattern) {
      log.status_code(name, o.status, code);
      log.is_true(name + ": the message matches '" + pattern + "'",
                  std::regex_search(o.text, std::regex(pattern)),
                  o.text);
    };
    const std::string box = (dir / "box.obj").string(), open = (dir / "open.obj").string();
    {
      const Outcome valid = attempt("valid", box, true, 0);
      log.status_ok("control: a valid mesh on a placement in objects", valid.status);
      log.is_true("control: the prepare log has the mesh shadows line",
                  valid.text.find("mesh shadows: 1 meshes, 12 triangles") != std::string::npos,
                  valid.text);
    }
    {
      const Outcome o = attempt("not_mesh", box, true, 3);
      log.is_true("a model that is not a mesh in meshes is refused",
                  !curf::is_ok(o.status),
                  o.text);
    }
    refused("open mesh",
            attempt("open", open, true, 0),
            curf::StatusCode::invalid_argument,
            "open");
    {
      const Outcome o = attempt("open_log", open, true, 0);
      log.is_true("open mesh: the log names the mesh id and the open-edge count",
                  o.text.find("mesh id 71: 4 open edges") != std::string::npos,
                  o.text);
    }
    refused("mesh on a non-placement kinematics",
            attempt("platform", box, false, 1),
            curf::StatusCode::invalid_argument,
            "placement");
    refused("placement on another terrain",
            attempt("other_terrain", box, false, 2),
            curf::StatusCode::invalid_argument,
            "another terrain|clutter's terrain");
    refused("placement not in objects",
            attempt("not_in_objects", box, false, 0),
            curf::StatusCode::invalid_argument,
            "objects");
    remove_if_passed(log, dir);
    return log.finish();
  }

  int capture() {
    CheckLog log("terrain.mesh_occlusion.capture");
    mech::Runtime runtime;
    mech::PluginModels plugin;
    if (!composition_ready(log) || !runtime.create(log) || !plugin.load(log)) return log.finish();
    const auto dir = fresh_directory("mesh_occlusion_capture_meshes");
    if (!write_box_obj(log, dir / "box.obj", 5.0, 5.0, 0.0, 12.0)) return log.finish();
    const mech::CraftedScene scene = shadow_scene();
    const mech::Vec3 radar = shadow_radar();
    MeshModels models;
    ob::ObjectsRun run;
    const auto run_dir = fresh_directory("mesh_occlusion_capture");
    const ob::ObjectsRun::MeshHook hook = [&](ob::ObjectsRun& r,
                                              std::vector<curf::IModel*>& bound) {
      curf::IModel* model = nullptr;
      if (!log.status_ok("the mesh",
                         models.add((dir / "box.obj").string(),
                                    61,
                                    r.placement(0).model(),
                                    r.run_context(),
                                    model)))
        return false;
      bound.push_back(model);
      return true;
    };
    if (!models.load(log) || !run.start(log,
                                        runtime,
                                        plugin,
                                        run_dir,
                                        scene,
                                        mech::whole_scene(scene),
                                        {shadow_box()},
                                        static_setup(radar, 2),
                                        hook))
      return log.finish();
    mech::Block block;
    if (!block.build(log, mech::static_rows(radar, 2, 1e-3), 0, runtime.stream()) ||
        !run.sink().poison(log) ||
        !cuda_ok(log, "synchronize before capture", cudaStreamSynchronize(runtime.stream())))
      return log.finish();
    cudaGraph_t graph = nullptr;
    if (!cuda_ok(log,
                 "begin capture",
                 cudaStreamBeginCapture(runtime.stream(), cudaStreamCaptureModeGlobal)))
      return log.finish();
    const curf::Status captured = run.evaluate(block);
    const cudaError_t ended = cudaStreamEndCapture(runtime.stream(), &graph);
    if (graph != nullptr) cudaGraphDestroy(graph);
    log.status_code("evaluate with meshes on a capturing stream",
                    captured,
                    curf::StatusCode::not_supported);
    log.is_true(
        "the message names the graph",
        captured.message != nullptr && std::regex_search(captured.message, std::regex("graph")),
        captured.message ? captured.message : "");
    log.is_true("end capture", ended == cudaSuccess, cudaGetErrorString(ended));
    // Control: the same block outside capture.
    mech::Series series;
    log.is_true("control: the block evaluates outside capture",
                run.run(log, mech::static_rows(radar, 2, 1e-3), 0, 0, series));
    remove_if_passed(log, run_dir);
    remove_if_passed(log, dir);
    return log.finish();
  }

}  // namespace terrain_test::mesh_occlusion_checks

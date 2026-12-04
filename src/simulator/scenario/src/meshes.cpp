// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Meshes: per `meshes` entry the complex-scene mesh model, its pose and its scattering
 * mechanism, and the `mesh_scene` mechanism over the scene meshes.
 *
 * A mesh `<name>` becomes the model mesh_<name> (curf.complex_scene.mesh), posed by the linear
 * model mesh_<name>_motion of its own keys, by a `kinematics` body (kinematics_<body>, or
 * `platform` for the seakeeping body the platform moves by) or by a
 * terrain object (terrain_object_<object>, clutter.cpp), and scattered by its own mechanism
 * mesh_<name>_po, mesh_<name>_sbr or mesh_<name>_table, or by mesh_scene
 * (curf.complex_scene.scene_sbr). The
 * scatter stages bind the mechanisms (simulation.cpp); the terrain clutter's `meshes` slot and the
 * sea clutter's `hulls` slot bind the mesh models (clutter.cpp).
 */
#include <algorithm>

#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    Node vector_node(const Vector3& value) { return Node::list({value[0], value[1], value[2]}); }

    // The model that poses a mesh.
    std::string pose_model(const Scenario& scenario, const Mesh& mesh) {
      switch (mesh.placement) {
        case MeshPlacement::linear:
          return mesh_model(mesh.name) + "_motion";
        case MeshPlacement::kinematics:
          return body_model(scenario, mesh.kinematics);
        case MeshPlacement::object:
          return object_model(mesh.object);
      }
      return {};
    }

    // The mechanism model of a mesh with method po, sbr or table.
    std::string mechanism_model(const Mesh& mesh) {
      return mesh_model(mesh.name) + "_" + mesh.method;
    }
  }  // namespace

  std::string mesh_model(const std::string& name) { return "mesh_" + name; }
  std::string object_model(const std::string& name) { return "terrain_object_" + name; }

  bool meshes_scatter(const Scenario& scenario) {
    return std::ranges::any_of(scenario.meshes,
                               [](const Mesh& mesh) { return !mesh.method.empty(); });
  }

  std::vector<std::string> mesh_mechanisms(const Scenario& scenario) {
    std::vector<std::string> mechanisms;
    for (const Mesh& mesh : scenario.meshes)
      if (mesh.method == "po" || mesh.method == "sbr" || mesh.method == "table")
        mechanisms.push_back(mechanism_model(mesh));
    if (scenario.mesh_scene) mechanisms.emplace_back("mesh_scene");
    return mechanisms;
  }

  // Each mesh's linear motion (referenced to the scenario epoch), the bodies it names that the
  // scene did not build, the mesh model (its epoch the scenario's) and its own mechanism; then
  // mesh_scene. sbr and scene_sbr choose their discovery anchors from the timeline and the
  // radar platform; table chooses its bin from them and checks the waveform's bandwidth.
  void add_meshes(const Scenario& scenario, Pipeline& pipeline) {
    for (const Mesh& mesh : scenario.meshes) {
      if (mesh.placement == MeshPlacement::linear) {
        const std::array<double, 4>& q = mesh.attitude;
        Node params = Node::map();
        params.set("entity_id", mesh.entity_id);
        params.set("reference_epoch_gps_ns", scenario.epoch_gps_ns);
        params.set("position_m", vector_node(mesh.position_m));
        params.set("velocity_m_s", vector_node(mesh.velocity_m_s));
        params.set("attitude", Node::list({q[0], q[1], q[2], q[3]}));
        pipeline.model(pose_model(scenario, mesh), "curf.simulation.platform.linear", params);
      } else if (mesh.placement == MeshPlacement::kinematics) {
        add_kinematics_body(scenario, mesh.kinematics, pipeline);
      }
      Node params = Node::map();
      params.set("epoch_gps_ns", scenario.epoch_gps_ns);
      params.set("mesh", mesh.mesh);
      if (mesh.body) params.set("body", *mesh.body);
      Node slots = Node::map();
      slots.set("kinematics", Node::list({pose_model(scenario, mesh)}));
      pipeline.model(mesh_model(mesh.name), "curf.complex_scene.mesh", params, slots);
      if (mesh.method != "po" && mesh.method != "sbr" && mesh.method != "table") continue;
      Node mechanism = Node::map();
      mechanism.set("scene", mesh_model(mesh.name));
      if (mesh.method == "sbr" || mesh.method == "table") {
        mechanism.set("timeline", "timeline");
        mechanism.set("platform", "platform");
      }
      if (mesh.method == "table") mechanism.set("waveform", "waveform");
      pipeline.model(mechanism_model(mesh),
                     "curf.complex_scene." + mesh.method,
                     mesh.scattering,
                     mechanism);
    }
    if (!scenario.mesh_scene) return;
    Node members = Node::list();
    for (const Mesh& mesh : scenario.meshes)
      if (mesh.method == "scene") members.push(mesh_model(mesh.name));
    Node slots = Node::map();
    slots.set("meshes", members);
    // A traced sea is the sea with its wakes when the scenario has them.
    const std::string& surface = scenario.mesh_scene->surface;
    if (surface == "sea")
      slots.set("surface", sea_layer(scenario));
    else if (surface != "none")
      slots.set("surface", surface);
    slots.set("timeline", "timeline");
    slots.set("platform", "platform");
    pipeline.model("mesh_scene",
                   "curf.complex_scene.scene_sbr",
                   scenario.mesh_scene->params,
                   slots);
  }
}  // namespace curf::scenario_detail

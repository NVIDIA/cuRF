// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Scene models (point targets, Swerling and forward-scatter RCS) and the platform
 *        motion models.
 */
#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    Node vector_node(const Vector3& value) { return Node::list({value[0], value[1], value[2]}); }

    const KinematicsModel* find_motion(const Scenario& scenario, const std::string& name) {
      for (const KinematicsModel& model : scenario.kinematics)
        if (model.name == name) return &model;
      return nullptr;
    }

    const KinematicsModel& named_motion(const Scenario& scenario, const std::string& name) {
      if (const KinematicsModel* model = find_motion(scenario, name)) return *model;
      reject("$.kinematics", "names no kinematics model: " + name);
    }

    // A kinematics model's params as its model takes them: the authored params with its entity
    // ID `entity_id`; parametric and linear models are referenced to the scenario epoch unless
    // the author sets their own, while a sampled model's knots carry their own epoch_gps_ns and a
    // seakeeping model has no reference (its response table follows each collection).
    Node motion_params(const Scenario& scenario,
                       const KinematicsModel& model,
                       std::int64_t entity_id) {
      Node params = model.params;
      params.set("entity_id", entity_id);
      if (model.type != "sampled" && model.type != "seakeeping" &&
          (params.find("reference_epoch_gps_ns") == nullptr))
        params.set("reference_epoch_gps_ns", scenario.epoch_gps_ns);
      return params;
    }

    // The base slot of an oscillation or a seakeeping model, bound to its base's body model; a
    // seakeeping model also binds the sea (the base sea, never the wakes over it) and the
    // timeline.
    Node motion_slots(const Scenario& scenario, const KinematicsModel& model) {
      Node models = Node::map();
      if (!model.base.empty()) models.set("base", body_model(scenario, model.base));
      if (model.type == "seakeeping") {
        models.set("sea", "sea");
        models.set("timeline", "timeline");
      }
      return models;
    }

    // The body model of one kinematics model.
    void add_body(const Scenario& scenario, const KinematicsModel& model, Pipeline& pipeline) {
      pipeline.model(body_model(scenario, model.name),
                     "curf.simulation.platform." + model.type,
                     motion_params(scenario, model, model.entity_id),
                     motion_slots(scenario, model));
    }

    // Whether `model` is carried by the platform model (body_model).
    bool platform_body(const Scenario& scenario, const KinematicsModel& model) {
      return model.type == "seakeeping" && !scenario.receiver_platform &&
             scenario.platform.kinematics == model.name;
    }
  }  // namespace

  std::string body_model(const Scenario& scenario, const std::string& name) {
    const KinematicsModel* model = find_motion(scenario, name);
    if (model != nullptr && platform_body(scenario, *model)) return "platform";
    return "kinematics_" + name;
  }

  std::int64_t body_entity(const Scenario& scenario, const KinematicsModel& model) {
    return platform_body(scenario, model) ? scenario.platform.entity_id : model.entity_id;
  }

  void add_kinematics_body(const Scenario& scenario, const std::string& name, Pipeline& pipeline) {
    // A chain longer than the section has a cycle, which parse_scenario refuses. The platform's
    // own body is the platform model, which add_platform adds.
    std::string body = name;
    for (std::size_t step = 0; !body.empty() && step <= scenario.kinematics.size(); ++step) {
      const KinematicsModel& model = named_motion(scenario, body);
      if (!platform_body(scenario, model) &&
          pipeline.models.find(body_model(scenario, model.name)) == nullptr)
        add_body(scenario, model, pipeline);
      body = model.base;
    }
  }

  // A target-free scenario (clutter only) has no point-target models.
  void add_scene(const Scenario& scenario, Pipeline& pipeline) {
    if (scenario.scene.targets.empty()) return;
    Node targets = Node::list();
    for (std::size_t i = 0; i < scenario.scene.targets.size(); ++i) {
      const Target& target = scenario.scene.targets[i];
      // Targets keep their authored order, so entry i is $.scene.targets[i].
      const std::string path = index_path("$.scene.targets", i);
      Node& entry = targets.push(Node::map());
      entry.from(path, Node::Origin::section);
      entry.set("id", authored(target.id, path + ".id"));
      entry.set("position_m", authored(vector_node(target.position_m), path + ".position_m"));
      entry.set("velocity_m_s", authored(vector_node(target.velocity_m_s), path + ".velocity_m_s"));
      for (const KinematicsModel& model : scenario.kinematics)
        if (model.name == target.kinematics)
          entry.set("kinematics_entity", body_entity(scenario, model));
      entry.set("rcs_sqm", authored(target.rcs_sqm, path + ".rcs_sqm"));
      if (target.coefficient.kind() != Node::Kind::null)
        entry.set("coefficient", target.coefficient);
      if (!target.fluctuation.empty())
        entry.set("fluctuation_model", authored(target.fluctuation, path + ".fluctuation"));
    }

    Node scene = Node::map();
    scene.set("epoch_gps_ns", authored(scenario.epoch_gps_ns, "$.epoch_gps_ns"));
    scene.set("targets", targets);
    if (scenario.scene.target_capacity)
      scene.set("target_capacity",
                authored(*scenario.scene.target_capacity, "$.scene.target_capacity"));
    // Every kinematics model is a body the scene's targets may ride; the platform's seakeeping
    // body is the platform model (add_platform).
    Node bodies = Node::list();
    for (const KinematicsModel& model : scenario.kinematics) {
      if (!platform_body(scenario, model)) add_body(scenario, model, pipeline);
      bodies.push(body_model(scenario, model.name));
    }
    Node scene_models = Node::map();
    if (!scenario.kinematics.empty()) scene_models.set("kinematics", bodies);
    pipeline.model("scene", "curf.simulation.scene.points", scene, scene_models)
        .from("$.scene", Node::Origin::section);

    // Swerling fluctuation; targets with forward_scatter put the forward-scatter
    // model in front of it, listed by target ID.
    Node rcs = Node::map();
    rcs.set("seed", scenario.scene.rcs_seed);
    Node lobes = Node::list();
    bool listed = false;
    for (const Target& target : scenario.scene.targets)
      if (target.silhouette_area_m2) {
        Node& entry = lobes.push(Node::map());
        entry.set("id", target.id);
        entry.set("silhouette_area_m2", *target.silhouette_area_m2);
        listed = true;
      }
    if (!listed) {
      pipeline.model("rcs", "curf.simulation.rcs.swerling", rcs);
      return;
    }
    pipeline.model("rcs_swerling", "curf.simulation.rcs.swerling", rcs);
    Node forward = Node::map();
    forward.set("targets", lobes);
    Node models = Node::map();
    models.set("base", "rcs_swerling");
    pipeline.model("rcs", "curf.simulation.rcs.forward_scatter", forward, models);
  }

  // Every mode uses a constant-velocity platform referenced to the scenario
  // epoch; SAR pulses start there (pulse_timing's start_time_s is zero). A
  // bistatic radar adds its receiver's platform as `receiver_platform`. A platform that
  // names a kinematics model moves by that model instead (its type and params with the
  // platform's entity ID); the body models of its base chain are added here when add_scene did
  // not add them (no targets). A seakeeping platform model is also the body of that name.
  void add_platform(const Scenario& scenario, Pipeline& pipeline) {
    const auto add = [&](const std::string& name, const Platform& platform) {
      if (!platform.kinematics.empty()) {
        const KinematicsModel& model = named_motion(scenario, platform.kinematics);
        // A chain longer than the section has a cycle, which parse_scenario refuses.
        std::string base = model.base;
        for (std::size_t step = 0; !base.empty() && step < scenario.kinematics.size(); ++step) {
          const KinematicsModel& body = named_motion(scenario, base);
          if (pipeline.models.find(body_model(scenario, body.name)) == nullptr)
            add_body(scenario, body, pipeline);
          base = body.base;
        }
        pipeline
            .model(name,
                   "curf.simulation.platform." + model.type,
                   motion_params(scenario, model, platform.entity_id),
                   motion_slots(scenario, model))
            .from(platform.path, Node::Origin::section);
        return;
      }
      const Node attitude = Node::list(
          {platform.attitude[0], platform.attitude[1], platform.attitude[2], platform.attitude[3]});
      Node params = Node::map();
      params.set("entity_id", authored(platform.entity_id, platform.path + ".entity_id"));
      params.set("reference_epoch_gps_ns", authored(scenario.epoch_gps_ns, "$.epoch_gps_ns"));
      params.set("position_m",
                 authored(vector_node(platform.position_m), platform.path + ".position_m"));
      params.set("velocity_m_s",
                 authored(vector_node(platform.velocity_m_s), platform.path + ".velocity_m_s"));
      params.set("attitude", authored(attitude, platform.path + ".attitude"));
      pipeline.model(name, "curf.simulation.platform.linear", params)
          .from(platform.path, Node::Origin::section);
    };
    add("platform", scenario.platform);
    if (scenario.receiver_platform) add("receiver_platform", *scenario.receiver_platform);
  }
}  // namespace curf::scenario_detail

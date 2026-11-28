// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The simulation chain every mode shares: schedule -> scatter (and sea_scatter,
 * mesh_scatter) -> synthesize -> receive.
 *
 * Also the Pipeline section builders and the writer params all modes use.
 */
#include "spec.hpp"

namespace curf::scenario_detail {
  Node& Pipeline::model(const std::string& name, const std::string& type, Node params, Node slots) {
    Node& model = models.set(name, Node::map());
    // The expansion chose the type: a missing one means a plug-in is not loaded.
    model.set("type", type).from({}, Node::Origin::pipeline);
    model.set("params", std::move(params));
    if (!slots.entries().empty()) model.set("models", std::move(slots));
    return model;
  }

  Node& Pipeline::stage(const std::string& name, const std::string& type, Node slots, Node params) {
    Node& stage = stages.set(name, Node::map());
    stage.set("type", type).from({}, Node::Origin::pipeline);
    stage.set("models", std::move(slots));
    stage.set("params", std::move(params));
    return stage;
  }

  Node& section(Node& entry, const std::string& origin, const std::string& params) {
    entry.from(origin, Node::Origin::section);
    Node* values = entry.find("params");
    if (!params.empty() && values && values->origin_kind() == Node::Origin::none)
      values->from(params);
    return entry;
  }

  void Pipeline::flow(const std::string& producer, const std::string& consumer) {
    flows.push(Node::list({producer, consumer}));
  }

  Node Pipeline::document() const {
    Node header = Node::map();
    header.set("schema", 1);
    Node root = Node::map();
    root.set("curf", header);
    root.set("models", models);
    root.set("stages", stages);
    root.set("flows", flows);
    root.set("execution", execution);
    return root;
  }

  // Writers put their files in <output.dir>/<subdirectory>.
  Node writer_params(const Scenario& scenario, const std::string& subdirectory) {
    std::string directory = scenario.output.directory;
    if (directory.back() != '/') directory += '/';
    Node params = Node::map();
    params.set("output_dir", directory + subdirectory);
    return params;
  }

  Node scatter_slots(Node mechanisms) {
    Node slots = Node::map();
    slots.set("mechanism", std::move(mechanisms));
    slots.set("tx_antenna", "tx_antenna");
    slots.set("rx_antenna", "rx_antenna");
    slots.set("propagation", "propagation");
    slots.set("timeline", "timeline");
    return slots;
  }

  void add_simulation(const Scenario& scenario, Pipeline& pipeline) {
    Node schedule = Node::map();
    schedule.set("timeline", "timeline");
    schedule.set("platform", "platform");
    if (scenario.radar.array) schedule.set("array", "array");
    if (scenario.receiver_platform) schedule.set("receiver_platform", "receiver_platform");
    pipeline.stage("schedule", "curf.simulation.stage.schedule", schedule);

    // The scatter stage `scatter` binds an ordered list: the point targets, then the clutter or
    // the terrain clutter, each when the scenario has it. The sea clutter runs in a scatter stage
    // of its own, sea_scatter (a sea without its clutter adds no mechanism). The meshes'
    // mechanisms join `scatter` when no other mechanism runs; else they run in a third scatter
    // stage, mesh_scatter. Synthesis takes the carriers of scatter, sea_scatter and mesh_scatter
    // on carrier, carrier_1, carrier_2 in that order, each stage that exists taking the next.
    // Without the sea clutter `scatter` always exists; with it, only when it binds something (a
    // SAR block writer then records no carriers, sar.cpp).
    Node mechanisms = Node::list();
    if (!scenario.scene.targets.empty()) mechanisms.push("points");
    if (scenario.clutter) mechanisms.push("clutter");
    if (scenario.terrain) mechanisms.push("terrain_clutter");
    const bool sea_stage = sea_clutter(scenario);
    const std::vector<std::string> meshes = mesh_mechanisms(scenario);
    const bool mesh_stage = !meshes.empty() && (!mechanisms.items().empty() || sea_stage);
    if (!mesh_stage)
      for (const std::string& mesh : meshes) mechanisms.push(mesh);
    const bool scatter_stage = !sea_stage || !mechanisms.items().empty();
    if (scatter_stage)
      pipeline.stage("scatter", "curf.simulation.stage.scatter", scatter_slots(mechanisms));
    if (sea_stage)
      pipeline.stage("sea_scatter",
                     "curf.simulation.stage.scatter",
                     scatter_slots(Node::list({"ocean"})));
    if (mesh_stage) {
      Node list = Node::list();
      for (const std::string& mesh : meshes) list.push(mesh);
      pipeline.stage("mesh_scatter", "curf.simulation.stage.scatter", scatter_slots(list));
    }

    // Synthesis needs the antennas only for the direct TX-to-RX path; its
    // params configure the engine.
    Node synthesize = Node::map();
    synthesize.set("waveform", "waveform");
    synthesize.set("timeline", "timeline");
    const Node* direct = scenario.radar.synthesis.find("direct_path");
    if (direct && direct->kind() == Node::Kind::boolean && direct->boolean()) {
      synthesize.set("tx_pattern", "tx_antenna");
      synthesize.set("rx_pattern", "rx_antenna");
    }
    pipeline.stage("synthesize",
                   "curf.simulation.stage.synthesize",
                   synthesize,
                   synthesis_params(scenario));

    // The receive stage applies the receiver effects in order.
    Node effects = Node::list();
    for (const ReceiverEffect& effect : scenario.radar.receiver) effects.push(effect.name);
    Node receive = Node::map();
    receive.set("effects", effects);
    pipeline.stage("receive", "curf.simulation.stage.receive", receive);

    // Each scatter stage takes the pulses and feeds synthesis on the next carrier port.
    if (scatter_stage) pipeline.flow("schedule.pulse", "scatter.pulse");
    pipeline.flow("schedule.pulse", "synthesize.pulse");
    std::size_t port = 0;
    const auto feed = [&](const std::string& stage) {
      if (stage != "scatter") pipeline.flow("schedule.pulse", stage + ".pulse");
      pipeline.flow(stage + ".carrier",
                    port == 0 ? std::string("synthesize.carrier")
                              : "synthesize.carrier_" + std::to_string(port));
      ++port;
    };
    if (scatter_stage) feed("scatter");
    if (sea_stage) feed("sea_scatter");
    if (mesh_stage) feed("mesh_scatter");
    pipeline.flow("schedule.pulse", "receive.pulse");
    pipeline.flow("synthesize.signal", "receive.signal");

    if (scenario.output.incident) {
      pipeline.stage("incident",
                     "curf.signal_io.signal_writer",
                     Node::map(),
                     writer_params(scenario, "incident"));
      pipeline.flow("synthesize.signal", "incident.signal");
    }
  }
}  // namespace curf::scenario_detail

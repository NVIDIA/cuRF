// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Land clutter: the curf.land_clutter.clutter model, the SAR terrain models
 * (curf.terrain.surface and curf.terrain.clutter), the sea models
 * (curf.ocean_surface.sea, curf.wake.vessels and curf.sea_clutter.ocean) and the work
 * limits sized for them.
 *
 * The scatter stage binds the model next to the point targets
 * (simulation.cpp). The front end does not count patches: `auto` spacing
 * needs the waveform model's bandwidth rule and the count needs the region
 * lattice, both the model's own. The work limits are sized instead from the
 * model's declared bound, max_patches, above which the model refuses the
 * scene.
 */
#include <algorithm>
#include <cstdint>
#include <limits>
#include <utility>

#include "spec.hpp"

namespace curf::scenario_detail {
  namespace {
    constexpr std::int64_t kInt64Max = std::numeric_limits<std::int64_t>::max();

    // a x b, saturated at the int64 maximum (all factors are nonnegative).
    std::int64_t product(std::int64_t a, std::int64_t b) {
      return b && a > kInt64Max / b ? kInt64Max : a * b;
    }

    // a + b, saturated at the int64 maximum (both nonnegative).
    std::int64_t sum(std::int64_t a, std::int64_t b) {
      return a > kInt64Max - b ? kInt64Max : a + b;
    }

    // An authored integer value, or `fallback`.
    std::int64_t integer_or(const Node* value, std::int64_t fallback) {
      return value && value->kind() == Node::Kind::integer ? value->integer() : fallback;
    }

    // Receive channels: one per array element, else one.
    std::int64_t receive_channels(const Radar& radar) {
      if (!radar.array) return 1;
      const Node* offsets = radar.array->find("rx_offsets_body_m");
      if (!offsets || offsets->kind() != Node::Kind::list || offsets->items().empty()) return 1;
      return static_cast<std::int64_t>(offsets->items().size());
    }

    // Earlier transmissions each window hears: PD history pulses, or FMCW history ramps.
    std::int64_t history_rows(const Scenario& scenario) {
      if (scenario.mode == Mode::fmcw)
        return std::max<std::int64_t>(
            0,
            integer_or(scenario.radar.ramp.schedule.find("history_ramps"), 0));
      return scenario.radar.history_pulses;
    }

    // The wakes `wake` (curf.wake.vessels) over the sea: the params as authored, then
    // `vessels` with one entry per vessel, its mesh_id first and its overrides after it; bound to
    // the sea, the timeline and, when there are vessels, their mesh models in authored order.
    void add_wakes(const Scenario& scenario, Pipeline& pipeline) {
      // The caller adds the wakes only when the scenario has them.
      const Wakes& wakes = *scenario.wakes;  // NOLINT(bugprone-unchecked-optional-access)
      Node params = wakes.params;
      Node entries = Node::list();
      Node meshes = Node::list();
      for (const WakeVessel& vessel : wakes.vessels) {
        Node& entry = entries.push(Node::map());
        entry.set("mesh_id", vessel.mesh_id);
        entry.merge(vessel.overrides);
        meshes.push(mesh_model(vessel.mesh));
      }
      params.set("vessels", entries);
      Node models = Node::map();
      models.set("sea", "sea");
      models.set("timeline", "timeline");
      if (!wakes.vessels.empty()) models.set("vessels", meshes);
      pipeline.model("wake", "curf.wake.vessels", params, models)
          .from("$.wakes", Node::Origin::section);
    }
  }  // namespace

  void add_clutter(const Scenario& scenario, Pipeline& pipeline) {
    Node models = Node::map();
    models.set("timeline", "timeline");
    models.set("waveform", "waveform");
    // The caller adds clutter only when the scenario has it.
    // NOLINTNEXTLINE(bugprone-unchecked-optional-access)
    pipeline.model("clutter", "curf.land_clutter.clutter", scenario.clutter->params, models)
        .from("$.clutter", Node::Origin::section);
  }

  // The terrain surface, its objects and its clutter mechanism; the platform slot serves the
  // clutter's auto patch spacing and visibility interval. Each object is the placement
  // terrain_object_<name> on the surface (its entity ID first, then its params as authored); the
  // clutter's `objects` slot binds the objects that shadow, and its `meshes` slot the meshes with
  // terrain_shadow, each in authored order.
  void add_terrain(const Scenario& scenario, Pipeline& pipeline) {
    // The caller adds terrain only when the scenario has it.
    const auto& terrain = *scenario.terrain;  // NOLINT(bugprone-unchecked-optional-access)
    pipeline.model("terrain", "curf.terrain.surface", terrain.surface)
        .from("$.terrain", Node::Origin::section);
    Node objects = Node::list();
    for (const TerrainObject& object : terrain.objects) {
      Node params = Node::map();
      params.set("entity_id", object.entity_id);
      params.merge(object.params);
      Node slots = Node::map();
      slots.set("terrain", "terrain");
      pipeline.model(object_model(object.name), "curf.terrain.placement", params, slots)
          .from("$.terrain.objects", Node::Origin::section);
      if (object.shadow) objects.push(object_model(object.name));
    }
    Node meshes = Node::list();
    for (const Mesh& mesh : scenario.meshes)
      if (mesh.terrain_shadow) meshes.push(mesh_model(mesh.name));
    Node models = Node::map();
    models.set("terrain", "terrain");
    models.set("timeline", "timeline");
    models.set("waveform", "waveform");
    models.set("platform", "platform");
    if (!objects.items().empty()) models.set("objects", objects);
    if (!meshes.items().empty()) models.set("meshes", meshes);
    pipeline.model("terrain_clutter", "curf.terrain.clutter", terrain.clutter, models)
        .from("$.terrain", Node::Origin::section);
  }

  std::string sea_layer(const Scenario& scenario) { return scenario.wakes ? "wake" : "sea"; }

  bool sea_clutter(const Scenario& scenario) { return scenario.sea && scenario.sea->has_clutter; }

  // The sea surface `sea`, the wakes `wake` over it (with `wakes`) and the clutter mechanism
  // `ocean` (with the sea's clutter), bound to the wakes or else to the sea. The expander adds the
  // derived keys: the surface's time origin epoch_gps_ns (first; the scenario epoch unless
  // authored), the clutter's frequency_hz (the carrier unless authored) and max_block_rows (the
  // block size, execution.pulses_per_block), and each vessel's mesh_id. Seakeeping bodies bind
  // `sea` itself (scene.cpp).
  void add_sea(const Scenario& scenario, Pipeline& pipeline) {
    // The caller adds the sea only when the scenario has it.
    const auto& sea = *scenario.sea;  // NOLINT(bugprone-unchecked-optional-access)
    Node surface = Node::map();
    const Node* epoch = sea.surface.find("epoch_gps_ns");
    surface.set("epoch_gps_ns", epoch ? *epoch : Node(scenario.epoch_gps_ns));
    for (const auto& [key, value] : sea.surface.entries())
      if (key != "epoch_gps_ns") surface.set(key, value);
    pipeline.model("sea", "curf.ocean_surface.sea", surface).from("$.sea", Node::Origin::section);
    if (scenario.wakes) add_wakes(scenario, pipeline);
    if (!sea.has_clutter) return;
    Node clutter = sea.clutter;
    if (clutter.find("frequency_hz") == nullptr)
      clutter.set("frequency_hz", scenario.radar.carrier_hz);
    clutter.set("max_block_rows", scenario.execution.pulses_per_block);
    Node models = Node::map();
    models.set("sea", sea_layer(scenario));
    if (!sea.hulls.empty()) {
      Node hulls = Node::list();
      for (const std::string& name : sea.hulls) hulls.push(mesh_model(name));
      models.set("hulls", hulls);
    }
    pipeline.model("ocean", "curf.sea_clutter.ocean", clutter, models)
        .from("$.sea", Node::Origin::section);
  }

  // Every per-block work count of the simulation stages that grows with the
  // carriers (point targets C, plus clutter patches, terrain, sea and meshes) is a product of a
  // subset of the carriers C, windows W, history rows T (only when a window hears earlier
  // transmissions; otherwise each window hears its own, a factor 1) and receive channels n. Bytes
  // are at most 64 per carrier row (land clutter counts 44: an f64 position, three f32 and a c64
  // amplitude; points 32) or 8 n per synthesis path. With the direct TX-to-RX path, synthesis adds
  // W T n paths (and sources) of `samples` c64 each. So
  //   K = C W T n + D,  D = W T n (direct path only),
  //   bytes = 8 max(8, n) C W T n + 8 samples D
  // bound them all. Authored keys stay as authored; the others rise to the bound. The terrain
  // clutter's carriers depend on its auto spacing and the terrain, which only the model knows;
  // they are bounded by the scatter stage's int32 carrier capacity. So are the sea clutter's
  // (three per patch plus a breaker pool), whose count needs the model's patch layout, and the
  // meshes' (tiles, diffuse points and path slots), whose count needs the loaded and tiled meshes:
  // the stage that binds the mesh mechanisms counts once.
  Node derived_work_limits(const Scenario& scenario) {
    const Scene& scene = scenario.scene;
    const std::int64_t targets =
        scene.target_capacity.value_or(static_cast<std::int64_t>(scene.targets.size()));
    const std::int64_t land_patches = scenario.clutter ? scenario.clutter->max_patches : 0;
    const std::int64_t terrain_carriers =
        scenario.terrain ? std::numeric_limits<std::int32_t>::max() : 0;
    const std::int64_t sea_carriers =
        sea_clutter(scenario) ? std::numeric_limits<std::int32_t>::max() : 0;
    const std::int64_t mesh_carriers =
        meshes_scatter(scenario) ? std::numeric_limits<std::int32_t>::max() : 0;
    const std::int64_t carriers =
        sum(sum(sum(sum(targets, land_patches), terrain_carriers), sea_carriers), mesh_carriers);
    const std::int64_t windows = scenario.execution.pulses_per_block;
    const std::int64_t history = history_rows(scenario);
    const std::int64_t rows =
        product(history > 0 ? windows + history : 1,
                std::max<std::int64_t>(1, scenario.radar.ramp.ddm_transmitters));
    const std::int64_t channels = receive_channels(scenario.radar);
    const std::int64_t legs = product(product(windows, rows), channels);
    const std::int64_t geometry = product(carriers, legs);
    const Node* direct = scenario.radar.synthesis.find("direct_path");
    const bool direct_path =
        (direct != nullptr) && direct->kind() == Node::Kind::boolean && direct->boolean();
    const std::int64_t direct_legs = direct_path ? legs : 0;
    const std::int64_t work = sum(geometry, direct_legs);
    const std::int64_t bytes = sum(product(geometry, 8 * std::max<std::int64_t>(8, channels)),
                                   product(direct_legs, 8 * scenario.radar.samples));

    Node limits = scenario.execution.work_limits;
    const Node& authored = scenario.execution.authored_work_limits;
    for (const auto& [key, bound] : {std::pair<const char*, std::int64_t>{"max_carriers", work},
                                     std::pair<const char*, std::int64_t>{"max_paths", work},
                                     std::pair<const char*, std::int64_t>{"max_bytes", bytes}}) {
      if (authored.find(key) != nullptr) continue;
      if (bound > integer_or(limits.find(key), 0)) limits.set(key, bound);
    }
    return limits;
  }
}  // namespace curf::scenario_detail

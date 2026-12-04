// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The pipeline the Simulator generates from typed values against the scenario expansion
 * of the equivalent scenario file, and end-to-end IQ for a receive chain and analytic antennas.
 *
 * - mapping.trees: for every antenna type and family, polarization, receive array, nominal
 *   Jones vector, propagation, synthesis option, waveform family, receiver effect (alone and
 *   as one chain), history pulses with listed IDs, forward scatter and radar ID, the typed
 *   configuration's pipeline (the library's internal build, called directly) equals the
 *   expansion of a hand-written scenario: the simulation stages (schedule, scatter,
 *   synthesize, receive), their flows and every model they reach, each model's and stage's
 *   params normalized against its registered schema (defaults applied; integers and reals
 *   compared by value), apart from the one addition of the typed pipeline: with an analytic
 *   pattern the timeline always has the receive reference H, which the scenario authors only
 *   for a pattern that is already tilted. The library's blocks carry the run identity of its
 *   run context. A
 *   SAR configuration (time domain) equals the expansion of the same scenario with mode sar
 *   and its required image section, and the pulse-Doppler pipeline of the same values.
 * - mapping.fmcw_trees: FMCW configurations (up and down sawtooth, triangle (pairs every
 *   2 / prf_hz), positive and negative origin_s, a history ramp, TDM-MIMO, a phase error
 *   with a first window and collection ID) equal the expansion of the same scenario with mode
 *   fmcw; a later dwell (epoch, collection ID and ID offset moved) equals the scenario with that
 *   epoch, collection ID and first window F + O, its blocks starting at F + O; another offset
 *   is seen as a difference.
 * - mapping.sar_fd_trees: SAR in the frequency domain (a static and a typed linear platform, a
 *   delay support, a phase error with listed IDs, ideal_fd) equals the expansion of the same
 *   scenario with mode sar, domain fd, the frequency step and the image section's center and
 *   support; a later dwell equals the scenario with that epoch, collection ID and the IDs T + O
 *   as its transmission_ids (the phase error's IDs moved once), and another offset is seen; a
 *   platform on knots is the sampled model with the Simulator's SRP Doppler in the timeline.
 * - mapping.clutter_trees: land clutter in pulse-Doppler and FMCW (each shape, terrain kind and
 *   family, wind on and off, automatic and explicit spacing, several regions, a receive array
 *   with history pulses, a history ramp) equals the expansion of the same scenario with its
 *   `clutter` section, the clutter model and the scatter stage's mechanisms included, and each
 *   of the Simulator's work limits is at least the expansion's; another seed is seen. Without
 *   targets the clutter model equals the expansion's while the mechanisms are [points, clutter]
 *   against [clutter]. A later dwell's clutter is pinned to the identity's motion origin
 *   (motion_reference_epoch_gps_ns) only when that differs from the dwell's epoch.
 * - mapping.terrain_trees: terrain in the SAR mode (the test-size rural scene of
 *   terrain_rural_64m.yaml with every optional field absent; two objects shading the clutter
 *   without meshes, in every build; every optional field set, in the frequency domain with
 *   footprint culling and in the time domain; and without targets) equals
 *   the expansion of the same scenario with its `terrain` section: the surface and clutter
 *   models and the scatter stage's mechanisms ([terrain_clutter] without targets, as the
 *   scenario binds them); the memory plan holds blocks of at most max_block_rows; each of the
 *   Simulator's work limits is at least the expansion's; another clutter seed is seen. A later
 *   dwell's clutter is pinned to the identity's motion origin (motion_reference_epoch_gps_ns)
 *   only when that differs from the dwell's epoch. With a target and without, the mechanisms are
 *   [points, terrain_clutter] and [terrain_clutter] and the declared delay support is the
 *   configuration's in both.
 * - mapping.sea_trees: the sea in SAR (the 32 m case of sea_x_ss3_32m.yaml as the example
 *   writes it; every optional field absent; every optional field set, in the frequency and the
 *   time domain) and in pulse-Doppler (the default block) equals the expansion of the same
 *   scenario with its `sea` section: the sea and clutter models and the scatter stage's
 *   mechanisms ([ocean] in sea_scatter, [points] in scatter with a target); the blocks are the
 *   clutter's 16 rows; each work limit is at least the expansion's; another clutter seed is
 *   seen. A later dwell's sea takes the identity's motion origin as its epoch_gps_ns only when
 *   that differs from the dwell's epoch, and an authored epoch always. A refusal of the
 *   composer's schema validation at the sea clutter's or the terrain clutter's params is named
 *   at the typed part followed by the rest of its path.
 * - mapping.mesh_trees (a build with the complex scene): meshes equal the expansion of the same
 *   scenario with its `meshes` and `mesh_scene` sections: the diffuse yard of
 *   mesh_yard_16.yaml (an OBJ with materials, SBR with diffuse scattering) alone in `scatter`;
 *   point targets in `scatter` and a PO plate and an SBR trihedral in `mesh_scatter`, which feeds
 *   synthesize.carrier_1; one mesh_scene of two meshes, one on a track model with a body
 *   transform; terrain objects with a mesh on each (one shading the clutter); a sea hull that does
 *   not scatter. A later dwell's mesh motion is referenced to the identity's motion origin only
 *   when that differs from the dwell's epoch. The typed parts of the meshes' scenario keys and of
 *   their models' params.
 * - mapping.wake_trees: the wakes over the 32 m sea case equal the expansion of the same
 *   scenario with its `wakes` section: without vessels (every build); with the complex scene the
 *   references wake_box_32m.yaml and wake_kelvin_32m.yaml, every optional field set with two
 *   vessels (the second's mesh without an id: mesh_id 0), and a mesh scene tracing the sea, which
 *   traces the wake. A later dwell's wake model is the first dwell's. The typed parts of the wake
 *   model's params.
 * - mapping.receive_chain: STC, noise, filter, gain and ADC (receiver hardware build) or noise,
 *   gain, IQ and DC: the dwell equals reference_pd.yaml with that chain.
 * - mapping.analytic: analytic Gaussian antennas, then the same steered by update_beam (in
 *   azimuth and elevation, which tilts the pattern and derives the nominal receive Jones
 *   vector): both dwells equal the reference with that mounting.
 * - mapping.antenna_table: a table antenna's grid goes to its model as arrays
 *   (Session::load_antenna_table): the typed dwell equals the same grid inline through
 *   Session::configure_yaml and a Session given the grids; the load's refusals; a large table
 *   against a 2 by 2 table of the same bilinear field; the node limit of an axis.
 * - mapping.beam: steering a polarized and a table pattern with a non-identity mounting gives
 *   the scenario expansion with the steered mounting, and runs; then, from geometry alone, a
 *   narrow Gaussian beam steered at a static target at a known azimuth and elevation gives the
 *   largest echo, and steering off by delta in azimuth or elevation lowers it by the two-way
 *   Gaussian exp(-8 ln 2 (delta / beamwidth)^2) within 1%; each steer is applied in place.
 * - mapping.steering: update_beam in place for analytic, polarized and table patterns, with
 *   and without a mounting: before the first dwell, in azimuth and elevation, and back to
 *   zero, each dwell reported in place and equal to the same dwell rebuilt; the first equals
 *   a Simulator configured with the steered mounting, the second (analytic and polarized) the
 *   YAML reference with it. With the direct path a steer that tilts the patterns is refused
 *   (not_supported) and the next dwell equals a rebuilt one.
 * - mapping.gain: update_receiver with a new gain in place for chains of noise and gain; noise,
 *   gain, IQ and DC; and (receiver hardware build) STC, noise, filter, gain and an ADC of fixed
 *   full scale: reported in place and equal, noise power included, to the dwell rebuilt and
 *   the YAML reference; with an ADC scaled to the noise the gain rebuilds ("the pipeline
 *   refused the in-place update"), and a gain with another receiver field rebuilds ("the
 *   receiver changed").
 * - mapping.scenario: tests/simulator/scenario_pd.yaml (targets on sampled bodies, static
 *   platform) expanded by scenario::expand, reduced to its simulation stages and run through
 *   Session::configure_yaml with its own execution section: the typed dwell (targets on knots)
 *   equals it byte for byte on x86-64, and elsewhere (or when built with
 *   CURF_TEST_TOLERANCE_COMPARISON) within 1e-6 of the peak IQ magnitude, with the shape,
 *   start, pulse times and noise power exact. The comparison used is printed.
 * - mapping.scenario_tolerance: mapping.scenario under the tolerance comparison (the executable
 *   built with CURF_TEST_TOLERANCE_COMPARISON; it fails otherwise). Negative controls: one
 *   typed IQ value moved by 2e-6 of the peak, and a noise power one ulp away, must be reported;
 *   one IQ value moved by 0.5e-6 of the peak must be accepted.
 *
 * Without the receiver hardware effects (CURF_BUILD_RECEIVER_HW=OFF), mapping.trees skips
 * their cases, mapping.receive_chain compares another chain and mapping.gain leaves out the
 * chains with them; each prints a SKIPPED line naming what was left out, and mapping.trees still
 * requires its minimum count of compared configurations.
 *
 * The pipeline comparisons rewrite the expansion's targets on sampled bodies into the point
 * scene's trajectory form (trajectory_form), the form the Simulator builds.
 */
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <curf/simulator/scenario/scenario.hpp>
#include <filesystem>
#include <functional>
#include <map>
#include <optional>
#include <set>
#include <tuple>

#include "internal.hpp"
#include "support.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using detail::Quat;

  // A parsed YAML document, released with the holder.
  struct Parsed {
    config::Document* document = nullptr;
    explicit Parsed(const std::string& text) {
      config::Error error{};
      require(is_ok(config::parse_yaml_tree({text.data(), text.size()}, document, error)),
              std::string("parse_yaml_tree: ") + error.path + ": " + error.message);
    }
    ~Parsed() { config::destroy_document(document); }
    Parsed(const Parsed&) = delete;
    Parsed& operator=(const Parsed&) = delete;
    ParamTree tree() const { return ParamTree::from_params(config::params(*document)); }
  };

  // Expansion of a scenario through the scenario library.
  ParamTree expand(const std::string& scenario) {
    scenario::ScenarioText* text = nullptr;
    config::Error error{};
    const Status status =
        scenario::expand({scenario.data(), scenario.size()}, nullptr, 0, {1, 1, 1}, text, error);
    require(is_ok(status), std::string("scenario expansion: ") + error.path + ": " + error.message);
    const ParamString yaml = scenario::text(*text);
    const std::string copy(yaml.data, yaml.size);
    scenario::destroy_text(text);
    return Parsed(copy).tree();
  }

  struct Schemas {
    Registry registry;
    Schemas() {
      require(is_ok(scene::register_types(registry)), "register_types");
      require(is_ok(land_clutter::register_clutter(registry)), "register_clutter");
      require(is_ok(terrain::register_models(registry)), "register terrain surface");
      require(is_ok(terrain::register_placement_model(registry)), "register terrain placement");
      if (detail::complex_scene_available())
        require(is_ok(detail::register_complex_scene(registry)), "register the complex scene");
      require(is_ok(terrain::register_clutter_model(registry)), "register terrain clutter");
      require(is_ok(ocean_surface::register_models(registry)), "register the ocean surface");
      require(is_ok(sea_clutter::register_ocean_mechanism(registry)), "register sea clutter");
      require(is_ok(detail::register_wakes(registry)), "register the vessel wakes");
#if defined(CURF_SIMULATOR_RECEIVER_HW)
      require(is_ok(receiver_hw::register_effects(registry)), "register_effects");
#endif
    }
    // `params` with the schema of `type` applied (defaults filled in).
    ParamTree normalize(const std::string& type, const ParamTree& params) {
      RegisteredType entry{};
      require(is_ok(registry.find(type.c_str(), entry)), "unknown type " + type);
      config::Document* document = nullptr;
      config::Error error{};
      const ParamTree value = params.kind() == ParamKind::null ? ParamTree::object() : params;
      require(is_ok(config::normalize_params(*entry.schema, value.view(), document, error)),
              "normalize " + type + ": " + error.path + ": " + error.message);
      ParamTree result = ParamTree::from_params(config::params(*document));
      config::destroy_document(document);
      return result;
    }
  };

  bool numeric(const ParamTree& value) {
    return value.kind() == ParamKind::integer || value.kind() == ParamKind::real;
  }
  double number(const ParamTree& value) {
    return value.kind() == ParamKind::integer ? static_cast<double>(value.integer()) : value.real();
  }

  // The first difference of two trees ("" when equal): maps by key set, numbers by value.
  std::string difference(const ParamTree& a, const ParamTree& b, const std::string& path) {
    if (numeric(a) && numeric(b)) {
      if (a.kind() == ParamKind::integer && b.kind() == ParamKind::integer)
        return a.integer() == b.integer() ? "" : path;
      return number(a) == number(b)
                 ? ""
                 : path + " (" + real(number(a)) + " vs " + real(number(b)) + ")";
    }
    if (a.kind() != b.kind()) return path + " (kinds differ)";
    switch (a.kind()) {
      case ParamKind::boolean:
        return a.boolean() == b.boolean() ? "" : path;
      case ParamKind::string:
        return a.string() == b.string()
                   ? ""
                   : path + " (" + std::string(a.string()) + " vs " + std::string(b.string()) + ")";
      case ParamKind::list:
        if (a.size() != b.size()) return path + " (lengths differ)";
        for (std::size_t i = 0; i < a.size(); ++i) {
          std::string d =
              difference(a.items()[i], b.items()[i], path + "[" + std::to_string(i) + "]");
          if (!d.empty()) return d;
        }
        return "";
      case ParamKind::object: {
        if (a.size() != b.size()) {
          std::string keys = " (keys:";
          for (const auto& [key, value] : a.entries()) keys += " " + key;
          keys += " vs";
          for (const auto& [key, value] : b.entries()) keys += " " + key;
          return path + keys + ")";
        }
        for (const auto& [key, value] : a.entries()) {
          const ParamTree* other = b.find(key);
          if (!other) return path + "." + key + " (missing)";
          std::string d = difference(value, *other, path + "." + key);
          if (!d.empty()) return d;
        }
        return "";
      }
      default:
        return "";
    }
  }

  // The simulation part of a pipeline: its simulation stages (schedule, the scatter stages that
  // feed synthesis, synthesize, receive), their flows and every model they reach, with normalized
  // params. A scatter stage whose carriers reach only a writer is not part of it: the Simulator
  // has no writer.
  ParamTree simulation_part(const ParamTree& pipeline, Schemas& schemas) {
    std::set<std::string> kept{"schedule", "synthesize", "receive"};
    for (const char* scatter : {"scatter", "sea_scatter", "mesh_scatter"})
      for (const ParamTree& flow : pipeline.find("flows")->items())
        if (flow.items()[0].string() == std::string(scatter) + ".carrier" &&
            flow.items()[1].string().starts_with("synthesize."))
          kept.insert(scatter);
    ParamTree result = ParamTree::object();
    ParamTree stages = ParamTree::object();
    std::vector<std::string> pending;
    const auto reach = [&](const ParamTree* bindings) {
      if (!bindings) return;
      for (const auto& [slot, value] : bindings->entries()) {
        if (value.kind() == ParamKind::string) pending.emplace_back(value.string());
        for (const ParamTree& item : value.items()) pending.emplace_back(item.string());
      }
    };
    for (const auto& [name, stage] : pipeline.find("stages")->entries()) {
      if (!kept.count(name)) continue;
      ParamTree copy = stage;
      copy.set("params",
               schemas.normalize(std::string(stage.find("type")->string()),
                                 stage.find("params") ? *stage.find("params") : ParamTree()));
      stages.set(name, copy);
      reach(stage.find("models"));
    }
    ParamTree models = ParamTree::object();
    const ParamTree& all = *pipeline.find("models");
    while (!pending.empty()) {
      const std::string name = pending.back();
      pending.pop_back();
      if (models.find(name)) continue;
      const ParamTree* model = all.find(name);
      require(model != nullptr, "unknown model " + name);
      ParamTree copy = *model;
      copy.set("params",
               schemas.normalize(std::string(model->find("type")->string()),
                                 model->find("params") ? *model->find("params") : ParamTree()));
      models.set(name, copy);
      reach(model->find("models"));
    }
    ParamTree flows = ParamTree::list();
    for (const ParamTree& flow : pipeline.find("flows")->items()) {
      const std::string from(flow.items()[0].string()), to(flow.items()[1].string());
      if (kept.count(from.substr(0, from.find('.'))) && kept.count(to.substr(0, to.find('.'))))
        flows.push(flow);
    }
    result.set("models", models);
    result.set("stages", stages);
    result.set("flows", flows);
    return result;
  }

  // The typed configuration's pipeline for its first dwell, through the library's build.
  // `receive`, when given, steers the receive pattern and `beam` the transmit one; otherwise
  // `beam` steers both.
  ParamTree typed_pipeline(const sim::SimulatorConfig& config,
                           const sim::TargetUpdate& targets,
                           const sim::Beam& beam = {},
                           const std::optional<sim::Beam>& receive = std::nullopt) {
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(config, data, error)),
            std::string("own_config: ") + error.path + ": " + error.message);
    require(is_ok(detail::own_targets(targets, data.motions.size(), data.targets, error)),
            "own_targets");
    data.transmit_beam = beam;
    data.receive_beam = receive.value_or(beam);
    detail::fit_capacity(data);
    require(is_ok(detail::check_combination(data, error)),
            std::string("check_combination: ") + error.path + ": " + error.message);
    const detail::DwellIdentity identity{config.epoch, config.timing.collection_id, 0};
    detail::PipelineBuild build;
    require(is_ok(detail::build_pipeline(data, identity, build, error)),
            std::string("build_pipeline: ") + error.path + ": " + error.message);
    // The blocks carry the run identity of the library's run context.
    for (const ParamTree& block : build.pipeline.find("execution")->find("blocks")->items())
      require(
          block.find("scenario_id")->integer() == static_cast<std::int64_t>(detail::kScenarioId) &&
              block.find("scene_version")->integer() ==
                  static_cast<std::int64_t>(detail::kSceneVersion) &&
              block.find("epoch_gps_ns")->integer() == config.epoch.gps_ns,
          "the block identity differs from the run context");
    require(build.pipeline.find("execution")->find("run_id")->integer() ==
                static_cast<std::int64_t>(detail::kRunId),
            "run_id differs");
    return build.pipeline;
  }

  // The expansion with its targets on sampled bodies rewritten as the point scene's trajectory
  // form: the bodies' shared knot grid (every body of these scenarios has the same knots),
  // each target's positions and velocities from its body, knot capacity 8 (the typed
  // configuration's scene.max_knots). The bodies are then bound by no model.
  ParamTree trajectory_form(const ParamTree& pipeline) {
    ParamTree result = pipeline;
    ParamTree models = *pipeline.find("models");
    const ParamTree& scene = *models.find("scene");
    const ParamTree& params = *scene.find("params");
    ParamTree trajectory = ParamTree::object();
    ParamTree rows = ParamTree::list();
    for (const ParamTree& target : params.find("targets")->items()) {
      const std::int64_t entity = target.find("kinematics_entity")->integer();
      const ParamTree* body = nullptr;
      for (const auto& [name, model] : models.entries())
        if (model.find("params") && model.find("params")->find("entity_id") &&
            model.find("params")->find("entity_id")->integer() == entity &&
            name.rfind("kinematics_", 0) == 0)
          body = model.find("params");
      require(body != nullptr, "a target's body is missing");
      trajectory.set("epoch_gps_ns", *body->find("epoch_gps_ns"));
      trajectory.set("times_s", *body->find("times_s"));
      ParamTree row = ParamTree::object();
      for (const char* key : {"id", "rcs_sqm", "coefficient", "fluctuation_model"})
        if (const ParamTree* value = target.find(key)) row.set(key, *value);
      row.set("positions_m", *body->find("positions_m"));
      if (const ParamTree* velocities = body->find("velocities_m_s"))
        row.set("velocities_m_s", *velocities);
      rows.push(row);
    }
    trajectory.set("knot_capacity", 8);
    trajectory.set("targets", rows);
    ParamTree scene_params = ParamTree::object();
    scene_params.set("target_capacity", *params.find("target_capacity"));
    scene_params.set("trajectory", trajectory);
    ParamTree converted = ParamTree::object();
    converted.set("type", *scene.find("type"));
    converted.set("params", scene_params);
    models.set("scene", converted);
    result.set("models", models);
    return result;
  }

  // The scenario of reference_pd.yaml with a static platform; `radar` adds or replaces keys of
  // the radar section (YAML lines, two-space indented under radar), `scene` the scene's extra
  // keys.
  std::string scenario(const std::string& radar,
                       const std::string& target_extra = "",
                       const std::string& radar_head = "") {
    return R"(curf: {scenario: 1}
mode: pd
domain: td
epoch_gps_ns: 1400000000000000000
scene:
  targets:
    - {id: 1, position_m: [0.0, 0.0, 0.0], kinematics: target_0, rcs_sqm: 10.0, fluctuation: swerling_0, coefficient: [1.0, 0.0])" +
           target_extra + R"(}
    - {id: 2, position_m: [0.0, 0.0, 0.0], kinematics: target_1, rcs_sqm: 5.0, fluctuation: swerling_1, coefficient: [1.0, 0.0]}
    - {id: 3, position_m: [0.0, 0.0, 0.0], kinematics: target_2, rcs_sqm: 20.0, fluctuation: swerling_2, coefficient: [0.8, 0.6]}
  target_capacity: 4
kinematics:
  target_0:
    type: sampled
    epoch_gps_ns: 1400000000000000000
    times_s: [-0.01, 0.0, 0.01, 0.02, 0.03]
    positions_m: [[599.7, 0.5, 10.0], [600.0, 0.0, 10.0], [600.3, 0.5, 10.0], [600.6, 2.0, 10.0], [600.9, 4.5, 10.0]]
    velocities_m_s: [[30.0, -100.0, 0.0], [30.0, 0.0, 0.0], [30.0, 100.0, 0.0], [30.0, 200.0, 0.0], [30.0, 300.0, 0.0]]
  target_1:
    type: sampled
    epoch_gps_ns: 1400000000000000000
    times_s: [-0.01, 0.0, 0.01, 0.02, 0.03]
    positions_m: [[1200.5, 0.0, 20.0], [1200.0, 0.0, 20.0], [1199.5, 0.0, 20.0], [1199.0, 0.0, 20.0], [1198.5, 0.0, 20.0]]
  target_2:
    type: sampled
    epoch_gps_ns: 1400000000000000000
    times_s: [-0.01, 0.0, 0.01, 0.02, 0.03]
    positions_m: [[1699.9, 300.2, 0.0], [1700.0, 300.0, 0.0], [1700.1, 299.8, 0.0], [1700.2, 299.6, 0.0], [1700.3, 299.4, 0.0]]
    velocities_m_s: [[10.0, -20.0, 0.0], [10.0, -20.0, 0.0], [10.0, -20.0, 0.0], [10.0, -20.0, 0.0], [10.0, -20.0, 0.0]]
radar:
)" +
           (radar_head.empty()
                ? "  carrier_hz: 9.5e9\n  peak_power_w: 100.0\n  pulses: 64\n  prf_hz: 10000.0\n"
                : radar_head) +
           R"(  samples: 256
  sample_rate_hz: 20.0e6
  sample_delay_s: 2.0e-6
)" + radar +
           R"(output: {dir: /tmp/curf-simulator-mapping}
)";
  }

  const std::string kPhaseCode =
      "  waveform: {family: phase_code, chip_duration: 1.0e-7, support_origin: 0.0, chips: [[1.0, "
      "0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0], [1.0, "
      "0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [1.0, 0.0]]}\n";

  struct Case {
    std::string name;
    std::function<void(sim::SimulatorConfig&)> typed;
    std::string radar;         // radar keys after the sampling keys
    std::string target_extra;  // extra keys of target 1
    std::string radar_head;    // replaces carrier, power, pulses and PRF
  };

  // Storage the cases' spans point into.
  struct Store {
    std::vector<std::string> skipped;  ///< cases left out: receiver hardware effects not built
    std::vector<std::array<double, 3>> rx{{0.0, -0.01, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.01, 0.0}};
    // Receive elements away from the transmit antenna at the body origin (the direct path).
    std::vector<std::array<double, 3>> apart{{0.0, 0.01, 0.0}, {0.0, 0.02, 0.0}};
    std::vector<double> az{-0.5, 0.0, 0.5}, el{-0.25, 0.25};
    std::vector<std::array<double, 2>> field_h{{1.0, 0.0},
                                               {2.0, 0.5},
                                               {1.0, 0.0},
                                               {1.0, 0.0},
                                               {3.0, -0.5},
                                               {1.0, 0.0}};
    std::vector<std::array<double, 2>> field_v{{0.0, 0.0},
                                               {0.1, 0.0},
                                               {0.0, 0.0},
                                               {0.0, 0.0},
                                               {0.0, 0.1},
                                               {0.0, 0.0}};
    std::vector<double> phases = std::vector<double>(64, 0.0);
    std::vector<std::array<double, 2>> blanks{{3.0e-6, 3.5e-6}, {9.0e-6, 9.25e-6}};
    std::vector<std::int64_t> ids;
    Store() {
      for (std::size_t i = 0; i < phases.size(); ++i) phases[i] = 0.001 * static_cast<double>(i);
      for (std::int64_t i = 0; i < 64; ++i) ids.push_back(100 + 2 * i);
    }
  };

  std::string reals(const std::vector<double>& values) {
    std::string text = "[";
    for (std::size_t i = 0; i < values.size(); ++i) text += (i ? ", " : "") + real(values[i]);
    return text + "]";
  }

  std::vector<Case> cases(Store& s) {
    const std::string iso =
        "  tx_antenna: {type: isotropic, power_gain: 1000.0}\n  rx_antenna: {type: isotropic, "
        "power_gain: 1000.0}\n";
    const auto isotropic = [](sim::SimulatorConfig& c) {
      c.antenna.transmit.power_gain = c.antenna.receive.power_gain = 1000.0;
    };
    const auto with = [&](const std::string& keys) { return kPhaseCode + keys; };
    const auto receiver = [&](const std::string& keys) {
      return kPhaseCode + iso + "  receiver: " + keys + "\n";
    };
    const Quat yaw{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};
    const Quat pitch{0.9987502603949663, 0.0, 0.04997916927067833, 0.0};
    std::vector<Case> list;
    list.push_back({"isotropic", isotropic, with(iso)});
    list.push_back(
        {"analytic gaussian and sinc with a yaw mounting",
         [=](sim::SimulatorConfig& c) {
           c.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.1,
                                 .el_beamwidth_rad = 0.2,
                                 .power_gain = 500.0,
                                 .pattern_to_body = yaw};
           c.antenna.receive = {.type = sim::AntennaType::analytic,
                                .family = sim::PatternFamily::sinc,
                                .az_null_rad = 0.15,
                                .el_null_rad = 0.3};
         },
         with(
             "  tx_antenna: {type: analytic, family: gaussian, az_beamwidth_rad: 0.1, "
             "el_beamwidth_rad: 0.2, power_gain: 500.0, pattern_to_body: [0.9950041652780258, 0.0, "
             "0.0, 0.09983341664682815]}\n  rx_antenna: {type: analytic, family: sinc, "
             "az_null_rad: 0.15, el_null_rad: 0.3}\n")});
    list.push_back(
        {"analytic cos_n tilted (derived nominal Jones)",
         [=](sim::SimulatorConfig& c) {
           c.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::cos_n,
                                 .az_exponent = 2.0,
                                 .el_exponent = 3.0,
                                 .pattern_to_body = pitch};
           c.antenna.receive = c.antenna.transmit;
         },
         with("  antenna: {type: analytic, family: cos_n, az_exponent: 2.0, el_exponent: 3.0, "
              "pattern_to_body: [0.9987502603949663, 0.0, 0.04997916927067833, 0.0]}\n")});
    list.push_back(
        {"polarized gaussian H and sinc slant",
         [](sim::SimulatorConfig& c) {
           c.antenna.transmit = {.type = sim::AntennaType::polarized,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.1,
                                 .el_beamwidth_rad = 0.1};
           c.antenna.receive = {
               .type = sim::AntennaType::polarized,
               .family = sim::PatternFamily::sinc,
               .az_null_rad = 0.2,
               .el_null_rad = 0.2,
               .polarization = {.kind = sim::PolarizationKind::slant, .angle_rad = 0.3}};
         },
         with("  tx_antenna: {type: polarized, family: gaussian, az_beamwidth_rad: 0.1, "
              "el_beamwidth_rad: 0.1, polarization: {kind: H}}\n  rx_antenna: {type: polarized, "
              "family: sinc, az_null_rad: 0.2, el_null_rad: 0.2, polarization: {kind: slant, "
              "angle_rad: 0.3}}\n")});
    list.push_back(
        {"polarized isotropic explicit and cos_n circular",
         [](sim::SimulatorConfig& c) {
           c.antenna.transmit = {.type = sim::AntennaType::polarized,
                                 .family = sim::PatternFamily::isotropic,
                                 .polarization = {.kind = sim::PolarizationKind::explicit_jones,
                                                  .jones = {{{0.6, 0.0}, {0.0, 0.8}}}}};
           c.antenna.receive = {.type = sim::AntennaType::polarized,
                                .family = sim::PatternFamily::cos_n,
                                .az_exponent = 1.0,
                                .el_exponent = 1.0,
                                .polarization = {.kind = sim::PolarizationKind::lhc}};
         },
         with("  tx_antenna: {type: polarized, family: isotropic, polarization: {kind: explicit, "
              "jones: [[0.6, 0.0], [0.0, 0.8]]}}\n  rx_antenna: {type: polarized, family: cos_n, "
              "az_exponent: 1.0, el_exponent: 1.0, polarization: {kind: LHC}}\n")});
    list.push_back(
        {"polarized V and RHC with a nominal receive Jones vector",
         [](sim::SimulatorConfig& c) {
           c.antenna.transmit = {.type = sim::AntennaType::polarized,
                                 .family = sim::PatternFamily::isotropic,
                                 .polarization = {.kind = sim::PolarizationKind::v}};
           c.antenna.receive = {.type = sim::AntennaType::polarized,
                                .family = sim::PatternFamily::isotropic,
                                .polarization = {.kind = sim::PolarizationKind::rhc}};
           c.antenna.nominal_rx_jones = {{{0.0, 0.0}, {1.0, 0.0}}};
         },
         with("  tx_antenna: {type: polarized, family: isotropic, polarization: {kind: V}}\n"
              "  rx_antenna: {type: polarized, family: isotropic, polarization: {kind: RHC}}\n"
              "  nominal_rx_jones: [[0.0, 0.0], [1.0, 0.0]]\n")});
    list.push_back(
        {"table antennas",
         [&s](sim::SimulatorConfig& c) {
           sim::AntennaPattern table{.type = sim::AntennaType::table, .power_gain = 10.0};
           table.table = {.reference_frequency_hz = 9.5e9,
                          .azimuth_rad = s.az,
                          .elevation_rad = s.el,
                          .field_h = s.field_h,
                          .field_v = s.field_v,
                          .outside_h = {0.01, 0.0},
                          .outside_v = {0.0, 0.0}};
           c.antenna.transmit = c.antenna.receive = table;
           c.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
         },
         with("  antenna: {type: table, coordinate_system: az_el, field_unit: sqrt_gain, "
              "reference_frequency_hz: 9.5e9, azimuth_count: 3, elevation_count: 2, "
              "outside: {kind: constant, h: [0.01, 0.0], v: [0.0, 0.0]}, "
              "phase_center_body_m: [0.0, 0.0, 0.0], power_gain: 10.0}\n  nominal_rx_jones: [[1.0, "
              "0.0], [0.0, 0.0]]\n")});
    list.push_back({"receive array with a transmit offset",
                    [&s, isotropic](sim::SimulatorConfig& c) {
                      isotropic(c);
                      c.antenna.array =
                          sim::ReceiveArray{s.rx, std::array<double, 3>{0.1, 0.0, 0.0}};
                    },
                    with(iso + "  array: {rx_offsets_body_m: [[0.0, -0.01, 0.0], [0.0, 0.0, 0.0], "
                               "[0.0, 0.01, 0.0]], tx_offsets_body_m: [[0.1, 0.0, 0.0]]}\n")});
    // The direct path needs receive elements away from the transmitter: an array whose
    // transmit offset is none of its receive offsets.
    list.push_back({"constant loss propagation and synthesis options",
                    [&s, isotropic](sim::SimulatorConfig& c) {
                      isotropic(c);
                      c.antenna.array =
                          sim::ReceiveArray{s.rx, std::array<double, 3>{0.1, 0.0, 0.0}};
                      c.advanced.propagation = {sim::PropagationType::constant_loss, 2.0};
                      c.advanced.synthesis = {sim::DelaySampling::integer_sample_hold,
                                              sim::PulseMotion::intra_pulse_velocity,
                                              true};
                    },
                    with(iso + "  array: {rx_offsets_body_m: [[0.0, -0.01, 0.0], [0.0, 0.0, 0.0], "
                               "[0.0, 0.01, 0.0]], tx_offsets_body_m: [[0.1, 0.0, 0.0]]}\n"
                               "  propagation: {type: constant_loss, one_way_power_loss: 2.0}\n"
                               "  synthesis: {delay_sampling: integer_sample_hold, motion: "
                               "intra_pulse_velocity, direct_path: true}\n")});
    // Waveform families.
    const auto waveform =
        [&](std::string name, std::function<void(sim::Waveform&)> set, std::string yaml) {
          list.push_back({"waveform " + name,
                          [=](sim::SimulatorConfig& c) {
                            isotropic(c);
                            c.waveform = {.carrier_hz = 9.5e9, .peak_power_w = 100.0};
                            set(c.waveform);
                          },
                          "  waveform: " + yaml + "\n" + iso});
        };
    waveform(
        "lfm",
        [](sim::Waveform& w) {
          w.family = sim::WaveformFamily::lfm;
          w.duration_s = 1e-6;
          w.bandwidth_hz = -5e6;
        },
        "{family: lfm, duration: 1.0e-6, bandwidth: -5.0e6}");
    waveform(
        "gaussian",
        [](sim::Waveform& w) {
          w.family = sim::WaveformFamily::gaussian;
          w.sigma_s = 2e-7;
          w.support_sigma = 4.0;
        },
        "{family: gaussian, sigma: 2.0e-7, support_sigma: 4.0}");
    waveform(
        "rectangular",
        [](sim::Waveform& w) {
          w.family = sim::WaveformFamily::rectangular;
          w.duration_s = 5e-7;
          w.support_origin_s = -1e-7;
        },
        "{family: rectangular, duration: 5.0e-7, support_origin: -1.0e-7}");
    waveform(
        "barker13",
        [](sim::Waveform& w) {
          w.family = sim::WaveformFamily::barker13;
          w.chip_duration_s = 1e-7;
        },
        "{family: barker13, chip_duration: 1.0e-7, support_origin: 0.0}");
    waveform(
        "barker",
        [](sim::Waveform& w) {
          w.family = sim::WaveformFamily::barker;
          w.chip_count = 7;
          w.chip_duration_s = 1e-7;
          w.maximum_setup_bytes = 100000;
        },
        "{family: barker, chip_count: 7, chip_duration: 1.0e-7, support_origin: 0.0, "
        "maximum_setup_bytes: 100000}");
    waveform(
        "polyphase",
        [](sim::Waveform& w) {
          w.family = sim::WaveformFamily::polyphase;
          w.code = sim::PolyphaseCode::zadoff_chu;
          w.chip_count = 13;
          w.sequence_index = 5;
          w.chip_duration_s = 1e-7;
        },
        "{family: polyphase, code: zadoff_chu, chip_count: 13, sequence_index: 5, chip_duration: "
        "1.0e-7, support_origin: 0.0}");
    waveform(
        "stepped_fm",
        [](sim::Waveform& w) {
          w.family = sim::WaveformFamily::stepped_fm;
          w.sample_rate_hz = 40e6;
          w.num_steps = 8;
          w.step_duration_s = 2e-7;
          w.frequency_step_hz = 1e6;
          w.start_frequency_hz = -4e6;
          w.frequency_offset_hz = 1e5;
        },
        "{family: stepped_fm, sample_rate_hz: 4.0e7, num_steps: 8, step_duration_s: 2.0e-7, "
        "frequency_step_hz: 1.0e6, start_frequency_hz: -4.0e6, frequency_offset_hz: 1.0e5}");
    // Receiver effects, one at a time, then as one chain.
    const auto effect = [&](std::string name,
                            std::function<void(sim::Receiver&)> set,
                            std::string yaml,
                            bool hardware = false) {
      if (hardware && !detail::receiver_hardware_available()) {
        s.skipped.push_back("receiver " + name);
        return;
      }
      list.push_back({"receiver " + name,
                      [=](sim::SimulatorConfig& c) {
                        isotropic(c);
                        set(c.receiver);
                      },
                      receiver(yaml)});
    };
    effect(
        "gate",
        [](sim::Receiver& r) { r.gate_s = {{2.5e-6, 12.0e-6}}; },
        "{gate_s: [2.5e-6, 12.0e-6]}");
    effect(
        "stc",
        [](sim::Receiver& r) { r.stc = sim::Stc{1500.0, 3.0, 40.0}; },
        "{stc: {range_m: 1500.0, exponent: 3.0, max_attenuation_db: 40.0}}",
        true);
    effect(
        "noise hardware",
        [](sim::Receiver& r) {
          r.noise = sim::Noise{.system_loss = 2.0,
                               .temperature_k = 300.0,
                               .noise_factor = 3.0,
                               .bandwidth_hz = 10.0e6};
        },
        "{system_loss: 2.0, noise: {temperature_k: 300.0, noise_factor: 3.0, bandwidth_hz: "
        "1.0e7}}");
    effect(
        "noise rms",
        [](sim::Receiver& r) {
          r.noise = sim::Noise{.mode = sim::NoiseMode::rms, .rms_sqrt_w = 1e-6};
        },
        "{noise: {rms_sqrt_w: 1.0e-6}}");
    effect(
        "system loss only",
        [](sim::Receiver& r) {
          r.noise = sim::Noise{.mode = sim::NoiseMode::off, .system_loss = 1.5};
        },
        "{system_loss: 1.5}");
    effect(
        "phase error polynomial",
        [](sim::Receiver& r) {
          r.phase_error = sim::PhaseError{.quadratic_rad = 0.01, .cubic_rad = -0.002};
        },
        "{phase_error: {quadratic_rad: 0.01, cubic_rad: -0.002}}");
    effect(
        "phase error table",
        [&s](sim::Receiver& r) {
          r.phase_error = sim::PhaseError{.mode = sim::PhaseErrorMode::table,
                                          .phase_rad = s.phases,
                                          .source_id = "residual"};
        },
        "{phase_error: {phase_rad: " + reals(s.phases) + ", source_id: residual}}");
    effect(
        "filter",
        [](sim::Receiver& r) {
          r.filter = sim::Filter{.family = sim::FilterFamily::chebyshev1,
                                 .order = 4,
                                 .cutoff_hz = 6.0e6,
                                 .ripple_db = 1.0,
                                 .compensate_delay = false};
        },
        "{filter: {family: chebyshev1, order: 4, cutoff_hz: 6.0e6, ripple_db: 1.0, "
        "compensate_delay: false}}",
        true);
    effect("gain", [](sim::Receiver& r) { r.gain = 4.0; }, "{gain: 4.0}");
    effect(
        "iq",
        [](sim::Receiver& r) { r.iq = sim::IqImbalance{1.1, 0.9, 0.05}; },
        "{iq: {gain_i: 1.1, gain_q: 0.9, quadrature_error_rad: 0.05}}");
    effect(
        "dc",
        [](sim::Receiver& r) { r.dc_sqrt_w = {{1e-7, -2e-7}}; },
        "{dc_sqrt_w: [1.0e-7, -2.0e-7]}");
    effect(
        "adc default",
        [](sim::Receiver& r) {
          r.noise = sim::Noise{};
          r.adc = sim::Adc{};
        },
        "{noise: {}, adc: {}}",
        true);
    effect(
        "adc headroom",
        [](sim::Receiver& r) {
          r.noise = sim::Noise{};
          r.adc = sim::Adc{.bits = 10, .headroom_db = 6.0};
        },
        "{noise: {}, adc: {bits: 10, headroom_db: 6.0}}",
        true);
    effect(
        "adc full scale",
        [](sim::Receiver& r) { r.adc = sim::Adc{.bits = 12, .full_scale_sqrt_w = 1e-3}; },
        "{adc: {bits: 12, full_scale_sqrt_w: 1.0e-3}}",
        true);
    effect(
        "correction",
        [](sim::Receiver& r) { r.correction = sim::Correction{{0.5, -0.5}, "cal"}; },
        "{correction: {coefficient: [0.5, -0.5], id: cal}}");
    effect(
        "blanking",
        [&s](sim::Receiver& r) { r.blanks_s = s.blanks; },
        "{blanks_s: [[3.0e-6, 3.5e-6], [9.0e-6, 9.25e-6]]}");
    effect(
        "whole chain",
        [&s](sim::Receiver& r) {
          r.gate_s = {{2.5e-6, 12.0e-6}};
          r.stc = sim::Stc{1500.0, 4.0, 60.0};
          r.noise = sim::Noise{};
          r.phase_error = sim::PhaseError{.quadratic_rad = 0.01};
          r.filter = sim::Filter{};
          r.gain = 2.0;
          r.iq = sim::IqImbalance{1.05, 0.95, 0.01};
          r.dc_sqrt_w = {{1e-7, 0.0}};
          r.adc = sim::Adc{.bits = 12, .noise_lsb = 3.0};
          r.correction = sim::Correction{{1.0, 0.0}, "unity"};
          r.blanks_s = s.blanks;
        },
        "{gate_s: [2.5e-6, 12.0e-6], stc: {range_m: 1500.0}, noise: {}, phase_error: "
        "{quadratic_rad: 0.01}, filter: {}, gain: 2.0, iq: {gain_i: 1.05, gain_q: 0.95, "
        "quadrature_error_rad: 0.01}, dc_sqrt_w: [1.0e-7, 0.0], adc: {bits: 12, noise_lsb: 3.0}, "
        "correction: {coefficient: [1.0, 0.0], id: unity}, blanks_s: [[3.0e-6, 3.5e-6], "
        "[9.0e-6, 9.25e-6]]}",
        true);
    // Timing and identity keys.
    std::string ids_text = "[";
    for (std::size_t i = 0; i < s.ids.size(); ++i)
      ids_text += (i ? ", " : "") + std::to_string(s.ids[i]);
    ids_text += "]";
    list.push_back({"history pulses with listed IDs, window, collection and radar IDs",
                    [&s, isotropic](sim::SimulatorConfig& c) {
                      isotropic(c);
                      c.timing.history_pulses = 2;
                      c.timing.transmission_ids = s.ids;
                      c.timing.first_window = 5;
                      c.timing.collection_id = 3;
                      c.advanced.radar_id = 12;
                      c.advanced.pulses_per_block = 16;
                    },
                    with(iso +
                         "  id: 12\n  collection_id: 3\n  first_window: 5\n  history_pulses: "
                         "2\n  transmission_ids: " +
                         ids_text + "\n")});
    list.push_back({"forward scatter, RCS seed and peak power",
                    [isotropic](sim::SimulatorConfig& c) {
                      isotropic(c);
                      c.scene.rcs_seed = 7;
                    },
                    with(iso),
                    ", forward_scatter: {silhouette_area_m2: 2.5}"});
    return list;
  }

  // `config` with another value in every field its waveform family, noise mode and
  // phase-error mode do not read, the beam turned when both patterns are isotropic (in
  // `beam`), a -0.0 jitter bound for a zero one, and a capacity of its own: none of it may
  // change the generated pipeline.
  sim::SimulatorConfig unread_changed(sim::SimulatorConfig c, sim::Beam& beam) {
    using F = sim::WaveformFamily;
    const F f = c.waveform.family;
    change_unread(c.waveform);
    change_unread(c.receiver);
    if (c.timing.jitter_bound_s == 0) c.timing.jitter_bound_s = -0.0;
    if (c.antenna.transmit.type == sim::AntennaType::isotropic &&
        c.antenna.receive.type == sim::AntennaType::isotropic)
      beam = {0.3, -0.1};
    c.capacity.max_pulses = c.timing.pulses + 100;
    switch (f) {
      case F::phase_code:
        c.capacity.max_chips = static_cast<std::int64_t>(c.waveform.chips.size()) + 3;
        break;
      case F::barker:
      case F::barker13:
        c.capacity.max_chips = 13;
        break;
      case F::polyphase:
        c.capacity.max_chips = c.waveform.chip_count + 3;
        break;
      default:
        c.capacity.max_chips = -5;  // not read without chips
    }
    return c;
  }

  // The one place the Simulator's pipeline departs from the scenario expansion: with an
  // analytic pattern, which a beam in elevation tilts, the timeline always has a receive
  // reference, H, where the scenario authors one only for a pattern already tilted.
  void with_steering_reference(ParamTree& expanded, const sim::SimulatorConfig& config) {
    if (config.antenna.transmit.type != sim::AntennaType::analytic &&
        config.antenna.receive.type != sim::AntennaType::analytic)
      return;
    ParamTree* params = expanded.find("models")->find("timeline")->find("params");
    if (!params->find("nominal_rx_jones"))
      params->set("nominal_rx_jones",
                  ParamTree::list({ParamTree::list({1.0, 0.0}), ParamTree::list({0.0, 0.0})}));
  }

  // Configurations mapping.trees compares without the receiver hardware effects: 29 of the
  // 35 cases (their six cases, STC, filter, three ADC scales and the whole chain, come on top).
  constexpr int kMinimumCompared = 29;

  void trees() {
    Base base;
    Store store;
    Schemas schemas;
    int compared = 0;
    for (const Case& c : cases(store)) {
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      c.typed(config);
      std::vector<sim::TargetTrajectory> targets = base.target_list;
      std::string scene_text = c.target_extra;
      if (c.name.rfind("forward scatter", 0) == 0) targets[0].silhouette_area_m2 = 2.5;
      std::string text = scenario(c.radar, scene_text, c.radar_head);
      if (c.name.rfind("forward scatter", 0) == 0)
        text.replace(text.find("  target_capacity: 4"), 20, "  target_capacity: 4\n  rcs_seed: 7");
      const ParamTree typed =
          simulation_part(typed_pipeline(config, {{Epoch{kEpoch}, base.times}, targets}), schemas);
      ParamTree expanded = simulation_part(trajectory_form(expand(text)), schemas);
      with_steering_reference(expanded, config);
      const std::string diff = difference(typed, expanded, "$");
      require(diff.empty(), c.name + ": the typed pipeline differs at " + diff);
      // The fields the pipeline does not read leave the whole pipeline as it is; the capacity
      // adds only the waveform's chip_capacity, when max_chips is above the code's length.
      const sim::TargetUpdate update{{Epoch{kEpoch}, base.times}, targets};
      sim::Beam beam;
      const sim::SimulatorConfig unread = unread_changed(config, beam);
      ParamTree expected = typed_pipeline(config, update);
      detail::WaveformData owned;
      config::Error owned_error{};
      require(is_ok(detail::own_waveform(config.waveform,
                                         config.mode,
                                         config.domain,
                                         owned,
                                         owned_error)),
              "own_waveform");
      if (const std::int64_t length = detail::code_length(owned);
          length > 0 && unread.capacity.max_chips > length)
        expected.find("models")
            ->find("waveform")
            ->find("params")
            ->set("chip_capacity", unread.capacity.max_chips);
      const std::string unread_diff =
          difference(expected, typed_pipeline(unread, update, beam), "$");
      require(unread_diff.empty(),
              c.name + ": a field the pipeline does not read changed it at " + unread_diff);
      ++compared;
    }
    // Without the receiver hardware effects their cases are skipped, by name; the others must
    // still all run.
    if (!store.skipped.empty()) {
      std::string names;
      for (const std::string& name : store.skipped) names += (names.empty() ? "" : ", ") + name;
      std::printf("SKIPPED (receiver hardware effects not built): %zu configurations: %s\n",
                  store.skipped.size(),
                  names.c_str());
    }
    require(compared >= kMinimumCompared,
            "only " + std::to_string(compared) +
                " configurations were compared, expected at least " +
                std::to_string(kMinimumCompared));
    // Negative control: another gain in the typed configuration is seen.
    sim::SimulatorConfig changed = base.config();
    changed.platforms = {};
    changed.receiver = {};
    changed.antenna.transmit.power_gain = 999.0;
    changed.antenna.receive.power_gain = 1000.0;
    require(
        !difference(simulation_part(typed_pipeline(changed, base.targets()), schemas),
                    simulation_part(trajectory_form(expand(scenario(
                                        kPhaseCode + "  tx_antenna: {type: isotropic, power_gain: "
                                                     "1000.0}\n  rx_antenna: {type: isotropic, "
                                                     "power_gain: 1000.0}\n"))),
                                    schemas),
                    "$")
             .empty(),
        "the tree comparison does not see a changed gain");
    std::printf("%d configurations equal their scenario expansion\n", compared);
    // SAR in the time domain: the typed sar configuration's pipeline equals the expansion of
    // the same scenario with mode sar and the image section a SAR scenario requires (the
    // expansion's imaging part is not compared), and the pulse-Doppler pipeline of the same
    // values.
    {
      sim::SimulatorConfig sar = base.config();
      sar.platforms = {};
      sar.receiver = {};
      sar.receiver.noise = sim::Noise{};
      sar.antenna = {};
      sar.antenna.transmit.power_gain = sar.antenna.receive.power_gain = 1000.0;
      sim::SimulatorConfig pd = sar;
      sar.mode = sim::Mode::sar;
      std::string text = scenario(kPhaseCode +
                                  "  tx_antenna: {type: isotropic, power_gain: 1000.0}\n"
                                  "  rx_antenna: {type: isotropic, power_gain: 1000.0}\n"
                                  "  receiver: {noise: {}}\n");
      text.replace(text.find("mode: pd"), 8, "mode: sar");
      text +=
          "processing:\n  image: {center_m: [0, 1000, 0], nx: 3, ny: 3, dx_m: 1, dy_m: 1, "
          "method: exact}\n";
      const ParamTree typed = simulation_part(typed_pipeline(sar, base.targets()), schemas);
      const std::string diff =
          difference(typed, simulation_part(trajectory_form(expand(text)), schemas), "$");
      require(diff.empty(), "sar: the typed pipeline differs at " + diff);
      const std::string from_pd =
          difference(typed, simulation_part(typed_pipeline(pd, base.targets()), schemas), "$");
      require(from_pd.empty(), "sar: the pipeline differs from pulse-Doppler's at " + from_pd);
      std::printf(
          "the sar configuration equals its scenario expansion and the pulse-Doppler "
          "pipeline\n");
    }
    // A scenario rule refusing a key that one typed field sets names that field (the typed
    // check is bypassed here by editing the owned configuration).
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(base.config(), data, error)), "own_config");
    data.waveform.value.carrier_hz = -1;
    detail::PipelineBuild build;
    const Status refused = detail::build_pipeline(data, {Epoch{kEpoch}, 1, 0}, build, error);
    require(refused.code == StatusCode::invalid_argument &&
                std::string(error.path) == "waveform.carrier_hz",
            std::string("a scenario refusal is not named by its typed field: ") + error.path);
  }

  // The typed configuration's pipeline for the dwell `identity`, through the library's build;
  // every block carries the dwell's epoch and starts at `first_window` plus its offset.
  ParamTree typed_dwell_pipeline(const sim::SimulatorConfig& config,
                                 const sim::TargetUpdate& targets,
                                 const detail::DwellIdentity& identity,
                                 std::int64_t first_window) {
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(config, data, error)),
            std::string("own_config: ") + error.path + ": " + error.message);
    require(is_ok(detail::own_targets(targets, data.motions.size(), data.targets, error)),
            "own_targets");
    detail::fit_capacity(data);
    require(is_ok(detail::check_combination(data, error)),
            std::string("check_combination: ") + error.path + ": " + error.message);
    detail::PipelineBuild build;
    require(is_ok(detail::build_pipeline(data, identity, build, error)),
            std::string("build_pipeline: ") + error.path + ": " + error.message);
    std::int64_t begin = first_window;
    for (const ParamTree& block : build.pipeline.find("execution")->find("blocks")->items()) {
      require(block.find("epoch_gps_ns")->integer() == identity.epoch.gps_ns &&
                  block.find("window_begin")->integer() == begin,
              "a block's epoch or first window differs from the dwell's");
      begin += block.find("window_count")->integer();
    }
    return build.pipeline;
  }

  // FMCW: the typed configuration's pipeline against the expansion of the same scenario with
  // mode fmcw and its ramp keys, for each sweep and schedule key, TDM-MIMO and a receive chain
  // with a phase error; and a later dwell's pipeline (epoch, collection ID and offset moved)
  // against the scenario with that epoch, collection ID and first window F + O.
  void fmcw_trees() {
    Base base;
    Store store;
    Schemas schemas;
    const std::string iso =
        "  tx_antenna: {type: isotropic, power_gain: 1000.0}\n  rx_antenna: {type: isotropic, "
        "power_gain: 1000.0}\n";
    const std::vector<std::array<double, 3>> tx{{0.0, 0.0, 0.0}, {0.0, 0.02, 0.0}};
    const std::vector<std::int64_t> sequence{0, 1};
    struct FmcwCase {
      std::string name;
      std::string ramp;  // the radar.ramp mapping
      std::function<void(sim::SimulatorConfig&)> typed;
      std::string radar;  // further radar keys
    };
    const auto triangle = [](sim::SimulatorConfig& c) {
      c.ramp.sweep = sim::Sweep::triangle;
      c.ramp.author_sample_rate_hz = 2.0e8;
    };
    const std::string triangle_keys =
        "{duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, sweep: triangle, author_sample_rate_hz: "
        "2.0e8";
    const std::vector<FmcwCase> cases{
        {"up sawtooth", "{duration_s: 2.0e-5, slope_hz_per_s: 3.0e12}", [](auto&) {}, ""},
        {"down sawtooth",
         "{duration_s: 2.0e-5, slope_hz_per_s: -3.0e12, sweep: down}",
         [](auto& c) {
           c.ramp.slope_hz_per_s = -3.0e12;
           c.ramp.sweep = sim::Sweep::down;
         },
         ""},
        {"triangle", triangle_keys + "}", triangle, ""},
        {"origin_s +10 us",
         "{duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, origin_s: 1.0e-5}",
         [](auto& c) { c.ramp.origin_s = 1.0e-5; },
         ""},
        {"origin_s -10 us",
         "{duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, origin_s: -1.0e-5}",
         [](auto& c) { c.ramp.origin_s = -1.0e-5; },
         ""},
        {"one history ramp",
         "{duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, history_ramps: 1}",
         [](auto& c) { c.ramp.history_ramps = 1; },
         ""},
        {"TDM-MIMO",
         "{duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, tx_sequence: [0, 1]}",
         [&](auto& c) {
           c.antenna.array = sim::ReceiveArray{store.rx, std::nullopt, tx};
           c.ramp.tx_sequence = sequence;
         },
         "  array:\n    rx_offsets_body_m: " + list3(store.rx) +
             "\n    tx_offsets_body_m: " + list3(tx) + "\n"},
        {"phase error, noise, first window and collection",
         "{duration_s: 2.0e-5, slope_hz_per_s: 3.0e12}",
         [](auto& c) {
           c.receiver.noise = sim::Noise{};
           c.receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.25};
           c.timing.first_window = 5;
           c.timing.collection_id = 3;
         },
         "  first_window: 5\n  collection_id: 3\n  receiver: {noise: {}, phase_error: "
         "{quadratic_rad: 0.4, cubic_rad: -0.25}}\n"}};
    const auto typed_config = [&](const FmcwCase& c) {
      sim::SimulatorConfig config = base.config();
      config.mode = sim::Mode::fmcw;
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
      config.ramp.duration_s = 2.0e-5;
      config.ramp.slope_hz_per_s = 3.0e12;
      c.typed(config);
      return config;
    };
    const auto scenario_text = [&](const FmcwCase& c) {
      std::string text = scenario("  ramp: " + c.ramp + "\n" + iso + c.radar);
      // A triangle's Doppler processing must select one ramp direction; the compared part of
      // the pipeline has no processing stages.
      if (c.ramp.find("sweep: triangle") != std::string::npos)
        text += "processing:\n  doppler: {chirp_stride: 2}\n";
      return text.replace(text.find("mode: pd"), 8, "mode: fmcw");
    };
    for (const FmcwCase& c : cases) {
      const sim::SimulatorConfig config = typed_config(c);
      const std::int64_t first = std::max<std::int64_t>(config.timing.first_window, 1);
      const ParamTree typed =
          simulation_part(typed_dwell_pipeline(config,
                                               base.targets(),
                                               {Epoch{kEpoch}, config.timing.collection_id, 0},
                                               first),
                          schemas);
      const std::string diff =
          difference(typed,
                     simulation_part(trajectory_form(expand(scenario_text(c))), schemas),
                     "$");
      require(diff.empty(), "fmcw, " + c.name + ": the typed pipeline differs at " + diff);
    }
    // Dwell k of the last case: epoch 6.4 ms later, collection ID 9, offset 200.
    const FmcwCase& last = cases.back();
    const sim::SimulatorConfig config = typed_config(last);
    const std::int64_t later = kEpoch + 6400000;
    const ParamTree typed =
        simulation_part(typed_dwell_pipeline(config, base.targets(), {Epoch{later}, 9, 200}, 205),
                        schemas);
    std::string text = scenario_text(last);
    const std::string epoch_line = "\nepoch_gps_ns: 1400000000000000000";
    text.replace(text.find(epoch_line),
                 epoch_line.size(),
                 "\nepoch_gps_ns: " + std::to_string(later));
    text.replace(text.find("  first_window: 5"), 17, "  first_window: 205");
    text.replace(text.find("  collection_id: 3"), 18, "  collection_id: 9");
    const std::string diff =
        difference(typed, simulation_part(trajectory_form(expand(text)), schemas), "$");
    require(diff.empty(), "fmcw, a later dwell: the typed pipeline differs at " + diff);
    // Negative control: the same dwell with another offset differs.
    require(
        !difference(simulation_part(
                        typed_dwell_pipeline(config, base.targets(), {Epoch{later}, 9, 201}, 206),
                        schemas),
                    typed,
                    "$")
             .empty(),
        "the tree comparison does not see another FMCW ID offset");
    std::printf("%zu FMCW configurations and a later FMCW dwell equal their scenario expansion\n",
                cases.size());
  }

  // SAR in the frequency domain: the typed pipeline against the expansion of the same scenario
  // with mode sar, domain fd, the frequency step in place of the sample rate and delay, and the
  // image section's center (the scene reference point) and delay support; for a static
  // platform and a typed linear one, the support given and defaulted, a phase error with
  // listed IDs, and the ideal_fd waveform; then dwell k of the phase-error case (epoch,
  // collection ID and offset moved) against the scenario with that epoch, collection ID and the
  // IDs T + O as its list (the phase error's IDs move once), and another offset as a
  // difference. A platform on knots writes its first pulse's position as the scenario's
  // platform position.
  void sar_fd_trees() {
    Base base;
    Store store;
    Schemas schemas;
    const std::string iso =
        "  tx_antenna: {type: isotropic, power_gain: 1000.0}\n  rx_antenna: {type: isotropic, "
        "power_gain: 1000.0}\n";
    sim::MotionModel line;
    line.position_m = {0.0, 0.0, 100.0};
    line.velocity_m_s = {50.0, 0.0, 0.0};
    const std::vector<sim::MotionModel> models{line};
    std::vector<sim::Platform> on_line(1);
    on_line[0].motion = 0;
    struct FdCase {
      std::string name;
      std::function<void(sim::SimulatorConfig&)> typed;
      std::string radar;     // further radar keys
      std::string sections;  // further top-level sections
      std::string support;   // processing.image.delay_support_s, or none
    };
    const std::vector<FdCase> cases{
        {"static platform, noise",
         [](auto& c) { c.receiver.noise = sim::Noise{}; },
         "  receiver: {noise: {}}\n",
         "",
         ""},
        {"a delay support",
         [](auto& c) { c.sar.delay_support_s = {-2.0e-6, 3.0e-6}; },
         "",
         "",
         ", delay_support_s: [-2.0e-6, 3.0e-6]"},
        {"phase error, listed IDs, first window and collection",
         [&](auto& c) {
           c.receiver.noise = sim::Noise{};
           c.receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.25};
           c.timing.transmission_ids = store.ids;
           c.timing.first_window = 5;
           c.timing.collection_id = 3;
         },
         "  first_window: 5\n  collection_id: 3\n  transmission_ids: " +
             [&] {
               std::string text = "[";
               for (std::size_t i = 0; i < store.ids.size(); ++i)
                 text += (i ? ", " : "") + std::to_string(store.ids[i]);
               return text + "]";
             }() +
             "\n  receiver: {noise: {}, phase_error: {quadratic_rad: 0.4, cubic_rad: -0.25}}\n",
         "",
         ""},
        {"ideal_fd",
         [](auto& c) {
           c.waveform.family = sim::WaveformFamily::ideal_fd;
           c.waveform.pulse_energy_s = 1.3e-6;
         },
         "",
         "",
         ""},
        {"typed linear platform",
         [&](auto& c) {
           c.platforms = on_line;
           c.motions = models;
         },
         "",
         "platform: {entity_id: 1, position_m: [0.0, 0.0, 100.0], velocity_m_s: [50.0, 0.0, "
         "0.0], attitude: [1.0, 0.0, 0.0, 0.0]}\n",
         ""}};
    const auto typed_config = [&](const FdCase& c) {
      sim::SimulatorConfig config = base.config();
      config.mode = sim::Mode::sar;
      config.domain = sim::SampleDomain::frequency;
      config.timing.sample_rate_hz = 0;
      config.timing.sample_delay_s = 0;
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
      config.sar.scene_reference_m = {1000.0, 0.0, 0.0};
      config.sar.frequency_step_hz = 1.0e6;
      c.typed(config);
      return config;
    };
    const auto scenario_text = [&](const FdCase& c) {
      std::string text = scenario(kPhaseCode + iso + c.radar);
      text.replace(text.find("mode: pd"), 8, "mode: sar");
      text.replace(text.find("domain: td"), 10, "domain: fd");
      const std::string sampling = "  sample_rate_hz: 20.0e6\n  sample_delay_s: 2.0e-6\n";
      text.replace(text.find(sampling), sampling.size(), "  frequency_step_hz: 1.0e6\n");
      if (c.name == "ideal_fd") {
        const std::size_t at = text.find("  waveform: {family: phase_code");
        text.replace(at,
                     text.find('\n', at) + 1 - at,
                     "  waveform: {family: ideal_fd, pulse_energy: 1.3e-6}\n");
      }
      return text + c.sections +
             "processing:\n  image: {center_m: [1000.0, 0.0, 0.0], nx: 1, ny: 1, dx_m: 1.0, "
             "dy_m: 1.0, method: exact" +
             c.support + "}\n";
    };
    for (const FdCase& c : cases) {
      const sim::SimulatorConfig config = typed_config(c);
      const ParamTree typed =
          simulation_part(typed_dwell_pipeline(config,
                                               base.targets(),
                                               {Epoch{kEpoch}, config.timing.collection_id, 0},
                                               config.timing.first_window),
                          schemas);
      const std::string diff =
          difference(typed,
                     simulation_part(trajectory_form(expand(scenario_text(c))), schemas),
                     "$");
      require(diff.empty(), "sar fd, " + c.name + ": the typed pipeline differs at " + diff);
    }
    // Dwell k of the phase-error case: epoch 25.6 ms later, collection ID 9, offset 500.
    const FdCase& phase = cases[2];
    const sim::SimulatorConfig config = typed_config(phase);
    const std::int64_t later = kEpoch + 25600000;
    const ParamTree typed =
        simulation_part(typed_dwell_pipeline(config, base.targets(), {Epoch{later}, 9, 500}, 5),
                        schemas);
    std::string text = scenario_text(phase);
    const std::string epoch_line = "\nepoch_gps_ns: 1400000000000000000";
    text.replace(text.find(epoch_line),
                 epoch_line.size(),
                 "\nepoch_gps_ns: " + std::to_string(later));
    text.replace(text.find("  collection_id: 3"), 18, "  collection_id: 9");
    std::string moved = "[";
    for (std::size_t i = 0; i < store.ids.size(); ++i)
      moved += (i ? ", " : "") + std::to_string(store.ids[i] + 500);
    moved += "]";
    const std::size_t ids_at = text.find("  transmission_ids: [");
    text.replace(ids_at, text.find('\n', ids_at) - ids_at, "  transmission_ids: " + moved);
    const std::string diff =
        difference(typed, simulation_part(trajectory_form(expand(text)), schemas), "$");
    require(diff.empty(), "sar fd, a later dwell: the typed pipeline differs at " + diff);
    require(!difference(simulation_part(
                            typed_dwell_pipeline(config, base.targets(), {Epoch{later}, 9, 501}, 5),
                            schemas),
                        typed,
                        "$")
                 .empty(),
            "the tree comparison does not see another frequency-domain ID offset");
    // A platform on knots stands at its first pulse's position in the scenario tree, and its
    // sampled model and the Simulator's SRP Doppler replace the scenario's.
    {
      sim::SimulatorConfig knots = typed_config(cases[0]);
      knots.platforms = base.platforms;
      detail::ConfigData data;
      config::Error error{};
      require(is_ok(detail::own_config(knots, data, error)), "own_config");
      require(is_ok(detail::own_targets(base.targets(), 0, data.targets, error)), "own_targets");
      detail::fit_capacity(data);
      const detail::DwellIdentity identity{Epoch{kEpoch}, 1, 0};
      detail::PipelineBuild build;
      require(is_ok(detail::build_pipeline(data, identity, build, error)),
              std::string("build_pipeline: ") + error.path + ": " + error.message);
      const ParamTree& built = *build.pipeline.find("models");
      require(std::string(built.find("platform")->find("type")->string()) ==
                  "curf.simulation.platform.sampled",
              "a platform on knots is not the sampled model");
      const std::vector<double> doppler = detail::fd_doppler(data, identity);
      const ParamTree& afdop = *built.find("timeline")->find("params")->find("sar_afdop");
      require(afdop.size() == doppler.size(), "one SRP Doppler per pulse");
      for (std::size_t p = 0; p < doppler.size(); ++p)
        require(afdop.items()[p].real() == doppler[p],
                "the timeline's SRP Doppler is not the Simulator's");
      require(doppler[1] != 0, "the moving platform's SRP Doppler is zero");
    }
    std::printf(
        "%zu frequency-domain configurations and a later dwell equal their scenario "
        "expansion\n",
        cases.size());
  }

  std::string quaternion_text(const Quat& q) {
    return "[" + real(q[0]) + ", " + real(q[1]) + ", " + real(q[2]) + ", " + real(q[3]) + "]";
  }

  void receive_chain() {
    Base base;
    sim::SimulatorConfig config = base.config();
    Overrides edits;
    std::string chain;
    if (detail::receiver_hardware_available()) {
      config.receiver.stc = sim::Stc{1000.0, 4.0, 60.0};
      config.receiver.filter = sim::Filter{};
      config.receiver.gain = 3.0;
      config.receiver.adc = sim::Adc{.bits = 12, .noise_lsb = 2.0};
      edits = {
          {"models.receiver_stc",
           "{type: curf.receiver_hw.stc, params: {range_m: 1000.0, exponent: 4.0, "
           "max_attenuation_db: 60.0}}"},
          {"models.receiver_filter",
           "{type: curf.receiver_hw.filter, params: {family: butterworth, order: 5, "
           "compensate_delay: true}}"},
          {"models.receiver_gain", "{type: curf.simulation.receiver.gain, params: {gain: 3.0}}"},
          {"models.receiver_adc",
           "{type: curf.receiver_hw.adc, params: {bits: 12, noise_lsb: 2.0}}"},
          {"stages.receive.models.effects",
           "[receiver_stc, receiver_noise, receiver_filter, receiver_gain, receiver_adc]"}};
      chain = "STC, noise, filter, gain and ADC";
    } else {
      config.receiver.gain = 3.0;
      config.receiver.iq = sim::IqImbalance{1.1, 0.9, 0.05};
      config.receiver.dc_sqrt_w = {{1e-6, -1e-6}};
      edits = {
          {"models.receiver_gain", "{type: curf.simulation.receiver.gain, params: {gain: 3.0}}"},
          {"models.receiver_iq",
           "{type: curf.simulation.receiver.iq_imbalance, params: {gain_i: 1.1, gain_q: "
           "0.9, quadrature_error_rad: 0.05}}"},
          {"models.receiver_dc",
           "{type: curf.simulation.receiver.dc_offset, params: {dc_sqrt_w: [1.0e-6, "
           "-1.0e-6]}}"},
          {"stages.receive.models.effects",
           "[receiver_noise, receiver_gain, receiver_iq, receiver_dc]"}};
      chain = "noise, gain, IQ and DC";
      std::printf(
          "SKIPPED (receiver hardware effects not built): the STC, filter and ADC receive chain; "
          "comparing the %s chain instead\n",
          chain.c_str());
    }
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "execute");
    const Dwell typed = typed_dwell(simulator);
    const Dwell reference = run_reference(edits, 64, 1, 256).front();
    same(typed, reference, "receive chain " + chain);
    require(typed.iq != run_reference({}, 64, 1, 256).front().iq, "the chain changed nothing");
    std::printf("receive chain %s: equal\n", chain.c_str());
  }

  void analytic() {
    Base base;
    sim::SimulatorConfig config = base.config();
    config.antenna.transmit = {.type = sim::AntennaType::analytic,
                               .family = sim::PatternFamily::gaussian,
                               .az_beamwidth_rad = 0.6,
                               .el_beamwidth_rad = 0.8,
                               .power_gain = 1000.0};
    config.antenna.receive = config.antenna.transmit;
    const std::string pattern =
        "family: gaussian, az_beamwidth_rad: 0.6, el_beamwidth_rad: 0.8, power_gain: 1000.0";
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const Dwell dwell0 = typed_dwell(simulator);
    const Overrides unsteered{
        {"models.tx_antenna",
         "{type: curf.simulation.antenna.analytic, params: {" + pattern + "}}"},
        {"models.rx_antenna",
         "{type: curf.simulation.antenna.analytic, params: {" + pattern + "}}"}};
    same(dwell0, run_reference(unsteered, 64, 1, 256).front(), "analytic antennas");
    require(dwell0.iq != run_reference({}, 64, 1, 256).front().iq, "the antennas changed nothing");

    // Steer 0.2 rad in azimuth and 0.05 rad in elevation: pattern_to_body = Rz * Ry(-el).
    ok(simulator.update_beam({0.2, 0.05}), simulator, "update_beam");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell dwell1 = typed_dwell(simulator);
    const double a = 0.2 / 2, e = 0.05 / 2;
    const Quat az{std::cos(a), 0, 0, std::sin(a)}, el{std::cos(e), 0, -std::sin(e), 0};
    const Quat q{az[0] * el[0] - az[3] * el[3],
                 az[0] * el[1] + az[1] * el[0] + az[2] * el[3] - az[3] * el[2],
                 az[0] * el[2] - az[1] * el[3] + az[2] * el[0] + az[3] * el[1],
                 az[0] * el[3] + az[1] * el[2] - az[2] * el[1] + az[3] * el[0]};
    Overrides steered{{"models.tx_antenna",
                       "{type: curf.simulation.antenna.analytic, params: {" + pattern +
                           ", pattern_to_body: " + quaternion_text(q) + "}}"},
                      {"models.rx_antenna",
                       "{type: curf.simulation.antenna.analytic, params: {" + pattern +
                           ", pattern_to_body: " + quaternion_text(q) + "}}"},
                      // A pitched analytic pattern is polarized: the receive reference is H.
                      {"models.timeline.params.nominal_rx_jones", "[[1.0, 0.0], [0.0, 0.0]]"},
                      {"models.timeline.params.epoch_gps_ns", std::to_string(kEpoch + 6400000)},
                      {"models.timeline.params.collection_id", "2"},
                      {"models.timeline.params.transmission_id_offset", "64"},
                      {"execution.blocks.0.epoch_gps_ns", std::to_string(kEpoch + 6400000)}};
    same(dwell1, run_reference(steered, 64, 1, 256).front(), "steered analytic antennas");
    require(dwell1.iq != dwell0.iq, "steering changed nothing");
  }

  // Hamilton product a * b of [w, x, y, z] quaternions.
  Quat hamilton(const Quat& a, const Quat& b) {
    return {a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
            a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
            a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
            a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0]};
  }

  // Received power of one dwell: the sum of |IQ|^2.
  double power(const Dwell& dwell) {
    const auto* values = reinterpret_cast<const float*>(dwell.iq.data());
    double sum = 0;
    for (std::size_t i = 0; i < dwell.iq.size() / 4; ++i)
      sum += static_cast<double>(values[i]) * static_cast<double>(values[i]);
    return sum;
  }

  // The route last_dwell() reports, and its reason.
  void reported(const Simulator& simulator,
                sim::DwellRoute route,
                const std::string& reason,
                const std::string& label) {
    sim::DwellReport report;
    ok(simulator.last_dwell(report), simulator, label + ": last_dwell");
    require(report.route == route && std::string(report.reason) == reason,
            label + ": last_dwell reports route " + std::to_string(static_cast<int>(report.route)) +
                " (\"" + report.reason + "\"), expected " +
                std::to_string(static_cast<int>(route)) + " (\"" + reason + "\")");
  }

  // Steering with a non-identity mounting on polarized and table patterns: the typed pipeline
  // equals the scenario expansion with the steered mounting R_z(az) R_y(-el) q_m, and both
  // run. Then the convention itself, from geometry alone: a narrow Gaussian beam steered at a
  // static target at a known azimuth and elevation gives the largest echo, and steering off
  // by delta lowers the two-way echo power by exp(-8 ln 2 (delta / beamwidth)^2).
  void beam() {
    Base base;
    Store store;
    Schemas schemas;
    const sim::Beam beam{0.2, 0.1};
    const Quat mounting{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};
    const Quat turn = hamilton({std::cos(0.1), 0.0, 0.0, std::sin(0.1)},
                               {std::cos(0.05), 0.0, -std::sin(0.05), 0.0});
    const Quat steered = hamilton(turn, mounting);
    struct Pattern {
      std::string name;
      std::function<void(sim::SimulatorConfig&)> typed;
      std::string yaml;
    };
    const std::string q = quaternion_text(steered);
    const std::vector<Pattern> patterns{
        {"polarized gaussian",
         [&](sim::SimulatorConfig& c) {
           c.antenna.transmit = {.type = sim::AntennaType::polarized,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 0.6,
                                 .el_beamwidth_rad = 0.6,
                                 .power_gain = 100.0,
                                 .pattern_to_body = mounting};
           c.antenna.receive = c.antenna.transmit;
         },
         "  antenna: {type: polarized, family: gaussian, az_beamwidth_rad: 0.6, el_beamwidth_rad: "
         "0.6, power_gain: 100.0, polarization: {kind: H}, pattern_to_body: " +
             q + "}\n"},
        {"table",
         [&](sim::SimulatorConfig& c) {
           sim::AntennaPattern table{.type = sim::AntennaType::table,
                                     .power_gain = 10.0,
                                     .pattern_to_body = mounting};
           table.table = {.reference_frequency_hz = 9.5e9,
                          .azimuth_rad = store.az,
                          .elevation_rad = store.el,
                          .field_h = store.field_h,
                          .field_v = store.field_v,
                          .outside_h = {0.01, 0.0},
                          .outside_v = {0.0, 0.0}};
           c.antenna.transmit = c.antenna.receive = table;
           c.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
         },
         "  antenna: {type: table, coordinate_system: az_el, field_unit: sqrt_gain, "
         "reference_frequency_hz: 9.5e9, azimuth_count: 3, elevation_count: 2, outside: {kind: "
         "constant, h: [0.01, 0.0], v: [0.0, 0.0]}, "
         "phase_center_body_m: [0.0, 0.0, 0.0], power_gain: 10.0, pattern_to_body: " +
             q + "}\n  nominal_rx_jones: [[1.0, 0.0], [0.0, 0.0]]\n"}};
    for (const Pattern& pattern : patterns) {
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      pattern.typed(config);
      const ParamTree typed = simulation_part(
          typed_pipeline(config, {{Epoch{kEpoch}, base.times}, base.target_list}, beam),
          schemas);
      const ParamTree expanded =
          simulation_part(trajectory_form(expand(scenario(kPhaseCode + pattern.yaml))), schemas);
      const std::string diff = difference(typed, expanded, "$");
      require(diff.empty(), pattern.name + ": the steered pipeline differs at " + diff);
      Simulator simulator;
      ok(simulator.setup(config), simulator, pattern.name + " setup");
      ok(simulator.update_targets(base.targets()), simulator, "update_targets");
      ok(simulator.update_beam(beam), simulator, "update_beam");
      ok(simulator.execute(), simulator, pattern.name + " steered dwell");
      require(nontrivial(typed_dwell(simulator)), pattern.name + ": the steered dwell is zero");
    }

    // The convention: one static target, no noise, a 0.05 rad two-way Gaussian beam.
    const double width = 0.05, range = 2000.0;
    const auto echo = [&](double az0, double el0, double az, double el) {
      const std::vector<double> times{-0.01, 0.02};
      const std::array<double, 3> at{range * std::cos(el0) * std::cos(az0),
                                     range * std::cos(el0) * std::sin(az0),
                                     range * std::sin(el0)};
      const std::vector<std::array<double, 3>> rows{at, at};
      const std::vector<std::array<double, 3>> still{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
      sim::TargetTrajectory target;
      target.id = 1;
      target.rcs_sqm = 10.0;
      target.position_m = rows;
      target.velocity_m_s = still;
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.receiver = {};
      config.antenna.transmit = {.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = width,
                                 .el_beamwidth_rad = width,
                                 .power_gain = 1000.0};
      config.antenna.receive = config.antenna.transmit;
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets({{Epoch{kEpoch}, times}, {&target, 1}}), simulator, "target");
      ok(simulator.update_beam({az, el}), simulator, "update_beam");
      ok(simulator.execute(), simulator, "steered dwell");
      // The steer is applied in place, to the pipeline setup() built.
      reported(simulator, sim::DwellRoute::in_place, "", "steered dwell");
      return power(typed_dwell(simulator));
    };
    const double ln2 = std::log(2.0);
    double worst = 0;
    const auto falloff = [&](const std::string& axis, double az0, double el0, bool azimuth) {
      const double peak = echo(az0, el0, az0, el0);
      require(peak > 0, axis + ": no echo on boresight");
      for (const double delta : {-0.02, -0.01, 0.01, 0.02}) {
        const double p =
            azimuth ? echo(az0, el0, az0 + delta, el0) : echo(az0, el0, az0, el0 + delta);
        const double predicted = std::exp(-8.0 * ln2 * (delta / width) * (delta / width));
        const double error = std::abs(p / peak / predicted - 1.0);
        worst = std::max(worst, error);
        require(p < peak, axis + ": steering off the target raised the echo");
        require(error < 0.01,
                axis + ": the echo ratio " + real(p / peak) + " at " + real(delta) +
                    " rad differs from the two-way Gaussian " + real(predicted));
      }
    };
    falloff("azimuth", 0.3, 0.0, true);
    falloff("elevation", 0.0, 0.1, false);
    // Both angles at once: the target direction itself gives the largest echo.
    const double az0 = 0.25, el0 = 0.15;
    const double center = echo(az0, el0, az0, el0);
    for (const double daz : {-0.01, 0.0, 0.01})
      for (const double del : {-0.01, 0.0, 0.01})
        if (daz != 0 || del != 0)
          require(echo(az0, el0, az0 + daz, el0 + del) < center,
                  "steering beside the target at (0.25, 0.15) rad gave more echo");
    std::printf("steering convention: largest relative deviation from the Gaussian %.2e\n", worst);
  }

  // A YAML flow document of `value` (JSON-style, which YAML reads).
  std::string flow(const ParamTree& value) {
    switch (value.kind()) {
      case ParamKind::null:
        return "null";
      case ParamKind::boolean:
        return value.boolean() ? "true" : "false";
      case ParamKind::integer:
        return std::to_string(value.integer());
      case ParamKind::real:
        return real(value.real());
      case ParamKind::string: {
        std::string text = "\"";
        for (const char c : value.string()) {
          if (c == '"' || c == '\\') text += '\\';
          text += c;
        }
        return text + "\"";
      }
      case ParamKind::list: {
        std::string text = "[";
        for (std::size_t i = 0; i < value.size(); ++i)
          text += (i ? ", " : "") + flow(value.items()[i]);
        return text + "]";
      }
      case ParamKind::object: {
        std::string text = "{";
        bool first = true;
        for (const auto& [key, item] : value.entries()) {
          text += (first ? "\"" : ", \"") + key + "\": " + flow(item);
          first = false;
        }
        return text + "}";
      }
    }
    return "null";
  }

  // The comparison of the typed dwell with the scenario file's: the typed dwell moves its
  // targets on knots, the scenario's on sampled bodies, with the same knot search and Hermite
  // arithmetic. On x86-64 (no FMA contraction) the dwells are byte-identical, and compared
  // byte for byte; elsewhere, or with CURF_TEST_TOLERANCE_COMPARISON defined, the shape,
  // start, pulse times and noise power are compared exactly and the IQ within 1e-6 of the peak
  // magnitude.
#if defined(__x86_64__) && !defined(CURF_TEST_TOLERANCE_COMPARISON)
  constexpr bool kByteComparison = true;
#else
  constexpr bool kByteComparison = false;
#endif

  // IQ component `i` (interleaved real and imaginary float values) of `dwell`.
  float component(const Dwell& dwell, std::size_t i) {
    float value = 0;
    std::memcpy(&value, dwell.iq.data() + i * sizeof(float), sizeof(float));
    return value;
  }

  // The real component's index of the largest-magnitude IQ sample of `dwell`.
  std::size_t peak_index(const Dwell& dwell) {
    std::size_t best = 0;
    double peak = -1;
    for (std::size_t i = 0; i + 1 < dwell.iq.size() / sizeof(float); i += 2) {
      const double magnitude =
          std::hypot(double(component(dwell, i)), double(component(dwell, i + 1)));
      if (magnitude > peak) {
        peak = magnitude;
        best = i;
      }
    }
    return best;
  }

  // `dwell` with IQ component `i` moved by `delta`.
  Dwell moved(Dwell dwell, std::size_t i, double delta) {
    const float value = static_cast<float>(double(component(dwell, i)) + delta);
    std::memcpy(dwell.iq.data() + i * sizeof(float), &value, sizeof(float));
    return dwell;
  }

  // Throws when `typed` disagrees with the scenario file's dwell `reference` under the selected
  // comparison; prints the result.
  void against_scenario(const Dwell& typed, const Dwell& reference) {
    if constexpr (kByteComparison) {
      same(typed, reference, "the typed dwell against the scenario file");
      std::printf("the typed dwell equals the scenario file's, byte for byte (%zu blocks there)\n",
                  reference.headers.size());
    } else {
      require(typed.channels == reference.channels && typed.pulses == reference.pulses &&
                  typed.samples == reference.samples &&
                  typed.start.gps_ns == reference.start.gps_ns,
              "the typed dwell's shape or start differs from the scenario file's");
      require(typed.pulse_times_s == reference.pulse_times_s &&
                  typed.noise_power == reference.noise_power,
              "the typed dwell's pulse times or noise power differ from the scenario file's");
      std::vector<float> a(typed.iq.size() / 4), b(reference.iq.size() / 4);
      std::memcpy(a.data(), typed.iq.data(), typed.iq.size());
      std::memcpy(b.data(), reference.iq.data(), reference.iq.size());
      double peak = 0, largest = 0;
      for (std::size_t i = 0; i + 1 < b.size(); i += 2) {
        peak = std::max(peak, std::hypot(double(b[i]), double(b[i + 1])));
        largest = std::max(largest, std::hypot(double(a[i]) - b[i], double(a[i + 1]) - b[i + 1]));
      }
      std::printf("typed against scenario file: max |diff| %.3g, peak |IQ| %.3g\n", largest, peak);
      require(peak > 0 && largest <= 1e-6 * peak,
              "the typed dwell differs from the scenario file's by more than 1e-6 of the peak");
    }
  }

  // Whether `typed` agrees with `reference` under the selected comparison.
  bool agrees_with_scenario(const Dwell& typed, const Dwell& reference) {
    try {
      against_scenario(typed, reference);
      return true;
    } catch (const std::runtime_error& error) {
      std::printf("reported: %s\n", error.what());
      return false;
    }
  }

  // tests/simulator/scenario_pd.yaml expanded by scenario::expand and run through
  // Session::configure_yaml with its own execution section, against the typed configuration.
  // The expansion is edited only as a Session requires and as the simulation alone needs:
  // every stage other than schedule, scatter, synthesize and receive (the processing and
  // writer stages) is dropped with its flows, and execution.host_memory_budget (required by
  // a Session) is set to 1 GiB. Its blocks, memory plan, blocks in flight, budgets and work
  // limits stay. The typed dwell is compared under the selected comparison (against_scenario);
  // with `controls`, the negative controls of mapping.scenario_tolerance follow.
  void scenario_file(bool controls) {
    Base base;
    const std::string text = read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/scenario_pd.yaml");
    ParamTree expanded = expand(text);
    static const std::set<std::string> kKept{"schedule", "scatter", "synthesize", "receive"};
    ParamTree stages = ParamTree::object();
    std::vector<std::string> dropped;
    for (const auto& [name, stage] : expanded.find("stages")->entries())
      if (kKept.count(name))
        stages.set(name, stage);
      else
        dropped.push_back(name + " (" + std::string(stage.find("type")->string()) + ")");
    ParamTree flows = ParamTree::list();
    for (const ParamTree& flow_entry : expanded.find("flows")->items()) {
      const std::string from(flow_entry.items()[0].string()), to(flow_entry.items()[1].string());
      if (kKept.count(from.substr(0, from.find('.'))) && kKept.count(to.substr(0, to.find('.'))))
        flows.push(flow_entry);
    }
    expanded.set("stages", stages);
    expanded.set("flows", flows);
    ParamTree execution = *expanded.find("execution");
    execution.set("host_memory_budget", std::int64_t{1} << 30);
    expanded.set("execution", execution);
    std::string dropped_text;
    for (const std::string& name : dropped) dropped_text += " " + name;
    std::printf("dropped stages:%s\n", dropped_text.c_str());
    std::printf("execution kept: blocks %zu, memory_plan %s, blocks_in_flight %s\n",
                execution.find("blocks")->size(),
                execution.find("memory_plan") ? flow(*execution.find("memory_plan")).c_str() : "-",
                execution.find("blocks_in_flight")
                    ? flow(*execution.find("blocks_in_flight")).c_str()
                    : "-");
    const Dwell reference =
        run_reference_text(flow(expanded), {}, 64, 1, 256, {}, kEpoch, 0).front();

    sim::SimulatorConfig config = base.config();
    config.platforms = {};
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "execute");
    const Dwell typed = typed_dwell(simulator);
    std::printf("comparison with the scenario file: %s\n",
                kByteComparison ? "byte equality" : "tolerance 1e-6 of the peak |IQ|");
    against_scenario(typed, reference);
    if (!controls) return;
    // Negative controls: the comparison must report one typed IQ value moved beyond the
    // tolerance and a noise power one ulp away, and accept one IQ value moved within it.
    const std::size_t index = peak_index(reference);
    const double peak =
        std::hypot(double(component(reference, index)), double(component(reference, index + 1)));
    require(!agrees_with_scenario(moved(typed, index, 2e-6 * peak), reference),
            "the comparison accepted an IQ value moved by 2e-6 of the peak");
    Dwell noise = typed;
    noise.noise_power = std::nextafter(noise.noise_power, 2 * noise.noise_power + 1);
    require(!agrees_with_scenario(noise, reference),
            "the comparison accepted a noise power one ulp away");
    const Dwell within = moved(typed, index, 0.5e-6 * peak);
    require(within.iq != typed.iq && agrees_with_scenario(within, reference),
            "the comparison refused an IQ value moved by 0.5e-6 of the peak");
    std::printf(
        "controls: an IQ value moved by 2e-6 of the peak and a noise power one ulp away are "
        "reported, an IQ value moved by 0.5e-6 of the peak is accepted\n");
  }

  // A table antenna's grid reaches its model as arrays (Session::load_antenna_table), not
  // through the tree.
  // 1. A 40 by 30 table: the typed dwell equals, byte for byte, the typed pipeline with the
  //    node counts replaced by the same grid inline, run through Session::configure_yaml.
  // 2. The refusals of load_antenna_table and of prepare without a grid, on the typed
  //    pipeline; a refused load changes nothing, and a later valid load prepares.
  // 3. A 600 by 400 table and a 2 by 2 table of the same bilinear field give the same mean
  //    power within 1e-5; 4097 nodes on an axis are refused by setup().
  struct TableGrid {
    std::vector<double> az, el;
    std::vector<std::array<double, 2>> h, v;
    // Nodes over [-0.5, 0.5] by [-0.25, 0.25] rad; `bilinear` keeps the field linear in
    // azimuth times linear in elevation.
    TableGrid(std::size_t columns, std::size_t rows, bool bilinear)
        : az(columns), el(rows), h(columns * rows), v(columns * rows) {
      for (std::size_t i = 0; i < columns; ++i)
        az[i] = -0.5 + static_cast<double>(i) / static_cast<double>(columns - 1);
      for (std::size_t j = 0; j < rows; ++j)
        el[j] = -0.25 + 0.5 * static_cast<double>(j) / static_cast<double>(rows - 1);
      for (std::size_t j = 0; j < rows; ++j)
        for (std::size_t i = 0; i < columns; ++i) {
          const double f = bilinear ? (1.0 + 0.8 * az[i]) * (1.0 - 1.5 * el[j])
                                    : std::cos(3.0 * az[i]) * std::cos(5.0 * el[j]);
          const double phase = bilinear ? 0.0 : 2.0 * az[i] - 4.0 * el[j];
          h[j * columns + i] = {f * std::cos(phase), f * std::sin(phase)};
          v[j * columns + i] = {0.1 * f, bilinear ? 0.0 : 0.05 * az[i]};
        }
    }
    sim::AntennaPattern pattern() const {
      sim::AntennaPattern value{.type = sim::AntennaType::table, .power_gain = 100.0};
      value.table = {.reference_frequency_hz = 9.5e9,
                     .azimuth_rad = az,
                     .elevation_rad = el,
                     .field_h = h,
                     .field_v = v,
                     .outside_h = {0.01, 0.0},
                     .outside_v = {0.0, 0.0}};
      return value;
    }
    // The grid as the model's inline keys.
    void inline_keys(ParamTree& params) const {
      const auto axis = [](const std::vector<double>& nodes) {
        ParamTree list = ParamTree::list();
        for (const double node : nodes) list.push(node);
        return list;
      };
      const auto grid = [&](const std::vector<std::array<double, 2>>& field) {
        ParamTree rows = ParamTree::list();
        for (std::size_t j = 0; j < el.size(); ++j) {
          ParamTree row = ParamTree::list();
          for (std::size_t i = 0; i < az.size(); ++i)
            row.push(ParamTree::list({field[j * az.size() + i][0], field[j * az.size() + i][1]}));
          rows.push(std::move(row));
        }
        return rows;
      };
      params.set("azimuth_rad", axis(az));
      params.set("elevation_rad", axis(el));
      params.set("field_h", grid(h));
      params.set("field_v", grid(v));
    }
  };

  sim::SimulatorConfig table_config(const Base& base, const TableGrid& grid) {
    sim::SimulatorConfig config = base.config();
    config.platforms = {};
    config.receiver = {};
    config.antenna.transmit = config.antenna.receive = grid.pattern();
    config.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
    return config;
  }

  void antenna_table() {
    Base base;
    const TableGrid grid(40, 30, false);
    const sim::SimulatorConfig config = table_config(base, grid);

    // 1. Typed dwell against the same grid inline.
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "execute");
    const Dwell typed = typed_dwell(simulator);
    signal_present(typed, "table dwell");

    const ParamTree counted = typed_pipeline(config, base.targets());
    ParamTree inlined = counted;
    ParamTree models = *inlined.find("models");
    for (const char* name : {"tx_antenna", "rx_antenna"}) {
      const ParamTree& model = *models.find(name);
      const ParamTree& params = *model.find("params");
      require(params.find("azimuth_count")->integer() == 40 &&
                  params.find("elevation_count")->integer() == 30 && !params.find("azimuth_rad") &&
                  !params.find("field_h"),
              "the typed pipeline does not give the table as node counts");
      ParamTree rewritten = ParamTree::object();
      for (const auto& [key, value] : params.entries())
        if (key != "azimuth_count" && key != "elevation_count") rewritten.set(key, value);
      grid.inline_keys(rewritten);
      ParamTree edited = model;
      edited.set("params", rewritten);
      models.set(name, edited);
    }
    inlined.set("models", models);
    const Dwell reference =
        run_reference_text(flow(inlined), {}, 64, 1, 256, {}, kEpoch, 0).front();
    same(typed, reference, "table dwell against the inline grid");

    // 2. Refusals on the typed pipeline.
    const std::vector<std::array<double, 2>>& h = grid.h;
    const std::vector<std::array<double, 2>>& v = grid.v;
    const AntennaTableGrid good{grid.az, grid.el, h, v};
    const auto configured = [&](Session& session) {
      config::Error error{};
      const Status status = session.configure(counted.view(), error);
      require(is_ok(status), std::string("configure: ") + error.path + ": " + error.message);
    };
    const auto refused = [](const Status& status, const char* text, const std::string& label) {
      require(status.code == StatusCode::invalid_argument && status.message &&
                  std::strstr(status.message, text),
              label + ": expected a refusal with '" + text + "', got '" +
                  (status.message ? status.message : "") + "'");
    };
    const std::string context_text = context_yaml();
    Stream stream;
    require(is_ok(Stream::create(0, stream)), "stream");
    const auto prepare = [&](Session& session, RunContextOwner& context) {
      config::Error error{};
      require(is_ok(RunContextOwner::from_yaml({context_text.data(), context_text.size()},
                                               context,
                                               error)),
              "context");
      require(is_ok(session.set_consumer_streams({&stream, 1})), "consumer streams");
      RunContext run{};
      require(is_ok(context.context(run)), "context view");
      return session.prepare(run, context.owner(), error);
    };
    ComposerOptions options;
    options.builtins = builtins;
    {
      Session session(options);
      refused(session.load_antenna_table({"tx_antenna", 10}, good),
              "configured",
              "load before configure");
      configured(session);
      refused(session.load_antenna_table({"nothing", 7}, good), "no model", "unknown model");
      refused(session.load_antenna_table({"waveform", 8}, good),
              "takes no antenna table",
              "a model that is no antenna");
      std::vector<double> short_az(grid.az.begin(), grid.az.end() - 1);
      refused(session.load_antenna_table({"tx_antenna", 10}, {short_az, grid.el, h, v}),
              "differs from its node counts",
              "a node count that differs");
      std::vector<double> flat = grid.az;
      flat[5] = flat[4];
      refused(session.load_antenna_table({"tx_antenna", 10}, {flat, grid.el, h, v}),
              "must increase",
              "an axis that does not increase");
      std::vector<double> high = grid.el;
      high.back() = 1.6;
      refused(session.load_antenna_table({"tx_antenna", 10}, {grid.az, high, h, v}),
              "must increase",
              "an elevation above pi/2");
      std::vector<std::array<double, 2>> large = h;
      large[8][1] = 1.5e6;
      refused(session.load_antenna_table({"tx_antenna", 10}, {grid.az, grid.el, large, v}),
              "component bound",
              "a field component above 1e6");
      std::vector<std::array<double, 2>> nan = v;
      nan[1][1] = std::nan("");
      refused(session.load_antenna_table({"tx_antenna", 10}, {grid.az, grid.el, h, nan}),
              "component bound",
              "a field component that is not a number");
      // Only the transmit grid is loaded: prepare refuses the receive antenna.
      require(is_ok(session.load_antenna_table({"tx_antenna", 10}, good)), "load transmit");
      RunContextOwner context;
      const Status unloaded = prepare(session, context);
      require(!is_ok(unloaded), "prepare accepted a table antenna without a grid");
      (void)session.close();
      (void)context.drain();
    }
    {
      // Refused loads changed nothing: the valid grids prepare and give the typed dwell.
      Session session(options);
      configured(session);
      std::vector<std::array<double, 2>> large = h;
      large[0][0] = -2e6;
      refused(session.load_antenna_table({"rx_antenna", 10}, {grid.az, grid.el, large, v}),
              "component bound",
              "a refused load");
      require(is_ok(session.load_antenna_table({"tx_antenna", 10}, good)), "load transmit");
      require(is_ok(session.load_antenna_table({"rx_antenna", 10}, good)), "load receive");
      RunContextOwner context;
      require(is_ok(prepare(session, context)), "prepare with both grids");
      refused(session.load_antenna_table({"tx_antenna", 10}, good),
              "already prepared",
              "load after prepare");
      Dwell loaded;
      run_reference_dwell(session, 64, 1, 256, 0, loaded);
      require(loaded.iq == typed.iq, "the Session with loaded grids differs from the typed dwell");
      require(is_ok(session.close()), "close");
      require(is_ok(context.drain()), "drain");
    }

    // 3. A large table against a 2 by 2 table of the same bilinear field.
    double power[2] = {0, 0};
    int index = 0;
    for (const auto& [columns, rows] : {std::pair<std::size_t, std::size_t>{2, 2}, {600, 400}}) {
      const TableGrid bilinear(columns, rows, true);
      Simulator other;
      ok(other.setup(table_config(base, bilinear)), other, "setup of a bilinear table");
      ok(other.update_targets(base.targets()), other, "update_targets");
      ok(other.execute(), other, "execute");
      const Dwell dwell = typed_dwell(other);
      signal_present(dwell, "bilinear table dwell");
      power[index++] = mean_power(dwell);
    }
    std::printf("mean power: 2 by 2 table %.9e, 600 by 400 table %.9e\n", power[0], power[1]);
    require(std::abs(power[1] - power[0]) <= 1e-5 * power[0],
            "a 600 by 400 table differs from the 2 by 2 table of the same bilinear field");

    TableGrid wide(4097, 2, true);
    Simulator limit;
    const Status status = limit.setup(table_config(base, wide));
    require(status.code == StatusCode::invalid_argument &&
                std::string(limit.last_error().path) == "antenna.transmit.table.azimuth_rad",
            std::string("4097 azimuth nodes: expected a refusal at "
                        "antenna.transmit.table.azimuth_rad, got ") +
                limit.last_error().path);
    const TableGrid most(4096, 2, true);
    Simulator widest;
    ok(widest.setup(table_config(base, most)), widest, "setup with 4096 azimuth nodes");
  }

  // mapping.scenario under the tolerance comparison, with the negative controls. Fails when
  // the executable compares byte for byte.
  void scenario_tolerance() {
    require(!kByteComparison,
            "the tolerance comparison was selected, but this executable compares the scenario "
            "file's dwell byte for byte (CURF_TEST_TOLERANCE_COMPARISON is not defined)");
    scenario_file(true);
  }

  // ------------------------------------------------------------------------------------------
  // mapping.bistatic_trees

  // The scenario `text` (of scenario()) made bistatic: platforms tx_site (entity `transmitter`)
  // and rx_site (entity `receiver`), listed in that order unless `swapped`, as the radar's
  // transmitter and its one receiver.
  std::string bistatic_text(std::string text,
                            std::int64_t transmitter,
                            std::int64_t receiver,
                            bool swapped = false) {
    const std::string tx = "  tx_site: {entity_id: " + std::to_string(transmitter) + "}\n";
    const std::string rx = "  rx_site: {entity_id: " + std::to_string(receiver) + "}\n";
    const std::size_t at = text.find("\nradar:\n");
    require(at != std::string::npos, "the scenario has no radar section");
    text.replace(at,
                 8,
                 "\nplatforms:\n" + (swapped ? rx + tx : tx + rx) +
                     "radar:\n  transmitter: {platform: tx_site}\n  receivers:\n    - "
                     "{platform: rx_site}\n");
    return text;
  }

  // `pipeline` with the model `name` replaced by the sampled platform of entity `entity` on
  // `path` (knot capacity 8), as the Simulator's edit writes it.
  ParamTree sampled(ParamTree pipeline,
                    const std::string& name,
                    std::int64_t entity,
                    const sim::PlatformTrajectory& path) {
    std::string text = platform_yaml(path, 8);
    const std::string from = "entity_id: 1,";
    text.replace(text.find(from), from.size(), "entity_id: " + std::to_string(entity) + ",");
    ParamTree models = *pipeline.find("models");
    require(models.find(name) != nullptr, "the expansion has no model " + name);
    models.set(name, Parsed(text).tree());
    pipeline.set("models", models);
    return pipeline;
  }

  // Bistatic configurations against the expansion of the same scenario with `platforms`,
  // `radar.transmitter` and `radar.receivers`: static platforms in either order with any entity
  // IDs, per-side beams on analytic patterns (the transmit pattern steered by the transmit beam,
  // the receive pattern by the receive beam), a receive array with the direct path, history
  // pulses and forward scatter, and platforms on knots (the expansion's linear models replaced
  // by the sampled ones on the same knots). The timeline is bistatic and the schedule binds
  // receiver_platform. Negative control: the beams of the two sides swapped are seen.
  void bistatic_trees() {
    Base base;
    Schemas schemas;
    const std::string iso =
        "  tx_antenna: {type: isotropic, power_gain: 1000.0}\n  rx_antenna: {type: isotropic, "
        "power_gain: 1000.0}\n";
    std::vector<sim::Platform> platforms(2);
    platforms[0].role = sim::PlatformRole::transmitter;
    platforms[0].entity_id = 1;
    platforms[1].role = sim::PlatformRole::receiver;
    platforms[1].entity_id = 2;
    const auto typed_of = [&](const sim::SimulatorConfig& config,
                              const sim::Beam& transmit = {},
                              const sim::Beam& receive = {}) {
      return typed_pipeline(config, base.targets(), transmit, receive);
    };
    const auto check =
        [&](const std::string& label, const ParamTree& typed, const ParamTree& expanded) {
          const ParamTree part = simulation_part(typed, schemas);
          const std::string diff = difference(part, simulation_part(expanded, schemas), "$");
          require(diff.empty(), label + ": the typed pipeline differs at " + diff);
          const ParamTree& models = *part.find("models");
          require(models.find("receiver_platform") != nullptr &&
                      models.find("timeline")->find("params")->find("geometry")->string() ==
                          std::string_view("bistatic"),
                  label + ": the pipeline is not bistatic");
          std::printf("bistatic: %s equals its scenario expansion\n", label.c_str());
        };
    const auto isotropic = [&](std::span<const sim::Platform> list) {
      sim::SimulatorConfig config = base.config();
      config.platforms = list;
      config.receiver = {};
      config.antenna = {};
      config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
      return config;
    };

    // Static platforms, in order and swapped with other entity IDs.
    check("static platforms",
          typed_of(isotropic(platforms)),
          trajectory_form(expand(bistatic_text(scenario(kPhaseCode + iso), 1, 2))));
    std::vector<sim::Platform> swapped{platforms[1], platforms[0]};
    swapped[0].entity_id = 5;
    swapped[1].entity_id = 3;
    check("swapped platforms, entities 3 and 5",
          typed_of(isotropic(swapped)),
          trajectory_form(expand(bistatic_text(scenario(kPhaseCode + iso), 3, 5, true))));

    // Per-side beams: the transmit pattern (identity mounting) steered by 0.2 rad, the receive
    // pattern (a yaw mounting) left as mounted, its beam zero; then the sides swapped.
    const sim::Beam transmit{0.2, 0.0};
    sim::SimulatorConfig analytic = isotropic(platforms);
    const sim::AntennaPattern gaussian{.type = sim::AntennaType::analytic,
                                       .family = sim::PatternFamily::gaussian,
                                       .az_beamwidth_rad = 0.1,
                                       .el_beamwidth_rad = 0.2,
                                       .power_gain = 500.0};
    analytic.antenna.transmit = analytic.antenna.receive = gaussian;
    const Quat yaw{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};
    analytic.antenna.receive.pattern_to_body = yaw;
    const auto pattern = [](const Quat& q) {
      return "{type: analytic, family: gaussian, az_beamwidth_rad: 0.1, el_beamwidth_rad: 0.2, "
             "power_gain: 500.0, pattern_to_body: [" +
             real(q[0]) + ", " + real(q[1]) + ", " + real(q[2]) + ", " + real(q[3]) + "]}";
    };
    const Quat steered{std::cos(0.1), 0.0, 0.0, std::sin(0.1)};
    const ParamTree beams =
        expand(bistatic_text(scenario(kPhaseCode + "  tx_antenna: " + pattern(steered) +
                                      "\n  rx_antenna: " + pattern(yaw) + "\n"),
                             1,
                             2));
    check("per-side beams", typed_of(analytic, transmit, {}), trajectory_form(beams));
    require(!difference(simulation_part(typed_of(analytic, {}, transmit), schemas),
                        simulation_part(trajectory_form(beams), schemas),
                        "$")
                 .empty(),
            "per-side beams: the beams of the two sides swapped are not seen");

    // A receive array with the direct path, history pulses and forward scatter, the receiver
    // standing on two knots away from the transmitter.
    const std::vector<double> times{-0.01, 0.03};
    const std::vector<std::array<double, 3>> rx_at{{2000.0, 500.0, 10.0}, {2000.0, 500.0, 10.0}},
        rx_offsets{{0.0, -0.01, 0.0}, {0.0, 0.01, 0.0}};
    std::vector<sim::Platform> on_knots = platforms;
    on_knots[1].trajectory.times = {Epoch{kEpoch}, times};
    on_knots[1].trajectory.position_m = rx_at;
    sim::SimulatorConfig mixed = isotropic(on_knots);
    mixed.antenna.array = sim::ReceiveArray{rx_offsets, std::array<double, 3>{0.0, 0.0, 0.0}, {}};
    mixed.advanced.synthesis.direct_path = true;
    mixed.timing.history_pulses = 2;
    mixed.advanced.pulses_per_block = 16;
    std::vector<sim::TargetTrajectory> scatterers = base.target_list;
    scatterers[0].silhouette_area_m2 = 2.5;
    check("array, direct path, history pulses, forward scatter, receiver on knots",
          typed_pipeline(mixed, {{Epoch{kEpoch}, base.times}, scatterers}),
          sampled(trajectory_form(expand(bistatic_text(
                      scenario(kPhaseCode + iso +
                                   "  array: {rx_offsets_body_m: [[0.0, -0.01, 0.0], [0.0, 0.01, "
                                   "0.0]], tx_offsets_body_m: [[0.0, 0.0, 0.0]]}\n  synthesis: "
                                   "{direct_path: true}\n  history_pulses: 2\n",
                               ", forward_scatter: {silhouette_area_m2: 2.5}"),
                      1,
                      2))),
                  "receiver_platform",
                  2,
                  on_knots[1].trajectory));

    // Both platforms on knots, the transmitter with attitudes (the base platform's).
    std::vector<sim::Platform> moving = on_knots;
    moving[0].trajectory = base.platforms.front().trajectory;
    check("both platforms on knots",
          typed_of(isotropic(moving)),
          sampled(sampled(trajectory_form(expand(bistatic_text(scenario(kPhaseCode + iso), 1, 2))),
                          "platform",
                          1,
                          moving[0].trajectory),
                  "receiver_platform",
                  2,
                  moving[1].trajectory));
  }

  // ------------------------------------------------------------------------------------------
  // mapping.clutter_trees

  // The work limits of a pipeline: max_carriers, max_paths and max_bytes.
  std::array<std::int64_t, 3> work_limits(const ParamTree& pipeline) {
    const ParamTree& limits = *pipeline.find("execution")->find("work_limits");
    return {limits.find("max_carriers")->integer(),
            limits.find("max_paths")->integer(),
            limits.find("max_bytes")->integer()};
  }

  // The mechanism list of a pipeline's scatter stage `stage`, as text, or "(none)" without it.
  std::string mechanisms(const ParamTree& pipeline, const char* stage = "scatter") {
    const ParamTree* found = pipeline.find("stages")->find(stage);
    if (found == nullptr) return "(none)";
    std::string text;
    for (const ParamTree& name : found->find("models")->find("mechanism")->items())
      text += (text.empty() ? "" : ", ") + std::string(name.string());
    return "[" + text + "]";
  }

  // Land clutter in pulse-Doppler and FMCW against the expansion of the same scenario with its
  // `clutter` section: each shape (an annulus with and without an azimuth sector, a polygon),
  // each kind of terrain (preset, gamma, sigma0 table), each family, wind on and off, automatic
  // and explicit spacing, several regions, a receive array with history pulses, and FMCW with
  // a history ramp. The simulation part (the clutter model's params and bindings and the
  // scatter stage's mechanisms [points, clutter] included) is equal, and each of the
  // Simulator's work limits is at least the expansion's. Without targets the Simulator keeps
  // the point scene: its mechanisms are [points, clutter] where the expansion's are [clutter],
  // and the clutter model is the same. A later dwell's pipeline pins the clutter's
  // motion_reference_epoch_gps_ns to the identity's motion origin when it differs from the
  // dwell's epoch, and writes nothing when they are equal.
  void clutter_trees() {
    Base base;
    Store store;
    Schemas schemas;
    const std::string iso =
        "  tx_antenna: {type: isotropic, power_gain: 1000.0}\n  rx_antenna: {type: isotropic, "
        "power_gain: 1000.0}\n";
    const std::vector<std::array<double, 2>> polygon{{300.0, -200.0},
                                                     {900.0, -150.0},
                                                     {800.0, 300.0}};
    const std::vector<double> grazing{0.0, 10.0}, levels{-25.0, -15.0};
    struct ClutterCase {
      std::string name;
      std::function<void(std::vector<sim::ClutterRegion>&, sim::SimulatorConfig&)> typed;
      std::string regions;  // the scenario's clutter.regions list items
      std::string radar;    // further radar keys
      bool fmcw = false;
    };
    const std::vector<ClutterCase> cases{
        {"an annulus sector, gamma, K, wind, automatic spacing",
         [](auto& r, auto&) {
           r[0].shape.annulus = {{0.0, 0.0}, {300.0, 2000.0}, std::array<double, 2>{-20.0, 20.0}};
           r[0].terrain.kind = sim::ClutterTerrainKind::gamma;
           r[0].terrain.gamma_db = -20.0;
           r[0].distribution = sim::ClutterDistribution{sim::ClutterFamily::k, 1.0};
           r[0].wind_mps = 10.0;
           r[0].seed = 11;
         },
         "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: [300.0, 2000.0], azimuth_deg: "
         "[-20.0, 20.0]}}, terrain: {gamma_db: -20.0}, distribution: {family: k, shape: 1.0}, "
         "wind_mps: 10.0, seed: 11}\n",
         ""},
        {"a full annulus, preset, Weibull, explicit spacing",
         [](auto& r, auto&) {
           r[0].shape.annulus = {{100.0, -50.0}, {500.0, 3000.0}, std::nullopt};
           r[0].terrain.kind = sim::ClutterTerrainKind::preset;
           r[0].terrain.preset = sim::ClutterTerrainPreset::agricultural_low_relief;
           r[0].distribution = sim::ClutterDistribution{sim::ClutterFamily::weibull, 1.2};
           r[0].patch_spacing_m = 50.0;
           r[0].seed = 5;
         },
         "    - {shape: {annulus: {center_m: [100.0, -50.0], range_m: [500.0, 3000.0]}}, terrain: "
         "agricultural_low_relief, distribution: {family: weibull, shape: 1.2}, patch_spacing_m: "
         "50.0, seed: 5}\n",
         ""},
        {"a polygon, a sigma0 table, lognormal, and a Rayleigh annulus with the model's "
         "default statistics beside it",
         [&](auto& r, auto&) {
           r[0].shape.kind = sim::ClutterShapeKind::polygon;
           r[0].shape.polygon = polygon;
           r[0].terrain.kind = sim::ClutterTerrainKind::sigma0_table;
           r[0].terrain.sigma0_table = {grazing, levels};
           r[0].distribution = sim::ClutterDistribution{sim::ClutterFamily::lognormal, 1.0};
           r[0].seed = 3;
           r.push_back({});
           r[1].shape.annulus = {{0.0, 0.0}, {2500.0, 3500.0}, std::array<double, 2>{170.0, 200.0}};
           r[1].terrain.kind = sim::ClutterTerrainKind::gamma;
           r[1].terrain.gamma_db = -12.5;
           r[1].distribution = sim::ClutterDistribution{sim::ClutterFamily::rayleigh, 7.0};
           r[1].patch_spacing_m = 20.0;
           r.push_back({});
           r[2].shape.annulus = {{0.0, 0.0}, {1000.0, 1200.0}, std::nullopt};
           r[2].terrain.kind = sim::ClutterTerrainKind::gamma;
           r[2].terrain.gamma_db = -30.0;
           r[2].wind_mps = 3.0;
           r[2].seed = 8;
         },
         "    - {shape: {polygon: [[300.0, -200.0], [900.0, -150.0], [800.0, 300.0]]}, terrain: "
         "{sigma0_table: {grazing_deg: [0.0, 10.0], sigma0_db: [-25.0, -15.0]}}, distribution: "
         "{family: lognormal, shape: 1.0}, seed: 3}\n"
         "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: [2500.0, 3500.0], azimuth_deg: "
         "[170.0, 200.0]}}, terrain: {gamma_db: -12.5}, distribution: {family: rayleigh}, "
         "patch_spacing_m: 20.0, seed: 0}\n"
         "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: [1000.0, 1200.0]}}, terrain: "
         "{gamma_db: -30.0}, wind_mps: 3.0, seed: 8}\n",
         ""},
        {"a receive array with history pulses",
         [&](auto& r, auto& c) {
           r[0].shape.annulus = {{0.0, 0.0}, {300.0, 2000.0}, std::nullopt};
           r[0].terrain.kind = sim::ClutterTerrainKind::gamma;
           r[0].terrain.gamma_db = -20.0;
           c.timing.history_pulses = 1;
           c.antenna.array = sim::ReceiveArray{store.rx, std::nullopt, {}};
         },
         "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: [300.0, 2000.0]}}, terrain: "
         "{gamma_db: -20.0}, seed: 0}\n",
         "  history_pulses: 1\n  array:\n    rx_offsets_body_m: " + list3(store.rx) + "\n"},
        {"FMCW with a history ramp",
         [](auto& r, auto& c) {
           r[0].shape.annulus = {{0.0, 0.0}, {20.0, 300.0}, std::array<double, 2>{-30.0, 30.0}};
           r[0].terrain.kind = sim::ClutterTerrainKind::gamma;
           r[0].terrain.gamma_db = -20.0;
           r[0].wind_mps = 5.0;
           c.mode = sim::Mode::fmcw;
           c.ramp.duration_s = 2.0e-5;
           c.ramp.slope_hz_per_s = 3.0e12;
           c.ramp.history_ramps = 1;
         },
         "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: [20.0, 300.0], azimuth_deg: "
         "[-30.0, 30.0]}}, terrain: {gamma_db: -20.0}, wind_mps: 5.0, seed: 0}\n",
         "  ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, history_ramps: 1}\n",
         true},
        {"FMCW with a history ramp, a receive array and the direct path",
         [&](auto& r, auto& c) {
           r[0].shape.annulus = {{0.0, 0.0}, {20.0, 300.0}, std::array<double, 2>{-30.0, 30.0}};
           r[0].terrain.kind = sim::ClutterTerrainKind::gamma;
           r[0].terrain.gamma_db = -20.0;
           c.mode = sim::Mode::fmcw;
           c.ramp.duration_s = 2.0e-5;
           c.ramp.slope_hz_per_s = 3.0e12;
           c.ramp.history_ramps = 1;
           c.antenna.array = sim::ReceiveArray{store.apart, std::nullopt, {}};
           c.advanced.synthesis.direct_path = true;
         },
         "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: [20.0, 300.0], azimuth_deg: "
         "[-30.0, 30.0]}}, terrain: {gamma_db: -20.0}, seed: 0}\n",
         "  ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, history_ramps: 1}\n"
         "  synthesis: {direct_path: true}\n  array:\n    rx_offsets_body_m: " +
             list3(store.apart) + "\n",
         true}};
    const auto text_of = [&](const ClutterCase& c, std::int64_t max_patches) {
      std::string text = scenario((c.fmcw ? "" : kPhaseCode) + iso + c.radar);
      if (c.fmcw) text.replace(text.find("mode: pd"), 8, "mode: fmcw");
      return text + "clutter:\n  max_patches: " + std::to_string(max_patches) + "\n  regions:\n" +
             c.regions;
    };
    for (const ClutterCase& c : cases) {
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
      std::vector<sim::ClutterRegion> regions(1);
      c.typed(regions, config);
      config.clutter = sim::LandClutter{50000, regions};
      const ParamTree typed = typed_pipeline(config, base.targets());
      const ParamTree expanded = expand(text_of(c, 50000));
      const std::string diff = difference(simulation_part(typed, schemas),
                                          simulation_part(trajectory_form(expanded), schemas),
                                          "$");
      require(diff.empty(), "clutter, " + c.name + ": the typed pipeline differs at " + diff);
      require(mechanisms(typed) == "[points, clutter]",
              "clutter, " + c.name + ": the scatter stage binds " + mechanisms(typed));
      const std::array<std::int64_t, 3> ours = work_limits(typed), theirs = work_limits(expanded);
      for (std::size_t i = 0; i < 3; ++i)
        require(ours[i] >= theirs[i],
                "clutter, " + c.name + ": work limit " + std::to_string(i) + " is " +
                    std::to_string(ours[i]) + ", below the expansion's " +
                    std::to_string(theirs[i]));
      std::printf("clutter, %s: equal; work limits %lld, %lld, %lld (expansion %lld, %lld, %lld)\n",
                  c.name.c_str(),
                  static_cast<long long>(ours[0]),
                  static_cast<long long>(ours[1]),
                  static_cast<long long>(ours[2]),
                  static_cast<long long>(theirs[0]),
                  static_cast<long long>(theirs[1]),
                  static_cast<long long>(theirs[2]));
    }
    // Negative control: another seed is seen.
    {
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
      std::vector<sim::ClutterRegion> regions(1);
      cases[0].typed(regions, config);
      regions[0].seed = 12;
      config.clutter = sim::LandClutter{50000, regions};
      require(
          !difference(simulation_part(typed_pipeline(config, base.targets()), schemas),
                      simulation_part(trajectory_form(expand(text_of(cases[0], 50000))), schemas),
                      "$")
               .empty(),
          "the tree comparison does not see another clutter seed");
    }
    // Without targets: the clutter model equals the expansion's, the mechanisms differ by the
    // points the Simulator keeps.
    {
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
      std::vector<sim::ClutterRegion> regions(1);
      cases[0].typed(regions, config);
      config.clutter = sim::LandClutter{50000, regions};
      const ParamTree typed = typed_pipeline(config, {});
      std::string text = text_of(cases[0], 50000);
      const std::size_t from = text.find("scene:\n"), to = text.find("radar:\n");
      text.erase(from, to - from);
      const std::size_t kinematics = text.find("kinematics:\n");
      if (kinematics != std::string::npos)
        text.erase(kinematics, text.find("radar:\n") - kinematics);
      const ParamTree expanded = expand(text);
      require(mechanisms(typed) == "[points, clutter]" && mechanisms(expanded) == "[clutter]",
              "without targets: the mechanisms are " + mechanisms(typed) + " and " +
                  mechanisms(expanded));
      const std::string diff =
          difference(schemas.normalize("curf.land_clutter.clutter",
                                       *typed.find("models")->find("clutter")->find("params")),
                     schemas.normalize("curf.land_clutter.clutter",
                                       *expanded.find("models")->find("clutter")->find("params")),
                     "$.models.clutter.params");
      require(diff.empty(), "without targets: the clutter model differs at " + diff);
      const std::array<std::int64_t, 3> ours = work_limits(typed), theirs = work_limits(expanded);
      for (std::size_t i = 0; i < 3; ++i)
        require(ours[i] >= theirs[i], "without targets: a work limit is below the expansion's");
    }
    // A later dwell's pipeline: the motion reference pinned to the motion origin, or left out.
    {
      sim::SimulatorConfig config = base.config();
      config.platforms = {};
      config.receiver = {};
      config.antenna = {};
      std::vector<sim::ClutterRegion> regions(1);
      cases[0].typed(regions, config);
      config.clutter = sim::LandClutter{50000, regions};
      const std::int64_t later = kEpoch + 6400000;
      const auto clutter_params = [&](std::optional<Epoch> origin) {
        const ParamTree pipeline =
            typed_dwell_pipeline(config, base.targets(), {Epoch{later}, 9, 64, origin}, 0);
        return *pipeline.find("models")->find("clutter")->find("params");
      };
      const ParamTree pinned = clutter_params(Epoch{kEpoch});
      require(pinned.find("motion_reference_epoch_gps_ns") &&
                  pinned.find("motion_reference_epoch_gps_ns")->integer() == kEpoch,
              "a later dwell's clutter is not pinned to the motion origin");
      require(!clutter_params(Epoch{later}).find("motion_reference_epoch_gps_ns") &&
                  !clutter_params(std::nullopt).find("motion_reference_epoch_gps_ns"),
              "a dwell at the motion origin pins the clutter");
    }
    std::printf("%zu clutter configurations equal their scenario expansion\n", cases.size());
  }

  // ------------------------------------------------------------------------------------------
  // mapping.terrain_trees

  // The rural scene of terrain_rural_64m.yaml as a typed configuration (frequency domain, a
  // linear platform), with `terrain`.
  sim::SimulatorConfig rural_config(const sim::Terrain& terrain,
                                    std::span<const sim::Platform> platforms,
                                    std::span<const sim::MotionModel> motions,
                                    std::span<const std::int64_t> ids) {
    sim::SimulatorConfig value;
    value.mode = sim::Mode::sar;
    value.domain = sim::SampleDomain::frequency;
    value.timing.prf_hz = 64.09501640857063;
    value.timing.pulses = 80;
    value.timing.samples = 153;
    value.timing.transmission_ids = ids;
    value.timing.first_window = 1000000;
    value.timing.collection_id = 282195190;
    value.waveform.carrier_hz = 9.65e9;
    value.waveform.duration_s = 1.0e-5;
    value.waveform.bandwidth_hz = 164885851.9;
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::polarized;
    pattern.family = sim::PatternFamily::isotropic;
    pattern.polarization.kind = sim::PolarizationKind::v;
    value.antenna.transmit = value.antenna.receive = pattern;
    value.platforms = platforms;
    value.motions = motions;
    value.scene.rcs_seed = 1;
    value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
    value.advanced.pulses_per_block = 16;
    value.epoch = Epoch{1300000000000000000};
    value.sar.delay_support_s = {-4.980785003372436e-07, 3.103583192651855e-07};
    value.sar.frequency_step_hz = 986159.4013157894;
    value.terrain = terrain;
    return value;
  }

  sim::Terrain rural_terrain() {
    sim::Terrain terrain;
    terrain.surface.seed = 5101;
    terrain.surface.origin_m = {-64.0, -64.0};
    terrain.surface.extent_m = {128.0, 128.0};
    terrain.surface.preset = sim::SurfacePreset::flat_farmland;
    terrain.surface.templates.crown_scale = 1.8;
    terrain.clutter.seed = 5;
    terrain.clutter.region = {{-32.0, -32.0}, {64.0, 64.0}};
    terrain.clutter.canopy_layers = 6;
    return terrain;
  }

  std::string substituted(std::string text, const std::string& from, const std::string& to) {
    const std::size_t at = text.find(from);
    require(at != std::string::npos, "the scenario has no '" + from + "'");
    return text.replace(at, from.size(), to);
  }

  void terrain_trees() {
    Schemas schemas;
    const std::string rural =
        read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/terrain_rural_64m.yaml");
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < 80; ++k) ids.push_back(7000000001 + 11 * k);
    sim::MotionModel line;
    line.position_m = {-73.95270748953547, -5999.999999999999, 6000.0};
    line.velocity_m_s = {120.0, 0.0, 0.0};
    const std::vector<sim::MotionModel> motions{line};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 0;
    // Every optional field set, as typed values and as the scenario's keys.
    sim::Terrain full = rural_terrain();
    full.surface.terrain = {sim::ReliefStyle::rolling, 20.0, 5.0, 300.0};
    full.surface.land_cover.fractions =
        sim::LandCoverFractions{0.1, 0.2, 0.2, 0.1, 0.15, 0.15, 0.05, 0.05};
    full.surface.land_cover.parcel_size_m = 60.0;
    full.surface.land_cover.road_width_m = 5.0;
    full.surface.land_cover.forest_clumping = 0.4;
    full.surface.land_cover.terrain_preference = 0.6;
    full.surface.land_cover.isolated_trees_per_km2 = 50.0;
    full.surface.land_cover.stand_spacing = 1.2;
    full.surface.land_cover.height_correlation_m = 30.0;
    full.surface.land_cover.hedgerows = {true, 0.3};
    full.surface.land_cover.riparian = true;
    full.surface.land_cover.river = false;
    full.surface.soil = {0.25,
                         0.3,
                         std::array<double, 2>{0.004, 0.01},
                         std::array<double, 2>{0.03, 0.05}};
    full.surface.templates = {false, 1.5, {2.0, 1.0, 2.0}};
    full.clutter.patch_spacing_m = 0.25;
    full.clutter.canopy_layers = 3;
    full.clutter.components = {true, false, true, false, true};
    full.clutter.wind_mps = 6.0;
    full.clutter.visibility_interval_ns = 1000000;
    full.clutter.footprint_radius_m = 20.0;
    full.clutter.max_tile_carriers = 100000;
    full.clutter.max_trunks = 500;
    full.clutter.max_block_rows = 8;
    const std::string full_text = substituted(
        substituted(rural,
                    "    preset: flat_farmland\n    templates: {crown_scale: 1.8}\n",
                    "    preset: flat_farmland\n"
                    "    terrain: {style: rolling, elevation_range_m: 20.0, roughness: 5.0, "
                    "rolloff_length_m: 300.0}\n"
                    "    land_cover:\n"
                    "      fractions: {bare_soil: 0.1, grass: 0.2, crop: 0.2, shrub: 0.1, "
                    "forest_broadleaf: 0.15, forest_conifer: 0.15, water: 0.05, road: 0.05}\n"
                    "      parcel_size_m: 60.0\n      road_width_m: 5.0\n"
                    "      forest_clumping: 0.4\n      terrain_preference: 0.6\n"
                    "      isolated_trees_per_km2: 50.0\n      stand_spacing: 1.2\n"
                    "      height_correlation_m: 30.0\n"
                    "      hedgerows: {enabled: true, gap_fraction: 0.3}\n"
                    "      riparian: true\n      river: false\n"
                    "    soil: {moisture_mean: 0.25, valley_wetness: 0.3, rms_height_m: [0.004, "
                    "0.01], correlation_length_m: [0.03, 0.05]}\n"
                    "    templates: {variations: false, crown_scale: 1.5, foliage_variation: "
                    "{tree_db: 2.0, clump_db: 1.0, clump_scale_m: 2.0}}\n"),
        "    canopy_layers: 6\n    wind_mps: 4.0\n    max_block_rows: 16\n",
        "    patch_spacing_m: 0.25\n    canopy_layers: 3\n"
        "    components: {ground: true, canopy: false, trunk: true, shadow: false, motion: true}\n"
        "    wind_mps: 6.0\n    visibility_interval_ns: 1000000\n    footprint_radius_m: 20.0\n"
        "    max_tile_carriers: 100000\n    max_trunks: 500\n    max_block_rows: 8\n");
    struct TerrainCase {
      std::string name;
      sim::Terrain terrain;
      std::string text;
      bool time = false;
      std::int64_t pulses_per_block = 16;
    };
    // The time domain: the frequency keys replaced by fast-time sampling, the image a
    // placeholder, no footprint culling.
    const auto time_domain = [&](std::string text) {
      text = substituted(text, "domain: fd", "domain: td");
      const std::size_t list = text.find("  transmission_ids:");
      text.erase(list, text.find("  carrier_hz:") - list);
      text = substituted(text,
                         "  frequency_step_hz: 986159.4013157894\n",
                         "  sample_rate_hz: 200000000.0\n  sample_delay_s: 5.63e-05\n");
      const std::size_t processing = text.find("processing:");
      text.replace(processing,
                   text.find("output:") - processing,
                   "processing:\n  image: {center_m: [0.0, 0.0, 0.0], nx: 1, ny: 1, dx_m: 1.0, "
                   "dy_m: 1.0, method: exact}\n");
      return substituted(text, "    footprint_radius_m: 20.0\n", "");
    };
    sim::Terrain full_time = full;
    full_time.clutter.footprint_radius_m.reset();
    // Objects that shade the clutter, without meshes: built in every build.
    const std::vector<sim::TerrainObject> shade{
        {{0.0, 8.0}, 30.0, sim::ObjectMode::upright, {16.0, 10.0}, 8.0, std::nullopt, true},
        {{-20.0, -18.0}, std::nullopt, sim::ObjectMode::conform, {6.0, 4.0}, 3.0, -0.5, true}};
    sim::Terrain shaded = rural_terrain();
    shaded.objects = shade;
    const std::string shaded_text =
        rural +
        "  objects:\n    o0: {position_m: [0.0, 8.0], heading_deg: 30.0, mode: upright, "
        "footprint_m: [16.0, 10.0], height_m: 8.0}\n    o1: {position_m: [-20.0, -18.0], mode: "
        "conform, footprint_m: [6.0, 4.0], height_m: 3.0, base_offset_m: -0.5}\n"
        "kinematics:\n  m0: {type: linear}\n";
    const std::vector<TerrainCase> cases{
        {"the rural scene, every optional field absent", rural_terrain(), rural},
        {"objects that shade the clutter, without meshes", shaded, shaded_text},
        {"every optional field set", full, full_text, false, 8},
        {"every optional field set, the time domain", full_time, time_domain(full_text), true, 8}};
    for (const TerrainCase& c : cases) {
      sim::SimulatorConfig config = rural_config(c.terrain, platforms, motions, ids);
      config.advanced.pulses_per_block = c.pulses_per_block;
      if (c.time) {
        config.domain = sim::SampleDomain::time;
        config.timing.transmission_ids = {};
        config.timing.sample_rate_hz = 2.0e8;
        config.timing.sample_delay_s = 5.63e-5;
        config.sar = {};
      }
      const ParamTree typed = typed_pipeline(config, {});
      const ParamTree expanded = expand(
          substituted(c.text,
                      "execution:\n  pulses_per_block: 16",
                      "execution:\n  pulses_per_block: " + std::to_string(c.pulses_per_block)));
      const std::string diff =
          difference(simulation_part(typed, schemas), simulation_part(expanded, schemas), "$");
      require(diff.empty(), "terrain, " + c.name + ": the typed pipeline differs at " + diff);
      require(mechanisms(typed) == "[terrain_clutter]" && mechanisms(expanded) == mechanisms(typed),
              "terrain, " + c.name + ": the scatter stage binds " + mechanisms(typed));
      const ParamTree* plan = typed.find("execution")->find("memory_plan");
      require(plan && plan->find("maximum_windows") &&
                  plan->find("maximum_windows")->integer() == c.terrain.clutter.max_block_rows,
              "terrain, " + c.name + ": the memory plan's blocks are not capped at max_block_rows");
      const std::array<std::int64_t, 3> ours = work_limits(typed), theirs = work_limits(expanded);
      for (std::size_t i = 0; i < 3; ++i)
        require(ours[i] >= theirs[i],
                "terrain, " + c.name + ": a work limit is below the expansion's");
      std::printf("terrain, %s: equal\n", c.name.c_str());
    }
    // Negative control: another clutter seed is seen.
    {
      sim::Terrain other = rural_terrain();
      other.clutter.seed = 6;
      const std::string diff = difference(
          simulation_part(typed_pipeline(rural_config(other, platforms, motions, ids), {}),
                          schemas),
          simulation_part(expand(rural), schemas),
          "$");
      require(diff.find("terrain_clutter") != std::string::npos,
              "another clutter seed is not seen: " + diff);
    }
    // A later dwell's clutter: pinned to the motion origin only when that differs from its epoch.
    {
      const sim::SimulatorConfig config = rural_config(rural_terrain(), platforms, motions, ids);
      const std::int64_t first = 1300000000000000000, later = first + 1248000000;
      const auto clutter_params = [&](std::optional<Epoch> origin) {
        const ParamTree pipeline =
            typed_dwell_pipeline(config,
                                 {},
                                 {Epoch{later}, 282195191, 7000000870, origin},
                                 1000000);
        return *pipeline.find("models")->find("terrain_clutter")->find("params");
      };
      const ParamTree pinned = clutter_params(Epoch{first});
      require(pinned.find("motion_reference_epoch_gps_ns") &&
                  pinned.find("motion_reference_epoch_gps_ns")->integer() == first,
              "a later dwell's terrain clutter is not pinned to the motion origin");
      require(!clutter_params(Epoch{later}).find("motion_reference_epoch_gps_ns") &&
                  !clutter_params(std::nullopt).find("motion_reference_epoch_gps_ns"),
              "a dwell at the motion origin pins the terrain clutter");
    }
    // A target added and removed again: [points, terrain_clutter] and the configuration's delay
    // support with it, [terrain_clutter] and the same support without it.
    {
      const sim::SimulatorConfig config = rural_config(rural_terrain(), platforms, motions, ids);
      const std::vector<double> times{0.0, 1.0};
      sim::TargetTrajectory target;
      target.id = 1;
      const std::vector<std::array<double, 3>> at(2, {0.0, 0.0, 0.0}), still(2, {0.0, 0.0, 0.0});
      target.position_m = at;
      target.velocity_m_s = still;
      const std::vector<sim::TargetTrajectory> targets{target};
      const auto declared = [](const ParamTree& pipeline) {
        const ParamTree& params = *pipeline.find("models")->find("timeline")->find("params");
        return std::array<double, 2>{number(params.find("sar_toa1_s")->items()[0]),
                                     number(params.find("sar_toa2_s")->items()[0])};
      };
      const std::array<double, 2> support{-4.980785003372436e-07, 3.103583192651855e-07};
      const ParamTree with = typed_pipeline(config, {{Epoch{1300000000000000000}, times}, targets});
      const ParamTree without = typed_pipeline(config, {});
      require(mechanisms(with) == "[points, terrain_clutter]" && declared(with) == support,
              "terrain with a target: " + mechanisms(with));
      require(mechanisms(without) == "[terrain_clutter]" && declared(without) == support,
              "terrain without targets: " + mechanisms(without));
    }
    std::printf("%zu terrain configurations equal their scenario expansion\n", cases.size());
  }

  // ------------------------------------------------------------------------------------------
  // mapping.sea_trees

  // The 32 m case of the sea-clutter example (sea_x_ss3_32m.yaml) as a typed configuration
  // (frequency domain, a linear platform), with `sea`.
  sim::SimulatorConfig sea_config(const sim::Sea& sea,
                                  std::span<const sim::Platform> platforms,
                                  std::span<const sim::MotionModel> motions,
                                  std::span<const std::int64_t> ids) {
    sim::SimulatorConfig value;
    value.mode = sim::Mode::sar;
    value.domain = sim::SampleDomain::frequency;
    value.timing.prf_hz = 94.92347542178521;
    value.timing.pulses = 64;
    value.timing.samples = 281;
    value.timing.transmission_ids = ids;
    value.timing.first_window = 1000000;
    value.timing.collection_id = 282195190;
    value.waveform.carrier_hz = 9.65e9;
    value.waveform.duration_s = 1.0e-5;
    value.waveform.bandwidth_hz = 373710623.179803;
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::polarized;
    pattern.family = sim::PatternFamily::isotropic;
    pattern.polarization.kind = sim::PolarizationKind::v;
    value.antenna.transmit = value.antenna.receive = pattern;
    value.platforms = platforms;
    value.motions = motions;
    value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
    value.advanced.pulses_per_block = 16;
    value.epoch = Epoch{1300000000000000000};
    value.sar.scene_reference_m = {0.0, 2800.830152838839, 0.0};
    value.sar.delay_support_s = {-3.288692654972378e-07, 3.2944955154893753e-07};
    value.sar.frequency_step_hz = 1213346.1791552044;
    value.sea = sea;
    return value;
  }

  sim::Sea example_sea() {
    sim::Sea sea;
    sea.surface.seed = 7;
    sea.surface.sea_state = 3;
    sea.surface.direction_deg = 270.0;
    sea.surface.current_mps = std::array<double, 2>{0.0, 0.0};
    sea.surface.choppiness = 1.0;
    sea.surface.mean_level_m = 0.0;
    sea.surface.region.center_m = std::array<double, 2>{0.0, 2800.830152838839};
    sea.surface.region.extent_m = std::array<double, 2>{160.0, 160.0};
    sea.surface.region.spacing_m = 0.5;
    sea.surface.second_order = {true, 8};
    sim::SeaClutter& clutter = sea.clutter.emplace();
    clutter.seed = 3;
    clutter.region = {{-16.0, 2784.830152838839}, {32.0, 32.0}};
    clutter.patch_spacing_m = 1.0;
    return sea;
  }

  void sea_trees() {
    Schemas schemas;
    // The reference without its empty overrides mapping (the typed part writes overrides only
    // when one is set).
    const std::string reference =
        substituted(read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/sea_x_ss3_32m.yaml"),
                    "    overrides: {}\n",
                    "");
    const std::string head = reference.substr(0, reference.find("sea:\n"));
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < 64; ++k) ids.push_back(7000000001 + 11 * k);
    sim::MotionModel line;
    line.position_m = {-49.77693851815711, 0.0, 4000.0};
    line.velocity_m_s = {150.0, 0.0, 0.0};
    const std::vector<sim::MotionModel> motions{line};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 0;

    // Every optional field absent, and every one set.
    sim::Sea bare;
    bare.clutter = example_sea().clutter;
    const std::string bare_text =
        head +
        "sea:\n  surface: {}\n  clutter:\n    seed: 3\n    region:\n      origin_m: [-16.0, "
        "2784.830152838839]\n      extent_m: [32.0, 32.0]\n    patch_spacing_m: 1.0\n";
    const std::vector<sim::SeaTile> cascade{{2048.0, 1024}, {60.0, 256}};
    sim::Sea full = example_sea();
    full.surface.overrides = {1.5, 6.0, 2.0, 20.0, 7.0};
    full.surface.cascade = cascade;
    full.surface.max_device_bytes = std::int64_t{2} << 30;
    full.surface.epoch = Epoch{1299999990000000000};
    full.surface.current_mps = std::array<double, 2>{0.5, -0.25};
    full.clutter->frequency_hz = 9.6e9;
    full.clutter->components = {true, false, true, true, false};
    full.clutter->breaker_pool_capacity = 50;
    full.clutter->sea_time_step_s = 0.01;
    const std::string full_text =
        head +
        "sea:\n  surface:\n    epoch_gps_ns: 1299999990000000000\n    seed: 7\n    sea_state: 3\n"
        "    direction_deg: 270.0\n    current_mps: [0.5, -0.25]\n    choppiness: 1.0\n"
        "    mean_level_m: 0.0\n"
        "    overrides: {hs_m: 1.5, tp_s: 6.0, gamma: 2.0, spreading_s_max: 20.0, "
        "wind_speed_mps: 7.0}\n"
        "    region: {center_m: [0.0, 2800.830152838839], extent_m: [160.0, 160.0], spacing_m: "
        "0.5}\n"
        "    cascade: [{size_m: 2048.0, n: 1024}, {size_m: 60.0, n: 256}]\n"
        "    second_order: {enabled: true, rank: 8}\n    max_device_bytes: 2147483648\n"
        "  clutter:\n    seed: 3\n    region:\n      origin_m: [-16.0, 2784.830152838839]\n"
        "      extent_m: [32.0, 32.0]\n    patch_spacing_m: 1.0\n    frequency_hz: 9600000000.0\n"
        "    components: {bragg: true, specular: false, breaking: true, modulation: true, speckle: "
        "false}\n    breaker_pool_capacity: 50\n    sea_time_step_s: 0.01\n";
    // The time domain: the frequency keys replaced by fast-time sampling, the image a
    // placeholder.
    const auto time_domain = [&](std::string text) {
      text = substituted(text, "domain: fd", "domain: td");
      const std::size_t list = text.find("  transmission_ids:");
      text.erase(list, text.find("  carrier_hz:") - list);
      text = substituted(text,
                         "  frequency_step_hz: 1213346.1791552044\n",
                         "  sample_rate_hz: 200000000.0\n  sample_delay_s: 3.2e-05\n");
      const std::size_t processing = text.find("processing:");
      text.replace(processing,
                   text.find("output:") - processing,
                   "processing:\n  image: {center_m: [0.0, 0.0, 0.0], nx: 1, ny: 1, dx_m: 1.0, "
                   "dy_m: 1.0, method: exact}\n");
      return text;
    };
    // Pulse-Doppler: the SAR keys out, the PD block size by default (the sea's 16).
    const auto pulse_doppler = [&](std::string text) {
      text = substituted(time_domain(text), "mode: sar", "mode: pd");
      const std::size_t processing = text.find("processing:");
      text.erase(processing, text.find("output:") - processing);
      return substituted(text, "  pulses_per_block: 16\n", "");
    };
    struct SeaCase {
      std::string name;
      sim::Sea sea;
      std::string text;
      sim::Mode mode = sim::Mode::sar;
      bool time = false;
      std::int64_t pulses_per_block = 16;
    };
    const std::vector<SeaCase> cases{{"the example's sea", example_sea(), reference},
                                     {"every optional field absent", bare, bare_text},
                                     {"every optional field set", full, full_text},
                                     {"every optional field set, the time domain",
                                      full,
                                      time_domain(full_text),
                                      sim::Mode::sar,
                                      true},
                                     {"pulse-Doppler, the default block",
                                      example_sea(),
                                      pulse_doppler(reference),
                                      sim::Mode::pulse_doppler,
                                      true,
                                      0}};
    for (const SeaCase& c : cases) {
      sim::SimulatorConfig config = sea_config(c.sea, platforms, motions, ids);
      config.mode = c.mode;
      config.advanced.pulses_per_block = c.pulses_per_block;
      if (c.time) {
        config.domain = sim::SampleDomain::time;
        config.timing.transmission_ids = {};
        config.timing.sample_rate_hz = 2.0e8;
        config.timing.sample_delay_s = 3.2e-5;
        config.sar = {};
      }
      const ParamTree typed = typed_pipeline(config, {});
      const ParamTree expanded = expand(c.text);
      const std::string diff =
          difference(simulation_part(typed, schemas), simulation_part(expanded, schemas), "$");
      require(diff.empty(), "sea, " + c.name + ": the typed pipeline differs at " + diff);
      require(mechanisms(typed, "sea_scatter") == "[ocean]" && mechanisms(typed) == "(none)" &&
                  mechanisms(expanded, "sea_scatter") == "[ocean]",
              "sea, " + c.name + ": the sea_scatter stage binds " +
                  mechanisms(typed, "sea_scatter") + " and scatter " + mechanisms(typed));
      const ParamTree* plan = typed.find("execution")->find("memory_plan");
      require(plan && plan->find("maximum_windows") && plan->find("pulses_per_block") &&
                  plan->find("maximum_windows")->integer() == 16 &&
                  plan->find("pulses_per_block")->integer() == 16 &&
                  typed.find("models")
                          ->find("ocean")
                          ->find("params")
                          ->find("max_block_rows")
                          ->integer() == 16,
              "sea, " + c.name + ": the blocks are not the clutter's 16 rows");
      const std::array<std::int64_t, 3> ours = work_limits(typed), theirs = work_limits(expanded);
      for (std::size_t i = 0; i < 3; ++i)
        require(ours[i] >= theirs[i], "sea, " + c.name + ": a work limit is below the expansion's");
      std::printf("sea, %s: equal\n", c.name.c_str());
    }
    // A point target: [points] in scatter and [ocean] in sea_scatter, equal to the scenario with
    // that target (the platform static at the origin: a motion model would be a body of the plain
    // scene).
    {
      std::vector<sim::Platform> still(1);
      still[0].entity_id = 7;
      sim::SimulatorConfig config = sea_config(example_sea(), still, {}, ids);
      sim::PlainTarget target;
      target.id = 1;
      target.position_m = {5.0, 2800.830152838839, 0.0};
      sim::TargetUpdate update;
      update.plain = {&target, 1};
      const ParamTree typed = typed_pipeline(config, update);
      const ParamTree expanded = expand(substituted(
          substituted(reference,
                      "  position_m: [-49.77693851815711, 0.0, 4000.0]\n  velocity_m_s: [150.0, "
                      "0.0, 0.0]\n",
                      ""),
          "platform:",
          "scene:\n  targets: [{id: 1, position_m: [5.0, 2800.830152838839, 0.0], fluctuation: "
          "swerling_0, coefficient: [1.0, 0.0]}]\n  target_capacity: 1\nplatform:"));
      const std::string diff =
          difference(simulation_part(typed, schemas), simulation_part(expanded, schemas), "$");
      require(diff.empty(), "sea and a point target: the typed pipeline differs at " + diff);
      require(mechanisms(typed) == "[points]" && mechanisms(typed, "sea_scatter") == "[ocean]",
              "sea and a point target: the scatter stages bind " + mechanisms(typed) + " and " +
                  mechanisms(typed, "sea_scatter"));
    }
    // Negative control: another clutter seed is seen.
    {
      sim::Sea other = example_sea();
      other.clutter->seed = 4;
      const std::string diff = difference(
          simulation_part(typed_pipeline(sea_config(other, platforms, motions, ids), {}), schemas),
          simulation_part(expand(reference), schemas),
          "$");
      require(diff.find("ocean") != std::string::npos, "another clutter seed is not seen: " + diff);
    }
    // A later dwell's sea: its time origin is the motion origin only when that differs from the
    // dwell's epoch; an authored epoch is always written.
    {
      const std::int64_t first = 1300000000000000000, later = first + 674000000;
      const auto sea_params = [&](const sim::Sea& sea, std::optional<Epoch> origin) {
        const ParamTree pipeline =
            typed_dwell_pipeline(sea_config(sea, platforms, motions, ids),
                                 {},
                                 {Epoch{later}, 282195191, 7000000694, origin},
                                 1000000);
        return *pipeline.find("models")->find("sea")->find("params");
      };
      const ParamTree pinned = sea_params(example_sea(), Epoch{first});
      require(pinned.find("epoch_gps_ns")->integer() == first,
              "a later dwell's sea is not pinned to the motion origin");
      require(sea_params(example_sea(), Epoch{later}).find("epoch_gps_ns")->integer() == later &&
                  sea_params(example_sea(), std::nullopt).find("epoch_gps_ns")->integer() == later,
              "a dwell at the motion origin does not take its own epoch");
      require(sea_params(full, Epoch{first}).find("epoch_gps_ns")->integer() == 1299999990000000000,
              "an authored sea epoch is not kept");
    }
    // A refusal of the composer's schema validation at a model's params is named at the typed
    // part plus the rest of the path when the model's message names no field (the typed names
    // are the model's keys): a component switch that is not a boolean, and the terrain's
    // clutter region the same way.
    {
      const auto schema_refusal = [&](const sim::SimulatorConfig& config,
                                      const std::string& model,
                                      const std::vector<std::string>& keys,
                                      const ParamTree& value) {
        ParamTree pipeline = typed_pipeline(config, {});
        ParamTree models = *pipeline.find("models");
        ParamTree entry = *models.find(model);
        ParamTree params = *entry.find("params");
        // params[keys...] = value
        std::vector<ParamTree> chain{params};
        for (std::size_t i = 0; i + 1 < keys.size(); ++i) {
          const ParamTree* inner = chain.back().find(keys[i]);
          chain.push_back(inner ? *inner : ParamTree::object());
        }
        chain.back().set(keys.back(), value);
        for (std::size_t i = keys.size() - 1; i > 0; --i) chain[i - 1].set(keys[i - 1], chain[i]);
        entry.set("params", chain.front());
        models.set(model, entry);
        pipeline.set("models", models);
        ComposerOptions options;
        options.builtins = builtins;
        Session session(options);
        config::Error error{};
        const Status status = session.configure(pipeline.view(), error);
        require(!is_ok(status), model + ": the composer accepted the bad value");
        detail::ConfigData data;
        config::Error own{};
        require(is_ok(detail::own_config(config, data, own)), "own_config");
        const std::optional<std::string> typed =
            detail::typed_pipeline_path(error.path, data, error.message);
        std::printf("composer refusal %s: %s -> %s\n",
                    error.path,
                    error.message,
                    typed ? typed->c_str() : "(none)");
        return typed.value_or("");
      };
      sim::SimulatorConfig config = sea_config(example_sea(), platforms, motions, ids);
      const std::string sea_path =
          schema_refusal(config, "ocean", {"components", "bragg"}, ParamTree("yes"));
      require(sea_path == "sea.clutter.components.bragg",
              "a schema refusal of the sea clutter is named at " + sea_path);
      // A path below a model's slots names the typed part alone; the sea's epoch_gps_ns is the
      // typed epoch.
      {
        detail::ConfigData data;
        config::Error own{};
        require(is_ok(detail::own_config(config, data, own)), "own_config");
        const std::pair<const char*, const char*> paths[] = {
            {"$.models.ocean.models.sea", "sea.clutter"},
            {"$.models.ocean.params.seed", "sea.clutter.seed"},
            {"$.models.sea.params.epoch_gps_ns", "sea.surface.epoch"},
            {"$.models.sea.models", "sea.surface"}};
        for (const auto& [pipeline_path, typed_path] : paths) {
          const std::optional<std::string> named =
              detail::typed_pipeline_path(pipeline_path, data, "");
          require(named && *named == typed_path,
                  std::string(pipeline_path) + " is named " + named.value_or("(none)"));
        }
      }
      config.sea.reset();
      config.terrain = rural_terrain();
      const std::string terrain_path =
          schema_refusal(config, "terrain_clutter", {"components", "ground"}, ParamTree("yes"));
      require(terrain_path == "terrain.clutter.components.ground",
              "a schema refusal of the terrain clutter is named at " + terrain_path);
    }
    std::printf("%zu sea configurations equal their scenario expansion\n", cases.size());
  }

  // ------------------------------------------------------------------------------------------
  // mapping.wake_trees

  // The wakes over the 32 m sea case: a wake without vessels (every build); with the complex
  // scene, the references wake_box_32m.yaml and wake_kelvin_32m.yaml, every optional field set
  // with two vessels, and a mesh scene tracing the sea with its wakes. Each equals the expansion
  // of the same scenario. A later dwell's wake is the first dwell's (nothing is pinned). The
  // typed parts of the wake model's params.
  void wake_trees() {
    Schemas schemas;
    const auto file = [](const char* name) {
      return substituted(read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/" + name),
                         "    overrides: {}\n",
                         "");
    };
    const std::string sea_text = file("sea_x_ss3_32m.yaml");
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < 64; ++k) ids.push_back(7000000001 + 11 * k);
    sim::MotionModel line;
    line.position_m = {-49.77693851815711, 0.0, 4000.0};
    line.velocity_m_s = {150.0, 0.0, 0.0};
    // The typed configuration names motion i `m<i>` and mesh i `m<i>`: the scenario texts' names
    // as the typed part writes them.
    const auto typed_names = [](std::string text) {
      for (const auto& [from, to] : {std::pair<std::string, std::string>{"boat_track", "m0"},
                                     {"boat", "m0"},
                                     {"tug", "m1"},
                                     {"tower", "m1"}})
        for (std::size_t at = text.find(from); at != std::string::npos;
             at = text.find(from, at + to.size()))
          text.replace(at, from.size(), to);
      return text;
    };
    const auto compare_tree = [&](const std::string& name,
                                  const sim::SimulatorConfig& config,
                                  const std::string& text) {
      const ParamTree typed = typed_pipeline(config, {});
      const ParamTree expanded = expand(typed_names(text));
      const std::string diff =
          difference(simulation_part(typed, schemas), simulation_part(expanded, schemas), "$");
      require(diff.empty(), "wakes, " + name + ": the typed pipeline differs at " + diff);
      require(typed.find("models")->find("wake") != nullptr &&
                  std::string(
                      typed.find("models")->find("ocean")->find("models")->find("sea")->string()) ==
                      "wake",
              "wakes, " + name + ": the clutter's sea is not the wake");
      std::printf("wakes, %s: equal\n", name.c_str());
      return typed;
    };

    // Without vessels.
    {
      const std::vector<sim::MotionModel> motions{line};
      std::vector<sim::Platform> platforms(1);
      platforms[0].entity_id = 7;
      platforms[0].motion = 0;
      sim::SimulatorConfig config = sea_config(example_sea(), platforms, motions, ids);
      config.wakes = sim::Wakes{};
      compare_tree("no vessels", config, sea_text + "wakes:\n  vessels: []\n");
    }
    if (!detail::complex_scene_available()) {
      std::printf("the complex scene is not built in: the vessel cases are not run\n");
      return;
    }

    // The references: the box on a constant-velocity track (motion 0), the radar on motion 1.
    sim::MotionModel track;
    track.kind = sim::MotionKind::track;
    track.track = sim::TrackKind::constant_velocity;
    track.position_m = {48.0, 2800.830152838839, 0.0};
    track.speed_m_s = 7.0;
    const std::vector<sim::MotionModel> motions{track, line};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 1;
    const auto box = [](std::int64_t id) {
      sim::Mesh hull;
      hull.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                 .size_x_m = 60.0,
                                                 .size_y_m = 10.0,
                                                 .size_z_m = 8.0};
      hull.mesh.id = id;
      hull.kinematics = 0;
      return hull;
    };
    const std::vector<sim::Mesh> meshes{box(1)};
    const std::vector<sim::WakeVessel> vessels{
        sim::WakeVessel{.mesh = 0, .bubble_source_m = 4.543}};
    sim::Wakes wakes;
    wakes.components.kelvin = false;
    wakes.max_age_s = 120.0;
    wakes.vessels = vessels;
    sim::SimulatorConfig config = sea_config(example_sea(), platforms, motions, ids);
    config.meshes = meshes;
    config.wakes = wakes;
    const ParamTree first = compare_tree("wake_box_32m.yaml", config, file("wake_box_32m.yaml"));
    sim::Wakes kelvin = wakes;
    kelvin.components.kelvin = true;
    kelvin.kelvin_k_max_rad_m = 0.39269908169872414;
    kelvin.kelvin_history_s = 30.0;
    config.wakes = kelvin;
    compare_tree("wake_kelvin_32m.yaml", config, file("wake_kelvin_32m.yaml"));

    // Every optional field set, two vessels (the second without an id of its own).
    {
      const std::vector<sim::Mesh> two{box(1), box(0)};
      const std::vector<sim::WakeVessel> both{sim::WakeVessel{.mesh = 0,
                                                              .initial_width_m = 5.0,
                                                              .diffusivity_m2_s = 0.5,
                                                              .entrainment_m_s = 0.01,
                                                              .film_source_mol_m = 1.0e-6,
                                                              .film_yield_mol_m2 = 1.0e-7,
                                                              .film_lifetime_s = 600.0,
                                                              .bubble_source_m = 4.0,
                                                              .bubble_lifetime_s = 100.0,
                                                              .foam_coverage = 0.5,
                                                              .foam_width_m = 3.0,
                                                              .foam_lifetime_s = 4.0,
                                                              .kelvin_amplitude_scale = 0.5},
                                              sim::WakeVessel{.mesh = 1}};
      sim::Wakes full;
      full.components = {true, false, true, false};
      full.max_age_s = 60.0;
      full.fade_threshold_db = 0.5;
      full.evaluation = sim::WakeEvaluation::frozen;
      full.frozen_epoch = Epoch{1300000000300000000};
      full.kelvin_k_max_rad_m = 0.5;
      full.kelvin_history_s = 20.0;
      full.kelvin_refinement.x = 1;
      full.kelvin_refinement.t = 2;
      full.vessels = both;
      sim::SimulatorConfig c = config;
      c.meshes = two;
      c.wakes = full;
      std::string text = file("wake_box_32m.yaml");
      text = substituted(text,
                         "    kinematics: boat_track\n",
                         "    kinematics: boat_track\n  tug:\n    mesh: {procedural: {shape: box, "
                         "size_x_m: 60.0, size_y_m: 10.0, size_z_m: 8.0}}\n    kinematics: "
                         "boat_track\n");
      const std::size_t at = text.find("wakes:\n");
      text =
          text.substr(0, at) +
          "wakes:\n  components: {kelvin: true, film: false, bubbles: true, foam: false}\n"
          "  max_age_s: 60.0\n  fade_threshold_db: 0.5\n  evaluation: frozen\n"
          "  frozen_epoch_gps_ns: 1300000000300000000\n  kelvin_k_max_rad_m: 0.5\n"
          "  kelvin_history_s: 20.0\n  kelvin_refinement: {x: 1, t: 2}\n  vessels:\n"
          "    - {mesh: boat, initial_width_m: 5.0, diffusivity_m2_s: 0.5, entrainment_m_s: 0.01, "
          "film_source_mol_m: 1.0e-06, film_yield_mol_m2: 1.0e-07, film_lifetime_s: 600.0, "
          "bubble_source_m: 4.0, bubble_lifetime_s: 100.0, foam_coverage: 0.5, foam_width_m: "
          "3.0, foam_lifetime_s: 4.0, kelvin_amplitude_scale: 0.5}\n"
          "    - {mesh: tug}\n";
      const ParamTree typed = compare_tree("every optional field set", c, text);
      const ParamTree* entries =
          typed.find("models")->find("wake")->find("params")->find("vessels");
      require(entries->items()[1].find("mesh_id")->integer() == 0,
              "a vessel mesh without an id does not take id 0");
    }

    // A mesh scene tracing the sea traces its wakes.
    {
      std::vector<sim::Mesh> traced{box(1), box(2)};
      traced[1].scattering.method = sim::MeshMethod::scene;
      sim::MeshScene scene;
      scene.surface = sim::MeshSurface::sea;
      scene.scattering.max_tile_m = 1.0;
      scene.surface_patch.foam_void_fraction = 0.5;
      sim::SimulatorConfig c = config;
      c.meshes = traced;
      c.mesh_scene = scene;
      c.wakes = wakes;
      std::string text = file("wake_box_32m.yaml");
      text = substituted(text,
                         "    kinematics: boat_track\n",
                         "    kinematics: boat_track\n  tower:\n    mesh: {id: 2, procedural: "
                         "{shape: box, size_x_m: 60.0, size_y_m: 10.0, size_z_m: 8.0}}\n"
                         "    kinematics: boat_track\n    scattering: {method: scene}\nmesh_scene: "
                         "{surface: sea, max_tile_m: 1.0, surface_patch: "
                         "{foam_void_fraction: 0.5}}\n");
      const ParamTree typed = compare_tree("a mesh scene over the sea", c, text);
      require(std::string(typed.find("models")
                              ->find("mesh_scene")
                              ->find("models")
                              ->find("surface")
                              ->string()) == "wake",
              "a mesh scene over the sea does not trace the wake");
    }

    // A later dwell's wake is the first dwell's: nothing of it is pinned.
    {
      config.wakes = wakes;
      const std::int64_t epoch = 1300000000000000000, later = epoch + 674000000;
      const ParamTree pipeline =
          typed_dwell_pipeline(config,
                               {},
                               {Epoch{later}, 282195191, 7000000694, Epoch{epoch}},
                               1000000);
      const std::string diff = difference(*pipeline.find("models")->find("wake"),
                                          *first.find("models")->find("wake"),
                                          "$.models.wake");
      require(diff.empty(), "a later dwell's wake differs at " + diff);
    }

    // The typed parts of the wake model's params.
    {
      detail::ConfigData data;
      config::Error own{};
      require(is_ok(detail::own_config(config, data, own)), "own_config");
      const std::tuple<const char*, const char*, const char*> paths[] = {
          {"$.models.wake.params.max_age_s", "", "wakes.max_age_s"},
          {"$.models.wake.params.components.kelvin", "", "wakes.components.kelvin"},
          {"$.models.wake.params.vessels[0].initial_width_m",
           "",
           "wakes.vessels[0].initial_width_m"},
          {"$.models.wake.params.vessels[0].mesh_id", "", "wakes.vessels[0].mesh"},
          {"$.models.wake.params.frozen_epoch_gps_ns", "", "wakes.frozen_epoch"},
          {"$.models.wake.models.sea", "", "wakes"},
          {"$.models.wake",
           "curf.wake.vessels kelvin_history_s must be finite and > 0",
           "wakes.kelvin_history_s"},
          {"$.models.wake.params",
           "curf.wake.vessels vessels initial_width_m must be > 0",
           "wakes"}};
      for (const auto& [pipeline_path, message, typed_path] : paths) {
        const std::optional<std::string> named =
            detail::typed_pipeline_path(pipeline_path, data, message);
        require(named && *named == typed_path,
                std::string(pipeline_path) + " is named " + named.value_or("(none)"));
      }
    }
    std::printf("the wakes equal their scenario expansions\n");
  }

  // ------------------------------------------------------------------------------------------
  // mapping.mesh_trees

  constexpr double kHalfTurn = 0.7071067811865476;

  sim::Mesh tree_plate() {
    sim::Mesh mesh;
    mesh.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                               .width_m = 2.0,
                                               .height_m = 2.0,
                                               .subdivisions = 2};
    mesh.mesh.id = 1;
    mesh.position_m = {0.0, 1000.0, 0.0};
    mesh.attitude = {kHalfTurn, kHalfTurn, 0.0, 0.0};
    mesh.scattering.method = sim::MeshMethod::po;
    mesh.scattering.max_tile_m = 0.5;
    return mesh;
  }

  sim::Mesh tree_trihedral() {
    sim::Mesh mesh;
    mesh.mesh.procedural =
        sim::ProceduralMesh{.shape = sim::MeshShape::trihedral, .edge_m = 1.0, .subdivisions = 1};
    mesh.position_m = {3.0, 1000.0, 0.0};
    mesh.scattering.method = sim::MeshMethod::sbr;
    mesh.scattering.max_tile_m = 0.5;
    mesh.scattering.max_paths_per_row = 1024;
    mesh.scattering.discovery.grid.launch_nodes = 4096;
    return mesh;
  }

  const std::string kTreePlate =
      "  m0:\n    mesh: {procedural: {shape: plate, width_m: 2.0, height_m: 2.0, subdivisions: 2}, "
      "id: 1}\n    position_m: [0.0, 1000.0, 0.0]\n    attitude: [0.7071067811865476, "
      "0.7071067811865476, 0.0, 0.0]\n    scattering: {method: po, max_tile_m: 0.5}\n";
  const std::string kTreeTrihedral =
      "  m1:\n    mesh: {procedural: {shape: trihedral, edge_m: 1.0, subdivisions: 1}}\n"
      "    position_m: [3.0, 1000.0, 0.0]\n    scattering: {method: sbr, max_tile_m: 0.5, "
      "max_paths_per_row: 1024, discovery: {grid: {launch_nodes: 4096}}}\n";

  // The spotlight collection of the complex-scene examples in the time domain from a platform
  // at rest at the origin (entity 7), with `sections` added.
  std::string spot_scenario(const std::string& sections) {
    return "curf: {scenario: 1}\nmode: sar\nepoch_gps_ns: 1300000000000000000\nplatform: "
           "{entity_id: 7}\nradar:\n  collection_id: 3\n  carrier_hz: 1.0e10\n  pulses: 8\n"
           "  prf_hz: 3000.0\n  samples: 256\n  sample_rate_hz: 1.0e8\n  sample_delay_s: 6.0e-6\n"
           "  waveform: {family: lfm, duration: 8.0e-7, bandwidth: 2.0e7}\n" +
           sections +
           "processing: {image: {center_m: [0.0, 0.0, 0.0], nx: 1, ny: 1, dx_m: 1.0, dy_m: 1.0, "
           "method: exact}}\noutput: {dir: /}\nexecution: {pulses_per_block: 2}\n";
  }

  sim::SimulatorConfig spot_config(std::span<const sim::Platform> platforms) {
    sim::SimulatorConfig value;
    value.mode = sim::Mode::sar;
    value.timing.prf_hz = 3000.0;
    value.timing.pulses = 8;
    value.timing.samples = 256;
    value.timing.sample_rate_hz = 1.0e8;
    value.timing.sample_delay_s = 6.0e-6;
    value.timing.collection_id = 3;
    value.waveform.carrier_hz = 1.0e10;
    value.waveform.family = sim::WaveformFamily::lfm;
    value.waveform.duration_s = 8.0e-7;
    value.waveform.bandwidth_hz = 2.0e7;
    value.platforms = platforms;
    value.advanced.pulses_per_block = 2;
    value.epoch = Epoch{1300000000000000000};
    return value;
  }

  std::string stage_mechanisms(const ParamTree& pipeline, const char* stage) {
    const ParamTree* found = pipeline.find("stages")->find(stage);
    if (!found) return "(none)";
    std::string text;
    for (const ParamTree& name : found->find("models")->find("mechanism")->items())
      text += (text.empty() ? "" : ", ") + std::string(name.string());
    return "[" + text + "]";
  }

  void mesh_trees() {
    // Registered only in a build with the complex scene.
    require(detail::complex_scene_available(), "this build has no complex scene");
    Schemas schemas;
    const auto equal = [&](const std::string& name,
                           const ParamTree& typed,
                           const std::string& text,
                           const std::string& scatter,
                           const std::string& mesh_scatter,
                           const std::string& sea_scatter = "(none)") {
      const ParamTree expanded = expand(text);
      const ParamTree simulated = simulation_part(expanded, schemas);
      const std::string diff = difference(simulation_part(typed, schemas), simulated, "$");
      require(diff.empty(), "meshes, " + name + ": the typed pipeline differs at " + diff);
      require(stage_mechanisms(typed, "scatter") == scatter &&
                  stage_mechanisms(simulated, "scatter") == scatter &&
                  stage_mechanisms(typed, "sea_scatter") == sea_scatter &&
                  stage_mechanisms(simulated, "sea_scatter") == sea_scatter &&
                  stage_mechanisms(typed, "mesh_scatter") == mesh_scatter &&
                  stage_mechanisms(simulated, "mesh_scatter") == mesh_scatter,
              "meshes, " + name + ": the stages bind " + stage_mechanisms(typed, "scatter") + ", " +
                  stage_mechanisms(typed, "sea_scatter") + " and " +
                  stage_mechanisms(typed, "mesh_scatter"));
      const std::array<std::int64_t, 3> ours = work_limits(typed), theirs = work_limits(expanded);
      for (std::size_t i = 0; i < 3; ++i)
        require(ours[i] >= theirs[i],
                "meshes, " + name + ": a work limit is below the expansion's");
      std::printf("meshes, %s: equal\n", name.c_str());
    };
    // The repository root as the Simulator writes the paths: absolute and normalized.
    const std::string root = std::filesystem::path(std::string(CURF_SIMULATOR_TEST_DIR) + "/../../")
                                 .lexically_normal()
                                 .string();
    const std::string assets =
        root + "examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/";

    // The diffuse yard of mesh_yard_16.yaml, its paths absolute.
    {
      std::string text = read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/mesh_yard_16.yaml");
      text = substituted(text, "  yard:\n", "  m0:\n");
      // The typed configuration's platform model is motion model m0, which the Simulator writes
      // in `kinematics` (the mesh motion's entity ID follows it).
      text = substituted(text, "meshes:\n", "kinematics:\n  m0: {type: linear}\nmeshes:\n");
      for (int i = 0; i < 3; ++i)
        text = substituted(text,
                           " examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/",
                           " " + assets);
      std::vector<std::int64_t> ids;
      for (std::int64_t k = 0; k < 16; ++k) ids.push_back(7000000001 + 11 * k);
      sim::MotionModel line;
      line.position_m = {-4.215831440624999, 0.0, 1720.7293090531382};
      line.velocity_m_s = {562.1108587499999, 0.0, 0.0};
      const std::vector<sim::MotionModel> motions{line};
      std::vector<sim::Platform> platforms(1);
      platforms[0].entity_id = 7;
      platforms[0].motion = 0;
      const std::string obj = assets + "diffuse-yard.obj", materials = assets + "materials.json",
                        map = assets + "material_map.json";
      sim::Mesh yard;
      yard.mesh.obj = obj;
      yard.mesh.id = 1;
      yard.mesh.materials = materials;
      yard.mesh.material_map = map;
      yard.position_m = {0.0, 2457.4561328669756, 0.0};
      yard.scattering.method = sim::MeshMethod::sbr;
      yard.scattering.max_tile_m = 3.01;
      yard.scattering.shadowing = true;
      yard.scattering.max_bounces = 2;
      yard.scattering.max_paths_per_row = 65536;
      yard.scattering.diffuse = {true, 16.0, 1};
      const std::vector<sim::Mesh> meshes{yard};
      sim::SimulatorConfig config;
      config.mode = sim::Mode::sar;
      config.domain = sim::SampleDomain::frequency;
      config.timing.prf_hz = 1000.0;
      config.timing.pulses = 16;
      config.timing.samples = 65;
      config.timing.transmission_ids = ids;
      config.timing.first_window = 1000000;
      config.timing.collection_id = 282195190;
      config.waveform.carrier_hz = 1.0e10;
      config.waveform.family = sim::WaveformFamily::lfm;
      config.waveform.duration_s = 2.0e-6;
      config.waveform.bandwidth_hz = 6.0e8;
      config.platforms = platforms;
      config.motions = motions;
      config.advanced.pulses_per_block = 8;
      config.epoch = Epoch{1300000000000000000};
      config.sar.scene_reference_m = {0.0, 2457.4561328669756, 0.0};
      config.sar.delay_support_s = {-3.0e-7, 3.0e-7};
      config.sar.frequency_step_hz = 1.25e6;
      config.meshes = meshes;
      equal("the diffuse yard (mesh_yard_16.yaml)",
            typed_pipeline(config, {}),
            text,
            "[mesh_m0_sbr]",
            "(none)");
      const ParamTree typed = typed_pipeline(config, {});
      const ParamTree* source = typed.find("models")->find("mesh_m0")->find("params")->find("mesh");
      require(source->find("material_frequency_hz") &&
                  source->find("material_frequency_hz")->real() == 1.0e10,
              "the yard's materials are not evaluated at the carrier");

      // A later dwell's mesh motion: referenced to the motion origin only when that differs
      // from the dwell's epoch.
      const std::int64_t first = 1300000000000000000, later = first + 16000000;
      const auto reference = [&](std::optional<Epoch> origin) {
        return typed_dwell_pipeline(config,
                                    {},
                                    {Epoch{later}, 282195191, 7000000166, origin},
                                    1000000)
            .find("models")
            ->find("mesh_m0_motion")
            ->find("params")
            ->find("reference_epoch_gps_ns")
            ->integer();
      };
      require(reference(Epoch{first}) == first && reference(Epoch{later}) == later &&
                  reference(std::nullopt) == later,
              "a later dwell's mesh motion is not referenced to the motion origin");
    }

    // Point targets in scatter, a PO plate and an SBR trihedral in mesh_scatter.
    std::vector<sim::Platform> still(1);
    still[0].entity_id = 7;
    {
      const std::vector<sim::Mesh> meshes{tree_plate(), tree_trihedral()};
      sim::SimulatorConfig config = spot_config(still);
      config.meshes = meshes;
      config.scene.rcs_seed = 7;
      config.scene.max_targets = 1;
      sim::PlainTarget target;
      target.id = 11;
      target.position_m = {-18.0, 950.0, 0.0};
      const std::vector<sim::PlainTarget> plain{target};
      sim::TargetUpdate update;
      update.plain = plain;
      const ParamTree typed = typed_pipeline(config, update);
      equal("point targets and two meshes",
            typed,
            spot_scenario(
                "scene:\n  rcs_seed: 7\n  target_capacity: 1\n  targets:\n    - {id: 11, "
                "position_m: [-18.0, "
                "950.0, 0.0], coefficient: [1.0, 0.0], fluctuation: swerling_0}\nmeshes:\n" +
                kTreePlate + kTreeTrihedral),
            "[points]",
            "[mesh_m0_po, mesh_m1_sbr]");
      std::string flows;
      for (const ParamTree& flow : typed.find("flows")->items())
        flows += std::string(flow.items()[0].string()) + "->" +
                 std::string(flow.items()[1].string()) + " ";
      require(flows.find("schedule.pulse->mesh_scatter.pulse") != std::string::npos &&
                  flows.find("mesh_scatter.carrier->synthesize.carrier_1") != std::string::npos,
              "mesh_scatter is not wired to synthesize.carrier_1: " + flows);
    }

    // One mesh_scene of two meshes, one riding a track model with a body transform.
    {
      sim::MotionModel track;
      track.kind = sim::MotionKind::track;
      track.track = sim::TrackKind::constant_velocity;
      track.position_m = {0.0, 1000.0, 0.0};
      track.heading_rad = 0.5;
      track.speed_m_s = 4.0;
      const std::vector<sim::MotionModel> motions{track};
      sim::Mesh plate = tree_plate(), corner = tree_trihedral();
      plate.position_m = {0.0, 0.0, 0.0};
      plate.attitude = {1.0, 0.0, 0.0, 0.0};
      plate.kinematics = 0;
      plate.body = sim::MeshBody{{0.5, 0.0, 0.0}, {kHalfTurn, kHalfTurn, 0.0, 0.0}};
      plate.scattering = {};
      plate.scattering.method = sim::MeshMethod::scene;
      corner.scattering = {};
      corner.scattering.method = sim::MeshMethod::scene;
      const std::vector<sim::Mesh> meshes{plate, corner};
      sim::SimulatorConfig config = spot_config(still);
      config.motions = motions;
      config.meshes = meshes;
      sim::MeshScene scene;
      scene.scattering.max_tile_m = 0.5;
      scene.scattering.max_bounces = 4;
      scene.scattering.max_paths_per_row = 2048;
      scene.anchor_max_s = 0.001;
      config.mesh_scene = scene;
      equal(
          "one mesh_scene over two meshes",
          typed_pipeline(config, {}),
          spot_scenario("kinematics:\n  m0: {type: track, kind: constant_velocity, position_m: "
                        "[0.0, 1000.0, 0.0], heading_rad: 0.5, speed_m_s: 4.0}\nmeshes:\n"
                        "  m0:\n    mesh: {procedural: {shape: plate, width_m: 2.0, height_m: 2.0, "
                        "subdivisions: 2}, id: 1}\n    body: {rotation_center_m: [0.5, 0.0, 0.0], "
                        "attitude: [0.7071067811865476, 0.7071067811865476, 0.0, 0.0]}\n"
                        "    kinematics: m0\n    scattering: {method: scene}\n"
                        "  m1:\n    mesh: {procedural: {shape: trihedral, edge_m: 1.0, "
                        "subdivisions: 1}}\n    position_m: [3.0, 1000.0, 0.0]\n    scattering: "
                        "{method: scene}\nmesh_scene: {max_tile_m: 0.5, "
                        "max_bounces: 4, max_paths_per_row: 2048, anchor_max_s: 0.001}\n"),
          "[mesh_scene]",
          "(none)");
    }

    // Terrain: two objects, a PO mesh on each, one shading the clutter; the second object does
    // not shadow.
    {
      const std::string rural =
          read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/terrain_rural_64m.yaml");
      std::vector<std::int64_t> ids;
      for (std::int64_t k = 0; k < 80; ++k) ids.push_back(7000000001 + 11 * k);
      sim::MotionModel line;
      line.position_m = {-73.95270748953547, -5999.999999999999, 6000.0};
      line.velocity_m_s = {120.0, 0.0, 0.0};
      const std::vector<sim::MotionModel> motions{line};
      std::vector<sim::Platform> platforms(1);
      platforms[0].entity_id = 7;
      platforms[0].motion = 0;
      sim::Terrain terrain = rural_terrain();
      const std::vector<sim::TerrainObject> objects{
          {{0.0, 8.0}, 30.0, sim::ObjectMode::upright, {16.0, 10.0}, 8.0, std::nullopt, true},
          {{-20.0, -18.0}, std::nullopt, sim::ObjectMode::conform, {6.0, 4.0}, 3.0, -0.5, false}};
      terrain.objects = objects;
      const std::string building = root + "tests/terrain/meshes/building.obj";
      const std::string car = root + "tests/terrain/meshes/car.obj";
      sim::Mesh on_shed, on_stack;
      on_shed.mesh.obj = building;
      on_shed.placement = 0;
      on_shed.terrain_shadow = true;
      on_shed.scattering.method = sim::MeshMethod::po;
      on_shed.scattering.max_tile_m = 1.0;
      on_stack.mesh.obj = car;
      on_stack.placement = 1;
      on_stack.scattering.method = sim::MeshMethod::po;
      on_stack.scattering.max_tile_m = 0.5;
      const std::vector<sim::Mesh> meshes{on_shed, on_stack};
      sim::SimulatorConfig config = rural_config(terrain, platforms, motions, ids);
      config.meshes = meshes;
      const ParamTree typed = typed_pipeline(config, {});
      equal("terrain objects with meshes",
            typed,
            rural +
                "  objects:\n    o0: {position_m: [0.0, 8.0], heading_deg: 30.0, mode: upright, "
                "footprint_m: [16.0, 10.0], height_m: 8.0}\n    o1: {position_m: [-20.0, -18.0], "
                "mode: conform, footprint_m: [6.0, 4.0], height_m: 3.0, base_offset_m: -0.5, "
                "shadow: false}\nkinematics:\n  m0: {type: linear}\nmeshes:\n  m0:\n    mesh: "
                "{obj: " +
                building +
                "}\n    placement: o0\n    terrain_shadow: true\n    scattering: {method: po, "
                "max_tile_m: 1.0}\n  m1:\n    mesh: {obj: " +
                car + "}\n    placement: o1\n    scattering: {method: po, max_tile_m: 0.5}\n",
            "[terrain_clutter]",
            "[mesh_m0_po, mesh_m1_po]");
      const ParamTree* slots = typed.find("models")->find("terrain_clutter")->find("models");
      require(slots->find("objects") && slots->find("objects")->size() == 1 &&
                  slots->find("meshes") && slots->find("meshes")->size() == 1,
              "the terrain clutter does not bind one object and one mesh");
    }

    // A sea hull that does not scatter.
    {
      const std::string reference =
          substituted(read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/sea_x_ss3_32m.yaml"),
                      "    overrides: {}\n",
                      "");
      std::vector<std::int64_t> ids;
      for (std::int64_t k = 0; k < 64; ++k) ids.push_back(7000000001 + 11 * k);
      sim::MotionModel line;
      line.position_m = {-49.77693851815711, 0.0, 4000.0};
      line.velocity_m_s = {150.0, 0.0, 0.0};
      const std::vector<sim::MotionModel> motions{line};
      std::vector<sim::Platform> platforms(1);
      platforms[0].entity_id = 7;
      platforms[0].motion = 0;
      sim::Sea sea = example_sea();
      const std::vector<std::size_t> hulls{0};
      sea.hulls = hulls;
      sim::Mesh hull;
      hull.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                 .size_x_m = 12.0,
                                                 .size_y_m = 4.0,
                                                 .size_z_m = 3.0};
      hull.position_m = {0.0, 2800.830152838839, 0.5};
      const std::vector<sim::Mesh> meshes{hull};
      sim::SimulatorConfig config = sea_config(sea, platforms, motions, ids);
      config.meshes = meshes;
      const ParamTree typed = typed_pipeline(config, {});
      equal("a sea hull",
            typed,
            reference +
                "  hulls: [m0]\nkinematics:\n  m0: {type: linear}\nmeshes:\n  m0:\n    mesh: "
                "{procedural: {shape: box, "
                "size_x_m: 12.0, size_y_m: 4.0, size_z_m: 3.0}}\n    position_m: [0.0, "
                "2800.830152838839, 0.5]\n",
            "(none)",
            "(none)",
            "[ocean]");
      require(typed.find("models")->find("ocean")->find("models")->find("hulls") != nullptr,
              "the sea clutter binds no hull");

      // The typed parts of the meshes' keys and of their models' params.
      detail::ConfigData data;
      config::Error error{};
      require(is_ok(detail::own_config(config, data, error)), "own_config");
      const std::pair<const char*, const char*> scenario_paths[] = {
          {"$.meshes.m0.scattering.method", "meshes[0].scattering.method"},
          {"$.meshes.m0.mesh.procedural", "meshes[0].mesh.procedural"},
          {"$.meshes.m0", "meshes[0]"},
          {"$.sea.hulls[0]", "sea.hulls[0]"},
          {"$.mesh_scene.max_tile_m", "mesh_scene.scattering.max_tile_m"},
          {"$.mesh_scene.surface_patch.spacing_m", "mesh_scene.surface_patch.spacing_m"}};
      for (const auto& [scenario_path, typed_path] : scenario_paths)
        require(detail::mesh_scenario_path(scenario_path, data) == typed_path,
                std::string(scenario_path) + " is named " +
                    detail::mesh_scenario_path(scenario_path, data));
      const std::pair<const char*, const char*> model_paths[] = {
          {"$.models.mesh_m0.params.mesh.procedural.size_x_m",
           "meshes[0].mesh.procedural.size_x_m"},
          {"$.models.mesh_m0_sbr.params.max_paths_per_row",
           "meshes[0].scattering.max_paths_per_row"},
          {"$.models.mesh_m0_po.params.diffuse.seed", "meshes[0].scattering.diffuse.seed"},
          {"$.models.mesh_m0_motion.params.attitude", "meshes[0]"}};
      for (const auto& [pipeline_path, typed_path] : model_paths) {
        const std::optional<std::string> named =
            detail::typed_pipeline_path(pipeline_path, data, "");
        require(named && *named == typed_path,
                std::string(pipeline_path) + " is named " + named.value_or("(none)"));
      }
    }
  }

  // ------------------------------------------------------------------------------------------
  // mapping.seakeeping_trees: ship motion (MotionKind::seakeeping) against seakeeping_pd.yaml.

  void seakeeping_trees() {
    Schemas schemas;
    // The typed configuration names motion i `m<i>`; the radar stands on a linear motion m2,
    // which the scenario text lists as one more body.
    const auto scenario_text = [](std::string text) {
      for (const auto& [from, to] :
           {std::pair<std::string, std::string>{"tug_track", "m0"}, {"tug", "m1"}})
        for (std::size_t at = text.find(from); at != std::string::npos;
             at = text.find(from, at + to.size()))
          text.replace(at, from.size(), to);
      text = substituted(text,
                         "sea:\n",
                         "  m2: {type: linear, position_m: [0.0, 0.0, 4000.0], velocity_m_s: [0.0, "
                         "0.0, 0.0], attitude: [1.0, 0.0, 0.0, 0.0]}\nsea:\n");
      text = substituted(text, "  rcs_seed: 1\n", "  rcs_seed: 1\n  target_capacity: 4\n");
      for (std::size_t at = text.find("coefficient: [1.0, 0.0]}"); at != std::string::npos;
           at = text.find("coefficient: [1.0, 0.0]}", at + 1))
        text.replace(at, 24, "coefficient: [1.0, 0.0], fluctuation: swerling_0}");
      return text;
    };
    const std::string text =
        scenario_text(read_file(std::string(CURF_SIMULATOR_TEST_DIR) + "/seakeeping_pd.yaml"));
    sim::MotionModel track;
    track.kind = sim::MotionKind::track;
    track.track = sim::TrackKind::constant_velocity;
    track.position_m = {0.0, 2000.0, 1.02};
    track.heading_rad = 3.141592653589793;
    track.speed_m_s = 4.0;
    sim::MotionModel ship;
    ship.kind = sim::MotionKind::seakeeping;
    ship.base = 0;
    ship.seakeeping.method = sim::SeakeepingMethod::wave_follower;
    ship.seakeeping.step_s = 0.05;
    sim::SeakeepingHull& hull = ship.seakeeping.hull;
    hull.length_m = 24.36;
    hull.beam_m = 12.14;
    hull.draft_m = 3.0;
    hull.center_of_gravity_m = {-2.13, 0.0, 1.02};
    hull.natural_periods_s =
        sim::HullModes{4.197411399439375, 6.317587835335493, 3.6350649020488905};
    hull.damping_ratio = {0.25, 0.08, 0.25};
    hull.waterplane.shape = sim::WaterplaneShape::rectangle;
    hull.waterplane.points = std::array<std::int32_t, 2>{64, 16};
    sim::MotionModel mast;
    mast.position_m = {0.0, 0.0, 4000.0};
    const std::vector<sim::MotionModel> motions{track, ship, mast};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 2;
    sim::SimulatorConfig config;
    config.timing.prf_hz = 100.0;
    config.timing.pulses = 64;
    config.timing.samples = 256;
    config.timing.sample_rate_hz = 67108864.0;
    config.timing.sample_delay_s = 2.9636e-05;
    config.waveform.carrier_hz = 9.65e9;
    config.waveform.peak_power_w = 1.0;
    config.waveform.family = sim::WaveformFamily::barker13;
    config.waveform.chip_duration_s = 5.960464477539063e-08;
    config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::off};
    config.platforms = platforms;
    config.motions = motions;
    config.scene.rcs_seed = 1;
    config.epoch = Epoch{1300000000000000000};
    sim::Sea sea;
    sea.surface.seed = 7;
    sea.surface.sea_state = 3;
    sea.surface.direction_deg = 270.0;
    sea.surface.region.center_m = std::array<double, 2>{0.0, 2000.0};
    sea.surface.region.extent_m = std::array<double, 2>{256.0, 256.0};
    sea.surface.region.spacing_m = 1.0;
    sea.surface.second_order.enabled = false;
    config.sea = sea;
    std::vector<sim::PlainTarget> plain;
    for (const auto& [id, at] : {std::pair<std::int64_t, std::array<double, 3>>{1, {0.0, 0.0, 0.0}},
                                 {2, {10.0, 0.0, 0.0}},
                                 {3, {0.0, 10.0, 0.0}},
                                 {4, {0.0, 0.0, 10.0}}}) {
      sim::PlainTarget target;
      target.id = id;
      target.position_m = at;
      target.body = 1;
      plain.push_back(target);
    }
    sim::TargetUpdate targets;
    targets.plain = plain;
    const auto compare_tree = [&](const std::string& name,
                                  const sim::SimulatorConfig& typed_config,
                                  const sim::TargetUpdate& update,
                                  const std::string& scenario) {
      const ParamTree typed = typed_pipeline(typed_config, update);
      const ParamTree expanded = expand(scenario);
      const std::string diff =
          difference(simulation_part(typed, schemas), simulation_part(expanded, schemas), "$");
      require(diff.empty(), "seakeeping, " + name + ": the typed pipeline differs at " + diff);
      std::size_t ships = 0;
      for (const auto& [model, value] : typed.find("models")->entries())
        if (value.find("type")->string() ==
            std::string_view("curf.simulation.platform.seakeeping")) {
          ++ships;
          const ParamTree* slots = value.find("models");
          require(slots && std::string(slots->find("sea")->string()) == "sea" &&
                      std::string(slots->find("timeline")->string()) == "timeline" &&
                      value.find("params")->find("reference_epoch_gps_ns") == nullptr,
                  "seakeeping, " + name + ": the model binds another sea or has a reference");
        }
      require(ships == 1, "seakeeping, " + name + ": not one seakeeping model");
      std::printf("seakeeping, %s: equal\n", name.c_str());
    };
    compare_tree("targets on the ship", config, targets, text);

    // A shipborne radar: the platform model is the seakeeping model, built once. Target 1, at
    // the body origin, would sit on the radar (refused by the scenario's plausibility check),
    // so it moves 10 m down.
    std::vector<sim::Platform> riding(1);
    riding[0].entity_id = 7;
    riding[0].motion = 1;
    sim::SimulatorConfig shipborne = config;
    shipborne.platforms = riding;
    std::vector<sim::PlainTarget> aboard = plain;
    aboard[0].position_m = {0.0, 0.0, -10.0};
    sim::TargetUpdate aboard_targets;
    aboard_targets.plain = aboard;
    compare_tree("a shipborne radar",
                 shipborne,
                 aboard_targets,
                 substituted(substituted(text,
                                         "platform: {entity_id: 7, position_m: [0.0, 0.0, 4000.0]}",
                                         "platform: {entity_id: 7, kinematics: m1}"),
                             "{id: 1, position_m: [0.0, 0.0, 0.0],",
                             "{id: 1, position_m: [0.0, 0.0, -10.0],"));

    // The GM pair in place of the periods, an ellipse without points, another step.
    std::vector<sim::MotionModel> written = motions;
    sim::SeakeepingHull& other = written[1].seakeeping.hull;
    other.natural_periods_s = std::nullopt;
    other.gm_t_m = 1.2;
    other.gm_l_m = 90.0;
    other.waterplane.shape = sim::WaterplaneShape::ellipse;
    other.waterplane.points = std::nullopt;
    written[1].seakeeping.step_s = 0.1;
    sim::SimulatorConfig gm = config;
    gm.motions = written;
    std::string gm_text = substituted(
        text,
        "      natural_periods_s: {heave: 4.197411399439375, roll: 6.317587835335493, pitch: "
        "3.6350649020488905}\n",
        "      gm_t_m: 1.2\n      gm_l_m: 90.0\n");
    gm_text = substituted(gm_text,
                          "      waterplane: {shape: rectangle, points: [64, 16]}\n",
                          "      waterplane: {shape: ellipse}\n");
    gm_text = substituted(gm_text, "    step_s: 0.05\n", "    step_s: 0.1\n");
    compare_tree("metacentric heights, an ellipse, another step", gm, targets, gm_text);
  }

  void force_rebuilds(Simulator& simulator) {
    require(detail::set_probe(simulator, {.force_rebuild = true}), "set_probe");
  }

  // The mounting a beam gives a pattern, as the Simulator forms it: R_z(az) R_y(-el) q_m, with
  // no factor for a zero angle or an identity mounting.
  Quat steer(const Quat& mounting, const sim::Beam& beam) {
    if (beam.azimuth_rad == 0 && beam.elevation_rad == 0) return mounting;
    const Quat az{std::cos(beam.azimuth_rad / 2), 0, 0, std::sin(beam.azimuth_rad / 2)};
    const Quat el{std::cos(beam.elevation_rad / 2), 0, -std::sin(beam.elevation_rad / 2), 0};
    const Quat turn = beam.elevation_rad == 0 ? az : beam.azimuth_rad == 0 ? el : hamilton(az, el);
    const bool unmounted =
        mounting[0] == 1 && mounting[1] == 0 && mounting[2] == 0 && mounting[3] == 0;
    return unmounted ? turn : hamilton(turn, mounting);
  }

  // update_beam applied in place (antennas that replace their mounting, IParamUpdate) for
  // analytic, polarized and table patterns, with and without a mounting: a steer before the
  // first dwell (a restage of the pipeline setup() built), a steer in azimuth and elevation
  // (which tilts every pattern) and the steer back to zero are each reported in place and
  // equal the same dwells rebuilt; the first equals a Simulator configured with the steered
  // mounting, and the second, for the analytic and polarized patterns, the YAML reference with
  // that mounting. Then the direct path, which needs scalar patterns: a steer in azimuth is in
  // place, one that tilts the patterns is refused by the pipeline built for it (not_supported),
  // and the previous pipeline, restored, runs the next dwell as a rebuilt one would.
  void steering() {
    Base base;
    Store store;
    const Quat identity{1.0, 0.0, 0.0, 0.0};
    const Quat yaw{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};
    const Quat pitch{0.9987502603949663, 0.0, 0.04997916927067833, 0.0};
    const std::string gaussian =
        "family: gaussian, az_beamwidth_rad: 0.6, el_beamwidth_rad: 0.8, power_gain: 1000.0";
    struct Pattern {
      std::string name;
      std::function<void(sim::AntennaPattern&)> typed;
      Quat mounting;
      std::string yaml;  ///< the YAML model with "{q}" for its mounting; empty: no reference
    };
    const auto analytic = [](sim::AntennaPattern& p) {
      p = {.type = sim::AntennaType::analytic,
           .family = sim::PatternFamily::gaussian,
           .az_beamwidth_rad = 0.6,
           .el_beamwidth_rad = 0.8,
           .power_gain = 1000.0};
    };
    const auto table = [&](sim::AntennaPattern& p) {
      p = {.type = sim::AntennaType::table, .power_gain = 1000.0};
      p.table = {.reference_frequency_hz = 9.5e9,
                 .azimuth_rad = store.az,
                 .elevation_rad = store.el,
                 .field_h = store.field_h,
                 .field_v = store.field_v,
                 .outside_h = {0.01, 0.0},
                 .outside_v = {0.0, 0.0}};
    };
    const auto polarized = [](sim::AntennaPattern& p) {
      p = {.type = sim::AntennaType::polarized,
           .family = sim::PatternFamily::gaussian,
           .az_beamwidth_rad = 0.6,
           .el_beamwidth_rad = 0.8,
           .power_gain = 1000.0};
    };
    const std::string polarized_yaml = "{type: curf.simulation.antenna.polarized, params: {" +
                                       gaussian +
                                       ", polarization: {kind: H}, pattern_to_body: {q}}}";
    const std::vector<Pattern> patterns{
        {"analytic gaussian",
         analytic,
         identity,
         "{type: curf.simulation.antenna.analytic, params: {" + gaussian +
             ", pattern_to_body: {q}}}"},
        {"analytic gaussian with a yaw mounting",
         analytic,
         yaw,
         "{type: curf.simulation.antenna.analytic, params: {" + gaussian +
             ", pattern_to_body: {q}}}"},
        {"analytic cos_n with a pitch mounting",
         [](sim::AntennaPattern& p) {
           p = {.type = sim::AntennaType::analytic,
                .family = sim::PatternFamily::cos_n,
                .az_exponent = 2.0,
                .el_exponent = 3.0,
                .power_gain = 1000.0};
         },
         pitch,
         ""},
        {"polarized gaussian", polarized, identity, polarized_yaml},
        {"polarized gaussian with a yaw mounting", polarized, yaw, polarized_yaml},
        {"table", table, identity, ""},
        {"table with a yaw mounting", table, yaw, ""}};
    const std::vector<sim::Beam> beams{{0.1, 0.05}, {-0.15, 0.1}, {0.0, 0.0}};
    const auto configured = [&](const Pattern& pattern, const Quat& mounting) {
      sim::SimulatorConfig config = base.config();
      pattern.typed(config.antenna.transmit);
      config.antenna.transmit.pattern_to_body = mounting;
      config.antenna.receive = config.antenna.transmit;
      if (config.antenna.transmit.type == sim::AntennaType::table)
        config.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
      return config;
    };
    for (const Pattern& pattern : patterns) {
      const sim::SimulatorConfig config = configured(pattern, pattern.mounting);
      std::vector<Dwell> in_place, rebuilt;
      for (const bool forced : {false, true}) {
        Simulator simulator;
        ok(simulator.setup(config), simulator, pattern.name + ": setup");
        if (forced) force_rebuilds(simulator);
        ok(simulator.update_targets(base.targets()), simulator, pattern.name + ": targets");
        for (std::size_t k = 0; k < beams.size(); ++k) {
          const std::string label = pattern.name + ", dwell " + std::to_string(k);
          ok(simulator.update_beam(beams[k]), simulator, label + ": update_beam");
          ok(simulator.execute(), simulator, label);
          if (forced)
            reported(simulator,
                     sim::DwellRoute::rebuilt,
                     "rebuilds forced by the test probe",
                     label);
          else
            reported(simulator, sim::DwellRoute::in_place, "", label);
          (forced ? rebuilt : in_place).push_back(typed_dwell(simulator));
        }
      }
      for (std::size_t k = 0; k < beams.size(); ++k)
        same(in_place[k], rebuilt[k], pattern.name + ", dwell " + std::to_string(k) + " rebuilt");
      require(in_place[1].iq != in_place[0].iq && in_place[2].iq != in_place[1].iq,
              pattern.name + ": steering changed nothing");
      // The first dwell against a Simulator configured with the steered mounting.
      Simulator mounted;
      ok(mounted.setup(configured(pattern, steer(pattern.mounting, beams[0]))),
         mounted,
         pattern.name + ": setup mounted");
      ok(mounted.update_targets(base.targets()), mounted, pattern.name + ": mounted targets");
      ok(mounted.execute(), mounted, pattern.name + ": mounted dwell");
      same(in_place[0], typed_dwell(mounted), pattern.name + ": against the steered mounting");
      // The second against the YAML reference with that mounting, collection 2, offset 64.
      if (!pattern.yaml.empty()) {
        std::string model = pattern.yaml;
        model.replace(model.find("{q}"), 3, quaternion_text(steer(pattern.mounting, beams[1])));
        Overrides edits{{"models.tx_antenna", model},
                        {"models.rx_antenna", model},
                        {"models.timeline.params.nominal_rx_jones", "[[1.0, 0.0], [0.0, 0.0]]"}};
        const Overrides moved = identity_overrides(2, 64, kEpoch + 6400000);
        edits.insert(edits.end(), moved.begin(), moved.end());
        same(in_place[1], run_reference(edits, 64, 1, 256).front(), pattern.name + ": YAML");
      }
      std::printf("%s: steered in place, equal to rebuilt and configured dwells\n",
                  pattern.name.c_str());
    }

    // The direct path (from a transmitter 0.1 m from the one receive element) needs scalar
    // patterns.
    sim::SimulatorConfig direct = configured(patterns[0], identity);
    direct.advanced.synthesis.direct_path = true;
    const std::vector<std::array<double, 3>> element{{0.0, 0.0, 0.0}};
    direct.antenna.array = sim::ReceiveArray{element, std::array<double, 3>{0.1, 0.0, 0.0}};
    const auto run_direct = [&](bool forced, bool tilt) {
      Simulator simulator;
      ok(simulator.setup(direct), simulator, "direct path: setup");
      if (forced) force_rebuilds(simulator);
      ok(simulator.update_targets(base.targets()), simulator, "direct path: targets");
      ok(simulator.execute(), simulator, "direct path: dwell 0");
      ok(simulator.update_beam({0.1, 0.0}), simulator, "direct path: azimuth");
      ok(simulator.execute(), simulator, "direct path: dwell 1");
      if (!forced) reported(simulator, sim::DwellRoute::in_place, "", "direct path, azimuth");
      const Dwell before = typed_dwell(simulator);
      if (tilt) {
        ok(simulator.update_beam({0.1, 0.05}), simulator, "direct path: elevation");
        const Status status = simulator.execute();
        require(status.code == StatusCode::not_supported &&
                    std::string(simulator.last_error().message).find("direct path") !=
                        std::string::npos,
                std::string("direct path: a tilting steer was not refused: ") +
                    simulator.last_error().message);
        std::printf("direct path, a tilting steer: refused (%s)\n", simulator.last_error().message);
        same(typed_dwell(simulator), before, "direct path: the last dwell after the refusal");
        ok(simulator.update_beam({0.1, 0.0}), simulator, "direct path: azimuth again");
      }
      ok(simulator.execute(), simulator, "direct path: dwell 2");
      if (!forced) reported(simulator, sim::DwellRoute::in_place, "", "direct path, after");
      return typed_dwell(simulator);
    };
    same(run_direct(false, true), run_direct(true, false), "direct path: dwell 2 after a refusal");
    std::printf("direct path: a tilting steer is refused, and the pipeline is unchanged\n");
  }

  // The receiver gain applied in place: for chains with noise before the gain and, as the
  // receiver orders them, each other effect after it (IQ and DC; STC, filter and an ADC of
  // fixed full scale in the receiver hardware build), a new gain is reported in place and
  // equals, noise power included, the same dwell rebuilt and the YAML reference configured with
  // it. An ADC whose step follows the noise at its input (noise_lsb) cannot take another step
  // in place: the dwell rebuilds ("the pipeline refused the in-place update") and equals its
  // reference. A gain together with another receiver field rebuilds ("the receiver changed").
  void gain() {
    Base base;
    struct Chain {
      std::string name;
      std::function<void(sim::Receiver&)> typed;
      std::string effects;  ///< the receive stage's effect list in the reference
      Overrides models;     ///< the reference's other effect models
      bool hardware = false;
      bool in_place = true;
    };
    const std::string stc =
        "{type: curf.receiver_hw.stc, params: {range_m: 1000.0, exponent: 4.0, "
        "max_attenuation_db: 60.0}}";
    const std::string filter =
        "{type: curf.receiver_hw.filter, params: {family: butterworth, order: 5, "
        "compensate_delay: true}}";
    const std::vector<Chain> chains{
        {"noise and gain", [](sim::Receiver&) {}, "[receiver_noise, receiver_gain]", {}},
        {"noise, gain, IQ and DC",
         [](sim::Receiver& r) {
           r.iq = sim::IqImbalance{1.1, 0.9, 0.05};
           r.dc_sqrt_w = {{1e-6, -1e-6}};
         },
         "[receiver_noise, receiver_gain, receiver_iq, receiver_dc]",
         {{"models.receiver_iq",
           "{type: curf.simulation.receiver.iq_imbalance, params: {gain_i: 1.1, gain_q: 0.9, "
           "quadrature_error_rad: 0.05}}"},
          {"models.receiver_dc",
           "{type: curf.simulation.receiver.dc_offset, params: {dc_sqrt_w: [1.0e-6, "
           "-1.0e-6]}}"}}},
        {"STC, noise, filter, gain and a full-scale ADC",
         [](sim::Receiver& r) {
           r.stc = sim::Stc{1000.0, 4.0, 60.0};
           r.filter = sim::Filter{};
           r.adc = sim::Adc{.bits = 12, .full_scale_sqrt_w = 1e-4};
         },
         "[receiver_stc, receiver_noise, receiver_filter, receiver_gain, receiver_adc]",
         {{"models.receiver_stc", stc},
          {"models.receiver_filter", filter},
          {"models.receiver_adc",
           "{type: curf.receiver_hw.adc, params: {bits: 12, full_scale_sqrt_w: 1.0e-4}}"}},
         true},
        {"STC, noise, filter, gain and an ADC scaled to the noise",
         [](sim::Receiver& r) {
           r.stc = sim::Stc{1000.0, 4.0, 60.0};
           r.filter = sim::Filter{};
           r.adc = sim::Adc{.bits = 12, .noise_lsb = 2.0};
         },
         "[receiver_stc, receiver_noise, receiver_filter, receiver_gain, receiver_adc]",
         {{"models.receiver_stc", stc},
          {"models.receiver_filter", filter},
          {"models.receiver_adc",
           "{type: curf.receiver_hw.adc, params: {bits: 12, noise_lsb: 2.0}}"}},
         true,
         false}};
    const auto reference = [&](const Chain& chain, double gain_value) {
      Overrides edits{
          {"models.receiver_gain",
           "{type: curf.simulation.receiver.gain, params: {gain: " + real(gain_value) + "}}"},
          {"stages.receive.models.effects", chain.effects}};
      edits.insert(edits.end(), chain.models.begin(), chain.models.end());
      const Overrides moved = identity_overrides(2, 64, kEpoch + 6400000);
      edits.insert(edits.end(), moved.begin(), moved.end());
      return run_reference(edits, 64, 1, 256).front();
    };
    for (const Chain& chain : chains) {
      if (chain.hardware && !detail::receiver_hardware_available()) {
        std::printf("SKIPPED (receiver hardware effects not built): %s\n", chain.name.c_str());
        continue;
      }
      sim::SimulatorConfig config = base.config();
      config.receiver.gain = 2.0;
      chain.typed(config.receiver);
      std::vector<Dwell> dwells;
      for (const bool forced : {false, true}) {
        Simulator simulator;
        ok(simulator.setup(config), simulator, chain.name + ": setup");
        if (forced) force_rebuilds(simulator);
        ok(simulator.update_targets(base.targets()), simulator, chain.name + ": targets");
        ok(simulator.execute(), simulator, chain.name + ": dwell 0");
        const Dwell first = typed_dwell(simulator);
        sim::Receiver receiver = config.receiver;
        receiver.gain = 3.0;
        ok(simulator.update_receiver(receiver), simulator, chain.name + ": gain");
        ok(simulator.execute(), simulator, chain.name + ": dwell 1");
        if (forced)
          reported(simulator,
                   sim::DwellRoute::rebuilt,
                   "rebuilds forced by the test probe",
                   chain.name + ", forced");
        else if (chain.in_place)
          reported(simulator, sim::DwellRoute::in_place, "", chain.name + ", a gain");
        else
          reported(simulator,
                   sim::DwellRoute::rebuilt,
                   "the pipeline refused the in-place update",
                   chain.name + ", a gain");
        dwells.push_back(typed_dwell(simulator));
        require(dwells.back().noise_power != first.noise_power,
                chain.name + ": the gain left the noise power unchanged");
      }
      same(dwells[0], dwells[1], chain.name + ": a gain against the dwell rebuilt");
      same(dwells[0], reference(chain, 3.0), chain.name + ": a gain against its reference");
      signal_present(dwells[0], chain.name);
      std::printf("%s: a new gain %s, equal to rebuilt and configured dwells\n",
                  chain.name.c_str(),
                  chain.in_place ? "in place" : "rebuilt");
    }

    // A gain together with another receiver field.
    Simulator simulator;
    sim::SimulatorConfig config = base.config();
    config.receiver.gain = 2.0;
    ok(simulator.setup(config), simulator, "gain and noise: setup");
    ok(simulator.execute(), simulator, "gain and noise: dwell 0");
    sim::Receiver receiver = config.receiver;
    receiver.gain = 3.0;
    receiver.noise->temperature_k = 300.0;
    ok(simulator.update_receiver(receiver), simulator, "gain and noise");
    ok(simulator.execute(), simulator, "gain and noise: dwell 1");
    reported(simulator, sim::DwellRoute::rebuilt, "the receiver changed", "a gain and the noise");
    std::printf("a gain with another receiver field: rebuilt\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"mapping.trees", trees},
      {"mapping.sea_trees", sea_trees},
      {"mapping.mesh_trees", mesh_trees},
      {"mapping.wake_trees", wake_trees},
      {"mapping.seakeeping_trees", seakeeping_trees},
      {"mapping.terrain_trees", terrain_trees},
      {"mapping.clutter_trees", clutter_trees},
      {"mapping.bistatic_trees", bistatic_trees},
      {"mapping.fmcw_trees", fmcw_trees},
      {"mapping.sar_fd_trees", sar_fd_trees},
      {"mapping.steering", steering},
      {"mapping.gain", gain},
      {"mapping.receive_chain", receive_chain},
      {"mapping.analytic", analytic},
      {"mapping.beam", beam},
      {"mapping.antenna_table", antenna_table},
      {"mapping.scenario", [] { scenario_file(false); }},
      {"mapping.scenario_tolerance", scenario_tolerance}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

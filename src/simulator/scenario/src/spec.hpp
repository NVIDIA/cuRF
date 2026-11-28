// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The validated scenario (parse.cpp) and the pipeline under construction.
 *
 * parse_scenario() reads and checks every scenario key and applies the
 * defaults. The builders (scene.cpp, radar.cpp, simulation.cpp and one file
 * per mode graph) only translate this Scenario into pipeline models, stages,
 * flows and execution.
 */
#pragma once

#include <array>
#include <cstdint>
#include <curf/simulator/scenario/scenario.hpp>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "node.hpp"
#include "reader.hpp"

namespace curf::scenario_detail {
  using scenario::RunIdentity;

  enum class Mode { pd, fmcw, sar };
  enum class Domain { td, fd };

  struct Target {
    std::int64_t id = 0;
    Vector3 position_m{};
    Vector3 velocity_m_s{};
    std::string kinematics;  // Empty: the scene frame; else a `kinematics` name.
    double rcs_sqm = 1;
    std::string fluctuation;  // Empty: the scene default.
    Node coefficient;         // Null: the scene default.
    // forward_scatter.silhouette_area_m2 (m^2, finite, above zero); absent: no lobe.
    std::optional<double> silhouette_area_m2;
  };

  struct Scene {
    std::vector<Target> targets;
    std::optional<std::int64_t> target_capacity;
    std::int64_t rcs_seed = 0;
  };

  // One named motion model of the `kinematics` section: curf.simulation.platform.<type> with
  // its params, the base by name (an oscillation's or a seakeeping model's), and the entity_id
  // the expansion gives it.
  struct KinematicsModel {
    std::string name, type, base;
    Node params;
    std::int64_t entity_id = 0;
  };

  struct Platform {
    std::int64_t entity_id = 1;
    Vector3 position_m{};
    Vector3 velocity_m_s{};
    std::array<double, 4> attitude{1, 0, 0, 0};  // Body-to-scene quaternion [w, x, y, z].
    // The `kinematics` model the platform moves by (linear, track, oscillation or seakeeping), in
    // place of position_m, velocity_m_s and attitude; empty: the linear motion of those keys.
    std::string kinematics;
    // The scenario path of the platform's mapping ($.platform or $.platforms.<name>).
    std::string path = "$.platform";
  };

  // A radar role (`radar.transmitter` or one of `radar.receivers`): the name of
  // a platform in `platforms` and the YAML path of that name.
  struct PlatformRole {
    std::string platform, path;
  };

  // One radio model block: the full registered type name and its params. A
  // short `type` names a built-in model of the simulation plug-in; a dotted one,
  // a type from another plug-in.
  struct ModelBlock {
    std::string type;
    Node params;
    // The scenario key that authored the block (`$.radar.antenna`); empty for
    // a default. authored_type: the block names its `type`.
    std::string origin;
    bool authored_type = false;
  };

  // FMCW ramp: the law expands into the FMCW waveform model (with the
  // optional `law` keys), the schedule keys in `schedule` into the timeline.
  struct Ramp {
    double duration_s = 0;
    double slope_hz_per_s = 0;
    std::string sweep;
    Node law, schedule;
    std::int64_t ddm_transmitters = 0;
  };

  // One receiver effect model of the expanded receive chain.
  struct ReceiverEffect {
    std::string name, type;
    Node params;
    std::string origin;  // The receiver key that adds it ($.radar.receiver.<key>).
  };

  struct Radar {
    std::int64_t radar_id = 0;  // Receiver and transmitter ID.
    std::int64_t collection_id = 0;
    std::int64_t first_window = 0;
    double carrier_hz = 0;
    double peak_power_w = 0;
    std::int64_t pulses = 0;
    double prf_hz = 0;
    std::int64_t samples = 0;
    double sample_rate_hz = 0;     // td
    double sample_delay_s = 0;     // td: first sample time after each pulse or ramp start
    double frequency_step_hz = 0;  // fd
    std::vector<std::int64_t> transmission_ids;
    // pd: earlier transmissions whose echoes reach each receive window (the
    // generated timing's look-back and fill pulses); 0 has neither.
    std::int64_t history_pulses = 0;
    Node waveform;  // pd, sar: curf.simulation.waveform.pulsed params
    Ramp ramp;      // fmcw
    ModelBlock tx_antenna;
    ModelBlock rx_antenna;
    ModelBlock propagation;
    std::optional<Node> array;             // curf.simulation.scene.array params
    Node synthesis;                        // extra synthesize-stage params
    std::vector<ReceiverEffect> receiver;  // receive chain, in application order
    // The authored key that selected a polarized antenna (antenna, tx_antenna
    // or rx_antenna); empty when neither antenna is polarized.
    std::string polarized_key;
    // radar.nominal_rx_jones as authored: the timeline's receive polarization
    // reference, written over the derived one.
    std::optional<Node> nominal_rx_jones;
  };

  struct Image {
    Vector3 center_m{};  // Also the scene reference point (SRP).
    std::int64_t nx = 0;
    std::int64_t ny = 0;
    double dx_m = 0;
    double dy_m = 0;
    Vector3 x_direction{};
    Vector3 y_direction{};
    std::array<double, 2> delay_support_s{};  // fd: two-way delay support around the SRP
    std::int64_t first_bin = 0;               // td: matched-filter frequency bins
    std::int64_t frequency_count = 0;
    Node stage;  // Other imaging stage params.
  };

  // Stage params per processing step; the builders add derived values. A
  // scenario without `processing` keeps every step's defaults (empty maps).
  struct Processing {
    Node compress = Node::map();  // pd
    Node range = Node::map();     // fmcw
    std::optional<Node> beam;     // pd, fmcw: beamforming params (pd defaults them)
    Node doppler = Node::map();   // pd, fmcw
    Node cfar = Node::map();      // pd, fmcw
    // Whether the scenario has the key at all (an empty mapping counts).
    bool doppler_authored = false, cfar_authored = false;
    Image image;  // sar
  };

  struct Output {
    std::string directory;
    bool incident = false;  // Also write the synthesized signal before the receiver.
  };

  struct Execution {
    std::int64_t pulses_per_block = 0;
    bool pulses_per_block_authored = false;  // execution.pulses_per_block was written
    Node rng;                                // Two words, each an integer or a 0x hex string.
    std::int64_t provenance_hash = 0;
    std::int64_t stream_capacity = 0;
    std::int64_t device_budget_bytes = 0;
    std::int64_t pinned_budget_bytes = 0;
    std::int64_t host_budget_bytes = 0;
    Node work_limits;           // defaults with the authored keys over them
    Node authored_work_limits;  // only the authored keys
    // Pipeline execution keys copied as authored, over the derived values; the composer checks
    // them.
    Node options = Node::map();
    // Authored memory-plan budget and latency keys, merged into the derived plan.
    Node memory_plan = Node::map();
  };

  // Land clutter (curf.land_clutter.clutter): the model params translated from the
  // scenario spelling (parse.cpp).
  struct Clutter {
    std::int64_t max_patches = 0;
    Node params;
  };

  // One `terrain.objects` entry: a curf.terrain.placement (model terrain_object_<name>) with
  // its params as authored and the entity ID the expansion gives it; `shadow` binds it in the
  // terrain clutter's `objects` slot.
  struct TerrainObject {
    std::string name;
    Node params;
    bool shadow = true;
    std::int64_t entity_id = 0;
  };

  // SAR terrain: the curf.terrain.surface and curf.terrain.clutter params as authored,
  // without the clutter keys written as `auto` (the model derives a key it does not get), and
  // the objects standing on the surface, in authored order.
  struct Terrain {
    Node surface;
    Node clutter;
    std::vector<TerrainObject> objects;
  };

  // The sea: the curf.ocean_surface.sea and curf.sea_clutter.ocean params as authored. The
  // expander adds the derived keys (add_sea). `hulls` names the `meshes` entries bound in the
  // clutter's `hulls` slot, in authored order. Without `clutter` (has_clutter false) the sea is a
  // surface that seakeeping bodies or mesh_scene read, and scatters nothing itself.
  struct Sea {
    Node surface;
    Node clutter;
    bool has_clutter = false;
    std::vector<std::string> hulls;
  };

  // How a mesh is posed: the linear motion of its own keys (model mesh_<name>_motion), a
  // `kinematics` body (kinematics_<name>), or a `terrain.objects` placement
  // (terrain_object_<name>).
  enum class MeshPlacement { linear, kinematics, object };

  // One `meshes` entry: a curf.complex_scene.mesh (model mesh_<name>) with its `mesh` and
  // `body` params as authored (material_frequency_hz derived from the carrier when materials are
  // given without it), its pose, whether it shadows the terrain clutter, and how it scatters:
  // `method` po or sbr (its own mechanism mesh_<name>_<method> with `scattering`'s other keys as
  // params), scene (one of mesh_scene's meshes), or empty (it does not scatter).
  struct Mesh {
    std::string name;
    Node mesh;
    std::optional<Node> body;
    MeshPlacement placement = MeshPlacement::linear;
    Vector3 position_m{};
    Vector3 velocity_m_s{};
    std::array<double, 4> attitude{1, 0, 0, 0};
    std::string kinematics;      // MeshPlacement::kinematics: the body's name
    std::string object;          // MeshPlacement::object: the terrain object's name
    std::int64_t entity_id = 0;  // MeshPlacement::linear: the motion model's entity ID
    bool terrain_shadow = false;
    std::string method;
    Node scattering;
  };

  // `mesh_scene`: one curf.complex_scene.scene_sbr (model mesh_scene) over every mesh whose
  // method is scene, with its params as authored and the surface it traces (`none`, `terrain`
  // or `sea`).
  struct MeshScene {
    std::string surface = "none";
    Node params;
  };

  // One `wakes.vessels` entry: the `meshes` entry it names, that mesh's id (its mesh.id, 0 when
  // absent), which keys the vessel's overrides in the model, and the overrides as authored.
  struct WakeVessel {
    std::string mesh;
    std::int64_t mesh_id = 0;
    Node overrides;
  };

  // `wakes`: one curf.wake.vessels (model wake) layered over the sea, with its params as
  // authored without `vessels`, and the vessels in authored order (none: the sea unchanged).
  struct Wakes {
    Node params;
    std::vector<WakeVessel> vessels;
  };

  struct Scenario {
    Mode mode = Mode::pd;
    Domain domain = Domain::td;
    std::int64_t epoch_gps_ns = 0;
    Scene scene;
    std::vector<KinematicsModel> kinematics;
    // The transmitting platform, which also receives unless a receiver
    // platform is set: then the collection is bistatic.
    Platform platform;
    std::optional<Platform> receiver_platform;
    Radar radar;
    Processing processing;
    Output output;
    Execution execution;
    std::optional<Clutter> clutter;
    std::optional<Terrain> terrain;
    std::optional<Sea> sea;
    std::vector<Mesh> meshes;  // authored order; empty without `meshes`
    std::optional<MeshScene> mesh_scene;
    std::optional<Wakes> wakes;
    RunIdentity identity;
  };

  // Whether a mesh of `scenario` has a scattering method: the meshes then add mechanisms.
  bool meshes_scatter(const Scenario& scenario);
  // Whether `scenario` has a sea with its clutter (the sea then scatters).
  bool sea_clutter(const Scenario& scenario);
  // The model that carries the `kinematics` body `name`: `platform` for the seakeeping body the
  // platform moves by (one response table per ship: the platform model is that body), else
  // kinematics_<name>. body_entity is that model's entity ID.
  std::string body_model(const Scenario& scenario, const std::string& name);
  std::int64_t body_entity(const Scenario& scenario, const KinematicsModel& model);

  Scenario parse_scenario(const Params& root, const RunIdentity& identity);
  // How check_plausibility reads a scenario. The defaults fit a scenario file; the embedded
  // Simulator, whose scenario stands in for parts it edits after the build, says which parts
  // are the collection's own and how its typed fields name the scenario's keys.
  struct PlausibilityOptions {
    // The scene's targets are the collection's (not placeholders).
    bool targets = true;
    // The platforms' position_m and velocity_m_s are their motion (not a stand-in for knots).
    bool platforms = true;
    // History pulses are possible, so the warnings may suggest them.
    bool history = true;
    // Pulse timing other than the fixed PRF: the shortest interval to the next pulse, s, and
    // its name in the text; and the first and last transmission times, s from the epoch.
    std::optional<double> shortest_pri_s;
    std::string pri_name;
    std::optional<std::array<double, 2>> transmit_times_s;
    // The path a warning is logged at, and the name of a key in its text, for a scenario path
    // ("$.radar.samples").
    std::function<std::string(const std::string&)> locate = [](const std::string& path) {
      return path;
    };
    std::function<std::string(const std::string&)> name = [](const std::string& path) {
      return path.substr(2);
    };
  };
  // plausibility.cpp: whole-scenario checks of values that are valid but almost certainly not
  // meant. Logs warnings, and refuses a point target on the radar for the whole collection
  // (ScenarioError at $.scene.targets[i]).
  void check_plausibility(const Scenario& scenario, const PlausibilityOptions& options = {});

  // The pipeline under construction: the four top-level sections.
  struct Pipeline {
    Node models = Node::map();
    Node stages = Node::map();
    Node flows = Node::list();
    Node execution = Node::map();

    // `slots` maps the model's own slot names to model names. Returns the
    // model's entry, to tag with the scenario section it comes from.
    Node& model(const std::string& name,
                const std::string& type,
                Node params,
                Node slots = Node::map());
    // `slots` maps slot names to model names.
    Node& stage(const std::string& name,
                const std::string& type,
                Node slots = Node::map(),
                Node params = Node::map());
    void flow(const std::string& producer, const std::string& consumer);
    Node document() const;
  };

  // Tags a model or stage entry with the scenario section its own checks belong
  // to and, unless already tagged, its params as authored at `params` (the
  // scenario mapping whose keys they take). Returns the entry.
  Node& section(Node& entry, const std::string& origin, const std::string& params = {});

  // scene.cpp: the scene models, and the platform model `platform` plus, when
  // bistatic, `receiver_platform`. A platform that names a kinematics model is that model's
  // type and params with the platform's entity ID; the body models its oscillation or seakeeping
  // model rides on are added when the scene did not add them (a scenario without targets). A
  // seakeeping model binds its base, the sea `sea` (never the wakes over it) and the timeline.
  void add_scene(const Scenario& scenario, Pipeline& pipeline);
  void add_platform(const Scenario& scenario, Pipeline& pipeline);
  // The body model of the kinematics model `name` (body_model) and the bodies of its base chain,
  // each unless the pipeline already has it.
  void add_kinematics_body(const Scenario& scenario, const std::string& name, Pipeline& pipeline);

  // radar.cpp
  void add_radar(const Scenario& scenario, Pipeline& pipeline);
  // An analytic antenna whose pattern_to_body rolls or pitches its pattern: the antenna model
  // then reports itself polarized, as its tilted H axis gives a cross-polar V component.
  bool tilted_antenna(const ModelBlock& antenna);
  // An isotropic antenna, or an analytic one without a tilt: known to be scalar.
  bool scalar_antenna(const ModelBlock& antenna);
  // The co-polarization of the mesh solvers derived from the antennas: "hh" when each antenna is
  // scalar (isotropic or analytic, tilted or not) or polarized H, "vv" when both are polarized V,
  // and empty for any other pair (H with V, circular, slant, explicit Jones, a table antenna):
  // the mesh solvers compute one co-polarized amplitude, which cannot represent those.
  std::string mesh_polarization(const Radar& radar);
  // The refusal text of a mesh solver whose antennas mesh_polarization cannot represent.
  std::string mesh_polarization_refusal(const Radar& radar);
  // The synthesize stage's params, from radar.synthesis.
  Node synthesis_params(const Scenario& scenario);
  // Stepped-FD SAR: the SRP Doppler in s/s, -(2 v . (x - s) / |x - s|) / c, of a monostatic
  // phase center at `position_m` moving at `velocity_m_s`, against the scene reference point
  // `srp_m` (the timeline's sar_afdop of one pulse). Evaluated in extended precision and
  // rounded once; an exact zero is +0. False, leaving `out` unchanged, when the phase center
  // is on the SRP.
  bool srp_doppler_value(const Vector3& position_m,
                         const Vector3& velocity_m_s,
                         const Vector3& srp_m,
                         double& out);
  // F when the IDs are F, F + 1, ... in order (written as a generated rule),
  // else nothing (written as a list).
  std::optional<std::int64_t> first_of_run(const std::vector<std::int64_t>& ids);
  Node id_list(const std::vector<std::int64_t>& ids);

  // simulation.cpp: schedule -> scatter (and sea_scatter, mesh_scatter) -> synthesize -> receive.
  // The scatter stage `scatter` binds the point targets (when there are any), then the land
  // clutter or the terrain clutter (when the scenario has that section). The sea clutter runs in
  // the stage sea_scatter. The meshes' mechanisms (mesh_mechanisms) join `scatter` when no other
  // mechanism runs, and otherwise run in the stage mesh_scatter. The stages that exist feed
  // synthesize.carrier, carrier_1 and carrier_2 in the order scatter, sea_scatter, mesh_scatter.
  // With the sea clutter and nothing else for it, `scatter` is absent (the SAR block writer then
  // records no carriers, sar.cpp).
  void add_simulation(const Scenario& scenario, Pipeline& pipeline);
  // A scatter stage's model slots: `mechanisms`, the antennas, the propagation, the timeline.
  Node scatter_slots(Node mechanisms);
  Node writer_params(const Scenario& scenario, const std::string& subdirectory);

  // One graph per mode; each returns the stage ports curf-run reports.
  std::vector<std::string> add_pd_processing(const Scenario& scenario, Pipeline& pipeline);
  std::vector<std::string> add_fmcw_processing(const Scenario& scenario, Pipeline& pipeline);
  std::vector<std::string> add_sar_processing(const Scenario& scenario, Pipeline& pipeline);
  // CFAR stage params: the cell-averaging defaults with `authored` over them.
  Node cfar_params(const Node& authored);
  // Beamformer params: broadside, unit_noise steering with processing.beam over them.
  Node beam_params(const Processing& processing);

  // clutter.cpp: the land clutter model, the SAR terrain models (surface and clutter mechanism),
  // the sea models (surface `sea`, the wakes `wake` over it when the scenario has them, and the
  // clutter mechanism `ocean`) and the work-limit bound of any of them.
  void add_clutter(const Scenario& scenario, Pipeline& pipeline);
  void add_terrain(const Scenario& scenario, Pipeline& pipeline);
  void add_sea(const Scenario& scenario, Pipeline& pipeline);
  // The model a consumer of the sea binds: `wake` when the scenario has wakes, else `sea`.
  std::string sea_layer(const Scenario& scenario);
  // The work limits with every key not authored raised to the scene's per-block bound.
  Node derived_work_limits(const Scenario& scenario);

  // meshes.cpp: per mesh the motion model of its own keys, the mesh model and its mechanism,
  // then mesh_scene; the `kinematics` bodies a mesh names that the scene did not build. The
  // mechanisms in the order a scatter stage binds them: each mesh's own, then mesh_scene.
  void add_meshes(const Scenario& scenario, Pipeline& pipeline);
  std::vector<std::string> mesh_mechanisms(const Scenario& scenario);
  // The model names of a `meshes` entry and of a `terrain.objects` entry.
  std::string mesh_model(const std::string& name);
  std::string object_model(const std::string& name);

  // execution.cpp
  void add_execution(const Scenario& scenario,
                     const std::vector<std::string>& outputs,
                     Pipeline& pipeline);
}  // namespace curf::scenario_detail

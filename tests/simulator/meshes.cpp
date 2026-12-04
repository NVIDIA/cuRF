// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator with meshes (SimulatorConfig::meshes, mesh_scene, Terrain::objects,
 * Sea::hulls): the complex-scene examples against the Simulator, variants against their
 * scenarios, several rebuilt dwells against the scenario configured for each, the refusals and
 * the cost of a dwell.
 *
 * Each check is one CTest (simulator.meshes.<check>), selected by its name:
 * - meshes.reference: tests/simulator/mesh_yard_16.yaml (the diffuse-yard example at test size)
 *   expanded and reduced to its simulation stages (example.hpp) against the Simulator, byte for
 *   byte. Prints the wall time of setup() and the dwell.
 * - meshes.example_yard_off, meshes.example_yard: the diffuse-yard example's own pipelines
 *   (config/diffuse-yard-fd-sbr-off.yaml, -fd-sbr.yaml; 216 pulses of 383 steps, SBR with
 *   diffuse scattering off and on), run under the Simulator's run identity, against the
 *   Simulator, byte for byte. Print the wall times.
 * - meshes.example_points: config/sar-td-points.yaml and sar-fd-points.yaml (one target through
 *   curf.complex_scene.points) against the Simulator's point-target dwell of the same case,
 *   byte for byte.
 * - meshes.example_boat: the four boat-and-reflectors pipelines (PO and SBR, both domains)
 *   against the Simulator ([points] in scatter, the boat in mesh_scatter feeding carrier_1),
 *   byte for byte. The boat is the tug (examples/simulation/assets/boat).
 * - meshes.variants: procedural meshes against their scenarios, byte for byte: each scattering
 *   method (po, sbr, mesh_scene with two meshes), each placement (the linear keys, a kinematics
 *   body, a terrain object), a body transform, a mesh that does not scatter (a sea hull),
 *   with and without point targets ([points] and mesh_scatter), pulse-Doppler, SAR in the time
 *   and frequency domain, FMCW, terrain with an object and mesh shadows, and a sea with a
 *   procedural closed-box hull.
 * - meshes.dwells: three dwells of a moving plate with diffuse scattering, each after the first
 *   rebuilt (route and reason asserted), each equal byte for byte to the scenario configured for
 *   it (its epoch, collection ID, IDs and the mesh's motion referenced to the first dwell's start);
 *   the diffuse draws repeat for a mesh that stands still; a mesh file changed between dwells is
 *   refused and the Simulator still runs after the file is restored. Prints the wall time of
 *   setup() and of each dwell.
 * - meshes.refusals: every typed refusal at its path and code; after each the Simulator still
 *   sets up and runs a dwell.
 * - meshes.combinations: against their scenarios, byte for byte: land clutter with a PO plate in
 *   pulse-Doppler (the clutter in scatter, the plate in mesh_scatter), a receive array of three
 *   elements with a plate, an SBR trihedral in FMCW, and TDM-MIMO (two transmit antennas, four
 *   receive elements) with the trihedral.
 * - meshes.tables: scattering-center tables (MeshMethod::table, written here with the table
 *   library) in pulse-Doppler: a table against its scenario, byte for byte; only the bin of the
 *   mid-dwell look direction contributes (a table filled there alone gives the signal, one
 *   filled everywhere else gives none); one center of S = diag(5, 5) at the mesh origin against
 *   a 25 m^2 point target at the same place, within float rounding; a dwell with history pulses;
 *   and the refusals: a look direction outside a partial table, method table without a table,
 *   a table with method po, and a solver control on a table mesh.
 * - meshes.checks: what the typed checks foresee: a sampled body only a mesh rides that does
 *   not cover the dwell ("motions[1].trajectory.times") and an oscillation only a mesh rides
 *   faster than light ("motions[1]"); setup() with an SBR mesh or a mesh scene and platform
 *   knots that do not cover the first dwell ("platform.times"); a platform passing within a
 *   plate's reach mid-dwell, its first and last pulse outside it, in pulse-Doppler, FMCW, SAR's
 *   time domain and with explicit pulse times ("meshes[0]"); a pinned budget too small
 *   ("$.execution", work_limit) and a device budget too small
 *   ("advanced.device_memory_budget_bytes"); a bistatic mesh with a bad value (not_supported,
 *   "meshes"); solver controls on a scene mesh ("meshes[0].scattering.max_tile_m"). After each
 *   the Simulator still sets up and runs a dwell.
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <optional>
#include <set>

#include "example.hpp"
#include "internal.hpp"
#include "scatterer_table/scatterer_table.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;

  constexpr std::int64_t kEpoch = 1300000000000000000;
  constexpr const char* kYard = "tests/simulator/mesh_yard_16.yaml";
  constexpr const char* kAssets =
      "examples/simulation/scenarios/sar/complex-scene/assets/diffuse-yard/";
  constexpr const char* kConfigs = "examples/simulation/scenarios/sar/complex-scene/config/";
  constexpr double kSrpY = 2457.4561328669756;
  constexpr double kSpeed = 562.1108587499999;
  constexpr double kHeight = 1720.7293090531382;

  std::string real(double value) {
    char text[40];
    std::snprintf(text, sizeof(text), "%.17g", value);
    return text;
  }

  // The mesh paths of every curf.complex_scene.mesh model of `example` as absolute paths:
  // relative ones are the repository's (the examples run from its root).
  void rebase(Example& example) {
    ParamTree models = *example.pipeline.find("models");
    ParamTree rebased = ParamTree::object();
    for (const auto& [name, model] : models.entries()) {
      ParamTree copy = model;
      const ParamTree* params = model.find("params");
      const ParamTree* mesh = params ? params->find("mesh") : nullptr;
      if (model.find("type")->string() == std::string_view("curf.complex_scene.mesh") && mesh) {
        ParamTree source = *mesh;
        for (const char* key : {"obj", "table", "materials", "material_map"}) {
          const ParamTree* value = mesh->find(key);
          if (!value || value->kind() != ParamKind::string) continue;
          std::string path(value->string());
          if (!path.starts_with("/")) path = repository_path(path);
          source.set(key, path);
        }
        ParamTree p = *params;
        p.set("mesh", source);
        copy.set("params", p);
      }
      rebased.set(name, copy);
    }
    example.pipeline.set("models", rebased);
  }

  // A pipeline file's example under the Simulator's run identity: run_id, and each block's
  // scenario_id and scene_version 1 (the run context of run_example).
  Example pipeline_example(const std::string& relative) {
    Example example = example_from_pipeline(relative);
    ParamTree execution = *example.pipeline.find("execution");
    execution.set("run_id", std::int64_t{1});
    ParamTree blocks = ParamTree::list();
    for (const ParamTree& block : execution.find("blocks")->items()) {
      ParamTree copy = block;
      copy.set("scenario_id", std::int64_t{1});
      copy.set("scene_version", std::int64_t{1});
      blocks.push(copy);
    }
    execution.set("blocks", blocks);
    example.pipeline.set("execution", execution);
    rebase(example);
    return example;
  }

  Example scenario_example(const std::string& label, const std::string& text) {
    Example example = example_from_scenario_text(label, text);
    rebase(example);
    return example;
  }

  std::string mechanisms(const Example& example, const char* stage = "scatter") {
    std::string list;
    const ParamTree* found = example.pipeline.find("stages")->find(stage);
    if (!found) return "(none)";
    for (const ParamTree& item : found->find("models")->find("mechanism")->items())
      list += (list.empty() ? "" : ", ") + std::string(item.string());
    return "[" + list + "]";
  }

  std::vector<std::int64_t> example_ids(std::int64_t pulses) {
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < pulses; ++k) ids.push_back(7000000001 + 11 * k);
    return ids;
  }

  // ------------------------------------------------------------------------------------------
  // The diffuse yard as a typed configuration.

  struct Yard {
    std::int64_t pulses = 16, steps = 65;
    bool diffuse = true;
    std::vector<std::int64_t> ids;
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    std::vector<sim::Mesh> meshes;
    std::string obj = repository_path(std::string(kAssets) + "diffuse-yard.obj");
    std::string materials = repository_path(std::string(kAssets) + "materials.json");
    std::string map = repository_path(std::string(kAssets) + "material_map.json");
    explicit Yard(std::int64_t pulse_count = 16, std::int64_t step_count = 65, bool on = true)
        : pulses(pulse_count), steps(step_count), diffuse(on), ids(example_ids(pulse_count)) {
      sim::MotionModel line;
      line.position_m = {-kSpeed * static_cast<double>(pulses - 1) / 1000.0 / 2, 0.0, kHeight};
      line.velocity_m_s = {kSpeed, 0.0, 0.0};
      motions = {line};
      sim::Platform platform;
      platform.entity_id = 7;
      platform.motion = 0;
      platforms = {platform};
      sim::Mesh yard;
      yard.mesh.obj = obj;
      yard.mesh.id = 1;
      yard.mesh.materials = materials;
      yard.mesh.material_map = map;
      yard.position_m = {0.0, kSrpY, 0.0};
      sim::MeshScattering& s = yard.scattering;
      s.method = sim::MeshMethod::sbr;
      s.max_tile_m = 3.01;
      s.shadowing = true;
      s.max_bounces = 2;
      s.max_paths_per_row = 65536;
      s.diffuse = {diffuse, 16.0, 1};
      meshes = {yard};
    }
    Yard(const Yard&) = delete;
    Yard& operator=(const Yard&) = delete;
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::sar;
      value.domain = sim::SampleDomain::frequency;
      value.timing.prf_hz = 1000.0;
      value.timing.pulses = pulses;
      value.timing.samples = steps;
      value.timing.transmission_ids = ids;
      value.timing.first_window = 1000000;
      value.timing.collection_id = 282195190;
      value.waveform.carrier_hz = 1.0e10;
      value.waveform.peak_power_w = 1.0;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 2.0e-6;
      value.waveform.bandwidth_hz = 6.0e8;
      value.platforms = platforms;
      value.motions = motions;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.device_memory_budget_bytes = diffuse ? 1879048192 : 1610612736;
      value.advanced.pinned_budget_bytes = 268435456;
      value.advanced.host_budget_bytes = 4294967296;
      value.advanced.pulses_per_block = 8;
      value.epoch = Epoch{kEpoch};
      value.sar.scene_reference_m = {0.0, kSrpY, 0.0};
      value.sar.delay_support_s = {-3.0e-7, 3.0e-7};
      value.sar.frequency_step_hz = 1.25e6;
      value.meshes = meshes;
      return value;
    }
  };

  // ------------------------------------------------------------------------------------------
  // meshes.reference

  void reference() {
    const Example example = scenario_example(kYard, read_file(repository_path(kYard)));
    require(mechanisms(example) == "[mesh_yard_sbr]",
            "the reference scenario binds " + mechanisms(example));
    auto begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(example);
    const double reference_s = seconds_since(begin);
    const Yard yard;
    Simulator simulator;
    begin = std::chrono::steady_clock::now();
    ok(simulator.setup(yard.config()), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "execute");
    const double dwell_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    require(nontrivial(typed), "the yard dwell is all zero");
    agree_bytes(typed, expected, std::string(kYard) + " against the Simulator");
    std::printf(
        "[1, %lld, %lld]: reference run %.2f s; Simulator setup() %.2f s, first dwell %.2f s\n",
        static_cast<long long>(typed.pulses),
        static_cast<long long>(typed.samples),
        reference_s,
        setup_s,
        dwell_s);
  }

  // ------------------------------------------------------------------------------------------
  // meshes.example_yard_off, meshes.example_yard: the example's own pipelines at full size.

  void example_yard(bool diffuse) {
    const std::string file = std::string(kConfigs) + (diffuse ? "diffuse-yard-fd-sbr.yaml"
                                                              : "diffuse-yard-fd-sbr-off.yaml");
    const Example example = pipeline_example(file);
    std::string dropped;
    for (const std::string& stage : example.dropped) dropped += " " + stage;
    std::printf("%s: dropped stages:%s; scatter binds %s\n",
                file.c_str(),
                dropped.c_str(),
                mechanisms(example).c_str());
    auto begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(example);
    const double reference_s = seconds_since(begin);
    const Yard yard(216, 383, diffuse);
    Simulator simulator;
    begin = std::chrono::steady_clock::now();
    ok(simulator.setup(yard.config()), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "execute");
    const double dwell_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    agree_bytes(typed, expected, file + " against the Simulator");
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "dwell 1");
    const double second_s = seconds_since(begin);
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record) && record.route == detail::Route::rebuilt,
            "dwell 1 was not rebuilt");
    std::printf(
        "[1, %lld, %lld]: the example's pipeline %.2f s; Simulator setup() %.2f s, "
        "first dwell %.2f s, rebuilt second dwell %.2f s (%s)\n",
        static_cast<long long>(typed.pulses),
        static_cast<long long>(typed.samples),
        reference_s,
        setup_s,
        dwell_s,
        second_s,
        record.reason.c_str());
  }

  // ------------------------------------------------------------------------------------------
  // The spotlight collection of the points and boat examples: 8 pulses at 3 kHz, 10 GHz,
  // a linear platform (entity 7) from the origin along x, blocks of 2; the time domain samples
  // 256 at 10 ns from 6 us, the frequency domain 33 steps about the carrier with the scene
  // reference point (0, 1000, 0) and the delay support +-1 us.

  struct Spot {
    std::vector<std::int64_t> ids = example_ids(8);
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    std::vector<sim::PlainTarget> targets;
    std::vector<sim::Mesh> meshes;
    std::optional<sim::MeshScene> scene;
    bool frequency;
    double step_hz;
    Spot(double speed_m_s, bool fd, double step = 6.25e6) : frequency(fd), step_hz(step) {
      sim::MotionModel line;
      line.velocity_m_s = {speed_m_s, 0.0, 0.0};
      motions = {line};
      sim::Platform platform;
      platform.entity_id = 7;
      platform.motion = 0;
      platforms = {platform};
    }
    Spot(const Spot&) = delete;
    Spot& operator=(const Spot&) = delete;
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::sar;
      value.timing.prf_hz = 3000.0;
      value.timing.pulses = 8;
      value.timing.transmission_ids = ids;
      value.timing.first_window = 1000000;
      value.timing.collection_id = 282195190;
      value.waveform.carrier_hz = 1.0e10;
      value.waveform.peak_power_w = 1.0;
      value.waveform.family = sim::WaveformFamily::lfm;
      if (frequency) {
        value.domain = sim::SampleDomain::frequency;
        value.timing.samples = 33;
        value.waveform.duration_s = 2.0e-6;
        value.waveform.bandwidth_hz = 2.0e8;
        value.sar.scene_reference_m = {0.0, 1000.0, 0.0};
        value.sar.delay_support_s = {-1.0e-6, 1.0e-6};
        value.sar.frequency_step_hz = step_hz;
      } else {
        value.timing.samples = 256;
        value.timing.sample_rate_hz = 1.0e8;
        value.timing.sample_delay_s = 6.0e-6;
        value.waveform.duration_s = 8.0e-7;
        value.waveform.bandwidth_hz = 2.0e7;
      }
      value.platforms = platforms;
      value.motions = motions;
      value.scene.max_targets = static_cast<std::int64_t>(std::max<std::size_t>(targets.size(), 1));
      value.scene.rcs_seed = 1;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.pulses_per_block = 2;
      value.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;
      value.epoch = Epoch{kEpoch};
      value.meshes = meshes;
      value.mesh_scene = scene;
      return value;
    }
    Dwell run() const {
      return run_simulator(config(), [&](Simulator& simulator) {
        if (targets.empty()) return;
        sim::TargetUpdate update;
        update.plain = targets;
        ok(simulator.update_targets(update), simulator, "update_targets");
      });
    }
  };

  sim::PlainTarget plain(std::int64_t id, const Vec3& position, double rcs) {
    sim::PlainTarget target;
    target.id = id;
    target.position_m = position;
    target.rcs_sqm = rcs;
    return target;
  }

  // ------------------------------------------------------------------------------------------
  // meshes.example_points: one target through curf.complex_scene.points against the
  // Simulator's point-target dwell (the scenario has no mesh target list: scene.targets is the
  // same physics).

  void example_points() {
    for (const bool fd : {false, true}) {
      const std::string file =
          std::string(kConfigs) + (fd ? "sar-fd-points.yaml" : "sar-td-points.yaml");
      const Example example = pipeline_example(file);
      Spot spot(50.0, fd);
      spot.targets = {plain(1, {0.0, 1000.0, 0.0}, 1.0)};
      agree_bytes(spot.run(),
                  run_example(example),
                  file + " against the Simulator's point targets");
    }
  }

  // ------------------------------------------------------------------------------------------
  // meshes.example_boat: the boat-and-reflectors pipelines.

  void example_boat() {
    const std::string obj = repository_path("examples/simulation/assets/boat/boat.obj");
    std::printf("the boat: %s\n", obj.c_str());
    for (const bool fd : {false, true})
      for (const bool sbr : {false, true}) {
        const std::string file = std::string(kConfigs) + "boat-and-reflectors-" +
                                 (fd ? "fd" : "td") + "-" + (sbr ? "sbr" : "po") + ".yaml";
        const Example example = pipeline_example(file);
        require(mechanisms(example) == "[points]" &&
                    mechanisms(example, "complex") == "[complex_mechanism]",
                file + ": not the two-stage shape");
        Spot spot(1000.0, fd, 0.8e6);
        spot.targets = {plain(11, {-18.0, 950.0, 0.0}, 20000.0),
                        plain(12, {12.0, 1057.0, 0.0}, 28000.0),
                        plain(13, {-6.0, 1088.0, 0.0}, 33600.0)};
        sim::Mesh boat;
        boat.mesh.obj = obj;
        boat.mesh.id = 1;
        boat.position_m = {0.0, 1000.0, 0.0};
        boat.attitude = {0.7071067811865476, 0.0, 0.0, -0.7071067811865476};
        sim::MeshScattering& s = boat.scattering;
        s.method = sbr ? sim::MeshMethod::sbr : sim::MeshMethod::po;
        s.max_tile_m = 1.17;
        s.shadowing = true;
        if (sbr) {
          s.max_bounces = 2;
          s.max_paths_per_row = 1048576;
          s.discovery.grid = {65536, 2};
        }
        spot.meshes = {boat};
        const auto begin = std::chrono::steady_clock::now();
        const Dwell typed = spot.run();
        const double typed_s = seconds_since(begin);
        agree_bytes(typed, run_example(example), file + " against the Simulator");
        std::printf("%s: Simulator setup() and dwell %.2f s\n", file.c_str(), typed_s);
      }
  }

  // ------------------------------------------------------------------------------------------
  // meshes.variants: procedural meshes against their scenarios.

  std::string id_list(const std::vector<std::int64_t>& ids) {
    std::string text;
    for (const std::int64_t id : ids) text += (text.empty() ? "" : ", ") + std::to_string(id);
    return "[" + text + "]";
  }

  // The spotlight collection as a scenario with `sections` (YAML of top-level sections) added.
  std::string spot_text(bool fd, double speed_m_s, const std::string& sections) {
    std::string text = "curf: {scenario: 1}\nmode: sar\ndomain: " + std::string(fd ? "fd" : "td") +
                       "\nepoch_gps_ns: 1300000000000000000\nplatform: {entity_id: 7, "
                       "velocity_m_s: [" +
                       real(speed_m_s) +
                       ", 0.0, 0.0]}\n"
                       "radar:\n  id: 7\n  collection_id: 282195190\n  first_window: 1000000\n"
                       "  carrier_hz: 1.0e10\n  pulses: 8\n  prf_hz: 3000.0\n";
    text += fd ? "  samples: 33\n  frequency_step_hz: 6.25e6\n"
                 "  waveform: {family: lfm, duration: 2.0e-6, bandwidth: 2.0e8}\n"
               : "  samples: 256\n  sample_rate_hz: 1.0e8\n  sample_delay_s: 6.0e-6\n"
                 "  waveform: {family: lfm, duration: 8.0e-7, bandwidth: 2.0e7}\n";
    text += "  transmission_ids: " + id_list(example_ids(8)) + "\n" + sections;
    text +=
        "processing: {image: {center_m: [0, 1000, 0], nx: 1, ny: 1, dx_m: 1, dy_m: 1, method: "
        "exact" +
        std::string(fd ? ", delay_support_s: [-1.0e-6, 1.0e-6]" : "") + "}}\n";
    text +=
        "output: {dir: simulator-meshes-output}\nexecution: {pulses_per_block: 2, rng: "
        "['0xc5d8c32abc74eca3', '0xfbf577f43cf3541c'], device_budget_bytes: 2147483648}\n";
    return text;
  }

  constexpr double kHalf = 0.7071067811865476;

  // A 2 m plate facing the radar (its normal turned from +z to -y) at (0, 1000, 0), PO.
  sim::Mesh plate_mesh() {
    sim::Mesh mesh;
    mesh.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                               .width_m = 2.0,
                                               .height_m = 2.0,
                                               .subdivisions = 2};
    mesh.mesh.id = 1;
    mesh.position_m = {0.0, 1000.0, 0.0};
    mesh.attitude = {kHalf, kHalf, 0.0, 0.0};
    mesh.scattering.method = sim::MeshMethod::po;
    mesh.scattering.max_tile_m = 0.5;
    return mesh;
  }
  const std::string kPlateYaml =
      "    mesh: {procedural: {shape: plate, width_m: 2.0, height_m: 2.0, subdivisions: 2}, id: "
      "1}\n";
  const std::string kPlatePose =
      "    position_m: [0.0, 1000.0, 0.0]\n    attitude: [0.7071067811865476, "
      "0.7071067811865476, 0.0, 0.0]\n";

  // A 1 m trihedral opening toward the radar (turned half a turn about z) at (3, 1000, 0), SBR.
  sim::Mesh trihedral_mesh() {
    sim::Mesh mesh;
    mesh.mesh.procedural =
        sim::ProceduralMesh{.shape = sim::MeshShape::trihedral, .edge_m = 1.0, .subdivisions = 1};
    mesh.mesh.id = 2;
    mesh.position_m = {3.0, 1000.0, 0.0};
    mesh.attitude = {0.0, 0.0, 0.0, 1.0};
    sim::MeshScattering& s = mesh.scattering;
    s.method = sim::MeshMethod::sbr;
    s.max_tile_m = 0.5;
    s.max_bounces = 3;
    s.max_paths_per_row = 1024;
    s.discovery.grid.launch_nodes = 16384;
    return mesh;
  }
  const std::string kTrihedralYaml =
      "    mesh: {procedural: {shape: trihedral, edge_m: 1.0, subdivisions: 1}, id: 2}\n"
      "    position_m: [3.0, 1000.0, 0.0]\n    attitude: [0.0, 0.0, 0.0, 1.0]\n";
  const std::string kTrihedralSbr =
      "    scattering: {method: sbr, max_tile_m: 0.5, max_bounces: 3, max_paths_per_row: 1024, "
      "discovery: {grid: {launch_nodes: 16384}}}\n";

  struct Variant {
    std::string name;
    bool fd = false;
    double speed_m_s = 50.0;
    std::function<void(Spot&)> typed;
    std::string sections;
    std::string scatter, mesh_scatter;  // the expected mechanisms of the scenario
  };

  void variants() {
    const std::string plate_po =
        "  plate:\n" + kPlateYaml + kPlatePose + "    scattering: {method: po, max_tile_m: 0.5}\n";
    const std::string trihedral_sbr = "  corner:\n" + kTrihedralYaml + kTrihedralSbr;
    const std::vector<Variant> cases{
        {"a PO plate",
         false,
         50.0,
         [](Spot& s) { s.meshes = {plate_mesh()}; },
         "meshes:\n" + plate_po,
         "[mesh_plate_po]",
         "(none)"},
        {"an SBR trihedral",
         false,
         50.0,
         [](Spot& s) { s.meshes = {trihedral_mesh()}; },
         "meshes:\n" + trihedral_sbr,
         "[mesh_corner_sbr]",
         "(none)"},
        {"a PO plate and an SBR trihedral in the frequency domain",
         true,
         50.0,
         [](Spot& s) { s.meshes = {plate_mesh(), trihedral_mesh()}; },
         "meshes:\n" + plate_po + trihedral_sbr,
         "[mesh_plate_po, mesh_corner_sbr]",
         "(none)"},
        {"a body transform",
         false,
         50.0,
         [](Spot& s) {
           sim::Mesh mesh = plate_mesh();
           mesh.body =
               sim::MeshBody{{0.5, 0.25, 0.0}, {0.9950041652780258, 0.0, 0.0, 0.09983341664682815}};
           s.meshes = {mesh};
         },
         "meshes:\n  plate:\n" + kPlateYaml +
             "    body: {rotation_center_m: [0.5, 0.25, 0.0], attitude: [0.9950041652780258, 0.0, "
             "0.0, 0.09983341664682815]}\n" +
             kPlatePose + "    scattering: {method: po, max_tile_m: 0.5}\n",
         "[mesh_plate_po]",
         "(none)"},
        {"a moving plate (linear keys)",
         false,
         50.0,
         [](Spot& s) {
           sim::Mesh mesh = plate_mesh();
           mesh.velocity_m_s = {2.0, -3.0, 0.5};
           s.meshes = {mesh};
         },
         "meshes:\n  plate:\n" + kPlateYaml + kPlatePose +
             "    velocity_m_s: [2.0, -3.0, 0.5]\n    scattering: {method: po, max_tile_m: 0.5}\n",
         "[mesh_plate_po]",
         "(none)"},
        {"a plate on a kinematics body",
         false,
         50.0,
         [](Spot& s) {
           sim::MotionModel body;
           body.kind = sim::MotionKind::track;
           body.track = sim::TrackKind::constant_turn_rate;
           body.position_m = {0.0, 1000.0, 0.0};
           body.heading_rad = 0.5;
           body.speed_m_s = 4.0;
           body.turn_rate_rad_s = 0.2;
           s.motions.push_back(body);
           sim::Mesh mesh = plate_mesh();
           mesh.position_m = {0.0, 0.0, 0.0};
           mesh.attitude = {1.0, 0.0, 0.0, 0.0};
           mesh.body = sim::MeshBody{{0.0, 0.0, 0.0}, {kHalf, kHalf, 0.0, 0.0}};
           mesh.kinematics = 1;
           s.meshes = {mesh};
         },
         "kinematics:\n  boat: {type: track, kind: constant_turn_rate, position_m: [0.0, 1000.0, "
         "0.0], heading_rad: 0.5, speed_m_s: 4.0, turn_rate_rad_s: 0.2}\nmeshes:\n  plate:\n" +
             kPlateYaml +
             "    body: {attitude: [0.7071067811865476, 0.7071067811865476, 0.0, 0.0]}\n"
             "    kinematics: boat\n    scattering: {method: po, max_tile_m: 0.5}\n",
         "[mesh_plate_po]",
         "(none)"},
        {"point targets and two meshes",
         false,
         50.0,
         [](Spot& s) {
           s.targets = {plain(11, {-18.0, 950.0, 0.0}, 25.0), plain(12, {12.0, 1041.0, 0.0}, 35.0)};
           s.meshes = {plate_mesh(), trihedral_mesh()};
         },
         "scene:\n  rcs_seed: 1\n  targets:\n    - {id: 11, position_m: [-18.0, 950.0, 0.0], "
         "rcs_sqm: 25.0, coefficient: [1, 0]}\n    - {id: 12, position_m: [12.0, 1041.0, 0.0], "
         "rcs_sqm: 35.0, coefficient: [1, 0]}\nmeshes:\n" +
             plate_po + trihedral_sbr,
         "[points]",
         "[mesh_plate_po, mesh_corner_sbr]"},
        {"one scene of the plate and the trihedral (mesh_scene)",
         false,
         50.0,
         [](Spot& s) {
           sim::Mesh plate = plate_mesh(), corner = trihedral_mesh();
           plate.scattering = {};
           plate.scattering.method = sim::MeshMethod::scene;
           corner.scattering = {};
           corner.scattering.method = sim::MeshMethod::scene;
           s.meshes = {plate, corner};
           s.scene = sim::MeshScene{};
           s.scene->scattering.max_tile_m = 0.5;
           s.scene->scattering.max_bounces = 3;
           s.scene->scattering.max_paths_per_row = 4096;
           s.scene->scattering.discovery.grid.launch_nodes = 16384;
         },
         "meshes:\n  plate:\n" + kPlateYaml + kPlatePose +
             "    scattering: {method: scene}\n"
             "  corner:\n" +
             kTrihedralYaml +
             "    scattering: {method: scene}\n"
             "mesh_scene: {max_tile_m: 0.5, max_bounces: 3, max_paths_per_row: 4096, discovery: "
             "{grid: {launch_nodes: 16384}}}\n",
         "[mesh_scene]",
         "(none)"},
        {"a sphere and a box in the frequency domain",
         true,
         50.0,
         [](Spot& s) {
           sim::Mesh sphere, box;
           sphere.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::sphere,
                                                        .radius_m = 0.5,
                                                        .refinement = 2};
           sphere.position_m = {-2.0, 1000.0, 0.5};
           sphere.scattering.method = sim::MeshMethod::po;
           sphere.scattering.max_tile_m = 0.25;
           box.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                     .size_x_m = 1.0,
                                                     .size_y_m = 2.0,
                                                     .size_z_m = 0.5};
           box.position_m = {2.0, 1001.0, 0.25};
           box.scattering.method = sim::MeshMethod::po;
           box.scattering.max_tile_m = 0.5;
           box.scattering.shadowing = false;
           box.scattering.max_chunk_entries = 256;
           s.meshes = {sphere, box};
         },
         "meshes:\n  ball:\n    mesh: {procedural: {shape: sphere, radius_m: 0.5, refinement: 2}}\n"
         "    position_m: [-2.0, 1000.0, 0.5]\n    scattering: {method: po, max_tile_m: 0.25}\n"
         "  crate:\n    mesh: {procedural: {shape: box, size_x_m: 1.0, "
         "size_y_m: 2.0, size_z_m: 0.5}}\n    position_m: [2.0, 1001.0, 0.25]\n    scattering: "
         "{method: po, max_tile_m: 0.5, shadowing: false, max_chunk_entries: 256}\n",
         "[mesh_ball_po, mesh_crate_po]",
         "(none)"},
        {"a dihedral in the frequency domain with SBR",
         true,
         50.0,
         [](Spot& s) {
           sim::Mesh dihedral;
           dihedral.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::dihedral,
                                                          .fold_length_m = 1.5,
                                                          .plate_width_m = 1.0,
                                                          .subdivisions = 2};
           dihedral.position_m = {0.0, 1000.0, 0.0};
           dihedral.attitude = {0.0, 0.0, 0.0, 1.0};
           sim::MeshScattering& sc = dihedral.scattering;
           sc.method = sim::MeshMethod::sbr;
           sc.max_tile_m = 0.4;
           sc.max_bounces = 2;
           sc.max_paths_per_row = 512;
           sc.discovery.anchors = 3;
           sc.discovery.grid = {4096, 1};
           sc.discovery.facet_seeds.rays = 4;
           sc.discovery.from_receiver = false;
           s.meshes = {dihedral};
         },
         "meshes:\n  fold:\n    mesh: {procedural: {shape: dihedral, fold_length_m: 1.5, "
         "plate_width_m: 1.0, subdivisions: 2}}\n    position_m: [0.0, 1000.0, 0.0]\n    attitude: "
         "[0.0, 0.0, 0.0, 1.0]\n    scattering: {method: sbr, max_tile_m: 0.4, max_bounces: 2, "
         "max_paths_per_row: 512, discovery: {anchors: 3, grid: {launch_nodes: 4096, "
         "refinement_levels: 1}, facet_seeds: {rays: 4}, from_receiver: false}}\n",
         "[mesh_fold_sbr]",
         "(none)"}};
    for (const Variant& v : cases) {
      Spot spot(v.speed_m_s, v.fd);
      v.typed(spot);
      const Example example = scenario_example(v.name, spot_text(v.fd, v.speed_m_s, v.sections));
      require(
          mechanisms(example) == v.scatter && mechanisms(example, "mesh_scatter") == v.mesh_scatter,
          v.name + ": the scenario binds " + mechanisms(example) + " and " +
              mechanisms(example, "mesh_scatter"));
      const Dwell typed = spot.run();
      require(nontrivial(typed), v.name + ": the dwell is all zero");
      agree_bytes(typed, run_example(example), v.name + " against its scenario");
    }
    std::printf("%zu SAR variants equal their scenarios\n", cases.size());

    // Pulse-Doppler: the same collection from a platform that stands still, with point targets
    // ([points], mesh_scatter), and without them (the mesh in scatter).
    for (const bool targets : {false, true}) {
      Spot spot(0.0, false);
      spot.meshes = {plate_mesh(), trihedral_mesh()};
      if (targets) spot.targets = {plain(11, {-18.0, 950.0, 0.0}, 25.0)};
      sim::SimulatorConfig config = spot.config();
      config.mode = sim::Mode::pulse_doppler;
      std::string text =
          spot_text(false,
                    0.0,
                    std::string(targets ? "scene:\n  rcs_seed: 1\n  targets:\n    - "
                                          "{id: 11, position_m: [-18.0, 950.0, "
                                          "0.0], rcs_sqm: 25.0, coefficient: [1, 0]}\n"
                                        : "") +
                        "meshes:\n" + plate_po + trihedral_sbr);
      text = replaced(text, "mode: sar", "mode: pd");
      text = text.substr(0, text.find("processing:")) + text.substr(text.find("output:"));
      const std::string label =
          std::string("pulse-Doppler, ") + (targets ? "with a point target" : "meshes alone");
      const Example example = scenario_example(label, text);
      require(mechanisms(example) == (targets ? "[points]" : "[mesh_plate_po, mesh_corner_sbr]"),
              label + ": the scenario binds " + mechanisms(example));
      const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
        if (spot.targets.empty()) return;
        sim::TargetUpdate update;
        update.plain = spot.targets;
        ok(simulator.update_targets(update), simulator, "update_targets");
      });
      agree_bytes(typed, run_example(example), label + " against its scenario");
    }

    // FMCW at 77 GHz: a 20 cm plate 30 m away, PO.
    {
      sim::SimulatorConfig config;
      config.mode = sim::Mode::fmcw;
      config.timing.prf_hz = 20000.0;
      config.timing.pulses = 8;
      config.timing.samples = 64;
      config.timing.sample_rate_hz = 4.0e6;
      config.timing.sample_delay_s = 1.0e-6;
      config.timing.collection_id = 7;
      config.waveform.carrier_hz = 77.0e9;
      config.ramp.duration_s = 2.0e-5;
      config.ramp.slope_hz_per_s = 3.0e12;
      config.epoch = Epoch{1400000000000000000};
      config.advanced.device_memory_budget_bytes = std::int64_t{1} << 30;
      sim::Mesh mesh;
      mesh.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                                 .width_m = 0.2,
                                                 .height_m = 0.2,
                                                 .subdivisions = 4};
      mesh.position_m = {0.0, 30.0, 0.0};
      mesh.attitude = {kHalf, kHalf, 0.0, 0.0};
      mesh.scattering.method = sim::MeshMethod::po;
      mesh.scattering.max_tile_m = 0.05;
      const std::vector<sim::Mesh> meshes{mesh};
      config.meshes = meshes;
      const std::string text =
          "curf: {scenario: 1}\nmode: fmcw\nepoch_gps_ns: 1400000000000000000\n"
          "radar:\n  collection_id: 7\n  carrier_hz: 77.0e9\n  pulses: 8\n  prf_hz: 20000\n"
          "  samples: 64\n  sample_rate_hz: 4.0e6\n  sample_delay_s: 1.0e-6\n"
          "  ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12}\n"
          "meshes:\n  plate:\n    mesh: {procedural: {shape: plate, width_m: 0.2, height_m: 0.2, "
          "subdivisions: 4}}\n    position_m: [0.0, 30.0, 0.0]\n    attitude: [0.7071067811865476, "
          "0.7071067811865476, 0.0, 0.0]\n    scattering: {method: po, max_tile_m: 0.05}\n"
          "output: {dir: simulator-meshes-output}\nexecution: {device_budget_bytes: 1073741824}\n";
      const Example example = example_from_scenario_text("FMCW", text);
      const Dwell typed = run_simulator(config);
      require(nontrivial(typed), "FMCW: the dwell is all zero");
      agree_bytes(typed, run_example(example), "FMCW with a PO plate against its scenario");
    }
  }

  // ------------------------------------------------------------------------------------------
  // meshes.terrain and meshes.sea: the terrain and sea references of simulator.terrain and
  // simulator.sea (tests/simulator/terrain_rural_64m.yaml, sea_x_ss3_32m.yaml) with objects,
  // meshes and hulls.

  sim::AntennaPattern polarized_v() {
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::polarized;
    pattern.family = sim::PatternFamily::isotropic;
    pattern.power_gain = 1.0;
    pattern.polarization.kind = sim::PolarizationKind::v;
    return pattern;
  }

  // The SAR collection of a reference scenario with a linear platform model, polarized V
  // isotropic antennas and the examples' run key.
  struct Collection {
    std::int64_t pulses = 0, steps = 0, block = 16;
    double prf_hz = 0, step_hz = 0, carrier_hz = 9.65e9, duration_s = 1.0e-5, bandwidth_hz = 0;
    Vec3 start{}, srp{};
    double speed_m_s = 0;
    std::array<double, 2> support{};
    std::int64_t device_budget = 0, pinned_budget = 0, host_budget = 0;
    std::vector<std::int64_t> ids;
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    void finish() {
      ids = example_ids(pulses);
      sim::MotionModel line;
      line.position_m = start;
      line.velocity_m_s = {speed_m_s, 0.0, 0.0};
      motions = {line};
      sim::Platform platform;
      platform.entity_id = 7;
      platform.motion = 0;
      platforms = {platform};
    }
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::sar;
      value.domain = sim::SampleDomain::frequency;
      value.timing.prf_hz = prf_hz;
      value.timing.pulses = pulses;
      value.timing.samples = steps;
      value.timing.transmission_ids = ids;
      value.timing.first_window = 1000000;
      value.timing.collection_id = 282195190;
      value.waveform.carrier_hz = carrier_hz;
      value.waveform.peak_power_w = 1.0;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = duration_s;
      value.waveform.bandwidth_hz = bandwidth_hz;
      value.antenna.transmit = value.antenna.receive = polarized_v();
      value.platforms = platforms;
      value.motions = motions;
      value.scene.rcs_seed = 1;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.device_memory_budget_bytes = device_budget;
      value.advanced.pinned_budget_bytes = pinned_budget;
      value.advanced.host_budget_bytes = host_budget;
      value.advanced.pulses_per_block = block;
      value.epoch = Epoch{kEpoch};
      value.sar.scene_reference_m = srp;
      value.sar.delay_support_s = support;
      value.sar.frequency_step_hz = step_hz;
      return value;
    }
  };

  Collection rural_collection() {
    Collection c;
    c.pulses = 80;
    c.steps = 153;
    c.prf_hz = 64.09501640857063;
    c.step_hz = 986159.4013157894;
    c.bandwidth_hz = 164885851.9;
    c.start = {-73.95270748953547, -5999.999999999999, 6000.0};
    c.speed_m_s = 120.0;
    c.support = {-4.980785003372436e-07, 3.103583192651855e-07};
    c.device_budget = 32000000000;
    c.pinned_budget = 1073741824;
    c.host_budget = 8589934592;
    c.finish();
    return c;
  }

  sim::Terrain rural_terrain() {
    sim::Terrain terrain;
    terrain.surface.seed = 5101;
    terrain.surface.origin_m = {-64.0, -64.0};
    terrain.surface.extent_m = {128.0, 128.0};
    terrain.surface.spacing_m = 0.5;
    terrain.surface.preset = sim::SurfacePreset::flat_farmland;
    terrain.surface.templates.crown_scale = 1.8;
    terrain.clutter.seed = 5;
    terrain.clutter.region = {{-32.0, -32.0}, {64.0, 64.0}};
    terrain.clutter.canopy_layers = 6;
    terrain.clutter.wind_mps = 4.0;
    terrain.clutter.max_block_rows = 16;
    return terrain;
  }

  void terrain() {
    const std::string base = read_file(repository_path("tests/simulator/terrain_rural_64m.yaml"));
    const Collection rural = rural_collection();
    const std::string building = repository_path("tests/terrain/meshes/building.obj");
    const std::vector<sim::TerrainObject> objects{
        {{0.0, 8.0}, 30.0, sim::ObjectMode::upright, {16.0, 10.0}, 8.0, std::nullopt, true},
        {{-20.0, -18.0}, std::nullopt, sim::ObjectMode::conform, {6.0, 4.0}, 3.0, -0.5, true}};
    const std::string objects_yaml =
        "  objects:\n    shed: {position_m: [0.0, 8.0], heading_deg: 30.0, mode: upright, "
        "footprint_m: [16.0, 10.0], height_m: 8.0}\n    stack: {position_m: [-20.0, -18.0], mode: "
        "conform, footprint_m: [6.0, 4.0], height_m: 3.0, base_offset_m: -0.5}\n";
    sim::Mesh mesh;
    mesh.mesh.obj = building;
    mesh.mesh.id = 4;
    mesh.placement = 0;
    mesh.terrain_shadow = true;
    mesh.scattering.method = sim::MeshMethod::po;
    mesh.scattering.max_tile_m = 1.0;
    const std::string mesh_yaml =
        "meshes:\n  building:\n    mesh: {obj: tests/terrain/meshes/building.obj, id: 4}\n"
        "    placement: shed\n    terrain_shadow: true\n    scattering: {method: po, max_tile_m: "
        "1.0}\n";
    struct Case {
      std::string name;
      bool mesh, shadow;
      std::string text;
      std::string scatter, mesh_scatter;
    };
    const std::vector<Case> cases{
        {"two terrain objects that shadow the clutter",
         false,
         false,
         base + objects_yaml,
         "[terrain_clutter]",
         "(none)"},
        {"a PO mesh on an object, shading the clutter",
         true,
         true,
         base + objects_yaml + mesh_yaml,
         "[terrain_clutter]",
         "[mesh_building_po]"},
        {"a PO mesh on an object, without mesh shadows",
         true,
         false,
         base + objects_yaml + replaced(mesh_yaml, "    terrain_shadow: true\n", ""),
         "[terrain_clutter]",
         "[mesh_building_po]"}};
    std::optional<Dwell> shaded, unshaded;
    for (const Case& c : cases) {
      const Example example = scenario_example(c.name, c.text);
      require(
          mechanisms(example) == c.scatter && mechanisms(example, "mesh_scatter") == c.mesh_scatter,
          c.name + ": the scenario binds " + mechanisms(example) + " and " +
              mechanisms(example, "mesh_scatter"));
      sim::SimulatorConfig config = rural.config();
      sim::Terrain terrain = rural_terrain();
      terrain.objects = objects;
      config.terrain = terrain;
      sim::Mesh placed = mesh;
      placed.terrain_shadow = c.shadow;
      const std::vector<sim::Mesh> meshes{placed};
      if (c.mesh) config.meshes = meshes;
      const auto begin = std::chrono::steady_clock::now();
      const Dwell typed = run_simulator(config);
      const double typed_s = seconds_since(begin);
      agree_bytes(typed, run_example(example), c.name + " against its scenario");
      std::printf("%s: Simulator setup() and dwell %.2f s\n", c.name.c_str(), typed_s);
      if (c.mesh) (c.shadow ? shaded : unshaded) = typed;
    }
    require(shaded && unshaded && shaded->iq != unshaded->iq,
            "the mesh's shadow on the terrain clutter changes nothing");
  }

  Collection sea_collection() {
    Collection c;
    c.pulses = 64;
    c.steps = 281;
    c.prf_hz = 94.92347542178521;
    c.step_hz = 1213346.1791552044;
    c.bandwidth_hz = 373710623.179803;
    c.start = {-49.77693851815711, 0.0, 4000.0};
    c.speed_m_s = 150.0;
    c.srp = {0.0, 2800.830152838839, 0.0};
    c.support = {-3.288692654972378e-07, 3.2944955154893753e-07};
    c.device_budget = 60000000000;
    c.pinned_budget = 268435456;
    c.host_budget = 1073741824;
    c.finish();
    return c;
  }

  sim::Sea reference_sea() {
    sim::Sea sea;
    sim::OceanSurface& s = sea.surface;
    s.seed = 7;
    s.sea_state = 3;
    s.direction_deg = 270.0;
    s.current_mps = std::array<double, 2>{0.0, 0.0};
    s.choppiness = 1.0;
    s.mean_level_m = 0.0;
    s.region.center_m = std::array<double, 2>{0.0, 2800.830152838839};
    s.region.extent_m = std::array<double, 2>{160.0, 160.0};
    s.region.spacing_m = 0.5;
    s.second_order = {true, 8};
    sim::SeaClutter& c = sea.clutter.emplace();
    c.seed = 3;
    c.region = {{-16.0, 2784.830152838839}, {32.0, 32.0}};
    c.patch_spacing_m = 1.0;
    return sea;
  }

  void sea() {
    const std::string base = read_file(repository_path("tests/simulator/sea_x_ss3_32m.yaml"));
    const Collection collection = sea_collection();
    // A closed 12 m x 4 m x 3 m box riding the sea at the scene reference point, its bow along x.
    sim::Mesh hull;
    hull.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                               .size_x_m = 12.0,
                                               .size_y_m = 4.0,
                                               .size_z_m = 3.0};
    hull.mesh.id = 9;
    hull.position_m = {0.0, 2800.830152838839, 0.5};
    const std::string hull_yaml =
        "  hulls: [hull]\nmeshes:\n  hull:\n    mesh: {procedural: {shape: box, size_x_m: 12.0, "
        "size_y_m: 4.0, size_z_m: 3.0}, id: 9}\n    position_m: [0.0, 2800.830152838839, 0.5]\n";
    const Dwell open_sea = run_simulator([&] {
      sim::SimulatorConfig config = collection.config();
      config.sea = reference_sea();
      return config;
    }());
    for (const bool scatters : {false, true}) {
      const std::string name =
          scatters ? "a hull that also scatters (PO)" : "a hull that does not scatter";
      const std::string text =
          base + hull_yaml + (scatters ? "    scattering: {method: po, max_tile_m: 0.5}\n" : "");
      const Example example = scenario_example(name, text);
      require(mechanisms(example, "sea_scatter") == "[ocean]" &&
                  mechanisms(example, "mesh_scatter") == (scatters ? "[mesh_hull_po]" : "(none)"),
              name + ": the scenario binds " + mechanisms(example, "sea_scatter") + " and " +
                  mechanisms(example, "mesh_scatter"));
      sim::SimulatorConfig config = collection.config();
      sim::Sea sea = reference_sea();
      const std::vector<std::size_t> hulls{0};
      sea.hulls = hulls;
      config.sea = sea;
      sim::Mesh mesh = hull;
      if (scatters) {
        mesh.scattering.method = sim::MeshMethod::po;
        mesh.scattering.max_tile_m = 0.5;
      }
      const std::vector<sim::Mesh> meshes{mesh};
      config.meshes = meshes;
      const Dwell typed = run_simulator(config);
      agree_bytes(typed, run_example(example), name + " against its scenario");
      require(typed.iq != open_sea.iq, name + ": the hull changes nothing");
    }
  }

  // ------------------------------------------------------------------------------------------
  // meshes.dwells

  std::set<std::uint64_t> sample_values(const Dwell& dwell) {
    std::set<std::uint64_t> values;
    for (std::size_t i = 0; i + 8 <= dwell.iq.size(); i += 8) {
      std::uint64_t value = 0;
      std::memcpy(&value, dwell.iq.data() + i, 8);
      values.insert(value);
    }
    return values;
  }

  // Pulse-Doppler from 500 m above the origin: a 2 m PO plate moving at (2, -3, 0.5) m/s near
  // (0, 1000, 0) and the diffuse yard (SBR, diffuse on) standing still near (60, 1100, 0).
  constexpr const char* kPdDwell = R"(curf: {scenario: 1}
mode: pd
epoch_gps_ns: EPOCH
platform: {entity_id: 7, position_m: [0.0, 0.0, 500.0]}
radar:
  id: 7
  collection_id: COLLECTION
  carrier_hz: 1.0e10
  pulses: 16
  prf_hz: 2000.0
  samples: 256
  sample_rate_hz: 1.0e8
  sample_delay_s: 6.0e-6
  waveform: {family: lfm, duration: 8.0e-7, bandwidth: 2.0e7}
  receiver: {noise: {}}
meshes:
  plate:
    mesh: {procedural: {shape: plate, width_m: 2.0, height_m: 2.0, subdivisions: 2}, id: 1}
    position_m: [0.0, 1000.0, 0.0]
    velocity_m_s: [2.0, -3.0, 0.5]
    attitude: [0.7071067811865476, 0.7071067811865476, 0.0, 0.0]
    scattering: {method: po, max_tile_m: 0.5}
  yard:
    mesh: {obj: OBJ, id: 2, materials: MATERIALS, material_map: MAP}
    position_m: [60.0, 1100.0, 0.0]
    scattering: {method: sbr, max_tile_m: 3.01, max_bounces: 2, max_paths_per_row: 65536,
                 diffuse: {enabled: true, density_per_m2: 16.0, seed: 1}}
output: {dir: simulator-meshes-output}
execution: {pulses_per_block: 8, device_budget_bytes: 2147483648, rng: ['0xc5d8c32abc74eca3',
            '0xfbf577f43cf3541c']}
)";

  struct PdDwells {
    std::string obj, materials, map;
    std::vector<sim::Mesh> meshes;
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    explicit PdDwells(const std::string& directory) {
      sim::MotionModel mast;
      mast.position_m = {0.0, 0.0, 500.0};
      motions = {mast};
      sim::Platform platform;
      platform.entity_id = 7;
      platform.motion = 0;
      platforms = {platform};
      obj = directory + "/diffuse-yard.obj";
      materials = directory + "/materials.json";
      map = directory + "/material_map.json";
      sim::Mesh plate = plate_mesh();
      plate.velocity_m_s = {2.0, -3.0, 0.5};
      sim::Mesh yard;
      yard.mesh.obj = obj;
      yard.mesh.id = 2;
      yard.mesh.materials = materials;
      yard.mesh.material_map = map;
      yard.position_m = {60.0, 1100.0, 0.0};
      sim::MeshScattering& s = yard.scattering;
      s.method = sim::MeshMethod::sbr;
      s.max_tile_m = 3.01;
      s.max_bounces = 2;
      s.max_paths_per_row = 65536;
      s.diffuse = {true, 16.0, 1};
      meshes = {plate, yard};
    }
    PdDwells(const PdDwells&) = delete;
    PdDwells& operator=(const PdDwells&) = delete;
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.timing.prf_hz = 2000.0;
      value.timing.pulses = 16;
      value.timing.samples = 256;
      value.timing.sample_rate_hz = 1.0e8;
      value.timing.sample_delay_s = 6.0e-6;
      value.waveform.carrier_hz = 1.0e10;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 8.0e-7;
      value.waveform.bandwidth_hz = 2.0e7;
      value.receiver.noise = sim::Noise{};
      value.platforms = platforms;
      value.motions = motions;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.pulses_per_block = 8;
      value.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;
      value.epoch = Epoch{kEpoch};
      value.meshes = meshes;
      return value;
    }
    std::string text(std::int64_t epoch, std::int64_t collection) const {
      std::string value = kPdDwell;
      value = replaced(value, "EPOCH", std::to_string(epoch));
      value = replaced(value, "COLLECTION", std::to_string(collection));
      value = replaced(value, "OBJ", obj);
      value = replaced(value, "MATERIALS", materials);
      return replaced(value, "MAP", map);
    }
  };

  // A fresh directory below the working directory with copies of the yard's files.
  std::string yard_copy(const std::string& name) {
    const std::filesystem::path directory = std::filesystem::absolute(name);
    std::filesystem::remove_all(directory);
    std::filesystem::create_directories(directory);
    for (const char* file : {"diffuse-yard.obj", "materials.json", "material_map.json"})
      std::filesystem::copy_file(repository_path(std::string(kAssets) + file), directory / file);
    return directory.string();
  }

  void dwells() {
    const char* reason =
        "the complex-scene models of a mesh other than a scatterer table cannot restart for a "
        "next collection";
    const PdDwells pd(yard_copy("simulator-meshes-dwells"));
    const sim::SimulatorConfig config = pd.config();
    // Three dwells, the first at config.epoch; the platform pulse-Doppler pipeline would re-arm,
    // the meshes cannot.
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, "setup");
    std::printf("setup() %.2f s\n", seconds_since(begin));
    std::vector<Dwell> runs;
    for (std::int64_t k = 0; k < 3; ++k) {
      begin = std::chrono::steady_clock::now();
      ok(simulator.execute(), simulator, "dwell " + std::to_string(k));
      const double dwell_s = seconds_since(begin);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      std::printf("dwell %lld: %.2f s, %s (%s)\n",
                  static_cast<long long>(k),
                  dwell_s,
                  record.route == detail::Route::rebuilt ? "rebuilt" : "prepared",
                  record.reason.c_str());
      require(k == 0 ? record.route == detail::Route::prepared
                     : record.route == detail::Route::rebuilt && record.reason == reason,
              "dwell " + std::to_string(k) + " took another route (\"" + record.reason + "\")");
      runs.push_back(typed_dwell(simulator));
    }
    // Dwell k against the scenario configured for it: its epoch and collection, the IDs moved
    // by k x 16 and the plate's motion referenced to the first dwell's start.
    const std::int64_t origin = runs[0].start.gps_ns;
    for (std::int64_t k = 0; k < 3; ++k) {
      const Dwell& dwell = runs[static_cast<std::size_t>(k)];
      const std::string label = "pulse-Doppler dwell " + std::to_string(k);
      const auto reference = [&](bool pin) {
        Example example = scenario_example(label, pd.text(dwell.start.gps_ns, 1 + k));
        if (k > 0) set_param(example, "timeline", "transmission_id_offset", ParamTree(k * 16));
        if (pin)
          set_param(example, "mesh_plate_motion", "reference_epoch_gps_ns", ParamTree(origin));
        return run_example(example, kEpoch);
      };
      agree_bytes(dwell, reference(true), label + " against its scenario");
      if (k == 1)
        require(compare(dwell, reference(false)).agreement == Agreement::none,
                label +
                    ": its scenario with the plate's motion restarted agrees too (negative "
                    "control)");
    }
    std::set<std::uint64_t> seen;
    std::size_t repeated = 0;
    for (const Dwell& dwell : runs) {
      const std::set<std::uint64_t> values = sample_values(dwell);
      for (const std::uint64_t value : values) repeated += seen.count(value);
      seen.insert(values.begin(), values.end());
    }
    require(runs[0].noise_power > 0 && repeated == 0,
            std::to_string(repeated) + " noisy sample values repeat across the dwells");

    // What repeats: without noise, the yard alone and everything standing still, every dwell is
    // the first again (the tiling, the diffuse points and their draws, the discovered paths).
    {
      sim::SimulatorConfig still = config;
      still.receiver.noise.reset();
      const std::vector<sim::Mesh> yard_only{pd.meshes[1]};
      still.meshes = yard_only;
      Simulator again;
      ok(again.setup(still), again, "setup (still)");
      ok(again.execute(), again, "still dwell 0");
      const Dwell first = typed_dwell(again);
      require(nontrivial(first), "the still yard's dwell is all zero");
      for (int k = 1; k < 3; ++k) {
        ok(again.execute(), again, "still dwell " + std::to_string(k));
        require(typed_dwell(again).iq == first.iq,
                "the still yard's dwell " + std::to_string(k) + " differs from dwell 0");
      }
    }
    std::printf(
        "3 rebuilt dwells equal their scenarios with the plate's motion continued; no "
        "noisy value repeats; a still yard repeats byte for byte\n");

    // A mesh file changed between dwells is refused before anything runs; restored (content and
    // time), the next dwell runs.
    {
      const std::filesystem::path file = pd.obj;
      const std::string kept = read_file(file.string());
      const std::filesystem::file_time_type time = std::filesystem::last_write_time(file);
      {
        std::ofstream out(file, std::ios::app);
        out << "# changed\n";
      }
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "meshes[1].mesh.obj",
             "a changed OBJ file");
      {
        std::ofstream out(file, std::ios::trunc | std::ios::binary);
        out << kept;
      }
      std::filesystem::last_write_time(file, time);
      ok(simulator.execute(), simulator, "the dwell after the file was restored");
      std::filesystem::remove(pd.materials);
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "meshes[1].mesh.materials",
             "a removed materials file");
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "meshes[1].mesh.materials",
             "setup() with a missing materials file");
    }
    std::filesystem::remove_all(std::filesystem::path(pd.obj).parent_path());
  }

  // ------------------------------------------------------------------------------------------
  // meshes.refusals

  struct Refusal {
    std::string name;
    std::function<void(sim::SimulatorConfig&, std::vector<sim::Mesh>&)> change;
    StatusCode code;
    std::string path;
    bool at_execute = false;  // refused by execute() after setup() took it
  };

  void refusals() {
    Simulator simulator;
    if (!detail::complex_scene_available()) {
      // A build without the complex scene: every mesh field is not_supported, terrain objects
      // still run.
      Spot spot(50.0, false);
      spot.meshes = {plate_mesh()};
      expect(simulator.setup(spot.config()),
             StatusCode::not_supported,
             simulator,
             "meshes",
             "a mesh without the complex scene");
      const Spot still(50.0, false);
      sim::SimulatorConfig scene_only = still.config();
      scene_only.mesh_scene = sim::MeshScene{};
      expect(simulator.setup(scene_only),
             StatusCode::not_supported,
             simulator,
             "mesh_scene",
             "mesh_scene without the complex scene");
      const Collection collection = sea_collection();
      sim::SimulatorConfig hulled = collection.config();
      sim::Sea sea = reference_sea();
      const std::vector<std::size_t> hulls{0};
      sea.hulls = hulls;
      hulled.sea = sea;
      expect(simulator.setup(hulled),
             StatusCode::not_supported,
             simulator,
             "sea.hulls",
             "a hull without the complex scene");
      const Collection rural = rural_collection();
      sim::SimulatorConfig objects = rural.config();
      sim::Terrain terrain = rural_terrain();
      const std::vector<sim::TerrainObject> placed{
          {{0.0, 8.0}, 30.0, sim::ObjectMode::upright, {16.0, 10.0}, 8.0, std::nullopt, true}};
      terrain.objects = placed;
      objects.terrain = terrain;
      ok(simulator.setup(objects), simulator, "terrain objects without the complex scene");
      ok(simulator.execute(), simulator, "a terrain-object dwell without the complex scene");
      std::printf(
          "without the complex scene: meshes, mesh_scene and hulls refused with "
          "not_supported; terrain objects run\n");
      return;
    }
    const std::string bad_obj = std::filesystem::absolute("simulator-meshes-bad.obj").string();
    {
      std::ofstream out(bad_obj);
      out << "v 0 0 0\nv 1 0 0\nf 1 2 7\n";
    }
    const std::string yard_obj = repository_path(std::string(kAssets) + "diffuse-yard.obj");
    const std::string yard_materials = repository_path(std::string(kAssets) + "materials.json");
    const auto first = [](std::vector<sim::Mesh>& m) -> sim::Mesh& { return m.front(); };
    const std::vector<Refusal> cases{
        // One co-polarized mesh amplitude, derived from the antennas: H/H, V/V or scalar only.
        {"H transmit and V receive with a mesh",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>&) {
           c.antenna.transmit = polarized_v();
           c.antenna.transmit.polarization.kind = sim::PolarizationKind::h;
           c.antenna.receive = polarized_v();
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering"},
        {"circular antennas with a mesh",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>&) {
           c.antenna.transmit = polarized_v();
           c.antenna.transmit.polarization.kind = sim::PolarizationKind::rhc;
           c.antenna.receive = c.antenna.transmit;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering"},
        {"a position that is not finite",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) { first(m).position_m[1] = NAN; },
         StatusCode::invalid_argument,
         "meshes[0].position_m"},
        {"a velocity above the speed of light",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) { first(m).velocity_m_s[0] = 4e8; },
         StatusCode::invalid_argument,
         "meshes[0].velocity_m_s"},
        {"a shape that is not an enumerator",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).mesh.procedural->shape = static_cast<sim::MeshShape>(9);
         },
         StatusCode::invalid_argument,
         "meshes[0].mesh.procedural.shape"},
        {"a procedural size of 0",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).mesh.procedural->width_m = 0;
         },
         StatusCode::invalid_argument,
         "meshes[0].mesh.procedural"},
        {"both an OBJ file and a procedural shape",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) { first(m).mesh.obj = yard_obj; },
         StatusCode::invalid_argument,
         "meshes[0].mesh"},
        {"neither an OBJ file nor a procedural shape",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).mesh.procedural.reset();
         },
         StatusCode::invalid_argument,
         "meshes[0].mesh"},
        {"a missing OBJ file",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).mesh.procedural.reset();
           first(m).mesh.obj = "simulator-meshes-no-such.obj";
         },
         StatusCode::invalid_argument,
         "meshes[0].mesh.obj"},
        {"a malformed OBJ file",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).mesh.procedural.reset();
           first(m).mesh.obj = bad_obj;
         },
         StatusCode::invalid_argument,
         "meshes[0].mesh.obj"},
        {"a material map without materials",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).mesh.material_map = yard_materials;
         },
         StatusCode::invalid_argument,
         "meshes[0].mesh.material_map"},
        {"a material frequency without materials",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).mesh.material_frequency_hz = 1e10;
         },
         StatusCode::invalid_argument,
         "meshes[0].mesh.material_frequency_hz"},
        {"a body attitude far from unit norm",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).body = sim::MeshBody{{0, 0, 0}, {2.0, 0.0, 0.0, 0.0}};
         },
         StatusCode::invalid_argument,
         "meshes[0].body.attitude"},
        {"a motion model and a terrain object",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).kinematics = 0;
           first(m).placement = 0;
         },
         StatusCode::invalid_argument,
         "meshes[0].placement"},
        {"a motion model with the linear keys set",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) { first(m).kinematics = 0; },
         StatusCode::invalid_argument,
         "meshes[0].position_m"},
        {"a motion model out of range",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).position_m = {0, 0, 0};
           first(m).attitude = {1, 0, 0, 0};
           first(m).kinematics = 5;
         },
         StatusCode::invalid_argument,
         "meshes[0].kinematics"},
        {"a terrain object without terrain",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).position_m = {0, 0, 0};
           first(m).attitude = {1, 0, 0, 0};
           first(m).placement = 0;
         },
         StatusCode::invalid_argument,
         "meshes[0].placement"},
        {"a terrain shadow without a placement",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) { first(m).terrain_shadow = true; },
         StatusCode::invalid_argument,
         "meshes[0].terrain_shadow"},
        {"a mesh that neither scatters nor hides",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).scattering.method = sim::MeshMethod::none;
         },
         StatusCode::invalid_argument,
         "meshes[0]"},
        {"method scene without mesh_scene",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).scattering.method = sim::MeshMethod::scene;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.method"},
        {"mesh_scene without a scene mesh",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>&) {
           c.mesh_scene = sim::MeshScene{};
           c.mesh_scene->scattering.max_tile_m = 0.5;
           c.mesh_scene->scattering.max_paths_per_row = 64;
         },
         StatusCode::invalid_argument,
         "mesh_scene"},
        {"mesh_scene on the terrain without terrain",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>& m) {
           first(m).scattering = {};
           first(m).scattering.method = sim::MeshMethod::scene;
           c.mesh_scene = sim::MeshScene{};
           c.mesh_scene->surface = sim::MeshSurface::terrain;
           c.mesh_scene->scattering.max_tile_m = 0.5;
         },
         StatusCode::invalid_argument,
         "mesh_scene.surface"},
        {"a surface patch without a surface",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>& m) {
           first(m).scattering = {};
           first(m).scattering.method = sim::MeshMethod::scene;
           c.mesh_scene = sim::MeshScene{};
           c.mesh_scene->scattering.max_tile_m = 0.5;
           c.mesh_scene->scattering.max_paths_per_row = 64;
           c.mesh_scene->surface_patch.spacing_m = 0.5;
         },
         StatusCode::invalid_argument,
         "mesh_scene.surface_patch"},
        {"a scene anchor interval of 0",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>& m) {
           first(m).scattering = {};
           first(m).scattering.method = sim::MeshMethod::scene;
           c.mesh_scene = sim::MeshScene{};
           c.mesh_scene->scattering.max_tile_m = 0.5;
           c.mesh_scene->scattering.max_paths_per_row = 64;
           c.mesh_scene->anchor_max_s = 0.0;
         },
         StatusCode::invalid_argument,
         "mesh_scene.anchor_max_s"},
        {"a tile size of 0",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).scattering.max_tile_m = 0;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.max_tile_m"},
        {"a chunk that is not a power of two",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).scattering.max_chunk_entries = 1000;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.max_chunk_entries"},
        {"an SBR control with PO",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).scattering.max_bounces = 3;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering"},
        {"nine bounces",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m) = trihedral_mesh();
           first(m).scattering.max_bounces = 9;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.max_bounces"},
        {"anchors and a coverage angle",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m) = trihedral_mesh();
           first(m).scattering.discovery.anchors = 3;
           first(m).scattering.discovery.coverage_rad = 0.01;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.discovery"},
        {"ten launch nodes",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m) = trihedral_mesh();
           first(m).scattering.discovery.grid.launch_nodes = 10;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.discovery.grid.launch_nodes"},
        {"a diffuse density of 0",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m).scattering.diffuse.density_per_m2 = 0.0;
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.diffuse.density_per_m2"},
        {"SBR without path slots",
         [&](sim::SimulatorConfig&, std::vector<sim::Mesh>& m) {
           first(m) = trihedral_mesh();
           first(m).scattering.max_paths_per_row.reset();
         },
         StatusCode::invalid_argument,
         "meshes[0].scattering.max_paths_per_row"},
        {"history pulses",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>&) {
           c.mode = sim::Mode::pulse_doppler;
           c.timing.history_pulses = 1;
           c.advanced.pulses_per_block = 0;
         },
         StatusCode::invalid_argument,
         "timing.history_pulses"},
        {"two platforms",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>&) {
           static std::vector<sim::Platform> two(2);
           two[0].entity_id = 7;
           two[0].role = sim::PlatformRole::transmitter;
           two[1].entity_id = 8;
           two[1].role = sim::PlatformRole::receiver;
           c.mode = sim::Mode::pulse_doppler;
           c.platforms = two;
           c.motions = {};
         },
         StatusCode::not_supported,
         "meshes"},
        {"a device budget the meshes do not fit",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>& m) {
           first(m) = trihedral_mesh();
           first(m).scattering.max_paths_per_row = 1 << 24;
           c.advanced.device_memory_budget_bytes = std::int64_t{1} << 24;
         },
         StatusCode::work_limit,
         "advanced.device_memory_budget_bytes"},
        {"the radar inside the plate's sphere",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>& m) {
           static std::vector<sim::MotionModel> still(1);
           c.motions = still;
           first(m).position_m = {0.0, 0.5, 0.0};
         },
         StatusCode::invalid_argument,
         "meshes[0]",
         true},
        {"the plate's sphere outside the delay support",
         [&](sim::SimulatorConfig& c, std::vector<sim::Mesh>& m) {
           c.domain = sim::SampleDomain::frequency;
           c.timing.samples = 33;
           c.timing.sample_rate_hz = 0.0;
           c.timing.sample_delay_s = 0.0;
           c.waveform.duration_s = 2.0e-6;
           c.waveform.bandwidth_hz = 2.0e8;
           c.sar.scene_reference_m = {0.0, 1000.0, 0.0};
           c.sar.delay_support_s = {-1.0e-6, 1.0e-6};
           c.sar.frequency_step_hz = 6.25e6;
           first(m).position_m = {0.0, 1400.0, 0.0};
         },
         StatusCode::invalid_argument,
         "meshes[0]",
         true}};
    Spot spot(50.0, false);
    spot.meshes = {plate_mesh()};
    const sim::SimulatorConfig good = spot.config();
    for (const Refusal& r : cases) {
      sim::SimulatorConfig config = spot.config();
      std::vector<sim::Mesh> meshes = spot.meshes;
      r.change(config, meshes);
      config.meshes = meshes;
      Status status = simulator.setup(config);
      if (r.at_execute) {
        ok(status, simulator, r.name + ": setup");
        status = simulator.execute();
      }
      expect(status, r.code, simulator, r.path, r.name);
      std::printf("%s: %s: %s\n",
                  r.name.c_str(),
                  simulator.last_error().path,
                  simulator.last_error().message);
      ok(simulator.setup(good), simulator, r.name + ": setup after the refusal");
      ok(simulator.execute(), simulator, r.name + ": a dwell after the refusal");
    }

    // Hulls, terrain objects and a block size, on their own collections.
    {
      const Collection collection = sea_collection();
      sim::SimulatorConfig config = collection.config();
      sim::Sea sea = reference_sea();
      const std::vector<std::size_t> twice{0, 0}, outside{3};
      std::vector<sim::Mesh> meshes{plate_mesh()};
      config.meshes = meshes;
      sea.hulls = outside;
      config.sea = sea;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "sea.hulls[0]",
             "a hull out of range");
      sea.hulls = twice;
      config.sea = sea;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "sea.hulls[1]",
             "a hull twice");
      const Collection rural = rural_collection();
      sim::SimulatorConfig objects = rural.config();
      sim::Terrain terrain = rural_terrain();
      std::vector<sim::TerrainObject> placed{
          {{0.0, 8.0}, 30.0, sim::ObjectMode::upright, {16.0, 10.0}, 8.0, std::nullopt, false}};
      terrain.objects = placed;
      objects.terrain = terrain;
      expect(simulator.setup(objects),
             StatusCode::invalid_argument,
             simulator,
             "terrain.objects[0]",
             "an object that neither shadows nor places a mesh");
      placed[0].shadow = true;
      placed[0].footprint_m = {0.0, 10.0};
      expect(simulator.setup(objects),
             StatusCode::invalid_argument,
             simulator,
             "terrain.objects[0].footprint_m",
             "an object without a footprint");
      placed[0].footprint_m = {16.0, 10.0};
      sim::Mesh on = plate_mesh();
      on.position_m = {0, 0, 0};
      on.attitude = {1, 0, 0, 0};
      on.placement = 0;
      placed[0].shadow = false;
      on.terrain_shadow = true;
      const std::vector<sim::Mesh> standing{on};
      objects.meshes = standing;
      expect(simulator.setup(objects),
             StatusCode::invalid_argument,
             simulator,
             "meshes[0].terrain_shadow",
             "a mesh shadow on an object that does not shadow");
      sim::SimulatorConfig block = good;
      block.timing.pulses = 600;
      std::vector<std::int64_t> ids;
      block.timing.transmission_ids = ids;
      block.advanced.pulses_per_block = 513;
      expect(simulator.setup(block),
             StatusCode::invalid_argument,
             simulator,
             "advanced.pulses_per_block",
             "a block of 513 pulses");
      ok(simulator.setup(good), simulator, "setup after the refusals");
      ok(simulator.execute(), simulator, "a dwell after the refusals");
    }
    std::filesystem::remove(bad_obj);
    std::printf("%zu refusals at their paths; the Simulator runs after each\n", cases.size() + 7);
  }

  // ------------------------------------------------------------------------------------------
  // meshes.combinations: meshes with other content and antennas, each against its scenario.

  // The spotlight collection's pulse-Doppler text (the platform standing still at the origin)
  // with `radar_extra` (lines below `radar:`) and `sections`.
  std::string pd_text(const std::string& radar_extra, const std::string& sections) {
    std::string text = spot_text(false, 0.0, sections);
    text = replaced(text, "mode: sar", "mode: pd");
    text = replaced(text, "radar:\n", "radar:\n" + radar_extra);
    return text.substr(0, text.find("processing:")) + text.substr(text.find("output:"));
  }

  // The FMCW collection of meshes.variants (77 GHz, 8 ramps) with `mesh` (a `meshes` entry's
  // lines) and `radar_extra` (lines below `radar:`).
  sim::SimulatorConfig fmcw_config() {
    sim::SimulatorConfig config;
    config.mode = sim::Mode::fmcw;
    config.timing.prf_hz = 20000.0;
    config.timing.pulses = 8;
    config.timing.samples = 64;
    config.timing.sample_rate_hz = 4.0e6;
    config.timing.sample_delay_s = 1.0e-6;
    config.timing.collection_id = 7;
    config.waveform.carrier_hz = 77.0e9;
    config.ramp.duration_s = 2.0e-5;
    config.ramp.slope_hz_per_s = 3.0e12;
    config.epoch = Epoch{1400000000000000000};
    config.advanced.device_memory_budget_bytes = std::int64_t{1} << 30;
    return config;
  }
  std::string fmcw_text(const std::string& radar_extra,
                        const std::string& ramp_extra,
                        const std::string& mesh) {
    return "curf: {scenario: 1}\nmode: fmcw\nepoch_gps_ns: 1400000000000000000\n"
           "radar:\n  collection_id: 7\n  carrier_hz: 77.0e9\n  pulses: 8\n  prf_hz: 20000\n"
           "  samples: 64\n  sample_rate_hz: 4.0e6\n  sample_delay_s: 1.0e-6\n"
           "  ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12" +
           ramp_extra + "}\n" + radar_extra + "meshes:\n  m:\n" + mesh +
           "output: {dir: simulator-meshes-output}\nexecution: {device_budget_bytes: "
           "1073741824}\n";
  }

  void combinations() {
    // Land clutter with meshes in pulse-Doppler, the radar 100 m up: the clutter in scatter, the
    // PO plate in mesh_scatter. The typed scatter stage also binds the points mechanism (land
    // clutter keeps it without targets), where the scenario binds the clutter alone.
    {
      Spot spot(0.0, false);
      spot.motions[0].position_m = {0.0, 0.0, 100.0};
      spot.meshes = {plate_mesh()};
      sim::SimulatorConfig config = spot.config();
      config.mode = sim::Mode::pulse_doppler;
      sim::ClutterRegion region;
      region.shape.annulus = {{0.0, 0.0}, {800.0, 1200.0}, std::array<double, 2>{80.0, 100.0}};
      region.terrain.kind = sim::ClutterTerrainKind::gamma;
      region.terrain.gamma_db = -20.0;
      region.distribution = sim::ClutterDistribution{sim::ClutterFamily::k, 1.0};
      region.patch_spacing_m = 10.0;
      region.seed = 11;
      const std::vector<sim::ClutterRegion> regions{region};
      config.clutter = sim::LandClutter{8000, regions};
      const std::string text =
          replaced(pd_text("",
                           "meshes:\n  plate:\n" + kPlateYaml + kPlatePose +
                               "    scattering: {method: po, max_tile_m: 0.5}\n"
                               "clutter:\n  max_patches: 8000\n  regions:\n    - {shape: {annulus: "
                               "{center_m: [0.0, "
                               "0.0], range_m: [800.0, 1200.0], azimuth_deg: [80.0, 100.0]}}, "
                               "terrain: {gamma_db: "
                               "-20.0}, distribution: {family: k, shape: 1.0}, patch_spacing_m: "
                               "10.0, seed: 11}\n"),
                   "platform: {entity_id: 7,",
                   "platform: {entity_id: 7, position_m: [0.0, 0.0, 100.0],");
      const Example example = scenario_example("land clutter and a PO plate", text);
      require(mechanisms(example) == "[clutter]" &&
                  mechanisms(example, "mesh_scatter") == "[mesh_plate_po]",
              "land clutter and a plate: the scenario binds " + mechanisms(example) + " and " +
                  mechanisms(example, "mesh_scatter"));
      const Dwell typed = run_simulator(config);
      require(nontrivial(typed), "land clutter and a plate: the dwell is all zero");
      agree_bytes(typed, run_example(example), "land clutter and a PO plate against its scenario");
      sim::SimulatorConfig plate_only = config;
      plate_only.clutter.reset();
      require(run_simulator(plate_only).iq != typed.iq, "the land clutter changes nothing");
    }
    // A receive array of three elements with meshes (pulse-Doppler): three channels.
    {
      Spot spot(0.0, false);
      spot.meshes = {plate_mesh()};
      sim::SimulatorConfig config = spot.config();
      config.mode = sim::Mode::pulse_doppler;
      const std::vector<Vec3> elements{{0.0, 0.0, 0.0}, {0.015, 0.0, 0.0}, {0.03, 0.0, 0.0}};
      config.antenna.array = sim::ReceiveArray{elements, std::nullopt, {}};
      const Example example = scenario_example(
          "a receive array and a PO plate",
          pd_text("  array: {rx_offsets_body_m: [[0.0, 0.0, 0.0], [0.015, 0.0, 0.0], [0.03, 0.0, "
                  "0.0]]}\n",
                  "meshes:\n  plate:\n" + kPlateYaml + kPlatePose +
                      "    scattering: {method: po, max_tile_m: 0.5}\n"));
      const Dwell typed = run_simulator(config);
      require(typed.channels == 3, "the receive array does not give three channels");
      agree_bytes(typed,
                  run_example(example),
                  "a receive array and a PO plate against its scenario");
    }
    // SBR in FMCW: a 0.3 m trihedral 30 m away opening toward the radar.
    const std::string trihedral =
        "    mesh: {procedural: {shape: trihedral, edge_m: 0.3, subdivisions: 1}}\n"
        "    position_m: [0.5, 30.0, 0.0]\n    attitude: [0.0, 0.0, 0.0, 1.0]\n"
        "    scattering: {method: sbr, max_tile_m: 0.05, max_bounces: 3, max_paths_per_row: "
        "1024, discovery: {grid: {launch_nodes: 16384}}}\n";
    sim::Mesh corner;
    corner.mesh.procedural =
        sim::ProceduralMesh{.shape = sim::MeshShape::trihedral, .edge_m = 0.3, .subdivisions = 1};
    corner.position_m = {0.5, 30.0, 0.0};
    corner.attitude = {0.0, 0.0, 0.0, 1.0};
    corner.scattering.method = sim::MeshMethod::sbr;
    corner.scattering.max_tile_m = 0.05;
    corner.scattering.max_bounces = 3;
    corner.scattering.max_paths_per_row = 1024;
    corner.scattering.discovery.grid.launch_nodes = 16384;
    const std::vector<sim::Mesh> corners{corner};
    {
      sim::SimulatorConfig config = fmcw_config();
      config.meshes = corners;
      const Dwell typed = run_simulator(config);
      require(nontrivial(typed), "SBR in FMCW: the dwell is all zero");
      agree_bytes(
          typed,
          run_example(example_from_scenario_text("SBR in FMCW", fmcw_text("", "", trihedral))),
          "an SBR trihedral in FMCW against its scenario");
    }
    // TDM-MIMO with meshes: two transmit antennas taking turns, four receive elements.
    {
      sim::SimulatorConfig config = fmcw_config();
      config.meshes = corners;
      const std::vector<Vec3> rx{{0.0, 0.0, 0.0},
                                 {0.0019466942727272727, 0.0, 0.0},
                                 {0.0038933885454545454, 0.0, 0.0},
                                 {0.005840082818181818, 0.0, 0.0}};
      const std::vector<Vec3> tx{{0.0, 0.0, 0.0}, {0.007786817090909091, 0.0, 0.0}};
      const std::vector<std::int64_t> sequence{0, 1};
      config.antenna.array = sim::ReceiveArray{rx, std::nullopt, tx};
      config.ramp.tx_sequence = sequence;
      const std::string array =
          "  array:\n    rx_offsets_body_m: [[0.0, 0.0, 0.0], "
          "[0.0019466942727272727, 0.0, 0.0], [0.0038933885454545454, 0.0, "
          "0.0], [0.005840082818181818, 0.0, 0.0]]\n    tx_offsets_body_m: "
          "[[0.0, 0.0, 0.0], [0.007786817090909091, 0.0, 0.0]]\n";
      const Dwell typed = run_simulator(config);
      require(typed.channels == 4, "TDM-MIMO: not four channels");
      agree_bytes(typed,
                  run_example(example_from_scenario_text(
                      "TDM-MIMO and an SBR trihedral",
                      fmcw_text(array, ", tx_sequence: [0, 1]", trihedral))),
                  "TDM-MIMO and an SBR trihedral against its scenario");

      constexpr std::array<double, 2> offsets{0.0, 0.5};
      config.ramp.tx_sequence = {};
      config.ramp.ddm_doppler_offsets = offsets;
      const Dwell coded = run_simulator(config);
      require(nontrivial(coded), "DDM and SBR: the dwell is all zero");
      agree_bytes(
          coded,
          run_example(example_from_scenario_text(
              "DDM-MIMO and an SBR trihedral",
              fmcw_text(array, ", ddm: {num_tx: 2, doppler_offsets: [0.0, 0.5]}", trihedral))),
          "DDM-MIMO and an SBR trihedral against its scenario");
    }
    std::printf(
        "land clutter, a receive array, SBR in FMCW and TDM-MIMO with meshes equal their "
        "scenarios\n");
  }

  // ------------------------------------------------------------------------------------------
  // meshes.checks: what the typed checks foresee of the models the meshes query.

  void usable(Simulator& simulator, const std::string& label) {
    Spot spot(50.0, false);
    spot.meshes = {plate_mesh()};
    ok(simulator.setup(spot.config()), simulator, label + ": setup after the refusal");
    ok(simulator.execute(), simulator, label + ": a dwell after the refusal");
  }

  void checks() {
    Simulator simulator;
    // TDM-MIMO: the transmit phase centers the reach check compares are those of the antenna
    // that transmits each ramp (ramp.tx_sequence), as the mechanism checks its rows.
    {
      sim::SimulatorConfig config = fmcw_config();
      const std::vector<Vec3> rx{{0.0, 0.0, 0.0}, {0.002, 0.0, 0.0}};
      const std::vector<Vec3> tx{{0.0, 0.0, 0.0}, {0.5, 0.0, 0.0}};
      const std::vector<std::int64_t> sequence{0, 1};
      config.antenna.array = sim::ReceiveArray{rx, std::nullopt, tx};
      config.ramp.tx_sequence = sequence;
      detail::ConfigData data;
      config::Error error{};
      require(is_ok(detail::own_config(config, data, error)),
              std::string("own_config: ") + error.path + ": " + error.message);
      std::vector<double> times;
      std::vector<std::vector<Vec3>> centers;
      detail::transmit_centers(data, {Epoch{kEpoch}, 1, 0}, times, centers);
      require(!centers.empty() && centers.size() == times.size(), "TDM-MIMO: no transmit centers");
      for (std::size_t i = 0; i < centers.size(); ++i) {
        require(centers[i].size() == 1, "TDM-MIMO: a ramp has more than one transmit center");
        const double x = centers[i][0][0] - centers[0][0][0];
        require(std::abs(x - (i % 2 ? 0.5 : 0.0)) < 1e-9,
                "TDM-MIMO: ramp " + std::to_string(i) + " is not at its sequence's antenna");
      }
      std::printf("TDM-MIMO: one transmit center per ramp, the sequence's antenna\n");
    }
    // A sampled body that only a mesh rides, its knots over [0, 1 ms] of an 8-pulse dwell at
    // 3 kHz (2.33 ms): the coverage refusal at its knots, before the dwell runs.
    {
      Spot spot(50.0, false);
      const std::vector<double> times{0.0, 1.0e-3};
      const std::vector<Vec3> at(2, Vec3{0.0, 1000.0, 0.0});
      sim::MotionModel body;
      body.kind = sim::MotionKind::sampled;
      body.trajectory.times = {Epoch{kEpoch}, times};
      body.trajectory.position_m = at;
      spot.motions.push_back(body);
      sim::Mesh mesh = plate_mesh();
      mesh.position_m = {0.0, 0.0, 0.0};
      mesh.attitude = {1.0, 0.0, 0.0, 0.0};
      mesh.kinematics = 1;
      spot.meshes = {mesh};
      ok(simulator.setup(spot.config()), simulator, "setup with a short sampled body");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "motions[1].trajectory.times",
             "a mesh's sampled body that does not cover the dwell");
      usable(simulator, "a short sampled body");
    }
    // An oscillation that only a mesh rides, whose speed bound exceeds the speed of light: the
    // bound's refusal at the model.
    {
      Spot spot(50.0, false);
      const std::vector<sim::Sinusoid> surge{{1.0e6, 1.0e-3, 0.0}};
      sim::MotionModel shaking;
      shaking.kind = sim::MotionKind::oscillation;
      shaking.base = 0;
      shaking.surge = surge;
      spot.motions.push_back(shaking);
      sim::Mesh mesh = plate_mesh();
      mesh.kinematics = 1;
      mesh.position_m = {0.0, 0.0, 0.0};
      mesh.attitude = {1.0, 0.0, 0.0, 0.0};
      spot.meshes = {mesh};
      const Status status = simulator.setup(spot.config());
      const Status dwell = is_ok(status) ? simulator.execute() : status;
      expect(dwell,
             StatusCode::invalid_argument,
             simulator,
             "motions[1]",
             "a mesh's oscillation faster than light");
      usable(simulator, "a mesh's oscillation faster than light");
    }
    // setup() with an SBR mesh, and with a mesh scene, and platform knots that do not cover the
    // first dwell: the SBR discovery reads the platform when the pipeline is prepared.
    for (const bool scene : {false, true}) {
      Spot spot(0.0, false);
      const std::vector<double> times{0.5, 0.6};
      const std::vector<Vec3> at(2, Vec3{0.0, 0.0, 0.0});
      spot.platforms[0].motion = std::nullopt;
      spot.platforms[0].trajectory.times = {Epoch{kEpoch}, times};
      spot.platforms[0].trajectory.position_m = at;
      sim::Mesh mesh = trihedral_mesh();
      if (scene) {
        mesh.scattering = {};
        mesh.scattering.method = sim::MeshMethod::scene;
        sim::MeshScene traced;
        traced.scattering.max_tile_m = 0.5;
        traced.scattering.max_paths_per_row = 1024;
        spot.scene = traced;
      }
      spot.meshes = {mesh};
      expect(simulator.setup(spot.config()),
             StatusCode::invalid_argument,
             simulator,
             "platform.times",
             scene ? "a mesh scene and uncovered platform knots at setup()"
                   : "an SBR mesh and uncovered platform knots at setup()");
    }
    usable(simulator, "uncovered platform knots at setup()");

    // A platform that passes within the plate's reach in the middle of the dwell (first and
    // last pulse outside it): execute() refuses the dwell at the mesh before it runs, in
    // pulse-Doppler, FMCW, SAR's time domain and with explicit pulse times; the Simulator stays
    // usable.
    for (const char* mode : {"pulse-Doppler", "FMCW", "SAR time domain", "explicit times"}) {
      Spot spot(3000.0, false);
      spot.motions[0].position_m = {-3.5, 1000.0, 0.0};
      spot.meshes = {plate_mesh()};
      sim::SimulatorConfig config = spot.config();
      const std::string name = mode;
      std::vector<double> times;
      if (name == "pulse-Doppler" || name == "explicit times")
        config.mode = sim::Mode::pulse_doppler;
      if (name == "FMCW") {
        config.mode = sim::Mode::fmcw;
        config.timing.transmission_ids = {};
        config.timing.first_window = 0;
        config.ramp.duration_s = 2.0e-5;
        config.ramp.slope_hz_per_s = 1.0e12;
      }
      if (name == "explicit times") {
        for (std::int64_t k = 0; k < 8; ++k)
          times.push_back(static_cast<double>(k) / 3000.0 + (k % 2 ? 1.0e-5 : 0.0));
        config.timing.prf_hz = 0.0;
        config.timing.pulse_times_s = times;
      }
      ok(simulator.setup(config), simulator, name + ": setup");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "meshes[0]",
             name + ": a platform within the plate's reach mid-dwell");
      std::printf("%s: %s\n", mode, simulator.last_error().message);
      usable(simulator, name);
    }

    // The memory planner's refusal names the device budget only when the device pool is short:
    // a pinned budget too small keeps "$.execution".
    {
      Spot spot(50.0, false);
      spot.meshes = {plate_mesh()};
      sim::SimulatorConfig config = spot.config();
      config.advanced.pinned_budget_bytes = 4096;
      const Status pinned = simulator.setup(config);
      std::printf("a pinned budget of 4 KiB: %s\n",
                  describe(pinned, simulator.last_error()).c_str());
      expect(pinned, StatusCode::work_limit, simulator, "$.execution", "a pinned budget of 4 KiB");
      config = spot.config();
      config.advanced.device_memory_budget_bytes = 1 << 20;
      const Status device = simulator.setup(config);
      std::printf("a device budget of 1 MiB: %s\n",
                  describe(device, simulator.last_error()).c_str());
      expect(device,
             StatusCode::work_limit,
             simulator,
             "advanced.device_memory_budget_bytes",
             "a device budget of 1 MiB");
      usable(simulator, "the budgets");
    }

    // A bistatic configuration with a mesh value the model would refuse: not_supported at the
    // meshes, as the scenario refuses meshes in bistatic before reading them.
    {
      Spot spot(0.0, false);
      sim::Mesh bad = plate_mesh();
      bad.scattering.max_tile_m = -1.0;
      spot.meshes = {bad};
      std::vector<sim::Platform> pair(2);
      pair[0].role = sim::PlatformRole::transmitter;
      pair[1].role = sim::PlatformRole::receiver;
      pair[1].entity_id = 2;
      pair[1].trajectory = {};
      sim::SimulatorConfig config = spot.config();
      config.mode = sim::Mode::pulse_doppler;
      config.motions = {};
      config.platforms = pair;
      expect(simulator.setup(config),
             StatusCode::not_supported,
             simulator,
             "meshes",
             "a bistatic mesh with a bad value");
    }

    // Solver controls on a mesh that takes none: method scene (mesh_scene's controls) and none.
    {
      Spot spot(50.0, false);
      sim::Mesh scene_mesh = trihedral_mesh();
      scene_mesh.scattering.method = sim::MeshMethod::scene;
      sim::MeshScene traced;
      traced.scattering.max_tile_m = 0.5;
      traced.scattering.max_paths_per_row = 1024;
      spot.scene = traced;
      spot.meshes = {scene_mesh};
      expect(simulator.setup(spot.config()),
             StatusCode::invalid_argument,
             simulator,
             "meshes[0].scattering.max_tile_m",
             "solver controls on a scene mesh");
      std::printf("solver controls on a scene mesh: %s\n", simulator.last_error().message);
    }
    std::printf("every check refused at its field; the Simulator kept running\n");
  }

  // ------------------------------------------------------------------------------------------
  // meshes.tables

  namespace table = curf::scatterer_table;

  // A table on `grid` whose bin b holds, when filled(b), one center at the mesh origin with
  // S = diag(a, a); written to the test's output directory as `name`.
  template <class Filled>
  std::string table_file(const std::string& name,
                         const table::Grid& grid,
                         double a,
                         Filled filled) {
    table::Table t;
    t.metadata.producer_name = "simulator-meshes-test";
    t.metadata.producer_version = "1";
    t.metadata.frequency_hz = 1.0e10;
    t.metadata.max_bandwidth_hz = 5.0e7;
    t.metadata.grid = grid;
    t.bin_offsets.push_back(0);
    for (std::uint64_t bin = 0; bin < grid.bin_count(); ++bin) {
      if (filled(bin)) {
        t.positions.push_back({0.0F, 0.0F, 0.0F});
        const auto value = static_cast<float>(a);
        t.scattering.push_back({std::complex<float>(value), {}, std::complex<float>(value)});
        t.bounce_order.push_back(1);
      }
      t.bin_offsets.push_back(t.positions.size());
    }
    const std::filesystem::path directory =
        std::filesystem::current_path() / "simulator-meshes-tables";
    std::filesystem::create_directories(directory);
    const std::string path = (directory / name).string();
    std::string error;
    require(table::write_table(path, t, error), "writing " + name + ": " + error);
    return path;
  }

  // A table mesh at (0, 1000, 0), the PD radar at the origin: the mesh-frame look direction is
  // azimuth -90 deg, elevation 0.
  sim::Mesh table_mesh(const std::string& path) {
    sim::Mesh mesh;
    mesh.mesh.table = path;
    mesh.mesh.id = 1;
    mesh.position_m = {0.0, 1000.0, 0.0};
    mesh.scattering.method = sim::MeshMethod::table;
    return mesh;
  }

  sim::SimulatorConfig pd_config(const Spot& spot) {
    sim::SimulatorConfig config = spot.config();
    config.mode = sim::Mode::pulse_doppler;
    return config;
  }

  // The largest |typed - reference| over the samples, relative to the largest |reference|.
  double relative_difference(const Dwell& typed, const Dwell& reference) {
    require(typed.iq.size() == reference.iq.size(), "dwell sizes differ");
    std::vector<float> a(typed.iq.size() / sizeof(float)), b(a.size());
    std::memcpy(a.data(), typed.iq.data(), typed.iq.size());
    std::memcpy(b.data(), reference.iq.data(), reference.iq.size());
    double difference = 0, largest = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
      difference = std::max(difference, std::abs(static_cast<double>(a[i]) - b[i]));
      largest = std::max(largest, std::abs(static_cast<double>(b[i])));
    }
    return largest > 0 ? difference / largest : difference;
  }

  void tables() {
    const table::Grid sphere = table::make_grid(0, 360, -90, 90, 30);
    table::Aspect aspect{};
    require(table::aspect_of(0.0, -1000.0, 0.0, aspect), "the look direction has an aspect");
    std::uint64_t selected = 0;
    require(table::locate(sphere, aspect, selected), "the look direction is on the sphere");
    const std::string everywhere =
        table_file("everywhere.curfsct", sphere, 5.0, [](std::uint64_t) { return true; });

    // Against its scenario.
    {
      Spot spot(0.0, false);
      spot.meshes = {table_mesh(everywhere)};
      std::string text = spot_text(false,
                                   0.0,
                                   "meshes:\n  craft:\n    mesh: {table: " + everywhere +
                                       ", id: 1}\n    position_m: [0.0, 1000.0, 0.0]\n"
                                       "    scattering: {method: table}\n");
      text = replaced(text, "mode: sar", "mode: pd");
      text = text.substr(0, text.find("processing:")) + text.substr(text.find("output:"));
      const Example example = scenario_example("a table", text);
      require(mechanisms(example) == "[mesh_craft_table]",
              "a table: the scenario binds " + mechanisms(example));
      const Dwell typed = run_simulator(pd_config(spot));
      require(nontrivial(typed), "a table: the dwell is all zero");
      agree_bytes(typed, run_example(example), "a table against its scenario");
    }

    // Only the selected bin contributes.
    {
      Spot spot(0.0, false);
      // sim::MeshSource holds the path as a view, so the strings outlive the runs.
      const std::string selected_path =
          table_file("selected.curfsct", sphere, 5.0, [&](std::uint64_t bin) {
            return bin == selected;
          });
      const std::string others_path =
          table_file("others.curfsct", sphere, 5.0, [&](std::uint64_t bin) {
            return bin != selected;
          });
      spot.meshes = {table_mesh(selected_path)};
      const Dwell only = run_simulator(pd_config(spot));
      spot.meshes = {table_mesh(others_path)};
      const Dwell others = run_simulator(pd_config(spot));
      require(mean_power(only) > 0, "the selected bin alone gives no signal");
      require(mean_power(others) <= 1e-6 * mean_power(only),
              "bins other than the selected one contribute: " + std::to_string(mean_power(others)) +
                  " W against " + std::to_string(mean_power(only)) + " W");
      std::printf("bin %llu alone: %.6g W; every other bin: %.6g W\n",
                  static_cast<unsigned long long>(selected),
                  mean_power(only),
                  mean_power(others));
    }

    // One center against the point target it stands for.
    {
      Spot spot(0.0, false);
      spot.meshes = {table_mesh(everywhere)};
      const Dwell centers = run_simulator(pd_config(spot));
      Spot points(0.0, false);
      points.targets = {plain(1, {0.0, 1000.0, 0.0}, 25.0)};
      const Dwell targets = run_simulator(pd_config(points), [&](Simulator& simulator) {
        sim::TargetUpdate update;
        update.plain = points.targets;
        ok(simulator.update_targets(update), simulator, "update_targets");
      });
      const double difference = relative_difference(centers, targets);
      require(difference <= 1e-5,
              "a table center differs from its point target by " + std::to_string(difference));
      std::printf("a table center against its point target: relative difference %.3g\n",
                  difference);
    }

    // History pulses: table carriers are per-transmission points.
    {
      Spot spot(0.0, false);
      spot.meshes = {table_mesh(everywhere)};
      sim::SimulatorConfig config = pd_config(spot);
      config.timing.history_pulses = 2;
      config.advanced.pulses_per_block = 0;
      const Dwell typed = run_simulator(config);
      require(nontrivial(typed), "a table with history pulses: the dwell is all zero");
      std::printf("a table with history pulses runs\n");
    }

    // Refusals.
    {
      Spot spot(0.0, false);
      Simulator simulator;
      // A table that covers only the front (azimuth -30 to 30 deg) is seen from azimuth -90.
      const std::string front_path = table_file("front.curfsct",
                                                table::make_grid(-30, 60, -10, 10, 10),
                                                5.0,
                                                [](std::uint64_t) { return true; });
      spot.meshes = {table_mesh(front_path)};
      Status status = simulator.setup(pd_config(spot));
      if (is_ok(status)) status = simulator.execute();
      require(status.code == StatusCode::invalid_argument,
              "a look direction outside the table's coverage was not refused");
      std::printf("outside the table's coverage: %s at '%s'\n",
                  simulator.last_error().message,
                  simulator.last_error().path);

      sim::Mesh untabled = table_mesh(everywhere);
      untabled.mesh.table = {};
      untabled.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                                     .width_m = 2.0,
                                                     .height_m = 2.0,
                                                     .subdivisions = 2};
      spot.meshes = {untabled};
      expect(simulator.setup(pd_config(spot)),
             StatusCode::invalid_argument,
             simulator,
             "meshes[0].scattering.method",
             "method table without a table");
      sim::Mesh po = table_mesh(everywhere);
      po.scattering.method = sim::MeshMethod::po;
      po.scattering.max_tile_m = 0.5;
      spot.meshes = {po};
      expect(simulator.setup(pd_config(spot)),
             StatusCode::invalid_argument,
             simulator,
             "meshes[0].scattering.method",
             "a table with method po");
      sim::Mesh controlled = table_mesh(everywhere);
      controlled.scattering.max_tile_m = 0.5;
      spot.meshes = {controlled};
      expect(simulator.setup(pd_config(spot)),
             StatusCode::invalid_argument,
             simulator,
             "meshes[0].scattering.max_tile_m",
             "a solver control on a table mesh");
      std::printf("every table refusal at its field\n");
    }
  }

  // ------------------------------------------------------------------------------------------
  // meshes.table_routes, meshes.table_coverage, meshes.table_mixed

  // A table on `grid` whose bin b holds one center at the mesh origin with S = diag(a, a),
  // a = 1 + b % 5, so neighboring bins scatter differently.
  std::string graded_table(const std::string& name, const table::Grid& grid) {
    table::Table t;
    t.metadata.producer_name = "simulator-meshes-test";
    t.metadata.producer_version = "1";
    t.metadata.frequency_hz = 1.0e10;
    t.metadata.max_bandwidth_hz = 5.0e7;
    t.metadata.grid = grid;
    t.bin_offsets.push_back(0);
    for (std::uint64_t bin = 0; bin < grid.bin_count(); ++bin) {
      t.positions.push_back({0.0F, 0.0F, 0.0F});
      const auto value = static_cast<float>(1 + bin % 5);
      t.scattering.push_back({std::complex<float>(value), {}, std::complex<float>(value)});
      t.bounce_order.push_back(1);
      t.bin_offsets.push_back(t.positions.size());
    }
    const std::filesystem::path directory =
        std::filesystem::current_path() / "simulator-meshes-tables";
    std::filesystem::create_directories(directory);
    const std::string path = (directory / name).string();
    std::string error;
    require(table::write_table(path, t, error), "writing " + name + ": " + error);
    return path;
  }

  detail::DwellRecord table_record(const Simulator& simulator) {
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    return record;
  }

  // The route and reason last_dwell() reports.
  void table_route(const Simulator& simulator,
                   sim::DwellRoute route,
                   const std::string& reason,
                   const std::string& label) {
    sim::DwellReport report;
    ok(simulator.last_dwell(report), simulator, label + ": last_dwell");
    const std::string text = report.reason ? report.reason : "";
    if (report.route == route && text == reason) return;
    // The test record also carries the pipeline's refusal of an in-place update.
    detail::DwellRecord record;
    const std::string detail = detail::dwell_record(simulator, record) ? record.reason : "";
    require(false,
            label + ": last_dwell reports route " + std::to_string(static_cast<int>(report.route)) +
                " (\"" + text + "\"), expected " + std::to_string(static_cast<int>(route)) +
                " (\"" + reason + "\"); record: \"" + detail + "\"");
  }

  // The platform flies along +x at 60 m/s past a table mesh 1000 m along +y, and dwells start
  // one second apart: the mesh-frame look turns by about 3.4 deg per dwell, so on a 2 deg grid
  // every dwell selects another bin. Each dwell runs as its route goes (in place, except the
  // sample count, which rebuilds) and agrees byte for byte with the same dwell rebuilt (test
  // probe); each in-place dwell differs from the one before. setup() uploads the table once
  // for all of a Simulator's dwells, rebuilt ones included.
  void table_routes() {
    const std::string path = graded_table("graded.curfsct", table::make_grid(0, 360, -90, 90, 2));
    struct Step {
      std::string what;
      std::function<void(Simulator&)> update;
      sim::DwellRoute route = sim::DwellRoute::in_place;
      std::string reason;
    };
    Spot spot(60.0, false);
    spot.meshes = {table_mesh(path)};
    const sim::SimulatorConfig config = pd_config(spot);
    const sim::Waveform waveform = config.waveform;
    const sim::Timing timing = config.timing;
    const std::vector<Step> steps{{"a later start", [](Simulator&) {}},
                                  {"a peak power",
                                   [waveform](Simulator& s) {
                                     sim::Waveform w = waveform;
                                     w.peak_power_w = 4.0;
                                     ok(s.update_waveform(w), s, "peak power");
                                   }},
                                  {"a PRF",
                                   [timing](Simulator& s) {
                                     sim::Timing t = timing;
                                     t.prf_hz = 2500.0;
                                     ok(s.update_timing(t), s, "PRF");
                                   }},
                                  {"a sample count",
                                   [timing](Simulator& s) {
                                     sim::Timing t = timing;
                                     t.prf_hz = 2500.0;
                                     t.samples = 240;
                                     ok(s.update_timing(t), s, "samples");
                                   },
                                   sim::DwellRoute::rebuilt,
                                   "the samples or sample rate changed"},
                                  {"in place after the rebuild", [](Simulator&) {}}};
    const auto run = [&](bool rebuild) {
      const std::uint64_t uploads = detail::scatterer_table_uploads();
      std::vector<Dwell> dwells;
      {
        Simulator simulator;
        ok(simulator.setup(config), simulator, "table routes: setup");
        if (rebuild) require(detail::set_probe(simulator, {.force_rebuild = true}), "set_probe");
        ok(simulator.execute(), simulator, "table routes: dwell 0");
        if (!rebuild) table_route(simulator, sim::DwellRoute::as_prepared, "", "dwell 0");
        dwells.push_back(typed_dwell(simulator));
        for (std::size_t k = 0; k < steps.size(); ++k) {
          const std::string name =
              "table routes: dwell " + std::to_string(k + 1) + ", " + steps[k].what;
          steps[k].update(simulator);
          const auto offset = static_cast<std::int64_t>(k + 1) * 1000000000;
          ok(simulator.execute(Epoch{kEpoch + offset}), simulator, name);
          if (rebuild)
            require(table_record(simulator).route == detail::Route::rebuilt,
                    name + ": not rebuilt");
          else
            table_route(simulator, steps[k].route, steps[k].reason, name);
          dwells.push_back(typed_dwell(simulator));
        }
        const std::uint64_t uploaded = detail::scatterer_table_uploads() - uploads;
        require(uploaded == 1,
                std::string("table routes") + (rebuild ? " (every dwell rebuilt)" : "") +
                    ": the table was uploaded " + std::to_string(uploaded) + " times, not once");
      }
      return dwells;
    };
    const std::vector<Dwell> routed = run(false), rebuilt = run(true);
    signal_present(routed.front(), "table routes: dwell 0");
    for (std::size_t k = 0; k < routed.size(); ++k)
      same(routed[k], rebuilt[k], "table routes: dwell " + std::to_string(k) + " against rebuilt");
    for (std::size_t k = 1; k < routed.size(); ++k)
      if (steps[k - 1].route == sim::DwellRoute::in_place)
        require(routed[k].iq != routed[k - 1].iq,
                "table routes: dwell " + std::to_string(k) + " (" + steps[k - 1].what +
                    ") equals the one before");
    std::printf("table routes: %zu dwells equal the same dwells rebuilt; one upload each\n",
                routed.size());
  }

  // A table that covers azimuth -100 to -80 deg: dwell 0 looks from -90 deg, a dwell 5 s later
  // from about -73 deg. That dwell is refused (invalid_argument) as a Simulator that rebuilds
  // every dwell refuses it, with the same message; the Simulator keeps running, and a dwell 1 s
  // after dwell 0 runs (built anew, since the refusal released the pipeline), then one in place.
  void table_coverage() {
    const std::string path = graded_table("narrow.curfsct", table::make_grid(-100, 20, -10, 10, 2));
    Spot spot(60.0, false);
    spot.meshes = {table_mesh(path)};
    const sim::SimulatorConfig config = pd_config(spot);
    std::string messages[2];
    for (const bool rebuild : {false, true}) {
      const std::string label = rebuild ? "table coverage (rebuilt)" : "table coverage";
      Simulator simulator;
      ok(simulator.setup(config), simulator, label + ": setup");
      if (rebuild) require(detail::set_probe(simulator, {.force_rebuild = true}), "set_probe");
      ok(simulator.execute(), simulator, label + ": dwell 0");
      const Status refused = simulator.execute(Epoch{kEpoch + 5000000000});
      require(refused.code == StatusCode::invalid_argument,
              label + ": a look outside the table's coverage was not refused");
      messages[rebuild ? 1 : 0] = simulator.last_error().message;
      ok(simulator.execute(Epoch{kEpoch + 1000000000}), simulator, label + ": dwell 1");
      if (!rebuild)
        table_route(simulator,
                    sim::DwellRoute::rebuilt,
                    "no prepared pipeline (a refusal released it)",
                    label + ": dwell 1");
      ok(simulator.execute(Epoch{kEpoch + 2000000000}), simulator, label + ": dwell 2");
      if (!rebuild) table_route(simulator, sim::DwellRoute::in_place, "", label + ": dwell 2");
    }
    require(messages[0] == messages[1],
            "table coverage: the in-place refusal \"" + messages[0] +
                "\" differs from the rebuilt one \"" + messages[1] + "\"");
    std::printf("outside the table's coverage, in place as rebuilt: %s\n", messages[0].c_str());
  }

  // A table beside a PO mesh: the PO mechanism cannot restart, so every later dwell is built
  // anew, with the reason that names the mesh method.
  void table_mixed() {
    const std::string path = graded_table("mixed.curfsct", table::make_grid(0, 360, -90, 90, 2));
    Spot spot(60.0, false);
    sim::Mesh plate;
    plate.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                                .width_m = 2.0,
                                                .height_m = 2.0,
                                                .subdivisions = 2};
    plate.mesh.id = 2;
    plate.position_m = {0.0, 1100.0, 0.0};
    plate.scattering.method = sim::MeshMethod::po;
    plate.scattering.max_tile_m = 0.5;
    spot.meshes = {table_mesh(path), plate};
    Simulator simulator;
    ok(simulator.setup(pd_config(spot)), simulator, "table and PO: setup");
    ok(simulator.execute(), simulator, "table and PO: dwell 0");
    ok(simulator.execute(Epoch{kEpoch + 1000000000}), simulator, "table and PO: dwell 1");
    table_route(simulator,
                sim::DwellRoute::rebuilt,
                "the complex-scene models of a mesh other than a scatterer table cannot restart "
                "for a next collection",
                "table and PO: dwell 1");
    std::printf("a table beside a PO mesh rebuilds every later dwell\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"meshes.reference", reference},
      {"meshes.example_yard_off", [] { example_yard(false); }},
      {"meshes.example_yard", [] { example_yard(true); }},
      {"meshes.example_points", example_points},
      {"meshes.example_boat", example_boat},
      {"meshes.variants", variants},
      {"meshes.terrain", terrain},
      {"meshes.sea", sea},
      {"meshes.dwells", dwells},
      {"meshes.refusals", refusals},
      {"meshes.combinations", combinations},
      {"meshes.tables", tables},
      {"meshes.table_routes", table_routes},
      {"meshes.table_coverage", table_coverage},
      {"meshes.table_mixed", table_mixed},
      {"meshes.checks", checks}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator with terrain (SimulatorConfig::terrain) in the SAR mode: the
 * rural-scene example at test size against the Simulator, variants against their scenarios,
 * several dwells against the scenario configured for each with the vegetation motion reference
 * at the first dwell's start, the refusals, and the cost of a dwell.
 *
 * The reference is tests/simulator/terrain_rural_64m.yaml, derived from the rural-scene SAR
 * example's own scripts/sar_case.py (its header gives the recipe): case flat-x-vv-45 with a 64 m
 * clutter region on a 128 m surface, terrain only, 80 pulses of 153 frequency steps. The
 * Simulator takes it as a typed configuration: a linear platform model (the scenario's own
 * platform keys), polarized isotropic V antennas, the example's IDs, budgets and run key.
 *
 * Each check is one CTest (simulator.terrain.<check>), selected by its name:
 * - terrain.example: the reference scenario expanded and reduced to its simulation stages
 *   (example.hpp) against the Simulator, byte for byte; the Simulator's scatter stage binds the
 *   terrain clutter alone, as the scenario does. Prints the wall time of setup() and the dwell.
 * - terrain.variants: against the reference scenario changed the same way, byte for byte:
 *   C band with H polarization on the hilly-forest preset; terrain with one point target at the
 *   scene reference point ([points, terrain_clutter]); each component switch off (ground,
 *   canopy, trunk, shadow, motion) and all five on written in the scenario (the typed default,
 *   which writes none); blocks of 2 and 8 pulses and the planner's choice (capped
 *   at max_block_rows) against the reference's 16; footprint culling; two terrain objects that
 *   shade the clutter, without meshes (a build without the complex scene runs them too); and
 *   layers_import of the layers the reference pipeline exported (layers_export) into a
 *   temporary directory.
 * - terrain.time_domain: the same scene in the time domain (an LFM pulse of 1 us and 150 MHz
 *   sampled at 200 MHz) against its scenario, byte for byte.
 * - terrain.dwells: three dwells in each domain with receiver noise and vegetation motion, the
 *   platform standing still on one knot per pulse time; each dwell after the first rebuilt
 *   (route and reason asserted: the stepped-FD timeline in the frequency domain, the terrain
 *   models in the time domain), each equal byte for byte to the scenario configured for it
 *   (epoch, collection ID, its IDs) with the clutter's motion_reference_epoch_gps_ns at the
 *   first dwell's start; dwell 1 against its scenario without the motion reference must differ.
 *   With motion and noise off the three dwells are identical (the ground repeats); with noise
 *   on no complex sample value repeats. Prints the wall time of setup() and of each dwell.
 * - terrain.refusals: terrain with Mode::pulse_doppler and Mode::fmcw ("terrain",
 *   invalid_argument) and in the bistatic geometry ("terrain", not_supported); each value the
 *   terrain models refuse, at its field; what the pipeline refuses when it configures and
 *   prepares, at the typed part; the band ("waveform.carrier_hz"), scalar antennas ("antenna"),
 *   a block size above max_block_rows ("advanced.pulses_per_block"), footprint culling in the
 *   time domain (not_supported), a layer directory without its manifest and one with a listed
 *   file missing, at setup() and at execute(), a layer file and the manifest rewritten between
 *   dwells (refused at execute() until restored, content and time; a new setup() takes a
 *   rewritten file), and platform knots that do not cover the first
 *   dwell (at setup() with the automatic patch spacing or visibility interval, at execute()
 *   with both given). After each refusal the Simulator still sets up and runs a dwell.
 * - terrain.sequence: a first dwell started by execute(start) against the scenario at that
 *   epoch, byte for byte; then a target added and removed again, the description reporting the
 *   configuration's delay support in each state.
 * - terrain.full_size (run by hand, not a CTest): a terrain-only case of the rural example at
 *   its documented size, written by the example's scripts/sar_case.py into the directory that
 *   CURF_RURAL_CASE names: the example's own pipeline.yaml through the harness against the
 *   Simulator configured from its case.json, under the rule of equality with YAML, with the
 *   wall time of setup(), the first dwell and a rebuilt second dwell.
 */
#include <unistd.h>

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

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;

  constexpr const char* kReference = "tests/simulator/terrain_rural_64m.yaml";
  constexpr std::int64_t kRuralEpoch = 1300000000000000000;
  constexpr std::int64_t kPulses = 80, kSteps = 153;
  constexpr double kPrf = 64.09501640857063;
  constexpr double kStep = 986159.4013157894;
  constexpr double kSpeed = 120.0;
  const Vec3 kStart{-73.95270748953547, -5999.999999999999, 6000.0};
  constexpr std::array<double, 2> kSupport{-4.980785003372436e-07, 3.103583192651855e-07};

  std::string reference_text() { return read_file(repository_path(kReference)); }

  // The reduced pipeline of `example` with its platform on the sampled trajectory `path`.
  void sample_platform(Example& example,
                       const sim::PlatformTrajectory& path,
                       std::int64_t capacity) {
    ParamTree models = *example.pipeline.find("models");
    ParamTree platform = parse_tree(platform_yaml(path, capacity));
    ParamTree params = *platform.find("params");
    params.set("entity_id", std::int64_t{7});
    platform.set("params", params);
    models.set("platform", platform);
    example.pipeline.set("models", models);
  }

  std::string mechanisms(const Example& example) {
    std::string list;
    const ParamTree* stage = example.pipeline.find("stages")->find("scatter");
    for (const ParamTree& item : stage->find("models")->find("mechanism")->items())
      list += (list.empty() ? "" : ", ") + std::string(item.string());
    return "[" + list + "]";
  }

  // ------------------------------------------------------------------------------------------
  // The reference as a typed configuration.

  std::vector<std::int64_t> example_ids(std::int64_t offset = 0) {
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < kPulses; ++k) ids.push_back(7000000001 + 11 * k + offset);
    return ids;
  }

  sim::AntennaPattern polarized(sim::PolarizationKind kind) {
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::polarized;
    pattern.family = sim::PatternFamily::isotropic;
    pattern.power_gain = 1.0;
    pattern.polarization.kind = kind;
    return pattern;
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

  // The reference collection: frequency domain, a linear platform from kStart at 120 m/s.
  struct Rural {
    std::vector<std::int64_t> ids = example_ids();
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    sim::Terrain terrain = rural_terrain();
    Rural() {
      sim::MotionModel line;
      line.position_m = kStart;
      line.velocity_m_s = {kSpeed, 0.0, 0.0};
      motions = {line};
      sim::Platform platform;
      platform.entity_id = 7;
      platform.motion = 0;
      platforms = {platform};
    }
    Rural(const Rural&) = delete;
    Rural& operator=(const Rural&) = delete;
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::sar;
      value.domain = sim::SampleDomain::frequency;
      value.timing.prf_hz = kPrf;
      value.timing.pulses = kPulses;
      value.timing.samples = kSteps;
      value.timing.transmission_ids = ids;
      value.timing.first_window = 1000000;
      value.timing.collection_id = 282195190;
      value.waveform.carrier_hz = 9.65e9;
      value.waveform.peak_power_w = 1.0;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 1.0e-5;
      value.waveform.bandwidth_hz = 164885851.9;
      value.antenna.transmit = value.antenna.receive = polarized(sim::PolarizationKind::v);
      value.platforms = platforms;
      value.motions = motions;
      value.scene.rcs_seed = 1;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.device_memory_budget_bytes = 32000000000;
      value.advanced.pinned_budget_bytes = 1073741824;
      value.advanced.host_budget_bytes = 8589934592;
      value.advanced.pulses_per_block = 16;
      value.epoch = Epoch{kRuralEpoch};
      value.sar.scene_reference_m = {0.0, 0.0, 0.0};
      value.sar.delay_support_s = kSupport;
      value.sar.frequency_step_hz = kStep;
      value.terrain = terrain;
      return value;
    }
  };

  Example reference_example(const std::string& label, const std::string& text) {
    Example example = example_from_scenario_text(label, text);
    return example;
  }

  // ------------------------------------------------------------------------------------------
  // terrain.example

  void example() {
    const Example reference = reference_example(kReference, reference_text());
    std::string dropped;
    for (const std::string& stage : reference.dropped) dropped += " " + stage;
    std::printf("%s: dropped stages:%s; scatter binds %s\n",
                kReference,
                dropped.c_str(),
                mechanisms(reference).c_str());
    require(mechanisms(reference) == "[terrain_clutter]",
            "the reference scenario does not bind the terrain clutter alone");
    const auto reference_begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(reference);
    const double reference_s = seconds_since(reference_begin);
    const Rural rural;
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(rural.config()), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "execute");
    const double dwell_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    require(nontrivial(typed), "the terrain dwell is all zero");
    agree_bytes(typed, expected, std::string(kReference) + " against the Simulator");
    sim::SarDescription description;
    ok(simulator.collection(description), simulator, "collection");
    require(description.delay_support_s == kSupport,
            "the description does not report the declared delay support");
    std::printf(
        "[1, %lld, %lld]: reference run %.1f ms; Simulator setup() %.1f ms, first dwell %.1f ms\n",
        static_cast<long long>(typed.pulses),
        static_cast<long long>(typed.samples),
        reference_s * 1e3,
        setup_s * 1e3,
        dwell_s * 1e3);
  }

  // ------------------------------------------------------------------------------------------
  // terrain.variants

  struct Variant {
    std::string name;
    std::function<void(sim::SimulatorConfig&, sim::Terrain&)> typed;
    std::function<std::string(std::string)> text;
  };

  void variants() {
    const Rural rural;
    const std::vector<double> still_times{0.0, static_cast<double>(kPulses - 1) * (1.0 / kPrf)};
    const std::vector<Vec3> still_at(2, Vec3{0.0, 0.0, 0.0}), still_v(2, Vec3{0.0, 0.0, 0.0});
    sim::TargetTrajectory target;
    target.id = 1;
    target.position_m = still_at;
    target.velocity_m_s = still_v;
    const std::vector<sim::TargetTrajectory> targets{target};
    const std::string switches[] = {"ground", "canopy", "trunk", "shadow", "motion"};
    std::vector<Variant> cases{
        {"C band, H polarization, hilly forest",
         [](sim::SimulatorConfig& c, sim::Terrain& t) {
           c.waveform.carrier_hz = 5.405e9;
           c.antenna.transmit = c.antenna.receive = polarized(sim::PolarizationKind::h);
           t.surface.preset = sim::SurfacePreset::hilly_forest;
           t.surface.seed = 5103;
         },
         [](std::string text) {
           text = replaced(text, "carrier_hz: 9650000000.0", "carrier_hz: 5405000000.0");
           text = replaced(text, "polarization: {kind: V}", "polarization: {kind: H}");
           text = replaced(text, "seed: 5101", "seed: 5103");
           return replaced(text, "preset: flat_farmland", "preset: hilly_forest");
         }},
        {"blocks of 2 pulses",
         [](sim::SimulatorConfig& c, sim::Terrain&) { c.advanced.pulses_per_block = 2; },
         [](std::string text) { return text; }},
        {"blocks of 8 pulses",
         [](sim::SimulatorConfig& c, sim::Terrain&) { c.advanced.pulses_per_block = 8; },
         [](std::string text) { return text; }},
        {"blocks the planner chooses, capped at max_block_rows",
         [](sim::SimulatorConfig& c, sim::Terrain&) { c.advanced.pulses_per_block = 0; },
         [](std::string text) { return text; }},
        {"the components all on, written in the scenario",
         [](sim::SimulatorConfig&, sim::Terrain&) {},
         [](std::string text) {
           return replaced(text,
                           "    max_block_rows: 16",
                           "    max_block_rows: 16\n    components: {ground: true, canopy: true, "
                           "trunk: true, shadow: true, motion: true}");
         }},
        {"footprint culling of 20 m",
         [](sim::SimulatorConfig&, sim::Terrain& t) { t.clutter.footprint_radius_m = 20.0; },
         [](std::string text) {
           return replaced(text,
                           "    max_block_rows: 16",
                           "    max_block_rows: 16\n    footprint_radius_m: 20.0");
         }}};
    for (const std::string& name : switches)
      cases.push_back({name + " off",
                       [name](sim::SimulatorConfig&, sim::Terrain& t) {
                         sim::TerrainComponents& c = t.clutter.components;
                         (name == "ground"   ? c.ground
                          : name == "canopy" ? c.canopy
                          : name == "trunk"  ? c.trunk
                          : name == "shadow" ? c.shadow
                                             : c.motion) = false;
                       },
                       [name](std::string text) {
                         return replaced(
                             text,
                             "    max_block_rows: 16",
                             "    max_block_rows: 16\n    components: {" + name + ": false}");
                       }});
    std::set<std::string> distinct;
    for (const Variant& v : cases) {
      sim::SimulatorConfig config = rural.config();
      sim::Terrain terrain = rural.terrain;
      v.typed(config, terrain);
      config.terrain = terrain;
      const Dwell typed = run_simulator(config);
      require(nontrivial(typed), v.name + ": the dwell is all zero");
      agree_bytes(typed,
                  run_example(reference_example(v.name, v.text(reference_text()))),
                  v.name + " against its scenario");
      distinct.emplace(typed.iq.begin(), typed.iq.end());
    }
    // The block sizes and the components all on written give the reference's bytes; every other
    // variant differs from it.
    require(distinct.size() == cases.size() - 3,
            "a variant other than the block sizes and the components all on gave the same bytes "
            "as another");

    // Two objects that shade the clutter, without meshes (every build: no complex scene needed),
    // against the reference with its `terrain.objects`; the shadows change the dwell.
    {
      const std::vector<sim::TerrainObject> shade{
          {{0.0, 8.0}, 30.0, sim::ObjectMode::upright, {16.0, 10.0}, 8.0, std::nullopt, true},
          {{-20.0, -18.0}, std::nullopt, sim::ObjectMode::conform, {6.0, 4.0}, 3.0, -0.5, true}};
      sim::SimulatorConfig config = rural.config();
      sim::Terrain terrain = rural.terrain;
      terrain.objects = shade;
      config.terrain = terrain;
      const Dwell typed = run_simulator(config);
      agree_bytes(typed,
                  run_example(reference_example(
                      "objects that shade the clutter",
                      reference_text() +
                          "  objects:\n    o0: {position_m: [0.0, 8.0], heading_deg: 30.0, mode: "
                          "upright, footprint_m: [16.0, 10.0], height_m: 8.0}\n    o1: "
                          "{position_m: [-20.0, -18.0], mode: conform, footprint_m: [6.0, 4.0], "
                          "height_m: 3.0, base_offset_m: -0.5}\n")),
                  "objects that shade the clutter against their scenario");
      require(typed.iq != run_simulator(rural.config()).iq, "the objects' shadows change nothing");
    }

    // One point target at the scene reference point: [points, terrain_clutter].
    {
      Example example = reference_example(
          "terrain and a point target",
          replaced(reference_text(),
                   "platform:",
                   "scene:\n  rcs_seed: 1\n  targets:\n    - {id: 1, position_m: [0.0, 0.0, "
                   "0.0], coefficient: [1, 0]}\nplatform:"));
      require(mechanisms(example) == "[points, terrain_clutter]",
              "the scenario with a target binds " + mechanisms(example));
      sim::SimulatorConfig config = rural.config();
      config.scene.max_targets = 1;
      const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
        ok(simulator.update_targets({{Epoch{kRuralEpoch}, still_times}, targets}),
           simulator,
           "update_targets");
      });
      agree_bytes(typed, run_example(example), "terrain and a point target against its scenario");
    }

    // layers_import of the reference's own exported layers.
    {
      const std::filesystem::path directory =
          std::filesystem::temp_directory_path() /
          ("curf-simulator-terrain-layers-" + std::to_string(getpid()));
      std::filesystem::remove_all(directory);
      Example exporting = reference_example("the reference with layers_export", reference_text());
      set_param(exporting, "terrain", "layers_export", ParamTree(directory.string()));
      const Dwell exported = run_example(exporting);
      require(std::filesystem::exists(directory / "layers.json"), "no layers were exported");
      sim::SimulatorConfig config = rural.config();
      sim::Terrain terrain = rural.terrain;
      const std::string path = directory.string();
      terrain.surface.layers_import = path;
      config.terrain = terrain;
      const Dwell typed = run_simulator(config);
      agree_bytes(typed, exported, "layers_import of the exported layers against the export run");
      agree_bytes(typed,
                  run_example(reference_example(kReference, reference_text())),
                  "layers_import against the reference");
      std::filesystem::remove_all(directory);
    }
    std::printf("%zu variants and a point target equal their scenarios; layers_import equals\n",
                cases.size());
  }

  // ------------------------------------------------------------------------------------------
  // terrain.time_domain

  // The reference scene in the time domain: an LFM pulse of 1 us and 150 MHz sampled at 200 MHz
  // from 56.3 us after each transmission, 320 samples (the region's echoes arrive at 56.4 to
  // 56.8 us and last 1 us).
  constexpr double kTdDelay = 5.63e-5, kTdRate = 2.0e8;
  constexpr std::int64_t kTdSamples = 320;

  std::string time_domain_text(std::int64_t epoch, std::int64_t collection) {
    std::string text = reference_text();
    text = replaced(text, "domain: fd", "domain: td");
    text = replaced(text,
                    "epoch_gps_ns: 1300000000000000000",
                    "epoch_gps_ns: " + std::to_string(epoch));
    text =
        replaced(text, "collection_id: 282195190", "collection_id: " + std::to_string(collection));
    const std::size_t ids = text.find("  transmission_ids:");
    const std::size_t end = text.find("  carrier_hz:");
    text.erase(ids, end - ids);
    text = replaced(text,
                    "  samples: 153\n  frequency_step_hz: 986159.4013157894\n",
                    "  samples: " + std::to_string(kTdSamples) + "\n  sample_rate_hz: " +
                        real(kTdRate) + "\n  sample_delay_s: " + real(kTdDelay) + "\n");
    text = replaced(text,
                    "duration: 1.0e-05, bandwidth: 164885851.9",
                    "duration: 1.0e-06, bandwidth: 150000000.0");
    const std::size_t processing = text.find("processing:");
    const std::size_t output = text.find("output:");
    text.replace(processing,
                 output - processing,
                 "processing:\n  image: {center_m: [0.0, 0.0, 0.0], nx: 1, ny: 1, dx_m: 1.0, dy_m: "
                 "1.0, method: exact}\n");
    return text;
  }

  sim::SimulatorConfig time_domain(const Rural& rural) {
    sim::SimulatorConfig config = rural.config();
    config.domain = sim::SampleDomain::time;
    config.timing.transmission_ids = {};
    config.timing.samples = kTdSamples;
    config.timing.sample_rate_hz = kTdRate;
    config.timing.sample_delay_s = kTdDelay;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 1.5e8;
    config.sar = {};
    return config;
  }

  void time_domain_check() {
    const Rural rural;
    const Dwell typed = run_simulator(time_domain(rural));
    require(nontrivial(typed), "the time-domain dwell is all zero");
    agree_bytes(
        typed,
        run_example(reference_example("the time domain", time_domain_text(kRuralEpoch, 282195190))),
        "the reference scene in the time domain against its scenario");
  }

  // ------------------------------------------------------------------------------------------
  // terrain.dwells

  // The platform standing still at kStart on one knot per pulse time of a dwell at `start`.
  struct Mast {
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    Epoch reference{};
    explicit Mast(Epoch start) : reference(start) {
      for (std::int64_t k = 0; k < kPulses; ++k) {
        times.push_back(static_cast<double>(k) * (1.0 / kPrf));
        position.push_back(kStart);
        velocity.push_back({0.0, 0.0, 0.0});
      }
    }
    Mast(const Mast&) = delete;
    Mast& operator=(const Mast&) = delete;
    sim::PlatformTrajectory trajectory() const {
      return {{reference, times}, position, velocity, {}};
    }
  };

  // The reference scenario of dwell k at `epoch` with a standing platform and receiver noise.
  std::string frequency_dwell_text(std::int64_t epoch, std::int64_t k, std::int64_t offset) {
    std::string text = reference_text();
    text = replaced(text,
                    "epoch_gps_ns: 1300000000000000000",
                    "epoch_gps_ns: " + std::to_string(epoch));
    text = replaced(text,
                    "collection_id: 282195190",
                    "collection_id: " + std::to_string(282195190 + k));
    const std::size_t ids = text.find("  transmission_ids:");
    const std::size_t end = text.find("  carrier_hz:");
    std::string list = "  transmission_ids: [";
    for (const std::int64_t id : example_ids(offset))
      list += (list.back() == '[' ? "" : ", ") + std::to_string(id);
    text.replace(ids, end - ids, list + "]\n");
    text = replaced(text, "velocity_m_s: [120.0, 0.0, 0.0]", "velocity_m_s: [0.0, 0.0, 0.0]");
    return replaced(text,
                    "phase_policy: reset}\n",
                    "phase_policy: reset}\n  receiver: {noise: {}}\n");
  }

  std::string time_dwell_text(std::int64_t epoch, std::int64_t k) {
    std::string text = time_domain_text(epoch, 282195190 + k);
    text = replaced(text, "velocity_m_s: [120.0, 0.0, 0.0]", "velocity_m_s: [0.0, 0.0, 0.0]");
    return replaced(text,
                    "phase_policy: reset}\n",
                    "phase_policy: reset}\n  receiver: {noise: {}}\n");
  }

  // Every complex sample value (as its 8 bytes) of `dwell`.
  std::set<std::uint64_t> sample_values(const Dwell& dwell) {
    std::set<std::uint64_t> values;
    for (std::size_t i = 0; i + 8 <= dwell.iq.size(); i += 8) {
      std::uint64_t value = 0;
      std::memcpy(&value, dwell.iq.data() + i, 8);
      values.insert(value);
    }
    return values;
  }

  // Three dwells of `config`, the platform on knots given per dwell, with the route of each.
  std::vector<Dwell> three(const sim::SimulatorConfig& config,
                           const std::string& label,
                           const char* reason,
                           bool timed) {
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup");
    if (timed) std::printf("%s: setup() %.1f ms\n", label.c_str(), seconds_since(begin) * 1e3);
    std::vector<Dwell> dwells;
    for (std::int64_t k = 0; k < 3; ++k) {
      sim::NextDwell next;
      ok(simulator.next_dwell(next), simulator, "next_dwell");
      const Mast mast(next.start);
      ok(simulator.update_platform(mast.trajectory()), simulator, "update_platform");
      begin = std::chrono::steady_clock::now();
      ok(simulator.execute(), simulator, label + ": dwell " + std::to_string(k));
      const double dwell_s = seconds_since(begin);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      if (timed)
        std::printf("%s: dwell %lld %.1f ms, %s (%s)\n",
                    label.c_str(),
                    static_cast<long long>(k),
                    dwell_s * 1e3,
                    record.route == detail::Route::rebuilt ? "rebuilt" : "prepared or in place",
                    record.reason.c_str());
      require(record.route == detail::Route::rebuilt &&
                  record.reason ==
                      (k == 0 ? std::string("the first dwell after setup() cannot be re-armed")
                              : std::string(reason)),
              label + ": dwell " + std::to_string(k) + " took another route (\"" + record.reason +
                  "\")");
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  void dwells() {
    const Rural rural;
    for (const bool frequency : {true, false}) {
      const std::string domain = frequency ? "frequency domain" : "time domain";
      sim::SimulatorConfig config = frequency ? rural.config() : time_domain(rural);
      config.motions = {};
      // setup() takes the standing platform on its knots at config.epoch; each dwell gives its
      // own.
      const Mast at_setup(Epoch{kRuralEpoch});
      std::vector<sim::Platform> platforms(1);
      platforms[0].entity_id = 7;
      platforms[0].trajectory = at_setup.trajectory();
      config.platforms = platforms;
      config.receiver.noise = sim::Noise{};
      config.scene.max_knots = kPulses;
      const char* reason = frequency ? "a stepped-FD timeline cannot restart for a next collection"
                                     : "the terrain models cannot restart for a next collection";
      const std::vector<Dwell> noisy = three(config, domain, reason, true);
      const std::int64_t first = noisy[0].start.gps_ns;
      for (std::int64_t k = 0; k < 3; ++k) {
        const Dwell& dwell = noisy[static_cast<std::size_t>(k)];
        const std::string label = domain + " dwell " + std::to_string(k);
        const auto reference = [&](bool pinned) {
          Example example = reference_example(
              label,
              frequency ? frequency_dwell_text(dwell.start.gps_ns, k, k * (7000000001 + 11 * 79))
                        : time_dwell_text(dwell.start.gps_ns, k));
          if (!frequency && k > 0)
            set_param(example, "timeline", "transmission_id_offset", k * kPulses);
          if (pinned) set_param(example, "terrain_clutter", "motion_reference_epoch_gps_ns", first);
          const Mast mast(dwell.start);
          sample_platform(example, mast.trajectory(), kPulses);
          return run_example(example, kRuralEpoch);
        };
        agree_bytes(dwell, reference(true), label + " against its scenario");
        if (k == 1)
          require(
              compare(dwell, reference(false)).agreement == Agreement::none,
              label + ": its scenario without the motion reference agrees too (negative control)");
      }
      std::set<std::uint64_t> seen;
      std::size_t repeated = 0;
      for (const Dwell& dwell : noisy) {
        const std::set<std::uint64_t> values = sample_values(dwell);
        for (const std::uint64_t value : values) repeated += seen.count(value);
        seen.insert(values.begin(), values.end());
      }
      require(noisy[0].noise_power > 0 && repeated == 0,
              domain + ": " + std::to_string(repeated) + " noisy sample values repeat");
      // Without motion and noise the ground is the same in every dwell.
      sim::SimulatorConfig quiet = config;
      quiet.receiver = {};
      sim::Terrain still = rural.terrain;
      still.clutter.components.motion = false;
      quiet.terrain = still;
      const std::vector<Dwell> ground = three(quiet, domain + ", quiet", reason, false);
      require(nontrivial(ground[0]) && ground[0].iq == ground[1].iq && ground[1].iq == ground[2].iq,
              domain + ": the terrain's draws differ across dwells");
      std::printf(
          "%s: 3 dwells equal their scenarios with the motion reference pinned; the ground "
          "repeats, the noise does not\n",
          domain.c_str());
    }
  }

  // ------------------------------------------------------------------------------------------
  // terrain.refusals

  void still_runs(Simulator& simulator,
                  const sim::SimulatorConfig& config,
                  const std::string& label) {
    ok(simulator.setup(config), simulator, label + ": setup after the refusal");
    ok(simulator.execute(), simulator, label + ": a dwell after the refusal");
  }

  struct Value {
    std::string name;
    std::function<void(sim::Terrain&)> change;
    std::string path;
  };

  void refusals() {
    const Rural rural;
    const sim::SimulatorConfig good = rural.config();
    Simulator simulator;

    // Where terrain is allowed.
    {
      sim::SimulatorConfig pd = good;
      pd.mode = sim::Mode::pulse_doppler;
      pd.domain = sim::SampleDomain::time;
      pd.timing.sample_rate_hz = 2.0e8;
      expect(simulator.setup(pd), StatusCode::invalid_argument, simulator, "terrain", "pd");
      sim::SimulatorConfig fmcw = pd;
      fmcw.mode = sim::Mode::fmcw;
      fmcw.timing.transmission_ids = {};
      fmcw.ramp.duration_s = 1.0e-5;
      fmcw.ramp.slope_hz_per_s = 1.0e12;
      expect(simulator.setup(fmcw), StatusCode::invalid_argument, simulator, "terrain", "fmcw");
      sim::SimulatorConfig bistatic = pd;
      bistatic.antenna = {};
      bistatic.motions = {};
      bistatic.timing.transmission_ids = {};
      std::vector<sim::Platform> pair(2);
      pair[0].role = sim::PlatformRole::transmitter;
      pair[1].role = sim::PlatformRole::receiver;
      pair[1].entity_id = 2;
      bistatic.platforms = pair;
      expect(simulator.setup(bistatic),
             StatusCode::not_supported,
             simulator,
             "terrain",
             "bistatic pulse-Doppler");
    }

    // The values the terrain models refuse, named at their field.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<Value> values{
        {"surface seed -1", [](auto& t) { t.surface.seed = -1; }, "terrain.surface.seed"},
        {"surface origin not finite",
         [&](auto& t) { t.surface.origin_m[0] = nan; },
         "terrain.surface.origin_m"},
        {"surface extent 3000 m",
         [](auto& t) { t.surface.extent_m = {3000.0, 128.0}; },
         "terrain.surface.extent_m"},
        {"surface extent not a whole number of cells",
         [](auto& t) { t.surface.extent_m = {128.3, 128.0}; },
         "terrain.surface.extent_m"},
        {"spacing 0.1 m", [](auto& t) { t.surface.spacing_m = 0.1; }, "terrain.surface.spacing_m"},
        {"a preset that is not an enumerator",
         [](auto& t) { t.surface.preset = static_cast<sim::SurfacePreset>(9); },
         "terrain.surface.preset"},
        {"a style that is not an enumerator",
         [](auto& t) { t.surface.terrain.style = static_cast<sim::ReliefStyle>(9); },
         "terrain.surface.terrain.style"},
        {"elevation range 3000 m",
         [](auto& t) { t.surface.terrain.elevation_range_m = 3000.0; },
         "terrain.surface.terrain.elevation_range_m"},
        {"roughness 1",
         [](auto& t) { t.surface.terrain.roughness = 1.0; },
         "terrain.surface.terrain.roughness"},
        {"fractions summing to 0.5",
         [](auto& t) { t.surface.land_cover.fractions = sim::LandCoverFractions{.grass = 0.5}; },
         "terrain.surface.land_cover.fractions"},
        {"parcel size -1 m",
         [](auto& t) { t.surface.land_cover.parcel_size_m = -1.0; },
         "terrain.surface.land_cover.parcel_size_m"},
        {"hedgerow gap fraction 2",
         [](auto& t) { t.surface.land_cover.hedgerows.gap_fraction = 2.0; },
         "terrain.surface.land_cover.hedgerows.gap_fraction"},
        {"soil moisture 0.5",
         [](auto& t) { t.surface.soil.moisture_mean = 0.5; },
         "terrain.surface.soil.moisture_mean"},
        {"rms height low above high",
         [](auto& t) { t.surface.soil.rms_height_m = std::array<double, 2>{0.02, 0.01}; },
         "terrain.surface.soil.rms_height_m"},
        {"crown scale 3",
         [](auto& t) { t.surface.templates.crown_scale = 3.0; },
         "terrain.surface.templates.crown_scale"},
        {"clump spread 11 dB",
         [](auto& t) { t.surface.templates.foliage_variation.clump_db = 11.0; },
         "terrain.surface.templates.foliage_variation.clump_db"},
        {"clutter seed -1", [](auto& t) { t.clutter.seed = -1; }, "terrain.clutter.seed"},
        {"region extent 0",
         [](auto& t) { t.clutter.region.extent_m = {0.0, 64.0}; },
         "terrain.clutter.region"},
        {"region origin not finite",
         [&](auto& t) { t.clutter.region.origin_m[1] = nan; },
         "terrain.clutter.region.origin_m"},
        {"patch spacing -1 m",
         [](auto& t) { t.clutter.patch_spacing_m = -1.0; },
         "terrain.clutter.patch_spacing_m"},
        {"9 canopy layers",
         [](auto& t) { t.clutter.canopy_layers = 9; },
         "terrain.clutter.canopy_layers"},
        {"wind 1 m/s", [](auto& t) { t.clutter.wind_mps = 1.0; }, "terrain.clutter.wind_mps"},
        {"visibility interval -1 ns",
         [](auto& t) { t.clutter.visibility_interval_ns = -1; },
         "terrain.clutter.visibility_interval_ns"},
        {"footprint radius -1 m",
         [](auto& t) { t.clutter.footprint_radius_m = -1.0; },
         "terrain.clutter.footprint_radius_m"},
        {"tile of 0 carriers",
         [](auto& t) { t.clutter.max_tile_carriers = 0; },
         "terrain.clutter.max_tile_carriers"},
        {"max_trunks -1", [](auto& t) { t.clutter.max_trunks = -1; }, "terrain.clutter.max_trunks"},
        {"max_block_rows 0",
         [](auto& t) { t.clutter.max_block_rows = 0; },
         "terrain.clutter.max_block_rows"},
        {"max_block_rows 2^21",
         [](auto& t) { t.clutter.max_block_rows = std::int64_t{1} << 21; },
         "terrain.clutter.max_block_rows"}};
    for (const Value& value : values) {
      sim::SimulatorConfig config = good;
      sim::Terrain terrain = rural.terrain;
      value.change(terrain);
      config.terrain = terrain;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             value.path,
             value.name);
    }
    still_runs(simulator, good, "values");

    // What the pipeline refuses when it configures or prepares, named at the typed part.
    const std::vector<Value> pipeline{{"a region off the layer grid",
                                       [](auto& t) { t.clutter.region.origin_m = {-32.25, -32.0}; },
                                       "terrain.clutter.region"},
                                      {"a region outside the surface",
                                       [](auto& t) { t.clutter.region.origin_m = {32.0, -32.0}; },
                                       "terrain.clutter.region"},
                                      {"a patch spacing that does not divide the layer spacing",
                                       [](auto& t) { t.clutter.patch_spacing_m = 0.3; },
                                       "terrain.clutter.patch_spacing_m"}};
    for (const Value& value : pipeline) {
      sim::SimulatorConfig config = good;
      sim::Terrain terrain = rural.terrain;
      value.change(terrain);
      config.terrain = terrain;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             value.path,
             value.name);
      std::printf("%s: %s\n", value.name.c_str(), simulator.last_error().message);
    }
    // An automatic patch spacing needs a waveform bandwidth, which the ideal_fd waveform has
    // not.
    {
      sim::SimulatorConfig config = good;
      config.waveform.family = sim::WaveformFamily::ideal_fd;
      config.waveform.pulse_energy_s = 1.0e-5;
      const Status status = simulator.setup(config);
      std::printf("an automatic patch spacing with ideal_fd: %s\n",
                  describe(status, simulator.last_error()).c_str());
      expect(status,
             StatusCode::invalid_argument,
             simulator,
             "terrain.clutter.patch_spacing_m",
             "an automatic patch spacing with the ideal_fd waveform");
    }
    still_runs(simulator, good, "the pipeline's refusals");

    // The rules terrain adds between parts.
    {
      sim::SimulatorConfig config = good;
      config.waveform.carrier_hz = 3.0e9;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "waveform.carrier_hz",
             "a carrier at 3 GHz");
      config.waveform.carrier_hz = 12.5e9;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "waveform.carrier_hz",
             "a carrier at 12.5 GHz");
      config = good;
      config.antenna = {};
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "antenna",
             "scalar antennas");
      // An analytic pattern rolled by its mounting is polarized: it runs.
      sim::AntennaPattern rolled;
      rolled.type = sim::AntennaType::analytic;
      rolled.family = sim::PatternFamily::gaussian;
      rolled.az_beamwidth_rad = rolled.el_beamwidth_rad = 0.5;
      rolled.pattern_to_body = {0.9238795325112867, 0.3826834323650898, 0.0, 0.0};
      config.antenna.transmit = config.antenna.receive = rolled;
      config.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
      ok(simulator.setup(config), simulator, "a rolled analytic pattern");
      config = good;
      config.advanced.pulses_per_block = 32;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "advanced.pulses_per_block",
             "32 pulses per block with max_block_rows 16");
      config = time_domain(rural);
      sim::Terrain terrain = rural.terrain;
      terrain.clutter.footprint_radius_m = 20.0;
      config.terrain = terrain;
      expect(simulator.setup(config),
             StatusCode::not_supported,
             simulator,
             "terrain.clutter.footprint_radius_m",
             "footprint culling in the time domain");
      // A waveform update out of the band is refused at execute(), with the update pending.
      ok(simulator.setup(good), simulator, "setup");
      ok(simulator.execute(), simulator, "a dwell");
      sim::Waveform low = good.waveform;
      low.carrier_hz = 3.0e9;
      ok(simulator.update_waveform(low), simulator, "update_waveform");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "waveform.carrier_hz",
             "a waveform update out of the band");
      ok(simulator.update_waveform(good.waveform), simulator, "update_waveform back");
      ok(simulator.execute(), simulator, "a dwell after the band refusal");
    }

    // A layer directory without its manifest, and one whose listed file is missing, at setup()
    // and at execute().
    {
      const std::filesystem::path directory =
          std::filesystem::temp_directory_path() /
          ("curf-simulator-terrain-refusal-" + std::to_string(getpid()));
      std::filesystem::remove_all(directory);
      std::filesystem::create_directories(directory);
      sim::SimulatorConfig config = good;
      sim::Terrain terrain = rural.terrain;
      const std::string path = directory.string();
      terrain.surface.layers_import = path;
      config.terrain = terrain;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "terrain.surface.layers_import",
             "a directory without layers.json");
      Example exporting = reference_example("the reference with layers_export", reference_text());
      set_param(exporting, "terrain", "layers_export", ParamTree(path));
      (void)run_example(exporting);
      ok(simulator.setup(config), simulator, "setup with the exported layers");
      ok(simulator.execute(), simulator, "a dwell with the exported layers");
      // A layer file or the manifest rewritten between dwells is refused before anything runs;
      // restored (content and time), the next dwell runs.
      for (const char* name : {"elevation.bin", "layers.json"}) {
        const std::filesystem::path file = directory / name;
        const std::string kept = read_file(file.string());
        const std::filesystem::file_time_type time = std::filesystem::last_write_time(file);
        {
          std::ofstream out(file, std::ios::trunc | std::ios::binary);
          out << kept;
        }
        std::filesystem::last_write_time(file, time + std::chrono::seconds(1));
        expect(simulator.execute(),
               StatusCode::invalid_argument,
               simulator,
               "terrain.surface.layers_import",
               std::string("a rewritten ") + name);
        require(std::strstr(simulator.last_error().message, "changed since setup()") != nullptr &&
                    std::strstr(simulator.last_error().message, name) != nullptr,
                std::string("the refusal of a rewritten ") + name +
                    " names the change and file: " + simulator.last_error().message);
        std::filesystem::last_write_time(file, time);
        ok(simulator.execute(),
           simulator,
           std::string("the dwell after ") + name + " was restored");
      }
      // A new setup() takes a rewritten file.
      {
        const std::filesystem::path file = directory / "elevation.bin";
        const std::filesystem::file_time_type time = std::filesystem::last_write_time(file);
        std::filesystem::last_write_time(file, time + std::chrono::seconds(1));
        expect(simulator.execute(),
               StatusCode::invalid_argument,
               simulator,
               "terrain.surface.layers_import",
               "a touched elevation.bin");
        ok(simulator.setup(config), simulator, "setup after the layers changed");
        ok(simulator.execute(), simulator, "a dwell after the new setup()");
      }
      const std::filesystem::path elevation = directory / "elevation.bin";
      const std::filesystem::path aside = directory / "elevation.bin.aside";
      require(std::filesystem::exists(elevation), "the export has no elevation.bin");
      std::filesystem::rename(elevation, aside);
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "terrain.surface.layers_import",
             "a listed file removed before a dwell");
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "terrain.surface.layers_import",
             "a listed file missing at setup()");
      std::filesystem::rename(aside, elevation);
      ok(simulator.setup(config), simulator, "setup with the file back");
      ok(simulator.execute(), simulator, "a dwell with the file back");
      std::filesystem::remove_all(directory);
    }

    // Platform knots that do not cover the first dwell: with the clutter's automatic patch
    // spacing or visibility interval (which read the platform's poses when the pipeline is
    // prepared) setup() refuses them at the coverage path; with both given it takes them and
    // execute() refuses the dwell the same way.
    {
      sim::SimulatorConfig config = good;
      config.motions = {};
      std::vector<double> late_times;
      std::vector<Vec3> positions, velocities;
      for (std::int64_t k = 0; k < kPulses; ++k) {
        late_times.push_back(1.0 + static_cast<double>(k) * (1.0 / kPrf));
        positions.push_back(kStart);
        velocities.push_back({0.0, 0.0, 0.0});
      }
      std::vector<sim::Platform> platforms(1);
      platforms[0].entity_id = 7;
      platforms[0].trajectory = {{Epoch{kRuralEpoch}, late_times}, positions, velocities, {}};
      config.platforms = platforms;
      config.scene.max_knots = kPulses;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "platform.times",
             "knots that do not cover the first dwell, automatic spacing");
      sim::Terrain given = rural.terrain;
      given.clutter.patch_spacing_m = 0.5;
      given.clutter.visibility_interval_ns = 0;
      config.terrain = given;
      ok(simulator.setup(config), simulator, "the same knots with spacing and interval given");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "platform.times",
             "the dwell those knots do not cover");
      still_runs(simulator, good, "uncovered knots");
    }

    // A refusal at prepare: no trunk capacity for the region's trunks. It leaves the Simulator
    // usable.
    {
      sim::SimulatorConfig config = good;
      sim::Terrain terrain = rural.terrain;
      terrain.surface.preset = sim::SurfacePreset::hilly_forest;
      terrain.clutter.max_trunks = 0;
      config.terrain = terrain;
      const Status status = simulator.setup(config);
      std::printf("max_trunks 0 on the hilly forest: %s\n",
                  describe(status, simulator.last_error()).c_str());
      // The executor reports the model's prepare refusal at the execution section.
      require(status.code == StatusCode::invalid_argument &&
                  std::string(simulator.last_error().path) == "$.execution",
              "a trunk capacity below the region's trunks was not refused at prepare");
      still_runs(simulator, good, "max_trunks");
    }
    std::printf("every terrain refusal named its field; the Simulator kept running\n");
  }

  // ------------------------------------------------------------------------------------------
  // terrain.sequence

  void sequence() {
    const Rural rural;
    sim::SimulatorConfig config = rural.config();
    config.scene.max_targets = 1;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    // A first dwell started by execute(start): the scenario at that epoch, whose motion clocks
    // (the platform's, the vegetation's) start there too.
    const std::int64_t start = kRuralEpoch + 500000000;
    ok(simulator.execute(Epoch{start}), simulator, "execute(start)");
    const Dwell first = typed_dwell(simulator);
    agree_bytes(first,
                run_example(reference_example("the reference at the start of execute(start)",
                                              replaced(reference_text(),
                                                       "epoch_gps_ns: 1300000000000000000",
                                                       "epoch_gps_ns: " + std::to_string(start))),
                            kRuralEpoch),
                "a first terrain dwell started by execute(start) against its scenario");
    // Targets added, then removed: the declared delay support stays the configuration's (the
    // point mechanism is bound with the target and not without; mapping.terrain_trees checks
    // the mechanism lists).
    const auto support = [&](const std::string& label) {
      sim::SarDescription description;
      ok(simulator.collection(description), simulator, "collection");
      require(description.delay_support_s == kSupport,
              label + ": the description does not report the configuration's delay support");
    };
    support("no targets");
    const std::vector<double> times{0.0, static_cast<double>(kPulses - 1) * (1.0 / kPrf)};
    sim::TargetTrajectory target;
    target.id = 1;
    const std::vector<Vec3> at(2, Vec3{0.0, 0.0, 0.0}), still(2, Vec3{0.0, 0.0, 0.0});
    target.position_m = at;
    target.velocity_m_s = still;
    const std::vector<sim::TargetTrajectory> targets{target};
    sim::NextDwell next;
    ok(simulator.next_dwell(next), simulator, "next_dwell");
    ok(simulator.update_targets({{next.start, times}, targets}), simulator, "targets added");
    ok(simulator.execute(), simulator, "a dwell with a target");
    support("a target");
    const Dwell with_target = typed_dwell(simulator);
    ok(simulator.update_targets(sim::TargetUpdate{}), simulator, "targets removed");
    ok(simulator.execute(), simulator, "a dwell without targets");
    support("targets removed");
    const Dwell without = typed_dwell(simulator);
    require(nontrivial(with_target) && nontrivial(without) && with_target.iq != without.iq,
            "the dwells with and without the target do not differ");
    std::printf(
        "execute(start) equals its scenario; the delay support stays the configuration's with a "
        "target added and removed\n");
  }

  // ------------------------------------------------------------------------------------------
  // terrain.full_size (manual, not a CTest)

  double number(const ParamTree& value) {
    return value.kind() == ParamKind::integer ? static_cast<double>(value.integer()) : value.real();
  }
  const ParamTree* at(const ParamTree& tree, std::string_view dotted) {
    const ParamTree* node = &tree;
    std::size_t begin = 0;
    while (begin <= dotted.size()) {
      const std::size_t end = std::min(dotted.find('.', begin), dotted.size());
      node = node->find(std::string(dotted.substr(begin, end - begin)));
      require(node != nullptr, "case.json has no " + std::string(dotted));
      begin = end + 1;
    }
    return node;
  }

  // A terrain-only case of the rural example written by its scripts/sar_case.py into the
  // directory CURF_RURAL_CASE (case.json and pipeline.yaml): the example's own pipeline
  // through the harness against the Simulator configured from case.json's settings, and the
  // wall time of setup(), the first dwell and a rebuilt second dwell.
  void full_size() {
    const char* directory = std::getenv("CURF_RURAL_CASE");
    require(directory != nullptr, "set CURF_RURAL_CASE to a sar_case.py output directory");
    const std::string root(directory);
    const ParamTree record = parse_tree(read_file(root + "/case.json"));
    const ParamTree& g = *at(record, "geometry");
    const ParamTree& common = *at(record, "common");
    const auto real = [&](const ParamTree& tree, const char* key) {
      return number(*at(tree, key));
    };
    const auto pair = [&](const ParamTree& tree, const char* key) {
      const ParamTree& list = *at(tree, key);
      return std::array<double, 2>{number(list.items()[0]), number(list.items()[1])};
    };
    const std::int64_t pulses = at(g, "pulses")->integer();
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < pulses; ++k) ids.push_back(7000000001 + 11 * k);
    sim::MotionModel line;
    const ParamTree& start = *at(g, "platform_start_m");
    line.position_m = {number(start.items()[0]),
                       number(start.items()[1]),
                       number(start.items()[2])};
    line.velocity_m_s = {real(g, "speed_mps"), 0.0, 0.0};
    const std::vector<sim::MotionModel> motions{line};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 0;
    const ParamTree& surface = *at(record, "terrain.surface");
    const ParamTree& clutter = *at(record, "terrain.clutter");
    sim::Terrain terrain;
    terrain.surface.seed = at(surface, "seed")->integer();
    terrain.surface.origin_m = pair(surface, "origin_m");
    terrain.surface.extent_m = pair(surface, "extent_m");
    terrain.surface.spacing_m = real(surface, "spacing_m");
    const std::string preset(at(surface, "preset")->string());
    terrain.surface.preset = preset == "flat_farmland"   ? sim::SurfacePreset::flat_farmland
                             : preset == "rolling_mixed" ? sim::SurfacePreset::rolling_mixed
                                                         : sim::SurfacePreset::hilly_forest;
    if (const ParamTree* templates = surface.find("templates"))
      terrain.surface.templates.crown_scale = number(*templates->find("crown_scale"));
    terrain.clutter.seed = at(clutter, "seed")->integer();
    terrain.clutter.region = {pair(clutter, "region.origin_m"), pair(clutter, "region.extent_m")};
    terrain.clutter.canopy_layers =
        static_cast<std::int32_t>(at(clutter, "canopy_layers")->integer());
    terrain.clutter.wind_mps = real(clutter, "wind_mps");
    terrain.clutter.max_block_rows = at(clutter, "max_block_rows")->integer();
    require(clutter.find("components") == nullptr, "the case switches components off");
    const std::string polarization(at(record, "settings.polarization")->string());
    const auto kind = [](char letter) {
      return letter == 'h' ? sim::PolarizationKind::h : sim::PolarizationKind::v;
    };
    sim::SimulatorConfig config;
    config.mode = sim::Mode::sar;
    config.domain = sim::SampleDomain::frequency;
    config.timing.prf_hz = real(g, "prf_hz");
    config.timing.pulses = pulses;
    config.timing.samples = at(g, "samples")->integer();
    config.timing.transmission_ids = ids;
    config.timing.first_window = 1000000;
    config.timing.collection_id = 282195190;
    config.waveform.carrier_hz = real(g, "carrier_hz");
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-5;
    config.waveform.bandwidth_hz = real(g, "waveform_bandwidth_hz");
    config.antenna.transmit = polarized(kind(polarization[0]));
    config.antenna.receive = polarized(kind(polarization[1]));
    config.platforms = platforms;
    config.motions = motions;
    config.scene.rcs_seed = 1;
    config.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
    config.advanced.device_memory_budget_bytes =
        at(common, "execution.device_budget_bytes")->integer();
    config.advanced.pinned_budget_bytes = at(common, "execution.pinned_budget_bytes")->integer();
    config.advanced.host_budget_bytes = at(common, "execution.host_budget_bytes")->integer();
    config.advanced.pulses_per_block = at(g, "pulses_per_block")->integer();
    config.epoch = Epoch{at(common, "execution.epoch_gps_ns")->integer()};
    config.sar.scene_reference_m = {0.0, 0.0, 0.0};
    config.sar.delay_support_s = pair(g, "delay_support_s");
    config.sar.frequency_step_hz = real(g, "frequency_step_hz");
    config.terrain = terrain;

    // The pipeline with the Simulator's run identity: execution.run_id and each block's
    // scenario_id and scene_version 1 (the run context of run_example).
    Example example =
        reduce(root + "/pipeline.yaml", parse_tree(read_file(root + "/pipeline.yaml")));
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
    std::string dropped;
    for (const std::string& stage : example.dropped) dropped += " " + stage;
    std::printf("%s: dropped stages:%s\n", root.c_str(), dropped.c_str());
    auto begin = std::chrono::steady_clock::now();
    const Dwell reference = run_example(example);
    std::printf("the example's pipeline: %.1f s\n", seconds_since(begin));
    Simulator simulator;
    begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "dwell 0");
    const double first_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    require_agreement(compare(typed, reference), "the full-size case against the Simulator");
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "dwell 1");
    const double second_s = seconds_since(begin);
    detail::DwellRecord record_1;
    require(detail::dwell_record(simulator, record_1) && record_1.route == detail::Route::rebuilt,
            "dwell 1 was not rebuilt");
    std::printf("[1, %lld, %lld]: setup() %.1f s, dwell 0 %.1f s, dwell 1 (rebuilt: %s) %.1f s\n",
                static_cast<long long>(typed.pulses),
                static_cast<long long>(typed.samples),
                setup_s,
                first_s,
                record_1.reason.c_str(),
                second_s);
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"terrain.full_size", full_size},
      {"terrain.example", example},
      {"terrain.variants", variants},
      {"terrain.time_domain", time_domain_check},
      {"terrain.dwells", dwells},
      {"terrain.sequence", sequence},
      {"terrain.refusals", refusals}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

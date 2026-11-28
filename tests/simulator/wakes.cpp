// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator with vessel wakes (SimulatorConfig::wakes): the wake references
 * against the Simulator, variants against their scenarios, several rebuilt dwells against the
 * scenario configured for each, what repeats, restarts and continues across dwells, the
 * refusals and the cost of a dwell.
 *
 * The references are scenario files beside this one: tests/simulator/sea_x_ss3_32m.yaml (the
 * sea-clutter SAR example at test size) with `wakes: {vessels: []}`, and
 * tests/simulator/wake_box_32m.yaml and wake_kelvin_32m.yaml (the same collection with a
 * procedural 60 m box hull on a constant-velocity track and its wake, the Kelvin waves off and
 * on; their headers say how they were derived).
 *
 * Each check is one CTest (simulator.wakes.<check>), selected by its name:
 * - wakes.none (every build): a wake without vessels, in the frequency domain and in
 *   pulse-Doppler: its scenario through the example harness equals the plain sea's scenario,
 *   and the Simulator equals both, byte for byte.
 * - wakes.box: wake_box_32m.yaml through the harness against the Simulator, byte for byte, and
 *   unlike the plain sea. Prints the wall time of setup() and the dwell.
 * - wakes.kelvin: wake_kelvin_32m.yaml the same way, unlike the box without Kelvin.
 * - wakes.variants: against the box's scenario changed the same way, byte for byte: a vessel
 *   whose mesh also scatters (PO, in mesh_scatter), the mesh's linear keys in place of the track,
 *   a point target ([points] in scatter, [ocean] in sea_scatter), SAR's time domain and
 *   pulse-Doppler with the Kelvin wake off and on. The wake's model parameters (components,
 *   evaluation, frozen epoch, fade threshold, vessel overrides, two vessels) are
 *   mapping.wake_trees's: the typed pipeline equals the scenario expansion without a GPU.
 * - wakes.dwells: in pulse-Doppler with Kelvin on, three dwells with the per-pulse evaluation and
 *   two frozen; in the frequency domain, two dwells. Each after the first is rebuilt (route and
 *   reason asserted) and each equals byte for byte the scenario configured for it (its epoch,
 *   collection ID and IDs, the sea's time origin and the track's reference at the first dwell's
 *   start). Then what restarts and continues: with the sea clutter's per-patch recursions off, a
 *   wake without vessels, the box with every component off and the box's film, bubbles and foam
 *   continue one collection twice as long byte for byte; with Kelvin on as well the difference
 *   is printed. Prints the wall time of setup() and of each dwell.
 * - wakes.refusals (every build): every typed refusal at its path and code, the refusals when the
 *   pipeline is prepared, after which the Simulator still sets up and runs, and, in a build
 *   without the complex scene, the not_supported refusal of a vessel.
 * - wakes.example: the wake-sar example's case fdr7-u7-xvv30 with the feeder (see
 *   example()).
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>

#include "example.hpp"
#include "internal.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;

  constexpr const char* kSea = "tests/simulator/sea_x_ss3_32m.yaml";
  constexpr const char* kBox = "tests/simulator/wake_box_32m.yaml";
  constexpr const char* kKelvin = "tests/simulator/wake_kelvin_32m.yaml";
  constexpr std::int64_t kEpoch = 1300000000000000000;
  constexpr std::int64_t kPulses = 64, kSteps = 281;
  constexpr double kPrf = 94.92347542178521;
  constexpr double kStep = 1213346.1791552044;
  constexpr double kSrpY = 2800.830152838839;
  const Vec3 kStart{-49.77693851815711, 0.0, 4000.0};
  constexpr std::array<double, 2> kSupport{-3.288692654972378e-07, 3.2944955154893753e-07};
  const char* const kSeaReason =
      "the ocean surface and sea clutter cannot restart for a next collection";

  std::string text_of(const char* relative) { return read_file(repository_path(relative)); }

  Example reference_example(const std::string& label, const std::string& text) {
    Example example = example_from_scenario_text(label, text);
    return example;
  }

  std::string mechanisms(const Example& example, const char* stage = "scatter") {
    const ParamTree* found = example.pipeline.find("stages")->find(stage);
    if (found == nullptr) return "(none)";
    std::string list;
    for (const ParamTree& item : found->find("models")->find("mechanism")->items())
      list += (list.empty() ? "" : ", ") + std::string(item.string());
    return "[" + list + "]";
  }

  // The slot `slot` of model `model` in the reduced pipeline of `example`, as text.
  std::string slot_of(const Example& example, const char* model, const char* slot) {
    const ParamTree* found = example.pipeline.find("models")->find(model);
    if (found == nullptr || found->find("models") == nullptr) return "(none)";
    const ParamTree* value = found->find("models")->find(slot);
    if (value == nullptr) return "(none)";
    if (value->kind() == ParamKind::string) return std::string(value->string());
    std::string list;
    for (const ParamTree& item : value->items())
      list += (list.empty() ? "" : ", ") + std::string(item.string());
    return "[" + list + "]";
  }

  sim::AntennaPattern polarized(sim::PolarizationKind kind) {
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::polarized;
    pattern.family = sim::PatternFamily::isotropic;
    pattern.power_gain = 1.0;
    pattern.polarization.kind = kind;
    return pattern;
  }

  std::vector<std::int64_t> example_ids(std::int64_t pulses, std::int64_t offset = 0) {
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < pulses; ++k) ids.push_back(7000000001 + 11 * k + offset);
    return ids;
  }

  // The sea of sea_x_ss3_32m.yaml.
  sim::Sea example_sea() {
    sim::Sea sea;
    sim::OceanSurface& s = sea.surface;
    s.seed = 7;
    s.sea_state = 3;
    s.direction_deg = 270.0;
    s.current_mps = std::array<double, 2>{0.0, 0.0};
    s.choppiness = 1.0;
    s.mean_level_m = 0.0;
    s.region.center_m = std::array<double, 2>{0.0, kSrpY};
    s.region.extent_m = std::array<double, 2>{160.0, 160.0};
    s.region.spacing_m = 0.5;
    s.second_order = {true, 8};
    sim::SeaClutter& c = sea.clutter.emplace();
    c.seed = 3;
    c.region = {{-16.0, kSrpY - 16.0}, {32.0, 32.0}};
    c.patch_spacing_m = 1.0;
    return sea;
  }

  sim::Mesh box_hull(std::int64_t id) {
    sim::Mesh hull;
    hull.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                               .size_x_m = 60.0,
                                               .size_y_m = 10.0,
                                               .size_z_m = 8.0};
    hull.mesh.id = id;
    hull.kinematics = 0;
    return hull;
  }

  // The collection of the references: the frequency domain, a linear platform from kStart at
  // 150 m/s (motion 1), the box on its constant-velocity track (motion 0, so that its entity ID
  // is the scenario's 8) and the box's wake, Kelvin off.
  struct Spot {
    std::vector<std::int64_t> ids = example_ids(kPulses);
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    std::vector<sim::Mesh> meshes{box_hull(1)};
    std::vector<sim::WakeVessel> vessels{sim::WakeVessel{.mesh = 0, .bubble_source_m = 4.543}};
    sim::Wakes wakes;
    Spot() {
      sim::MotionModel track;
      track.kind = sim::MotionKind::track;
      track.track = sim::TrackKind::constant_velocity;
      track.position_m = {48.0, kSrpY, 0.0};
      track.speed_m_s = 7.0;
      sim::MotionModel line;
      line.position_m = kStart;
      line.velocity_m_s = {150.0, 0.0, 0.0};
      motions = {track, line};
      sim::Platform platform;
      platform.entity_id = 7;
      platform.motion = 1;
      platforms = {platform};
      wakes.components.kelvin = false;
      wakes.max_age_s = 120.0;
      wakes.vessels = vessels;
    }
    Spot(const Spot&) = delete;
    Spot& operator=(const Spot&) = delete;
    // The plain sea of sea_x_ss3_32m.yaml, without meshes or wakes.
    sim::SimulatorConfig sea_config() const {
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
      value.waveform.bandwidth_hz = 373710623.179803;
      value.antenna.transmit = value.antenna.receive = polarized(sim::PolarizationKind::v);
      value.platforms = platforms;
      value.motions = motions;
      value.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
      value.advanced.device_memory_budget_bytes = 60000000000;
      value.advanced.pinned_budget_bytes = 268435456;
      value.advanced.host_budget_bytes = 1073741824;
      value.advanced.pulses_per_block = 16;
      value.epoch = Epoch{kEpoch};
      value.sar.scene_reference_m = {0.0, kSrpY, 0.0};
      value.sar.delay_support_s = kSupport;
      value.sar.frequency_step_hz = kStep;
      value.sea = example_sea();
      return value;
    }
    // wake_box_32m.yaml.
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value = sea_config();
      value.meshes = meshes;
      value.wakes = wakes;
      return value;
    }
  };

  // ------------------------------------------------------------------------------------------
  // wakes.none

  // The pulse-Doppler sea of tests/simulator/sea.cpp (a 60 m mast over a 20 m region).
  const char* const kPdText = R"(curf: {scenario: 1}
mode: pd
epoch_gps_ns: 1300000000000000000
platform: {position_m: [0.0, 0.0, 60.0]}
radar:
  carrier_hz: 9650000000.0
  pulses: 32
  prf_hz: 1000.0
  samples: 200
  sample_rate_hz: 100000000.0
  sample_delay_s: 5.0e-07
  waveform: {family: lfm, duration: 1.0e-07, bandwidth: 50000000.0}
  antenna: {type: polarized, family: isotropic, power_gain: 1.0, polarization: {kind: H}}
output: {dir: simulator-wake-output}
sea:
  surface:
    seed: 7
    sea_state: 3
    region: {center_m: [90.0, 0.0], extent_m: [64.0, 64.0], spacing_m: 0.25}
    second_order: {enabled: false}
  clutter:
    seed: 3
    region: {origin_m: [80.0, -10.0], extent_m: [20.0, 20.0]}
    patch_spacing_m: 1.0
)";

  struct Mast {
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    Mast() {
      sim::MotionModel still;
      still.position_m = {0.0, 0.0, 60.0};
      motions = {still};
      sim::Platform platform;
      platform.motion = 0;
      platforms = {platform};
    }
    Mast(const Mast&) = delete;
    Mast& operator=(const Mast&) = delete;
    static sim::Sea sea() {
      sim::Sea sea;
      sea.surface.seed = 7;
      sea.surface.sea_state = 3;
      sea.surface.region.center_m = std::array<double, 2>{90.0, 0.0};
      sea.surface.region.extent_m = std::array<double, 2>{64.0, 64.0};
      sea.surface.region.spacing_m = 0.25;
      sea.surface.second_order.enabled = false;
      sea.clutter.emplace().seed = 3;
      sea.clutter->region = {{80.0, -10.0}, {20.0, 20.0}};
      sea.clutter->patch_spacing_m = 1.0;
      return sea;
    }
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.timing.prf_hz = 1000.0;
      value.timing.pulses = 32;
      value.timing.samples = 200;
      value.timing.sample_rate_hz = 1.0e8;
      value.timing.sample_delay_s = 5.0e-7;
      value.waveform.carrier_hz = 9.65e9;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 1.0e-7;
      value.waveform.bandwidth_hz = 5.0e7;
      value.antenna.transmit = value.antenna.receive = polarized(sim::PolarizationKind::h);
      value.platforms = platforms;
      value.motions = motions;
      value.epoch = Epoch{kEpoch};
      value.sea = sea();
      return value;
    }
  };

  void none() {
    const Spot spot;
    const Mast mast;
    struct Case {
      std::string name, text;
      sim::SimulatorConfig config;
    };
    const std::vector<Case> cases{{"the frequency domain", text_of(kSea), spot.sea_config()},
                                  {"pulse-Doppler", kPdText, mast.config()}};
    for (const Case& c : cases) {
      const Example plain = reference_example(c.name + ", the plain sea", c.text);
      const Example example =
          reference_example(c.name + ", a wake without vessels", c.text + "wakes: {vessels: []}\n");
      require(mechanisms(example, "sea_scatter") == "[ocean]" &&
                  slot_of(example, "ocean", "sea") == "wake" &&
                  slot_of(example, "wake", "sea") == "sea" &&
                  slot_of(example, "wake", "vessels") == "(none)",
              c.name + ": the wake's scenario does not bind the wake as the clutter's sea alone");
      const Dwell expected = run_example(plain);
      const Dwell wake = run_example(example);
      require(nontrivial(expected), c.name + ": the plain sea is all zero");
      agree_bytes(wake, expected, c.name + ": a wake without vessels against the plain sea");
      sim::SimulatorConfig config = c.config;
      config.wakes = sim::Wakes{};
      const Dwell typed = run_simulator(config);
      agree_bytes(typed, wake, c.name + ": the Simulator against its scenario");
      agree_bytes(run_simulator(c.config),
                  typed,
                  c.name + ": the Simulator's plain sea against its wake without vessels");
      std::printf("%s: a wake without vessels equals the plain sea, byte for byte\n",
                  c.name.c_str());
    }
  }

  // ------------------------------------------------------------------------------------------
  // wakes.box and wakes.kelvin

  void against_reference(const char* relative, const sim::SimulatorConfig& config) {
    const Example reference = reference_example(relative, text_of(relative));
    require(mechanisms(reference, "sea_scatter") == "[ocean]" &&
                slot_of(reference, "ocean", "sea") == "wake" &&
                slot_of(reference, "wake", "vessels") == "[mesh_boat]",
            std::string(relative) + ": the scenario does not bind the wake");
    auto begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(reference);
    const double reference_s = seconds_since(begin);
    Simulator simulator;
    begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "execute");
    const double dwell_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    require(nontrivial(typed), std::string(relative) + ": the dwell is all zero");
    agree_bytes(typed, expected, std::string(relative) + " against the Simulator");
    const Spot spot;
    const Dwell plain = run_simulator(spot.sea_config());
    require(typed.iq != plain.iq, std::string(relative) + ": the wake changes nothing");
    std::printf(
        "%s: [1, %lld, %lld] equal byte for byte; reference run %.1f s; Simulator setup() %.1f "
        "s, first dwell %.1f s\n",
        relative,
        static_cast<long long>(typed.pulses),
        static_cast<long long>(typed.samples),
        reference_s,
        setup_s,
        dwell_s);
  }

  void box() {
    const Spot spot;
    against_reference(kBox, spot.config());
  }

  void kelvin() {
    const Spot spot;
    sim::SimulatorConfig config = spot.config();
    sim::Wakes wakes = spot.wakes;
    wakes.components.kelvin = true;
    wakes.kelvin_k_max_rad_m = 0.39269908169872414;
    wakes.kelvin_history_s = 30.0;
    config.wakes = wakes;
    against_reference(kKelvin, config);
    const Dwell without = run_simulator(spot.config());
    require(run_simulator(config).iq != without.iq, "the Kelvin waves change nothing");
  }

  // ------------------------------------------------------------------------------------------
  // wakes.variants

  const std::string kWakeHead =
      "wakes:\n  components: {kelvin: false, film: true, bubbles: true, foam: true}\n  "
      "max_age_s: 120.0\n";
  const std::string kVessel = "    - {mesh: boat, bubble_source_m: 4.543}\n";

  struct Variant {
    std::string name;
    std::function<void(sim::SimulatorConfig&)> typed;
    std::function<std::string(std::string)> text;
    std::string sea_scatter = "[ocean]", mesh_scatter = "(none)";
  };

  // The reference scenario in SAR's time domain (sea.time_domain's collection): an LFM pulse of
  // 1 us and 150 MHz sampled at 200 MHz from 32 us after each transmission, 240 samples.
  constexpr double kTdDelay = 3.2e-5, kTdRate = 2.0e8;
  constexpr std::int64_t kTdSamples = 240;

  std::string time_domain_text(std::string text) {
    text = replaced(text, "domain: fd", "domain: td");
    const std::size_t ids = text.find("  transmission_ids:");
    const std::size_t end = text.find("  carrier_hz:");
    text.erase(ids, end - ids);
    text = replaced(text,
                    "  samples: 281\n  frequency_step_hz: 1213346.1791552044\n",
                    "  samples: " + std::to_string(kTdSamples) + "\n  sample_rate_hz: " +
                        real(kTdRate) + "\n  sample_delay_s: " + real(kTdDelay) + "\n");
    text = replaced(text,
                    "duration: 1.0e-05, bandwidth: 373710623.179803",
                    "duration: 1.0e-06, bandwidth: 150000000.0");
    const std::size_t processing = text.find("processing:");
    const std::size_t output = text.find("output:");
    text.replace(processing,
                 output - processing,
                 "processing:\n  image: {center_m: [0.0, 0.0, 0.0], nx: 1, ny: 1, dx_m: 1.0, dy_m: "
                 "1.0, method: exact}\n");
    return text;
  }

  void time_domain(sim::SimulatorConfig& config) {
    config.domain = sim::SampleDomain::time;
    config.timing.transmission_ids = {};
    config.timing.samples = kTdSamples;
    config.timing.sample_rate_hz = kTdRate;
    config.timing.sample_delay_s = kTdDelay;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 1.5e8;
    config.sar = {};
  }

  // The box and its wake over the pulse-Doppler sea: the hull along +x at y = 0, its stern 2 m
  // beyond the region's far edge (x = 100 m), the wake trailing across the region.
  const std::string kPdWake =
      "kinematics:\n  boat_track: {type: track, kind: constant_velocity, position_m: [132.0, 0.0, "
      "0.0], heading_rad: 0.0, speed_m_s: 7.0}\nmeshes:\n  boat:\n    mesh: {id: 1, procedural: "
      "{shape: box, size_x_m: 60.0, size_y_m: 10.0, size_z_m: 8.0}}\n    kinematics: "
      "boat_track\n";

  // Mast with the box on motion 0 (the track) and the radar on motion 1.
  struct MastWake {
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    std::vector<sim::Mesh> meshes{box_hull(1)};
    std::vector<sim::WakeVessel> vessels{sim::WakeVessel{.mesh = 0, .bubble_source_m = 4.543}};
    sim::Wakes wakes;
    MastWake() {
      sim::MotionModel track;
      track.kind = sim::MotionKind::track;
      track.track = sim::TrackKind::constant_velocity;
      track.position_m = {132.0, 0.0, 0.0};
      track.speed_m_s = 7.0;
      sim::MotionModel still;
      still.position_m = {0.0, 0.0, 60.0};
      motions = {track, still};
      sim::Platform platform;
      platform.motion = 1;
      platforms = {platform};
      wakes.components.kelvin = false;
      wakes.max_age_s = 120.0;
      wakes.vessels = vessels;
    }
    MastWake(const MastWake&) = delete;
    MastWake& operator=(const MastWake&) = delete;
    sim::SimulatorConfig config() const {
      const Mast mast;
      sim::SimulatorConfig value = mast.config();
      value.platforms = platforms;
      value.motions = motions;
      value.meshes = meshes;
      value.wakes = wakes;
      return value;
    }
    static std::string text() {
      return std::string(kPdText) + kPdWake + kWakeHead + "  vessels:\n" + kVessel;
    }
  };

  // The wake's model parameters (components, evaluation, frozen epoch, fade threshold, vessel
  // overrides, two vessels) reach the pipeline as mapping.wake_trees checks without a GPU; these
  // variants run what the tree does not settle: the routing of a hull that also scatters (PO, in
  // mesh_scatter), the mesh's linear keys in place of a track, a point target, SAR's time domain
  // and pulse-Doppler with the Kelvin wake off and on.
  void variants() {
    const Spot spot;
    const std::string base = text_of(kBox);
    // The box on its own linear keys (no track): the radar is motion 0.
    const std::vector<sim::MotionModel> line_motions{spot.motions[1]};
    std::vector<sim::Platform> line_platforms = spot.platforms;
    line_platforms[0].motion = 0;
    std::vector<sim::Mesh> line_meshes{box_hull(1)};
    line_meshes[0].kinematics = std::nullopt;
    line_meshes[0].position_m = {48.0, kSrpY, 0.0};
    line_meshes[0].velocity_m_s = {7.0, 0.0, 0.0};
    std::vector<sim::Mesh> po_meshes{box_hull(1)};
    po_meshes[0].scattering.method = sim::MeshMethod::po;
    po_meshes[0].scattering.max_tile_m = 2.0;
    const std::vector<Variant> cases{
        {"a vessel whose mesh scatters (PO)",
         [&](sim::SimulatorConfig& c) { c.meshes = po_meshes; },
         [](std::string text) {
           return replaced(text,
                           "    kinematics: boat_track\n",
                           "    kinematics: boat_track\n    scattering: {method: po, max_tile_m: "
                           "2.0}\n");
         },
         "[ocean]",
         "[mesh_boat_po]"},
        {"the mesh's linear keys",
         [&](sim::SimulatorConfig& c) {
           c.motions = line_motions;
           c.platforms = line_platforms;
           c.meshes = line_meshes;
         },
         [](std::string text) {
           const std::size_t from = text.find("kinematics:\n  boat_track:");
           const std::size_t to = text.find("meshes:\n");
           text.erase(from, to - from);
           return replaced(text,
                           "    kinematics: boat_track\n",
                           "    position_m: [48.0, " + real(kSrpY) +
                               ", 0.0]\n    velocity_m_s: [7.0, 0.0, 0.0]\n");
         }},
        {"SAR's time domain", time_domain, time_domain_text}};
    const Dwell reference = run_simulator(spot.config());
    for (const Variant& v : cases) {
      sim::SimulatorConfig config = spot.config();
      v.typed(config);
      const Example example = reference_example(v.name, v.text(base));
      require(mechanisms(example, "sea_scatter") == v.sea_scatter &&
                  mechanisms(example, "mesh_scatter") == v.mesh_scatter,
              v.name + ": the scenario binds " + mechanisms(example, "sea_scatter") + " and " +
                  mechanisms(example, "mesh_scatter"));
      const Dwell typed = run_simulator(config);
      require(nontrivial(typed), v.name + ": the dwell is all zero");
      agree_bytes(typed, run_example(example), v.name + " against its scenario");
      std::printf("%s: %s\n",
                  v.name.c_str(),
                  typed.iq == reference.iq ? "the box's bytes" : "differs from the box");
    }

    // One point target 5 m from the scene reference point, inside the delay support: [points]
    // in scatter, [ocean] in sea_scatter.
    {
      Example example = reference_example(
          "the wake and a point target",
          replaced(base,
                   "platform:",
                   "scene:\n  rcs_seed: 1\n  targets:\n    - {id: 1, position_m: [5.0, " +
                       real(kSrpY) + ", 0.0], coefficient: [1, 0]}\nplatform:"));
      require(mechanisms(example) == "[points]" && mechanisms(example, "sea_scatter") == "[ocean]",
              "the scenario with a target binds " + mechanisms(example) + " and " +
                  mechanisms(example, "sea_scatter"));
      sim::SimulatorConfig config = spot.config();
      config.scene.rcs_seed = 1;
      config.scene.max_targets = 1;
      const std::vector<double> times{0.0, static_cast<double>(kPulses - 1) * (1.0 / kPrf)};
      sim::TargetTrajectory target;
      target.id = 1;
      const std::vector<Vec3> at(2, Vec3{5.0, kSrpY, 0.0}), still(2, Vec3{0.0, 0.0, 0.0});
      target.position_m = at;
      target.velocity_m_s = still;
      const std::vector<sim::TargetTrajectory> targets{target};
      const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
        ok(simulator.update_targets({{Epoch{kEpoch}, times}, targets}),
           simulator,
           "update_targets");
      });
      agree_bytes(typed, run_example(example), "the wake and a point target against its scenario");
    }

    // Pulse-Doppler: the box and its wake over the mast's sea, Kelvin off and on.
    {
      const MastWake mast;
      for (const bool kelvin_on : {false, true}) {
        sim::SimulatorConfig config = mast.config();
        std::string text = MastWake::text();
        if (kelvin_on) {
          sim::Wakes w = mast.wakes;
          w.components.kelvin = true;
          w.kelvin_k_max_rad_m = 0.39269908169872414;
          w.kelvin_history_s = 30.0;
          config.wakes = w;
          text = replaced(text, "kelvin: false", "kelvin: true");
          text = replaced(text,
                          "  max_age_s: 120.0\n",
                          "  max_age_s: 120.0\n  kelvin_k_max_rad_m: 0.39269908169872414\n  "
                          "kelvin_history_s: 30.0\n");
        }
        const std::string name = std::string("pulse-Doppler, Kelvin ") + (kelvin_on ? "on" : "off");
        const Dwell typed = run_simulator(config);
        require(nontrivial(typed), name + ": the dwell is all zero");
        agree_bytes(typed,
                    run_example(reference_example(name, text)),
                    name + " against its scenario");
        const Mast plain_mast;
        require(typed.iq != run_simulator(plain_mast.config()).iq,
                name + ": the wake changes nothing");
      }
    }
    std::printf("%zu variants and the target and pulse-Doppler cases equal their scenarios\n",
                cases.size());
  }

  // ------------------------------------------------------------------------------------------
  // wakes.dwells

  // `count` dwells of `config`, the first at `first_start` (or config.epoch), each after the
  // first rebuilt for `reason` (the sea's, or in the frequency domain the timeline's, which the
  // mode's reasons precede); prints their wall times.
  std::vector<Dwell> run_dwells(const sim::SimulatorConfig& config,
                                const std::string& label,
                                std::optional<Epoch> first_start,
                                std::int64_t count,
                                const char* reason = kSeaReason) {
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup");
    std::printf("%s: setup() %.2f s\n", label.c_str(), seconds_since(begin));
    std::vector<Dwell> dwells;
    for (std::int64_t k = 0; k < count; ++k) {
      begin = std::chrono::steady_clock::now();
      if (k == 0 && first_start)
        ok(simulator.execute(*first_start), simulator, label + ": dwell 0");
      else
        ok(simulator.execute(), simulator, label + ": dwell " + std::to_string(k));
      const double dwell_s = seconds_since(begin);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      std::printf("%s: dwell %lld %.2f s, %s (%s)\n",
                  label.c_str(),
                  static_cast<long long>(k),
                  dwell_s,
                  record.route == detail::Route::rebuilt ? "rebuilt" : "prepared",
                  record.reason.c_str());
      if (k > 0)
        require(record.route == detail::Route::rebuilt && record.reason == reason,
                label + ": dwell " + std::to_string(k) + " took another route (\"" + record.reason +
                    "\")");
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  // The sea's time origin and the box's track reference at `origin`, written into `text`.
  std::string pinned(std::string text, std::int64_t origin) {
    const std::string at = std::to_string(origin);
    text = replaced(text,
                    "  surface:\n    seed: 7\n",
                    "  surface:\n    epoch_gps_ns: " + at + "\n    seed: 7\n");
    return replaced(text,
                    "boat_track: {type: track,",
                    "boat_track: {type: track, reference_epoch_gps_ns: " + at + ",");
  }

  // The pulse-Doppler scenario of dwell k at `epoch`, with receiver noise.
  std::string pd_dwell_text(const std::string& base, std::int64_t epoch, std::int64_t k) {
    std::string text = replaced(base,
                                "epoch_gps_ns: 1300000000000000000",
                                "epoch_gps_ns: " + std::to_string(epoch));
    text = replaced(text, "radar:\n", "radar:\n  collection_id: " + std::to_string(1 + k) + "\n");
    return replaced(text,
                    "polarization: {kind: H}}\n",
                    "polarization: {kind: H}}\n  receiver: {noise: {}}\n");
  }

  // The largest |IQ difference| of `a` against `b`'s pulses from `first` on, and `b`'s peak there.
  std::pair<double, double> difference(const Dwell& a, const Dwell& b, std::int64_t first) {
    const std::vector<float> x = components(a), y = components(b);
    const std::size_t offset = static_cast<std::size_t>(first * b.samples) * 2;
    // A nonfinite sample in either dwell is an infinite difference: std::max would drop a NaN,
    // and a byte-for-byte check could then pass on broken data.
    constexpr double kInfinite = std::numeric_limits<double>::infinity();
    double largest = 0, peak = 0;
    for (std::size_t i = 0; i + 1 < x.size(); i += 2) {
      const double re = y[offset + i], im = y[offset + i + 1];
      const double gap = std::hypot(double(x[i]) - re, double(x[i + 1]) - im);
      peak = std::max(peak, std::hypot(re, im));
      largest = std::max(largest, std::isfinite(gap) ? gap : kInfinite);
    }
    return {largest, peak};
  }

  void dwells() {
    const MastWake mast;
    constexpr std::int64_t kPdPulses = 32;
    // Dwells with Kelvin on, the first 0.25 s after config.epoch: three with the per-pulse
    // evaluation (the third's pins still at the first dwell's start) and two with the frozen
    // evaluation (which freezes at each dwell's own run center).
    for (const bool frozen : {false, true}) {
      const std::int64_t count = frozen ? 2 : 3;
      sim::SimulatorConfig config = mast.config();
      config.receiver.noise = sim::Noise{};
      sim::Wakes w = mast.wakes;
      w.components.kelvin = true;
      w.kelvin_k_max_rad_m = 0.39269908169872414;
      w.kelvin_history_s = 30.0;
      if (frozen) w.evaluation = sim::WakeEvaluation::frozen;
      config.wakes = w;
      std::string base = MastWake::text();
      base = replaced(base, "kelvin: false", "kelvin: true");
      base =
          replaced(base,
                   "  max_age_s: 120.0\n",
                   std::string("  max_age_s: 120.0\n  kelvin_k_max_rad_m: 0.39269908169872414\n  "
                               "kelvin_history_s: 30.0\n") +
                       (frozen ? "  evaluation: frozen\n" : ""));
      const std::string label =
          std::string("pulse-Doppler, Kelvin on") + (frozen ? ", frozen" : ", per pulse");
      const Epoch first{kEpoch + 250000000};
      const std::vector<Dwell> noisy = run_dwells(config, label, first, count);
      const std::int64_t origin = noisy[0].start.gps_ns;
      require(origin == first.gps_ns, "dwell 0 did not start where execute(start) put it");
      for (std::int64_t k = 0; k < count; ++k) {
        const Dwell& dwell = noisy[static_cast<std::size_t>(k)];
        const std::string name = label + ", dwell " + std::to_string(k);
        const auto reference = [&](bool pin) {
          std::string text = pd_dwell_text(base, dwell.start.gps_ns, k);
          if (pin) text = pinned(text, origin);
          Example example = reference_example(name, text);
          if (k > 0) set_param(example, "timeline", "transmission_id_offset", k * kPdPulses);
          return run_example(example, kEpoch);
        };
        agree_bytes(dwell, reference(true), name + " against its scenario");
        if (k == 1)
          require(compare(dwell, reference(false)).agreement == Agreement::none,
                  name + ": its scenario without the pins agrees too (negative control)");
      }
      std::printf("%s: %lld dwells equal their scenarios with the sea and the track pinned\n",
                  label.c_str(),
                  static_cast<long long>(count));
    }

    // The frequency domain, two dwells (the second rebuilt for the timeline, pinned and its IDs
    // moved; sea.dwells runs a third): the platform standing still, the IDs moving by the
    // largest ID.
    {
      const Spot spot;
      sim::SimulatorConfig config = spot.config();
      std::vector<sim::MotionModel> motions = spot.motions;
      motions[1].velocity_m_s = {0.0, 0.0, 0.0};
      config.motions = motions;
      const std::vector<Dwell> dwells =
          run_dwells(config,
                     "frequency domain",
                     std::nullopt,
                     2,
                     "a stepped-FD timeline cannot restart for a next collection");
      const std::int64_t origin = dwells[0].start.gps_ns;
      const std::int64_t largest = 7000000001 + 11 * (kPulses - 1);
      for (std::int64_t k = 0; k < 2; ++k) {
        std::string text = text_of(kBox);
        text = replaced(text,
                        "epoch_gps_ns: 1300000000000000000",
                        "epoch_gps_ns: " + std::to_string(dwells[k].start.gps_ns));
        text = replaced(text,
                        "collection_id: 282195190",
                        "collection_id: " + std::to_string(282195190 + k));
        const std::size_t ids = text.find("  transmission_ids:");
        const std::size_t end = text.find("  carrier_hz:");
        std::string list = "  transmission_ids: [";
        for (const std::int64_t id : example_ids(kPulses, k * largest))
          list += (list.back() == '[' ? "" : ", ") + std::to_string(id);
        text.replace(ids, end - ids, list + "]\n");
        text = replaced(text, "velocity_m_s: [150.0, 0.0, 0.0]", "velocity_m_s: [0.0, 0.0, 0.0]");
        if (k > 0) {
          text = replaced(
              text,
              "  surface:\n    seed: 7\n",
              "  surface:\n    epoch_gps_ns: " + std::to_string(origin) + "\n    seed: 7\n");
          text = replaced(
              text,
              "    type: track\n",
              "    type: track\n    reference_epoch_gps_ns: " + std::to_string(origin) + "\n");
        }
        agree_bytes(
            dwells[static_cast<std::size_t>(k)],
            run_example(reference_example("frequency-domain dwell " + std::to_string(k), text)),
            "frequency-domain dwell " + std::to_string(k) + " against its scenario");
      }
      std::printf(
          "frequency domain: 2 dwells equal their scenarios with the sea and the track "
          "pinned\n");
    }

    // What continues and what restarts: dwell 1 (rebuilt, pinned) against pulses 32 to 63 of
    // one collection of 64 pulses from dwell 0's start, without noise and with the sea
    // clutter's per-patch recursions (Bragg, modulation, speckle) off, which restart in every
    // pipeline.
    {
      const auto halves = [&](const char* name,
                              const std::function<void(sim::Wakes&)>& change,
                              bool breaking = true) {
        sim::SimulatorConfig config = mast.config();
        sim::Sea sea = Mast::sea();
        sea.clutter->components.bragg = false;
        sea.clutter->components.modulation = false;
        sea.clutter->components.speckle = false;
        sea.clutter->components.breaking = breaking;
        config.sea = sea;
        sim::Wakes w = mast.wakes;
        change(w);
        config.wakes = w;
        // Without vessels the box is no mesh of the configuration.
        if (w.vessels.empty()) config.meshes = {};
        Simulator simulator;
        ok(simulator.setup(config), simulator, "setup");
        ok(simulator.execute(), simulator, "dwell 0");
        ok(simulator.execute(), simulator, "dwell 1");
        const Dwell second = typed_dwell(simulator);
        sim::SimulatorConfig whole = config;
        whole.timing.pulses = 2 * kPdPulses;
        const Dwell both = run_simulator(whole);
        const auto [largest, peak] = difference(second, both, kPdPulses);
        std::printf(
            "continuation, %s: largest |IQ difference| %.3g, peak %.3g (%.2e of the "
            "peak)\n",
            name,
            largest,
            peak,
            largest / peak);
        require(peak > 0, std::string(name) + ": the second half is all zero");
        return largest / peak;
      };
      const double none = halves("no vessels", [&](sim::Wakes& w) { w.vessels = {}; });
      require(none == 0, "without vessels dwell 1 does not continue the collection byte for byte");
      const double off = halves("the box, every component off",
                                [](sim::Wakes& w) { w.components = {false, false, false, false}; });
      require(off == 0,
              "with every wake component off dwell 1 does not continue the collection byte for "
              "byte");
      // The film, bubble and foam fields answer up to 2 s outside their pipeline's run span
      // (where the vessel's track covers it; the box's covers all time), so the sea clutter's
      // reads outside the span (its cubic stencil t - dt to t + 2 dt, and with breaking on each
      // 1 s breaker slot's start) see the same wake in the rebuilt dwell 1 as in the long
      // collection.
      const double film = halves("the box, film, bubbles and foam", [](sim::Wakes&) {});
      require(film == 0,
              "with the box's film, bubbles and foam dwell 1 does not continue the collection "
              "byte for byte");
      // A known limitation, printed and not required: with the Kelvin wake on as well the
      // rebuilt dwell 1 still differs from the long collection.
      halves("the box, every component", [](sim::Wakes& w) {
        w.components.kelvin = true;
        w.kelvin_k_max_rad_m = 0.39269908169872414;
        w.kelvin_history_s = 30.0;
      });
      // With breaking off as well the breaker slots go; the sea return left (the specular
      // carriers at the mast's low grazing) is near zero, so the difference is printed only, as
      // weak evidence on its own (see the rows below).
      const double quiet =
          halves("the box, film, bubbles and foam, breaking off", [](sim::Wakes&) {}, false);
      std::printf("with breaking off as well: %.2e of the (near-zero) peak\n", quiet);

      // Which rows the film, bubbles and foam reach: one dwell of the box's wake against the
      // plain sea, Bragg on (the component the film damps), breaking, modulation and speckle
      // off. The clutter's cubic stencil reads t - dt to t + 2 dt (dt the sea knot step),
      // outside the run span at the dwell's ends; the film fields answer there, so every row
      // sees the wake.
      {
        sim::SimulatorConfig config = mast.config();
        sim::Sea sea = Mast::sea();
        sea.clutter->components.breaking = false;
        sea.clutter->components.modulation = false;
        sea.clutter->components.speckle = false;
        config.sea = sea;
        const Dwell waked = run_simulator(config);
        sim::SimulatorConfig plain_config = config;
        plain_config.wakes = sim::Wakes{};
        plain_config.meshes = {};
        const Dwell plain = run_simulator(plain_config);
        const std::vector<float> a = components(waked), b = components(plain);
        // A NaN differs from everything, so it would pass for a wake: both dwells must be finite.
        const auto finite = [](const std::vector<float>& values) {
          return std::all_of(values.begin(), values.end(), [](float value) {
            return std::isfinite(value);
          });
        };
        require(finite(a) && finite(b),
                "a nonfinite IQ sample in the box's dwell or the plain sea's");
        std::string rows;
        std::int64_t count = 0;
        for (std::int64_t p = 0; p < waked.pulses; ++p) {
          bool differs = false;
          for (std::int64_t k = 0; k < waked.samples && !differs; ++k) {
            const std::size_t at = static_cast<std::size_t>((p * waked.samples + k) * 2);
            differs = a[at] != b[at] || a[at + 1] != b[at + 1];
          }
          if (!differs) continue;
          ++count;
          rows += (rows.empty() ? "" : ", ") + std::to_string(p);
        }
        std::printf(
            "the box's film, bubbles and foam against the plain sea, breaking off: %lld of "
            "%lld rows differ: [%s]\n",
            static_cast<long long>(count),
            static_cast<long long>(waked.pulses),
            rows.c_str());
        require(count == waked.pulses,
                "a row of the box's dwell does not see its film, bubbles and foam");
      }
    }
  }

  // ------------------------------------------------------------------------------------------
  // wakes.refusals

  void still_runs(Simulator& simulator,
                  const sim::SimulatorConfig& config,
                  const std::string& label) {
    ok(simulator.setup(config), simulator, label + ": setup after the refusal");
    ok(simulator.execute(), simulator, label + ": a dwell after the refusal");
  }

  struct Value {
    std::string name;
    std::function<void(sim::Wakes&)> change;
    std::string path;
  };

  void refusals() {
    const Mast mast;
    sim::SimulatorConfig good = mast.config();
    good.wakes = sim::Wakes{};
    Simulator simulator;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    // Where wakes are allowed: with a sea, and where the sea is.
    {
      sim::SimulatorConfig config = good;
      config.sea = std::nullopt;
      expect(simulator.setup(config), StatusCode::invalid_argument, simulator, "wakes", "no sea");
      sim::SimulatorConfig fmcw = good;
      fmcw.mode = sim::Mode::fmcw;
      fmcw.ramp.duration_s = 1.0e-4;
      fmcw.ramp.slope_hz_per_s = 1.0e12;
      fmcw.timing.prf_hz = 5000.0;
      expect(simulator.setup(fmcw), StatusCode::invalid_argument, simulator, "sea", "fmcw");
      sim::SimulatorConfig bistatic = good;
      bistatic.antenna = {};
      bistatic.motions = {};
      std::vector<sim::Platform> pair(2);
      pair[0].role = sim::PlatformRole::transmitter;
      pair[1].role = sim::PlatformRole::receiver;
      pair[1].entity_id = 2;
      bistatic.platforms = pair;
      expect(simulator.setup(bistatic), StatusCode::not_supported, simulator, "sea", "bistatic");
    }

    // The wake's own values, named at their field.
    const std::vector<Value> values{
        {"max_age_s not finite", [&](auto& w) { w.max_age_s = nan; }, "wakes.max_age_s"},
        {"max_age_s 0", [](auto& w) { w.max_age_s = 0.0; }, "wakes.max_age_s"},
        {"fade threshold -1",
         [](auto& w) { w.fade_threshold_db = -1.0; },
         "wakes.fade_threshold_db"},
        {"fade threshold 0 with the film and no cap",
         [](auto& w) { w.fade_threshold_db = 0.0; },
         "wakes.fade_threshold_db"},
        {"a frozen epoch with the per-pulse evaluation",
         [](auto& w) { w.frozen_epoch = Epoch{kEpoch}; },
         "wakes.frozen_epoch"},
        {"an evaluation that is no enumerator",
         [](auto& w) { w.evaluation = static_cast<sim::WakeEvaluation>(7); },
         "wakes.evaluation"},
        {"Kelvin band 0", [](auto& w) { w.kelvin_k_max_rad_m = 0.0; }, "wakes.kelvin_k_max_rad_m"},
        {"Kelvin history not finite",
         [&](auto& w) { w.kelvin_history_s = nan; },
         "wakes.kelvin_history_s"},
        {"Kelvin history -1", [](auto& w) { w.kelvin_history_s = -1.0; }, "wakes.kelvin_history_s"},
        {"Kelvin refinement 4",
         [](auto& w) { w.kelvin_refinement.t = 4; },
         "wakes.kelvin_refinement"}};
    for (const Value& value : values) {
      sim::SimulatorConfig config = good;
      sim::Wakes w;
      value.change(w);
      config.wakes = w;
      const Status status = simulator.setup(config);
      std::printf("%s: %s\n", value.name.c_str(), simulator.last_error().message);
      expect(status, StatusCode::invalid_argument, simulator, value.path, value.name);
    }

    if (!detail::complex_scene_available()) {
      // A vessel is a mesh: not_supported at the wake's vessels, before the meshes are refused.
      sim::SimulatorConfig config = good;
      std::vector<sim::Mesh> meshes{box_hull(1)};
      meshes[0].kinematics = std::nullopt;
      config.meshes = meshes;
      const std::vector<sim::WakeVessel> vessels{sim::WakeVessel{.mesh = 0}};
      sim::Wakes w;
      w.vessels = vessels;
      config.wakes = w;
      expect(simulator.setup(config),
             StatusCode::not_supported,
             simulator,
             "wakes.vessels",
             "a vessel without the complex scene");
      std::printf("without the complex scene a vessel is refused at wakes.vessels\n");
      return;
    }

    // The vessels.
    const MastWake wake;
    const sim::SimulatorConfig box = wake.config();
    {
      const auto with_vessels = [&](std::vector<sim::WakeVessel> vessels,
                                    std::vector<sim::Mesh> meshes) {
        struct Owned {
          std::vector<sim::WakeVessel> vessels;
          std::vector<sim::Mesh> meshes;
          sim::SimulatorConfig config;
        };
        Owned owned{std::move(vessels), std::move(meshes), box};
        owned.config.meshes = owned.meshes;
        sim::Wakes w = wake.wakes;
        w.vessels = owned.vessels;
        owned.config.wakes = w;
        return owned;
      };
      std::vector<sim::Mesh> two{box_hull(1), box_hull(2)};
      std::vector<sim::Mesh> same_id{box_hull(1), box_hull(1)};
      struct Case {
        std::string name;
        std::vector<sim::WakeVessel> vessels;
        std::vector<sim::Mesh> meshes;
        std::string path;
      };
      const std::vector<Case> cases{
          {"a vessel on no mesh",
           {sim::WakeVessel{.mesh = 0}, sim::WakeVessel{.mesh = 3}},
           wake.meshes,
           "wakes.vessels[1].mesh"},
          {"a mesh twice",
           {sim::WakeVessel{.mesh = 0}, sim::WakeVessel{.mesh = 0}},
           wake.meshes,
           "wakes.vessels[1].mesh"},
          {"two meshes of one id",
           {sim::WakeVessel{.mesh = 0}, sim::WakeVessel{.mesh = 1}},
           same_id,
           "wakes.vessels[1].mesh"},
          {"sigma0 0",
           {sim::WakeVessel{.mesh = 0, .initial_width_m = 0.0}},
           wake.meshes,
           "wakes.vessels[0].initial_width_m"},
          {"sigma0 not finite",
           {sim::WakeVessel{.mesh = 0, .initial_width_m = nan}},
           wake.meshes,
           "wakes.vessels[0].initial_width_m"},
          {"foam coverage 1.5",
           {sim::WakeVessel{.mesh = 0}, sim::WakeVessel{.mesh = 1, .foam_coverage = 1.5}},
           two,
           "wakes.vessels[1].foam_coverage"},
          {"a film yield without a bubble source",
           {sim::WakeVessel{.mesh = 0, .film_yield_mol_m2 = 1.0e-6}},
           wake.meshes,
           "wakes.vessels[0].film_yield_mol_m2"}};
      for (const Case& c : cases) {
        const auto owned = with_vessels(c.vessels, c.meshes);
        const Status status = simulator.setup(owned.config);
        std::printf("%s: %s\n", c.name.c_str(), simulator.last_error().message);
        expect(status, StatusCode::invalid_argument, simulator, c.path, c.name);
      }
      // A mesh that neither scatters nor is a hull or a vessel is still refused.
      sim::SimulatorConfig config = box;
      sim::Wakes w = wake.wakes;
      w.vessels = {};
      config.wakes = w;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "meshes[0]",
             "a mesh that is no vessel");
    }

    // Refusals when the pipeline is prepared, which leave the Simulator usable: a frozen epoch
    // outside the emission window (Kelvin on), and a vessel on a sampled body whose knots cover
    // the dwell but not the wake's measured horizon. The knots that miss max_age_s or the first
    // dwell are refused by setup()'s coverage check before any pipeline is built, which leaves
    // the Simulator as it was (state.setup); the dwells after them run on this one.
    {
      sim::SimulatorConfig config = box;
      sim::Wakes w = wake.wakes;
      w.components.kelvin = true;
      w.kelvin_k_max_rad_m = 0.39269908169872414;
      w.kelvin_history_s = 30.0;
      w.evaluation = sim::WakeEvaluation::frozen;
      w.frozen_epoch = Epoch{kEpoch + 3600000000000};
      config.wakes = w;
      const Status status = simulator.setup(config);
      std::printf("a frozen epoch an hour later: %s\n",
                  describe(status, simulator.last_error()).c_str());
      require(status.code == StatusCode::invalid_argument,
              "a frozen epoch outside the emission window was not refused at prepare");
      still_runs(simulator, box, "the frozen epoch");

      const std::vector<double> times{-1.0, 1.0};
      const std::vector<Vec3> positions{{125.0, 0.0, 0.0}, {139.0, 0.0, 0.0}};
      std::vector<sim::MotionModel> motions = wake.motions;
      motions[0] = sim::MotionModel{};
      motions[0].kind = sim::MotionKind::sampled;
      motions[0].trajectory.times = {Epoch{kEpoch}, times};
      motions[0].trajectory.position_m = positions;
      config = box;
      config.motions = motions;
      // With max_age_s the model checks every track over [first - max_age_s, last] when it is
      // prepared (wake_model.cpp), whatever its components read: refused at the knots before the
      // pipeline is built. A 600 s cap with knots over the last 120 s (Kelvin off) is refused
      // likewise; the model refuses it at prepare too.
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "motions[0].trajectory.times",
             "a track shorter than the wake's history (max_age_s)");
      {
        const std::vector<double> knot_times{-120.0, 1.0};
        const std::vector<Vec3> knot_positions{{-708.0, 0.0, 0.0}, {139.0, 0.0, 0.0}};
        std::vector<sim::MotionModel> capped = motions;
        capped[0].trajectory.times = {Epoch{kEpoch}, knot_times};
        capped[0].trajectory.position_m = knot_positions;
        sim::SimulatorConfig refused = box;
        refused.motions = capped;
        sim::Wakes w = wake.wakes;
        w.max_age_s = 600.0;
        refused.wakes = w;
        expect(simulator.setup(refused),
               StatusCode::invalid_argument,
               simulator,
               "motions[0].trajectory.times",
               "a 600 s cap with a track over the last 120 s");
      }
      {
        const std::vector<double> long_times{-130.0, 1.0};
        const std::vector<Vec3> long_positions{{-778.0, 0.0, 0.0}, {139.0, 0.0, 0.0}};
        std::vector<sim::MotionModel> covered = motions;
        covered[0].trajectory.times = {Epoch{kEpoch}, long_times};
        covered[0].trajectory.position_m = long_positions;
        sim::SimulatorConfig accepted = box;
        accepted.motions = covered;
        ok(simulator.setup(accepted), simulator, "a track that covers max_age_s: setup");
        ok(simulator.execute(), simulator, "a track that covers max_age_s: dwell");
      }
      {
        // Without max_age_s the history is the model's measured horizon: the knots are refused
        // when the pipeline is prepared.
        sim::SimulatorConfig measured = config;
        sim::Wakes uncapped = wake.wakes;
        uncapped.max_age_s = std::nullopt;
        uncapped.components.film = false;
        uncapped.components.bubbles = false;
        measured.wakes = uncapped;
        const Status status = simulator.setup(measured);
        std::printf("a track shorter than the measured horizon: %s\n",
                    describe(status, simulator.last_error()).c_str());
        // The sampled model refuses the query outside its knots (not_supported, passed on by the
        // executor at $.execution): a refusal, the Simulator usable.
        require((status.code == StatusCode::invalid_argument ||
                 status.code == StatusCode::not_supported) &&
                    std::string(simulator.last_error().path) == "$.execution",
                "a track shorter than the measured horizon was not refused at prepare");
        still_runs(simulator, box, "the short track without max_age_s");
      }

      // Knots that do not cover the first dwell: the wake reads its vessels' tracks when the
      // pipeline is prepared, so setup() refuses them at their knots.
      const std::vector<double> late{0.5, 0.6};
      motions[0].trajectory.times = {Epoch{kEpoch}, late};
      config.motions = motions;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "motions[0].trajectory.times",
             "a vessel's knots that do not cover the first dwell");
    }
    // The platform's knots are not what the wake reads at prepare: setup() takes knots that do
    // not cover the first dwell yet, update_platform covers it, and the dwell runs.
    {
      sim::SimulatorConfig config = box;
      const std::vector<double> late{0.5, 0.6};
      const std::vector<Vec3> mast_at(2, Vec3{0.0, 0.0, 60.0});
      std::vector<sim::Platform> platforms(1);
      platforms[0].trajectory.times = {Epoch{kEpoch}, late};
      platforms[0].trajectory.position_m = mast_at;
      config.platforms = platforms;
      ok(simulator.setup(config), simulator, "uncovered platform knots with wake vessels: setup");
      const std::vector<double> covering{-1.0, 1.0};
      sim::PlatformTrajectory trajectory;
      trajectory.times = {Epoch{kEpoch}, covering};
      trajectory.position_m = mast_at;
      ok(simulator.update_platform(trajectory), simulator, "update_platform");
      ok(simulator.execute(), simulator, "the dwell after update_platform");
    }
    std::printf("every wake refusal named its field; the Simulator kept running\n");
  }

  // ------------------------------------------------------------------------------------------
  // wakes.example: the wake-sar example's own pipeline (wake_example_case.py).

  double number(const ParamTree& value) {
    return value.kind() == ParamKind::integer ? static_cast<double>(value.integer()) : value.real();
  }
  const ParamTree& at(const ParamTree& tree, std::string_view dotted) {
    const ParamTree* node = &tree;
    std::size_t begin = 0;
    while (begin <= dotted.size()) {
      const std::size_t end = std::min(dotted.find('.', begin), dotted.size());
      node = node->find(std::string(dotted.substr(begin, end - begin)));
      require(node != nullptr, "no " + std::string(dotted));
      begin = end + 1;
    }
    return *node;
  }
  std::array<double, 2> pair_of(const ParamTree& list) {
    return {number(list.items()[0]), number(list.items()[1])};
  }
  Vec3 vec_of(const ParamTree& list) {
    return {number(list.items()[0]), number(list.items()[1]), number(list.items()[2])};
  }

  // The directory of the case to compare: CURF_WAKE_CASE (a case wake_example_case.py
  // wrote, such as the documented size), else the 96 m case the fixture wake_example_cases
  // writes (CURF_WAKE_EXAMPLE_CASES/fdr7-u7-xvv30-96m).
  std::string wake_case() {
    if (const char* chosen = std::getenv("CURF_WAKE_CASE"); chosen && *chosen) return chosen;
    const char* root = std::getenv("CURF_WAKE_EXAMPLE_CASES");
    require(root != nullptr, "set CURF_WAKE_EXAMPLE_CASES (the fixture wake_example_cases)");
    return std::string(root) + "/fdr7-u7-xvv30-96m";
  }

  // The wake-sar example's case fdr7-u7-xvv30 (the feeder at 7 m/s, sea state 3 upwind, X
  // band VV at 30 degrees: 2000 pulses of 1965 frequency steps) as the example's own pipeline
  // (scripts/w5.py, written by wake_example_case.py) against the Simulator configured from it,
  // under the rule of equality with YAML. The ctest runs the 96 m patch region;
  // CURF_WAKE_CASE selects another case directory (the documented 1024 m one is a manual run).
  void example() {
    const std::string directory = wake_case();
    const ParamTree record = parse_tree(read_file(directory + "/case.json"));
    const ParamTree pipeline = parse_tree(read_file(directory + "/pipeline.yaml"));
    const ParamTree& models = at(pipeline, "models");
    const ParamTree& hull = at(models, "fdr1.params.mesh");
    const std::string obj(at(hull, "obj").string());
    if (!std::filesystem::is_regular_file(obj))
      throw std::runtime_error("the feeder's OBJ file (" + obj + ") is not here");
    const ParamTree& g = at(record, "geometry");
    require(std::string(at(record, "polarization").string()) == "vv", "the case is not VV");
    const std::int64_t pulses = at(g, "pulses").integer();
    const std::vector<std::int64_t> ids = example_ids(pulses);
    std::vector<sim::MotionModel> motions(2);
    const ParamTree& track = at(models, "fdr1_track.params");
    require(std::string(at(track, "kind").string()) == "constant_velocity",
            "the feeder's track is not constant_velocity");
    motions[0].kind = sim::MotionKind::track;
    motions[0].track = sim::TrackKind::constant_velocity;
    motions[0].reference = Epoch{at(track, "reference_epoch_gps_ns").integer()};
    motions[0].position_m = vec_of(at(track, "position_m"));
    motions[0].heading_rad = number(at(track, "heading_rad"));
    motions[0].speed_m_s = number(at(track, "speed_m_s"));
    motions[1].position_m = vec_of(at(g, "platform_start_m"));
    motions[1].velocity_m_s = {number(at(g, "speed_mps")), 0.0, 0.0};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 1;
    const ParamTree& s = at(models, "sea.params");
    sim::Sea sea;
    sea.surface.seed = at(s, "seed").integer();
    sea.surface.sea_state = static_cast<std::int32_t>(at(s, "sea_state").integer());
    sea.surface.direction_deg = number(at(s, "direction_deg"));
    sea.surface.current_mps = pair_of(at(s, "current_mps"));
    sea.surface.choppiness = number(at(s, "choppiness"));
    sea.surface.mean_level_m = number(at(s, "mean_level_m"));
    sea.surface.overrides.wind_speed_mps = number(at(s, "overrides.wind_speed_mps"));
    sea.surface.region.center_m = pair_of(at(s, "region.center_m"));
    sea.surface.region.extent_m = pair_of(at(s, "region.extent_m"));
    sea.surface.region.spacing_m = number(at(s, "region.spacing_m"));
    sea.surface.second_order = {at(s, "second_order.enabled").boolean(),
                                static_cast<std::int32_t>(at(s, "second_order.rank").integer())};
    require(at(s, "epoch_gps_ns").integer() == kEpoch, "the sea's epoch is not the collection's");
    const ParamTree& c = at(models, "ocean.params");
    sea.clutter.emplace().seed = at(c, "seed").integer();
    sea.clutter->region = {pair_of(at(c, "region.origin_m")), pair_of(at(c, "region.extent_m"))};
    sea.clutter->patch_spacing_m = number(at(c, "patch_spacing_m"));
    sim::Mesh ship;
    ship.mesh.obj = obj;
    ship.mesh.id = at(hull, "id").integer();
    ship.kinematics = 0;
    const std::vector<sim::Mesh> meshes{ship};
    const ParamTree& w = at(models, "wake.params");
    require(at(w, "vessels").size() == 1, "the case has more than one vessel");
    const std::vector<sim::WakeVessel> vessels{sim::WakeVessel{
        .mesh = 0,
        .bubble_source_m = number(at(at(w, "vessels").items()[0], "bubble_source_m"))}};
    sim::Wakes wakes;
    wakes.evaluation = std::string(at(w, "evaluation").string()) == "frozen"
                           ? sim::WakeEvaluation::frozen
                           : sim::WakeEvaluation::per_pulse;
    wakes.vessels = vessels;

    sim::SimulatorConfig config;
    config.mode = sim::Mode::sar;
    config.domain = sim::SampleDomain::frequency;
    config.timing.prf_hz = number(at(g, "prf_hz"));
    config.timing.pulses = pulses;
    config.timing.samples = at(g, "samples").integer();
    config.timing.transmission_ids = ids;
    config.timing.first_window = 1000000;
    config.timing.collection_id = 282195190;
    config.waveform.carrier_hz = number(at(g, "carrier_hz"));
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-5;
    config.waveform.bandwidth_hz = 1.1 * number(at(g, "bandwidth_hz"));
    config.antenna.transmit = config.antenna.receive = polarized(sim::PolarizationKind::v);
    config.platforms = platforms;
    config.motions = motions;
    config.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
    config.advanced.device_memory_budget_bytes =
        at(pipeline, "execution.device_budget_bytes").integer();
    config.advanced.pinned_budget_bytes = at(pipeline, "execution.pinned_budget_bytes").integer();
    config.advanced.host_budget_bytes = at(pipeline, "execution.host_budget_bytes").integer();
    config.advanced.pulses_per_block = at(g, "pulses_per_block").integer();
    config.epoch = Epoch{kEpoch};
    config.sar.scene_reference_m = vec_of(at(g, "srp_m"));
    config.sar.delay_support_s = pair_of(at(g, "delay_support_s"));
    config.sar.frequency_step_hz = number(at(g, "frequency_step_hz"));
    config.sea = sea;
    config.meshes = meshes;
    config.wakes = wakes;

    // The pipeline with the Simulator's run identity: execution.run_id and each block's
    // scenario_id and scene_version 1 (the run context of run_example).
    Example reference = reduce(directory + "/pipeline.yaml", pipeline);
    ParamTree execution = *reference.pipeline.find("execution");
    execution.set("run_id", std::int64_t{1});
    ParamTree blocks = ParamTree::list();
    for (const ParamTree& block : execution.find("blocks")->items()) {
      ParamTree copy = block;
      copy.set("scenario_id", std::int64_t{1});
      copy.set("scene_version", std::int64_t{1});
      blocks.push(copy);
    }
    execution.set("blocks", blocks);
    reference.pipeline.set("execution", execution);
    auto begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(reference);
    std::printf("the example's pipeline: %.1f s\n", seconds_since(begin));
    Simulator simulator;
    begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "dwell 0");
    const double dwell_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    require(nontrivial(typed), "the wake dwell is all zero");
    const Comparison comparison = compare(typed, expected);
    require_agreement(comparison, directory + ": the example against the Simulator");
    std::printf("[1, %lld, %lld]: %s; setup() %.1f s, dwell 0 %.1f s\n",
                static_cast<long long>(typed.pulses),
                static_cast<long long>(typed.samples),
                agreement_name(comparison.agreement),
                setup_s,
                dwell_s);
  }

  const std::map<std::string, std::function<void()>> kChecks{{"wakes.none", none},
                                                             {"wakes.box", box},
                                                             {"wakes.kelvin", kelvin},
                                                             {"wakes.variants", variants},
                                                             {"wakes.dwells", dwells},
                                                             {"wakes.refusals", refusals},
                                                             {"wakes.example", example}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

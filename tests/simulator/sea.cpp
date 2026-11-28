// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator with the ocean surface and sea clutter (SimulatorConfig::sea): the
 * sea-clutter SAR example at test size and at its documented size against the Simulator,
 * variants against their scenarios in pulse-Doppler and SAR (both domains), several rebuilt
 * dwells against the scenario configured for each with the sea's time origin at the first
 * dwell's start, what continues and what restarts across dwells, the refusals, and the cost of
 * a dwell.
 *
 * The reference is tests/simulator/sea_x_ss3_32m.yaml, derived from the example's own
 * scripts/sar_case.py by tests/scenario/sea_example_case.py (its header gives the recipe): case
 * x-ss3-upwind-vv with a 32 m patch region, 64 pulses of 281 frequency steps. The Simulator takes
 * it as a typed configuration: a linear platform model (the scenario's own platform keys),
 * polarized isotropic V antennas, the example's IDs, budgets and run key.
 *
 * Each check is one CTest (simulator.sea.<check>), selected by its name:
 * - sea.example: the reference scenario expanded and reduced to its simulation stages
 *   (example.hpp) against the Simulator, byte for byte; the sea clutter runs alone in
 *   sea_scatter, as in the Simulator (the scenario has no stage `scatter`). Prints the wall time
 *   of setup() and the dwell.
 * - sea.example_script: the example's own pipeline of the same case (the fixture
 *   sea_example_cases writes it with the example's sar_case.py steps), run under the Simulator's
 *   run identity, against the Simulator, under the rule of equality with YAML (bytes expected).
 * - sea.full_size: the same at the example's documented size (512 m region, 1008
 *   pulses of 1087 steps), with the wall time of setup(), the first dwell and a rebuilt second
 *   dwell.
 * - sea.variants: against the reference scenario changed the same way, byte for byte: blocks of
 *   4 pulses and the default block; all five component switches on written in the scenario (the
 *   typed default, which writes none); specular and speckle off; one point target inside the
 *   delay support ([points] in scatter, [ocean] in sea_scatter). The other sea parameters
 *   (surface, overrides, cascade, current, clutter frequency, breaker pool, sampling, epoch) are
 *   mapping.sea_trees's: the typed pipeline equals the scenario expansion without a GPU.
 * - sea.time_domain: the same scene in SAR's time domain against its scenario, byte for byte.
 * - sea.pd: pulse-Doppler from a 60 m mast over a 20 m region (the geometry of
 *   tests/physics_pipeline/test_sea_clutter.py) against its scenario, byte for byte: without
 *   targets ([ocean] in sea_scatter), with a point target ([points], [ocean]), in several blocks,
 * and with a receive array of three channels; and with a staggered PRI and with explicit pulse
 * times against the scenario with its timeline edited as the Simulator edits it (the scenario
 * cannot author either).
 * - sea.dwells: three dwells in pulse-Doppler (the first at a start other than config.epoch)
 *   and three in the frequency domain, with receiver noise; each dwell after the first rebuilt
 *   (route and reason asserted), each equal byte for byte to the scenario configured for it
 *   with sea.surface.epoch_gps_ns at the first dwell's start; dwell 1 against its scenario
 *   without that pin must differ; no noisy sample value repeats. Then what continues and what
 *   restarts: with the per-patch recursions off (Bragg, modulation, speckle), dwell 1 equals
 *   the second half of one collection twice as long, byte for byte; with them
 *   on it does not (the clutter's per-patch state restarts at every pipeline). Prints the wall
 *   time of setup() and of each dwell.
 * - sea.updates: a carrier change by update_waveform (no clutter frequency_hz): the rebuilt dwell
 *   equals, byte for byte, the scenario configured for it at the new carrier.
 * - sea.refusals: every typed refusal at its path and code, and a refusal at prepare; after the
 *   refusals at execute() (band, history pulses) and at prepare the Simulator still runs a dwell
 *   (that a setup() refused by a range check leaves the Simulator working is state.setup's).
 * - sea.initial: the pulse-Doppler mast over the sea with polarized Gaussian H antennas, a buoy (a
 *   point target at the surface beside the clutter region) and both beams steered down toward the
 *   sea in SimulatorConfig::targets and ::beam: the first dwell runs the pipeline setup() prepared
 *   and equals, byte for byte, setup() without them followed by update_targets() and
 *   update_beam(side, ...) (rebuilt). Prints the wall time of setup() and of the first execute()
 *   on both paths.
 */
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <numbers>
#include <optional>
#include <set>

#include "example.hpp"
#include "initial.hpp"
#include "internal.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;

  constexpr const char* kReference = "tests/simulator/sea_x_ss3_32m.yaml";
  constexpr std::int64_t kEpoch = 1300000000000000000;
  constexpr double kSpeedOfLight = 299792458.0;
  constexpr std::int64_t kPulses = 64, kSteps = 281;
  constexpr double kPrf = 94.92347542178521;
  constexpr double kStep = 1213346.1791552044;
  constexpr double kSrpY = 2800.830152838839;
  const Vec3 kStart{-49.77693851815711, 0.0, 4000.0};
  constexpr std::array<double, 2> kSupport{-3.288692654972378e-07, 3.2944955154893753e-07};

  std::string reference_text() { return read_file(repository_path(kReference)); }

  // The mechanisms of the scatter stage `name`, as "[a, b]", or "(none)" without it.
  std::string mechanisms(const Example& example, const char* name = "scatter") {
    std::string list;
    const ParamTree* stage = example.pipeline.find("stages")->find(name);
    if (stage == nullptr) return "(none)";
    for (const ParamTree& item : stage->find("models")->find("mechanism")->items())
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

  Example reference_example(const std::string& label, const std::string& text) {
    Example example = example_from_scenario_text(label, text);
    return example;
  }

  // ------------------------------------------------------------------------------------------
  // The reference as a typed configuration.

  std::vector<std::int64_t> example_ids(std::int64_t pulses, std::int64_t offset = 0) {
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < pulses; ++k) ids.push_back(7000000001 + 11 * k + offset);
    return ids;
  }

  // The example's sea: sea state 3 looking upwind (waves toward 270 deg), the 160 m sea at 0.5 m
  // with second order, 1 m patches over the 32 m region.
  sim::Sea example_sea(double srp_y, double region_m) {
    sim::Sea sea;
    sim::OceanSurface& s = sea.surface;
    s.seed = 7;
    s.sea_state = 3;
    s.direction_deg = 270.0;
    s.current_mps = std::array<double, 2>{0.0, 0.0};
    s.choppiness = 1.0;
    s.mean_level_m = 0.0;
    s.region.center_m = std::array<double, 2>{0.0, srp_y};
    s.region.extent_m = std::array<double, 2>{region_m + 128.0, region_m + 128.0};
    s.region.spacing_m = 0.5;
    s.second_order = {true, 8};
    sim::SeaClutter& c = sea.clutter.emplace();
    c.seed = 3;
    c.region = {{-region_m / 2, srp_y - region_m / 2}, {region_m, region_m}};
    c.patch_spacing_m = 1.0;
    return sea;
  }

  // The reference collection: frequency domain, a linear platform from kStart at 150 m/s.
  struct Spot {
    std::vector<std::int64_t> ids = example_ids(kPulses);
    std::vector<sim::Platform> platforms;
    std::vector<sim::MotionModel> motions;
    sim::Sea sea = example_sea(kSrpY, 32.0);
    Spot() {
      sim::MotionModel line;
      line.position_m = kStart;
      line.velocity_m_s = {150.0, 0.0, 0.0};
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
      value.sea = sea;
      return value;
    }
  };

  // ------------------------------------------------------------------------------------------
  // sea.example

  void example() {
    const Example reference = reference_example(kReference, reference_text());
    std::string dropped;
    for (const std::string& stage : reference.dropped) dropped += " " + stage;
    std::printf("%s: dropped stages:%s; sea_scatter binds %s, scatter %s\n",
                kReference,
                dropped.c_str(),
                mechanisms(reference, "sea_scatter").c_str(),
                mechanisms(reference).c_str());
    // No point targets: the scenario has no stage `scatter` (and no placeholder target).
    require(mechanisms(reference, "sea_scatter") == "[ocean]" && mechanisms(reference) == "(none)",
            "the reference scenario does not run the sea clutter alone in sea_scatter");
    const auto reference_begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(reference);
    const double reference_s = seconds_since(reference_begin);
    const Spot spot;
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(spot.config()), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "execute");
    const double dwell_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    require(nontrivial(typed), "the sea dwell is all zero");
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
  // sea.example_script and sea.full_size: the example's own pipeline (sea_example_case.py).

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

  // The directory of a case the fixture wrote (CURF_SEA_EXAMPLE_CASES/<name>).
  std::string case_directory(const char* name) {
    const char* root = std::getenv("CURF_SEA_EXAMPLE_CASES");
    require(root != nullptr, "set CURF_SEA_EXAMPLE_CASES (the fixture sea_example_cases)");
    return std::string(root) + "/" + name;
  }

  // The Simulator against the example's own pipeline of the case in `directory`, configured from
  // its case.json; `dwells` 2 also runs a rebuilt second dwell. Prints the wall times.
  void against_script(const std::string& directory, int dwells) {
    const ParamTree record = parse_tree(read_file(directory + "/case.json"));
    const ParamTree& g = *at(record, "geometry");
    const auto real = [&](const char* key) { return number(*at(g, key)); };
    const auto pair = [&](const char* key) {
      const ParamTree& list = *at(g, key);
      return std::array<double, 2>{number(list.items()[0]), number(list.items()[1])};
    };
    const std::int64_t pulses = at(g, "pulses")->integer();
    const std::vector<std::int64_t> ids = example_ids(pulses);
    sim::MotionModel line;
    const ParamTree& start = *at(g, "platform_start_m");
    line.position_m = {number(start.items()[0]),
                       number(start.items()[1]),
                       number(start.items()[2])};
    line.velocity_m_s = {real("speed_mps"), 0.0, 0.0};
    const std::vector<sim::MotionModel> motions{line};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 0;
    const ParamTree& srp = *at(g, "srp_m");
    require(std::string(at(record, "settings.polarization")->string()) == "vv" &&
                std::string(at(record, "settings.look")->string()) == "upwind",
            "the case is not VV looking upwind");
    sim::SimulatorConfig config;
    config.mode = sim::Mode::sar;
    config.domain = sim::SampleDomain::frequency;
    config.timing.prf_hz = real("prf_hz");
    config.timing.pulses = pulses;
    config.timing.samples = at(g, "samples")->integer();
    config.timing.transmission_ids = ids;
    config.timing.first_window = 1000000;
    config.timing.collection_id = 282195190;
    config.waveform.carrier_hz = real("carrier_hz");
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-5;
    config.waveform.bandwidth_hz = 1.1 * real("bandwidth_hz");
    config.antenna.transmit = config.antenna.receive = polarized(sim::PolarizationKind::v);
    config.platforms = platforms;
    config.motions = motions;
    config.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
    config.advanced.device_memory_budget_bytes = 60000000000;
    config.advanced.pinned_budget_bytes = 268435456;
    config.advanced.host_budget_bytes = 1073741824;
    config.advanced.pulses_per_block = at(g, "pulses_per_block")->integer();
    config.epoch = Epoch{kEpoch};
    config.sar.scene_reference_m = {number(srp.items()[0]),
                                    number(srp.items()[1]),
                                    number(srp.items()[2])};
    config.sar.delay_support_s = pair("delay_support_s");
    config.sar.frequency_step_hz = real("frequency_step_hz");
    config.sea = example_sea(number(srp.items()[1]), real("region_m"));

    // The pipeline with the Simulator's run identity: execution.run_id and each block's
    // scenario_id and scene_version 1 (the run context of run_example).
    Example example =
        reduce(directory + "/pipeline.yaml", parse_tree(read_file(directory + "/pipeline.yaml")));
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
    std::printf("%s: dropped stages:%s\n", directory.c_str(), dropped.c_str());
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
    require(nontrivial(typed), "the sea dwell is all zero");
    require_agreement(compare(typed, reference), directory + ": the example against the Simulator");
    std::printf("[1, %lld, %lld]: setup() %.2f s, dwell 0 %.2f s\n",
                static_cast<long long>(typed.pulses),
                static_cast<long long>(typed.samples),
                setup_s,
                first_s);
    if (dwells < 2) return;
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "dwell 1");
    const double second_s = seconds_since(begin);
    detail::DwellRecord rebuilt;
    require(detail::dwell_record(simulator, rebuilt) && rebuilt.route == detail::Route::rebuilt,
            "dwell 1 was not rebuilt");
    std::printf("dwell 1 (rebuilt: %s) %.2f s\n", rebuilt.reason.c_str(), second_s);
  }

  void example_script() { against_script(case_directory("x-ss3-upwind-vv-32m"), 1); }
  void full_size() { against_script(case_directory("x-ss3-upwind-vv"), 2); }

  // ------------------------------------------------------------------------------------------
  // sea.variants

  struct Variant {
    std::string name;
    std::function<void(sim::SimulatorConfig&, sim::Sea&)> typed;
    std::function<std::string(std::string)> text;
  };

  // The sea's model parameters (surface, overrides, cascade, current, clutter frequency, switches,
  // breaker pool, sampling, epoch) reach the pipeline as mapping.sea_trees checks without a GPU;
  // these variants run what the tree does not settle: the block partition, the components all on
  // written in the scenario (the Simulator writes none, relying on the model's default) and one
  // combination of switches off.
  void variants() {
    const Spot spot;
    const std::string clutter_tail = "    patch_spacing_m: 1.0\n";
    const auto clutter_key = [&](const std::string& key) {
      return [=](std::string text) {
        return replaced(text, clutter_tail, clutter_tail + "    " + key + "\n");
      };
    };
    const std::vector<Variant> cases{
        {"blocks of 4 pulses",
         [](sim::SimulatorConfig& c, sim::Sea&) { c.advanced.pulses_per_block = 4; },
         [](std::string text) {
           return replaced(text, "pulses_per_block: 16", "pulses_per_block: 4");
         }},
        {"the default block (16 pulses)",
         [](sim::SimulatorConfig& c, sim::Sea&) { c.advanced.pulses_per_block = 0; },
         [](std::string text) { return replaced(text, "  pulses_per_block: 16\n", ""); }},
        {"the components all on, written in the scenario",
         [](sim::SimulatorConfig&, sim::Sea&) {},
         clutter_key("components: {bragg: true, specular: true, breaking: true, modulation: "
                     "true, speckle: true}")},
        {"specular and speckle off",
         [](sim::SimulatorConfig&, sim::Sea& s) {
           s.clutter->components.specular = false;
           s.clutter->components.speckle = false;
         },
         clutter_key("components: {specular: false, speckle: false}")}};
    const Dwell base = run_simulator(spot.config());
    std::size_t same_as_reference = 0;
    for (const Variant& v : cases) {
      sim::SimulatorConfig config = spot.config();
      sim::Sea sea = spot.sea;
      v.typed(config, sea);
      config.sea = sea;
      const Dwell typed = run_simulator(config);
      require(nontrivial(typed), v.name + ": the dwell is all zero");
      agree_bytes(typed,
                  run_example(reference_example(v.name, v.text(reference_text()))),
                  v.name + " against its scenario");
      if (typed.iq == base.iq) {
        ++same_as_reference;
        std::printf("%s: the reference's bytes\n", v.name.c_str());
      }
    }
    std::printf("%zu variants equal their scenarios; %zu of them give the reference's bytes\n",
                cases.size(),
                same_as_reference);

    // One point target 5 m from the scene reference point, inside the delay support:
    // [points] in scatter, [ocean] in sea_scatter.
    {
      Example example = reference_example(
          "the sea and a point target",
          replaced(reference_text(),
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
      agree_bytes(typed, run_example(example), "the sea and a point target against its scenario");
    }
  }

  // ------------------------------------------------------------------------------------------
  // sea.time_domain

  // The reference scene in SAR's time domain: an LFM pulse of 1 us and 150 MHz sampled at 200
  // MHz from 28.25 us after each transmission, 240 samples (the region's echoes arrive at about
  // 32.6 us and last 1 us; the platform's slant range is 4.88 km).
  constexpr double kTdDelay = 3.2e-5, kTdRate = 2.0e8;
  constexpr std::int64_t kTdSamples = 240;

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

  sim::SimulatorConfig time_domain(const Spot& spot) {
    sim::SimulatorConfig config = spot.config();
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
    const Spot spot;
    const Dwell typed = run_simulator(time_domain(spot));
    require(nontrivial(typed), "the time-domain dwell is all zero");
    agree_bytes(
        typed,
        run_example(reference_example("the time domain", time_domain_text(kEpoch, 282195190))),
        "the reference scene in the time domain against its scenario");
  }

  // ------------------------------------------------------------------------------------------
  // Pulse-Doppler from a mast: the radar 60 m up at the origin, the 20 m region at 80 to 100 m
  // ground range, the 64 m sea at 0.25 m without second order (test_sea_clutter.py's geometry),
  // 32 pulses at 1 kHz (a whole number of nanoseconds per interval) in blocks of 16, an LFM of
  // 0.1 us and 50 MHz sampled at 100 MHz from 0.5 us.

  const std::string kPdText = R"(curf: {scenario: 1}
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
output: {dir: simulator-sea-output}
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

  constexpr std::int64_t kPdPulses = 32;
  constexpr double kPdPrf = 1000.0;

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
      value.timing.prf_hz = kPdPrf;
      value.timing.pulses = kPdPulses;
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

  // The timeline's params of the reduced `example` changed by `change`.
  void edit_timeline(Example& example, const std::function<void(ParamTree&)>& change) {
    ParamTree models = *example.pipeline.find("models");
    ParamTree timeline = *models.find("timeline");
    ParamTree params = *timeline.find("params");
    change(params);
    timeline.set("params", params);
    models.set("timeline", timeline);
    example.pipeline.set("models", models);
  }

  void pd() {
    const Mast mast;
    // A receive array of three elements: three channels.
    {
      const std::vector<Vec3> elements{{0.0, 0.0, 0.0}, {0.0, 0.0155, 0.0}, {0.0, 0.031, 0.0}};
      sim::SimulatorConfig config = mast.config();
      config.antenna.array = sim::ReceiveArray{elements, std::nullopt, {}};
      const Example example = reference_example(
          "pulse-Doppler with a receive array",
          replaced(kPdText,
                   "polarization: {kind: H}}\n",
                   "polarization: {kind: H}}\n  array: {rx_offsets_body_m: [[0.0, 0.0, 0.0], [0.0, "
                   "0.0155, 0.0], [0.0, 0.031, 0.0]]}\n"));
      const Dwell typed = run_simulator(config);
      require(typed.channels == 3, "the receive array does not give three channels");
      agree_bytes(typed,
                  run_example(example),
                  "pulse-Doppler with a receive array against its scenario");
    }
    // A staggered PRI and explicit pulse times, against the scenario with its timeline edited as
    // the Simulator edits it (the scenario cannot author either).
    {
      sim::SimulatorConfig config = mast.config();
      const std::vector<double> pattern{1.0e-3, 1.25e-3};
      config.timing.prf_hz = 0.0;
      config.timing.pri_pattern_s = pattern;
      Example example = reference_example("pulse-Doppler, staggered PRI", kPdText);
      edit_timeline(example, [&](ParamTree& params) {
        ParamTree timing = ParamTree::object();
        for (const auto& [key, value] : params.find("timing")->entries())
          if (key != "prf_hz") timing.set(key, value);
        timing.set("mode", "staggered_pri");
        timing.set("pri_pattern_s", ParamTree::list({pattern[0], pattern[1]}));
        params.set("timing", timing);
      });
      agree_bytes(
          run_simulator(config),
          run_example(example),
          "pulse-Doppler, staggered PRI, against its scenario edited as the Simulator edits it");
    }
    {
      sim::SimulatorConfig config = mast.config();
      std::vector<double> times;
      for (std::int64_t k = 0; k < kPdPulses; ++k)
        times.push_back(1.0e-3 * static_cast<double>(k) + (k % 3 == 1 ? 2.5e-4 : 0.0));
      config.timing.prf_hz = 0.0;
      config.timing.pulse_times_s = times;
      Example example = reference_example("pulse-Doppler, explicit pulse times", kPdText);
      edit_timeline(example, [&](ParamTree& params) {
        ParamTree edited = ParamTree::object();
        for (const auto& [key, value] : params.entries())
          if (key != "timing") edited.set(key, value);
        ParamTree list = ParamTree::list(), ids = ParamTree::list();
        for (std::size_t k = 0; k < times.size(); ++k) {
          list.push(ParamTree(times[k]));
          ids.push(ParamTree(static_cast<std::int64_t>(k + 1)));
        }
        edited.set("pulse_times_s", list);
        edited.set("transmission_ids", ids);
        params = edited;
      });
      agree_bytes(run_simulator(config),
                  run_example(example),
                  "pulse-Doppler, explicit pulse times, against its scenario edited as the "
                  "Simulator edits it");
    }
    // Without targets: [ocean] in sea_scatter, no scatter stage.
    {
      const Example example = reference_example("pulse-Doppler, no target", kPdText);
      require(mechanisms(example) == "(none)" && mechanisms(example, "sea_scatter") == "[ocean]",
              "the PD scenario binds " + mechanisms(example) + " and " +
                  mechanisms(example, "sea_scatter"));
      agree_bytes(run_simulator(mast.config()),
                  run_example(example),
                  "pulse-Doppler without targets against its scenario");
    }
    // A point target at 70 m ground range, outside the region: [points], [ocean].
    {
      const Example example = reference_example(
          "pulse-Doppler and a point target",
          replaced(kPdText,
                   "platform:",
                   "scene:\n  targets: [{id: 1, position_m: [70.0, 5.0, 0.0], rcs_sqm: 2.0}]\n"
                   "platform:"));
      require(mechanisms(example) == "[points]" && mechanisms(example, "sea_scatter") == "[ocean]",
              "the PD scenario with a target binds " + mechanisms(example) + " and " +
                  mechanisms(example, "sea_scatter"));
      sim::PlainTarget target;
      target.id = 1;
      target.position_m = {70.0, 5.0, 0.0};
      target.rcs_sqm = 2.0;
      const Dwell typed = run_simulator(mast.config(), [&](Simulator& simulator) {
        sim::TargetUpdate update;
        update.plain = {&target, 1};
        ok(simulator.update_targets(update), simulator, "update_targets");
      });
      agree_bytes(typed,
                  run_example(example),
                  "pulse-Doppler and a point target against its scenario");
    }
    // 40 pulses: blocks of 16, 16 and 8; and authored blocks of 5.
    for (const std::int64_t block : {std::int64_t{0}, std::int64_t{5}}) {
      sim::SimulatorConfig config = mast.config();
      config.timing.pulses = 40;
      config.advanced.pulses_per_block = block;
      std::string text = replaced(kPdText, "pulses: 32", "pulses: 40");
      if (block > 0) text += "execution: {pulses_per_block: " + std::to_string(block) + "}\n";
      const Example example = reference_example("pulse-Doppler, 40 pulses", text);
      const Dwell expected = run_example(example);
      require(expected.headers.size() == (block > 0 ? 8U : 3U),
              "the scenario's blocks are not the expected ones");
      agree_bytes(run_simulator(config),
                  expected,
                  "pulse-Doppler, 40 pulses in blocks of " +
                      (block > 0 ? std::to_string(block) : std::string("16 (default)")) +
                      ", against its scenario");
    }
  }

  // ------------------------------------------------------------------------------------------
  // sea.dwells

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

  // Three dwells of `config`, the first at `first_start` (or config.epoch), with the route of
  // each; prints their wall times.
  std::vector<Dwell> three(const sim::SimulatorConfig& config,
                           const std::string& label,
                           const char* reason,
                           std::optional<Epoch> first_start) {
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup");
    std::printf("%s: setup() %.1f ms\n", label.c_str(), seconds_since(begin) * 1e3);
    std::vector<Dwell> dwells;
    for (std::int64_t k = 0; k < 3; ++k) {
      begin = std::chrono::steady_clock::now();
      if (k == 0 && first_start)
        ok(simulator.execute(*first_start), simulator, label + ": dwell 0");
      else
        ok(simulator.execute(), simulator, label + ": dwell " + std::to_string(k));
      const double dwell_s = seconds_since(begin);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      std::printf("%s: dwell %lld %.1f ms, %s (%s)\n",
                  label.c_str(),
                  static_cast<long long>(k),
                  dwell_s * 1e3,
                  record.route == detail::Route::rebuilt ? "rebuilt" : "prepared or in place",
                  record.reason.c_str());
      if (k > 0)
        require(record.route == detail::Route::rebuilt && record.reason == reason,
                label + ": dwell " + std::to_string(k) + " took another route (\"" + record.reason +
                    "\")");
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  // The sea section's surface with its time origin `origin` written first.
  std::string pinned(std::string text, std::int64_t origin) {
    return replaced(text,
                    "  surface:\n    seed: 7\n",
                    "  surface:\n    epoch_gps_ns: " + std::to_string(origin) + "\n    seed: 7\n");
  }

  // The PD scenario of dwell k at `epoch`, with receiver noise.
  std::string pd_dwell_text(std::int64_t epoch, std::int64_t k, bool noise = true) {
    std::string text = replaced(kPdText,
                                "epoch_gps_ns: 1300000000000000000",
                                "epoch_gps_ns: " + std::to_string(epoch));
    text = replaced(text, "radar:\n", "radar:\n  collection_id: " + std::to_string(1 + k) + "\n");
    if (noise)
      text = replaced(text,
                      "polarization: {kind: H}}\n",
                      "polarization: {kind: H}}\n  receiver: {noise: {}}\n");
    return text;
  }

  // The frequency-domain reference scenario of dwell k at `epoch`, with receiver noise.
  std::string fd_dwell_text(std::int64_t epoch, std::int64_t k, std::int64_t offset) {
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
    for (const std::int64_t id : example_ids(kPulses, offset))
      list += (list.back() == '[' ? "" : ", ") + std::to_string(id);
    text.replace(ids, end - ids, list + "]\n");
    // A platform that stands still, so each dwell's scenario is its own platform keys.
    text = replaced(text, "velocity_m_s: [150.0, 0.0, 0.0]", "velocity_m_s: [0.0, 0.0, 0.0]");
    return replaced(text,
                    "phase_policy: reset}\n",
                    "phase_policy: reset}\n  receiver: {noise: {}}\n");
  }

  // The largest |IQ difference| of `a` against `b`'s pulses from `first` on, and `b`'s peak there.
  std::pair<double, double> difference(const Dwell& a, const Dwell& b, std::int64_t first) {
    const std::vector<float> x = components(a), y = components(b);
    const std::size_t offset = static_cast<std::size_t>(first * b.samples) * 2;
    double largest = 0, peak = 0;
    for (std::size_t i = 0; i + 1 < x.size(); i += 2) {
      const double re = y[offset + i], im = y[offset + i + 1];
      peak = std::max(peak, std::hypot(re, im));
      largest = std::max(largest, std::hypot(double(x[i]) - re, double(x[i + 1]) - im));
    }
    return {largest, peak};
  }

  void dwells() {
    const Mast mast;
    const char* sea_reason =
        "the ocean surface and sea clutter cannot restart for a next collection";
    // Pulse-Doppler: the first dwell 0.25 s after config.epoch, so the time origin is not
    // config.epoch.
    {
      sim::SimulatorConfig config = mast.config();
      config.receiver.noise = sim::Noise{};
      const Epoch first{kEpoch + 250000000};
      const std::vector<Dwell> noisy = three(config, "pulse-Doppler", sea_reason, first);
      const std::int64_t origin = noisy[0].start.gps_ns;
      require(origin == first.gps_ns, "dwell 0 did not start where execute(start) put it");
      for (std::int64_t k = 0; k < 3; ++k) {
        const Dwell& dwell = noisy[static_cast<std::size_t>(k)];
        const std::string label = "pulse-Doppler dwell " + std::to_string(k);
        const auto reference = [&](bool pin) {
          std::string text = pd_dwell_text(dwell.start.gps_ns, k);
          if (pin) text = pinned(text, origin);
          Example example = reference_example(label, text);
          if (k > 0) set_param(example, "timeline", "transmission_id_offset", k * kPdPulses);
          return run_example(example, kEpoch);
        };
        agree_bytes(dwell, reference(true), label + " against its scenario");
        if (k == 1)
          require(compare(dwell, reference(false)).agreement == Agreement::none,
                  label +
                      ": its scenario without the sea's time origin agrees too (negative "
                      "control)");
      }
      std::set<std::uint64_t> seen;
      std::size_t repeated = 0;
      for (const Dwell& dwell : noisy) {
        const std::set<std::uint64_t> values = sample_values(dwell);
        for (const std::uint64_t value : values) repeated += seen.count(value);
        seen.insert(values.begin(), values.end());
      }
      require(noisy[0].noise_power > 0 && repeated == 0,
              "pulse-Doppler: " + std::to_string(repeated) + " noisy sample values repeat");
      std::printf(
          "pulse-Doppler: 3 dwells equal their scenarios with the sea's time origin pinned; no "
          "noisy value repeats\n");
    }

    // What continues and what restarts: dwell 1 (rebuilt, pinned) against pulses 32 to 63 of
    // one collection of 64 pulses from dwell 0's start, without noise. Dwell 1's IDs are 33 to
    // 64 and its pulses are at the same GPS times.
    {
      const auto halves = [&](bool recursions, double current_mps) {
        sim::SimulatorConfig config = mast.config();
        sim::Sea sea = Mast::sea();
        sea.surface.current_mps = std::array<double, 2>{current_mps, 0};
        sea.clutter->components.bragg = recursions;
        sea.clutter->components.modulation = recursions;
        sea.clutter->components.speckle = recursions;
        config.sea = sea;
        Simulator simulator;
        ok(simulator.setup(config), simulator, "setup");
        ok(simulator.execute(), simulator, "dwell 0");
        ok(simulator.execute(), simulator, "dwell 1");
        const Dwell second = typed_dwell(simulator);
        sim::SimulatorConfig whole = config;
        whole.timing.pulses = 2 * kPdPulses;
        const Dwell both = run_simulator(whole);
        // Byte equality of dwell 1 with the second half (one channel).
        const std::size_t row = static_cast<std::size_t>(both.samples) * 8;
        if (recursions) return difference(second, both, kPdPulses);
        require(second.channels == 1 &&
                    second.iq.size() == static_cast<std::size_t>(kPdPulses) * row &&
                    std::memcmp(second.iq.data(),
                                both.iq.data() + static_cast<std::size_t>(kPdPulses) * row,
                                second.iq.size()) == 0,
                "without the per-patch recursions dwell 1 is not byte for byte the second half");
        return difference(second, both, kPdPulses);
      };
      const auto [still, still_peak] = halves(false, 0);
      const auto [current, current_peak] = halves(false, 1);
      const auto [moving, moving_peak] = halves(true, 0);
      require(current_peak > 0 && current == 0, "current phase does not continue across dwells");
      std::printf(
          "continuation without Bragg, modulation and speckle: largest |IQ difference| %.3g, "
          "peak %.3g (%.2e of the peak)\n",
          still,
          still_peak,
          still / still_peak);
      std::printf(
          "continuation with every component: largest |IQ difference| %.3g, peak %.3g (%.2e of "
          "the peak)\n",
          moving,
          moving_peak,
          moving / moving_peak);
      require(still_peak > 0 && still == 0,
              "without the per-patch recursions dwell 1 does not continue the collection byte "
              "for byte");
      require(moving > 1e-2 * moving_peak,
              "with the per-patch recursions dwell 1 continues the collection");
    }

    // The frequency domain: the platform standing still at kStart (a linear model without
    // velocity), the IDs moving by the largest ID of each dwell.
    {
      const Spot spot;
      sim::SimulatorConfig config = spot.config();
      std::vector<sim::MotionModel> motions(1);
      motions[0].position_m = kStart;
      config.motions = motions;
      config.receiver.noise = sim::Noise{};
      const std::vector<Dwell> noisy =
          three(config,
                "frequency domain",
                "a stepped-FD timeline cannot restart for a next collection",
                std::nullopt);
      const std::int64_t origin = noisy[0].start.gps_ns;
      const std::int64_t largest = 7000000001 + 11 * (kPulses - 1);
      for (std::int64_t k = 0; k < 3; ++k) {
        const Dwell& dwell = noisy[static_cast<std::size_t>(k)];
        const std::string label = "frequency-domain dwell " + std::to_string(k);
        std::string text = fd_dwell_text(dwell.start.gps_ns, k, k * largest);
        if (k > 0) text = pinned(text, origin);
        agree_bytes(dwell,
                    run_example(reference_example(label, text)),
                    label + " against its scenario");
      }
      std::printf("frequency domain: 3 dwells equal their scenarios with the time origin pinned\n");
    }

    // The frequency domain with a current: a collection 40 s after the sea's authored time
    // origin (a later collection of the same sea) starts with its clutter on the region. One
    // specular patch at the scene reference point on a calm sea, current against still: the
    // first pulse's mean phase step across the frequency steps gives the added delay. The
    // current's drift is measured from the collection's start, so it adds none; measured from
    // the sea's origin it would add U t_los = 0.5 m/s x 40 s x 0.57 = 11.5 m (0.585 rad).
    {
      constexpr std::int64_t kEarlierNs = 40000000000;
      const auto first_pulse = [&](double current_mps) {
        const Spot spot;
        sim::SimulatorConfig config = spot.config();
        std::vector<sim::MotionModel> motions(1);
        motions[0].position_m = kStart;
        config.motions = motions;
        sim::OceanSurface& surface = config.sea->surface;
        surface.sea_state = 0;
        surface.overrides.wind_speed_mps = 6.5;
        surface.region.extent_m = std::array<double, 2>{32.0, 32.0};
        surface.second_order = {};
        surface.second_order.enabled = false;
        surface.current_mps = std::array<double, 2>{0.0, current_mps};
        surface.epoch = Epoch{kEpoch - kEarlierNs};
        sim::SeaClutter& clutter = *config.sea->clutter;
        clutter.region = {{-0.5, kSrpY - 0.5}, {1.0, 1.0}};
        clutter.components = {false, true, false, false, false};
        clutter.sea_time_step_s = 0.0;
        Simulator simulator;
        ok(simulator.setup(config), simulator, "frequency domain with current: setup");
        ok(simulator.execute(), simulator, "frequency domain with current: dwell");
        const Dwell dwell = typed_dwell(simulator);
        const std::vector<float> x = components(dwell);
        std::vector<std::complex<double>> values(static_cast<std::size_t>(dwell.samples));
        for (std::size_t n = 0; n < values.size(); ++n) values[n] = {x[2 * n], x[2 * n + 1]};
        return values;
      };
      const std::vector<std::complex<double>> still = first_pulse(0.0);
      const std::vector<std::complex<double>> drifting = first_pulse(0.5);
      std::complex<double> sum = 0;
      for (std::size_t n = 1; n < still.size(); ++n)
        sum += drifting[n] / still[n] * std::conj(drifting[n - 1] / still[n - 1]);
      require(std::abs(sum) > 0, "frequency domain with current: no clutter");
      const double delay_m = std::arg(sum) * kSpeedOfLight / (4 * std::numbers::pi * kStep);
      std::printf(
          "frequency domain, collection 40 s after the sea's origin: the current adds %.3f m of "
          "delay to the first pulse\n",
          delay_m);
      require(std::fabs(delay_m) < 1.0,
              "frequency domain: the current's drift since the sea's origin delays the clutter");
    }
  }

  // ------------------------------------------------------------------------------------------
  // sea.updates: a carrier change by update_waveform (no clutter frequency_hz, so the clutter
  // follows the carrier), a rebuilt dwell equal to the scenario configured with the new carrier.

  void updates() {
    const Mast mast;
    Simulator simulator;
    ok(simulator.setup(mast.config()), simulator, "setup");
    ok(simulator.execute(), simulator, "dwell 0");
    const std::int64_t origin = typed_dwell(simulator).start.gps_ns;
    sim::Waveform waveform = mast.config().waveform;
    waveform.carrier_hz = 9.7e9;
    ok(simulator.update_waveform(waveform), simulator, "update_waveform");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell dwell = typed_dwell(simulator);
    std::string text = pinned(pd_dwell_text(dwell.start.gps_ns, 1, false), origin);
    text = replaced(text, "carrier_hz: 9650000000.0", "carrier_hz: 9700000000.0");
    Example example = reference_example("pulse-Doppler dwell 1 at 9.7 GHz", text);
    set_param(example, "timeline", "transmission_id_offset", ParamTree(kPdPulses));
    agree_bytes(dwell,
                run_example(example, kEpoch),
                "dwell 1 after a carrier update against its scenario at the new carrier");
  }

  // ------------------------------------------------------------------------------------------
  // sea.refusals

  void still_runs(Simulator& simulator,
                  const sim::SimulatorConfig& config,
                  const std::string& label) {
    ok(simulator.setup(config), simulator, label + ": setup after the refusal");
    ok(simulator.execute(), simulator, label + ": a dwell after the refusal");
  }

  struct Value {
    std::string name;
    std::function<void(sim::Sea&)> change;
    std::string path;
  };

  void refusals() {
    const Mast mast;
    const sim::SimulatorConfig good = mast.config();
    Simulator simulator;

    // Where the sea is allowed.
    {
      sim::SimulatorConfig fmcw = good;
      fmcw.mode = sim::Mode::fmcw;
      fmcw.ramp.duration_s = 1.0e-4;
      fmcw.ramp.slope_hz_per_s = 1.0e12;
      fmcw.timing.prf_hz = 5000.0;
      expect(simulator.setup(fmcw), StatusCode::invalid_argument, simulator, "sea", "fmcw");
      sim::SimulatorConfig land = good;
      sim::LandClutter clutter;
      sim::ClutterRegion region;
      clutter.regions = {&region, 1};
      land.clutter = clutter;
      expect(simulator.setup(land), StatusCode::invalid_argument, simulator, "sea", "land clutter");
      const Spot spot;
      sim::SimulatorConfig ground = spot.config();
      ground.terrain = sim::Terrain{};
      expect(simulator.setup(ground), StatusCode::invalid_argument, simulator, "sea", "terrain");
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

    // The values the sea models refuse, named at their field.
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<sim::SeaTile> small_tile{{16.0, 64}};
    const std::vector<sim::SeaTile> odd_tile{{64.0, 15}};
    const std::vector<Value> values{
        {"surface seed -1", [](auto& s) { s.surface.seed = -1; }, "sea.surface.seed"},
        {"sea state 10", [](auto& s) { s.surface.sea_state = 10; }, "sea.surface.sea_state"},
        {"direction not finite",
         [&](auto& s) { s.surface.direction_deg = nan; },
         "sea.surface.direction_deg"},
        {"current of 6 m/s",
         [](auto& s) { s.surface.current_mps = std::array<double, 2>{6.0, 0.0}; },
         "sea.surface.current_mps"},
        {"choppiness 2", [](auto& s) { s.surface.choppiness = 2.0; }, "sea.surface.choppiness"},
        {"Hs of 31 m",
         [](auto& s) { s.surface.overrides.hs_m = 31.0; },
         "sea.surface.overrides.hs_m"},
        {"Tp of 0.5 s",
         [](auto& s) { s.surface.overrides.tp_s = 0.5; },
         "sea.surface.overrides.tp_s"},
        {"no wind",
         [](auto& s) { s.surface.overrides.wind_speed_mps = 0.0; },
         "sea.surface.overrides.wind_speed_mps"},
        {"region extent 0",
         [](auto& s) { s.surface.region.extent_m = std::array<double, 2>{0.0, 64.0}; },
         "sea.surface.region.extent_m"},
        {"raster spacing 200 m",
         [](auto& s) { s.surface.region.spacing_m = 200.0; },
         "sea.surface.region.spacing_m"},
        {"a tile of 15 samples",
         [&](auto& s) { s.surface.cascade = odd_tile; },
         "sea.surface.cascade"},
        {"a tile smaller than the region",
         [&](auto& s) { s.surface.cascade = small_tile; },
         "sea.surface.cascade"},
        {"second-order rank 0",
         [](auto& s) { s.surface.second_order.rank = 0; },
         "sea.surface.second_order.rank"},
        {"device cap of 1 MiB",
         [](auto& s) { s.surface.max_device_bytes = std::int64_t{1} << 20; },
         "sea.surface.max_device_bytes"},
        {"epoch -1", [](auto& s) { s.surface.epoch = Epoch{-1}; }, "sea.surface.epoch"},
        {"clutter seed -1", [](auto& s) { s.clutter->seed = -1; }, "sea.clutter.seed"},
        {"clutter region extent 0",
         [](auto& s) { s.clutter->region.extent_m = {0.0, 20.0}; },
         "sea.clutter.region.extent_m"},
        {"clutter region origin not finite",
         [&](auto& s) { s.clutter->region.origin_m[0] = nan; },
         "sea.clutter.region.origin_m"},
        {"patch spacing 0.4 m",
         [](auto& s) { s.clutter->patch_spacing_m = 0.4; },
         "sea.clutter.patch_spacing_m"},
        {"too many patches",
         [](auto& s) { s.clutter->region.extent_m = {100000.0, 100000.0}; },
         "sea.clutter.region"},
        {"a breaker pool above the patch count",
         [](auto& s) { s.clutter->breaker_pool_capacity = 401; },
         "sea.clutter.breaker_pool_capacity"},
        {"a time step of 0.3 ns",
         [](auto& s) { s.clutter->sea_time_step_s = 0.3e-9; },
         "sea.clutter.sea_time_step_s"},
        {"a time step of 3 ms",
         [](auto& s) { s.clutter->sea_time_step_s = 0.003; },
         "sea.clutter.sea_time_step_s"},
        {"a clutter frequency of 13 GHz",
         [](auto& s) { s.clutter->frequency_hz = 13.0e9; },
         "sea.clutter.frequency_hz"}};
    for (const Value& value : values) {
      sim::SimulatorConfig config = good;
      sim::Sea sea = Mast::sea();
      value.change(sea);
      config.sea = sea;
      const Status status = simulator.setup(config);
      std::printf("%s: %s\n", value.name.c_str(), simulator.last_error().message);
      expect(status, StatusCode::invalid_argument, simulator, value.path, value.name);
    }
    // A setup() refused by a range check leaves a working Simulator working (state.setup); the
    // dwells below run on this one.

    // The rules the sea adds between parts.
    {
      sim::SimulatorConfig config = good;
      config.timing.history_pulses = 1;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "timing.history_pulses",
             "history pulses");
      for (const double carrier_hz : {3.0e9, 12.5e9}) {
        config = good;
        config.waveform.carrier_hz = carrier_hz;
        expect(simulator.setup(config),
               StatusCode::invalid_argument,
               simulator,
               "waveform.carrier_hz",
               "a carrier at " + real(carrier_hz) + " Hz");
      }
      config = good;
      sim::Sea sea = Mast::sea();
      sea.clutter->frequency_hz = 9.0e9;
      config.sea = sea;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "waveform.carrier_hz",
             "a carrier 7% from the clutter's frequency");
      config = good;
      config.antenna = {};
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "antenna",
             "scalar antennas");
      // A polarized receive antenna alone is enough.
      config.antenna.receive = polarized(sim::PolarizationKind::v);
      ok(simulator.setup(config), simulator, "a polarized receive antenna");
      // A waveform update out of the band is refused at execute(), with the update pending.
      ok(simulator.setup(good), simulator, "setup");
      ok(simulator.execute(), simulator, "a dwell");
      sim::Waveform far = good.waveform;
      far.carrier_hz = 77.0e9;
      ok(simulator.update_waveform(far), simulator, "update_waveform");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "waveform.carrier_hz",
             "a waveform update out of the band");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "waveform.carrier_hz",
             "the same update again");
      ok(simulator.update_waveform(good.waveform), simulator, "update_waveform back");
      ok(simulator.execute(), simulator, "a dwell after the band refusal");
      // History pulses through update_timing are refused at execute().
      sim::Timing history = good.timing;
      history.history_pulses = 2;
      ok(simulator.update_timing(history), simulator, "update_timing");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "timing.history_pulses",
             "a timing update with history pulses");
      ok(simulator.update_timing(good.timing), simulator, "update_timing back");
      ok(simulator.execute(), simulator, "a dwell after the history refusal");
    }

    // A refusal at prepare: a sea that does not fit its max_device_bytes. It leaves the
    // Simulator usable.
    {
      sim::SimulatorConfig config = good;
      sim::Sea sea = Mast::sea();
      sea.surface.max_device_bytes = std::int64_t{64} << 20;
      sea.surface.region.extent_m = std::array<double, 2>{4000.0, 4000.0};
      sea.surface.region.spacing_m = 0.1;
      config.sea = sea;
      const Status status = simulator.setup(config);
      std::printf("a sea above its max_device_bytes: %s\n",
                  describe(status, simulator.last_error()).c_str());
      require(status.code == StatusCode::work_limit,
              "a sea above its max_device_bytes was not refused at prepare");
      still_runs(simulator, good, "max_device_bytes");
    }
    std::printf("every sea refusal named its field; the Simulator kept running\n");
  }

  // ------------------------------------------------------------------------------------------
  // sea.initial

  void initial() {
    const Mast mast;
    sim::SimulatorConfig config = mast.config();
    sim::AntennaPattern pattern = polarized(sim::PolarizationKind::h);
    pattern.family = sim::PatternFamily::gaussian;
    pattern.az_beamwidth_rad = 0.4;
    pattern.el_beamwidth_rad = 0.4;
    pattern.power_gain = 100.0;
    config.antenna.transmit = config.antenna.receive = pattern;
    sim::PlainTarget buoy;
    buoy.id = 1;
    buoy.position_m = {70.0, 5.0, 0.5};
    buoy.rcs_sqm = 2.0;
    sim::TargetUpdate targets;
    targets.plain = {&buoy, 1};
    config.targets = targets;
    config.beam = {{0.05, -0.55}, {0.0, -0.6}};
    StartTimes given_times, updated_times;
    const Dwell given = config_start(config, "the buoy and beams", &given_times);
    const Dwell updated = update_start(config, "the buoy and beams", &updated_times);
    same(given, updated, "the buoy and beams in the configuration against the updates");
    signal_present(given, "the buoy and beams in the configuration");
    sim::SimulatorConfig level = config;
    level.beam = {};
    require(config_start(level, "the buoy, level beams").iq != given.iq,
            "the configuration's beams changed nothing");
    std::printf("initial: configuration path: setup() %.3f s, first execute() %.3f s (prepared)\n",
                given_times.setup_s,
                given_times.first_s);
    std::printf("initial: update path: setup() %.3f s, first execute() %.3f s (rebuilt)\n",
                updated_times.setup_s,
                updated_times.first_s);
  }

  const std::map<std::string, std::function<void()>> kChecks{{"sea.example", example},
                                                             {"sea.initial", initial},
                                                             {"sea.example_script", example_script},
                                                             {"sea.full_size", full_size},
                                                             {"sea.variants", variants},
                                                             {"sea.time_domain", time_domain_check},
                                                             {"sea.pd", pd},
                                                             {"sea.dwells", dwells},
                                                             {"sea.updates", updates},
                                                             {"sea.refusals", refusals}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

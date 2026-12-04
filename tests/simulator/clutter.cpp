// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator with land clutter (SimulatorConfig::clutter) in pulse-Doppler and
 * FMCW: the repository's ground-clutter examples against the Simulator, several dwells against
 * the scenario configured for each with the clutter's motion reference at the first dwell's
 * start, the clutter draws repeating across dwells, the refusals, and the cost of a dwell.
 *
 * Each check is one CTest (simulator.clutter.<check>), selected by its name on the command line:
 * - clutter.example_surveillance, clutter.example_airborne, clutter.example_fmcw:
 *   examples/simulation/scenarios/land-clutter/pulse-doppler/{surveillance-pd, airborne-pd}.yaml
 * and examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml expanded and reduced
 * to their simulation stages (example.hpp) against the Simulator configured for the same case: the
 *   platform on one knot per transmit time (fills included) and the FMCW example's targets on
 *   one knot per ramp start, each at the scenario's linear position with its velocity, and the
 *   examples' device budget. The Simulator's scatter stage binds [points, clutter] where the
 *   pulse-Doppler examples bind [clutter] (no targets). Each comparison must hold byte for byte
 *   and prints the largest IQ difference.
 * - clutter.dwells_pd: a surveillance-like radar with wind (6,062 patches), two moving
 *   targets and receiver noise on a moving platform, six dwells: dwell 0 started with
 *   execute(start) 5 ms after config.epoch (rebuilt), dwell 1 in place, dwell 2 with new
 *   targets in place, dwell 3 with new platform knots in place, dwell 4 with a beam change
 *   (the isotropic antennas ignore it) in place, dwell 5 in place. Each dwell equals, byte for
 * byte, the scenario configured for it (epoch, collection ID, transmission_id_offset, its targets
 * and the platform's knots) with the clutter's motion_reference_epoch_gps_ns at dwell 0's start;
 * the same calls with every dwell rebuilt (test probe) give the same bytes; dwell 1's reference
 * without the motion reference must differ (negative control).
 * - clutter.dwells_fmcw: an X-band FMCW radar with wind (the 77 GHz example cannot have wind),
 *   two moving targets and noise on a static platform on knots, three dwells, each rebuilt;
 *   each equals, byte for byte, the scenario configured for it with the motion reference at
 *   dwell 0's start; dwells 1 and 2 against their scenario without it must differ.
 * - clutter.draws: clutter alone, wind off, no noise: three dwells give the same bytes (the
 *   clutter field's draws repeat); with receiver noise no complex sample value of one dwell
 *   occurs in another; with a Swerling 1 target beyond the clutter, the samples before the
 *   target's echo are the same in every dwell and the target's samples differ.
 * - clutter.refusals: clutter with Mode::sar ("clutter", invalid_argument) and in the bistatic
 *   geometry ("clutter", not_supported); each value the land clutter model refuses, with its
 *   path; what the pipeline refuses at configure, named at the typed part: a preset and wind at
 *   77 GHz (not_supported), an automatic spacing with a rectangular waveform, a patch total above
 *   max_patches at setup() and through update_waveform at execute(); the static-platform
 *   geometry pre-check (a transmitter over its region, a grazing span outside a sigma0 table; a
 *   platform turning in place, checked at its transmit phase centers at every pulse: a mast 8 m
 *   up with a 1 m lever arm runs, 7.4 m up it is refused; the verdict after update_platform
 *   over the region and away again; a still linear model and a stationary track);
 *   a device budget too small for the clutter, refused at prepare. After each refusal the
 *   Simulator still sets up and runs a dwell.
 * - clutter.cost: wall time of setup(), the first dwell and later dwells in place and rebuilt
 *   for the surveillance example (pulse-Doppler, 27,892 patches), the airborne example
 *   (pulse-Doppler with history, 40,282 patches; the platform held at its first position) and
 *   the FMCW example (7,540 patches, every dwell rebuilt), each next to the same configuration
 *   without clutter, after one untimed setup() and dwell that load the CUDA context. It
 *   prints the figures and asserts only that the dwells run.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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
  using Pair = std::array<double, 2>;

  constexpr const char* kSurveillance =
      "examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml";
  constexpr const char* kAirborne =
      "examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml";
  constexpr const char* kFmcwExample =
      "examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml";
  constexpr std::int64_t kBudget = 2147483648;  // the examples' device budget

  // A platform on a straight line: one knot at each time `first_s + k / rate` after
  // `reference`, k = 0 to knots - 1, at p + v t with the velocity given, as the scenario's
  // linear platform computes its position.
  struct Line {
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    Epoch reference{};
    Line(Epoch at, const Vec3& p, const Vec3& v, double first_s, double rate, std::int64_t knots)
        : reference(at) {
      for (std::int64_t k = 0; k < knots; ++k) {
        const double t = first_s + static_cast<double>(k) * (1.0 / rate);
        times.push_back(t);
        position.push_back({p[0] + v[0] * t, p[1] + v[1] * t, p[2] + v[2] * t});
        velocity.push_back(v);
      }
    }
    Line(const Line&) = delete;
    Line& operator=(const Line&) = delete;
    sim::PlatformTrajectory trajectory() const {
      return {{reference, times}, position, velocity, {}};
    }
  };

  // Point targets with constant velocity, on the knots `times`: p + v t with the velocity.
  struct TargetRow {
    std::int64_t id;
    Vec3 position, velocity;
    double rcs;
    sim::Fluctuation fluctuation;
  };
  struct Movers {
    std::vector<double> times;
    std::vector<std::vector<Vec3>> positions, velocities;
    std::vector<sim::TargetTrajectory> targets;
    Movers(std::span<const TargetRow> rows, std::vector<double> knots) : times(std::move(knots)) {
      positions.resize(rows.size());
      velocities.resize(rows.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        for (const double t : times) {
          positions[i].push_back({rows[i].position[0] + rows[i].velocity[0] * t,
                                  rows[i].position[1] + rows[i].velocity[1] * t,
                                  rows[i].position[2] + rows[i].velocity[2] * t});
          velocities[i].push_back(rows[i].velocity);
        }
        sim::TargetTrajectory target;
        target.id = rows[i].id;
        target.rcs_sqm = rows[i].rcs;
        target.fluctuation = rows[i].fluctuation;
        target.position_m = positions[i];
        target.velocity_m_s = velocities[i];
        targets.push_back(target);
      }
    }
    Movers(const Movers&) = delete;
    Movers& operator=(const Movers&) = delete;
    sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, targets}; }

    // The scenario's scene with these targets on sampled kinematics bodies, and the bodies.
    std::string scene_text(std::int64_t capacity) const {
      std::string text = "scene:\n  targets:\n";
      std::string bodies = "kinematics:\n";
      for (std::size_t i = 0; i < targets.size(); ++i) {
        const sim::TargetTrajectory& t = targets[i];
        const std::string body = "body_" + std::to_string(t.id);
        text += "    - {id: " + std::to_string(t.id) +
                ", position_m: [0.0, 0.0, 0.0], kinematics: " + body +
                ", rcs_sqm: " + real(t.rcs_sqm) + ", fluctuation: swerling_" +
                std::to_string(static_cast<int>(t.fluctuation)) + "}\n";
        bodies +=
            "  " + body + ":\n    type: sampled\n    epoch_gps_ns: " + std::to_string(kEpoch) +
            "\n    times_s: " + reals_text(times) + "\n    positions_m: " + list3(positions[i]) +
            "\n    velocities_m_s: " + list3(velocities[i]) + "\n";
      }
      return text + "  target_capacity: " + std::to_string(capacity) + "\n" + bodies;
    }
  };

  // The reduced pipeline of `example` with its platform on the sampled trajectory `path`.
  void sample_platform(Example& example,
                       const sim::PlatformTrajectory& path,
                       std::int64_t capacity) {
    ParamTree models = *example.pipeline.find("models");
    models.set("platform", parse_tree(platform_yaml(path, capacity)));
    example.pipeline.set("models", models);
  }

  // ------------------------------------------------------------------------------------------
  // The examples as typed configurations.

  // examples/simulation/scenarios/land-clutter/pulse-doppler/surveillance-pd.yaml.
  struct Surveillance {
    Line platform{Epoch{kEpoch}, {0.0, 0.0, 20.0}, {0.0, 0.0, 0.0}, 0.0, 500.0, 128};
    std::vector<sim::Platform> platforms;
    std::vector<sim::ClutterRegion> regions;
    Surveillance() {
      sim::Platform p;
      p.trajectory = platform.trajectory();
      platforms = {p};
      sim::ClutterRegion region;
      region.shape.annulus = {{0.0, 0.0}, {300.0, 6000.0}, Pair{-10.0, 10.0}};
      region.terrain.kind = sim::ClutterTerrainKind::gamma;
      region.terrain.gamma_db = -20.0;
      region.distribution = sim::ClutterDistribution{sim::ClutterFamily::k, 1.0};
      region.wind_mps = 10.0;
      region.seed = 11;
      regions = {region};
    }
    Surveillance(const Surveillance&) = delete;
    Surveillance& operator=(const Surveillance&) = delete;
    sim::SimulatorConfig config(bool clutter = true) const {
      sim::SimulatorConfig value;
      value.timing.prf_hz = 500.0;
      value.timing.pulses = 128;
      value.timing.samples = 1024;
      value.timing.sample_rate_hz = 2.0e7;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 1.0e-6;
      value.waveform.bandwidth_hz = 1.0e7;
      value.waveform.carrier_hz = 9.5e9;
      value.waveform.peak_power_w = 10000.0;
      value.antenna.transmit.power_gain = value.antenna.receive.power_gain = 1000.0;
      value.receiver.noise =
          sim::Noise{.temperature_k = 290.0, .noise_factor = 2.0, .bandwidth_hz = 2.0e7};
      value.platforms = platforms;
      value.advanced.device_memory_budget_bytes = kBudget;
      value.advanced.pulses_per_block = 128;
      value.epoch = Epoch{kEpoch};
      if (clutter) value.clutter = sim::LandClutter{28000, regions};
      return value;
    }
  };

  // examples/simulation/scenarios/land-clutter/pulse-doppler/airborne-pd.yaml: the platform on
  // knots at k / PRF for k = -2 to 63 (the two fill pulses first).
  struct Airborne {
    Line platform{Epoch{kEpoch},
                  {0.0, 0.0, 3000.0},
                  {150.0, 0.0, 0.0},
                  -2.0 / 20000.0,
                  20000.0,
                  66};
    std::vector<sim::Platform> platforms;
    std::vector<sim::ClutterRegion> regions;
    std::vector<Vec3> rx;
    Airborne() {
      // Knot k at (k - 2) / PRF, as the timeline computes the fill pulses' times.
      for (std::size_t k = 0; k < platform.times.size(); ++k) {
        const double t = static_cast<double>(static_cast<std::int64_t>(k) - 2) * (1.0 / 20000.0);
        platform.times[k] = t;
        platform.position[k] = {0.0 + 150.0 * t, 0.0 + 0.0 * t, 3000.0 + 0.0 * t};
      }
      sim::Platform p;
      p.trajectory = platform.trajectory();
      platforms = {p};
      sim::ClutterRegion region;
      region.shape.annulus = {{0.0, 0.0}, {0.0, 12000.0}, Pair{0.0, 180.0}};
      region.terrain.kind = sim::ClutterTerrainKind::preset;
      region.terrain.preset = sim::ClutterTerrainPreset::agricultural_low_relief;
      region.distribution = sim::ClutterDistribution{sim::ClutterFamily::weibull, 1.2};
      region.seed = 5;
      regions = {region};
      const double d = 0.015778550421052633;
      rx = {{0, 0, 0},
            {d, 0, 0},
            {0.031557100842105266, 0, 0},
            {0.0473356512631579, 0, 0},
            {0.06311420168421053, 0, 0},
            {0.07889275210526316, 0, 0},
            {0.0946713025263158, 0, 0},
            {0.11044985294736843, 0, 0}};
    }
    Airborne(const Airborne&) = delete;
    Airborne& operator=(const Airborne&) = delete;
    sim::SimulatorConfig config(bool clutter = true) const {
      sim::SimulatorConfig value;
      value.timing.prf_hz = 20000.0;
      value.timing.pulses = 64;
      value.timing.samples = 168;
      value.timing.sample_rate_hz = 4.0e6;
      value.timing.sample_delay_s = 6.0e-6;
      value.timing.history_pulses = 1;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 5.0e-6;
      value.waveform.bandwidth_hz = 2.0e6;
      value.waveform.carrier_hz = 9.5e9;
      value.waveform.peak_power_w = 1000.0;
      sim::AntennaPattern pattern;
      pattern.type = sim::AntennaType::analytic;
      pattern.family = sim::PatternFamily::sinc;
      pattern.power_gain = 1000.0;
      pattern.az_null_rad = 0.15;
      pattern.el_null_rad = 1.0;
      pattern.pattern_to_body = {0.7071067811865476, 0.0, 0.0, 0.7071067811865476};
      value.antenna.transmit = value.antenna.receive = pattern;
      value.antenna.array = sim::ReceiveArray{rx, std::nullopt, {}};
      value.receiver.noise =
          sim::Noise{.temperature_k = 290.0, .noise_factor = 2.0, .bandwidth_hz = 4.0e6};
      value.platforms = platforms;
      value.advanced.device_memory_budget_bytes = kBudget;
      value.epoch = Epoch{kEpoch};
      if (clutter) value.clutter = sim::LandClutter{40500, regions};
      return value;
    }
  };

  // examples/simulation/scenarios/land-clutter/fmcw/fmcw-ground-clutter.yaml: the platform and the
  // targets on one knot per ramp start.
  const TargetRow kFmcwTargets[] = {
      {1, {15.0, 0.0, 0.5}, {5.0, 0.0, 0.0}, 10.0, sim::Fluctuation::swerling_0},
      {2, {25.0, 4.0, 0.5}, {1.5, 0.0, 0.0}, 1.0, sim::Fluctuation::swerling_0},
      {3, {40.0, -3.0, 0.5}, {-8.0, 0.0, 0.0}, 10.0, sim::Fluctuation::swerling_0},
      {4, {30.0, 2.0, 0.5}, {0.0, 0.0, 0.0}, 10.0, sim::Fluctuation::swerling_0}};

  struct FmcwExample {
    Line platform{Epoch{kEpoch}, {0.0, 0.0, 0.5}, {0.0, 0.0, 0.0}, 0.0, 25000.0, 128};
    Movers targets{kFmcwTargets, platform.times};
    std::vector<sim::Platform> platforms;
    std::vector<sim::ClutterRegion> regions;
    std::vector<double> grazing{0.2, 1.0, 5.0, 15.0}, sigma0{-45.0, -35.0, -25.0, -20.0};
    FmcwExample() {
      sim::Platform p;
      p.trajectory = platform.trajectory();
      platforms = {p};
      sim::ClutterRegion region;
      region.shape.annulus = {{0.0, 0.0}, {2.0, 60.0}, Pair{-30.0, 30.0}};
      region.terrain.kind = sim::ClutterTerrainKind::sigma0_table;
      region.terrain.sigma0_table = {grazing, sigma0};
      region.distribution = sim::ClutterDistribution{sim::ClutterFamily::lognormal, 1.0};
      region.seed = 3;
      regions = {region};
    }
    FmcwExample(const FmcwExample&) = delete;
    FmcwExample& operator=(const FmcwExample&) = delete;
    sim::SimulatorConfig config(bool clutter = true) const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::fmcw;
      value.timing.prf_hz = 25000.0;
      value.timing.pulses = 128;
      value.timing.samples = 256;
      value.timing.sample_rate_hz = 1.6e7;
      value.timing.sample_delay_s = 2.0e-6;
      value.waveform.carrier_hz = 77.0e9;
      value.waveform.peak_power_w = 0.001;
      value.ramp.duration_s = 2.0e-5;
      value.ramp.slope_hz_per_s = 1.5e13;
      value.antenna.transmit.power_gain = value.antenna.receive.power_gain = 100.0;
      value.receiver.noise =
          sim::Noise{.temperature_k = 290.0, .noise_factor = 10.0, .bandwidth_hz = 1.6e7};
      value.platforms = platforms;
      value.epoch = Epoch{kEpoch};
      if (clutter) value.clutter = sim::LandClutter{7600, regions};
      return value;
    }
  };

  void example(const char* relative,
               const sim::SimulatorConfig& config,
               const std::optional<sim::TargetUpdate>& targets) {
    const Example reference = example_from_scenario(relative);
    std::string dropped, ignored;
    for (const std::string& stage : reference.dropped) dropped += " " + stage;
    for (const std::string& key : reference.ignored) ignored += " " + key;
    std::printf("%s: dropped stages:%s; ignored keys:%s\n",
                relative,
                dropped.c_str(),
                ignored.c_str());
    const Dwell dwell = run_simulator(config, [&](Simulator& simulator) {
      if (targets) ok(simulator.update_targets(*targets), simulator, "update_targets");
    });
    agree_bytes(dwell, run_example(reference), std::string(relative) + " against the Simulator");
  }

  void example_surveillance() {
    const Surveillance surveillance;
    example(kSurveillance, surveillance.config(), std::nullopt);
  }

  void example_airborne() {
    const Airborne airborne;
    example(kAirborne, airborne.config(), std::nullopt);
  }

  void example_fmcw() {
    const FmcwExample fmcw;
    example(kFmcwExample, fmcw.config(), fmcw.targets.update());
  }

  // ------------------------------------------------------------------------------------------
  // Several dwells against the scenario configured for each.

  const TargetRow kDwellTargets[] = {
      {1, {800.0, 50.0, 10.0}, {-30.0, 5.0, 0.0}, 50.0, sim::Fluctuation::swerling_1},
      {2, {1500.0, -100.0, 5.0}, {20.0, 0.0, 0.0}, 20.0, sim::Fluctuation::swerling_0}};
  const TargetRow kMovedTargets[] = {
      {1, {900.0, 40.0, 10.0}, {-10.0, 5.0, 0.0}, 50.0, sim::Fluctuation::swerling_1},
      {2, {1200.0, -50.0, 5.0}, {15.0, 2.0, 0.0}, 20.0, sim::Fluctuation::swerling_0}};

  // Knots every 10 ms from -10 ms to 100 ms.
  std::vector<double> dwell_knots() {
    std::vector<double> times;
    for (int k = -1; k <= 10; ++k) times.push_back(0.01 * k);
    return times;
  }

  std::string region_text(const char* range, const char* terrain, double wind) {
    std::string text =
        "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: " + std::string(range) +
        ", azimuth_deg: [-20.0, 20.0]}}, terrain: " + terrain +
        ", distribution: {family: k, shape: 1.0}";
    if (wind != 0) text += ", wind_mps: " + real(wind);
    return text + ", seed: 11}\n";
  }

  // The pulse-Doppler radar of clutter.dwells_pd.
  struct PdDwells {
    Line platform{Epoch{kEpoch}, {0.0, 0.0, 20.0}, {3.0, 1.0, 0.0}, -0.01, 100.0, 12};
    Line moved{Epoch{kEpoch}, {5.0, -2.0, 25.0}, {-2.0, 1.0, 0.0}, -0.01, 100.0, 12};
    Movers targets{kDwellTargets, dwell_knots()};
    Movers retargeted{kMovedTargets, dwell_knots()};
    std::vector<sim::Platform> platforms;
    std::vector<sim::ClutterRegion> regions;
    PdDwells() {
      sim::Platform p;
      p.trajectory = platform.trajectory();
      platforms = {p};
      sim::ClutterRegion region;
      region.shape.annulus = {{0.0, 0.0}, {300.0, 2000.0}, Pair{-20.0, 20.0}};
      region.terrain.kind = sim::ClutterTerrainKind::gamma;
      region.terrain.gamma_db = -20.0;
      region.distribution = sim::ClutterDistribution{sim::ClutterFamily::k, 1.0};
      region.wind_mps = 10.0;
      region.seed = 11;
      regions = {region};
    }
    PdDwells(const PdDwells&) = delete;
    PdDwells& operator=(const PdDwells&) = delete;
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.timing.prf_hz = 2000.0;
      value.timing.pulses = 16;
      value.timing.samples = 512;
      value.timing.sample_rate_hz = 2.0e7;
      value.timing.collection_id = 3;
      value.waveform.family = sim::WaveformFamily::lfm;
      value.waveform.duration_s = 1.0e-6;
      value.waveform.bandwidth_hz = 1.0e7;
      value.waveform.carrier_hz = 9.5e9;
      value.waveform.peak_power_w = 1000.0;
      value.antenna.transmit.power_gain = value.antenna.receive.power_gain = 1000.0;
      value.receiver.noise = sim::Noise{.noise_factor = 2.0};
      value.platforms = platforms;
      value.scene.max_targets = 4;
      value.scene.max_knots = 16;
      value.advanced.device_memory_budget_bytes = kBudget;
      value.epoch = Epoch{kEpoch};
      value.clutter = sim::LandClutter{8000, regions};
      return value;
    }
    // The scenario of dwell (epoch, collection) with the targets `scene`.
    std::string scenario(std::int64_t epoch, std::int64_t collection, const Movers& scene) const {
      return "curf: {scenario: 1}\nmode: pd\nepoch_gps_ns: " + std::to_string(epoch) + "\n" +
             scene.scene_text(4) + "radar:\n  collection_id: " + std::to_string(collection) +
             "\n  carrier_hz: 9.5e9\n  peak_power_w: 1000.0\n  pulses: 16\n  prf_hz: 2000.0\n"
             "  samples: 512\n  sample_rate_hz: 2.0e7\n"
             "  waveform: {family: lfm, duration: 1.0e-6, bandwidth: 1.0e7}\n"
             "  tx_antenna: {power_gain: 1000.0}\n  rx_antenna: {power_gain: 1000.0}\n"
             "  receiver: {noise: {noise_factor: 2.0}}\n"
             "clutter:\n  max_patches: 8000\n  regions:\n" +
             region_text("[300.0, 2000.0]", "{gamma_db: -20.0}", 10.0) +
             "output: {dir: /tmp/curf-simulator-clutter}\n"
             "execution: {device_budget_bytes: 2147483648}\n";
    }
  };

  // One dwell of a pulse-Doppler sequence: what the test does before it, and the route.
  struct PdStep {
    std::string what;
    std::function<void(Simulator&)> before;
    detail::Route route;
    bool moved_targets = false, moved_platform = false;
  };

  std::vector<Dwell> run_pd(const PdDwells& radar,
                            const std::vector<PdStep>& steps,
                            Epoch first,
                            bool force_rebuild) {
    Simulator simulator;
    ok(simulator.setup(radar.config()), simulator, "setup");
    ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
    if (force_rebuild) require(detail::set_probe(simulator, {.force_rebuild = true}), "set_probe");
    std::vector<Dwell> dwells;
    for (std::size_t k = 0; k < steps.size(); ++k) {
      const std::string label =
          "pulse-Doppler dwell " + std::to_string(k) + " (" + steps[k].what + ")";
      if (steps[k].before) steps[k].before(simulator);
      ok(k == 0 ? simulator.execute(first) : simulator.execute(), simulator, label);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      const detail::Route expected = force_rebuild ? detail::Route::rebuilt : steps[k].route;
      require(record.route == expected, label + ": took another route (\"" + record.reason + "\")");
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  void dwells_pd() {
    const PdDwells radar;
    const Epoch first{kEpoch + 5000000};
    const std::vector<PdStep> steps{
        {"execute(start) 5 ms after config.epoch", nullptr, detail::Route::rebuilt},
        {"in place", nullptr, detail::Route::in_place},
        {"new targets",
         [&](Simulator& s) {
           ok(s.update_targets(radar.retargeted.update()), s, "update_targets");
         },
         detail::Route::in_place,
         true},
        {"new platform knots",
         [&](Simulator& s) {
           ok(s.update_platform(radar.moved.trajectory()), s, "update_platform");
         },
         detail::Route::in_place,
         true,
         true},
        // Isotropic antennas ignore the beam: no change.
        {"a beam change",
         [&](Simulator& s) { ok(s.update_beam(sim::Beam{0.1, 0.0}), s, "update_beam"); },
         detail::Route::in_place,
         true,
         true},
        {"in place after the beam", nullptr, detail::Route::in_place, true, true}};
    const std::vector<Dwell> dwells = run_pd(radar, steps, first, false);
    const std::vector<Dwell> rebuilt = run_pd(radar, steps, first, true);
    for (std::size_t k = 0; k < steps.size(); ++k) {
      const std::string label =
          "pulse-Doppler dwell " + std::to_string(k) + " (" + steps[k].what + ")";
      require(
          dwells[k].start.gps_ns == (k == 0 ? first.gps_ns : dwells[k - 1].start.gps_ns + 8000000),
          label + ": starts elsewhere");
      const auto reference = [&](bool pinned) {
        Example example = example_from_scenario_text(
            label,
            radar.scenario(dwells[k].start.gps_ns,
                           3 + static_cast<std::int64_t>(k),
                           steps[k].moved_targets ? radar.retargeted : radar.targets));
        if (k > 0)
          set_param(example,
                    "timeline",
                    "transmission_id_offset",
                    std::int64_t{16} * static_cast<std::int64_t>(k));
        if (pinned) set_param(example, "clutter", "motion_reference_epoch_gps_ns", first.gps_ns);
        sample_platform(
            example,
            steps[k].moved_platform ? radar.moved.trajectory() : radar.platform.trajectory(),
            16);
        return run_example(example, kEpoch);
      };
      agree_bytes(dwells[k], reference(true), label + " against its scenario");
      require(dwells[k].iq == rebuilt[k].iq,
              label + ": differs from the same dwell with every dwell rebuilt");
      if (k == 1)
        require(
            compare(dwells[k], reference(false)).agreement == Agreement::none,
            label + ": its scenario without the motion reference agrees too (negative control)");
    }
    std::printf(
        "%zu pulse-Doppler dwells with clutter equal their scenario with the motion "
        "reference at the first dwell's start, in place and rebuilt\n",
        steps.size());
  }

  // The FMCW radar of clutter.dwells_fmcw: X band, wind on.
  struct FmcwDwells {
    Line platform{Epoch{kEpoch}, {0.0, 0.0, 5.0}, {0.0, 0.0, 0.0}, -0.01, 10.0, 3};
    Movers targets{kDwellTargets, dwell_knots()};
    std::vector<sim::Platform> platforms;
    std::vector<sim::ClutterRegion> regions;
    FmcwDwells() {
      sim::Platform p;
      p.trajectory = platform.trajectory();
      platforms = {p};
      sim::ClutterRegion region;
      region.shape.annulus = {{0.0, 0.0}, {20.0, 100.0}, Pair{-20.0, 20.0}};
      region.terrain.kind = sim::ClutterTerrainKind::gamma;
      region.terrain.gamma_db = -15.0;
      region.distribution = sim::ClutterDistribution{sim::ClutterFamily::k, 1.0};
      region.wind_mps = 5.0;
      region.seed = 11;
      regions = {region};
    }
    FmcwDwells(const FmcwDwells&) = delete;
    FmcwDwells& operator=(const FmcwDwells&) = delete;
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::fmcw;
      value.timing.prf_hz = 20000.0;
      value.timing.pulses = 32;
      value.timing.samples = 128;
      value.timing.sample_rate_hz = 1.0e7;
      value.timing.sample_delay_s = 1.0e-6;
      value.timing.collection_id = 3;
      value.waveform.carrier_hz = 9.5e9;
      value.waveform.peak_power_w = 0.1;
      value.ramp.duration_s = 2.0e-5;
      value.ramp.slope_hz_per_s = 5.0e12;
      value.antenna.transmit.power_gain = value.antenna.receive.power_gain = 100.0;
      value.receiver.noise = sim::Noise{};
      value.platforms = platforms;
      value.scene.max_targets = 4;
      value.scene.max_knots = 16;
      value.epoch = Epoch{kEpoch};
      value.clutter = sim::LandClutter{8000, regions};
      return value;
    }
    std::string scenario(std::int64_t epoch,
                         std::int64_t collection,
                         std::int64_t first_window) const {
      return "curf: {scenario: 1}\nmode: fmcw\nepoch_gps_ns: " + std::to_string(epoch) + "\n" +
             targets.scene_text(4) + "radar:\n  collection_id: " + std::to_string(collection) +
             "\n  first_window: " + std::to_string(first_window) +
             "\n  carrier_hz: 9.5e9\n  peak_power_w: 0.1\n  pulses: 32\n  prf_hz: 20000.0\n"
             "  samples: 128\n  sample_rate_hz: 1.0e7\n  sample_delay_s: 1.0e-6\n"
             "  ramp: {duration_s: 2.0e-5, slope_hz_per_s: 5.0e12}\n"
             "  tx_antenna: {power_gain: 100.0}\n  rx_antenna: {power_gain: 100.0}\n"
             "  receiver: {noise: {}}\n"
             "clutter:\n  max_patches: 8000\n  regions:\n"
             "    - {shape: {annulus: {center_m: [0.0, 0.0], range_m: [20.0, 100.0], azimuth_deg: "
             "[-20.0, 20.0]}}, terrain: {gamma_db: -15.0}, distribution: {family: k, shape: 1.0}, "
             "wind_mps: 5.0, seed: 11}\n"
             "output: {dir: /tmp/curf-simulator-clutter}\n";
    }
  };

  void dwells_fmcw() {
    const FmcwDwells radar;
    Simulator simulator;
    ok(simulator.setup(radar.config()), simulator, "setup");
    ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
    std::int64_t offset = 0, first_start = 0;
    for (std::int64_t k = 0; k < 3; ++k) {
      const std::string label = "FMCW dwell " + std::to_string(k);
      ok(simulator.execute(), simulator, label);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      require(record.route == detail::Route::rebuilt, label + ": not rebuilt");
      require(record.id_offset == offset, label + ": another ID offset");
      const Dwell dwell = typed_dwell(simulator);
      if (k == 0) first_start = dwell.start.gps_ns;
      const auto reference = [&](bool pinned) {
        Example example =
            example_from_scenario_text(label,
                                       radar.scenario(dwell.start.gps_ns, 3 + k, 1 + offset));
        if (pinned) set_param(example, "clutter", "motion_reference_epoch_gps_ns", first_start);
        sample_platform(example, radar.platform.trajectory(), 16);
        return run_example(example, kEpoch);
      };
      agree_bytes(dwell, reference(true), label + " against its scenario");
      if (k > 0)
        require(
            compare(dwell, reference(false)).agreement == Agreement::none,
            label + ": its scenario without the motion reference agrees too (negative control)");
      offset += 32;
    }
    std::printf(
        "3 FMCW dwells with wind, each rebuilt, equal their scenario with the motion "
        "reference at the first dwell's start\n");
  }

  // ------------------------------------------------------------------------------------------
  // clutter.sequences

  // `text` with its one `from` replaced by `to`.
  std::string with(std::string text, const std::string& from, const std::string& to) {
    const std::size_t at = text.find(from);
    require(at != std::string::npos, "the scenario has no '" + from + "'");
    return text.replace(at, from.size(), to);
  }

  void sequences() {
    // An FMCW first dwell started away from config.epoch: its clock starts there.
    {
      const FmcwDwells radar;
      Simulator simulator;
      ok(simulator.setup(radar.config()), simulator, "setup");
      ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
      const Epoch first{kEpoch + 2000000};
      for (std::int64_t k = 0; k < 2; ++k) {
        const std::string label = "FMCW dwell " + std::to_string(k) + " after execute(start)";
        ok(k == 0 ? simulator.execute(first) : simulator.execute(), simulator, label);
        const Dwell dwell = typed_dwell(simulator);
        const auto reference = [&](std::int64_t origin) {
          Example example =
              example_from_scenario_text(label,
                                         radar.scenario(dwell.start.gps_ns, 3 + k, 1 + 32 * k));
          set_param(example, "clutter", "motion_reference_epoch_gps_ns", origin);
          sample_platform(example, radar.platform.trajectory(), 16);
          return run_example(example, kEpoch);
        };
        agree_bytes(dwell, reference(first.gps_ns), label + " against its scenario");
        if (k == 1)
          require(compare(dwell, reference(kEpoch)).agreement == Agreement::none,
                  label +
                      ": its scenario with the clock at config.epoch agrees too (negative "
                      "control)");
      }
    }
    // setup() again after dwells: the clock restarts at the new first dwell.
    {
      const PdDwells radar;
      Simulator simulator;
      ok(simulator.setup(radar.config()), simulator, "setup");
      ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
      const Epoch late{kEpoch + 5000000};
      ok(simulator.execute(late), simulator, "a dwell before the new setup");
      ok(simulator.execute(), simulator, "another dwell before the new setup");
      ok(simulator.setup(radar.config()), simulator, "setup again");
      ok(simulator.update_targets(radar.targets.update()), simulator, "targets again");
      for (std::int64_t k = 0; k < 2; ++k) {
        const std::string label = "pulse-Doppler dwell " + std::to_string(k) + " after setup again";
        ok(simulator.execute(), simulator, label);
        const Dwell dwell = typed_dwell(simulator);
        require(dwell.start.gps_ns == kEpoch + 8000000 * k, label + ": starts elsewhere");
        const auto reference = [&](std::int64_t origin) {
          Example example =
              example_from_scenario_text(label,
                                         radar.scenario(dwell.start.gps_ns, 3 + k, radar.targets));
          if (k > 0) set_param(example, "timeline", "transmission_id_offset", std::int64_t{16});
          set_param(example, "clutter", "motion_reference_epoch_gps_ns", origin);
          sample_platform(example, radar.platform.trajectory(), 16);
          return run_example(example, kEpoch);
        };
        agree_bytes(dwell, reference(kEpoch), label + " against its scenario");
        if (k == 1)
          require(compare(dwell, reference(late.gps_ns)).agreement == Agreement::none,
                  label +
                      ": its scenario with the earlier setup's clock agrees too (negative "
                      "control)");
      }
    }
    // A refused rebuild, then a retry, with wind: the retried dwell keeps the clock.
    {
      const PdDwells radar;
      Simulator simulator;
      const sim::SimulatorConfig config = radar.config();
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
      ok(simulator.execute(), simulator, "dwell 0");
      sim::Waveform flat = config.waveform;
      flat.family = sim::WaveformFamily::rectangular;
      ok(simulator.update_waveform(flat), simulator, "a waveform without bandwidth");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0].patch_spacing_m",
             "an automatic spacing without bandwidth");
      sim::Waveform weaker = config.waveform;
      weaker.peak_power_w = 900.0;
      ok(simulator.update_waveform(weaker), simulator, "a weaker waveform");
      // A peak power alone is applied in place; the retry is to be a rebuild.
      require(detail::set_probe(simulator, {.force_rebuild = true}), "set_probe");
      ok(simulator.execute(), simulator, "the retried dwell");
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record) && record.route == detail::Route::rebuilt,
              "the retried dwell was not rebuilt");
      const Dwell dwell = typed_dwell(simulator);
      Example example =
          example_from_scenario_text("the retried dwell",
                                     with(radar.scenario(dwell.start.gps_ns, 4, radar.targets),
                                          "peak_power_w: 1000.0",
                                          "peak_power_w: 900.0"));
      set_param(example, "timeline", "transmission_id_offset", std::int64_t{16});
      set_param(example, "clutter", "motion_reference_epoch_gps_ns", kEpoch);
      sample_platform(example, radar.platform.trajectory(), 16);
      agree_bytes(dwell, run_example(example, kEpoch), "the dwell retried after a refusal");
    }
    // FMCW with history ramps and clutter, run against its scenario.
    {
      const FmcwDwells radar;
      sim::SimulatorConfig config = radar.config();
      config.ramp.history_ramps = 1;
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
      ok(simulator.execute(), simulator, "an FMCW dwell with a history ramp");
      const Dwell dwell = typed_dwell(simulator);
      Example example = example_from_scenario_text(
          "FMCW with a history ramp",
          with(radar.scenario(kEpoch, 3, 1),
               "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 5.0e12}",
               "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 5.0e12, history_ramps: 1}"));
      sample_platform(example, radar.platform.trajectory(), 16);
      agree_bytes(dwell, run_example(example, kEpoch), "FMCW with a history ramp and clutter");
    }
    std::printf("sequences: execute(start), setup again, a retried rebuild, history ramps\n");
  }

  // ------------------------------------------------------------------------------------------
  // clutter.draws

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

  void draws() {
    const PdDwells radar;
    sim::ClutterRegion still = radar.regions[0];
    still.wind_mps = 0;
    const std::vector<sim::ClutterRegion> regions{still};
    // A platform that stands still, so the geometry is the same in every dwell.
    const Line mast{Epoch{kEpoch}, {0.0, 0.0, 20.0}, {0.0, 0.0, 0.0}, -0.01, 10.0, 3};
    std::vector<sim::Platform> platforms(1);
    platforms[0].trajectory = mast.trajectory();
    sim::SimulatorConfig quiet = radar.config();
    quiet.platforms = platforms;
    quiet.clutter = sim::LandClutter{8000, regions};
    quiet.receiver = {};
    const auto three = [](const sim::SimulatorConfig& config,
                          const std::optional<sim::TargetUpdate>& targets) {
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      if (targets) ok(simulator.update_targets(*targets), simulator, "targets");
      std::vector<Dwell> dwells;
      for (int k = 0; k < 3; ++k) {
        ok(simulator.execute(), simulator, "dwell");
        dwells.push_back(typed_dwell(simulator));
      }
      return dwells;
    };
    // Clutter alone: the same ground in every dwell.
    const std::vector<Dwell> alone = three(quiet, std::nullopt);
    require(nontrivial(alone[0]), "the clutter dwell is all zero");
    require(alone[0].iq == alone[1].iq && alone[1].iq == alone[2].iq,
            "the clutter's draws differ across dwells");
    // With receiver noise, keyed by each dwell's transmission IDs: no sample value repeats.
    sim::SimulatorConfig noisy = quiet;
    noisy.receiver.noise = sim::Noise{.noise_factor = 2.0};
    const std::vector<Dwell> noise = three(noisy, std::nullopt);
    std::vector<std::set<std::uint64_t>> values;
    for (const Dwell& dwell : noise) values.push_back(sample_values(dwell));
    std::size_t repeated = 0;
    for (std::size_t a = 0; a < values.size(); ++a)
      for (std::size_t b = a + 1; b < values.size(); ++b)
        for (const std::uint64_t value : values[a]) repeated += values[b].count(value);
    require(repeated == 0, std::to_string(repeated) + " noisy sample values repeat across dwells");
    // A Swerling 1 target at 3000 m, beyond the clutter (echoes up to 2000 m and 1 us): the
    // samples before its echo repeat, its own differ (one RCS draw per dwell).
    const TargetRow far[] = {
        {1, {3000.0, 0.0, 20.0}, {0.0, 0.0, 0.0}, 100.0, sim::Fluctuation::swerling_1}};
    const Movers target(far, dwell_knots());
    const std::vector<Dwell> mixed = three(quiet, target.update());
    const std::size_t row = static_cast<std::size_t>(mixed[0].samples) * 8;
    const std::size_t echo = 390;  // 3000 m: 2 x 3000 / c is 20 us, sample 400 at 20 MHz
    for (std::size_t k = 1; k < mixed.size(); ++k) {
      bool clutter_same = true, target_differs = false;
      for (std::int64_t p = 0; p < mixed[0].pulses; ++p) {
        const std::size_t base = static_cast<std::size_t>(p) * row;
        clutter_same =
            clutter_same &&
            std::memcmp(mixed[0].iq.data() + base, mixed[k].iq.data() + base, echo * 8) == 0;
        target_differs = target_differs || std::memcmp(mixed[0].iq.data() + base + echo * 8,
                                                       mixed[k].iq.data() + base + echo * 8,
                                                       row - echo * 8) != 0;
      }
      require(clutter_same, "dwell " + std::to_string(k) + ": the clutter samples differ");
      require(target_differs, "dwell " + std::to_string(k) + ": the Swerling 1 target repeats");
    }
    std::printf(
        "the clutter's draws repeat across dwells; the noise and the Swerling 1 target's "
        "do not\n");
  }

  // ------------------------------------------------------------------------------------------
  // clutter.refusals

  void still_runs(Simulator& simulator,
                  const sim::SimulatorConfig& config,
                  const std::string& label) {
    ok(simulator.setup(config), simulator, label + ": setup after the refusal");
    ok(simulator.execute(), simulator, label + ": a dwell after the refusal");
  }

  void refusals() {
    const PdDwells radar;
    const sim::SimulatorConfig good = radar.config();
    Simulator simulator;

    // Where clutter is allowed.
    {
      sim::SimulatorConfig sar = good;
      sar.mode = sim::Mode::sar;
      expect(simulator.setup(sar), StatusCode::invalid_argument, simulator, "clutter", "sar");
      sim::SimulatorConfig bistatic = good;
      std::vector<sim::Platform> pair(2);
      pair[0].role = sim::PlatformRole::transmitter;
      pair[0].trajectory = radar.platform.trajectory();
      pair[1].role = sim::PlatformRole::receiver;
      pair[1].entity_id = 2;
      bistatic.platforms = pair;
      expect(simulator.setup(bistatic),
             StatusCode::not_supported,
             simulator,
             "clutter",
             "bistatic");
    }

    // The values the land clutter model refuses, named at their field.
    const std::vector<Pair> two{{0.0, 0.0}, {10.0, 0.0}};
    const std::vector<Pair> bowtie{{100.0, 0.0}, {200.0, 100.0}, {200.0, 0.0}, {100.0, 100.0}};
    const std::vector<double> unsorted{5.0, 1.0}, levels{-20.0, -15.0}, one{-20.0};
    struct Value {
      std::string name;
      std::function<void(sim::LandClutter&, sim::ClutterRegion&)> change;
      std::string path;
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<Value> values{
        {"max_patches 0", [](auto& c, auto&) { c.max_patches = 0; }, "clutter.max_patches"},
        {"max_patches 2^31",
         [](auto& c, auto&) { c.max_patches = std::int64_t{1} << 31; },
         "clutter.max_patches"},
        {"no region", [](auto& c, auto&) { c.regions = {}; }, "clutter.regions"},
        {"range min above max",
         [](auto&, auto& r) { r.shape.annulus.range_m = {500.0, 400.0}; },
         "clutter.regions[0].shape.annulus.range_m"},
        {"range not finite",
         [&](auto&, auto& r) { r.shape.annulus.range_m = {nan, 400.0}; },
         "clutter.regions[0].shape.annulus.range_m"},
        {"center beyond 1e9 m",
         [](auto&, auto& r) { r.shape.annulus.center_m = {2.0e9, 0.0}; },
         "clutter.regions[0].shape.annulus.center_m"},
        {"azimuth span 0",
         [](auto&, auto& r) { r.shape.annulus.azimuth_deg = Pair{10.0, 10.0}; },
         "clutter.regions[0].shape.annulus.azimuth_deg"},
        {"azimuth span above 360",
         [](auto&, auto& r) { r.shape.annulus.azimuth_deg = Pair{0.0, 361.0}; },
         "clutter.regions[0].shape.annulus.azimuth_deg"},
        {"a polygon of two vertices",
         [&](auto&, auto& r) {
           r.shape.kind = sim::ClutterShapeKind::polygon;
           r.shape.polygon = two;
         },
         "clutter.regions[0].shape.polygon"},
        {"a self-intersecting polygon",
         [&](auto&, auto& r) {
           r.shape.kind = sim::ClutterShapeKind::polygon;
           r.shape.polygon = bowtie;
         },
         "clutter.regions[0].shape.polygon"},
        {"a shape kind that is not an enumerator",
         [](auto&, auto& r) { r.shape.kind = static_cast<sim::ClutterShapeKind>(7); },
         "clutter.regions[0].shape.kind"},
        {"a terrain kind that is not an enumerator",
         [](auto&, auto& r) { r.terrain.kind = static_cast<sim::ClutterTerrainKind>(7); },
         "clutter.regions[0].terrain.kind"},
        {"a preset that is not an enumerator",
         [](auto&, auto& r) {
           r.terrain.kind = sim::ClutterTerrainKind::preset;
           r.terrain.preset = static_cast<sim::ClutterTerrainPreset>(99);
         },
         "clutter.regions[0].terrain.preset"},
        {"gamma not finite",
         [&](auto&, auto& r) { r.terrain.gamma_db = nan; },
         "clutter.regions[0].terrain.gamma_db"},
        {"a table not increasing",
         [&](auto&, auto& r) {
           r.terrain.kind = sim::ClutterTerrainKind::sigma0_table;
           r.terrain.sigma0_table = {unsorted, levels};
         },
         "clutter.regions[0].terrain.sigma0_table"},
        {"a table of one node",
         [&](auto&, auto& r) {
           r.terrain.kind = sim::ClutterTerrainKind::sigma0_table;
           r.terrain.sigma0_table = {std::span<const double>(unsorted).first(1), one};
         },
         "clutter.regions[0].terrain.sigma0_table"},
        {"a family that is not an enumerator",
         [](auto&, auto& r) {
           r.distribution = sim::ClutterDistribution{static_cast<sim::ClutterFamily>(9), 1.0};
         },
         "clutter.regions[0].distribution.family"},
        {"a Weibull shape above 50",
         [](auto&, auto& r) {
           r.distribution = sim::ClutterDistribution{sim::ClutterFamily::weibull, 60.0};
         },
         "clutter.regions[0].distribution.shape"},
        {"a K shape below 0.05",
         [](auto&, auto& r) {
           r.distribution = sim::ClutterDistribution{sim::ClutterFamily::k, 0.01};
         },
         "clutter.regions[0].distribution.shape"},
        {"wind 0.1 m/s", [](auto&, auto& r) { r.wind_mps = 0.1; }, "clutter.regions[0].wind_mps"},
        {"wind -1 m/s", [](auto&, auto& r) { r.wind_mps = -1.0; }, "clutter.regions[0].wind_mps"},
        {"wind 30 m/s", [](auto&, auto& r) { r.wind_mps = 30.0; }, "clutter.regions[0].wind_mps"},
        {"spacing 0",
         [](auto&, auto& r) { r.patch_spacing_m = 0.0; },
         "clutter.regions[0].patch_spacing_m"},
        {"spacing above 1e5",
         [](auto&, auto& r) { r.patch_spacing_m = 2.0e5; },
         "clutter.regions[0].patch_spacing_m"},
        {"seed -1", [](auto&, auto& r) { r.seed = -1; }, "clutter.regions[0].seed"}};
    for (const Value& value : values) {
      sim::SimulatorConfig config = good;
      sim::ClutterRegion region = radar.regions[0];
      sim::LandClutter clutter{8000, {}};
      std::vector<sim::ClutterRegion> list{region};
      clutter.regions = list;
      value.change(clutter, list[0]);
      config.clutter = clutter;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             value.path,
             value.name);
    }
    // A Rayleigh region takes no shape; its shape value is ignored.
    {
      std::vector<sim::ClutterRegion> list{radar.regions[0]};
      list[0].distribution = sim::ClutterDistribution{sim::ClutterFamily::rayleigh, 1.0e9};
      sim::SimulatorConfig config = good;
      config.clutter = sim::LandClutter{8000, list};
      ok(simulator.setup(config), simulator, "rayleigh");
    }
    still_runs(simulator, good, "values");

    // What the pipeline refuses at configure, named at the typed part.
    {
      FmcwExample fmcw;
      std::vector<sim::ClutterRegion> list{fmcw.regions[0]};
      list[0].terrain.kind = sim::ClutterTerrainKind::preset;
      list[0].terrain.preset = sim::ClutterTerrainPreset::urban;
      sim::SimulatorConfig config = fmcw.config();
      config.clutter = sim::LandClutter{7600, list};
      expect(simulator.setup(config),
             StatusCode::not_supported,
             simulator,
             "clutter.regions[0].terrain",
             "a preset at 77 GHz");
      list[0] = fmcw.regions[0];
      list[0].wind_mps = 5.0;
      expect(simulator.setup(config),
             StatusCode::not_supported,
             simulator,
             "clutter.regions[0].wind_mps",
             "wind at 77 GHz");
      still_runs(simulator, good, "77 GHz");
    }
    {
      sim::SimulatorConfig config = good;
      config.waveform.family = sim::WaveformFamily::rectangular;
      config.waveform.duration_s = 1.0e-6;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0].patch_spacing_m",
             "an automatic spacing with a rectangular waveform");
    }
    // A patch total above max_patches: at setup(), then through a bandwidth that halves the
    // automatic spacing, refused at execute() with the update pending and the Simulator usable.
    {
      std::vector<sim::ClutterRegion> list{radar.regions[0], radar.regions[0]};
      sim::SimulatorConfig config = good;
      config.clutter = sim::LandClutter{8000, list};
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[1]",
             "two regions above max_patches");
      require(std::string(simulator.last_error().message).find("max_patches") != std::string::npos,
              "the patch-count refusal does not name max_patches");
      still_runs(simulator, good, "max_patches at setup");
      ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
      ok(simulator.execute(), simulator, "a dwell");
      sim::Waveform wide = good.waveform;
      wide.bandwidth_hz = 2.0e7;
      ok(simulator.update_waveform(wide), simulator, "update_waveform");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0]",
             "a bandwidth that brings the patches above max_patches");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0]",
             "the same, again with the update pending");
      ok(simulator.update_waveform(good.waveform), simulator, "update_waveform back");
      ok(simulator.execute(), simulator, "a dwell after the patch-count refusal");
    }
    // The geometry pre-check for a platform that stands still.
    {
      // At 2 m over the patch center (7.5, 7.5) of a 15 m lattice.
      const Line low{Epoch{kEpoch}, {7.5, 7.5, 2.0}, {0.0, 0.0, 0.0}, -0.01, 10.0, 3};
      std::vector<sim::Platform> platforms(1);
      platforms[0].trajectory = low.trajectory();
      std::vector<sim::ClutterRegion> list{radar.regions[0]};
      list[0].shape.annulus = {{0.0, 0.0}, {0.0, 500.0}, std::nullopt};
      sim::SimulatorConfig config = good;
      config.platforms = platforms;
      config.clutter = sim::LandClutter{8000, list};
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0]",
             "a transmitter over its region");
      // A platform that turns in place (one position, zero velocity, a changing attitude) is
      // pre-checked too: without offsets at its position, with offsets over every attitude
      // (the box within the largest offset's norm), and so are several transmit offsets.
      const std::vector<double> scan_times{-0.01, 0.09, 0.19};
      const std::vector<Vec3> scan_at(3, Vec3{7.5, 7.5, 2.0}), scan_still(3, Vec3{0.0, 0.0, 0.0});
      const std::vector<std::array<double, 4>> scan_turn{
          {1.0, 0.0, 0.0, 0.0},
          {0.9238795325112867, 0.0, 0.0, 0.3826834323650898},
          {0.7071067811865476, 0.0, 0.0, 0.7071067811865476}};
      platforms[0].trajectory = {{Epoch{kEpoch}, scan_times}, scan_at, scan_still, scan_turn};
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0]",
             "a transmitter turning in place over its region, no offsets");
      const std::vector<Vec3> receive{{0.0, 0.5, 0.0}, {0.0, 1.0, 0.0}};
      sim::SimulatorConfig offset = config;
      offset.antenna.array = sim::ReceiveArray{receive, Vec3{1.0, 0.0, 0.0}, {}};
      expect(simulator.setup(offset),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0]",
             "a transmitter turning in place over its region, a transmit offset");
      // The turning platform's transmit phase centers at every pulse: a mast 8 m above the
      // patch center with a 1 m horizontal lever arm yawing about it stays 8 m up and 1 m
      // aside (above half the 15 m spacing): it runs. 7.4 m up it comes within 7.5 m: refused.
      {
        const std::vector<Vec3> mast_at(3, Vec3{7.5, 7.5, 8.0}), lower_at(3, Vec3{7.5, 7.5, 7.4});
        sim::SimulatorConfig turning = offset;
        std::vector<sim::Platform> mast_platform(1);
        mast_platform[0].trajectory = {{Epoch{kEpoch}, scan_times}, mast_at, scan_still, scan_turn};
        turning.platforms = mast_platform;
        Simulator mast_simulator;
        ok(mast_simulator.setup(turning), mast_simulator, "a mast turning 8 m above its region");
        ok(mast_simulator.execute(), mast_simulator, "a dwell of the turning mast");
        mast_platform[0].trajectory = {{Epoch{kEpoch}, scan_times},
                                       lower_at,
                                       scan_still,
                                       scan_turn};
        turning.platforms = mast_platform;
        expect(mast_simulator.setup(turning),
               StatusCode::invalid_argument,
               mast_simulator,
               "clutter.regions[0]",
               "a mast turning 7.4 m above its region");
        // The verdict follows the platform: a clear dwell, then knots over the region (refused
        // at execute()), then knots away again (runs).
        mast_platform[0].trajectory = {{Epoch{kEpoch}, scan_times}, mast_at, scan_still, scan_turn};
        turning.platforms = mast_platform;
        ok(mast_simulator.setup(turning), mast_simulator, "the mast again");
        ok(mast_simulator.execute(), mast_simulator, "a clear dwell");
        sim::NextDwell next;
        ok(mast_simulator.next_dwell(next), mast_simulator, "next_dwell");
        const Line over{next.start, {7.5, 7.5, 2.0}, {0.0, 0.0, 0.0}, 0.0, 10.0, 3};
        ok(mast_simulator.update_platform(over.trajectory()), mast_simulator, "move over");
        expect(mast_simulator.execute(),
               StatusCode::invalid_argument,
               mast_simulator,
               "clutter.regions[0]",
               "a clear verdict followed by a platform over the region");
        const Line away{next.start, {7.5, 7.5, 50.0}, {0.0, 0.0, 0.0}, 0.0, 10.0, 3};
        ok(mast_simulator.update_platform(away.trajectory()), mast_simulator, "move away");
        ok(mast_simulator.execute(), mast_simulator, "a refused verdict followed by a move away");
      }
      // Platforms on motion models that stand still: a linear model without velocity and a
      // stationary track, refused over the region and run away from it.
      {
        sim::MotionModel model;
        model.position_m = {7.5, 7.5, 2.0};
        std::vector<sim::MotionModel> models{model};
        std::vector<sim::Platform> on_model(1);
        on_model[0].motion = 0;
        sim::SimulatorConfig still_model = config;
        still_model.platforms = on_model;
        still_model.motions = models;
        Simulator model_simulator;
        expect(model_simulator.setup(still_model),
               StatusCode::invalid_argument,
               model_simulator,
               "clutter.regions[0]",
               "a still linear model over the region");
        models[0].kind = sim::MotionKind::track;
        models[0].track = sim::TrackKind::stationary;
        still_model.motions = models;
        expect(model_simulator.setup(still_model),
               StatusCode::invalid_argument,
               model_simulator,
               "clutter.regions[0]",
               "a stationary track over the region");
        models[0].position_m = {7.5, 7.5, 50.0};
        still_model.motions = models;
        ok(model_simulator.setup(still_model), model_simulator, "a stationary track away");
        ok(model_simulator.execute(), model_simulator, "a dwell of the stationary track");
      }
      const std::vector<Vec3> transmitters{{0.0, 0.0, 0.0}, {0.0, 0.01, 0.0}};
      const std::vector<std::int64_t> sequence{0, 1};
      sim::SimulatorConfig mimo = config;
      mimo.mode = sim::Mode::fmcw;
      mimo.timing.prf_hz = 20000.0;
      mimo.ramp.duration_s = 2.0e-5;
      mimo.ramp.slope_hz_per_s = 5.0e12;
      mimo.timing.samples = 256;  // 12.8 us of ADC samples inside the 20 us ramp
      mimo.ramp.tx_sequence = sequence;
      // The ADC samples within the 20 us ramp: 1 us + 63 / 4 MHz = 16.75 us.
      mimo.timing.samples = 64;
      mimo.timing.sample_rate_hz = 4.0e6;
      mimo.timing.sample_delay_s = 1.0e-6;
      mimo.antenna.array = sim::ReceiveArray{receive, std::nullopt, transmitters};
      platforms[0].trajectory = low.trajectory();
      mimo.platforms = platforms;
      expect(simulator.setup(mimo),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0]",
             "two transmit antennas over the region (TDM-MIMO)");
      // A platform that moves is not pre-checked: the model refuses the block at run time,
      // which breaks the Simulator until the next setup().
      const Line drift{Epoch{kEpoch}, {7.5, 7.5, 2.0}, {0.001, 0.0, 0.0}, -0.01, 10.0, 3};
      platforms[0].trajectory = drift.trajectory();
      ok(simulator.setup(config), simulator, "a moving transmitter over its region: setup");
      const Status broken = simulator.execute();
      sim::NextDwell next;
      require(!is_ok(broken) && !is_ok(simulator.next_dwell(next)),
              "a moving transmitter over its region did not fail its dwell at run time");
      std::printf("a moving transmitter over its region fails at run time: %s\n",
                  describe(broken, simulator.last_error()).c_str());
      const std::vector<double> steep{5.0, 30.0};
      list[0] = radar.regions[0];
      list[0].terrain.kind = sim::ClutterTerrainKind::sigma0_table;
      list[0].terrain.sigma0_table = {steep, levels};
      config = good;
      config.platforms = {};
      const Line mast{Epoch{kEpoch}, {0.0, 0.0, 20.0}, {0.0, 0.0, 0.0}, -0.01, 10.0, 3};
      platforms[0].trajectory = mast.trajectory();
      config.platforms = platforms;
      config.clutter = sim::LandClutter{8000, list};
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "clutter.regions[0].terrain.sigma0_table",
             "a grazing span outside the sigma0 table");
      still_runs(simulator, good, "geometry");
    }
    // A device budget too small for the clutter: the airborne example (authored blocks) with
    // 64 MiB is refused at prepare, and the Simulator sets up with the example's budget.
    {
      const Airborne airborne;
      sim::SimulatorConfig config = airborne.config();
      config.advanced.device_memory_budget_bytes = std::int64_t{64} << 20;
      const Status status = simulator.setup(config);
      // The executor reports the budget at the execution section with a message it gives
      // every work limit, so the Simulator keeps that pipeline path.
      require(status.code == StatusCode::work_limit &&
                  std::string(simulator.last_error().path) == "$.execution",
              "a budget too small for the clutter is not refused with work_limit at "
              "$.execution: " +
                  describe(status, simulator.last_error()));
      std::printf("a 64 MiB budget for the airborne example: %s\n",
                  describe(status, simulator.last_error()).c_str());
      ok(simulator.setup(airborne.config()), simulator, "the example's budget after the refusal");
      ok(simulator.execute(), simulator, "a dwell after the budget refusal");
    }
    std::printf("every clutter refusal named its field; the Simulator kept running\n");
  }

  // ------------------------------------------------------------------------------------------
  // clutter.cost

  void time_dwells(const std::string& label,
                   const sim::SimulatorConfig& config,
                   const std::optional<sim::TargetUpdate>& targets,
                   int dwells,
                   bool rebuild) {
    Simulator simulator;
    auto start = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup");
    const double setup_s = seconds_since(start);
    if (targets) ok(simulator.update_targets(*targets), simulator, label + ": targets");
    start = std::chrono::steady_clock::now();
    ok(simulator.execute(Epoch{config.epoch}), simulator, label + ": dwell 0");
    const double first_s = seconds_since(start);
    if (rebuild) require(detail::set_probe(simulator, {.force_rebuild = true}), "set_probe");
    start = std::chrono::steady_clock::now();
    for (int k = 0; k < dwells; ++k)
      ok(simulator.execute(Epoch{config.epoch.gps_ns + (k + 1) * std::int64_t{1000000000}}),
         simulator,
         label + ": dwell");
    const double later_s = seconds_since(start) / dwells;
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    const char* route = record.route == detail::Route::in_place  ? "in place"
                        : record.route == detail::Route::rebuilt ? "rebuilt"
                                                                 : "prepared";
    std::printf("%-60s setup %8.1f ms, first dwell %8.1f ms, later dwell %8.1f ms (%s)\n",
                label.c_str(),
                setup_s * 1e3,
                first_s * 1e3,
                later_s * 1e3,
                route);
  }

  void cost() {
    // The platforms stand still: two equal knots far apart cover every timed dwell.
    const Line mast{Epoch{kEpoch}, {0.0, 0.0, 20.0}, {0.0, 0.0, 0.0}, -1.0, 0.05, 2};
    std::vector<sim::Platform> platforms(1);
    platforms[0].trajectory = mast.trajectory();
    const Surveillance surveillance;
    // The process's first setup() pays for the CUDA context and the modules: not timed.
    {
      sim::SimulatorConfig warm = surveillance.config(true);
      warm.platforms = platforms;
      Simulator simulator;
      ok(simulator.setup(warm), simulator, "warm-up");
      ok(simulator.execute(), simulator, "warm-up dwell");
    }
    for (const bool clutter : {true, false}) {
      sim::SimulatorConfig config = surveillance.config(clutter);
      config.platforms = platforms;
      const std::string name = std::string("surveillance PD [1, 128, 1024]") +
                               (clutter ? ", 27892 patches" : ", no clutter");
      time_dwells(name, config, std::nullopt, 5, false);
      time_dwells(name, config, std::nullopt, 5, true);
    }
    const Line high{Epoch{kEpoch}, {0.0, 0.0, 3000.0}, {0.0, 0.0, 0.0}, -1.0, 0.05, 2};
    platforms[0].trajectory = high.trajectory();
    const Airborne airborne;
    for (const bool clutter : {true, false}) {
      sim::SimulatorConfig config = airborne.config(clutter);
      config.platforms = platforms;
      const std::string name = std::string("airborne PD [8, 64, 168], history 1") +
                               (clutter ? ", 40282 patches" : ", no clutter");
      time_dwells(name, config, std::nullopt, 5, false);
      time_dwells(name, config, std::nullopt, 5, true);
    }
    const Line road{Epoch{kEpoch}, {0.0, 0.0, 0.5}, {0.0, 0.0, 0.0}, -1.0, 0.05, 2};
    platforms[0].trajectory = road.trajectory();
    const FmcwExample fmcw;
    const TargetRow still[] = {
        {1, {15.0, 0.0, 0.5}, {0.0, 0.0, 0.0}, 10.0, sim::Fluctuation::swerling_0},
        {2, {25.0, 4.0, 0.5}, {0.0, 0.0, 0.0}, 1.0, sim::Fluctuation::swerling_0}};
    const Movers targets(still, {-1.0, 10.0});
    for (const bool clutter : {true, false}) {
      sim::SimulatorConfig config = fmcw.config(clutter);
      config.platforms = platforms;
      time_dwells(std::string("FMCW [1, 128, 256]") + (clutter ? ", 7540 patches" : ", no clutter"),
                  config,
                  targets.update(),
                  5,
                  false);
    }
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"clutter.example_surveillance", example_surveillance},
      {"clutter.example_airborne", example_airborne},
      {"clutter.example_fmcw", example_fmcw},
      {"clutter.dwells_pd", dwells_pd},
      {"clutter.dwells_fmcw", dwells_fmcw},
      {"clutter.draws", draws},
      {"clutter.refusals", refusals},
      {"clutter.sequences", sequences},
      {"clutter.cost", cost}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

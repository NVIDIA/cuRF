// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator with ship motion (MotionKind::seakeeping): small seakeeping
 * scenarios against the Simulator, the ship-sea example's pose run and one of its SAR runs
 * against their own pipelines, several rebuilt dwells against the scenario configured for each,
 * what continues across dwells, the refusals and the cost of a dwell.
 *
 * The reference is tests/simulator/seakeeping_pd.yaml (the ship-sea example's tug on a
 * constant-velocity track, riding a sea over a 256 m region without clutter, with the
 * example's four body targets, seen by a static X-band radar 4000 m up at a fixed PRF).
 *
 * Each check is one CTest (simulator.seakeeping.<check>), selected by its name:
 * - seakeeping.targets: the reference through the example harness against the Simulator (the
 *   targets plain targets on the seakeeping model), byte for byte, and unlike the same ship
 *   without seakeeping (the targets on the track). Prints the wall time of setup() and the dwell.
 * - seakeeping.platform: a shipborne radar (the platform moves by the seakeeping model, with a
 *   target riding the same ship and three in the scene) against its scenario, byte for byte; the
 *   scenario and the Simulator build one seakeeping model, the platform's.
 * - seakeeping.rao: SeakeepingMethod::rao with a curf.rao file the check writes, against its
 *   scenario, byte for byte, and unlike the wave follower; prints the cost of a dwell.
 * - seakeeping.dwells: three dwells, each after the first rebuilt (route and reason asserted),
 *   each equal byte for byte to the scenario configured for it (its epoch, collection ID and IDs,
 *   the sea's time origin and the track's reference at the first dwell's start), with a negative
 *   control without the pins; and, without noise, how far the second of two dwells is from the
 *   second half of one collection twice as long (the response table is anchored to each dwell's
 *   start), within a measured bound. Prints the wall time of setup() and of each dwell.
 * - seakeeping.refusals: every typed refusal at its path and code; a sampled base that does not
 *   cover the response table, explicit pulse times that start after the table's lead, a
 *   seakeeping base with a shorter spin-up and a changed RAO file (refused at execute() or at
 *   prepare), after each of which the Simulator still sets up and runs.
 * - seakeeping.meshes (complex scene only): a sea with its clutter and a procedural hull on the
 *   seakeeping model that is a sea hull, a PO scatterer and a wake vessel at once, against its
 *   scenario, byte for byte.
 * - seakeeping.pose: the ship-sea example's pose run p-ss3-30-up with a 20 s record (written by
 *   the fixture ship_sea_cases, tests/scenario) against the Simulator with its explicit pulse
 *   times, byte for byte.
 * - seakeeping.pose_full: the same at the documented 1800 s record (18,432 pulses, a response
 *   table of 38,957 rows over 4.7 million waves; about 12 s).
 * - seakeeping.example: the ship-sea SAR run c-ss3-30-up-rest (the feeder at rest on its track as
 *   a sea hull) with a 128 m patch region, its own pipeline and its scenario against the
 *   Simulator. The SAR runs with motion are in the frequency domain, which ship motion is not
 *   supported in.
 */
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <map>
#include <optional>

#include "example.hpp"
#include "internal.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;

  constexpr const char* kReference = "tests/simulator/seakeeping_pd.yaml";
  constexpr std::int64_t kEpoch = 1300000000000000000;
  constexpr std::int64_t kPulses = 64;
  const char* const kSeaReason =
      "the ocean surface and sea clutter cannot restart for a next collection";

  std::string text_of(const char* relative) { return read_file(repository_path(relative)); }

  Example reference_example(const std::string& label, const std::string& text) {
    Example example = example_from_scenario_text(label, text);
    return example;
  }

  // The number of models of `type` in the reduced pipeline of `example`.
  std::size_t models_of(const ParamTree& pipeline, std::string_view type) {
    std::size_t count = 0;
    for (const auto& [name, model] : pipeline.find("models")->entries())
      if (model.find("type")->string() == type) ++count;
    return count;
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

  sim::PlainTarget body_target(std::int64_t id, const Vec3& position, std::size_t body) {
    sim::PlainTarget target;
    target.id = id;
    target.position_m = position;
    target.body = body;
    return target;
  }

  // The ship-sea example's tug (ss5_reference.json "particulars") as a seakeeping hull.
  sim::SeakeepingHull tug_hull() {
    sim::SeakeepingHull hull;
    hull.length_m = 24.36;
    hull.beam_m = 12.14;
    hull.draft_m = 3.0;
    hull.center_of_gravity_m = {-2.13, 0.0, 1.02};
    hull.natural_periods_s =
        sim::HullModes{4.197411399439375, 6.317587835335493, 3.6350649020488905};
    hull.damping_ratio = {0.25, 0.08, 0.25};
    hull.waterplane.shape = sim::WaterplaneShape::rectangle;
    hull.waterplane.points = std::array<std::int32_t, 2>{64, 16};
    return hull;
  }

  // seakeeping_pd.yaml: motion 0 the track, motion 1 the tug's seakeeping model on it,
  // motion 2 the radar's still linear motion (entity 7).
  struct Ship {
    std::vector<sim::MotionModel> motions;
    std::vector<sim::Platform> platforms;
    std::vector<sim::PlainTarget> targets{body_target(1, {0.0, 0.0, 0.0}, 1),
                                          body_target(2, {10.0, 0.0, 0.0}, 1),
                                          body_target(3, {0.0, 10.0, 0.0}, 1),
                                          body_target(4, {0.0, 0.0, 10.0}, 1)};
    Ship() {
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
      ship.seakeeping.hull = tug_hull();
      sim::MotionModel mast;
      mast.position_m = {0.0, 0.0, 4000.0};
      motions = {track, ship, mast};
      sim::Platform platform;
      platform.entity_id = 7;
      platform.motion = 2;
      platforms = {platform};
    }
    Ship(const Ship&) = delete;
    Ship& operator=(const Ship&) = delete;
    sim::Sea sea() const {
      sim::Sea sea;
      sea.surface.seed = 7;
      sea.surface.sea_state = 3;
      sea.surface.direction_deg = 270.0;
      sea.surface.region.center_m = std::array<double, 2>{0.0, 2000.0};
      sea.surface.region.extent_m = std::array<double, 2>{256.0, 256.0};
      sea.surface.region.spacing_m = 1.0;
      sea.surface.second_order.enabled = false;
      return sea;
    }
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.timing.prf_hz = 100.0;
      value.timing.pulses = kPulses;
      value.timing.samples = 256;
      value.timing.sample_rate_hz = 67108864.0;
      value.timing.sample_delay_s = 2.9636e-05;
      value.waveform.carrier_hz = 9.65e9;
      value.waveform.peak_power_w = 1.0;
      value.waveform.family = sim::WaveformFamily::barker13;
      value.waveform.chip_duration_s = 5.960464477539063e-08;
      value.receiver.noise = sim::Noise{.mode = sim::NoiseMode::off};
      value.platforms = platforms;
      value.motions = motions;
      value.scene.rcs_seed = 1;
      value.epoch = Epoch{kEpoch};
      value.sea = sea();
      return value;
    }
    sim::TargetUpdate update() const {
      sim::TargetUpdate value;
      value.plain = targets;
      return value;
    }
  };

  // One dwell of `config` with the ship's targets; prints the wall time of setup() and the dwell.
  Dwell timed(const sim::SimulatorConfig& config,
              const sim::TargetUpdate& targets,
              const std::string& label) {
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup");
    const double setup_s = seconds_since(begin);
    ok(simulator.update_targets(targets), simulator, label + ": update_targets");
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, label + ": dwell");
    std::printf("%s: setup() %.2f s, dwell %.2f s\n", label.c_str(), setup_s, seconds_since(begin));
    return typed_dwell(simulator);
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.targets

  void targets() {
    const Ship ship;
    const std::string text = text_of(kReference);
    const Example example = reference_example(kReference, text);
    require(models_of(example.pipeline, "curf.simulation.platform.seakeeping") == 1,
            "the reference has no seakeeping model");
    const Dwell expected = run_example(example);
    signal_present(expected, "the reference");
    const Dwell typed = timed(ship.config(), ship.update(), "targets on the seakeeping model");
    agree_bytes(typed, expected, "seakeeping_pd.yaml against the Simulator");
    // The targets on the track alone (no wave response) differ.
    std::vector<sim::PlainTarget> still = ship.targets;
    for (sim::PlainTarget& target : still) target.body = 0;
    sim::TargetUpdate update;
    update.plain = still;
    const Dwell track =
        run_simulator(ship.config(), [&](Simulator& s) { ok(s.update_targets(update), s, "u"); });
    require(compare(typed, track).agreement == Agreement::none,
            "the targets on the track alone agree with the seakeeping model (negative control)");
    std::printf("targets: byte for byte; unlike the track alone\n");
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.platform

  void platform() {
    const Ship ship;
    // The radar rides the tug (motion 1); target 1 rides it too, three stand in the scene.
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 1;
    sim::SimulatorConfig config = ship.config();
    config.platforms = platforms;
    config.motions = std::span<const sim::MotionModel>(ship.motions.data(), 2);
    config.timing.samples = 512;
    config.timing.sample_delay_s = 6.0e-6;
    std::vector<sim::PlainTarget> targets{body_target(1, {30.0, 0.0, 10.0}, 1)};
    for (std::int64_t i = 0; i < 3; ++i) {
      sim::PlainTarget target;
      target.id = 2 + i;
      target.position_m = {100.0 * static_cast<double>(i), 3000.0 + 200.0 * i, 0.0};
      targets.push_back(target);
    }
    sim::TargetUpdate update;
    update.plain = targets;
    std::string text = text_of(kReference);
    text = replaced(text,
                    "    - {id: 1, position_m: [0.0, 0.0, 0.0], kinematics: tug, coefficient: "
                    "[1.0, 0.0]}\n"
                    "    - {id: 2, position_m: [10.0, 0.0, 0.0], kinematics: tug, "
                    "coefficient: [1.0, 0.0]}\n"
                    "    - {id: 3, position_m: [0.0, 10.0, 0.0], kinematics: tug, "
                    "coefficient: [1.0, 0.0]}\n"
                    "    - {id: 4, position_m: [0.0, 0.0, 10.0], kinematics: tug, "
                    "coefficient: [1.0, 0.0]}\n",
                    "    - {id: 1, position_m: [30.0, 0.0, 10.0], kinematics: tug}\n"
                    "    - {id: 2, position_m: [0.0, 3000.0, 0.0]}\n"
                    "    - {id: 3, position_m: [100.0, 3200.0, 0.0]}\n"
                    "    - {id: 4, position_m: [200.0, 3400.0, 0.0]}\n");
    text = replaced(text,
                    "platform: {entity_id: 7, position_m: [0.0, 0.0, 4000.0]}",
                    "platform: {entity_id: 7, kinematics: tug}");
    text = replaced(text, "  samples: 256\n", "  samples: 512\n");
    text = replaced(text, "  sample_delay_s: 2.9636e-05\n", "  sample_delay_s: 6.0e-06\n");
    const Example example = reference_example("shipborne radar", text);
    require(models_of(example.pipeline, "curf.simulation.platform.seakeeping") == 1,
            "the shipborne scenario builds more than one seakeeping model for the ship");
    const ParamTree* platform_model = example.pipeline.find("models")->find("platform");
    require(platform_model && platform_model->find("type")->string() ==
                                  std::string_view("curf.simulation.platform.seakeeping"),
            "the scenario's platform model is not the seakeeping model");
    const Dwell expected = run_example(example);
    signal_present(expected, "the shipborne scenario");
    const Dwell typed = timed(config, update, "shipborne radar");
    agree_bytes(typed, expected, "a shipborne radar against its scenario");
    // The same radar on the track alone (no wave response) differs.
    std::vector<sim::Platform> on_track(1);
    on_track[0].entity_id = 7;
    on_track[0].motion = 0;
    sim::SimulatorConfig track_config = config;
    track_config.platforms = on_track;
    const Dwell track = run_simulator(track_config, [&](Simulator& s) {
      ok(s.update_targets(update), s, "update_targets");
    });
    require(compare(typed, track).agreement == Agreement::none,
            "a radar on the track alone agrees with the shipborne radar (negative control)");
    std::printf("platform: byte for byte; one seakeeping model, the platform's\n");
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.rao

  // A curf.rao file of heave, roll and pitch over 6 frequencies and 4 headings.
  std::string rao_file() {
    const std::string path = std::filesystem::absolute("seakeeping-rao.json").string();
    std::ofstream file(path);
    const char* grid =
        "[[1.0, 1.0, 0.9, 0.6, 0.3, 0.1], [1.0, 1.0, 0.9, 0.6, 0.3, 0.1], "
        "[1.0, 1.0, 0.9, 0.6, 0.3, 0.1], [1.0, 1.0, 0.9, 0.6, 0.3, 0.1]]";
    const char* angles =
        "[[0.02, 0.03, 0.05, 0.04, 0.02, 0.01], [0.02, 0.03, 0.05, 0.04, 0.02, 0.01], "
        "[0.02, 0.03, 0.05, 0.04, 0.02, 0.01], [0.02, 0.03, 0.05, 0.04, 0.02, 0.01]]";
    const char* phase =
        "[[0, 10, 20, 30, 40, 50], [0, 10, 20, 30, 40, 50], [0, 10, 20, 30, 40, 50], "
        "[0, 10, 20, 30, 40, 50]]";
    file << "{\"format\": \"curf.rao\", \"version\": 1, \"reference\": \"rotation_center\", "
            "\"time_convention\": \"exp(-i omega t)\", "
            "\"frequency_rad_s\": [0.3, 0.5, 0.7, 0.9, 1.2, 1.6], "
            "\"heading_deg\": [-180, -90, 0, 90], \"dofs\": {"
         << "\"heave\": {\"units\": \"m/m\", \"amplitude\": " << grid
         << ", \"phase_deg\": " << phase
         << "}, \"roll\": {\"units\": \"rad/m\", \"amplitude\": " << angles
         << ", \"phase_deg\": " << phase
         << "}, \"pitch\": {\"units\": \"rad/m\", \"amplitude\": " << angles
         << ", \"phase_deg\": " << phase << "}}}\n";
    require(file.good(), "the RAO file could not be written");
    return path;
  }

  void rao() {
    const Ship ship;
    const std::string path = rao_file();
    std::vector<sim::MotionModel> motions = ship.motions;
    motions[1].seakeeping.method = sim::SeakeepingMethod::rao;
    motions[1].seakeeping.rao_path = path;
    sim::SimulatorConfig config = ship.config();
    config.motions = motions;
    std::string text = text_of(kReference);
    text = replaced(text,
                    "    method: wave_follower\n",
                    "    method: rao\n    rao_path: " + path + "\n");
    const Dwell expected = run_example(reference_example("the RAO method", text));
    const Dwell typed = timed(config, ship.update(), "RAO method");
    agree_bytes(typed, expected, "the RAO method against its scenario");
    const Dwell follower = run_simulator(ship.config(), [&](Simulator& s) {
      ok(s.update_targets(ship.update()), s, "update_targets");
    });
    require(compare(typed, follower).agreement == Agreement::none,
            "the RAO method agrees with the wave follower");
    std::filesystem::remove(path);
    std::printf("rao: byte for byte; unlike the wave follower\n");
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.dwells

  // Three dwells of `config` with `targets`, each after the first rebuilt for the sea.
  std::vector<Dwell> three(const sim::SimulatorConfig& config,
                           const sim::TargetUpdate& targets,
                           const std::string& label) {
    Simulator simulator;
    auto begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup");
    std::printf("%s: setup() %.2f s\n", label.c_str(), seconds_since(begin));
    ok(simulator.update_targets(targets), simulator, label + ": update_targets");
    std::vector<Dwell> dwells;
    for (std::int64_t k = 0; k < 3; ++k) {
      begin = std::chrono::steady_clock::now();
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
        require(record.route == detail::Route::rebuilt && record.reason == kSeaReason,
                label + ": dwell " + std::to_string(k) + " took another route (\"" + record.reason +
                    "\")");
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  void dwells() {
    const Ship ship;
    sim::SimulatorConfig config = ship.config();
    config.receiver.noise = sim::Noise{};
    const std::vector<Dwell> noisy = three(config, ship.update(), "three dwells");
    const std::int64_t origin = noisy[0].start.gps_ns;
    require(origin == kEpoch, "dwell 0 does not start at the epoch");
    const std::string base = replaced(text_of(kReference),
                                      "  receiver: {system_loss: 1.0}\n",
                                      "  receiver: {noise: {}}\n");
    for (std::int64_t k = 0; k < 3; ++k) {
      const Dwell& dwell = noisy[static_cast<std::size_t>(k)];
      const std::string name = "dwell " + std::to_string(k);
      const auto reference = [&](bool pin) {
        std::string text = replaced(base,
                                    "epoch_gps_ns: 1300000000000000000",
                                    "epoch_gps_ns: " + std::to_string(dwell.start.gps_ns));
        text =
            replaced(text, "radar:\n", "radar:\n  collection_id: " + std::to_string(1 + k) + "\n");
        if (pin) {
          text = replaced(
              text,
              "  surface:\n    seed: 7\n",
              "  surface:\n    epoch_gps_ns: " + std::to_string(origin) + "\n    seed: 7\n");
          text = replaced(
              text,
              "    type: track\n",
              "    type: track\n    reference_epoch_gps_ns: " + std::to_string(origin) + "\n");
        }
        Example example = reference_example(name, text);
        if (k > 0) set_param(example, "timeline", "transmission_id_offset", k * kPulses);
        return run_example(example, kEpoch);
      };
      agree_bytes(dwell, reference(true), name + " against its scenario");
      if (k == 1)
        require(compare(dwell, reference(false)).agreement == Agreement::none,
                name + ": its scenario without the pins agrees too (negative control)");
    }
    std::printf("dwells: 3 dwells equal their scenarios with the sea and the track pinned\n");

    // What continues: dwell 1 against pulses 64 to 127 of one collection of 128 pulses, without
    // noise. The response table of dwell 1 is anchored to its own start and begins from the
    // steady response, so the motion continues to within the table's interpolation and the
    // spin-up's decayed start transient, not bit for bit.
    {
      const sim::SimulatorConfig quiet = ship.config();
      Simulator simulator;
      ok(simulator.setup(quiet), simulator, "setup");
      ok(simulator.update_targets(ship.update()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "dwell 0");
      ok(simulator.execute(), simulator, "dwell 1");
      const Dwell second = typed_dwell(simulator);
      sim::SimulatorConfig whole = quiet;
      whole.timing.pulses = 2 * kPulses;
      const Dwell both = run_simulator(whole, [&](Simulator& s) {
        ok(s.update_targets(ship.update()), s, "update_targets");
      });
      const auto [largest, peak] = difference(second, both, kPulses);
      std::printf("continuation: largest |IQ difference| %.3g, peak %.3g (%.2e of the peak)\n",
                  largest,
                  peak,
                  largest / peak);
      require(peak > 0, "the second half is all zero");
      require(largest > 0, "dwell 1 continues the collection byte for byte: not expected");
      // Measured: 3.4e-7 of the peak.
      require(largest / peak < 1e-5,
              "dwell 1 does not continue the collection to within 1e-5 of the peak");
    }
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.refusals

  void still_runs(Simulator& simulator,
                  const sim::SimulatorConfig& config,
                  const sim::TargetUpdate& targets,
                  const std::string& label) {
    ok(simulator.setup(config), simulator, label + ": setup after the refusal");
    ok(simulator.update_targets(targets), simulator, label + ": update_targets after the refusal");
    ok(simulator.execute(), simulator, label + ": a dwell after the refusal");
  }

  void refusals() {
    const Ship ship;
    const sim::SimulatorConfig good = ship.config();
    const sim::TargetUpdate targets = ship.update();
    Simulator simulator;
    const double nan = std::numeric_limits<double>::quiet_NaN();
    std::size_t count = 0;
    const auto refused =
        [&](const std::string& label,
            const std::function<void(std::vector<sim::MotionModel>&, sim::SimulatorConfig&)>&
                change,
            StatusCode code,
            const std::string& path) {
          std::vector<sim::MotionModel> motions = ship.motions;
          sim::SimulatorConfig config = good;
          change(motions, config);
          config.motions = motions;
          expect(simulator.setup(config), code, simulator, path, label);
          ++count;
        };
    const auto value = [&](const std::string& label,
                           const std::function<void(sim::Seakeeping&)>& change,
                           const std::string& path) {
      refused(
          label,
          [&](std::vector<sim::MotionModel>& m, sim::SimulatorConfig&) { change(m[1].seakeeping); },
          StatusCode::invalid_argument,
          path);
    };
    const std::string k = "motions[1].seakeeping.";
    // Where seakeeping runs.
    refused(
        "no sea",
        [](std::vector<sim::MotionModel>&, sim::SimulatorConfig& c) { c.sea = std::nullopt; },
        StatusCode::invalid_argument,
        "motions[1]");
    refused(
        "fmcw",
        [](std::vector<sim::MotionModel>&, sim::SimulatorConfig& c) {
          c.mode = sim::Mode::fmcw;
          c.ramp.duration_s = 1.0e-4;
          c.ramp.slope_hz_per_s = 1.0e12;
        },
        StatusCode::invalid_argument,
        "sea");
    {
      std::vector<sim::Platform> pair(2);
      pair[0].role = sim::PlatformRole::transmitter;
      pair[1].role = sim::PlatformRole::receiver;
      pair[1].entity_id = 2;
      refused(
          "bistatic",
          [&](std::vector<sim::MotionModel>&, sim::SimulatorConfig& c) { c.platforms = pair; },
          StatusCode::not_supported,
          "sea");
    }
    {
      // Bistatic SAR with a sea value the model refuses: the mode first, as the scenario refuses
      // `$.mode` before it reads the sea (not_supported).
      std::vector<sim::Platform> pair(2);
      pair[0].role = sim::PlatformRole::transmitter;
      pair[1].role = sim::PlatformRole::receiver;
      pair[1].entity_id = 2;
      refused(
          "bistatic SAR with a bad sea",
          [&](std::vector<sim::MotionModel>&, sim::SimulatorConfig& c) {
            c.mode = sim::Mode::sar;
            c.platforms = pair;
            sim::Sea bad = ship.sea();
            bad.surface.choppiness = 5.0;
            c.sea = bad;
          },
          StatusCode::not_supported,
          "mode");
    }
    refused(
        "SAR frequency domain",
        [](std::vector<sim::MotionModel>& m, sim::SimulatorConfig& c) {
          c.mode = sim::Mode::sar;
          c.domain = sim::SampleDomain::frequency;
          c.timing.sample_rate_hz = 0;
          c.timing.sample_delay_s = 0;
          c.sar.scene_reference_m = {0.0, 2000.0, 0.0};
          c.sar.frequency_step_hz = 1.0e6;
          c.sar.delay_support_s = {-1.0e-6, 1.0e-6};
          m[2].velocity_m_s = {0.0, 0.0, 0.0};
        },
        StatusCode::not_supported,
        "motions[1].kind");
    // The model's structure.
    refused(
        "a reference",
        [](std::vector<sim::MotionModel>& m, sim::SimulatorConfig&) { m[1].reference = Epoch{0}; },
        StatusCode::invalid_argument,
        "motions[1].reference");
    refused(
        "no base",
        [](std::vector<sim::MotionModel>& m, sim::SimulatorConfig&) { m[1].base.reset(); },
        StatusCode::invalid_argument,
        "motions[1].base");
    refused(
        "its own base",
        [](std::vector<sim::MotionModel>& m, sim::SimulatorConfig&) { m[1].base = 1; },
        StatusCode::invalid_argument,
        "motions[1].base");
    refused(
        "a cycle",
        [](std::vector<sim::MotionModel>& m, sim::SimulatorConfig&) {
          m[0] = m[1];
          m[0].base = 1;
        },
        StatusCode::invalid_argument,
        "motions[0].base");
    // The values, as the model reads them.
    value(
        "length not finite",
        [&](sim::Seakeeping& s) { s.hull.length_m = nan; },
        k + "hull.length_m");
    value("negative beam", [](sim::Seakeeping& s) { s.hull.beam_m = -1.0; }, k + "hull.beam_m");
    value("draft 0", [](sim::Seakeeping& s) { s.hull.draft_m = 0.0; }, k + "hull.draft_m");
    value(
        "damping above 1",
        [](sim::Seakeeping& s) { s.hull.damping_ratio.roll = 1.5; },
        k + "hull.damping_ratio");
    value(
        "periods and GMs",
        [](sim::Seakeeping& s) {
          s.hull.gm_t_m = 1.0;
          s.hull.gm_l_m = 100.0;
        },
        k + "hull.natural_periods_s");
    value(
        "neither periods nor GMs",
        [](sim::Seakeeping& s) { s.hull.natural_periods_s = std::nullopt; },
        k + "hull.natural_periods_s");
    value(
        "a period of 0",
        [](sim::Seakeeping& s) { s.hull.natural_periods_s->pitch = 0.0; },
        k + "hull.natural_periods_s");
    value(
        "waterplane points",
        [](sim::Seakeeping& s) { s.hull.waterplane.points = std::array<std::int32_t, 2>{1, 16}; },
        k + "hull.waterplane.points");
    value("step 0", [](sim::Seakeeping& s) { s.step_s = 0.0; }, k + "step_s");
    value(
        "rao without a file",
        [](sim::Seakeeping& s) { s.method = sim::SeakeepingMethod::rao; },
        k + "rao_path");
    value(
        "a missing RAO file",
        [](sim::Seakeeping& s) {
          s.method = sim::SeakeepingMethod::rao;
          s.rao_path = "no-such-seakeeping-rao.json";
        },
        k + "rao_path");
    {
      const std::string path = std::filesystem::absolute("seakeeping-bad-rao.json").string();
      std::ofstream(path) << "{\"format\": \"curf.rao\", \"version\": 2}\n";
      value(
          "an RAO file of another version",
          [&](sim::Seakeeping& s) {
            s.method = sim::SeakeepingMethod::rao;
            s.rao_path = path;
          },
          k + "rao_path");
      std::filesystem::remove(path);
    }
    {
      // A readable RAO file with the wave follower: the model's rule, not the file stamp.
      const std::string path = rao_file();
      value(
          "a file with the wave follower",
          [&](sim::Seakeeping& s) { s.rao_path = path; },
          k + "rao_path");
      require(std::string(simulator.last_error().message).find("only to method rao") !=
                  std::string::npos,
              "a file with the wave follower is not refused by the model's rule");
      std::filesystem::remove(path);
    }
    // A sea without clutter that nothing reads.
    refused(
        "a sea nothing reads",
        [](std::vector<sim::MotionModel>& m, sim::SimulatorConfig& c) {
          m.resize(1);
          m[0].kind = sim::MotionKind::linear;
          m[0].position_m = {0.0, 0.0, 4000.0};
          c.platforms = {};
        },
        StatusCode::invalid_argument,
        "sea.clutter");
    {
      // Wakes over a sea without clutter and without a mesh scene: nothing reads them.
      sim::SimulatorConfig config = good;
      config.wakes = sim::Wakes{};
      expect(simulator.setup(config), StatusCode::invalid_argument, simulator, "wakes", "wakes");
      ++count;
    }
    if (detail::complex_scene_available()) {
      // Hulls over a sea without clutter: they hide clutter patches.
      sim::Mesh box;
      box.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                .size_x_m = 4.0,
                                                .size_y_m = 4.0,
                                                .size_z_m = 2.0};
      box.kinematics = 1;
      const std::vector<sim::Mesh> meshes{box};
      const std::vector<std::size_t> hulls{0};
      sim::Sea sea = ship.sea();
      sea.hulls = hulls;
      sim::SimulatorConfig config = good;
      config.sea = sea;
      config.meshes = meshes;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "sea.hulls",
             "hulls over a sea without clutter");
      ++count;
    }
    // A setup() refused by a range check leaves the Simulator as it was (state.setup); the
    // refusals at execute() and at prepare below are each followed by a dwell.

    // A sampled base whose knots cover the dwell but not the spin-up: refused at execute (the
    // ship is queried by its targets), then at setup() when the radar rides the ship.
    {
      std::vector<sim::MotionModel> motions = ship.motions;
      const std::vector<double> times{-1.0, 0.0, 1.0, 2.0};
      const std::vector<std::array<double, 3>> positions{{4.0, 2000.0, 1.02},
                                                         {0.0, 2000.0, 1.02},
                                                         {-4.0, 2000.0, 1.02},
                                                         {-8.0, 2000.0, 1.02}};
      motions[0] = sim::MotionModel{};
      motions[0].kind = sim::MotionKind::sampled;
      motions[0].trajectory.times = {Epoch{kEpoch}, times};
      motions[0].trajectory.position_m = positions;
      sim::SimulatorConfig config = good;
      config.motions = motions;
      ok(simulator.setup(config), simulator, "a short sampled base: setup");
      ok(simulator.update_targets(targets), simulator, "a short sampled base: update_targets");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "motions[0].trajectory.times",
             "a sampled base that does not cover the spin-up");
      std::vector<sim::Platform> riding(1);
      riding[0].entity_id = 7;
      riding[0].motion = 1;
      config.platforms = riding;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "motions[0].trajectory.times",
             "a shipborne radar on a sampled base that does not cover the spin-up");
      count += 2;
      still_runs(simulator, good, targets, "after the coverage refusals");
    }

    // Explicit pulse times whose first pulse comes after the response table's lead (the
    // tug's spin-up of 86.9 s): the poses at the dwell's start would leave the table.
    {
      std::vector<double> times;
      for (std::int64_t i = 0; i < kPulses; ++i)
        times.push_back(200.0 + 0.01 * static_cast<double>(i));
      sim::SimulatorConfig config = good;
      config.timing.prf_hz = 0;
      config.timing.pulse_times_s = times;
      ok(simulator.setup(config), simulator, "late explicit times: setup");
      ok(simulator.update_targets(targets), simulator, "late explicit times: update_targets");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "timing.pulse_times_s",
             "explicit pulse times that start after the response table's lead");
      ++count;
      still_runs(simulator, good, targets, "after the explicit-time refusal");
    }

    // A sampled base that covers the spin-up but ends within the table's last step past the
    // dwell (the dwell's last pulse at 0.63 s, its receive span, one second and two steps end at
    // 1.7300 s; the table's rows run up to one step further): refused at its knots; ending
    // after 1.7801 s, it runs.
    for (const double end_s : {1.74, 1.79}) {
      std::vector<sim::MotionModel> motions = ship.motions;
      const std::vector<double> times{-200.0, 0.0, end_s};
      const std::vector<std::array<double, 3>> positions{{800.0, 2000.0, 1.02},
                                                         {0.0, 2000.0, 1.02},
                                                         {-4.0 * end_s, 2000.0, 1.02}};
      motions[0] = sim::MotionModel{};
      motions[0].kind = sim::MotionKind::sampled;
      motions[0].trajectory.times = {Epoch{kEpoch}, times};
      motions[0].trajectory.position_m = positions;
      sim::SimulatorConfig config = good;
      config.motions = motions;
      ok(simulator.setup(config), simulator, "a base ending past the dwell: setup");
      ok(simulator.update_targets(targets), simulator, "a base ending past the dwell: targets");
      if (end_s < 1.75) {
        expect(simulator.execute(),
               StatusCode::invalid_argument,
               simulator,
               "motions[0].trajectory.times",
               "a sampled base that ends within the table's last step");
        ++count;
      } else {
        ok(simulator.execute(), simulator, "a sampled base that covers the table: dwell");
      }
    }

    // A seakeeping model on a seakeeping base whose spin-up is shorter: the outer table reads
    // the inner model before its table begins, which the model refuses when the pipeline is
    // prepared (at $.execution, the Simulator usable).
    {
      std::vector<sim::MotionModel> motions = ship.motions;
      sim::MotionModel outer = ship.motions[1];
      outer.base = 1;
      outer.seakeeping.hull.damping_ratio.roll = 0.02;
      motions.push_back(outer);
      sim::SimulatorConfig config = good;
      config.motions = motions;
      std::vector<sim::PlainTarget> riding = ship.targets;
      for (sim::PlainTarget& target : riding) target.body = 3;
      sim::TargetUpdate update;
      update.plain = riding;
      ok(simulator.setup(config), simulator, "a seakeeping base: setup");
      ok(simulator.update_targets(update), simulator, "a seakeeping base: targets");
      const Status status = simulator.execute();
      std::printf("a seakeeping model on a seakeeping base with a shorter spin-up: %s\n",
                  describe(status, simulator.last_error()).c_str());
      require(!is_ok(status) && std::string(simulator.last_error().path) == "$.execution",
              "a seakeeping base with a shorter spin-up was not refused at prepare");
      ++count;
      still_runs(simulator, good, targets, "after the seakeeping base refusal");
    }

    // A changed RAO file: refused at the next execute(), before anything runs.
    {
      const std::string path = rao_file();
      std::vector<sim::MotionModel> motions = ship.motions;
      motions[1].seakeeping.method = sim::SeakeepingMethod::rao;
      motions[1].seakeeping.rao_path = path;
      sim::SimulatorConfig config = good;
      config.motions = motions;
      ok(simulator.setup(config), simulator, "an RAO file: setup");
      ok(simulator.update_targets(targets), simulator, "an RAO file: update_targets");
      ok(simulator.execute(), simulator, "an RAO file: dwell 0");
      std::ofstream(path, std::ios::app) << " \n";
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             k + "rao_path",
             "a changed RAO file");
      ++count;
      std::filesystem::remove(path);
      still_runs(simulator, good, targets, "after the RAO file refusal");
    }
    std::printf("refusals: %zu refused at their paths; the Simulator runs after each\n", count);
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.meshes

  void meshes() {
    if (!detail::complex_scene_available()) throw Skip("the complex scene is not built in");
    const Ship ship;
    // The ship's hull: a 60 m box about the hull's center of gravity, on the seakeeping model,
    // that hides sea clutter patches, scatters by physical optics and leaves a wake.
    sim::Mesh hull;
    hull.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                               .size_x_m = 60.0,
                                               .size_y_m = 10.0,
                                               .size_z_m = 8.0};
    hull.mesh.id = 1;
    hull.kinematics = 1;
    hull.scattering.method = sim::MeshMethod::po;
    hull.scattering.max_tile_m = 1.0;
    const std::vector<sim::Mesh> meshes{hull};
    const std::vector<std::size_t> hulls{0};
    const std::vector<sim::WakeVessel> vessels{sim::WakeVessel{.mesh = 0}};
    sim::Sea sea = ship.sea();
    sea.surface.overrides.wind_speed_mps = 6.0;
    sea.clutter.emplace().seed = 3;
    sea.clutter->region = {{-24.0, 1976.0}, {48.0, 48.0}};
    sea.clutter->patch_spacing_m = 1.0;
    sea.hulls = hulls;
    sim::Wakes wakes;
    wakes.components.kelvin = false;
    wakes.max_age_s = 30.0;
    wakes.vessels = vessels;
    sim::SimulatorConfig config = ship.config();
    config.timing.pulses = 32;
    config.antenna.transmit.type = sim::AntennaType::polarized;
    config.antenna.transmit.family = sim::PatternFamily::isotropic;
    config.antenna.transmit.polarization.kind = sim::PolarizationKind::v;
    config.antenna.receive = config.antenna.transmit;
    config.sea = sea;
    config.meshes = meshes;
    config.wakes = wakes;
    config.advanced.device_memory_budget_bytes = std::int64_t{8} << 30;
    std::string text = text_of(kReference);
    text = replaced(text, "  pulses: 64\n", "  pulses: 32\n");
    text = replaced(text,
                    "  antenna: {type: isotropic, power_gain: 1.0}\n",
                    "  antenna: {type: polarized, family: isotropic, power_gain: 1.0, "
                    "polarization: {kind: V}}\n");
    text = replaced(text,
                    "    second_order: {enabled: false}\n",
                    "    second_order: {enabled: false}\n    overrides: {wind_speed_mps: 6.0}\n"
                    "  clutter:\n    seed: 3\n    region: {origin_m: [-24.0, 1976.0], extent_m: "
                    "[48.0, 48.0]}\n    patch_spacing_m: 1.0\n  hulls: [hull]\n");
    text +=
        "meshes:\n  hull:\n    mesh: {procedural: {shape: box, size_x_m: 60.0, size_y_m: "
        "10.0, size_z_m: 8.0}, id: 1}\n    kinematics: tug\n    scattering: {method: po, "
        "max_tile_m: 1.0}\n"
        "wakes:\n  components: {kelvin: false, film: true, bubbles: true, foam: true}\n  "
        "max_age_s: 30.0\n  vessels:\n    - {mesh: hull}\n"
        "execution: {device_budget_bytes: 8589934592}\n";
    const Example example = reference_example("a hull on the ship", text);
    const Dwell expected = run_example(example);
    signal_present(expected, "the hull's scenario");
    const Dwell typed = timed(config, ship.update(), "a hull on the ship");
    agree_bytes(typed, expected, "a sea hull, PO scatterer and wake vessel on the ship");
    std::printf("meshes: byte for byte\n");

    // The reach check poses a mesh on the ship without a body about the hull's center of
    // gravity, as the scenario does: with the center of gravity 30 m forward of the mesh origin
    // and the ship heading along -x, the box sits 30 m along +x from the ship's pose, and a radar
    // 2 m above it is refused there (posed about the mesh origin, the box would be 30 m away and
    // the check would pass).
    {
      std::vector<sim::MotionModel> motions = ship.motions;
      motions[1].seakeeping.hull.center_of_gravity_m = {30.0, 0.0, 0.0};
      motions[2].position_m = {30.0, 2000.0, 1.0};
      sim::Mesh box;
      box.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                .size_x_m = 4.0,
                                                .size_y_m = 4.0,
                                                .size_z_m = 2.0};
      box.kinematics = 1;
      box.scattering.method = sim::MeshMethod::po;
      box.scattering.max_tile_m = 1.0;
      const std::vector<sim::Mesh> near{box};
      sim::SimulatorConfig reach = ship.config();
      reach.motions = motions;
      reach.meshes = near;
      reach.advanced.device_memory_budget_bytes = std::int64_t{1} << 30;
      Simulator simulator;
      const Status status = simulator.setup(reach);
      const Status dwell = is_ok(status) ? simulator.execute() : status;
      require(dwell.code == StatusCode::invalid_argument &&
                  std::string(simulator.last_error().path) == "meshes[0]",
              "a radar within the reach of a mesh on the ship (about its center of gravity) was "
              "not refused at meshes[0]: " +
                  describe(dwell, simulator.last_error()));
      ok(simulator.setup(ship.config()), simulator, "setup after the reach refusal");
      ok(simulator.update_targets(ship.update()), simulator, "targets after the reach refusal");
      ok(simulator.execute(), simulator, "a dwell after the reach refusal");
      std::printf("a mesh on the ship is posed about the hull's center of gravity\n");
    }

    // A seakeeping model that nothing rides, with only a mesh on the track: the seakeeping model
    // and the sea it reads are left out of the pipeline, which runs.
    {
      sim::Mesh box;
      box.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                .size_x_m = 4.0,
                                                .size_y_m = 4.0,
                                                .size_z_m = 2.0};
      box.kinematics = 0;
      box.scattering.method = sim::MeshMethod::po;
      box.scattering.max_tile_m = 1.0;
      const std::vector<sim::Mesh> on_track{box};
      sim::SimulatorConfig lone = ship.config();
      lone.meshes = on_track;
      lone.advanced.device_memory_budget_bytes = std::int64_t{1} << 30;
      const Dwell dwell = run_simulator(lone);
      require(nontrivial(dwell), "a mesh on the track beside an unridden ship: the dwell is zero");
      std::printf("an unridden seakeeping model beside a mesh on the track runs\n");
    }
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.pose and seakeeping.pose_full: the example's pose run (ship_sea_case.py pose).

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

  std::string case_directory(const char* name) {
    const char* root = std::getenv("CURF_SHIP_SEA_CASES");
    require(root != nullptr, "set CURF_SHIP_SEA_CASES (the fixture ship_sea_cases)");
    return std::string(root) + "/" + name;
  }

  // The example's pipeline with the Simulator's run identity: execution.run_id and each block's
  // scenario_id and scene_version 1 (the run context of run_example).
  Example simulator_identity(const std::string& label, const ParamTree& pipeline) {
    Example reference = reduce(label, pipeline);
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
    return reference;
  }

  // The sea of a ship-sea pipeline's `sea` params.
  sim::Sea pipeline_sea(const ParamTree& s) {
    sim::Sea sea;
    sea.surface.seed = at(s, "seed").integer();
    sea.surface.sea_state = static_cast<std::int32_t>(at(s, "sea_state").integer());
    sea.surface.direction_deg = number(at(s, "direction_deg"));
    sea.surface.current_mps = pair_of(at(s, "current_mps"));
    sea.surface.choppiness = number(at(s, "choppiness"));
    sea.surface.mean_level_m = number(at(s, "mean_level_m"));
    const ParamTree& overrides = at(s, "overrides");
    require(overrides.size() == 0, "the sea has overrides");
    sea.surface.region.center_m = pair_of(at(s, "region.center_m"));
    sea.surface.region.extent_m = pair_of(at(s, "region.extent_m"));
    sea.surface.region.spacing_m = number(at(s, "region.spacing_m"));
    sea.surface.second_order = {at(s, "second_order.enabled").boolean(),
                                static_cast<std::int32_t>(at(s, "second_order.rank").integer())};
    sea.surface.epoch = Epoch{at(s, "epoch_gps_ns").integer()};
    return sea;
  }

  // A track model of a ship-sea pipeline.
  sim::MotionModel pipeline_track(const ParamTree& t) {
    sim::MotionModel track;
    track.kind = sim::MotionKind::track;
    const std::string kind(at(t, "kind").string());
    require(kind == "constant_velocity" || kind == "stationary", "an unexpected track kind");
    track.track =
        kind == "stationary" ? sim::TrackKind::stationary : sim::TrackKind::constant_velocity;
    track.reference = Epoch{at(t, "reference_epoch_gps_ns").integer()};
    track.position_m = vec_of(at(t, "position_m"));
    track.heading_rad = number(at(t, "heading_rad"));
    if (track.track == sim::TrackKind::constant_velocity)
      track.speed_m_s = number(at(t, "speed_m_s"));
    return track;
  }

  // A seakeeping model of a ship-sea pipeline, on motion `base`.
  sim::MotionModel pipeline_seakeeping(const ParamTree& p, std::size_t base) {
    sim::MotionModel ship;
    ship.kind = sim::MotionKind::seakeeping;
    ship.base = base;
    require(std::string(at(p, "method").string()) == "wave_follower", "not the wave follower");
    ship.seakeeping.method = sim::SeakeepingMethod::wave_follower;
    ship.seakeeping.step_s = number(at(p, "step_s"));
    sim::SeakeepingHull& h = ship.seakeeping.hull;
    h.length_m = number(at(p, "hull.length_m"));
    h.beam_m = number(at(p, "hull.beam_m"));
    h.draft_m = number(at(p, "hull.draft_m"));
    h.center_of_gravity_m = vec_of(at(p, "hull.center_of_gravity_m"));
    h.natural_periods_s = sim::HullModes{number(at(p, "hull.natural_periods_s.heave")),
                                         number(at(p, "hull.natural_periods_s.roll")),
                                         number(at(p, "hull.natural_periods_s.pitch"))};
    h.damping_ratio = {number(at(p, "hull.damping_ratio.heave")),
                       number(at(p, "hull.damping_ratio.roll")),
                       number(at(p, "hull.damping_ratio.pitch"))};
    require(std::string(at(p, "hull.waterplane.shape").string()) == "rectangle", "not a rectangle");
    h.waterplane.shape = sim::WaterplaneShape::rectangle;
    h.waterplane.points = std::array<std::int32_t, 2>{
        static_cast<std::int32_t>(at(p, "hull.waterplane.points").items()[0].integer()),
        static_cast<std::int32_t>(at(p, "hull.waterplane.points").items()[1].integer())};
    return ship;
  }

  void pose_run(const char* name) {
    const std::string directory = case_directory(name);
    const ParamTree pipeline = parse_tree(read_file(directory + "/pipeline.yaml"));
    const ParamTree& models = at(pipeline, "models");
    const ParamTree& timeline = at(models, "timeline.params");
    std::vector<double> times;
    for (const ParamTree& t : at(timeline, "pulse_times_s").items()) times.push_back(number(t));
    std::vector<std::int64_t> ids;
    for (const ParamTree& id : at(timeline, "transmission_ids").items())
      ids.push_back(id.integer());
    std::vector<sim::MotionModel> motions{
        pipeline_track(at(models, "feeder_track.params")),
        pipeline_seakeeping(at(models, "feeder_motion.params"), 0),
        sim::MotionModel{}};
    motions[2].position_m = vec_of(at(models, "platform.params.position_m"));
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = at(models, "platform.params.entity_id").integer();
    platforms[0].motion = 2;
    std::vector<sim::PlainTarget> targets;
    for (const ParamTree& t : at(models, "scene.params.targets").items()) {
      require(at(t, "kinematics_entity").integer() ==
                  at(models, "feeder_motion.params.entity_id").integer(),
              "a pose target does not ride the feeder");
      sim::PlainTarget target = body_target(at(t, "id").integer(), vec_of(at(t, "position_m")), 1);
      target.rcs_sqm = number(at(t, "rcs_sqm"));
      targets.push_back(target);
    }
    sim::TargetUpdate update;
    update.plain = targets;
    sim::Sea sea = pipeline_sea(at(models, "sea.params"));
    const ParamTree& execution = at(pipeline, "execution");

    sim::SimulatorConfig config;
    config.timing.pulses = static_cast<std::int64_t>(times.size());
    config.timing.pulse_times_s = times;
    config.timing.transmission_ids = ids;
    config.timing.samples = at(timeline, "sample_count").integer();
    config.timing.sample_rate_hz = 1 / number(at(timeline, "axis_step"));
    config.timing.sample_delay_s = number(at(timeline, "axis0"));
    config.timing.collection_id = at(timeline, "collection_id").integer();
    config.timing.first_window = at(timeline, "first_window").integer();
    config.waveform.carrier_hz = number(at(timeline, "carrier_hz"));
    config.waveform.peak_power_w = number(at(timeline, "peak_power_w"));
    config.waveform.family = sim::WaveformFamily::barker13;
    config.waveform.chip_duration_s = number(at(models, "waveform.params.chip_duration"));
    config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::off};
    config.platforms = platforms;
    config.motions = motions;
    config.scene.rcs_seed = at(models, "rcs.params.seed").integer();
    config.advanced.rng = {
        std::stoull(std::string(execution.find("rng")->items()[0].string()), nullptr, 16),
        std::stoull(std::string(execution.find("rng")->items()[1].string()), nullptr, 16)};
    config.advanced.device_memory_budget_bytes = at(execution, "device_budget_bytes").integer();
    config.advanced.pinned_budget_bytes = at(execution, "pinned_budget_bytes").integer();
    config.advanced.host_budget_bytes = at(execution, "host_budget_bytes").integer();
    config.advanced.pulses_per_block = at(execution, "memory_plan.pulses_per_block").integer();
    config.epoch = Epoch{at(timeline, "epoch_gps_ns").integer()};
    config.sea = sea;

    Example reference = simulator_identity(directory + "/pipeline.yaml", pipeline);
    auto begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(reference);
    std::printf("the example's pose pipeline: %.1f s\n", seconds_since(begin));
    signal_present(expected, "the pose pipeline");
    const Dwell typed = timed(config, update, std::string("pose run ") + name);
    const Comparison comparison = compare(typed, expected);
    require_agreement(comparison, directory + ": the pose pipeline against the Simulator");
    require(comparison.agreement == Agreement::bytes, "the pose run is not byte for byte");
    std::printf("[1, %lld, %lld]: %s\n",
                static_cast<long long>(typed.pulses),
                static_cast<long long>(typed.samples),
                agreement_name(comparison.agreement));
  }

  void pose() { pose_run("p-ss3-30-up-20s"); }
  void pose_full() { pose_run("p-ss3-30-up"); }

  // ------------------------------------------------------------------------------------------
  // seakeeping.example: the ship-sea SAR run c-ss3-30-up-rest (ship_sea_case.py sar).

  void example() {
    // CURF_SHIP_SEA_CASE: another run ship_sea_case.py sar wrote (such as the documented
    // 512 m region); else the fixture's 128 m run.
    const char* chosen = std::getenv("CURF_SHIP_SEA_CASE");
    const std::string directory =
        chosen && *chosen ? std::string(chosen) : case_directory("c-ss3-30-up-rest-128m");
    const ParamTree record = parse_tree(read_file(directory + "/case.json"));
    const ParamTree pipeline = parse_tree(read_file(directory + "/pipeline.yaml"));
    const ParamTree& models = at(pipeline, "models");
    const ParamTree& hull = at(models, "feeder.params.mesh");
    const std::string obj(at(hull, "obj").string());
    require(std::filesystem::is_regular_file(obj), "the feeder's OBJ file is not at " + obj);
    if (!detail::complex_scene_available()) throw Skip("the complex scene is not built in");
    const ParamTree& g = at(record, "geometry");
    const std::int64_t pulses = at(g, "pulses").integer();
    std::vector<std::int64_t> ids;
    for (std::int64_t k = 0; k < pulses; ++k) ids.push_back(7000000001 + 11 * k);
    std::vector<sim::MotionModel> motions{pipeline_track(at(models, "feeder_track.params")),
                                          sim::MotionModel{}};
    motions[1].position_m = vec_of(at(g, "platform_start_m"));
    motions[1].velocity_m_s = {number(at(g, "speed_mps")), 0.0, 0.0};
    std::vector<sim::Platform> platforms(1);
    platforms[0].entity_id = 7;
    platforms[0].motion = 1;
    sim::Sea sea = pipeline_sea(at(models, "sea.params"));
    const ParamTree& c = at(models, "ocean.params");
    sea.clutter.emplace().seed = at(c, "seed").integer();
    sea.clutter->region = {pair_of(at(c, "region.origin_m")), pair_of(at(c, "region.extent_m"))};
    sea.clutter->patch_spacing_m = number(at(c, "patch_spacing_m"));
    const std::vector<std::size_t> hulls{0};
    sea.hulls = hulls;
    sim::Mesh feeder;
    feeder.mesh.obj = obj;
    feeder.mesh.id = at(hull, "id").integer();
    feeder.kinematics = 0;
    feeder.body = sim::MeshBody{vec_of(at(models, "feeder.params.body.rotation_center_m"))};
    const std::vector<sim::Mesh> meshes{feeder};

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
    config.antenna.transmit.type = sim::AntennaType::polarized;
    config.antenna.transmit.family = sim::PatternFamily::isotropic;
    config.antenna.transmit.polarization.kind = sim::PolarizationKind::h;
    config.antenna.receive = config.antenna.transmit;
    config.platforms = platforms;
    config.motions = motions;
    config.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
    config.advanced.device_memory_budget_bytes =
        at(pipeline, "execution.device_budget_bytes").integer();
    config.advanced.pinned_budget_bytes = at(pipeline, "execution.pinned_budget_bytes").integer();
    config.advanced.host_budget_bytes = at(pipeline, "execution.host_budget_bytes").integer();
    config.advanced.pulses_per_block = at(g, "pulses_per_block").integer();
    config.epoch = Epoch{at(models, "sea.params.epoch_gps_ns").integer()};
    config.sar.scene_reference_m = vec_of(at(g, "srp_m"));
    config.sar.delay_support_s = pair_of(at(g, "delay_support_s"));
    config.sar.frequency_step_hz = number(at(g, "frequency_step_hz"));
    config.sea = sea;
    config.meshes = meshes;

    Example reference = simulator_identity(directory + "/pipeline.yaml", pipeline);
    auto begin = std::chrono::steady_clock::now();
    const Dwell expected = run_example(reference);
    std::printf("the example's pipeline: %.1f s\n", seconds_since(begin));
    require(nontrivial(expected), "the example's dwell is all zero");
    // The same collection as a scenario (ship_sea_case.py), through the harness.
    const Dwell scenario =
        run_example(reference_example(directory + "/ship-sea-scenario.yaml",
                                      read_file(directory + "/ship-sea-scenario.yaml")));
    const Comparison scenario_comparison = compare(scenario, expected);
    require_agreement(scenario_comparison, "the scenario against the example's pipeline");
    Simulator simulator;
    begin = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, "setup");
    const double setup_s = seconds_since(begin);
    begin = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, "dwell 0");
    const double dwell_s = seconds_since(begin);
    const Dwell typed = typed_dwell(simulator);
    const Comparison comparison = compare(typed, expected);
    require_agreement(comparison, directory + ": the example against the Simulator");
    std::printf("[1, %lld, %lld]: Simulator %s, scenario %s; setup() %.1f s, dwell 0 %.1f s\n",
                static_cast<long long>(typed.pulses),
                static_cast<long long>(typed.samples),
                agreement_name(comparison.agreement),
                agreement_name(scenario_comparison.agreement),
                setup_s,
                dwell_s);
  }

  // ------------------------------------------------------------------------------------------
  // seakeeping.explicit: explicit pulse times against the response table's lead. The plain scene
  // binds every model as a body and reads every body's pose at the dwell's start; the trajectory
  // form, the schedule and the meshes read a seakeeping model within its table only.

  void explicit_times() {
    const Ship ship;
    const auto times_from = [](double first_s) {
      std::vector<double> times;
      for (std::int64_t i = 0; i < kPulses; ++i)
        times.push_back(first_s + 0.01 * static_cast<double>(i));
      return times;
    };
    const std::vector<double> late = times_from(200.0);
    std::vector<sim::Platform> riding(1);
    riding[0].entity_id = 7;
    riding[0].motion = 1;
    const auto shipborne = [&](const std::vector<double>& times) {
      sim::SimulatorConfig config = ship.config();
      config.platforms = riding;
      config.motions = std::span<const sim::MotionModel>(ship.motions.data(), 2);
      config.timing.samples = 512;
      config.timing.sample_delay_s = 6.0e-6;
      config.timing.prf_hz = 0;
      config.timing.pulse_times_s = times;
      return config;
    };
    sim::PlainTarget still;
    still.id = 1;
    still.position_m = {0.0, 3000.0, 0.0};
    sim::TargetUpdate plain;
    plain.plain = {&still, 1};

    // A shipborne radar without plain targets (the trajectory form): late times run.
    {
      Simulator simulator;
      ok(simulator.setup(shipborne(late)), simulator, "shipborne, late times: setup");
      ok(simulator.execute(), simulator, "shipborne, late times: dwell");
      std::printf("a shipborne radar without plain targets runs with its first pulse at 200 s\n");
    }
    // The same with a plain target (the plain form binds the ship as a body): refused.
    {
      Simulator simulator;
      ok(simulator.setup(shipborne(late)), simulator, "plain form, late times: setup");
      ok(simulator.update_targets(plain), simulator, "plain form, late times: update_targets");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "timing.pulse_times_s",
             "a plain scene with late explicit times");
      ok(simulator.setup(shipborne(times_from(0.0))), simulator, "setup after the refusal");
      ok(simulator.update_targets(plain), simulator, "update_targets after the refusal");
      ok(simulator.execute(), simulator, "a dwell after the refusal");
    }
    // Just inside the lead (the tug's spin-up of 86.87 s and two steps), with the targets on
    // the ship: runs.
    {
      sim::SimulatorConfig config = ship.config();
      config.timing.prf_hz = 0;
      const std::vector<double> inside = times_from(86.5);
      config.timing.pulse_times_s = inside;
      Simulator simulator;
      ok(simulator.setup(config), simulator, "just inside the lead: setup");
      ok(simulator.update_targets(ship.update()), simulator, "just inside the lead: targets");
      ok(simulator.execute(), simulator, "just inside the lead: dwell");
      signal_present(typed_dwell(simulator), "just inside the lead");
      std::printf("targets on the ship run with their first pulse at 86.5 s\n");
    }
    // A mesh on the ship seen by a static radar, late times: runs.
    if (detail::complex_scene_available()) {
      sim::SimulatorConfig config = ship.config();
      config.timing.prf_hz = 0;
      config.timing.pulse_times_s = late;
      sim::Mesh box;
      box.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                .size_x_m = 4.0,
                                                .size_y_m = 4.0,
                                                .size_z_m = 4.0};
      box.kinematics = 1;
      box.scattering.method = sim::MeshMethod::po;
      box.scattering.max_tile_m = 1.0;
      const std::vector<sim::Mesh> meshes{box};
      config.meshes = meshes;
      config.advanced.device_memory_budget_bytes = std::int64_t{1} << 30;
      Simulator simulator;
      ok(simulator.setup(config), simulator, "a mesh on the ship, late times: setup");
      ok(simulator.execute(), simulator, "a mesh on the ship, late times: dwell");
      std::printf("a mesh on the ship runs with its first pulse at 200 s\n");
    }
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"seakeeping.targets", targets},
      {"seakeeping.platform", platform},
      {"seakeeping.rao", rao},
      {"seakeeping.dwells", dwells},
      {"seakeeping.refusals", refusals},
      {"seakeeping.meshes", meshes},
      {"seakeeping.pose", pose},
      {"seakeeping.pose_full", pose_full},
      {"seakeeping.example", example},
      {"seakeeping.explicit", explicit_times}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

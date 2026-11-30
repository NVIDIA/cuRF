// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator with the scenario's built-in motion models (SimulatorConfig::motions,
 * Platform::motion, TargetUpdate::plain) and explicit pulse times (Timing::pulse_times_s),
 * against the scenario and pipeline files that express the same cases.
 *
 * Each check is one CTest (simulator.motion.<check>), selected by its name on the command line:
 * - motion.platform: a typed linear platform against the scenario, byte for byte: the SAR
 *   spotlight example (examples/simulation/scenarios/sar/spotlight/config/
 *   sar-td-scenario.yaml) with its target as a plain target, and the bistatic moving-receiver
 *   example (examples/simulation/scenarios/pulse-doppler/bistatic/moving-receiver.yaml) with both
 * platforms on linear models (the transmitter's velocity zero) and its constant-velocity targets as
 * plain targets; a linear platform with a yawed attitude, a constant-turn-rate track and an
 *   oscillation over that track against a scenario whose `platform.kinematics` names the same
 *   model, byte for byte.
 * - motion.bodies: plain targets riding every kind of model (linear with a yaw, the four track
 *   kinds, two oscillations, one over a track and one over a linear model, a sampled model with
 *   attitudes; one target with a body-frame offset and velocity on the oscillation, and one in
 *   the scene frame) against the scenario with the same `kinematics` section, byte for byte; the
 *   same scene with two trajectory targets added (each the Simulator's sampled body k<j>)
 *   against the scenario that writes those bodies, byte for byte; and
 *   tests/simulator/scenario_pd.yaml (three targets on sampled bodies) against typed sampled
 *   models, byte for byte.
 * - motion.plain: examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml with its
 * two constant-velocity targets as plain targets, byte for byte (on knots it agrees within the
 *   tolerance only, simulator.example.pd_ideal); one knot target in the trajectory form
 *   against the same target on its sampled body in the plain form (beside a plain target of
 *   zero RCS), byte for byte.
 * - motion.trees: the generated pipeline of the body scene, of a track platform and of a linear
 *   platform against the scenario expansion: every model of the generated pipeline that the
 *   expansion has is equal to it, and the scene, the platform and every kinematics_ model are
 *   there; the trajectory form (every target on knots) with motion models binds no body to the
 *   scene while the models stay; explicit pulse times write the timeline's pulse_times_s and its
 *   ID list without a timing block.
 * - motion.dwells: four pulse-Doppler dwells (the first started 5 ms after config.epoch) of a
 *   moving linear platform with plain targets on a track, an oscillation and the scene frame:
 *   the later ones in place, and the same sequence with every dwell rebuilt (test probe) gives
 *   the same bytes; each dwell equals, byte for byte, its scenario (epoch, collection ID,
 *   transmission-ID offset) with every motion reference (the models' reference_epoch_gps_ns,
 *   the scene's epoch_gps_ns) at the first dwell's start, and dwell 1 against its scenario with
 *   the references at its own epoch does not agree (negative control). Three FMCW dwells
 *   (every one rebuilt) with a linear platform and plain targets against their scenarios the
 *   same way, with the same negative control. Prints each dwell's wall time.
 * - motion.updates: update_platform(knots) on a platform that moves by a linear model rebuilds
 *   ("a platform's motion model was replaced by its trajectory") and equals its scenario with
 *   that sampled platform; a later knot update runs in place; update_platform with no knots on
 *   a model platform rebuilds and makes it static at the origin (its scenario's platform); a
 *   target update of a plain scene rebuilds ("the target update has or replaces plain
 *   targets"), as does one back to trajectory targets only, after which a trajectory update runs
 *   in place; every dwell equals its scenario byte for byte. In the bistatic geometry
 *   update_platform(entity_id, knots) on a transmitter that moves by a linear model rebuilds
 *   with the same reason and runs.
 * - motion.explicit: examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml and
 * pd-array.yaml (explicit pulse_times_s, constant-velocity targets; their run identity set to the
 *   Simulator's) against the Simulator with the same pulse_times_s and plain targets, byte for
 *   byte; pd-scenario.yaml (generated times) against the Simulator given the generated times
 *   explicitly, byte for byte; pd.yaml with non-uniform times against the Simulator, byte for
 *   byte, with the dwell's length last + sample_delay_s + samples / sample_rate_hz; three dwells
 *   repeating the offsets from each dwell's start with IDs moved by 32 each, in place and
 *   rebuilt, each against pd.yaml at its epoch, collection ID and offset; next_dwell's
 *   duration and queried interval, and knot coverage at exactly that interval accepted and one
 *   nanosecond short refused; the generated times given explicitly in SAR's time domain and in
 *   bistatic pulse-Doppler against the generated dwell, byte for byte; and each refusal of the
 *   explicit-time rules with its code and path.
 * - motion.refusals: every refusal of the motion models and plain targets with its code and
 *   path (each invalid model value the models refuse, a sampled platform motion, an index out
 *   of range, a base cycle, motion with knots, a plain target's body out of range), the typed
 *   bounds (a linear model's velocity and position, a track's speed, a serpentine's weave, a
 *   plain target's velocity and position at their fields; an oscillation's speed bound,
 *   "motions[1]", and a body-borne target's composed velocity, "targets.plain[0]", at
 *   execute()), the knots of a sampled body that do not cover the dwell
 *   ("motions[0].trajectory.times"), each on a Simulator that keeps running; and a
 *   scenario-rule refusal at a typed path. A track platform in the frequency domain, where the
 *   scenario refuses a platform's kinematics, is not_supported ("platforms[0].motion").
 * - motion.initial: plain targets on every kind of motion model (the motion.bodies scene) in
 *   SimulatorConfig::targets: the first dwell runs the pipeline setup() prepared and equals, byte
 *   for byte, setup() without them followed by update_targets() and the scenario with the same
 *   targets; the configuration's pipeline equals the one the updates build and the scenario
 *   expansion (the scene, the platform and every kinematics_ model). Plain targets in the
 *   configuration select the plain form from the start: with a linear platform, dwell 1 after a
 *   target update is rebuilt ("the target update has or replaces plain targets") and equals the
 *   updates' path and its scenario, byte for byte.
 * - motion.initial_refusals: every refusal of targets and a beam in the configuration at
 *   setup(), at its path and code, each followed by a setup() and a dwell that run: a negative
 *   RCS and a body out of range (the update's checks), non-finite beam angles, knot targets whose
 *   knots do not cover the first dwell ("targets.times"), platform knots that do not cover it
 *   (taken without targets, as before, and refused by execute()), a target on the platform's
 *   phase center, and the motion bounds of a target on a fast oscillation and a fast roll
 *   ("motions[1]", "targets.plain[0]").
 * - motion.bounds: a plain target faster than single precision (1e39 m/s) refused at its
 *   velocity, then the bounds on knots. Knot inputs beyond the bounds are refused at
 *   their field when they are set: a target knot velocity above the speed of light, a target
 *   moving faster than light between knots (derived velocity), a target and a platform knot
 *   position above half the largest single-precision value, a platform knot velocity, a
 *   sampled model's knots; the Simulator keeps running.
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
#include <string>
#include <vector>

#include "example.hpp"
#include "initial.hpp"
#include "internal.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;
  using Quat = std::array<double, 4>;

  constexpr double kPrf = 10000.0;
  constexpr std::int64_t kPulses = 32;
  constexpr const char* kOutput = "output: {dir: /tmp/curf-simulator-motion}\n";

  std::string row3(const Vec3& value) {
    return "[" + real(value[0]) + ", " + real(value[1]) + ", " + real(value[2]) + "]";
  }
  std::string row4(const Quat& value) {
    return "[" + real(value[0]) + ", " + real(value[1]) + ", " + real(value[2]) + ", " +
           real(value[3]) + "]";
  }

  // Every motion reference of `example` moved from the dwell's epoch `epoch` to `origin`: each
  // model's reference_epoch_gps_ns equal to `epoch`, and the point scene's epoch_gps_ns (the
  // anchor of its plain targets).
  void pin_references(Example& example, std::int64_t epoch, std::int64_t origin) {
    ParamTree models = *example.pipeline.find("models");
    ParamTree pinned = ParamTree::object();
    for (const auto& [name, model] : models.entries()) {
      ParamTree copy = model;
      if (const ParamTree* params = model.find("params")) {
        ParamTree edited = *params;
        if (const ParamTree* reference = params->find("reference_epoch_gps_ns");
            reference && reference->integer() == epoch)
          edited.set("reference_epoch_gps_ns", origin);
        if (model.find("type")->string() == std::string_view("curf.simulation.scene.points"))
          edited.set("epoch_gps_ns", origin);
        copy.set("params", edited);
      }
      pinned.set(name, copy);
    }
    example.pipeline.set("models", pinned);
  }

  // The reduced pipeline of `example` with `model` replaced by the sampled platform `path`.
  void sample_platform(Example& example, const sim::PlatformTrajectory& path) {
    ParamTree models = *example.pipeline.find("models");
    models.set("platform", parse_tree(platform_yaml(path, 64)));
    example.pipeline.set("models", models);
  }

  // ------------------------------------------------------------------------------------------
  // The pulse-Doppler radar of these checks and its scenario text.

  sim::SimulatorConfig radar_config(std::span<const sim::Platform> platforms,
                                    std::span<const sim::MotionModel> motions) {
    sim::SimulatorConfig config;
    config.timing.prf_hz = kPrf;
    config.timing.pulses = kPulses;
    config.timing.samples = 256;
    config.timing.sample_rate_hz = 2.0e7;
    config.timing.sample_delay_s = 2.0e-6;
    config.waveform.carrier_hz = 9.5e9;
    config.waveform.peak_power_w = 1000.0;
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 1.0e7;
    config.antenna.transmit.power_gain = 1000.0;
    config.antenna.receive.power_gain = 1000.0;
    config.receiver.noise = sim::Noise{};
    config.platforms = platforms;
    config.motions = motions;
    config.scene.max_targets = 12;
    config.scene.max_knots = 8;
    config.epoch = Epoch{kEpoch};
    return config;
  }

  // The scenario of radar_config: `sections` (scene, platform, kinematics) between the header
  // and the radar, at `epoch` with collection ID `collection` and IDs 1 to 32 moved by `offset`.
  std::string radar_text(const std::string& sections,
                         std::int64_t epoch = kEpoch,
                         std::int64_t collection = 1,
                         std::int64_t offset = 0) {
    std::string text = "curf: {scenario: 1}\nmode: pd\nepoch_gps_ns: " + std::to_string(epoch) +
                       "\n" + sections + "radar:\n  collection_id: " + std::to_string(collection) +
                       "\n";
    if (offset != 0) {
      text += "  transmission_ids: [";
      for (std::int64_t i = 1; i <= kPulses; ++i)
        text += (i > 1 ? ", " : "") + std::to_string(i + offset);
      text += "]\n";
    }
    return text +
           "  carrier_hz: 9.5e9\n  peak_power_w: 1000.0\n  pulses: 32\n  prf_hz: 10000.0\n"
           "  samples: 256\n  sample_rate_hz: 2.0e7\n  sample_delay_s: 2.0e-6\n"
           "  waveform: {family: lfm, duration: 1.0e-6, bandwidth: 1.0e7}\n"
           "  tx_antenna: {power_gain: 1000.0}\n  rx_antenna: {power_gain: 1000.0}\n"
           "  receiver: {noise: {}}\n" +
           kOutput;
  }

  // A motion model as a scenario `kinematics` entry, written from its typed values.
  std::string motion_text(const sim::MotionModel& m) {
    std::string text;
    switch (m.kind) {
      case sim::MotionKind::linear:
        text = "{type: linear, position_m: " + row3(m.position_m) +
               ", velocity_m_s: " + row3(m.velocity_m_s) + ", attitude: " + row4(m.attitude);
        break;
      case sim::MotionKind::track: {
        static constexpr const char* kKinds[] = {"stationary",
                                                 "constant_velocity",
                                                 "constant_turn_rate",
                                                 "serpentine"};
        text = std::string("{type: track, kind: ") + kKinds[static_cast<int>(m.track)] +
               ", position_m: " + row3(m.position_m) + ", heading_rad: " + real(m.heading_rad);
        if (m.track != sim::TrackKind::stationary) text += ", speed_m_s: " + real(m.speed_m_s);
        if (m.track == sim::TrackKind::constant_turn_rate)
          text += ", turn_rate_rad_s: " + real(m.turn_rate_rad_s);
        if (m.track == sim::TrackKind::serpentine)
          text += ", lateral_amplitude_m: " + real(m.lateral_amplitude_m) +
                  ", wavelength_m: " + real(m.wavelength_m) + ", phase_rad: " + real(m.phase_rad);
        break;
      }
      case sim::MotionKind::oscillation: {
        text = "{type: oscillation, base: m" + std::to_string(m.base.value_or(0));
        const std::span<const sim::Sinusoid> lists[] =
            {m.surge, m.sway, m.heave, m.roll, m.pitch, m.yaw};
        static constexpr const char* kNames[] = {"surge", "sway", "heave", "roll", "pitch", "yaw"};
        for (std::size_t c = 0; c < 6; ++c) {
          if (lists[c].empty()) continue;
          text += std::string(", ") + kNames[c] + ": [";
          for (std::size_t k = 0; k < lists[c].size(); ++k)
            text += std::string(k ? ", " : "") + "{" + (c < 3 ? "amplitude_m" : "amplitude_rad") +
                    ": " + real(lists[c][k].amplitude) +
                    ", period_s: " + real(lists[c][k].period_s) +
                    ", phase_rad: " + real(lists[c][k].phase_rad) + "}";
          text += "]";
        }
        break;
      }
      case sim::MotionKind::sampled: {
        const sim::PlatformTrajectory& p = m.trajectory;
        text = "{type: sampled, epoch_gps_ns: " + std::to_string(p.times.reference.gps_ns) +
               ", times_s: " + reals_text(p.times.times_s) +
               ", positions_m: " + list3(p.position_m);
        if (!p.velocity_m_s.empty()) text += ", velocities_m_s: " + list3(p.velocity_m_s);
        if (!p.attitude.empty()) {
          text += ", attitudes: [";
          for (std::size_t k = 0; k < p.attitude.size(); ++k)
            text += (k ? ", " : "") + row4(p.attitude[k]);
          text += "]";
        }
        return text + "}";
      }
      case sim::MotionKind::seakeeping:  // tests/simulator/seakeeping.cpp writes its own
        throw std::runtime_error("motion_text: a seakeeping model is not written here");
    }
    if (m.reference) text += ", reference_epoch_gps_ns: " + std::to_string(m.reference->gps_ns);
    return text + "}";
  }

  // The `kinematics` section of `motions`, model i named m<i>, then `extra` entries.
  std::string kinematics_text(std::span<const sim::MotionModel> motions,
                              const std::string& extra = "") {
    std::string text = "kinematics:\n";
    for (std::size_t i = 0; i < motions.size(); ++i)
      text += "  m" + std::to_string(i) + ": " + motion_text(motions[i]) + "\n";
    return text + extra;
  }

  // One plain target as a scenario row.
  std::string plain_text(const sim::PlainTarget& t) {
    std::string text = "    - {id: " + std::to_string(t.id) +
                       ", position_m: " + row3(t.position_m) +
                       ", velocity_m_s: " + row3(t.velocity_m_s);
    if (t.body) text += ", kinematics: m" + std::to_string(*t.body);
    text += ", rcs_sqm: " + real(t.rcs_sqm) + ", fluctuation: swerling_" +
            std::to_string(static_cast<int>(t.fluctuation)) + ", coefficient: [" +
            real(t.coefficient[0]) + ", " + real(t.coefficient[1]) + "]";
    if (t.silhouette_area_m2)
      text += ", forward_scatter: {silhouette_area_m2: " + real(*t.silhouette_area_m2) + "}";
    return text + "}\n";
  }

  sim::PlainTarget plain(std::int64_t id,
                         const Vec3& position,
                         const Vec3& velocity,
                         std::optional<std::size_t> body,
                         double rcs = 10.0,
                         sim::Fluctuation fluctuation = sim::Fluctuation::swerling_0) {
    sim::PlainTarget target;
    target.id = id;
    target.rcs_sqm = rcs;
    target.fluctuation = fluctuation;
    target.position_m = position;
    target.velocity_m_s = velocity;
    target.body = body;
    return target;
  }

  Quat yaw(double angle) { return {std::cos(angle / 2), 0.0, 0.0, std::sin(angle / 2)}; }

  // Every kind of motion model as a body, a plain target on each and one in the scene frame.
  struct Bodies {
    std::vector<sim::Sinusoid> surge{{0.5, 6.0, 0.0}}, sway{{0.3, 7.0, 0.0}},
        heave{{1.0, 2.0, 0.1}}, roll{{0.05, 3.0, 0.0}}, pitch{{0.03, 4.0, 0.2}},
        turn{{0.02, 5.0, 0.0}}, bob{{0.5, 1.5, 0.0}};
    std::vector<double> times{-0.01, 0.0, 0.01, 0.02, 0.03};
    std::vector<Vec3> knots{{1399.0, -30.0, 2.0},
                            {1400.0, -30.0, 2.0},
                            {1401.0, -29.5, 2.0},
                            {1402.0, -28.0, 2.0},
                            {1403.0, -25.5, 2.0}};
    std::vector<Quat> attitudes{yaw(-0.02), yaw(0.0), yaw(0.02), yaw(0.04), yaw(0.06)};
    std::vector<sim::MotionModel> motions;
    std::vector<sim::PlainTarget> targets;

    Bodies() {
      sim::MotionModel linear;
      linear.position_m = {600.0, 0.0, 10.0};
      linear.velocity_m_s = {30.0, -5.0, 0.0};
      linear.attitude = yaw(0.1);
      sim::MotionModel stationary;
      stationary.kind = sim::MotionKind::track;
      stationary.position_m = {800.0, 50.0, 0.0};
      stationary.heading_rad = 0.3;
      sim::MotionModel straight = stationary;
      straight.track = sim::TrackKind::constant_velocity;
      straight.position_m = {900.0, -40.0, 0.0};
      straight.heading_rad = 1.0;
      straight.speed_m_s = 20.0;
      straight.reference = Epoch{kEpoch - 1000000000};
      sim::MotionModel turning = stationary;
      turning.track = sim::TrackKind::constant_turn_rate;
      turning.position_m = {1000.0, 0.0, 5.0};
      turning.heading_rad = 0.5;
      turning.speed_m_s = 15.0;
      turning.turn_rate_rad_s = 0.2;
      sim::MotionModel weaving = stationary;
      weaving.track = sim::TrackKind::serpentine;
      weaving.position_m = {1100.0, 10.0, 0.0};
      weaving.heading_rad = -0.2;
      weaving.speed_m_s = 12.0;
      weaving.lateral_amplitude_m = 3.0;
      weaving.wavelength_m = 50.0;
      weaving.phase_rad = 0.4;
      sim::MotionModel rolling;
      rolling.kind = sim::MotionKind::oscillation;
      rolling.base = 3;
      rolling.surge = surge;
      rolling.sway = sway;
      rolling.heave = heave;
      rolling.roll = roll;
      rolling.pitch = pitch;
      rolling.yaw = turn;
      sim::MotionModel bobbing;
      bobbing.kind = sim::MotionKind::oscillation;
      bobbing.base = 0;
      bobbing.heave = bob;
      sim::MotionModel sampled;
      sampled.kind = sim::MotionKind::sampled;
      sampled.trajectory.times = {Epoch{kEpoch}, times};
      sampled.trajectory.position_m = knots;
      sampled.trajectory.attitude = attitudes;
      motions = {linear, stationary, straight, turning, weaving, rolling, bobbing, sampled};
      for (std::size_t i = 0; i < motions.size(); ++i)
        targets.push_back(plain(static_cast<std::int64_t>(i) + 1, {0.0, 0.0, 0.0}, {0, 0, 0}, i));
      // The oscillation's target sits off its body's origin and moves in its frame.
      targets[5].position_m = {5.0, 2.0, 1.0};
      targets[5].velocity_m_s = {0.5, 0.0, 0.0};
      targets[5].fluctuation = sim::Fluctuation::swerling_1;
      targets.push_back(plain(9, {1300.0, 0.0, 0.0}, {-10.0, 0.0, 0.0}, std::nullopt, 20.0));
    }
    Bodies(const Bodies&) = delete;
    Bodies& operator=(const Bodies&) = delete;

    sim::TargetUpdate update() const {
      sim::TargetUpdate value;
      value.plain = targets;
      return value;
    }
    std::string scene_text() const {
      std::string text = "scene:\n  targets:\n";
      for (const sim::PlainTarget& t : targets) text += plain_text(t);
      return text + "  target_capacity: 12\n";
    }
  };

  // ------------------------------------------------------------------------------------------
  // motion.platform

  void spotlight() {
    const char* kScenario =
        "examples/simulation/scenarios/sar/spotlight/config/"
        "sar-td-scenario.yaml";
    const std::int64_t epoch = 1300000000000000000;
    const std::vector<std::int64_t> ids{7000000001,
                                        7000000012,
                                        7000000023,
                                        7000000034,
                                        7000000045,
                                        7000000056,
                                        7000000067,
                                        7000000078};
    sim::MotionModel line;
    line.velocity_m_s = {50.0, 0.0, 0.0};
    const std::vector<sim::MotionModel> motions{line};
    sim::Platform platform;
    platform.entity_id = 7;
    platform.motion = 0;
    const std::vector<sim::Platform> platforms{platform};
    sim::SimulatorConfig config;
    config.mode = sim::Mode::sar;
    config.timing.prf_hz = 3000.0;
    config.timing.pulses = 8;
    config.timing.samples = 256;
    config.timing.sample_rate_hz = 1.0e8;
    config.timing.sample_delay_s = 6.0e-6;
    config.timing.transmission_ids = ids;
    config.timing.first_window = 1000000;
    config.timing.collection_id = 282195190;
    config.waveform.carrier_hz = 10.0e9;
    config.waveform.peak_power_w = 1.0;
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 8.0e-7;
    config.waveform.bandwidth_hz = 2.0e7;
    config.platforms = platforms;
    config.motions = motions;
    config.scene.max_targets = 1;
    config.scene.rcs_seed = 1;
    config.advanced.rng = {0xc5d8c32abc74eca3ULL, 0xfbf577f43cf3541cULL};
    config.advanced.pulses_per_block = 2;
    config.epoch = Epoch{epoch};
    sim::PlainTarget target = plain(1, {0.0, 1000.0, 0.0}, {0.0, 0.0, 0.0}, std::nullopt, 1.0);
    const std::vector<sim::PlainTarget> targets{target};
    const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
      sim::TargetUpdate update;
      update.plain = targets;
      ok(simulator.update_targets(update), simulator, "update_targets");
    });
    signal_present(typed, "the spotlight dwell");
    agree_bytes(typed,
                run_example(example_from_scenario(kScenario)),
                "sar-td-scenario.yaml against a typed linear platform");
  }

  void moving_receiver() {
    const char* kFile = "examples/simulation/scenarios/pulse-doppler/bistatic/moving-receiver.yaml";
    Example example = example_from_scenario_text(kFile, read_file(repository_path(kFile)));
    sim::MotionModel site;
    site.position_m = {0.0, 0.0, 10.0};
    sim::MotionModel rover;
    rover.position_m = {2000.0, 500.0, 10.0};
    rover.velocity_m_s = {-20.0, 0.0, 0.0};
    const std::vector<sim::MotionModel> motions{site, rover};
    sim::Platform transmitter, receiver;
    transmitter.role = sim::PlatformRole::transmitter;
    transmitter.entity_id = 1;
    transmitter.motion = 0;
    receiver.role = sim::PlatformRole::receiver;
    receiver.entity_id = 2;
    receiver.motion = 1;
    const std::vector<sim::Platform> platforms{transmitter, receiver};
    sim::SimulatorConfig config;
    config.timing.prf_hz = kPrf;
    config.timing.pulses = 64;
    config.timing.samples = 1024;
    config.timing.sample_rate_hz = 2.0e7;
    config.waveform.carrier_hz = 1.0e10;
    config.waveform.peak_power_w = 1000.0;
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 1.0e7;
    config.antenna.transmit.power_gain = 1000.0;
    config.antenna.receive.power_gain = 1000.0;
    sim::Noise noise;
    noise.noise_factor = 2.0;
    config.receiver.noise = noise;
    config.platforms = platforms;
    config.motions = motions;
    config.scene.max_targets = 3;
    config.epoch = Epoch{kEpoch};
    const std::vector<sim::PlainTarget> targets{
        plain(1, {-578.2756, 1588.7992, 128.2298}, {3.638265, -3.824266, -0.322886}, {}, 10.0),
        plain(2, {1214.2268, -592.218, 45.3759}, {5.753239, -22.847334, 0.959088}, {}, 5.0),
        plain(3, {4436.8326, 3106.7036, 199.1439}, {-21.162092, -18.371395, -1.238635}, {}, 20.0)};
    const Dwell typed = run_simulator(config, [&](Simulator& simulator) {
      sim::TargetUpdate update;
      update.plain = targets;
      ok(simulator.update_targets(update), simulator, "update_targets");
    });
    signal_present(typed, "the moving-receiver dwell");
    agree_bytes(typed, run_example(example), "moving-receiver.yaml against typed linear platforms");
  }

  void platform_models() {
    // A yawed linear platform (the scenario's own platform keys), a constant-turn-rate track
    // and an oscillation over it (the scenario's platform.kinematics).
    const Bodies bodies;
    sim::MotionModel yawed;
    yawed.position_m = {0.0, 0.0, 30.0};
    yawed.velocity_m_s = {40.0, 10.0, 0.0};
    yawed.attitude = yaw(0.25);
    sim::MotionModel track;
    track.kind = sim::MotionKind::track;
    track.track = sim::TrackKind::constant_turn_rate;
    track.position_m = {-20.0, 5.0, 25.0};
    track.heading_rad = 0.4;
    track.speed_m_s = 60.0;
    track.turn_rate_rad_s = 0.3;
    const std::vector<sim::Sinusoid> heave{{0.8, 1.7, 0.2}}, roll{{0.1, 2.3, 0.0}},
        pitch{{0.05, 3.1, 0.5}};
    sim::MotionModel sway;
    sway.kind = sim::MotionKind::oscillation;
    sway.base = 1;
    sway.heave = heave;
    sway.roll = roll;
    sway.pitch = pitch;
    const std::vector<sim::MotionModel> motions{yawed, track, sway};
    const std::vector<sim::PlainTarget> targets{
        plain(1, {700.0, 40.0, 0.0}, {-5.0, 0.0, 0.0}, std::nullopt),
        plain(2, {1200.0, -100.0, 3.0}, {0.0, 8.0, 0.0}, std::nullopt, 30.0)};
    std::string scene = "scene:\n  targets:\n";
    for (const sim::PlainTarget& t : targets) scene += plain_text(t);
    scene += "  target_capacity: 12\n";
    for (std::size_t chosen = 0; chosen < motions.size(); ++chosen) {
      sim::Platform platform;
      platform.motion = chosen;
      const std::vector<sim::Platform> platforms{platform};
      const Dwell typed = run_simulator(radar_config(platforms, motions), [&](Simulator& s) {
        sim::TargetUpdate update;
        update.plain = targets;
        ok(s.update_targets(update), s, "update_targets");
      });
      const std::string platform_text =
          chosen == 0 ? "platform: {position_m: " + row3(yawed.position_m) +
                            ", velocity_m_s: " + row3(yawed.velocity_m_s) +
                            ", attitude: " + row4(yawed.attitude) + "}\n"
                      : "platform: {kinematics: m" + std::to_string(chosen) + "}\n";
      const std::string label = chosen == 0   ? "a yawed linear platform"
                                : chosen == 1 ? "a constant-turn-rate track platform"
                                              : "an oscillation platform over the track";
      signal_present(typed, label);
      agree_bytes(typed,
                  run_example(example_from_scenario_text(
                      label,
                      radar_text(scene + platform_text + kinematics_text(motions)))),
                  label + " against its scenario");
    }
  }

  void platform_check() {
    spotlight();
    moving_receiver();
    platform_models();
  }

  // ------------------------------------------------------------------------------------------
  // motion.bodies

  // Two trajectory targets: Base's first two knot rows.
  struct KnotTargets {
    Base base;
    std::vector<sim::TargetTrajectory> list;
    KnotTargets() : list{base.target_list[0], base.target_list[1]} {}
    KnotTargets(const KnotTargets&) = delete;
    KnotTargets& operator=(const KnotTargets&) = delete;
    // The two as sampled bodies k0 and k1 (after the motion models) with knot capacity 8.
    std::string bodies_text() const {
      std::string text;
      for (std::size_t j = 0; j < list.size(); ++j) {
        text += "  k" + std::to_string(j) +
                ": {type: sampled, epoch_gps_ns: " + std::to_string(kEpoch) +
                ", times_s: " + reals_text(base.times) +
                ", positions_m: " + list3(list[j].position_m);
        if (!list[j].velocity_m_s.empty())
          text += ", velocities_m_s: " + list3(list[j].velocity_m_s);
        text += ", knot_capacity: 8}\n";
      }
      return text;
    }
    std::string rows_text() const {
      std::string text;
      for (std::size_t j = 0; j < list.size(); ++j) {
        const sim::TargetTrajectory& t = list[j];
        text += "    - {id: " + std::to_string(t.id) +
                ", position_m: [0.0, 0.0, 0.0], kinematics: k" + std::to_string(j) +
                ", rcs_sqm: " + real(t.rcs_sqm) + ", fluctuation: swerling_" +
                std::to_string(static_cast<int>(t.fluctuation)) + ", coefficient: [" +
                real(t.coefficient[0]) + ", " + real(t.coefficient[1]) + "]}\n";
      }
      return text;
    }
  };

  void bodies_check() {
    const Bodies bodies;
    const Dwell typed = run_simulator(radar_config({}, bodies.motions), [&](Simulator& s) {
      ok(s.update_targets(bodies.update()), s, "update_targets");
    });
    signal_present(typed, "every model as a body");
    agree_bytes(typed,
                run_example(example_from_scenario_text(
                    "bodies",
                    radar_text(bodies.scene_text() + kinematics_text(bodies.motions)))),
                "plain targets on every kind of motion model against their scenario");

    // A mixed scene: the trajectory targets ride sampled bodies k0 and k1, listed first.
    const KnotTargets knots;
    const Dwell mixed = run_simulator(radar_config({}, bodies.motions), [&](Simulator& s) {
      sim::TargetUpdate update;
      update.times = {Epoch{kEpoch}, knots.base.times};
      update.targets = knots.list;
      update.plain = bodies.targets;
      ok(s.update_targets(update), s, "update_targets");
    });
    std::string scene = "scene:\n  targets:\n" + knots.rows_text();
    for (const sim::PlainTarget& t : bodies.targets) scene += plain_text(t);
    scene += "  target_capacity: 12\n";
    agree_bytes(mixed,
                run_example(example_from_scenario_text(
                    "mixed",
                    radar_text(scene + kinematics_text(bodies.motions, knots.bodies_text())))),
                "a mixed scene (trajectory and plain targets) against its scenario");

    // tests/simulator/scenario_pd.yaml: three targets on sampled bodies.
    const Base base;
    std::vector<sim::MotionModel> sampled(3);
    for (std::size_t j = 0; j < 3; ++j) {
      sampled[j].kind = sim::MotionKind::sampled;
      sampled[j].trajectory.times = {Epoch{kEpoch}, base.times};
      sampled[j].trajectory.position_m = base.target_list[j].position_m;
      sampled[j].trajectory.velocity_m_s = base.target_list[j].velocity_m_s;
    }
    std::vector<sim::PlainTarget> riders;
    for (std::size_t j = 0; j < 3; ++j) {
      sim::PlainTarget rider = plain(base.target_list[j].id,
                                     {0.0, 0.0, 0.0},
                                     {0.0, 0.0, 0.0},
                                     j,
                                     base.target_list[j].rcs_sqm,
                                     base.target_list[j].fluctuation);
      rider.coefficient = base.target_list[j].coefficient;
      riders.push_back(rider);
    }
    sim::SimulatorConfig config = base.config();
    config.platforms = {};
    config.motions = sampled;
    const Dwell typed_pd = run_simulator(config, [&](Simulator& s) {
      sim::TargetUpdate update;
      update.plain = riders;
      ok(s.update_targets(update), s, "update_targets");
    });
    agree_bytes(typed_pd,
                run_example(example_from_scenario("tests/simulator/scenario_pd.yaml")),
                "scenario_pd.yaml against typed sampled models");
  }

  // ------------------------------------------------------------------------------------------
  // motion.plain

  void plain_check() {
    const Example example = example_from_scenario(
        "examples/simulation/scenarios/pulse-doppler/receiver-hardware/ideal.yaml");
    sim::SimulatorConfig config;
    config.timing.prf_hz = 10000.0;
    config.timing.pulses = 64;
    config.timing.samples = 1024;
    config.timing.sample_rate_hz = 2.0e7;
    config.waveform.carrier_hz = 9.5e9;
    config.waveform.peak_power_w = 1000.0;
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 1.0e7;
    config.antenna.transmit.power_gain = 1000.0;
    config.antenna.receive.power_gain = 1000.0;
    config.receiver.noise = sim::Noise{.temperature_k = 290.0, .noise_factor = 2.0};
    config.epoch = Epoch{kEpoch};
    const std::vector<sim::PlainTarget> targets{
        plain(1, {300.0, 0.0, 0.0}, {15.0, 0.0, 0.0}, std::nullopt, 100.0),
        plain(2, {5000.0, 0.0, 0.0}, {-30.0, 0.0, 0.0}, std::nullopt, 1.0)};
    const Dwell typed = run_simulator(config, [&](Simulator& s) {
      sim::TargetUpdate update;
      update.plain = targets;
      ok(s.update_targets(update), s, "update_targets");
    });
    signal_present(typed, "ideal.yaml with plain targets");
    agree_bytes(typed, run_example(example), "ideal.yaml against plain targets");

    // One knot target in the trajectory form (alone) and on its sampled body in the plain form
    // (beside a plain target of zero RCS, which contributes nothing).
    const std::vector<double> knots{0.0, 0.004, 0.008};
    const std::vector<Vec3> path{{800.0, 10.0, 0.0}, {800.1, 10.2, 0.0}, {800.3, 10.3, 0.0}};
    sim::TargetTrajectory knot;
    knot.id = 9;
    knot.rcs_sqm = 50.0;
    knot.position_m = path;
    const std::vector<sim::TargetTrajectory> knot_targets{knot};
    const std::vector<sim::PlainTarget> silent{
        plain(10, {3000.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, std::nullopt, 0.0)};
    const Dwell trajectory_form = run_simulator(config, [&](Simulator& s) {
      ok(s.update_targets({{Epoch{kEpoch}, knots}, knot_targets}), s, "the knot target alone");
    });
    const Dwell plain_form = run_simulator(config, [&](Simulator& s) {
      sim::TargetUpdate update{{Epoch{kEpoch}, knots}, knot_targets};
      update.plain = silent;
      ok(s.update_targets(update), s, "the knot target beside a silent plain target");
    });
    signal_present(trajectory_form, "the knot target alone");
    const Comparison forms = compare(plain_form, trajectory_form);
    require_agreement(forms, "a knot target in the plain form against the trajectory form");
    require(forms.agreement == Agreement::bytes,
            "a knot target on its sampled body differs from the trajectory form in bytes");
  }

  // ------------------------------------------------------------------------------------------
  // motion.trees

  bool numeric(const ParamTree& value) {
    return value.kind() == ParamKind::integer || value.kind() == ParamKind::real;
  }
  double number(const ParamTree& value) {
    return value.kind() == ParamKind::integer ? static_cast<double>(value.integer()) : value.real();
  }

  // The first difference of two trees ("" when equal): maps by key set, numbers by value.
  std::string difference(const ParamTree& a, const ParamTree& b, const std::string& path) {
    if (numeric(a) && numeric(b))
      return number(a) == number(b)
                 ? ""
                 : path + " (" + real(number(a)) + " vs " + real(number(b)) + ")";
    if (a.kind() != b.kind()) return path + " (kinds differ)";
    switch (a.kind()) {
      case ParamKind::boolean:
        return a.boolean() == b.boolean() ? "" : path;
      case ParamKind::string:
        return a.string() == b.string() ? "" : path + " (strings differ)";
      case ParamKind::list:
        if (a.size() != b.size()) return path + " (lengths differ)";
        for (std::size_t i = 0; i < a.size(); ++i) {
          std::string d =
              difference(a.items()[i], b.items()[i], path + "[" + std::to_string(i) + "]");
          if (!d.empty()) return d;
        }
        return "";
      case ParamKind::object:
        if (a.size() != b.size()) return path + " (key sets differ)";
        for (const auto& [key, value] : a.entries()) {
          const ParamTree* other = b.find(key);
          if (!other) return path + "." + key + " (missing)";
          std::string d = difference(value, *other, path + "." + key);
          if (!d.empty()) return d;
        }
        return "";
      default:
        return "";
    }
  }

  ParamTree expanded(const std::string& text) {
    scenario::ScenarioText* out = nullptr;
    config::Error error{};
    require(is_ok(scenario::expand({text.data(), text.size()}, nullptr, 0, {1, 1, 1}, out, error)),
            std::string("expand: ") + error.path + ": " + error.message);
    const ParamString yaml = scenario::text(*out);
    const std::string copy(yaml.data, yaml.size);
    scenario::destroy_text(out);
    return parse_tree(copy);
  }

  // The library's pipeline of the first dwell of `config` with `targets`.
  ParamTree generated(const sim::SimulatorConfig& config, const sim::TargetUpdate& targets) {
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(config, data, error)),
            std::string("own_config: ") + error.path + ": " + error.message);
    require(is_ok(detail::own_targets(targets, data.motions.size(), data.targets, error)),
            std::string("own_targets: ") + error.path + ": " + error.message);
    detail::fit_capacity(data);
    const detail::DwellIdentity identity{config.epoch, 1, 0, config.epoch};
    detail::PipelineBuild build;
    require(is_ok(detail::build_pipeline(data, identity, build, error)),
            std::string("build_pipeline: ") + error.path + ": " + error.message);
    return build.pipeline;
  }

  // The models `names` of `typed` (the scene, the platform, the motion models) are in
  // `scenario` and equal to them, and every kinematics_ model of either is in `names`.
  void same_models(const ParamTree& typed,
                   const ParamTree& scenario,
                   const std::vector<std::string>& names,
                   const std::string& label) {
    const ParamTree& a = *typed.find("models");
    const ParamTree& b = *scenario.find("models");
    for (const std::string& name : names) {
      require(a.find(name) && b.find(name), label + ": model " + name + " is missing");
      const std::string d = difference(*a.find(name), *b.find(name), name);
      require(d.empty(), label + ": the generated model differs from the expansion at " + d);
    }
    for (const ParamTree* models : {&a, &b})
      for (const auto& [name, model] : models->entries())
        require(name.rfind("kinematics_", 0) != 0 ||
                    std::find(names.begin(), names.end(), name) != names.end(),
                label + ": an unexpected model " + name);
    std::printf("%s: %zu models equal to the scenario expansion\n", label.c_str(), names.size());
  }

  void trees() {
    const Bodies bodies;
    const ParamTree body_tree = generated(radar_config({}, bodies.motions), bodies.update());
    std::vector<std::string> names{"scene", "platform", "rcs"};
    for (std::size_t i = 0; i < bodies.motions.size(); ++i)
      names.push_back("kinematics_m" + std::to_string(i));
    same_models(body_tree,
                expanded(radar_text(bodies.scene_text() + kinematics_text(bodies.motions))),
                names,
                "the body scene");
    const ParamTree& scene = *body_tree.find("models")->find("scene");
    require(scene.find("models") && scene.find("models")->find("kinematics") &&
                scene.find("models")->find("kinematics")->size() == bodies.motions.size(),
            "the plain scene binds every model as a body");

    // A track platform (platform.kinematics) and a linear one (the platform keys).
    sim::MotionModel track;
    track.kind = sim::MotionKind::track;
    track.track = sim::TrackKind::serpentine;
    track.position_m = {1.0, 2.0, 3.0};
    track.speed_m_s = 7.0;
    track.lateral_amplitude_m = 2.0;
    track.wavelength_m = 30.0;
    sim::MotionModel line;
    line.position_m = {4.0, 5.0, 6.0};
    line.velocity_m_s = {1.0, 0.0, 0.0};
    line.attitude = yaw(0.3);
    const std::vector<sim::MotionModel> motions{track, line};
    const std::vector<sim::PlainTarget> one{plain(1, {900.0, 0.0, 0.0}, {0, 0, 0}, std::nullopt)};
    sim::TargetUpdate update;
    update.plain = one;
    const std::string scene_text =
        "scene:\n  targets:\n" + plain_text(one[0]) + "  target_capacity: 12\n";
    for (std::size_t chosen = 0; chosen < 2; ++chosen) {
      sim::Platform platform;
      platform.entity_id = 3;
      platform.motion = chosen;
      const std::vector<sim::Platform> platforms{platform};
      const std::string platform_text =
          chosen == 0 ? "platform: {entity_id: 3, kinematics: m0}\n"
                      : "platform: {entity_id: 3, position_m: " + row3(line.position_m) +
                            ", velocity_m_s: " + row3(line.velocity_m_s) +
                            ", attitude: " + row4(line.attitude) + "}\n";
      same_models(generated(radar_config(platforms, motions), update),
                  expanded(radar_text(scene_text + platform_text + kinematics_text(motions))),
                  {"scene", "platform", "kinematics_m0", "kinematics_m1"},
                  chosen == 0 ? "a track platform" : "a linear platform");
    }

    // The trajectory form: no body bound to the scene; of the bodies only the base of the
    // platform's oscillation stays (an unbound model is refused by the composer).
    const Base base;
    const std::vector<sim::Sinusoid> heave{{0.5, 2.0, 0.0}};
    sim::MotionModel rocking;
    rocking.kind = sim::MotionKind::oscillation;
    rocking.base = 0;
    rocking.heave = heave;
    const std::vector<sim::MotionModel> three{track, line, rocking};
    sim::Platform platform;
    platform.motion = 2;
    const std::vector<sim::Platform> platforms{platform};
    const ParamTree trajectory = generated(radar_config(platforms, three), base.targets());
    const ParamTree& trajectory_models = *trajectory.find("models");
    const ParamTree& trajectory_scene = *trajectory_models.find("scene");
    require(trajectory_scene.find("params")->find("trajectory") != nullptr &&
                trajectory_scene.find("models") == nullptr &&
                trajectory_models.find("kinematics_m0") != nullptr &&
                trajectory_models.find("kinematics_m1") == nullptr &&
                trajectory_models.find("kinematics_m2") == nullptr &&
                std::string_view(trajectory_models.find("platform")->find("type")->string()) ==
                    "curf.simulation.platform.oscillation" &&
                std::string_view(
                    trajectory_models.find("platform")->find("models")->find("base")->string()) ==
                    "kinematics_m0",
            "the trajectory form binds no body to the scene and keeps the platform's base only");
    // Without motion models the trajectory form is unchanged: no kinematics model at all.
    const ParamTree none = generated(radar_config({}, {}), base.targets());
    for (const auto& [name, model] : none.find("models")->entries())
      require(name.rfind("kinematics_", 0) != 0, "a configuration without models has " + name);

    // Explicit pulse times: the timeline's list, the ID list, no timing block.
    std::vector<double> times;
    for (std::int64_t i = 0; i < kPulses; ++i)
      times.push_back(static_cast<double>(i) * 1e-4 + (i % 3 == 0 ? 2e-6 : 0.0));
    sim::SimulatorConfig config = radar_config({}, {});
    config.timing.prf_hz = 0;
    config.timing.pulse_times_s = times;
    const ParamTree timed = generated(config, base.targets());
    const ParamTree& timeline = *timed.find("models")->find("timeline")->find("params");
    require(timeline.find("timing") == nullptr && timeline.find("pulse_times_s") &&
                timeline.find("pulse_times_s")->size() == static_cast<std::size_t>(kPulses) &&
                timeline.find("transmission_ids") &&
                timeline.find("transmission_ids")->items()[31].integer() == 32,
            "explicit times: the timeline's pulse_times_s and transmission_ids");
    for (std::size_t i = 0; i < times.size(); ++i)
      require(timeline.find("pulse_times_s")->items()[i].real() == times[i],
              "explicit times: a time differs");
    std::printf("trees: the two scene forms, the platform models and explicit times as built\n");
  }

  // ------------------------------------------------------------------------------------------
  // motion.dwells

  // The moving radar of motion.dwells: a linear platform, plain targets on a track, an
  // oscillation and in the scene frame.
  struct Moving {
    Bodies bodies;
    std::vector<sim::MotionModel> motions;
    std::vector<sim::PlainTarget> targets;
    std::vector<sim::Platform> platforms;
    Moving() {
      motions = bodies.motions;
      sim::MotionModel platform_line;
      platform_line.position_m = {0.0, 0.0, 20.0};
      platform_line.velocity_m_s = {100.0, 30.0, 0.0};
      motions.push_back(platform_line);
      targets = {bodies.targets[3], bodies.targets[5], bodies.targets[8]};
      sim::Platform platform;
      platform.motion = motions.size() - 1;
      platforms = {platform};
    }
    Moving(const Moving&) = delete;
    Moving& operator=(const Moving&) = delete;
    std::string sections() const {
      std::string scene = "scene:\n  targets:\n";
      for (const sim::PlainTarget& t : targets) scene += plain_text(t);
      scene += "  target_capacity: 12\n";
      const sim::MotionModel& line = motions.back();
      return scene + "platform: {position_m: " + row3(line.position_m) +
             ", velocity_m_s: " + row3(line.velocity_m_s) + "}\n" + kinematics_text(motions);
    }
  };

  std::vector<Dwell> pd_dwells(const Moving& radar, Epoch first, bool rebuild) {
    Simulator simulator;
    ok(simulator.setup(radar_config(radar.platforms, radar.motions)), simulator, "setup");
    sim::TargetUpdate update;
    update.plain = radar.targets;
    ok(simulator.update_targets(update), simulator, "update_targets");
    if (rebuild) {
      detail::Probe probe;
      probe.force_rebuild = true;
      require(detail::set_probe(simulator, probe), "set_probe");
    }
    std::vector<Dwell> dwells;
    for (std::int64_t k = 0; k < 4; ++k) {
      const std::string label = "pulse-Doppler dwell " + std::to_string(k);
      const auto start = std::chrono::steady_clock::now();
      ok(k == 0 ? simulator.execute(first) : simulator.execute(), simulator, label);
      const double took = seconds_since(start);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      const detail::Route expected =
          rebuild || k == 0 ? detail::Route::rebuilt : detail::Route::in_place;
      require(record.route == expected, label + ": route " + record.reason);
      std::printf("%s%s: %s in %.4f s\n",
                  label.c_str(),
                  rebuild ? " (rebuilt)" : "",
                  record.route == detail::Route::in_place ? "in place" : "rebuilt",
                  took);
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  void dwells_pd() {
    const Moving radar;
    const Epoch first{kEpoch + 5000000};
    const std::vector<Dwell> dwells = pd_dwells(radar, first, false);
    const std::vector<Dwell> rebuilt = pd_dwells(radar, first, true);
    for (std::size_t k = 0; k < dwells.size(); ++k) {
      const std::string label = "pulse-Doppler dwell " + std::to_string(k);
      require(dwells[k].start.gps_ns == first.gps_ns + static_cast<std::int64_t>(k) * 3200000,
              label + ": starts elsewhere");
      require(dwells[k].iq == rebuilt[k].iq, label + ": differs from the same dwell rebuilt");
      const std::int64_t epoch = dwells[k].start.gps_ns;
      const auto reference = [&](bool pinned) {
        Example example =
            example_from_scenario_text(label,
                                       radar_text(radar.sections(),
                                                  epoch,
                                                  1 + static_cast<std::int64_t>(k),
                                                  kPulses * static_cast<std::int64_t>(k)));
        if (pinned) pin_references(example, epoch, first.gps_ns);
        return run_example(example, kEpoch);
      };
      agree_bytes(dwells[k], reference(true), label + " against its scenario");
      if (k == 1)
        require(compare(dwells[k], reference(false)).agreement == Agreement::none,
                label +
                    ": its scenario with the references restarted agrees too (negative "
                    "control)");
    }
  }

  void dwells_fmcw() {
    const Moving radar;
    sim::SimulatorConfig config = radar_config(radar.platforms, radar.motions);
    config.mode = sim::Mode::fmcw;
    config.timing.prf_hz = 20000.0;
    config.timing.samples = 128;
    config.timing.sample_rate_hz = 1.0e7;
    config.timing.sample_delay_s = 1.0e-6;
    config.waveform.peak_power_w = 0.1;
    config.ramp.duration_s = 2.0e-5;
    config.ramp.slope_hz_per_s = 5.0e12;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    sim::TargetUpdate update;
    update.plain = radar.targets;
    ok(simulator.update_targets(update), simulator, "update_targets");
    std::int64_t first = 0;
    for (std::int64_t k = 0; k < 3; ++k) {
      const std::string label = "FMCW dwell " + std::to_string(k);
      const auto start = std::chrono::steady_clock::now();
      ok(simulator.execute(), simulator, label);
      const double took = seconds_since(start);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      require(record.route == detail::Route::rebuilt, label + ": not rebuilt");
      std::printf("%s: rebuilt in %.4f s\n", label.c_str(), took);
      const Dwell dwell = typed_dwell(simulator);
      if (k == 0) first = dwell.start.gps_ns;
      const std::int64_t epoch = dwell.start.gps_ns;
      const std::string text =
          "curf: {scenario: 1}\nmode: fmcw\nepoch_gps_ns: " + std::to_string(epoch) + "\n" +
          radar.sections() + "radar:\n  collection_id: " + std::to_string(1 + k) +
          "\n  first_window: " + std::to_string(1 + 32 * k) +
          "\n  carrier_hz: 9.5e9\n  peak_power_w: 0.1\n  pulses: 32\n  prf_hz: 20000.0\n"
          "  samples: 128\n  sample_rate_hz: 1.0e7\n  sample_delay_s: 1.0e-6\n"
          "  ramp: {duration_s: 2.0e-5, slope_hz_per_s: 5.0e12}\n"
          "  tx_antenna: {power_gain: 1000.0}\n  rx_antenna: {power_gain: 1000.0}\n"
          "  receiver: {noise: {}}\n" +
          kOutput;
      const auto reference = [&](bool pinned) {
        Example example = example_from_scenario_text(label, text);
        if (pinned) pin_references(example, epoch, first);
        return run_example(example, kEpoch);
      };
      agree_bytes(dwell, reference(true), label + " against its scenario");
      if (k > 0)
        require(compare(dwell, reference(false)).agreement == Agreement::none,
                label +
                    ": its scenario with the references restarted agrees too (negative "
                    "control)");
    }
  }

  void dwells_check() {
    dwells_pd();
    dwells_fmcw();
  }

  // ------------------------------------------------------------------------------------------
  // motion.updates

  // One knot per pulse time of dwell `k` (3.2 ms each) along `line`, from one PRI before the
  // dwell to its end, referenced to config.epoch.
  struct LineKnots {
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    LineKnots(const sim::MotionModel& line, std::int64_t k) {
      for (std::int64_t i = -1; i <= kPulses; ++i) {
        const double t = static_cast<double>(k * kPulses + i) * (1.0 / kPrf);
        times.push_back(t);
        position.push_back({line.position_m[0] + line.velocity_m_s[0] * t,
                            line.position_m[1] + line.velocity_m_s[1] * t,
                            line.position_m[2] + line.velocity_m_s[2] * t});
        velocity.push_back(line.velocity_m_s);
      }
    }
    sim::PlatformTrajectory trajectory() const {
      sim::PlatformTrajectory value;
      value.times = {Epoch{kEpoch}, times};
      value.position_m = position;
      value.velocity_m_s = velocity;
      return value;
    }
  };

  void updates_check() {
    const Moving radar;
    const Base base;
    Simulator simulator;
    // Room for the platform's knots, so the knots do not raise a capacity.
    sim::SimulatorConfig config = radar_config(radar.platforms, radar.motions);
    config.scene.max_knots = 64;
    ok(simulator.setup(config), simulator, "setup");
    sim::TargetUpdate targets;
    targets.plain = radar.targets;
    ok(simulator.update_targets(targets), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    const LineKnots knots1(radar.motions.back(), 1), knots2(radar.motions.back(), 2);
    struct Step {
      std::string what;
      std::function<void()> update;
      detail::Route route;
      std::string reason;
      std::function<void(Example&)> reference;
    };
    const auto knotted = [&](const LineKnots& knots) {
      return [&knots](Example& example) { sample_platform(example, knots.trajectory()); };
    };
    const std::vector<Step> steps{
        {"knots replace the linear model",
         [&] { ok(simulator.update_platform(knots1.trajectory()), simulator, "knots"); },
         detail::Route::rebuilt,
         "a platform's motion model was replaced by its trajectory",
         knotted(knots1)},
        {"new knots in place",
         [&] { ok(simulator.update_platform(knots2.trajectory()), simulator, "knots"); },
         detail::Route::in_place,
         "",
         knotted(knots2)}};
    for (std::size_t s = 0; s < steps.size(); ++s) {
      const std::int64_t k = static_cast<std::int64_t>(s) + 1;
      steps[s].update();
      ok(simulator.execute(), simulator, steps[s].what);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      require(record.route == steps[s].route && record.reason == steps[s].reason,
              steps[s].what + ": route " + record.reason);
      const Dwell dwell = typed_dwell(simulator);
      Example example = example_from_scenario_text(
          steps[s].what,
          radar_text(radar.sections(), dwell.start.gps_ns, 1 + k, kPulses * k));
      pin_references(example, dwell.start.gps_ns, kEpoch);
      steps[s].reference(example);
      agree_bytes(dwell, run_example(example, kEpoch), steps[s].what + " against its scenario");
    }

    // No knots on a model platform: static at the origin.
    {
      Simulator still;
      ok(still.setup(radar_config(radar.platforms, radar.motions)), still, "setup");
      ok(still.update_targets(targets), still, "update_targets");
      ok(still.execute(), still, "dwell 0");
      ok(still.update_platform(sim::PlatformTrajectory{}), still, "no knots");
      ok(still.execute(), still, "static dwell");
      detail::DwellRecord record;
      require(detail::dwell_record(still, record), "dwell_record");
      require(record.route == detail::Route::rebuilt &&
                  record.reason == "a platform's motion model was replaced by its trajectory",
              "no knots on a model platform: route " + record.reason);
      const Dwell dwell = typed_dwell(still);
      std::string sections = radar.sections();
      const std::size_t at = sections.find("platform: {");
      sections.replace(at, sections.find('\n', at) - at, "platform: {position_m: [0, 0, 0]}");
      Example example =
          example_from_scenario_text("static",
                                     radar_text(sections, dwell.start.gps_ns, 2, kPulses));
      pin_references(example, dwell.start.gps_ns, kEpoch);
      agree_bytes(dwell, run_example(example, kEpoch), "a model platform made static");
    }

    // Target updates of a plain scene rebuild; back to trajectory targets, then in place.
    {
      Simulator scene;
      ok(scene.setup(radar_config(radar.platforms, radar.motions)), scene, "setup");
      ok(scene.update_targets(targets), scene, "update_targets");
      ok(scene.execute(), scene, "dwell 0");
      std::vector<sim::PlainTarget> moved = radar.targets;
      moved[2].position_m = {1250.0, 20.0, 0.0};
      sim::TargetUpdate retarget;
      retarget.plain = moved;
      ok(scene.update_targets(retarget), scene, "new plain targets");
      ok(scene.execute(), scene, "dwell 1");
      detail::DwellRecord record;
      require(detail::dwell_record(scene, record), "dwell_record");
      require(record.route == detail::Route::rebuilt &&
                  record.reason == "the target update has or replaces plain targets",
              "a plain target update: route " + record.reason);
      const Dwell dwell = typed_dwell(scene);
      Moving copy;
      copy.targets = moved;
      Example example =
          example_from_scenario_text("new plain targets",
                                     radar_text(copy.sections(), dwell.start.gps_ns, 2, kPulses));
      pin_references(example, dwell.start.gps_ns, kEpoch);
      agree_bytes(dwell, run_example(example, kEpoch), "a plain target update");
      ok(scene.update_targets(base.targets()), scene, "trajectory targets");
      ok(scene.execute(), scene, "dwell 2");
      require(detail::dwell_record(scene, record) && record.route == detail::Route::rebuilt &&
                  record.reason == "the target update has or replaces plain targets",
              "back to the trajectory form: route " + record.reason);
      ok(scene.update_targets(base.targets()), scene, "trajectory targets again");
      ok(scene.execute(), scene, "dwell 3");
      require(detail::dwell_record(scene, record) && record.route == detail::Route::in_place,
              "a trajectory update after the form changed: route " + record.reason);
    }
    // Bistatic: update_platform(entity_id, knots) on the transmitter that moves by a linear
    // model replaces the model (a rebuild); the receiver's knots then update in place.
    {
      sim::MotionModel line;
      line.position_m = {0.0, -20.0, 0.0};
      line.velocity_m_s = {10.0, 0.0, 0.0};
      const std::vector<sim::MotionModel> models{line};
      const std::vector<double> receiver_times{0.0, 0.01};
      const std::vector<Vec3> receiver_at(2, Vec3{0.0, 50.0, 0.0});
      sim::Platform transmitter, receiver;
      transmitter.role = sim::PlatformRole::transmitter;
      transmitter.motion = 0;
      receiver.role = sim::PlatformRole::receiver;
      receiver.entity_id = 2;
      receiver.trajectory = {{Epoch{kEpoch}, receiver_times}, receiver_at, {}, {}};
      const std::vector<sim::Platform> pair{transmitter, receiver};
      Simulator bistatic;
      ok(bistatic.setup(radar_config(pair, models)), bistatic, "bistatic setup on a model");
      ok(bistatic.update_targets(base.targets()), bistatic, "update_targets");
      ok(bistatic.execute(), bistatic, "bistatic dwell 0");
      sim::NextDwell next;
      ok(bistatic.next_dwell(next), bistatic, "next_dwell");
      const double t0 = static_cast<double>(next.start.gps_ns - kEpoch) * 1e-9;
      const std::vector<double> times{0.0, 0.01};
      const std::vector<Vec3> along{{10.0 * t0, -20.0, 0.0}, {10.0 * (t0 + 0.01), -20.0, 0.0}};
      ok(bistatic.update_platform(1, {{next.start, times}, along, {}, {}}),
         bistatic,
         "update_platform(1) on the model platform");
      ok(bistatic.execute(), bistatic, "bistatic dwell 1");
      detail::DwellRecord record;
      require(detail::dwell_record(bistatic, record) && record.route == detail::Route::rebuilt &&
                  record.reason == "a platform's motion model was replaced by its trajectory",
              "bistatic knots replacing a model: route " + record.reason);
      signal_present(typed_dwell(bistatic), "the bistatic dwell after the model was replaced");
      ok(bistatic.next_dwell(next), bistatic, "next_dwell");
      const std::vector<Vec3> moved(2, Vec3{0.0, 60.0, 0.0});
      ok(bistatic.update_platform(2, {{next.start, times}, moved, {}, {}}),
         bistatic,
         "update_platform(2)");
      ok(bistatic.update_platform(1, {{next.start, times}, along, {}, {}}),
         bistatic,
         "update_platform(1) with knots for the next dwell");
      ok(bistatic.execute(), bistatic, "bistatic dwell 2");
    }
    std::printf("updates: knots replace a model, no knots make it static, plain updates rebuild\n");
  }

  // ------------------------------------------------------------------------------------------
  // motion.explicit

  constexpr const char* kPdFile =
      "examples/simulation/scenarios/pulse-doppler/point-target/config/pd.yaml";
  constexpr const char* kPdArrayFile =
      "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-array.yaml";

  // A pipeline example with the Simulator's run identity: execution.run_id and each block's
  // scenario_id and scene_version 1 (the run context of run_example), and with `edit` applied
  // to the timeline `timeline`.
  Example pipeline_example(const char* file,
                           const std::function<void(ParamTree&)>& edit_timeline = {},
                           const std::function<void(ParamTree&)>& edit_blocks = {}) {
    Example example = example_from_pipeline(file);
    ParamTree execution = *example.pipeline.find("execution");
    execution.set("run_id", std::int64_t{1});
    ParamTree blocks = ParamTree::list();
    for (const ParamTree& block : execution.find("blocks")->items()) {
      ParamTree copy = block;
      copy.set("scenario_id", std::int64_t{1});
      copy.set("scene_version", std::int64_t{1});
      if (edit_blocks) edit_blocks(copy);
      blocks.push(copy);
    }
    execution.set("blocks", blocks);
    example.pipeline.set("execution", execution);
    if (edit_timeline) {
      ParamTree models = *example.pipeline.find("models");
      ParamTree timeline = *models.find("pd_timing");
      ParamTree params = *timeline.find("params");
      edit_timeline(params);
      timeline.set("params", params);
      models.set("pd_timing", timeline);
      example.pipeline.set("models", models);
    }
    return example;
  }

  std::vector<double> listed_times(const char* file) {
    const ParamTree tree = parse_tree(read_file(repository_path(file)));
    std::vector<double> times;
    for (const ParamTree& value :
         tree.find("models")->find("pd_timing")->find("params")->find("pulse_times_s")->items())
      times.push_back(number(value));
    return times;
  }

  // The radar of pd.yaml (and pd-array.yaml with `array`) with explicit `times`.
  struct Explicit {
    std::vector<double> times;
    std::vector<sim::PlainTarget> targets;
    std::vector<Vec3> offsets{{0, 0.0, 0},
                              {0, 0.0019467042727272727, 0},
                              {0, 0.0038934085454545454, 0},
                              {0, 0.005840112818181818, 0}};
    bool array = false;
    Explicit(std::vector<double> pulse_times, bool with_array)
        : times(std::move(pulse_times)), array(with_array) {
      if (array) {
        sim::PlainTarget target = plain(7,
                                        {104.17568865200548, 60.14586188624999, 0.0},
                                        {51.96152422706632, 29.999999999999996, 0.0},
                                        {},
                                        10);
        target.coefficient = {0, 1};
        targets = {target};
        return;
      }
      const sim::Fluctuation kinds[] = {sim::Fluctuation::swerling_0,
                                        sim::Fluctuation::swerling_1,
                                        sim::Fluctuation::swerling_2,
                                        sim::Fluctuation::swerling_3,
                                        sim::Fluctuation::swerling_4};
      for (int i = 0; i < 5; ++i)
        targets.push_back(plain(100 + i,
                                {30.0 + 25.0 * i, 0.0, 0.0},
                                {-12.0 + 6.0 * i, 0.0, 0.0},
                                std::nullopt,
                                1.0,
                                kinds[i]));
    }
    Explicit(const Explicit&) = delete;
    Explicit& operator=(const Explicit&) = delete;
    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.timing.pulses = static_cast<std::int64_t>(times.size());
      value.timing.pulse_times_s = times;
      value.timing.samples = 128;
      value.timing.sample_rate_hz = 1.0e8;
      value.waveform.carrier_hz = 77.0e9;
      value.waveform.peak_power_w = 1.0;
      value.waveform.family = sim::WaveformFamily::barker13;
      value.waveform.chip_duration_s = 1.0e-8;
      value.antenna.transmit.power_gain = 1000.0;
      value.antenna.receive.power_gain = 1000.0;
      if (array) value.antenna.array = sim::ReceiveArray{offsets, std::nullopt, {}};
      value.receiver.noise = sim::Noise{.mode = sim::NoiseMode::off};
      value.advanced.synthesis.motion = sim::PulseMotion::intra_pulse_velocity;
      value.advanced.pulses_per_block = static_cast<std::int64_t>(times.size());
      value.scene.max_targets = 7;
      value.epoch = Epoch{kEpoch};
      return value;
    }
    sim::TargetUpdate update() const {
      sim::TargetUpdate value;
      value.plain = targets;
      return value;
    }
  };

  void explicit_check() {
    // pd.yaml and pd-array.yaml: their listed times.
    for (const bool array : {false, true}) {
      const char* file = array ? kPdArrayFile : kPdFile;
      const Explicit radar(listed_times(file), array);
      const Dwell typed = run_simulator(radar.config(), [&](Simulator& s) {
        ok(s.update_targets(radar.update()), s, "update_targets");
      });
      signal_present(typed, file);
      agree_bytes(typed, run_example(pipeline_example(file)), std::string(file) + " (explicit)");
    }

    // pd-scenario.yaml: its generated times, given explicitly.
    {
      std::vector<double> generated;
      for (std::int64_t i = 0; i < 32; ++i)
        generated.push_back(0.0 + static_cast<double>(i) * (1 / 20000.0));
      require(generated == listed_times(kPdFile), "pd.yaml does not list i x (1 / 20000)");
      const Explicit radar(generated, false);
      const Dwell typed = run_simulator(radar.config(), [&](Simulator& s) {
        ok(s.update_targets(radar.update()), s, "update_targets");
      });
      agree_bytes(
          typed,
          run_example(example_from_scenario(
              "examples/simulation/scenarios/pulse-doppler/point-target/config/pd-scenario.yaml")),
          "pd-scenario.yaml (generated) against explicit times");
    }

    // SAR in the time domain and bistatic pulse-Doppler: the generated times given explicitly
    // give the generated dwell, byte for byte.
    {
      std::vector<double> generated;
      for (std::int64_t i = 0; i < 32; ++i)
        generated.push_back(0.0 + static_cast<double>(i) * (1 / 20000.0));
      const Explicit radar(generated, false);
      const std::vector<double> knot_times{0.0, 0.01};
      const std::vector<Vec3> receiver_at(2, Vec3{0.0, 50.0, 0.0});
      sim::Platform transmitter, receiver;
      transmitter.role = sim::PlatformRole::transmitter;
      receiver.role = sim::PlatformRole::receiver;
      receiver.entity_id = 2;
      receiver.trajectory = {{Epoch{kEpoch}, knot_times}, receiver_at, {}, {}};
      const std::vector<sim::Platform> bistatic{transmitter, receiver};
      for (const bool sar : {true, false}) {
        sim::SimulatorConfig listed = radar.config();
        if (sar)
          listed.mode = sim::Mode::sar;
        else
          listed.platforms = bistatic;
        sim::SimulatorConfig rule = listed;
        rule.timing.pulse_times_s = {};
        rule.timing.prf_hz = 20000.0;
        const auto run = [&](const sim::SimulatorConfig& config) {
          return run_simulator(config, [&](Simulator& s) {
            ok(s.update_targets(radar.update()), s, "update_targets");
          });
        };
        const Dwell explicit_dwell = run(listed);
        signal_present(explicit_dwell, sar ? "SAR, explicit times" : "bistatic, explicit times");
        same(explicit_dwell,
             run(rule),
             sar ? "SAR in the time domain: explicit against generated times"
                 : "bistatic: explicit against generated times");
      }
      std::printf("explicit times in SAR (time domain) and bistatic equal the generated times\n");
    }

    // Uniform times: the dwell lasts last + (t1 - t0), as the timeline's explicit times end.
    {
      const std::vector<double> listed = listed_times(kPdFile);
      const Explicit radar(listed, false);
      Simulator simulator;
      ok(simulator.setup(radar.config()), simulator, "setup");
      sim::NextDwell next;
      ok(simulator.next_dwell(next), simulator, "next_dwell");
      const double end = listed.back() + (listed[1] - listed[0]);
      require(next.duration_s == static_cast<double>(std::llround(end * 1e9)) * 1e-9 &&
                  next.first_query_s == 0.0 && next.last_query_s == listed.back(),
              "uniform times: next_dwell's duration or interval");
    }

    // Non-uniform times: pd.yaml with the same times edited.
    std::vector<double> uneven = listed_times(kPdFile);
    for (std::size_t i = 1; i < uneven.size(); i += 3) uneven[i] += 7.0e-6;
    const Explicit radar(uneven, false);
    const ParamTree uneven_times = [&] {
      ParamTree list = ParamTree::list();
      for (const double t : uneven) list.push(t);
      return list;
    }();
    {
      Simulator simulator;
      ok(simulator.setup(radar.config()), simulator, "setup");
      sim::NextDwell next;
      ok(simulator.next_dwell(next), simulator, "next_dwell");
      const double end = uneven.back() + 0.0 + static_cast<double>(128) * (1 / 1.0e8);
      require(next.duration_s == static_cast<double>(std::llround(end * 1e9)) * 1e-9 &&
                  next.first_query_s == 0.0 && next.last_query_s == uneven.back(),
              "non-uniform times: next_dwell's duration or interval");
      ok(simulator.update_targets(radar.update()), simulator, "update_targets");
      ok(simulator.execute(), simulator, "execute");
      agree_bytes(typed_dwell(simulator),
                  run_example(pipeline_example(
                      kPdFile,
                      [&](ParamTree& p) { p.set("pulse_times_s", uneven_times); })),
                  "pd.yaml with non-uniform times");
      std::printf("non-uniform times: the dwell lasts %.9f s (last + samples / rate)\n",
                  next.duration_s);
    }

    // Three dwells, in place and rebuilt: the same offsets from each start, IDs + 32.
    for (const bool rebuild : {false, true}) {
      Simulator simulator;
      ok(simulator.setup(radar.config()), simulator, "setup");
      ok(simulator.update_targets(radar.update()), simulator, "update_targets");
      if (rebuild) {
        detail::Probe probe;
        probe.force_rebuild = true;
        require(detail::set_probe(simulator, probe), "set_probe");
      }
      std::int64_t expected_start = kEpoch;
      for (std::int64_t k = 0; k < 3; ++k) {
        const std::string label =
            "explicit dwell " + std::to_string(k) + (rebuild ? " (rebuilt)" : "");
        sim::NextDwell next;
        ok(simulator.next_dwell(next), simulator, label);
        require(next.start.gps_ns == expected_start, label + ": next_dwell's start");
        ok(simulator.execute(), simulator, label);
        detail::DwellRecord record;
        require(detail::dwell_record(simulator, record), "dwell_record");
        // The first dwell takes the pending targets, which the prepared pipeline lacks.
        const detail::Route route =
            rebuild || k == 0 ? detail::Route::rebuilt : detail::Route::in_place;
        require(record.route == route, label + ": route " + record.reason);
        require(record.window_ids.front() == 1 + 32 * k && record.window_ids.back() == 32 + 32 * k,
                label + ": transmission IDs");
        const Dwell dwell = typed_dwell(simulator);
        for (std::size_t i = 0; i < uneven.size(); ++i)
          require(dwell.pulse_times_s[i] == uneven[i], label + ": another pulse time");
        const std::int64_t start = dwell.start.gps_ns;
        const Example example = pipeline_example(
            kPdFile,
            [&](ParamTree& p) {
              p.set("pulse_times_s", uneven_times);
              p.set("epoch_gps_ns", start);
              p.set("collection_id", 1 + k);
              p.set("transmission_id_offset", 32 * k);
            },
            [&](ParamTree& block) { block.set("epoch_gps_ns", start); });
        agree_bytes(dwell, run_example(example, kEpoch), label + " against pd.yaml at its epoch");
        expected_start = start + std::llround(next.duration_s * 1e9);
      }
    }

    // Coverage of trajectory targets: knots at exactly [0, last] are enough, 1 ns short is not.
    {
      const std::vector<double> knot_times{0.0, uneven.back()};
      const std::vector<Vec3> at{{60.0, 0.0, 0.0}, {60.0, 0.0, 0.0}};
      sim::TargetTrajectory still;
      still.id = 1;
      still.position_m = at;
      const std::vector<sim::TargetTrajectory> list{still};
      Simulator simulator;
      ok(simulator.setup(radar.config()), simulator, "setup");
      ok(simulator.update_targets({{Epoch{kEpoch}, knot_times}, list}), simulator, "knots");
      ok(simulator.execute(), simulator, "knots at exactly the queried interval");
      sim::NextDwell next;
      ok(simulator.next_dwell(next), simulator, "next_dwell");
      const std::vector<double> short_times{0.0, uneven.back() - 1e-9};
      ok(simulator.update_targets({{next.start, short_times}, list}), simulator, "short knots");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "targets.times",
             "knots 1 ns short");
    }

    // The explicit-time rules.
    struct Refusal {
      std::string what;
      std::function<void(sim::SimulatorConfig&, std::vector<double>&)> change;
      StatusCode code;
      std::string path;
    };
    const std::vector<Refusal> refusals{
        {"a PRF",
         [](sim::SimulatorConfig& c, std::vector<double>&) { c.timing.prf_hz = 1e4; },
         StatusCode::invalid_argument,
         "timing.prf_hz"},
        {"a staggered pattern",
         [](sim::SimulatorConfig& c, std::vector<double>&) {
           static const std::vector<double> pattern{1e-4};
           c.timing.pri_pattern_s = pattern;
         },
         StatusCode::invalid_argument,
         "timing.pri_pattern_s"},
        {"another count",
         [](sim::SimulatorConfig& c, std::vector<double>&) { c.timing.pulses = 31; },
         StatusCode::invalid_argument,
         "timing.pulses"},
        {"a time that is not finite",
         [](sim::SimulatorConfig&, std::vector<double>& t) { t[3] = NAN; },
         StatusCode::invalid_argument,
         "timing.pulse_times_s[3]"},
        {"a first time before 0",
         [](sim::SimulatorConfig&, std::vector<double>& t) { t[0] = -1e-6; },
         StatusCode::invalid_argument,
         "timing.pulse_times_s[0]"},
        {"times that do not increase",
         [](sim::SimulatorConfig&, std::vector<double>& t) { t[5] = t[4]; },
         StatusCode::invalid_argument,
         "timing.pulse_times_s[5]"},
        {"an end at the last pulse",
         [](sim::SimulatorConfig& c, std::vector<double>&) {
           c.timing.sample_delay_s = -128.0 * (1 / 1.0e8);
         },
         StatusCode::invalid_argument,
         "timing.pulse_times_s"},
        {"history pulses",
         [](sim::SimulatorConfig& c, std::vector<double>&) { c.timing.history_pulses = 1; },
         StatusCode::not_supported,
         "timing.history_pulses"},
        {"jitter",
         [](sim::SimulatorConfig& c, std::vector<double>&) { c.timing.jitter_bound_s = 1e-7; },
         StatusCode::not_supported,
         "timing.jitter_bound_s"},
        {"fewer transmission IDs",
         [](sim::SimulatorConfig& c, std::vector<double>&) {
           static const std::vector<std::int64_t> ids{1, 2, 3};
           c.timing.transmission_ids = ids;
         },
         StatusCode::invalid_argument,
         "timing.transmission_ids"},
        {"Mode::fmcw",
         [](sim::SimulatorConfig& c, std::vector<double>&) {
           c.mode = sim::Mode::fmcw;
           c.timing.prf_hz = 2e4;
           c.ramp.duration_s = 2e-5;
           c.ramp.slope_hz_per_s = 5e12;
         },
         StatusCode::not_supported,
         "timing.pulse_times_s"}};
    Simulator simulator;
    ok(simulator.setup(radar.config()), simulator, "setup");
    for (const Refusal& refusal : refusals) {
      std::vector<double> times = uneven;
      sim::SimulatorConfig config = radar.config();
      config.timing.pulse_times_s = times;
      refusal.change(config, times);
      config.timing.pulse_times_s = times;
      expect(simulator.setup(config), refusal.code, simulator, refusal.path, refusal.what);
      if (config.mode == sim::Mode::pulse_doppler)
        expect(simulator.update_timing(config.timing),
               refusal.code,
               simulator,
               refusal.path,
               refusal.what + " (update_timing)");
    }
    ok(simulator.update_targets(radar.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "a dwell after the refusals");
    std::printf("explicit: %zu refusals with their code and path\n", refusals.size());
  }

  // ------------------------------------------------------------------------------------------
  // motion.refusals

  void refusals_check() {
    const Bodies bodies;
    struct Case {
      std::string what;
      std::function<void(std::vector<sim::MotionModel>&, std::vector<sim::Platform>&)> change;
      StatusCode code;
      std::string path;
    };
    static const std::vector<sim::Sinusoid> many(65, sim::Sinusoid{0.1, 1.0, 0.0});
    static const std::vector<sim::Sinusoid> zero_period{{0.1, 0.0, 0.0}};
    static const std::vector<sim::Sinusoid> bad_amplitude{{NAN, 1.0, 0.0}};
    static const std::vector<sim::Sinusoid> bad_phase{{0.1, 1.0, INFINITY}};
    static const std::vector<double> knot{0.0};
    static const std::vector<double> repeated{0.0, 0.0};
    static const std::vector<Vec3> two{{1.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
    using M = std::vector<sim::MotionModel>;
    using P = std::vector<sim::Platform>;
    const auto platform_on = [](std::size_t index) {
      return [index](M&, P& p) {
        sim::Platform value;
        value.motion = index;
        p = {value};
      };
    };
    const std::vector<Case> cases{{"a linear position that is not finite",
                                   [](M& m, P&) { m[0].position_m[1] = NAN; },
                                   StatusCode::invalid_argument,
                                   "motions[0].position_m"},
                                  {"a linear velocity that is not finite",
                                   [](M& m, P&) { m[0].velocity_m_s[0] = INFINITY; },
                                   StatusCode::invalid_argument,
                                   "motions[0].velocity_m_s"},
                                  {"an attitude off unit norm",
                                   [](M& m, P&) { m[0].attitude = {1.1, 0, 0, 0}; },
                                   StatusCode::invalid_argument,
                                   "motions[0].attitude"},
                                  {"a negative reference",
                                   [](M& m, P&) { m[0].reference = Epoch{-1}; },
                                   StatusCode::invalid_argument,
                                   "motions[0].reference"},
                                  {"a kind that is not an enumerator",
                                   [](M& m, P&) { m[0].kind = static_cast<sim::MotionKind>(9); },
                                   StatusCode::invalid_argument,
                                   "motions[0].kind"},
                                  {"a track kind that is not an enumerator",
                                   [](M& m, P&) { m[1].track = static_cast<sim::TrackKind>(9); },
                                   StatusCode::invalid_argument,
                                   "motions[1].track"},
                                  {"a heading that is not finite",
                                   [](M& m, P&) { m[1].heading_rad = NAN; },
                                   StatusCode::invalid_argument,
                                   "motions[1].heading_rad"},
                                  {"a negative speed",
                                   [](M& m, P&) { m[2].speed_m_s = -1.0; },
                                   StatusCode::invalid_argument,
                                   "motions[2].speed_m_s"},
                                  {"a turn rate that is not finite",
                                   [](M& m, P&) { m[3].turn_rate_rad_s = NAN; },
                                   StatusCode::invalid_argument,
                                   "motions[3].turn_rate_rad_s"},
                                  {"a serpentine speed of 0",
                                   [](M& m, P&) { m[4].speed_m_s = 0.0; },
                                   StatusCode::invalid_argument,
                                   "motions[4].speed_m_s"},
                                  {"a wavelength of 0",
                                   [](M& m, P&) { m[4].wavelength_m = 0.0; },
                                   StatusCode::invalid_argument,
                                   "motions[4].wavelength_m"},
                                  {"a lateral amplitude that is not finite",
                                   [](M& m, P&) { m[4].lateral_amplitude_m = INFINITY; },
                                   StatusCode::invalid_argument,
                                   "motions[4].lateral_amplitude_m"},
                                  {"a serpentine phase that is not finite",
                                   [](M& m, P&) { m[4].phase_rad = NAN; },
                                   StatusCode::invalid_argument,
                                   "motions[4].phase_rad"},
                                  {"an oscillation on itself",
                                   [](M& m, P&) { m[5].base = 5; },
                                   StatusCode::invalid_argument,
                                   "motions[5].base"},
                                  {"a base out of range",
                                   [](M& m, P&) { m[5].base = 99; },
                                   StatusCode::invalid_argument,
                                   "motions[5].base"},
                                  {"an oscillation without a base",
                                   [](M& m, P&) { m[5].base.reset(); },
                                   StatusCode::invalid_argument,
                                   "motions[5].base"},
                                  {"a base on a linear model",
                                   [](M& m, P&) { m[0].base = 1; },
                                   StatusCode::invalid_argument,
                                   "motions[0].base"},
                                  {"a base on a track model",
                                   [](M& m, P&) { m[2].base = 0; },
                                   StatusCode::invalid_argument,
                                   "motions[2].base"},
                                  {"a base on a sampled model",
                                   [](M& m, P&) { m[7].base = 0; },
                                   StatusCode::invalid_argument,
                                   "motions[7].base"},
                                  {"a base cycle",
                                   [](M& m, P&) {
                                     m[0] = m[6];
                                     m[0].base = 6;
                                   },
                                   StatusCode::invalid_argument,
                                   "motions[0].base"},
                                  {"65 terms",
                                   [](M& m, P&) { m[5].heave = many; },
                                   StatusCode::invalid_argument,
                                   "motions[5].heave"},
                                  {"a period of 0",
                                   [](M& m, P&) { m[5].roll = zero_period; },
                                   StatusCode::invalid_argument,
                                   "motions[5].roll[0].period_s"},
                                  {"an amplitude that is not finite",
                                   [](M& m, P&) { m[5].surge = bad_amplitude; },
                                   StatusCode::invalid_argument,
                                   "motions[5].surge[0].amplitude"},
                                  {"a term phase that is not finite",
                                   [](M& m, P&) { m[5].yaw = bad_phase; },
                                   StatusCode::invalid_argument,
                                   "motions[5].yaw[0].phase_rad"},
                                  {"a sampled model without knots",
                                   [](M& m, P&) { m[7].trajectory = {}; },
                                   StatusCode::invalid_argument,
                                   "motions[7].trajectory.times.times_s"},
                                  {"sampled knots that do not increase",
                                   [](M& m, P&) {
                                     m[7].trajectory.times.times_s = repeated;
                                     m[7].trajectory.position_m = two;
                                     m[7].trajectory.attitude = {};
                                   },
                                   StatusCode::invalid_argument,
                                   "motions[7].trajectory.times.times_s[1]"},
                                  {"a sampled platform motion",
                                   platform_on(7),
                                   StatusCode::invalid_argument,
                                   "platforms[0].motion"},
                                  {"a platform motion out of range",
                                   platform_on(8),
                                   StatusCode::invalid_argument,
                                   "platforms[0].motion"},
                                  {"a platform motion with knots",
                                   [](M&, P& p) {
                                     sim::Platform value;
                                     value.motion = 0;
                                     value.trajectory.times = {Epoch{kEpoch}, knot};
                                     value.trajectory.position_m =
                                         std::span<const Vec3>(two).first(1);
                                     p = {value};
                                   },
                                   StatusCode::invalid_argument,
                                   "platforms[0].motion"},
                                  {"the frequency domain with a track platform",
                                   [](M&, P& p) {
                                     sim::Platform value;
                                     value.motion = 1;
                                     p = {value};
                                   },
                                   StatusCode::not_supported,
                                   "platforms[0].motion"}};
    Simulator simulator;
    ok(simulator.setup(radar_config({}, bodies.motions)), simulator, "setup");
    ok(simulator.update_targets(bodies.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    for (const Case& c : cases) {
      M motions = bodies.motions;
      P platforms;
      c.change(motions, platforms);
      sim::SimulatorConfig config = radar_config(platforms, motions);
      if (c.what == "the frequency domain with a track platform") {
        // A valid frequency-domain SAR radar, so the platform's motion is what is refused.
        config.mode = sim::Mode::sar;
        config.domain = sim::SampleDomain::frequency;
        config.timing.sample_rate_hz = 0;
        config.timing.sample_delay_s = 0;
        config.sar.frequency_step_hz = 1.0e6;
        config.sar.scene_reference_m = {0, 1000, 0};
      }
      expect(simulator.setup(config), c.code, simulator, c.path, c.what);
    }
    // The Simulator keeps running: the refused setups changed nothing.
    ok(simulator.execute(), simulator, "a dwell after the refused setups");

    // A plain target's body out of range, at update_targets.
    std::vector<sim::PlainTarget> wrong = bodies.targets;
    wrong[0].body = 8;
    sim::TargetUpdate update;
    update.plain = wrong;
    expect(simulator.update_targets(update),
           StatusCode::invalid_argument,
           simulator,
           "targets.plain[0].body",
           "a body out of range");
    wrong = bodies.targets;
    wrong[2].velocity_m_s[2] = NAN;
    update.plain = wrong;
    expect(simulator.update_targets(update),
           StatusCode::invalid_argument,
           simulator,
           "targets.plain[2].velocity_m_s",
           "a plain velocity that is not finite");

    // The typed bounds (a velocity component at most the speed of light, a position component
    // at most half the largest single-precision value): a model or plain target beyond them is
    // refused at its field when it is set, a composed bound over the dwell by execute(), and
    // the Simulator keeps running.
    {
      std::vector<sim::MotionModel> runaway = bodies.motions;
      runaway[0].velocity_m_s = {1e300, 0.0, 0.0};
      Simulator s;
      expect(s.setup(radar_config({}, runaway)),
             StatusCode::invalid_argument,
             s,
             "motions[0].velocity_m_s",
             "a linear model faster than light");
      runaway = bodies.motions;
      runaway[0].position_m = {2e38, 0.0, 0.0};
      expect(s.setup(radar_config({}, runaway)),
             StatusCode::invalid_argument,
             s,
             "motions[0].position_m",
             "a linear model beyond the position bound");
      sim::MotionModel track;
      track.kind = sim::MotionKind::track;
      track.track = sim::TrackKind::constant_velocity;
      track.speed_m_s = 1e300;
      expect(s.setup(radar_config({}, std::vector<sim::MotionModel>{track})),
             StatusCode::invalid_argument,
             s,
             "motions[0].speed_m_s",
             "a track faster than light");
      track.track = sim::TrackKind::serpentine;
      track.speed_m_s = 2.0e8;
      track.lateral_amplitude_m = 100.0;
      track.wavelength_m = 100.0;
      expect(s.setup(radar_config({}, std::vector<sim::MotionModel>{track})),
             StatusCode::invalid_argument,
             s,
             "motions[0].lateral_amplitude_m",
             "a serpentine whose weave is faster than light");
      // An oscillation of 1e8 m at 1 s on a still base: its speed bound 6.3e8 m/s.
      static const std::vector<sim::Sinusoid> wide{{1.0e8, 1.0, 0.0}};
      sim::MotionModel still;
      sim::MotionModel swing;
      swing.kind = sim::MotionKind::oscillation;
      swing.base = 0;
      swing.surge = wide;
      const std::vector<sim::MotionModel> swinging{still, swing};
      ok(s.setup(radar_config({}, swinging)), s, "setup with a fast oscillation");
      sim::TargetUpdate riding;
      const std::vector<sim::PlainTarget> rider{plain(1, {1000, 0, 0}, {0, 0, 0}, 1)};
      riding.plain = rider;
      ok(s.update_targets(riding), s, "a target on the fast oscillation");
      expect(s.execute(), StatusCode::invalid_argument, s, "motions[1]", "a fast oscillation");
      // A roll of 1 rad at 1 ms turns at about 6283 rad/s: a target 1e5 m from the body's
      // origin would move at 6.3e8 m/s.
      static const std::vector<sim::Sinusoid> spin{{1.0, 1.0e-3, 0.0}};
      swing.surge = {};
      swing.roll = spin;
      const std::vector<sim::MotionModel> spinning{still, swing};
      ok(s.setup(radar_config({}, spinning)), s, "setup with a fast roll");
      const std::vector<sim::PlainTarget> far{plain(1, {1.0e5, 0, 0}, {0, 0, 0}, 1)};
      riding.plain = far;
      ok(s.update_targets(riding), s, "a target far out on the fast roll");
      expect(s.execute(), StatusCode::invalid_argument, s, "targets.plain[0]", "a fast lever arm");
      const std::vector<sim::PlainTarget> near{plain(1, {10.0, 0, 0}, {0, 0, 0}, 1)};
      riding.plain = near;
      ok(s.update_targets(riding), s, "a target near the fast roll's origin");
      ok(s.execute(), s, "a dwell after the refusals");
      std::vector<sim::PlainTarget> fast{plain(1, {0, 0, 0}, {1e306, 0, 0}, std::nullopt)};
      riding.plain = fast;
      expect(s.update_targets(riding),
             StatusCode::invalid_argument,
             s,
             "targets.plain[0].velocity_m_s",
             "a plain target faster than light");
      fast = {plain(1, {0, 0, 2e38}, {0, 0, 0}, std::nullopt)};
      riding.plain = fast;
      expect(s.update_targets(riding),
             StatusCode::invalid_argument,
             s,
             "targets.plain[0].position_m",
             "a plain target beyond the position bound");
      ok(s.execute(), s, "a dwell after the refused updates");
    }
    // Knots of a sampled body that do not cover the dwell.
    {
      Simulator s;
      ok(s.setup(radar_config({}, bodies.motions)), s, "setup");
      ok(s.update_targets(bodies.update()), s, "update_targets");
      expect(s.execute(Epoch{kEpoch + 40000000}),
             StatusCode::invalid_argument,
             s,
             "motions[7].trajectory.times",
             "a sampled body's knots end before the dwell");
      ok(s.execute(), s, "a covered dwell after the refusal");
    }
    std::printf("refusals: %zu setup refusals and the execute() refusals\n", cases.size());
  }

  // ------------------------------------------------------------------------------------------
  // motion.bounds

  void bounds_check() {
    // A target faster than single precision (1e39 m/s): the point carriers would flag it
    // without failing the dwell, so the Simulator refuses it.
    Simulator s;
    ok(s.setup(radar_config({}, {})), s, "setup");
    sim::TargetUpdate update;
    const std::vector<sim::PlainTarget> fast{
        plain(1, {1000.0, 0.0, 0.0}, {1.0e39, 0.0, 0.0}, std::nullopt)};
    update.plain = fast;
    expect(s.update_targets(update),
           StatusCode::invalid_argument,
           s,
           "targets.plain[0].velocity_m_s",
           "the same target in the Simulator");

    // Knots.
    const std::vector<double> times{0.0, 1.0};
    const std::vector<Vec3> still(2, {1000.0, 0.0, 0.0}), far(2, {2.0e38, 0.0, 0.0});
    const std::vector<Vec3> light(2, {4.0e8, 0.0, 0.0});
    const std::vector<Vec3> jump{{0.0, 0.0, 0.0}, {1.0e9, 0.0, 0.0}};
    const auto target_update = [&](const std::vector<Vec3>& positions,
                                   const std::vector<Vec3>& velocities,
                                   std::vector<sim::TargetTrajectory>& storage) {
      sim::TargetTrajectory target;
      target.id = 1;
      target.position_m = positions;
      target.velocity_m_s = velocities;
      storage = {target};
      return sim::TargetUpdate{{Epoch{kEpoch}, times}, storage};
    };
    std::vector<sim::TargetTrajectory> storage;
    expect(s.update_targets(target_update(still, light, storage)),
           StatusCode::invalid_argument,
           s,
           "targets.targets[0].velocity_m_s[0]",
           "a target knot velocity above the speed of light");
    expect(s.update_targets(target_update(jump, {}, storage)),
           StatusCode::invalid_argument,
           s,
           "targets.targets[0].position_m[0]",
           "a target moving faster than light between knots");
    expect(s.update_targets(target_update(far, {}, storage)),
           StatusCode::invalid_argument,
           s,
           "targets.targets[0].position_m[0]",
           "a target knot beyond the position bound");
    expect(s.update_platform({{Epoch{kEpoch}, times}, far, {}, {}}),
           StatusCode::invalid_argument,
           s,
           "platform.position_m[0]",
           "a platform knot beyond the position bound");
    expect(s.update_platform({{Epoch{kEpoch}, times}, still, light, {}}),
           StatusCode::invalid_argument,
           s,
           "platform.velocity_m_s[0]",
           "a platform knot velocity above the speed of light");
    sim::MotionModel sampled;
    sampled.kind = sim::MotionKind::sampled;
    sampled.trajectory = {{Epoch{kEpoch}, times}, jump, {}, {}};
    Simulator m;
    expect(m.setup(radar_config({}, std::vector<sim::MotionModel>{sampled})),
           StatusCode::invalid_argument,
           m,
           "motions[0].trajectory.position_m[0]",
           "a sampled model moving faster than light");
    ok(s.update_targets(target_update(still, {}, storage)), s, "targets within the bounds");
    ok(s.execute(), s, "a dwell after the refusals");

    // A composed bound that overflows to infinity is a refusal: a plain target 1e10 m from the
    // body's origin on a track turning at 1e300 rad/s, and on an oscillation rolling with a
    // period of 6e-300 s.
    // Neither dwell runs.
    {
      sim::MotionModel turning;
      turning.kind = sim::MotionKind::track;
      turning.track = sim::TrackKind::constant_turn_rate;
      turning.speed_m_s = 10.0;
      turning.turn_rate_rad_s = 1.0e300;
      const std::vector<sim::Sinusoid> roll{{0.1, 6.0e-300, 0.0}};
      sim::MotionModel rolling;
      rolling.kind = sim::MotionKind::oscillation;
      rolling.base = 1;
      rolling.roll = roll;
      const std::vector<sim::MotionModel> models{turning, sim::MotionModel{}, rolling};
      const std::vector<sim::PlainTarget> on_turn{
          plain(1, {1.0, 0.0, 1.0e10}, {0.0, 0.0, 0.0}, std::size_t{0})};
      // Its offset lies along the roll axis, so its own velocity stays finite (about 1e299 m/s)
      // while the bound (the roll rate times the offset's length) overflows.
      const std::vector<sim::PlainTarget> on_roll{
          plain(1, {1.0e10, 0.0, 1.0}, {0.0, 0.0, 0.0}, std::size_t{2})};
      for (const auto& [targets, name] :
           {std::pair{&on_turn, "a target on a track turning at 1e300 rad/s"},
            std::pair{&on_roll, "a target on an oscillation of period 6e-300 s"}}) {
        Simulator b;
        ok(b.setup(radar_config({}, models)), b, std::string(name) + ": setup");
        sim::TargetUpdate update;
        update.plain = *targets;
        ok(b.update_targets(update), b, std::string(name) + ": update_targets");
        expect(b.execute(), StatusCode::invalid_argument, b, "targets.plain[0]", name);
        require(std::string(b.last_error().message).find("on its body") != std::string::npos,
                std::string(name) + ": refused for another reason: " + b.last_error().message);
        sim::NextDwell next;
        ok(b.next_dwell(next), b, std::string(name) + ": next_dwell");
        require(next.start.gps_ns == kEpoch, std::string(name) + ": a dwell ran");
      }
    }
    // The bound applies to each component: a target without a body moving at (2.5e8, 2.5e8, 0)
    // m/s (each component below the speed of light, the norm above it) is taken by
    // update_targets() and runs.
    {
      Simulator c;
      ok(c.setup(radar_config({}, {})), c, "setup");
      sim::TargetUpdate update;
      const std::vector<sim::PlainTarget> diagonal{
          plain(1, {1000.0, 0.0, 0.0}, {2.5e8, 2.5e8, 0.0}, std::nullopt)};
      update.plain = diagonal;
      ok(c.update_targets(update), c, "a target whose velocity components are each below c");
      ok(c.execute(), c, "its dwell");
    }
    // A target that stands still on the phase center of a platform that stands still (the
    // default platform at the origin): its leg has zero length, refused at execute() for a plain
    // target and for one on knots; the Simulator keeps running.
    {
      Simulator d;
      ok(d.setup(radar_config({}, {})), d, "setup");
      sim::TargetUpdate update;
      const std::vector<sim::PlainTarget> centered{
          plain(1, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, std::nullopt)};
      update.plain = centered;
      ok(d.update_targets(update), d, "a plain target at the origin");
      expect(d.execute(),
             StatusCode::invalid_argument,
             d,
             "targets.plain[0]",
             "a plain target on the platform's phase center");
      const std::vector<Vec3> origin(2, {0.0, 0.0, 0.0});
      ok(d.update_targets(target_update(origin, {}, storage)), d, "a knot target at the origin");
      expect(d.execute(),
             StatusCode::invalid_argument,
             d,
             "targets.targets[0]",
             "a knot target on the platform's phase center");
      ok(d.update_targets(target_update(still, {}, storage)), d, "a target away from it");
      ok(d.execute(), d, "a dwell after the refusal");
    }
    std::printf("bounds: every input beyond them refused at its field\n");
  }

  // ------------------------------------------------------------------------------------------
  // motion.initial

  // The library's pipeline of the first dwell of `config`, its targets those of the
  // configuration (own_config alone).
  ParamTree generated_from(const sim::SimulatorConfig& config) {
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(config, data, error)),
            std::string("own_config: ") + error.path + ": " + error.message);
    detail::fit_capacity(data);
    const detail::DwellIdentity identity{config.epoch, 1, 0, config.epoch};
    detail::PipelineBuild build;
    require(is_ok(detail::build_pipeline(data, identity, build, error)),
            std::string("build_pipeline: ") + error.path + ": " + error.message);
    return build.pipeline;
  }

  void initial_check() {
    const Bodies bodies;
    sim::SimulatorConfig config = radar_config({}, bodies.motions);
    config.targets = bodies.update();
    const Dwell given = initial_agrees(config, "plain targets on motion models");
    signal_present(given, "plain targets on motion models in the configuration");
    const std::string scenario = radar_text(bodies.scene_text() + kinematics_text(bodies.motions));
    agree_bytes(given,
                run_example(example_from_scenario_text("bodies", scenario)),
                "plain targets in the configuration against their scenario");

    // The tree: the configuration's pipeline is the updates' and the scenario expansion's.
    const ParamTree tree = generated_from(config);
    sim::SimulatorConfig bare = config;
    bare.targets.reset();
    const std::string d = difference(tree, generated(bare, bodies.update()), "$");
    require(d.empty(), "the configuration's pipeline differs from the updates' at " + d);
    std::vector<std::string> names{"scene", "platform", "rcs"};
    for (std::size_t i = 0; i < bodies.motions.size(); ++i)
      names.push_back("kinematics_m" + std::to_string(i));
    same_models(tree, expanded(scenario), names, "plain targets in the configuration");

    // Later dwells: the plain form rebuilds every target update, from the configuration's
    // targets as from an update's.
    const Moving radar;
    sim::TargetUpdate first;
    first.plain = radar.targets;
    std::vector<sim::PlainTarget> moved_targets = radar.targets;
    moved_targets[2].position_m = {1250.0, 20.0, 0.0};
    sim::TargetUpdate second;
    second.plain = moved_targets;
    sim::SimulatorConfig moving = radar_config(radar.platforms, radar.motions);
    moving.targets = first;
    Simulator from_config;
    ok(from_config.setup(moving), from_config, "setup with plain targets");
    ok(from_config.execute(), from_config, "dwell 0");
    expect_route(from_config, detail::Route::prepared, "", "dwell 0 of a plain configuration");
    ok(from_config.update_targets(second), from_config, "update_targets");
    ok(from_config.execute(), from_config, "dwell 1");
    expect_route(from_config,
                 detail::Route::rebuilt,
                 "the target update has or replaces plain targets",
                 "dwell 1 of a plain configuration");
    const Dwell later = typed_dwell(from_config);
    Simulator from_updates;
    ok(from_updates.setup(radar_config(radar.platforms, radar.motions)), from_updates, "setup");
    ok(from_updates.update_targets(first), from_updates, "update_targets 0");
    ok(from_updates.execute(), from_updates, "dwell 0");
    ok(from_updates.update_targets(second), from_updates, "update_targets 1");
    ok(from_updates.execute(), from_updates, "dwell 1");
    same(later, typed_dwell(from_updates), "dwell 1 of a plain configuration against updates");
    std::string sections = radar.sections();
    const std::size_t at = sections.find(plain_text(radar.targets[2]));
    require(at != std::string::npos, "the moving scene's third target row");
    sections.replace(at, plain_text(radar.targets[2]).size(), plain_text(moved_targets[2]));
    Example example =
        example_from_scenario_text("dwell 1", radar_text(sections, later.start.gps_ns, 2, kPulses));
    pin_references(example, later.start.gps_ns, kEpoch);
    agree_bytes(later, run_example(example, kEpoch), "dwell 1 of a plain configuration");
    std::printf("initial: plain targets in the configuration run the prepared pipeline\n");
  }

  // ------------------------------------------------------------------------------------------
  // motion.initial_refusals

  void initial_refusals_check() {
    Simulator s;
    const std::vector<sim::MotionModel> none;
    // A setup() and a dwell that run after a refusal.
    const auto recovers = [&](const std::string& label) {
      sim::SimulatorConfig valid = radar_config({}, none);
      const std::vector<sim::PlainTarget> one{plain(1, {900.0, 0.0, 0.0}, {0, 0, 0}, {})};
      sim::TargetUpdate targets;
      targets.plain = one;
      valid.targets = targets;
      ok(s.setup(valid), s, label + ": a valid setup after the refusal");
      ok(s.execute(), s, label + ": a dwell after the refusal");
    };
    const auto refused = [&](const sim::SimulatorConfig& config,
                             StatusCode code,
                             const std::string& path,
                             const std::string& label) {
      expect(s.setup(config), code, s, path, label);
      recovers(label);
    };

    // The update's own checks, at the update's paths.
    {
      sim::SimulatorConfig config = radar_config({}, none);
      std::vector<sim::PlainTarget> bad{plain(1, {900.0, 0.0, 0.0}, {0, 0, 0}, {}, -1.0)};
      sim::TargetUpdate targets;
      targets.plain = bad;
      config.targets = targets;
      refused(config, StatusCode::invalid_argument, "targets.plain[0].rcs_sqm", "negative RCS");
      bad = {plain(1, {900.0, 0.0, 0.0}, {0, 0, 0}, 3)};
      targets.plain = bad;
      config.targets = targets;
      refused(config, StatusCode::invalid_argument, "targets.plain[0].body", "a body out of range");
      const std::vector<double> times{0.0, 0.01};
      const std::vector<Vec3> one_row{{900.0, 0.0, 0.0}};
      sim::TargetTrajectory short_target;
      short_target.id = 1;
      short_target.position_m = one_row;
      const std::vector<sim::TargetTrajectory> list{short_target};
      config.targets = sim::TargetUpdate{{Epoch{kEpoch}, times}, list};
      refused(config,
              StatusCode::invalid_argument,
              "targets.targets[0].position_m",
              "a knot target without a row per knot");
    }
    // Non-finite beam angles, at the side's path.
    {
      sim::SimulatorConfig config = radar_config({}, none);
      config.beam.transmit.azimuth_rad = std::numeric_limits<double>::quiet_NaN();
      refused(config, StatusCode::invalid_argument, "beam.transmit.azimuth_rad", "a NaN azimuth");
      config.beam = {};
      config.beam.receive.elevation_rad = std::numeric_limits<double>::infinity();
      refused(config,
              StatusCode::invalid_argument,
              "beam.receive.elevation_rad",
              "an infinite elevation");
    }
    // Target knots that do not cover the first dwell: refused by setup() as by execute().
    const std::vector<double> late{0.01, 0.02};
    const std::vector<Vec3> rows{{900.0, 0.0, 0.0}, {900.0, 1.0, 0.0}};
    sim::TargetTrajectory knot_target;
    knot_target.id = 1;
    knot_target.position_m = rows;
    const std::vector<sim::TargetTrajectory> knot_list{knot_target};
    {
      sim::SimulatorConfig config = radar_config({}, none);
      config.targets = sim::TargetUpdate{{Epoch{kEpoch}, late}, knot_list};
      refused(config, StatusCode::invalid_argument, "targets.times", "late target knots");
      Simulator updated;
      ok(updated.setup(radar_config({}, none)), updated, "setup without targets");
      ok(updated.update_targets(*config.targets), updated, "late target knots by update");
      expect(updated.execute(),
             StatusCode::invalid_argument,
             updated,
             "targets.times",
             "late target knots at execute()");
    }
    // Platform knots that do not cover the first dwell: taken without targets (an update may
    // follow, as before) and refused by execute(); refused by setup() with targets.
    {
      const std::vector<Vec3> path{{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}};
      sim::Platform platform;
      platform.trajectory.times = {Epoch{kEpoch}, late};
      platform.trajectory.position_m = path;
      const std::vector<sim::Platform> platforms{platform};
      sim::SimulatorConfig config = radar_config(platforms, none);
      Simulator without;
      ok(without.setup(config), without, "late platform knots without targets");
      expect(without.execute(),
             StatusCode::invalid_argument,
             without,
             "platform.times",
             "late platform knots at execute()");
      const std::vector<sim::PlainTarget> one{plain(1, {900.0, 0.0, 0.0}, {0, 0, 0}, {})};
      sim::TargetUpdate targets;
      targets.plain = one;
      config.targets = targets;
      refused(config, StatusCode::invalid_argument, "platform.times", "late platform knots");
    }
    // A target on the phase center of the static platform at the origin.
    {
      sim::SimulatorConfig config = radar_config({}, none);
      const std::vector<sim::PlainTarget> centered{plain(1, {0.0, 0.0, 0.0}, {0, 0, 0}, {})};
      sim::TargetUpdate targets;
      targets.plain = centered;
      config.targets = targets;
      refused(config, StatusCode::invalid_argument, "targets.plain[0]", "a target on the center");
      const std::vector<Vec3> origin(2, {0.0, 0.0, 0.0});
      sim::TargetTrajectory still;
      still.id = 1;
      still.position_m = origin;
      const std::vector<sim::TargetTrajectory> still_list{still};
      const std::vector<double> times{0.0, 0.01};
      config.targets = sim::TargetUpdate{{Epoch{kEpoch}, times}, still_list};
      refused(config,
              StatusCode::invalid_argument,
              "targets.targets[0]",
              "a knot target on the center");
    }
    // The motion bounds over the first dwell (check_motion_poses).
    {
      static const std::vector<sim::Sinusoid> wide{{1.0e8, 1.0, 0.0}};
      static const std::vector<sim::Sinusoid> spin{{1.0, 1.0e-3, 0.0}};
      sim::MotionModel still;
      sim::MotionModel swing;
      swing.kind = sim::MotionKind::oscillation;
      swing.base = 0;
      swing.surge = wide;
      const std::vector<sim::MotionModel> swinging{still, swing};
      sim::SimulatorConfig config = radar_config({}, swinging);
      const std::vector<sim::PlainTarget> rider{plain(1, {1000, 0, 0}, {0, 0, 0}, 1)};
      sim::TargetUpdate riding;
      riding.plain = rider;
      config.targets = riding;
      refused(config, StatusCode::invalid_argument, "motions[1]", "a fast oscillation");
      swing.surge = {};
      swing.roll = spin;
      const std::vector<sim::MotionModel> spinning{still, swing};
      config = radar_config({}, spinning);
      const std::vector<sim::PlainTarget> far{plain(1, {1.0e5, 0, 0}, {0, 0, 0}, 1)};
      riding.plain = far;
      config.targets = riding;
      refused(config, StatusCode::invalid_argument, "targets.plain[0]", "a fast lever arm");
    }
    std::printf("initial_refusals: every refusal at setup(), the Simulator usable after each\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"motion.platform", platform_check},
      {"motion.initial", initial_check},
      {"motion.initial_refusals", initial_refusals_check},
      {"motion.bounds", bounds_check},
      {"motion.bodies", bodies_check},
      {"motion.plain", plain_check},
      {"motion.trees", trees},
      {"motion.dwells", dwells_check},
      {"motion.updates", updates_check},
      {"motion.explicit", explicit_check},
      {"motion.refusals", refusals_check}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

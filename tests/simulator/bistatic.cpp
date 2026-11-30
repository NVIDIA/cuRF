// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator in the bistatic geometry (pulse-Doppler, a transmitter and a
 * receiver platform): the repository's bistatic examples against the Simulator, several dwells
 * re-armed and rebuilt, the per-platform and per-side update calls, the knot coverage of both
 * platforms and the refusals.
 *
 * The examples are examples/simulation/scenarios/pulse-doppler/bistatic/{static-receiver,
 * moving-receiver, moving-direct-path, forward-scatter}.yaml and forward-scatter-off, which
 * bistatic.py derives from forward-scatter.yaml by dropping its forward_scatter keys (derived here
 * the same way). The Simulator moves each example's linear motion on knots: the static transmitter
 * (and a static receiver) on two equal knots 1 s apart with zero velocity, a moving receiver and
 * every target on one knot per pulse time k * (1 / PRF) at p + t v with the velocity given.
 *
 * Each check is one CTest (simulator.bistatic.<check>), selected by its name on the command line:
 * - bistatic.example: each of the five examples expanded and reduced to its simulation stages
 *   (example.hpp) against the Simulator; every comparison must hold byte for byte and prints
 *   the largest IQ difference. The test's own scenario text for each example (the generator
 *   bistatic.dwells uses) gives the example's bytes too.
 * - bistatic.dwells: five dwells of the moving-receiver example with receiver noise: dwell 1
 *   with the targets and the receiver's knots updated (update_platform(2, ...)) runs in place;
 *   dwell 2 with the transmitter moved to (0, 0, 12) on new knots as well (update_platform(1,
 *   ...), two motion entries in one re-arm) runs in place; dwell 3, whose receiver loses its
 *   trajectory, is rebuilt for that reason; dwell 4, with the transmit beam steered in
 *   azimuth (isotropic antennas ignore it), is rebuilt because the beam changed. Each dwell
 *   equals, byte for byte, the scenario configured for it (epoch, collection ID 1 + k,
 *   transmission IDs 64 k + 1 to 64 k + 64, the platforms and targets where they are at its
 *   epoch); dwell 2 against its scenario with the transmitter left where it was must not
 *   agree (negative control); the same sequence with every dwell rebuilt (test probe) gives
 *   the same bytes; no
 *   complex sample value (as bits) of one dwell occurs in an earlier one. Prints the wall time
 *   of each dwell.
 * - bistatic.updates: update_platform(entity_id, ...) for the monostatic platform equals the
 *   one-argument call byte for byte (with platforms given and with none), and is refused for an
 *   unknown ID ("entity_id"), before setup, and in the bistatic geometry the one-argument call
 *   ("platform"), an unknown ID and a bad trajectory ("platforms[1].trajectory.times.times_s[1]");
 *   update_beam(side, ...) in the bistatic and the monostatic geometry gives the first dwell of a
 *   Simulator set up with that side's pattern_to_body steered, byte for byte; the one-argument
 *   update_beam equals both sides steered alike, overrides a pending sided update, and differs
 *   from one side steered; a sided call after it replaces that side only; a side that is not an
 * enumerator and a non-finite angle are refused; the tilt rule: an analytic pattern mounted with a
 * pitch is refused at setup()
 *   ("antenna.receive.pattern_to_body", not_supported) in the bistatic geometry and accepted in
 *   the monostatic one; an elevation steer through a pending update_beam is refused at
 *   execute() ("beam.receive.elevation_rad"; "beam.elevation_rad" for the one-argument call,
 *   "beam.transmit.elevation_rad" once a sided call replaced the transmit side while the
 *   receive side keeps the one-argument call's "beam.elevation_rad"), again at the next
 *   execute() with the update pending and the last dwell
 *   kept, while a z-only mounting steered in azimuth and an elevation of -0.0 run.
 * - bistatic.variants: a bistatic dwell with jitter and one with a staggered PRI against the
 *   scenario with the same timeline (the scenario's timeline edited as the Simulator edits
 *   it; the comparison prints which criterion held); a receive array under a yawed receiver
 *   against the scenario with that attitude and array, byte for byte; a receiver update that
 *   adds attitudes and velocities to knots that had none runs in place and equals the same
 *   dwell with every dwell rebuilt.
 * - bistatic.initial: the moving-receiver example's targets in SimulatorConfig::targets: the
 *   first dwell runs the pipeline setup() prepared and equals, byte for byte, setup() without
 *   them followed by update_targets() and the example. The static-receiver geometry with Gaussian
 *   antennas, its targets and different transmit and receive beams in the configuration: the
 *   same against update_beam(side, ...) for each side and against the configuration with both
 *   patterns mounted at those angles. A later update_beam(receive, ...) replaces the
 *   configuration's receive beam (rebuilt, "the beam changed"; not added to it): dwell 1 equals
 *   dwell 1 of the configuration given that beam (in place). A configuration beam that tilts an
 *   analytic pattern is refused by setup() (not_supported, "beam.receive.elevation_rad",
 *   "beam.transmit.elevation_rad"), and the Simulator sets up and runs afterwards.
 * - bistatic.coverage: with the transmitter and the receiver in either order in
 *   SimulatorConfig::platforms, knots of either platform starting one nanosecond late or ending
 *   one nanosecond early are refused naming that platform's path
 *   ("platforms[i].trajectory.times") with the dwell count unchanged, and two equal knots exactly
 *   at the instants next_dwell() reports are accepted.
 * - bistatic.refusals: the roles (a lone transmitter or receiver, two monostatic platforms,
 *   monostatic with a receiver, a transmitter with a monostatic platform, two transmitters, two
 *   receivers, a role that is not an enumerator, a repeated entity ID: invalid_argument; three
 *   platforms: not_supported), bistatic with FMCW and with SAR ("mode"), a polarized and a table
 *   antenna ("antenna.*.type"), STC at setup() and through update_receiver() at execute(), and
 *   the direct path with both platforms standing still on one point (no array, also with the
 *   receiver's attitude changing between its knots, and arrays whose offsets coincide), and with
 *   both platforms moving on one trajectory (no array, and offsets that coincide;
 *   invalid_argument) each with its code and path, on a Simulator that keeps running its
 *   dwells; the direct path with the offsets apart runs, on one point and on one moving
 *   trajectory. The content rule:
 *   refused_in_bistatic names the first present content that does not support the geometry,
 *   and point targets do.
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
#include "initial.hpp"
#include "internal.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;
  using Quat = std::array<double, 4>;

  constexpr const char* kDirectory = "examples/simulation/scenarios/pulse-doppler/bistatic/";
  constexpr double kPrf = 10000.0;
  constexpr std::int64_t kPulses = 64;

  Epoch later(Epoch epoch, std::int64_t ns) { return Epoch{epoch.gps_ns + ns}; }

  Vec3 moved(const Vec3& position, const Vec3& velocity, double seconds) {
    return {position[0] + seconds * velocity[0],
            position[1] + seconds * velocity[1],
            position[2] + seconds * velocity[2]};
  }

  bool still(const Vec3& velocity) {
    return velocity[0] == 0 && velocity[1] == 0 && velocity[2] == 0;
  }

  // ------------------------------------------------------------------------------------------
  // The examples' geometry, read from their scenario files.

  struct Target {
    std::int64_t id = 0;
    Vec3 position{}, velocity{};
    double rcs_sqm = 1;
    std::optional<double> silhouette_m2;
  };

  // Where everything is at an epoch, with its constant velocity.
  struct Geometry {
    Vec3 transmitter{}, receiver{}, receiver_velocity{};
    bool receiver_knots = true;  ///< false: the receiver has no knots (static at the origin)
    std::vector<Target> targets;
    bool direct_path = false;

    // Everything `seconds` later, on its straight line.
    Geometry advanced(double seconds) const {
      Geometry next = *this;
      next.receiver = moved(receiver, receiver_velocity, seconds);
      for (Target& target : next.targets)
        target.position = moved(target.position, target.velocity, seconds);
      return next;
    }
  };

  double number(const ParamTree& value) {
    return value.kind() == ParamKind::integer ? static_cast<double>(value.integer()) : value.real();
  }
  Vec3 vec3(const ParamTree* value) {
    if (!value) return {0.0, 0.0, 0.0};
    return {number(value->items()[0]), number(value->items()[1]), number(value->items()[2])};
  }

  Geometry read_geometry(const std::string& text) {
    const ParamTree tree = parse_tree(text);
    Geometry geometry;
    for (const ParamTree& row : tree.find("scene")->find("targets")->items()) {
      Target target;
      target.id = row.find("id")->integer();
      target.position = vec3(row.find("position_m"));
      target.velocity = vec3(row.find("velocity_m_s"));
      target.rcs_sqm = number(*row.find("rcs_sqm"));
      if (const ParamTree* scatter = row.find("forward_scatter"))
        target.silhouette_m2 = number(*scatter->find("silhouette_area_m2"));
      geometry.targets.push_back(target);
    }
    const ParamTree& platforms = *tree.find("platforms");
    geometry.transmitter = vec3(platforms.find("tx_site")->find("position_m"));
    require(still(vec3(platforms.find("tx_site")->find("velocity_m_s"))),
            "the examples' transmitter stands still");
    geometry.receiver = vec3(platforms.find("rx_site")->find("position_m"));
    geometry.receiver_velocity = vec3(platforms.find("rx_site")->find("velocity_m_s"));
    const ParamTree* synthesis = tree.find("radar")->find("synthesis");
    geometry.direct_path =
        synthesis && synthesis->find("direct_path") && synthesis->find("direct_path")->boolean();
    return geometry;
  }

  // forward-scatter.yaml without its forward_scatter keys, as bistatic.py writes it.
  std::string without_forward_scatter(std::string text) {
    const std::string key = ", forward_scatter: {silhouette_area_m2: 2}";
    std::size_t count = 0;
    for (std::size_t at = text.find(key); at != std::string::npos; at = text.find(key)) {
      text.erase(at, key.size());
      ++count;
    }
    require(count == 3, "forward-scatter.yaml does not have three forward_scatter keys");
    return text;
  }

  // The scenario of `geometry` at `epoch` (as the examples write it), with collection ID
  // `collection` and the transmission IDs 1 to 64 moved by `offset`.
  std::string scenario_text(const Geometry& geometry,
                            Epoch epoch,
                            std::int64_t collection = 1,
                            std::int64_t offset = 0) {
    const auto row = [](const Vec3& value) {
      return "[" + real(value[0]) + ", " + real(value[1]) + ", " + real(value[2]) + "]";
    };
    std::string text =
        "curf: {scenario: 1}\nmode: pd\ndomain: td\nepoch_gps_ns: " + std::to_string(epoch.gps_ns) +
        "\nscene:\n  targets:\n";
    for (const Target& target : geometry.targets) {
      text += "    - {id: " + std::to_string(target.id) + ", position_m: " + row(target.position);
      if (!still(target.velocity)) text += ", velocity_m_s: " + row(target.velocity);
      text += ", rcs_sqm: " + real(target.rcs_sqm) + ", fluctuation: swerling_0";
      if (target.silhouette_m2)
        text += ", forward_scatter: {silhouette_area_m2: " + real(*target.silhouette_m2) + "}";
      text += "}\n";
    }
    text += "platforms:\n  tx_site: {position_m: " + row(geometry.transmitter) + "}\n";
    text += "  rx_site: {position_m: " +
            row(geometry.receiver_knots ? geometry.receiver : Vec3{0.0, 0.0, 0.0});
    if (geometry.receiver_knots && !still(geometry.receiver_velocity))
      text += ", velocity_m_s: " + row(geometry.receiver_velocity);
    text +=
        "}\nradar:\n  transmitter: {platform: tx_site}\n  receivers:\n    - {platform: rx_site}\n";
    text += "  collection_id: " + std::to_string(collection) + "\n";
    text +=
        "  carrier_hz: 1.0e10\n  peak_power_w: 1000\n  pulses: 64\n  prf_hz: 10000\n  samples: "
        "1024\n  sample_rate_hz: 2.0e7\n";
    if (offset != 0) {
      text += "  transmission_ids: [";
      for (std::int64_t i = 1; i <= kPulses; ++i)
        text += (i > 1 ? ", " : "") + std::to_string(i + offset);
      text += "]\n";
    }
    text +=
        "  waveform: {family: lfm, duration: 1.0e-6, bandwidth: 1.0e7}\n  antenna: {power_gain: "
        "1000}\n";
    if (geometry.direct_path) text += "  synthesis: {direct_path: true}\n";
    text +=
        "  receiver:\n    noise: {temperature_k: 290, noise_factor: 2}\noutput: {dir: "
        "/tmp/curf-simulator-bistatic}\n";
    return text;
  }

  // An example (file text or derived) expanded and reduced.
  Example example(const std::string& label, const std::string& text) {
    Example result = example_from_scenario_text(label, text);
    return result;
  }

  // ------------------------------------------------------------------------------------------
  // The typed configuration.

  // One platform's knots, kept alive for the trajectory's spans.
  struct Knots {
    Epoch reference{};
    std::vector<double> times;
    std::vector<Vec3> position, velocity;
    std::vector<Quat> attitude;

    // At `at` on two knots `first_s` and `last_s` after `start`, with zero velocity.
    static Knots fixed(Epoch start, const Vec3& at, double first_s = 0.0, double last_s = 1.0) {
      Knots knots;
      knots.reference = start;
      knots.times = {first_s, last_s};
      knots.position = {at, at};
      knots.velocity = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
      return knots;
    }
    // From `from` with `velocity`, one knot per pulse time k * (1 / PRF) after `start`.
    static Knots line(Epoch start, const Vec3& from, const Vec3& velocity) {
      Knots knots;
      knots.reference = start;
      for (std::int64_t k = 0; k < kPulses; ++k) {
        const double t = static_cast<double>(k) * (1.0 / kPrf);
        knots.times.push_back(t);
        knots.position.push_back(moved(from, velocity, t));
        knots.velocity.push_back(velocity);
      }
      return knots;
    }
    sim::PlatformTrajectory trajectory() const {
      sim::PlatformTrajectory value;
      value.times = {reference, times};
      value.position_m = position;
      value.velocity_m_s = velocity;
      value.attitude = attitude;
      return value;
    }
  };

  // The targets of a geometry, one knot per pulse time after `start` (or two knots 1 s apart
  // with `wide`), kept alive for the update's spans.
  struct TargetKnots {
    Epoch reference{};
    std::vector<double> times;
    std::vector<std::vector<Vec3>> position, velocity;
    std::vector<sim::TargetTrajectory> list;

    TargetKnots(const Geometry& geometry, Epoch start, bool wide = false) : reference(start) {
      if (wide)
        times = {0.0, 1.0};
      else
        for (std::int64_t k = 0; k < kPulses; ++k)
          times.push_back(static_cast<double>(k) * (1.0 / kPrf));
      for (const Target& target : geometry.targets) {
        std::vector<Vec3>& rows = position.emplace_back();
        for (const double t : times) rows.push_back(moved(target.position, target.velocity, t));
        velocity.emplace_back(times.size(), target.velocity);
      }
      for (std::size_t i = 0; i < geometry.targets.size(); ++i) {
        sim::TargetTrajectory row;
        row.id = geometry.targets[i].id;
        row.rcs_sqm = geometry.targets[i].rcs_sqm;
        row.silhouette_area_m2 = geometry.targets[i].silhouette_m2;
        row.position_m = position[i];
        row.velocity_m_s = velocity[i];
        list.push_back(row);
      }
    }
    TargetKnots(const TargetKnots&) = delete;
    TargetKnots& operator=(const TargetKnots&) = delete;
    sim::TargetUpdate update() const { return {{reference, times}, list}; }
  };

  // The transmitter's and the receiver's knots of `geometry` from `start`.
  Knots transmitter_knots(const Geometry& geometry, Epoch start) {
    return Knots::fixed(start, geometry.transmitter);
  }
  Knots receiver_knots(const Geometry& geometry, Epoch start) {
    if (!geometry.receiver_knots) return {};
    return still(geometry.receiver_velocity)
               ? Knots::fixed(start, geometry.receiver)
               : Knots::line(start, geometry.receiver, geometry.receiver_velocity);
  }

  // The examples' radar with the platforms `platforms`.
  sim::SimulatorConfig radar(const Geometry& geometry,
                             std::span<const sim::Platform> platforms,
                             Epoch epoch = Epoch{kEpoch}) {
    sim::SimulatorConfig config;
    config.timing.prf_hz = kPrf;
    config.timing.pulses = kPulses;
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
    config.advanced.synthesis.direct_path = geometry.direct_path;
    config.platforms = platforms;
    config.scene.max_targets = static_cast<std::int64_t>(geometry.targets.size());
    config.scene.max_knots = kPulses;
    config.epoch = epoch;
    return config;
  }

  sim::Platform platform(sim::PlatformRole role, std::int64_t entity, const Knots& knots) {
    sim::Platform value;
    value.role = role;
    value.entity_id = entity;
    value.trajectory = knots.trajectory();
    return value;
  }

  // A bistatic Simulator configuration of `geometry` at `epoch`, with storage for its spans:
  // the transmitter entity 1, the receiver entity 2 (in that order unless `swapped`).
  struct Bistatic {
    Geometry geometry;
    Knots transmitter, receiver;
    std::vector<sim::Platform> platforms;
    Epoch epoch{};

    Bistatic(const Geometry& from, Epoch start = Epoch{kEpoch}, bool swapped = false)
        : geometry(from),
          transmitter(transmitter_knots(from, start)),
          receiver(receiver_knots(from, start)),
          epoch(start) {
      platforms = {platform(sim::PlatformRole::transmitter, 1, transmitter),
                   platform(sim::PlatformRole::receiver, 2, receiver)};
      if (swapped) std::swap(platforms[0], platforms[1]);
    }
    Bistatic(const Bistatic&) = delete;
    Bistatic& operator=(const Bistatic&) = delete;
    sim::SimulatorConfig config() const { return radar(geometry, platforms, epoch); }
  };

  Geometry example_geometry(const char* name) {
    return read_geometry(read_file(repository_path(std::string(kDirectory) + name)));
  }

  // ------------------------------------------------------------------------------------------
  // bistatic.example

  void examples() {
    struct Case {
      std::string label, text;
    };
    const std::string fs =
        read_file(repository_path(std::string(kDirectory) + "forward-scatter.yaml"));
    std::vector<Case> cases;
    for (const char* name : {"static-receiver.yaml",
                             "moving-receiver.yaml",
                             "moving-direct-path.yaml",
                             "forward-scatter.yaml"})
      cases.push_back({name, read_file(repository_path(std::string(kDirectory) + name))});
    cases.push_back({"forward-scatter-off", without_forward_scatter(fs)});
    for (const Case& c : cases) {
      const Geometry geometry = read_geometry(c.text);
      const Example reference = example(c.label, c.text);
      const Dwell expected = run_example(reference);
      const Bistatic typed(geometry);
      const TargetKnots targets(geometry, Epoch{kEpoch});
      const Dwell dwell = run_simulator(typed.config(), [&](Simulator& simulator) {
        ok(simulator.update_targets(targets.update()), simulator, c.label + ": update_targets");
      });
      signal_present(dwell, c.label);
      const Comparison comparison = compare(dwell, expected);
      require_agreement(comparison, c.label + " against the Simulator");
      require(comparison.agreement == Agreement::bytes,
              c.label + ": the Simulator's dwell is not byte for byte the example's");
      // The generator of bistatic.dwells writes the same scenario.
      const Comparison written = compare(
          run_example(example(c.label + " (written)", scenario_text(geometry, Epoch{kEpoch}))),
          expected);
      require(written.agreement == Agreement::bytes,
              c.label + ": the test's scenario text does not give the example's bytes");
    }
  }

  // ------------------------------------------------------------------------------------------
  // bistatic.dwells

  // One dwell's updates and what the test expects of it.
  struct Step {
    Geometry geometry;  ///< where everything is at the dwell's epoch
    bool targets = true, transmitter = false, receiver = false, steer = false;
    detail::Route route = detail::Route::in_place;
    std::string reason;
  };

  // Runs `steps` on one Simulator (every dwell rebuilt with `rebuild`); returns each dwell and
  // checks its route against the step's.
  std::vector<Dwell> run_steps(const Geometry& first,
                               const std::vector<Step>& steps,
                               bool rebuild,
                               std::vector<Epoch>& starts) {
    Bistatic setup(first);
    Simulator simulator;
    ok(simulator.setup(setup.config()), simulator, "setup");
    if (rebuild) {
      detail::Probe probe;
      probe.force_rebuild = true;
      require(detail::set_probe(simulator, probe), "set_probe");
    }
    std::vector<Dwell> dwells;
    starts.clear();
    for (std::size_t k = 0; k < steps.size(); ++k) {
      const Step& step = steps[k];
      const std::string label = "dwell " + std::to_string(k) + (rebuild ? " (rebuilt)" : "");
      sim::NextDwell next;
      ok(simulator.next_dwell(next), simulator, label + ": next_dwell");
      starts.push_back(next.start);
      const TargetKnots targets(step.geometry, next.start);
      const Knots transmitter = transmitter_knots(step.geometry, next.start);
      const Knots receiver = receiver_knots(step.geometry, next.start);
      if (step.targets) ok(simulator.update_targets(targets.update()), simulator, label);
      if (step.transmitter)
        ok(simulator.update_platform(1, transmitter.trajectory()), simulator, label + ": tx");
      if (step.receiver)
        ok(simulator.update_platform(2, receiver.trajectory()), simulator, label + ": rx");
      if (step.steer)
        ok(simulator.update_beam(sim::AntennaSide::transmit, {0.1, 0.0}), simulator, label);
      const auto start = std::chrono::steady_clock::now();
      ok(simulator.execute(), simulator, label + ": execute");
      const double took = seconds_since(start);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      const detail::Route route = rebuild ? detail::Route::rebuilt : step.route;
      require(record.route == route,
              label + ": route " + std::to_string(static_cast<int>(record.route)) + " (" +
                  record.reason + "), expected " + std::to_string(static_cast<int>(route)));
      if (!rebuild && route == detail::Route::rebuilt)
        require(record.reason == step.reason, label + ": rebuilt because " + record.reason);
      require(record.collection_id == static_cast<std::int64_t>(k) + 1 &&
                  record.id_offset == kPulses * static_cast<std::int64_t>(k),
              label + ": collection ID or ID offset");
      std::printf("%s: %s in %.3f s\n",
                  label.c_str(),
                  record.route == detail::Route::prepared   ? "prepared"
                  : record.route == detail::Route::in_place ? "in place"
                                                            : "rebuilt",
                  took);
      dwells.push_back(typed_dwell(simulator));
    }
    return dwells;
  }

  void dwells() {
    const Geometry first = example_geometry("moving-receiver.yaml");
    std::vector<Step> steps;
    // The steps' geometry is where everything is at the dwell's epoch: the dwells follow each
    // other, 6.4 ms apart.
    const double length_s = static_cast<double>(kPulses) * (1.0 / kPrf);
    std::vector<Epoch> planned;
    for (std::int64_t k = 0; k < 5; ++k)
      planned.push_back(later(Epoch{kEpoch}, k * std::llround(length_s * 1e9)));
    const auto at = [&](std::int64_t k) {
      return first.advanced(
          static_cast<double>(planned[static_cast<std::size_t>(k)].gps_ns - kEpoch) * 1e-9);
    };
    // Targets come by update_targets only, so the first dwell is pending and rebuilt.
    steps.push_back({at(0),
                     true,
                     false,
                     false,
                     false,
                     detail::Route::rebuilt,
                     "the first dwell after setup() cannot be re-armed"});
    steps.push_back({at(1), true, false, true, false, detail::Route::in_place, ""});
    Geometry raised = at(2);
    raised.transmitter = {0.0, 0.0, 12.0};
    steps.push_back({raised, true, true, true, false, detail::Route::in_place, ""});
    Geometry dropped = at(3);
    dropped.transmitter = raised.transmitter;
    dropped.receiver_knots = false;
    steps.push_back({dropped,
                     true,
                     false,
                     true,
                     false,
                     detail::Route::rebuilt,
                     "the receiver platform gained or lost its trajectory"});
    Geometry steered = at(4);
    steered.transmitter = raised.transmitter;
    steered.receiver_knots = false;
    steps.push_back(
        {steered, true, false, false, true, detail::Route::rebuilt, "the beam changed"});
    // The transmitter keeps the knots of the step that last set them (setup or dwell 2), which
    // cover every later dwell.
    std::vector<Epoch> starts, rebuilt_starts;
    const std::vector<Dwell> typed = run_steps(first, steps, false, starts);
    for (std::size_t k = 0; k < starts.size(); ++k)
      require(starts[k].gps_ns == planned[k].gps_ns, "dwell " + std::to_string(k) + " start");
    const std::vector<Dwell> rebuilt = run_steps(first, steps, true, rebuilt_starts);
    for (std::size_t k = 0; k < typed.size(); ++k) {
      const std::string label = "dwell " + std::to_string(k);
      const auto offset = static_cast<std::int64_t>(k) * kPulses;
      const Example configured = example(
          label,
          scenario_text(steps[k].geometry, starts[k], static_cast<std::int64_t>(k) + 1, offset));
      const Comparison comparison = compare(typed[k], run_example(configured, kEpoch));
      require_agreement(comparison, label + " against the scenario configured for it");
      require(comparison.agreement == Agreement::bytes, label + " is not byte for byte");
      same(rebuilt[k], typed[k], label + " rebuilt against in place");
    }
    // Negative control: dwell 2 against its scenario with the transmitter left at (0, 0, 10).
    Geometry unmoved = steps[2].geometry;
    unmoved.transmitter = first.transmitter;
    require(compare(typed[2],
                    run_example(example("dwell 2, transmitter not moved",
                                        scenario_text(unmoved, starts[2], 3, 2 * kPulses)),
                                kEpoch))
                    .agreement == Agreement::none,
            "dwell 2 does not show the transmitter's new knots");
    // No complex sample value of a dwell occurs in an earlier one.
    std::set<std::uint64_t> earlier;
    for (std::size_t k = 0; k < typed.size(); ++k) {
      const std::size_t values = typed[k].iq.size() / 8;
      std::size_t repeated = 0;
      for (std::size_t i = 0; i < values; ++i) {
        std::uint64_t value = 0;
        std::memcpy(&value, typed[k].iq.data() + 8 * i, 8);
        repeated += earlier.count(value);
      }
      require(typed[k].noise_power > 0 && repeated == 0,
              std::to_string(repeated) + " sample values of dwell " + std::to_string(k) +
                  " occur in an earlier dwell");
      for (std::size_t i = 0; i < values; ++i) {
        std::uint64_t value = 0;
        std::memcpy(&value, typed[k].iq.data() + 8 * i, 8);
        earlier.insert(value);
      }
    }
    std::printf("%zu dwells equal their scenarios; none repeats a sample value\n", typed.size());
  }

  // ------------------------------------------------------------------------------------------
  // bistatic.updates

  // The static-receiver geometry with Gaussian analytic antennas and its targets on two knots
  // 1 s apart, so a steered beam changes the echoes and no dwell needs new target knots.
  sim::AntennaPattern gaussian() {
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::analytic;
    pattern.family = sim::PatternFamily::gaussian;
    pattern.az_beamwidth_rad = 1.0;
    pattern.el_beamwidth_rad = 1.0;
    pattern.power_gain = 1000.0;
    return pattern;
  }

  Quat azimuth(double angle_rad) {
    return {std::cos(angle_rad / 2), 0, 0, std::sin(angle_rad / 2)};
  }

  // The first dwell of `config` with the targets `targets` after `updates`.
  Dwell first_dwell(const sim::SimulatorConfig& config,
                    const TargetKnots& targets,
                    const std::function<void(Simulator&)>& updates = {}) {
    return run_simulator(config, [&](Simulator& simulator) {
      ok(simulator.update_targets(targets.update()), simulator, "update_targets");
      if (updates) updates(simulator);
    });
  }

  void beams(bool bistatic) {
    const std::string geometry_name = bistatic ? "bistatic" : "monostatic";
    const Geometry geometry = example_geometry("static-receiver.yaml");
    const Bistatic setup(geometry);
    const TargetKnots targets(geometry, Epoch{kEpoch}, true);
    sim::SimulatorConfig base = setup.config();
    if (!bistatic) base.platforms = {};
    base.antenna.transmit = base.antenna.receive = gaussian();
    const double angle = 0.3;
    for (const sim::AntennaSide side : {sim::AntennaSide::transmit, sim::AntennaSide::receive}) {
      const std::string label =
          geometry_name + (side == sim::AntennaSide::transmit ? " transmit" : " receive");
      sim::SimulatorConfig mounted = base;
      (side == sim::AntennaSide::transmit ? mounted.antenna.transmit : mounted.antenna.receive)
          .pattern_to_body = azimuth(angle);
      const Dwell steered = first_dwell(base, targets, [&](Simulator& simulator) {
        ok(simulator.update_beam(side, {angle, 0.0}), simulator, label + ": update_beam");
      });
      same(steered, first_dwell(mounted, targets), label + ": steered against mounted");
      require(steered.iq != first_dwell(base, targets).iq, label + ": the steer changed nothing");
    }
    // The one-argument call steers both sides alike, and replaces a pending sided update.
    sim::SimulatorConfig both = base;
    both.antenna.transmit.pattern_to_body = both.antenna.receive.pattern_to_body = azimuth(angle);
    const Dwell alike = first_dwell(base, targets, [&](Simulator& simulator) {
      ok(simulator.update_beam(sim::AntennaSide::transmit, {0.5, 0.0}), simulator, "sided");
      ok(simulator.update_beam({angle, 0.0}), simulator, "update_beam");
    });
    same(alike, first_dwell(both, targets), geometry_name + ": both sides against mounted");
    same(alike,
         first_dwell(base,
                     targets,
                     [&](Simulator& simulator) {
                       ok(simulator.update_beam(sim::AntennaSide::transmit, {angle, 0.0}),
                          simulator,
                          "transmit");
                       ok(simulator.update_beam(sim::AntennaSide::receive, {angle, 0.0}),
                          simulator,
                          "receive");
                     }),
         geometry_name + ": the one-argument call against two sided calls");
    // It differs from one side steered.
    sim::SimulatorConfig one_side = base;
    one_side.antenna.transmit.pattern_to_body = azimuth(angle);
    require(alike.iq != first_dwell(one_side, targets).iq,
            geometry_name + ": both sides steered equal one side steered");
    // A sided call after the one-argument call replaces that side only.
    sim::SimulatorConfig mixed = base;
    mixed.antenna.transmit.pattern_to_body = azimuth(0.5);
    mixed.antenna.receive.pattern_to_body = azimuth(angle);
    same(first_dwell(base,
                     targets,
                     [&](Simulator& simulator) {
                       ok(simulator.update_beam({angle, 0.0}), simulator, "update_beam");
                       ok(simulator.update_beam(sim::AntennaSide::transmit, {0.5, 0.0}),
                          simulator,
                          "sided");
                     }),
         first_dwell(mixed, targets),
         geometry_name + ": a sided call after the one-argument call");
    std::printf(
        "%s: update_beam(side) equals the steered mounting, both sides alike the "
        "one-argument call\n",
        geometry_name.c_str());
  }

  void updates() {
    beams(true);
    beams(false);

    // update_beam's refusals: a side that is not an enumerator, a non-finite angle.
    const Geometry geometry = example_geometry("static-receiver.yaml");
    const Bistatic setup(geometry);
    const TargetKnots targets(geometry, Epoch{kEpoch}, true);
    Simulator simulator;
    expect(simulator.update_platform(2, setup.receiver.trajectory()),
           StatusCode::invalid_argument,
           simulator,
           "",
           "update_platform(entity_id) before setup");
    expect(simulator.update_beam(sim::AntennaSide::receive, {}),
           StatusCode::invalid_argument,
           simulator,
           "",
           "update_beam(side) before setup");
    sim::SimulatorConfig analytic = setup.config();
    analytic.antenna.transmit = analytic.antenna.receive = gaussian();
    ok(simulator.setup(analytic), simulator, "setup");
    ok(simulator.update_targets(targets.update()), simulator, "update_targets");
    expect(simulator.update_beam(static_cast<sim::AntennaSide>(7), {}),
           StatusCode::invalid_argument,
           simulator,
           "side",
           "a side that is not an enumerator");
    expect(simulator.update_beam(sim::AntennaSide::receive,
                                 {std::numeric_limits<double>::quiet_NaN(), 0.0}),
           StatusCode::invalid_argument,
           simulator,
           "beam.receive.azimuth_rad",
           "a non-finite azimuth");
    expect(simulator.update_beam(sim::AntennaSide::transmit,
                                 {0.0, std::numeric_limits<double>::infinity()}),
           StatusCode::invalid_argument,
           simulator,
           "beam.transmit.elevation_rad",
           "a non-finite elevation");

    // update_platform in the bistatic geometry.
    expect(simulator.update_platform(setup.receiver.trajectory()),
           StatusCode::invalid_argument,
           simulator,
           "platform",
           "the one-argument update_platform with two platforms");
    expect(simulator.update_platform(3, setup.receiver.trajectory()),
           StatusCode::invalid_argument,
           simulator,
           "entity_id",
           "an unknown entity");
    const std::vector<double> backwards{1.0, 0.0};
    sim::PlatformTrajectory bad = setup.receiver.trajectory();
    bad.times.times_s = backwards;
    expect(simulator.update_platform(2, bad),
           StatusCode::invalid_argument,
           simulator,
           "platforms[1].trajectory.times.times_s[1]",
           "knot times that decrease");

    // The tilt rule through a pending update: refused at execute() with the update pending and
    // the last dwell kept, then an azimuth-only steer (and an elevation of -0.0) runs.
    ok(simulator.execute(), simulator, "dwell 0");
    Epoch start{};
    ok(simulator.dwell_start(start), simulator, "dwell_start");
    ok(simulator.update_beam(sim::AntennaSide::receive, {0.2, 0.1}), simulator, "elevation");
    for (int attempt = 0; attempt < 2; ++attempt)
      expect(simulator.execute(),
             StatusCode::not_supported,
             simulator,
             "beam.receive.elevation_rad",
             "a pending elevation steer, attempt " + std::to_string(attempt));
    Epoch kept{};
    ok(simulator.dwell_start(kept), simulator, "dwell_start after the refusal");
    require(kept.gps_ns == start.gps_ns, "a refused execute() changed the last dwell");
    ok(simulator.update_beam({0.0, 0.1}), simulator, "elevation on both sides");
    expect(simulator.execute(),
           StatusCode::not_supported,
           simulator,
           "beam.elevation_rad",
           "a pending elevation steer of both sides by the one-argument call");
    // A sided call replaces the transmit side's beam: the transmit refusal names its field
    // again, and the receive side, still the one-argument call's, names "beam.".
    ok(simulator.update_beam(sim::AntennaSide::transmit, {0.0, 0.2}), simulator, "transmit");
    expect(simulator.execute(),
           StatusCode::not_supported,
           simulator,
           "beam.transmit.elevation_rad",
           "a sided elevation steer after the one-argument call");
    ok(simulator.update_beam(sim::AntennaSide::transmit, {0.0, 0.0}), simulator, "transmit level");
    expect(simulator.execute(),
           StatusCode::not_supported,
           simulator,
           "beam.elevation_rad",
           "the receive side's elevation from the one-argument call");
    ok(simulator.update_beam(sim::AntennaSide::transmit, {0.0, 0.0}), simulator, "transmit");
    ok(simulator.update_beam(sim::AntennaSide::receive, {0.2, -0.0}), simulator, "azimuth only");
    ok(simulator.execute(), simulator, "dwell 1, steered in azimuth");
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record) && record.reason == "the beam changed",
            "dwell 1 was not rebuilt for the beam: " + record.reason);

    // The tilt rule at setup(): a pitched mounting in the bistatic geometry, accepted in the
    // monostatic one; a mounting that only turns about z, steered in azimuth, runs.
    sim::SimulatorConfig pitched = analytic;
    pitched.antenna.receive.pattern_to_body = {std::cos(0.1), 0.0, std::sin(0.1), 0.0};
    Simulator refused;
    expect(refused.setup(pitched),
           StatusCode::not_supported,
           refused,
           "antenna.receive.pattern_to_body",
           "a pitched analytic pattern");
    pitched.platforms = {};
    ok(refused.setup(pitched), refused, "a pitched analytic pattern in the monostatic geometry");
    sim::SimulatorConfig turned = analytic;
    turned.antenna.transmit.pattern_to_body = azimuth(0.4);
    Simulator yawed;
    ok(yawed.setup(turned), yawed, "a mounting about z");
    ok(yawed.update_targets(targets.update()), yawed, "update_targets");
    ok(yawed.update_beam(sim::AntennaSide::transmit, {-0.2, 0.0}), yawed, "steered about z");
    ok(yawed.execute(), yawed, "a mounting about z steered in azimuth");

    // update_platform(entity_id, ...) for the monostatic platform equals the one-argument call.
    Base base;
    std::vector<Vec3> shifted(base.platform_position);
    for (Vec3& row : shifted) row[1] += 1.0;
    sim::PlatformTrajectory path = base.platforms.front().trajectory;
    path.position_m = shifted;
    std::map<bool, Dwell> one_argument;
    for (const bool named : {false, true}) {
      for (const bool listed : {true, false}) {
        sim::SimulatorConfig config = base.config();
        if (!listed) config.platforms = {};
        const std::string label =
            std::string(named ? "update_platform(1, ...)" : "update_platform(...)") +
            (listed ? ", platform listed" : ", no platform listed");
        Simulator mono;
        ok(mono.setup(config), mono, label + ": setup");
        ok(mono.update_targets(base.targets()), mono, label + ": targets");
        ok(mono.execute(), mono, label + ": dwell 0");
        expect(mono.update_platform(2, path),
               StatusCode::invalid_argument,
               mono,
               "entity_id",
               label + ": an unknown entity");
        ok(named ? mono.update_platform(1, path) : mono.update_platform(path), mono, label);
        ok(mono.execute(), mono, label + ": dwell 1");
        const Dwell dwell = typed_dwell(mono);
        if (!named)
          one_argument[listed] = dwell;
        else
          same(dwell, one_argument[listed], label + " against the one-argument call");
      }
    }
    std::printf(
        "update_platform(1, ...) equals the one-argument call in the monostatic geometry\n");
  }

  // ------------------------------------------------------------------------------------------
  // bistatic.coverage

  void coverage() {
    const Geometry geometry = example_geometry("static-receiver.yaml");
    const TargetKnots targets(geometry, Epoch{kEpoch}, true);
    for (const bool swapped : {false, true}) {
      const Bistatic setup(geometry, Epoch{kEpoch}, swapped);
      Simulator simulator;
      ok(simulator.setup(setup.config()), simulator, "setup");
      ok(simulator.update_targets(targets.update()), simulator, "update_targets");
      std::int64_t dwells = 0;
      for (const std::int64_t entity : {1, 2}) {
        const std::size_t index = (entity == 1) != swapped ? 0 : 1;
        const std::string path = "platforms[" + std::to_string(index) + "].trajectory.times";
        const Vec3& at = entity == 1 ? geometry.transmitter : geometry.receiver;
        const std::string label =
            (entity == 1 ? "transmitter" : "receiver") + std::string(swapped ? " (swapped)" : "");
        sim::NextDwell next;
        ok(simulator.next_dwell(next), simulator, label + ": next_dwell");
        // One nanosecond late at the start, one early at the end: refused, nothing changes.
        for (const std::int64_t shift : {std::int64_t{1}, std::int64_t{-1}}) {
          const Knots knots =
              Knots::fixed(later(next.start, shift), at, next.first_query_s, next.last_query_s);
          ok(simulator.update_platform(entity, knots.trajectory()), simulator, label);
          expect(simulator.execute(),
                 StatusCode::invalid_argument,
                 simulator,
                 path.c_str(),
                 label + " knots shifted by " + std::to_string(shift) + " ns");
          sim::NextDwell again;
          ok(simulator.next_dwell(again), simulator, label + ": next_dwell after the refusal");
          require(again.start.gps_ns == next.start.gps_ns, label + ": the refusal moved the dwell");
        }
        // Exactly at the queried instants: accepted.
        const Knots exact = Knots::fixed(next.start, at, next.first_query_s, next.last_query_s);
        ok(simulator.update_platform(entity, exact.trajectory()), simulator, label + ": exact");
        ok(simulator.execute(), simulator, label + ": knots at the queried instants");
        ++dwells;
        // The next dwell needs knots again: back to wide ones.
        const Knots wide = Knots::fixed(Epoch{kEpoch}, at);
        ok(simulator.update_platform(entity, wide.trajectory()), simulator, label + ": wide");
      }
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record) && record.collection_id == dwells,
              "the refusals changed the dwell count");
    }
    std::printf("coverage of both platforms: one nanosecond short refused, exact accepted\n");
  }

  // ------------------------------------------------------------------------------------------
  // bistatic.refusals

  void refusals() {
    const Geometry geometry = example_geometry("static-receiver.yaml");
    const Bistatic setup(geometry);
    const TargetKnots targets(geometry, Epoch{kEpoch}, true);
    Simulator simulator;
    ok(simulator.setup(setup.config()), simulator, "setup");
    ok(simulator.update_targets(targets.update()), simulator, "update_targets");
    ok(simulator.execute(), simulator, "dwell 0");
    std::int64_t dwells = 1;
    // Each refused setup() leaves the Simulator running its dwells.
    const auto refused = [&](const sim::SimulatorConfig& config,
                             StatusCode code,
                             const char* path,
                             const std::string& label) {
      expect(simulator.setup(config), code, simulator, path, label);
      ok(simulator.execute(), simulator, label + ": the next dwell");
      ++dwells;
    };
    using Role = sim::PlatformRole;
    const sim::Platform tx = setup.platforms[0], rx = setup.platforms[1];
    const auto with = [&](std::initializer_list<sim::Platform> list) {
      return std::vector<sim::Platform>(list);
    };
    const auto role = [](sim::Platform value, Role r, std::int64_t entity) {
      value.role = r;
      value.entity_id = entity;
      return value;
    };
    struct Roles {
      std::vector<sim::Platform> platforms;
      StatusCode code;
      const char* path;
      const char* label;
    };
    const std::vector<Roles> roles{
        {with({tx}), StatusCode::invalid_argument, "platforms[0].role", "a lone transmitter"},
        {with({rx}), StatusCode::invalid_argument, "platforms[0].role", "a lone receiver"},
        {with({role(tx, Role::monostatic, 1), role(rx, Role::monostatic, 2)}),
         StatusCode::invalid_argument,
         "platforms[0].role",
         "two monostatic platforms"},
        {with({role(tx, Role::monostatic, 1), rx}),
         StatusCode::invalid_argument,
         "platforms[0].role",
         "monostatic with a receiver"},
        {with({tx, role(rx, Role::monostatic, 2)}),
         StatusCode::invalid_argument,
         "platforms[1].role",
         "a transmitter with a monostatic platform"},
        {with({tx, role(rx, Role::transmitter, 2)}),
         StatusCode::invalid_argument,
         "platforms[1].role",
         "two transmitters"},
        {with({role(tx, Role::receiver, 1), rx}),
         StatusCode::invalid_argument,
         "platforms[1].role",
         "two receivers"},
        {with({tx, role(rx, static_cast<Role>(9), 2)}),
         StatusCode::invalid_argument,
         "platforms[1].role",
         "a role that is not an enumerator"},
        {with({tx, role(rx, Role::receiver, 1)}),
         StatusCode::invalid_argument,
         "platforms[1].entity_id",
         "a repeated entity ID"},
        {with({tx, role(rx, Role::receiver, 0)}),
         StatusCode::invalid_argument,
         "platforms[1].entity_id",
         "entity ID 0"},
        {with({tx, rx, role(rx, Role::receiver, 3)}),
         StatusCode::not_supported,
         "platforms",
         "three platforms"}};
    for (const Roles& r : roles) {
      sim::SimulatorConfig config = setup.config();
      config.platforms = r.platforms;
      refused(config, r.code, r.path, r.label);
    }

    // What the bistatic geometry does not support.
    sim::SimulatorConfig config = setup.config();
    config.mode = sim::Mode::sar;
    refused(config, StatusCode::not_supported, "mode", "bistatic SAR");
    config = setup.config();
    config.mode = sim::Mode::fmcw;
    config.ramp.duration_s = 50.0e-6;
    config.ramp.slope_hz_per_s = 1.0e12;
    refused(config, StatusCode::not_supported, "mode", "bistatic FMCW");
    config = setup.config();
    config.antenna.transmit.type = sim::AntennaType::polarized;
    config.antenna.transmit.family = sim::PatternFamily::isotropic;
    config.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
    refused(config, StatusCode::not_supported, "antenna.transmit.type", "a polarized antenna");
    const std::vector<double> axis{-1.0, 1.0};
    const std::vector<std::array<double, 2>> field(4, {1.0, 0.0}), none(4, {0.0, 0.0});
    config = setup.config();
    config.antenna.receive.type = sim::AntennaType::table;
    config.antenna.receive.table = {1.0e10, axis, axis, field, none, {0.0, 0.0}, {0.0, 0.0}};
    config.antenna.nominal_rx_jones = {{{1.0, 0.0}, {0.0, 0.0}}};
    refused(config, StatusCode::not_supported, "antenna.receive.type", "a table antenna");
    config = setup.config();
    config.receiver.stc = sim::Stc{.range_m = 1000.0};
    refused(config, StatusCode::not_supported, "receiver.stc", "STC");

    // The direct path with both platforms standing still on one point: without an array, and
    // with a receive offset on the transmit offset; apart, it runs.
    Geometry together = geometry;
    together.direct_path = true;
    together.receiver = together.transmitter;
    const Bistatic coincident(together);
    refused(coincident.config(),
            StatusCode::invalid_argument,
            "advanced.synthesis.direct_path",
            "the direct path between platforms on one point");
    const std::vector<Vec3> offsets{{0.0, 1.0, 0.0}, {0.5, 0.0, 0.0}};
    config = coincident.config();
    config.antenna.array = sim::ReceiveArray{offsets, Vec3{0.5, 0.0, 0.0}, {}};
    refused(config,
            StatusCode::invalid_argument,
            "advanced.synthesis.direct_path",
            "the direct path with a receive offset on the transmit offset");
    // Static at the origin without knots: the same point.
    std::vector<sim::Platform> origin{role(tx, Role::transmitter, 1), role(rx, Role::receiver, 2)};
    origin[0].trajectory = {};
    origin[1].trajectory = {};
    config = coincident.config();
    config.platforms = origin;
    refused(config,
            StatusCode::invalid_argument,
            "advanced.synthesis.direct_path",
            "the direct path between platforms static at the origin");
    // Both platforms on knots at one point, the receiver's attitude changing between its
    // knots: without offsets the attitude moves no phase center.
    const Quat yaw{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};
    Knots turning = coincident.receiver;
    turning.attitude = {{1.0, 0.0, 0.0, 0.0}, yaw};
    std::vector<sim::Platform> pair{platform(Role::transmitter, 1, coincident.transmitter),
                                    platform(Role::receiver, 2, turning)};
    config = coincident.config();
    config.platforms = pair;
    refused(config,
            StatusCode::invalid_argument,
            "advanced.synthesis.direct_path",
            "the direct path at one point with the receiver's attitude changing");
    // Both platforms moving on the same trajectory: without offsets, and with a receive offset
    // on the transmit offset; with the offsets apart, it runs.
    const Knots line = Knots::line(Epoch{kEpoch}, geometry.transmitter, {20.0, 5.0, 0.0});
    pair = {platform(Role::transmitter, 1, line), platform(Role::receiver, 2, line)};
    config = coincident.config();
    config.platforms = pair;
    refused(config,
            StatusCode::invalid_argument,
            "advanced.synthesis.direct_path",
            "the direct path on one moving trajectory");
    config.antenna.array = sim::ReceiveArray{offsets, Vec3{0.5, 0.0, 0.0}, {}};
    refused(config,
            StatusCode::invalid_argument,
            "advanced.synthesis.direct_path",
            "the direct path on one moving trajectory with a receive offset on the transmit one");
    config.antenna.array = sim::ReceiveArray{offsets, Vec3{0.25, 0.0, 0.0}, {}};
    {
      Simulator together_apart;
      ok(together_apart.setup(config), together_apart, "one moving trajectory, offsets apart");
      ok(together_apart.update_targets(targets.update()), together_apart, "update_targets");
      ok(together_apart.execute(), together_apart, "one moving trajectory, offsets apart, runs");
    }
    // Both platforms on one moving motion model (or two equal linear models): without offsets,
    // and with a receive offset on the transmit offset; with the offsets apart, it runs.
    {
      sim::MotionModel moving;
      moving.position_m = geometry.transmitter;
      moving.velocity_m_s = {20.0, 5.0, 0.0};
      const std::vector<sim::MotionModel> one{moving}, two{moving, moving};
      std::vector<sim::Platform> riding{role(tx, Role::transmitter, 1),
                                        role(rx, Role::receiver, 2)};
      riding[0].trajectory = riding[1].trajectory = {};
      riding[0].motion = riding[1].motion = 0;
      config = coincident.config();
      config.platforms = riding;
      config.motions = one;
      refused(config,
              StatusCode::invalid_argument,
              "advanced.synthesis.direct_path",
              "the direct path on one moving motion model");
      riding[1].motion = 1;
      config.platforms = riding;
      config.motions = two;
      refused(config,
              StatusCode::invalid_argument,
              "advanced.synthesis.direct_path",
              "the direct path on two equal moving linear models");
      config.antenna.array = sim::ReceiveArray{offsets, Vec3{0.5, 0.0, 0.0}, {}};
      refused(config,
              StatusCode::invalid_argument,
              "advanced.synthesis.direct_path",
              "the direct path on equal models with a receive offset on the transmit one");
      config.antenna.array = sim::ReceiveArray{offsets, Vec3{0.25, 0.0, 0.0}, {}};
      Simulator model_apart;
      ok(model_apart.setup(config), model_apart, "equal models, offsets apart");
      ok(model_apart.update_targets(targets.update()), model_apart, "update_targets");
      ok(model_apart.execute(), model_apart, "equal models, offsets apart, runs");
    }
    config = coincident.config();
    config.antenna.array = sim::ReceiveArray{offsets, Vec3{0.25, 0.0, 0.0}, {}};
    Simulator apart;
    ok(apart.setup(config), apart, "the direct path with the offsets apart");
    ok(apart.update_targets(targets.update()), apart, "update_targets");
    ok(apart.execute(), apart, "the direct path with the offsets apart runs");

    // STC through a pending update_receiver: refused at execute(), kept pending.
    sim::Receiver stc = setup.config().receiver;
    stc.stc = sim::Stc{.range_m = 1000.0};
    if (detail::receiver_hardware_available()) {
      ok(simulator.update_receiver(stc), simulator, "update_receiver with STC");
      expect(simulator.execute(), StatusCode::not_supported, simulator, "receiver.stc", "STC");
      ok(simulator.update_receiver(setup.config().receiver), simulator, "update_receiver back");
    } else {
      std::printf("SKIPPED (receiver hardware effects not built): STC through update_receiver\n");
    }
    ok(simulator.execute(), simulator, "the dwell after the refusals");
    ++dwells;
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record) && record.collection_id == dwells,
            "the refusals changed the dwell count");

    // The content rule: the first present content that does not support the geometry is named.
    const detail::ContentRule rules[] = {{true, true, "targets"},
                                         {false, false, "absent"},
                                         {true, false, "clutter"},
                                         {true, false, "terrain"}};
    const char* named = detail::refused_in_bistatic(rules);
    require(named != nullptr && std::string(named) == "clutter",
            "refused_in_bistatic does not name the first content without bistatic support");
    require(detail::refused_in_bistatic(std::span(rules, 2)) == nullptr,
            "refused_in_bistatic refuses supported or absent content");
    detail::ConfigData data;
    config::Error error{};
    require(is_ok(detail::own_config(setup.config(), data, error)), "own_config");
    require(data.receiver_platform && detail::bistatic_content_refusal(data) == nullptr,
            "point targets are refused in the bistatic geometry");
    std::printf("the bistatic refusals hold with their codes and paths\n");
  }

  // ------------------------------------------------------------------------------------------
  // bistatic.variants

  // `timeline`'s timing block in the reduced pipeline of `example` edited by `edit`.
  void edit_timing(Example& example, const std::function<void(ParamTree&)>& edit) {
    ParamTree models = *example.pipeline.find("models");
    ParamTree timeline = *models.find("timeline");
    ParamTree params = *timeline.find("params");
    ParamTree timing = *params.find("timing");
    edit(timing);
    params.set("timing", timing);
    timeline.set("params", params);
    models.set("timeline", timeline);
    example.pipeline.set("models", models);
  }

  void variants() {
    const Geometry geometry = example_geometry("static-receiver.yaml");
    // Jitter and a staggered PRI: the dwell starts 1 ms after the knots' reference, so the
    // knots (from 0 s) cover the earliest jittered pulse; the scenario's timeline is edited as
    // the Simulator edits it (the scenario has no jitter or staggered keys).
    {
      const Epoch start{kEpoch + 1000000};
      const Bistatic setup(geometry);
      const TargetKnots targets(geometry, Epoch{kEpoch}, true);
      const std::vector<double> pattern{1.0e-4, 1.25e-4};
      for (const bool staggered : {false, true}) {
        const std::string label = staggered ? "a staggered PRI" : "jitter";
        sim::SimulatorConfig config = setup.config();
        config.epoch = start;
        if (staggered) {
          config.timing.prf_hz = 0;
          config.timing.pri_pattern_s = pattern;
        } else {
          config.timing.jitter_bound_s = 2.0e-6;
          config.timing.jitter_seed = 9;
        }
        const Dwell dwell = run_simulator(config, [&](Simulator& simulator) {
          ok(simulator.update_targets(targets.update()), simulator, label + ": targets");
        });
        Example reference = example(label, scenario_text(geometry.advanced(1.0e-3), start));
        edit_timing(reference, [&](ParamTree& timing) {
          if (staggered) {
            ParamTree edited = ParamTree::object();
            for (const auto& [key, value] : timing.entries())
              if (key != "prf_hz") edited.set(key, value);
            edited.set("mode", "staggered_pri");
            ParamTree list = ParamTree::list();
            for (const double pri : pattern) list.push(pri);
            edited.set("pri_pattern_s", list);
            timing = edited;
          } else {
            timing.set("jitter_bound_s", 2.0e-6);
            timing.set("jitter_seed", std::int64_t{9});
          }
        });
        require_agreement(compare(dwell, run_example(reference, start.gps_ns)),
                          "bistatic with " + label + " against its scenario");
      }
    }
    // A receive array under a receiver attitude (a yaw), static: against the scenario with the
    // receiver's attitude and the array.
    const Quat yaw{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};
    const std::vector<Vec3> rx{{0.0, 0.0, 0.0},
                               {0.0, 0.015, 0.0},
                               {0.0, 0.03, 0.0},
                               {0.0, 0.045, 0.0}};
    {
      Bistatic setup(geometry);
      setup.receiver.attitude = {yaw, yaw};
      setup.platforms[1] = platform(sim::PlatformRole::receiver, 2, setup.receiver);
      const TargetKnots targets(geometry, Epoch{kEpoch});
      sim::SimulatorConfig config = setup.config();
      config.antenna.array = sim::ReceiveArray{rx, std::nullopt, {}};
      const Dwell dwell = run_simulator(config, [&](Simulator& simulator) {
        ok(simulator.update_targets(targets.update()), simulator, "array: targets");
      });
      std::string text = scenario_text(geometry, Epoch{kEpoch});
      const std::string site = "  rx_site: {position_m: [";
      const std::size_t at = text.find(site);
      require(at != std::string::npos, "the scenario has no rx_site");
      const std::size_t close = text.find("]}", at);
      text.insert(close + 1,
                  ", attitude: [" + real(yaw[0]) + ", " + real(yaw[1]) + ", " + real(yaw[2]) +
                      ", " + real(yaw[3]) + "]");
      const std::string waveform = "  waveform:";
      text.insert(text.find(waveform), "  array:\n    rx_offsets_body_m: " + list3(rx) + "\n");
      const Comparison comparison =
          compare(dwell, run_example(example("array under a receiver attitude", text)));
      require_agreement(comparison,
                        "a receive array under a receiver attitude against its scenario");
      require(comparison.agreement == Agreement::bytes,
              "a receive array under a receiver attitude is not byte for byte");
    }
    // A receiver update that adds attitudes and velocities to knots that had none: as the code
    // routes it (asserted), and equal to the same dwell with every dwell rebuilt.
    {
      Bistatic setup(geometry);
      setup.receiver.velocity.clear();
      setup.platforms[1] = platform(sim::PlatformRole::receiver, 2, setup.receiver);
      Knots turned = setup.receiver;
      turned.velocity = {{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
      turned.attitude = {yaw, yaw};
      const TargetKnots targets(geometry, Epoch{kEpoch}, true);
      sim::SimulatorConfig config = setup.config();
      config.antenna.array = sim::ReceiveArray{rx, std::nullopt, {}};
      std::vector<Dwell> dwells;
      std::string route;
      for (const bool rebuild : {false, true}) {
        Simulator simulator;
        ok(simulator.setup(config), simulator, "attitudes: setup");
        ok(simulator.update_targets(targets.update()), simulator, "attitudes: targets");
        if (rebuild) require(detail::set_probe(simulator, {.force_rebuild = true}), "set_probe");
        ok(simulator.execute(), simulator, "attitudes: dwell 0");
        const Dwell before = typed_dwell(simulator);
        ok(simulator.update_platform(2, turned.trajectory()), simulator, "attitudes: update");
        ok(simulator.execute(), simulator, "attitudes: dwell 1");
        detail::DwellRecord record;
        require(detail::dwell_record(simulator, record), "dwell_record");
        if (!rebuild) {
          require(record.route == detail::Route::in_place,
                  "a receiver update adding attitudes and velocities was not applied in place (" +
                      record.reason + ")");
          route = "in place";
        }
        dwells.push_back(typed_dwell(simulator));
        require(dwells.back().iq != before.iq, "the receiver's attitude changed nothing");
      }
      same(dwells[0], dwells[1], "a receiver update adding attitudes, in place against rebuilt");
      std::printf(
          "a receiver update adding attitudes and velocities runs %s and equals the "
          "rebuilt dwell\n",
          route.c_str());
    }
  }

  // ------------------------------------------------------------------------------------------
  // bistatic.initial

  void initial() {
    {
      const std::string text =
          read_file(repository_path(std::string(kDirectory) + "moving-receiver.yaml"));
      const Geometry geometry = read_geometry(text);
      const Bistatic typed(geometry);
      const TargetKnots targets(geometry, Epoch{kEpoch});
      sim::SimulatorConfig config = typed.config();
      config.targets = targets.update();
      const Dwell given = initial_agrees(config, "moving-receiver");
      signal_present(given, "moving-receiver");
      const Comparison comparison =
          compare(given, run_example(example("moving-receiver.yaml", text)));
      require_agreement(comparison, "moving-receiver from the configuration against the example");
      require(comparison.agreement == Agreement::bytes,
              "moving-receiver from the configuration is not byte for byte the example's");
    }
    // Separate transmit and receive beams.
    const Geometry geometry = example_geometry("static-receiver.yaml");
    const Bistatic setup(geometry);
    const TargetKnots targets(geometry, Epoch{kEpoch}, true);
    sim::SimulatorConfig base = setup.config();
    base.antenna.transmit = base.antenna.receive = gaussian();
    sim::SimulatorConfig config = base;
    config.targets = targets.update();
    config.beam = {{0.3, 0.0}, {-0.2, 0.0}};
    const Dwell given = initial_agrees(config, "separate beams");
    sim::SimulatorConfig mounted = base;
    mounted.antenna.transmit.pattern_to_body = azimuth(0.3);
    mounted.antenna.receive.pattern_to_body = azimuth(-0.2);
    same(given, first_dwell(mounted, targets), "separate beams against the mounted patterns");
    require(given.iq != first_dwell(base, targets).iq, "the configuration's beams changed nothing");

    // A later update_beam replaces the configuration's beam of that side.
    Simulator updated;
    ok(updated.setup(config), updated, "setup with beams");
    ok(updated.execute(), updated, "dwell 0");
    ok(updated.update_beam(sim::AntennaSide::receive, {0.1, 0.0}), updated, "update_beam");
    ok(updated.execute(), updated, "dwell 1");
    expect_route(updated, detail::Route::rebuilt, "the beam changed", "dwell 1 after update_beam");
    sim::SimulatorConfig replaced = config;
    replaced.beam.receive = {0.1, 0.0};
    Simulator given_beam;
    ok(given_beam.setup(replaced), given_beam, "setup with the replacing beam");
    ok(given_beam.execute(), given_beam, "dwell 0");
    ok(given_beam.execute(), given_beam, "dwell 1");
    expect_route(given_beam, detail::Route::in_place, "", "dwell 1 of the replacing beam");
    same(typed_dwell(updated),
         typed_dwell(given_beam),
         "update_beam after a configuration beam against the configuration with that beam");

    // The bistatic tilt rule on a configuration beam, at setup().
    Simulator simulator;
    for (const auto& [beams, path] :
         {std::pair<sim::Beams, const char*>{{{0.0, 0.0}, {0.2, 0.1}},
                                             "beam.receive.elevation_rad"},
          std::pair<sim::Beams, const char*>{{{0.0, 0.2}, {0.0, 0.0}},
                                             "beam.transmit.elevation_rad"}}) {
      sim::SimulatorConfig tilted = config;
      tilted.beam = beams;
      expect(simulator.setup(tilted), StatusCode::not_supported, simulator, path, path);
      ok(simulator.setup(config), simulator, std::string(path) + ": setup after the refusal");
      ok(simulator.execute(), simulator, std::string(path) + ": a dwell after the refusal");
    }
    std::printf(
        "initial: targets and separate beams in the configuration run the prepared "
        "pipeline; a tilted configuration beam is refused by setup()\n");
  }

  const std::map<std::string, std::function<void()>> kChecks{{"bistatic.example", examples},
                                                             {"bistatic.initial", initial},
                                                             {"bistatic.variants", variants},
                                                             {"bistatic.dwells", dwells},
                                                             {"bistatic.updates", updates},
                                                             {"bistatic.coverage", coverage},
                                                             {"bistatic.refusals", refusals}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

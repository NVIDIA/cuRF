// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief curf::Simulator in the FMCW mode (sawtooth and triangle ramps, TDM-MIMO): the
 * repository's FMCW examples against the Simulator, sweep variants, several dwells and their
 * identity, the dwell timing and knot coverage, every update call, the refusals, pulse_info()
 * in pulse-Doppler, and the cost of a dwell.
 *
 * Each check is one CTest (simulator.fmcw.<check>), selected by its name on the command line:
 * - fmcw.example: examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml and
 *   examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml expanded and reduced to
 * their simulation stages (example.hpp) against the Simulator configured for the same radar: the
 *   targets on two knots each (their constant-velocity positions 1 ms before and 2 ms after the
 *   epoch), the moving platform on one knot per ramp start (and one at the dwell's start when
 *   the first ramp starts later) with its velocity and constant attitude (the sampled motion
 *   returns a knot's row exactly, so the platform's poses are the scenario's linear
 *   platform's). The comparison (example.hpp) must hold and prints which criterion did;
 *   pulse_info() equals the reference's transmit rows (IDs, sweep law, antenna).
 * - fmcw.sweeps: the FMCW point-target example with a down sawtooth, a triangle (pairs every
 *   2 / prf_hz), origin_s of +25 us and -10 us and one history ramp (sawtooth and
 *   triangle), each against the example's scenario with the same ramp keys, as fmcw.example
 *   compares.
 * - fmcw.dwells: four dwells of a sawtooth, a triangle and a TDM-MIMO radar with receiver noise
 *   and Swerling 0 to 4 targets on sampled trajectories (the scenario's sampled kinematics
 *   bodies on the same knots), and a sawtooth whose timing.first_window changes between dwells
 *   through update_timing (100, 93, 1, 5): every dwell after the first is rebuilt for the
 *   dechirped timeline; dwell k equals, byte for byte, the scenario configured with dwell k's
 *   epoch, collection ID and first window F_k + O_k, where the test computes O_k itself (O_0 =
 *   0, O_{k+1} = O_k + F_k + N - 1) and checks it against the dwell's record; no transmission ID
 *   that a dwell's blocks list repeats in another dwell, and no complex sample value (as bits)
 *   of one dwell occurs anywhere in another; each dwell's first ramp starts after the previous
 *   dwell's last; pulse_info() names law p mod 2 (triangle) and antenna tx_sequence[p mod
 *   length] (TDM) for ramp p of every dwell. The same for a sawtooth with origin_s -200 us and
 *   a triangle with origin_s -150 us (more than one ramp interval or pair period before the
 *   dwell's start), 600 ramps in blocks of 512 and 88 and 8 ramps in blocks of 3, a
 *   phase-error table, and TDM-MIMO with tx_sequence [1, 0, 2] over three antennas (three or
 *   four dwells each).
 * - fmcw.swerling: one static target without noise, two dwells: Swerling 0 gives the same bytes
 *   in both, Swerling 1 and 3 one RCS per dwell (the ratio of the two dwells' peak magnitudes is
 *   the same for every ramp and differs from 1), Swerling 2 and 4 one per ramp (the ratio varies
 *   from ramp to ramp).
 * - fmcw.timing: next_dwell() for sawtooth and triangle ramps with origin_s 0, +25 us and -10
 *   us against the ramp starts computed independently: first_query_s the first ramp's start
 *   (or 0), last_query_s the last's, the duration the next ramp's (sawtooth) or next pair's
 *   (triangle) start of the same ramps with origin max(origin_s, 0), rounded to the
 *   nanosecond, and the next dwell starting there; pulse_times() bit for bit the ramp starts;
 *   first_query_s and last_query_s include the dwell's start, where the point scene takes a
 *   snapshot; knots exactly at the queried instants accepted, knots starting one nanosecond
 *   late or ending one nanosecond early refused at "targets.times" and "platform.times". Then
 *   next_dwell() with a pending timing whose 7 ramps all start before the dwell (origin_s
 *   -375 us) reports the ramps' span, 350 us, and the dwell runs; and with origin_s +25 us
 *   platform knots from the first ramp's start are refused by the coverage check but run with
 *   the check left to the pipeline (test probe): the platform is queried at the ramp starts
 *   only.
 * - fmcw.updates: update_targets, update_platform, update_timing, update_waveform (carrier,
 *   power, transmit loss), update_receiver and update_beam, one per dwell: each dwell is
 *   rebuilt and equals, byte for byte, a fresh Simulator set up with that dwell's
 *   configuration, epoch, collection ID and first window. Updates that break a rule are refused
 *   at execute() (a sawtooth interval shorter than the ramp, an odd triangle ramp count, a ramp
 *   count that is no whole number of TDM repetitions, STC), and
 *   leave the last dwell, its start and the next dwell unchanged, with the update pending.
 * - fmcw.refusals: the typed refusals of the FMCW mode, each with its code and path (two
 *   monostatic platforms, a bistatic pair at "mode", advanced.pulses_per_block above 512, the
 *   direct path with a receive element on a transmit antenna among them; apart, it runs); the
 *   pulsed
 *   waveform's fields ignored; the ID bound: a first window that leaves one ID to spare
 *   runs, and the next dwell is refused with work_limit at "timing.first_window" with the
 *   Simulator still usable; the first dwell after setup() with nothing pending runs the
 *   prepared pipeline and the second is rebuilt.
 * - fmcw.pulse_doppler: pulse_info() in pulse-Doppler (base IDs, law and antenna 0); one row of
 *   ReceiveArray::tx_offsets_body_m equals tx_offset_body_m byte for byte; several rows are
 *   refused there.
 * - fmcw.cost: wall time of setup(), of the first dwell (the prepared pipeline) and of later
 *   dwells (rebuilt) for the example's size and for 256 ramps of 1024 samples on 8 receive
 *   elements with 10 and 100 targets, next to a pulse-Doppler dwell of the same size re-armed
 *   in place. It prints the figures and asserts only that the dwells run.
 * - fmcw.initial: the FMCW point-target example's targets in SimulatorConfig::targets: the
 *   first dwell runs the pipeline setup() prepared and equals, byte for byte, setup() without
 *   them followed by update_targets(), and the example under the rule of fmcw.example; with the
 *   platform at the origin, dwell 1 after a target update is rebuilt for the dechirped timeline,
 *   as after the updates, and equals the updates' dwell 1 byte for byte.
 */
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>

#include "../processing/sar_test_support.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/spectral.hpp"
#include "curf/signal/steering.hpp"
#include "curf/signal/virtual_array.hpp"
#include "example.hpp"
#include "initial.hpp"
#include "internal.hpp"

namespace {
  using namespace simtest;
  namespace detail = curf::simulator_detail;
  using Vec3 = std::array<double, 3>;
  using Quat = std::array<double, 4>;

  constexpr const char* kPointExample =
      "examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml";
  constexpr const char* kTdmExample =
      "examples/simulation/scenarios/fmcw/tdm-mimo/tdm-mimo-scenario.yaml";
  constexpr double kPrf = 20000.0;
  constexpr const char* kRampLine = "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12}";
  constexpr const char* kDechirped = "a dechirped timeline cannot restart for a next collection";

  // `text` with the one occurrence of `from` replaced by `to`.
  std::string replaced_once(std::string text, const std::string& from, const std::string& to) {
    const std::size_t at = text.find(from);
    require(at != std::string::npos, "the text has no '" + from + "'");
    require(text.find(from, at + 1) == std::string::npos, "the text has '" + from + "' twice");
    return text.replace(at, from.size(), to);
  }

  // A triangle scenario's Doppler processing must select one ramp direction (every second
  // ramp). The Simulator has no processing stages, so the choice does not reach the comparison.
  std::string one_direction(std::string text) {
    if (text.find("sweep: triangle") == std::string::npos) return text;
    const std::string doppler = "  doppler: {chirp_stride: 2}\n", section = "processing:\n";
    const std::size_t at = text.find(section);
    if (at == std::string::npos) return text + section + doppler;
    return text.insert(at + section.size(), doppler);
  }

  // Derive the ramp start times using the schedule rules.
  // See docs/reference/simulation/plugins/simulation.md. A sawtooth starts at origin + i / prf, and
  // a triangle's pair j at origin + j P and its down ramp L later, L = n / fs with n = round(T fs),
  // P = 2 / prf on the authoring grid (prf_hz is the ramp rate for both sweeps).
  struct Starts {
    std::vector<double> times;
    /// The dwell's end: the next ramp's (sawtooth) or the next pair's (triangle) start of the
    /// same ramps with origin max(origin_s, 0).
    double end_s = 0;
  };
  Starts ramp_starts(const sim::Ramp& ramp, double prf_hz, std::int64_t ramps) {
    Starts result;
    if (ramp.sweep != sim::Sweep::triangle) {
      const double interval = 1 / prf_hz;
      for (std::int64_t i = 0; i < ramps; ++i)
        result.times.push_back(ramp.origin_s + static_cast<double>(i) * interval);
      result.end_s =
          (std::max(ramp.origin_s, 0.0) + static_cast<double>(ramps - 1) * interval) + interval;
      return result;
    }
    const double rate = ramp.author_sample_rate_hz;
    const double samples = std::nearbyint(ramp.duration_s * rate);
    const double support = samples / rate;
    const double interval_samples = std::nearbyint(2 / prf_hz * rate);
    const double period = interval_samples / rate;
    for (std::int64_t i = 0; i < ramps; ++i)
      result.times.push_back((ramp.origin_s + static_cast<double>(i / 2) * period) +
                             (i % 2 ? support : 0.0));
    result.end_s = std::max(ramp.origin_s, 0.0) + static_cast<double>(ramps / 2) * period;
    return result;
  }

  // The pulse_info() of two dwells is the same, field by field.
  void same_info(const Dwell& typed, const Dwell& reference, const std::string& label) {
    require(typed.pulse_info.size() == reference.pulse_info.size() && !reference.pulse_info.empty(),
            label + ": pulse_info() holds another count than the reference's transmit rows");
    for (std::size_t p = 0; p < typed.pulse_info.size(); ++p) {
      const sim::PulseInfo &a = typed.pulse_info[p], &b = reference.pulse_info[p];
      require(a.transmission_id == b.transmission_id && a.waveform_id == b.waveform_id &&
                  a.transmit_antenna == b.transmit_antenna,
              label + ": pulse " + std::to_string(p) + ": pulse_info() (" +
                  std::to_string(a.transmission_id) + ", " + std::to_string(a.waveform_id) + ", " +
                  std::to_string(a.transmit_antenna) + ") differs from the reference's (" +
                  std::to_string(b.transmission_id) + ", " + std::to_string(b.waveform_id) + ", " +
                  std::to_string(b.transmit_antenna) + ")");
    }
  }

  // ------------------------------------------------------------------------------------------
  // The FMCW point-target example as a typed configuration.

  struct TargetRow {
    std::int64_t id;
    Vec3 position, velocity;
    double rcs;
    std::array<double, 2> coefficient;
    sim::Fluctuation fluctuation;
  };

  const TargetRow kPointTargets[] = {{17,
                                      {10.7096502352529, 6.183219446249999, 0.0},
                                      {-5.196152422706632, -2.9999999999999996, -0.0},
                                      2.0,
                                      {1.0, 0.0},
                                      sim::Fluctuation::swerling_0},
                                     {18,
                                      {18.498486769982282, 10.680106316249999, 0.0},
                                      {-2.598076211353316, -1.4999999999999998, -0.0},
                                      3.0,
                                      {0.5, 0.75},
                                      sim::Fluctuation::swerling_1},
                                     {19,
                                      {28.883602149621456, 16.675955476249996, 0.0},
                                      {0.0, 0.0, 0.0},
                                      4.0,
                                      {-0.4, 0.7},
                                      sim::Fluctuation::swerling_2},
                                     {20,
                                      {39.268717529260634, 22.671804636249995, 0.0},
                                      {2.598076211353316, 1.4999999999999998, 0.0},
                                      5.0,
                                      {0.0, 1.0},
                                      sim::Fluctuation::swerling_3},
                                     {21,
                                      {50.9519723313547, 29.417134941249994, 0.0},
                                      {5.196152422706632, 2.9999999999999996, 0.0},
                                      6.0,
                                      {-0.5, -0.2},
                                      sim::Fluctuation::swerling_4}};

  const TargetRow kTdmTargets[] = {
      {1, {12.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 2.0, {1.0, 0.0}, sim::Fluctuation::swerling_0},
      {2,
       {20.784609690826528, 12.0, 0.0},
       {0.0, 0.0, 0.0},
       3.0,
       {1.0, 0.0},
       sim::Fluctuation::swerling_0},
      {3,
       {33.80740392011739, -9.058666578588227, 0.0},
       {2.8977774788672046, -0.7764571353075622, 0.0},
       5.0,
       {1.0, 0.0},
       sim::Fluctuation::swerling_0}};

  // Targets on two knots, `first_s` and `last_s` after `reference`: the constant-velocity
  // position p + v t at each, with the velocity.
  struct Knotted {
    std::vector<double> times;
    std::vector<std::vector<Vec3>> positions, velocities;
    std::vector<sim::TargetTrajectory> targets;
    Epoch reference{};
    Knotted(std::span<const TargetRow> rows, Epoch at, double first_s, double last_s)
        : times{first_s, last_s}, reference(at) {
      positions.resize(rows.size());
      velocities.resize(rows.size());
      for (std::size_t i = 0; i < rows.size(); ++i) {
        const TargetRow& row = rows[i];
        for (const double t : times) {
          positions[i].push_back({row.position[0] + row.velocity[0] * t,
                                  row.position[1] + row.velocity[1] * t,
                                  row.position[2] + row.velocity[2] * t});
          velocities[i].push_back(row.velocity);
        }
        sim::TargetTrajectory target;
        target.id = row.id;
        target.rcs_sqm = row.rcs;
        target.coefficient = row.coefficient;
        target.fluctuation = row.fluctuation;
        target.position_m = positions[i];
        target.velocity_m_s = velocities[i];
        targets.push_back(target);
      }
    }
    Knotted(const Knotted&) = delete;
    Knotted& operator=(const Knotted&) = delete;
    sim::TargetUpdate update() const { return {{reference, times}, targets}; }
  };

  const Vec3 kPlatformPosition{0.25, -0.125, 0.0}, kPlatformVelocity{1.0, -0.5, 0.0};
  const Quat kYaw{0.9950041652780258, 0.0, 0.0, 0.09983341664682815};

  std::vector<Vec3> half_wavelength_rows(std::size_t count) {
    const double rows[] = {0.0,
                           0.0019467042727272727,
                           0.0038934085454545454,
                           0.005840112818181818,
                           0.007786817090909091,
                           0.009733521363636364,
                           0.011680225636363636,
                           0.01362692990909091};
    std::vector<Vec3> result;
    for (std::size_t i = 0; i < count; ++i) result.push_back({0.0, rows[i], 0.0});
    return result;
  }

  // examples/simulation/scenarios/fmcw/point-target/fmcw-scenario.yaml with the ramp `ramp`: the
  // targets on two knots, the linear platform on one knot per ramp start (the poses the
  // schedule queries), the 8-element array and the receive chain, noise off.
  struct PointExample {
    sim::Ramp ramp;
    double sample_delay_s = 1.0e-6;
    Knotted targets{kPointTargets, Epoch{kEpoch}, -1.0e-3, 2.0e-3};
    std::vector<double> platform_times;
    std::vector<Vec3> platform_position, platform_velocity;
    std::vector<Quat> platform_attitude;
    std::vector<sim::Platform> platforms;
    std::vector<Vec3> rx = half_wavelength_rows(8);
    std::vector<std::array<double, 2>> blanks{{5.5e-6, 6.5e-6}};

    explicit PointExample(const sim::Ramp& r) : ramp(r) {
      // The dwell also queries its start (next_dwell), so a later first ramp gets a knot at 0.
      std::vector<double> times = ramp_starts(ramp, kPrf, 8).times;
      if (times.front() > 0) times.insert(times.begin(), 0.0);
      for (const double t : times) {
        platform_times.push_back(t);
        platform_position.push_back({kPlatformPosition[0] + kPlatformVelocity[0] * t,
                                     kPlatformPosition[1] + kPlatformVelocity[1] * t,
                                     kPlatformPosition[2] + kPlatformVelocity[2] * t});
        platform_velocity.push_back(kPlatformVelocity);
        platform_attitude.push_back(kYaw);
      }
      sim::Platform platform;
      platform.trajectory = {{Epoch{kEpoch}, platform_times},
                             platform_position,
                             platform_velocity,
                             platform_attitude};
      platforms = {platform};
    }
    PointExample(const PointExample&) = delete;
    PointExample& operator=(const PointExample&) = delete;

    sim::SimulatorConfig config() const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::fmcw;
      value.timing.prf_hz = kPrf;
      value.timing.pulses = 8;
      value.timing.samples = 64;
      value.timing.sample_rate_hz = 4.0e6;
      value.timing.sample_delay_s = sample_delay_s;
      value.timing.collection_id = 7;
      value.waveform.carrier_hz = 77.0e9;
      value.ramp = ramp;
      value.antenna.transmit.power_gain = 16.0;
      value.antenna.receive.power_gain = 9.0;
      value.antenna.array = sim::ReceiveArray{rx, Vec3{0.02, -0.01, 0.0}, {}};
      sim::Receiver& r = value.receiver;
      r.gate_s = std::array<double, 2>{2.0e-6, 1.5e-5};
      r.noise = sim::Noise{.mode = sim::NoiseMode::off, .system_loss = 2.5};
      r.phase_error = sim::PhaseError{.quadratic_rad = 0.4, .cubic_rad = -0.25};
      r.gain = 1.25;
      r.iq = sim::IqImbalance{1.1, 0.9, 0.15};
      r.dc_sqrt_w = std::array<double, 2>{2.0e-9, -3.0e-9};
      r.correction = sim::Correction{{0.75, -0.4}, "fixed-correction"};
      r.blanks_s = blanks;
      value.platforms = platforms;
      value.epoch = Epoch{kEpoch};
      return value;
    }
  };

  Dwell typed_run(const sim::SimulatorConfig& config, const sim::TargetUpdate& update) {
    return run_simulator(config, [&](Simulator& simulator) {
      ok(simulator.update_targets(update), simulator, "update_targets");
    });
  }

  // `typed` against `reference` under the example rule, with the transmit rows; returns the
  // comparison.
  Comparison agree(const Dwell& typed, const Dwell& reference, const std::string& label) {
    signal_present(typed, label);
    const Comparison comparison = compare(typed, reference);
    require_agreement(comparison, label);
    same_info(typed, reference, label);
    return comparison;
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.example

  void example() {
    const Example point = example_from_scenario(kPointExample);
    std::string dropped, ignored;
    for (const std::string& stage : point.dropped) dropped += " " + stage;
    for (const std::string& key : point.ignored) ignored += " " + key;
    std::printf("FMCW point-target: dropped stages:%s; ignored keys:%s\n",
                dropped.c_str(),
                ignored.c_str());
    sim::Ramp ramp;
    ramp.duration_s = 2.0e-5;
    ramp.slope_hz_per_s = 3.0e12;
    const PointExample typed(ramp);
    const Dwell dwell = typed_run(typed.config(), typed.targets.update());
    const Dwell reference = run_example(point);
    agree(dwell, reference, "fmcw-scenario.yaml against the Simulator");
    for (std::size_t p = 0; p < dwell.pulse_info.size(); ++p)
      require(dwell.pulse_info[p].transmission_id == static_cast<std::int64_t>(p) + 1,
              "the ramp IDs are not 1 to 8 (first_window 0 read as 1)");

    const Example tdm = example_from_scenario(kTdmExample);
    const std::vector<Vec3> rx = half_wavelength_rows(4);
    const std::vector<Vec3> tx{{0.0, 0.0, 0.0}, {0.0, 0.007786817090909091, 0.0}};
    const std::vector<std::int64_t> sequence{0, 1};
    const Knotted targets(kTdmTargets, Epoch{kEpoch}, -1.0e-3, 2.0e-3);
    sim::SimulatorConfig config;
    config.mode = sim::Mode::fmcw;
    config.timing.prf_hz = kPrf;
    config.timing.pulses = 16;
    config.timing.samples = 64;
    config.timing.sample_rate_hz = 4.0e6;
    config.timing.sample_delay_s = 1.0e-6;
    config.timing.collection_id = 7;
    config.waveform.carrier_hz = 77.0e9;
    config.ramp = ramp;
    config.ramp.tx_sequence = sequence;
    config.antenna.transmit.power_gain = 16.0;
    config.antenna.receive.power_gain = 9.0;
    config.antenna.array = sim::ReceiveArray{rx, std::nullopt, tx};
    config.epoch = Epoch{kEpoch};
    const Dwell mimo = typed_run(config, targets.update());
    agree(mimo, run_example(tdm), "tdm-mimo-scenario.yaml against the Simulator");
    for (std::size_t p = 0; p < mimo.pulse_info.size(); ++p)
      require(
          mimo.pulse_info[p].transmit_antenna == p % 2,
          "ramp " + std::to_string(p) + " is not transmitted by antenna " + std::to_string(p % 2));
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.sweeps

  struct SweepCase {
    std::string name;
    std::string ramp_yaml;  ///< replaces the example's ramp line
    std::function<void(sim::Ramp&)> typed;
  };

  void sweeps() {
    const std::string text = read_file(repository_path(kPointExample));
    const auto triangle = [](sim::Ramp& r) {
      r.sweep = sim::Sweep::triangle;
      r.author_sample_rate_hz = 2.0e8;
    };
    const std::string triangle_keys =
        "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, sweep: triangle, "
        "author_sample_rate_hz: 2.0e8";
    const std::vector<SweepCase> sweeps{
        {"down sawtooth",
         "ramp: {duration_s: 2.0e-5, slope_hz_per_s: -3.0e12, sweep: down}",
         [](sim::Ramp& r) {
           r.slope_hz_per_s = -3.0e12;
           r.sweep = sim::Sweep::down;
         }},
        {"triangle", triangle_keys + "}", triangle},
        {"origin_s +25 us",
         "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, origin_s: 2.5e-5}",
         [](sim::Ramp& r) { r.origin_s = 2.5e-5; }},
        {"origin_s -10 us",
         "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, origin_s: -1.0e-5}",
         [](sim::Ramp& r) { r.origin_s = -1.0e-5; }},
        {"triangle with origin_s -10 us",
         triangle_keys + ", origin_s: -1.0e-5}",
         [&](sim::Ramp& r) {
           triangle(r);
           r.origin_s = -1.0e-5;
         }},
        {"one history ramp",
         "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, history_ramps: 1}",
         [](sim::Ramp& r) { r.history_ramps = 1; }},
        {"triangle with one history ramp",
         triangle_keys + ", history_ramps: 1}",
         [&](sim::Ramp& r) {
           triangle(r);
           r.history_ramps = 1;
         }}};
    // History ramps across blocks. One target 8244 m away: its echo takes 55 us, and a ramp
    // starts every 50 us, so each window hears only the ramp before it. With history, the
    // second block of 4 ramps carries the first block's last ramp as a fifth transmit row (the
    // memory plan reserves 5), and the dwell equals the one-block dwell byte for byte. Without
    // history the first window of the second block (window 4) loses that echo.
    sim::Ramp history;
    history.duration_s = 2.0e-5;
    history.slope_hz_per_s = 3.0e12;
    history.history_ramps = 1;
    PointExample point(history);
    const Vec3 radar = point.platform_position.front();
    const TargetRow far[] = {{31,
                              {radar[0] + 8244.0, radar[1], radar[2]},
                              {0.0, 0.0, 0.0},
                              1.0e10,
                              {1.0, 0.0},
                              sim::Fluctuation::swerling_0}};
    const Knotted distant{far, Epoch{kEpoch}, -1.0e-3, 2.0e-3};
    const Dwell whole = typed_run(point.config(), distant.update());
    sim::SimulatorConfig split = point.config();
    split.advanced.pulses_per_block = 4;
    const Dwell blocks = typed_run(split, distant.update());
    agree(blocks, whole, "one history ramp in two blocks against one block");
    split.ramp.history_ramps = 0;
    const Dwell deaf = typed_run(split, distant.update());
    const auto window = [](const Dwell& dwell, std::int64_t index) {
      const auto bytes = static_cast<std::size_t>(dwell.samples) * 2 * sizeof(float);
      return std::span(dwell.iq).subspan(static_cast<std::size_t>(index) * bytes, bytes);
    };
    const auto same = [&](std::int64_t index) {
      return std::ranges::equal(window(blocks, index), window(deaf, index));
    };
    require(same(0), "the first ramp hears an earlier ramp");
    require(!same(4),
            "the first window of the second block does not hear the first block's last ramp");

    for (const SweepCase& sweep : sweeps) {
      sim::Ramp ramp;
      ramp.duration_s = 2.0e-5;
      ramp.slope_hz_per_s = 3.0e12;
      sweep.typed(ramp);
      PointExample typed(ramp);
      const std::string scenario = one_direction(replaced_once(text, kRampLine, sweep.ramp_yaml));
      Example reference = example_from_scenario_text(sweep.name, scenario);
      const Dwell dwell = typed_run(typed.config(), typed.targets.update());
      agree(dwell, run_example(reference), sweep.name + " against the scenario");
      const std::vector<double> starts = ramp_starts(ramp, kPrf, 8).times;
      for (std::size_t p = 0; p < starts.size(); ++p) {
        require(
            std::memcmp(&starts[p], &dwell.pulse_times_s[p], sizeof(double)) == 0,
            sweep.name + ": ramp " + std::to_string(p) + " does not start at " + real(starts[p]));
        require(dwell.pulse_info[p].waveform_id == (ramp.sweep == sim::Sweep::triangle ? p % 2 : 0),
                sweep.name + ": ramp " + std::to_string(p) + " has another sweep law");
      }
    }
  }

  // ------------------------------------------------------------------------------------------
  // Several dwells: a radar with noise and Swerling 0 to 4 targets on sampled trajectories, as
  // a typed configuration and as scenario text for any dwell identity.

  const TargetRow kDwellTargets[] = {
      {1, {12.0, 1.0, 0.0}, {-3.0, 0.5, 0.0}, 2.0, {1.0, 0.0}, sim::Fluctuation::swerling_0},
      {2, {19.0, -4.0, 0.0}, {2.0, 0.0, 0.0}, 3.0, {0.5, 0.75}, sim::Fluctuation::swerling_1},
      {3, {27.0, 8.0, 0.0}, {0.0, 0.0, 0.0}, 4.0, {-0.4, 0.7}, sim::Fluctuation::swerling_2},
      {4, {36.0, -2.0, 0.0}, {1.5, -1.0, 0.0}, 5.0, {0.0, 1.0}, sim::Fluctuation::swerling_3},
      {5, {44.0, 5.0, 0.0}, {-4.0, 2.0, 0.0}, 6.0, {-0.5, -0.2}, sim::Fluctuation::swerling_4}};

  struct DwellRadar {
    std::string label;
    std::int64_t pulses = 8;
    sim::Ramp ramp;
    std::string ramp_yaml = kRampLine;
    std::vector<std::int64_t> sequence;
    std::vector<Vec3> rx = half_wavelength_rows(4);
    std::vector<Vec3> tx;               ///< several transmit antennas, or none
    std::int64_t pulses_per_block = 0;  ///< advanced.pulses_per_block
    std::vector<double> phases;         ///< a phase-error table (one phase per ramp), or none
    Knotted targets;

    // The targets' knots end `last_s` after the epoch.
    explicit DwellRadar(double last_s = 1.0e-2)
        : targets{kDwellTargets, Epoch{kEpoch}, -1.0e-3, last_s} {
      ramp.duration_s = 2.0e-5;
      ramp.slope_hz_per_s = 3.0e12;
    }
    DwellRadar(const DwellRadar&) = delete;
    DwellRadar& operator=(const DwellRadar&) = delete;

    sim::SimulatorConfig config(std::int64_t first_window) const {
      sim::SimulatorConfig value;
      value.mode = sim::Mode::fmcw;
      value.timing.prf_hz = kPrf;
      value.timing.pulses = pulses;
      value.timing.samples = 64;
      value.timing.sample_rate_hz = 4.0e6;
      value.timing.sample_delay_s = 1.0e-6;
      value.timing.first_window = first_window;
      value.timing.collection_id = 3;
      value.waveform.carrier_hz = 77.0e9;
      value.ramp = ramp;
      value.ramp.tx_sequence = sequence;
      value.antenna.transmit.power_gain = 16.0;
      value.antenna.receive.power_gain = 9.0;
      value.antenna.array = sim::ReceiveArray{rx, std::nullopt, tx};
      value.receiver.noise = sim::Noise{};
      if (!phases.empty())
        value.receiver.phase_error = sim::PhaseError{.mode = sim::PhaseErrorMode::table,
                                                     .phase_rad = phases,
                                                     .source_id = "table"};
      value.advanced.pulses_per_block = pulses_per_block;
      value.epoch = Epoch{kEpoch};
      return value;
    }

    // The scenario of the dwell with `epoch`, `first_window` and `collection_id`; the targets
    // on sampled kinematics bodies with the typed knots.
    std::string scenario(std::int64_t epoch,
                         std::int64_t first_window,
                         std::int64_t collection_id) const {
      std::string text = "curf: {scenario: 1}\nmode: fmcw\nepoch_gps_ns: " + std::to_string(epoch) +
                         "\nscene:\n  targets:\n";
      std::string bodies = "kinematics:\n";
      for (std::size_t i = 0; i < targets.targets.size(); ++i) {
        const sim::TargetTrajectory& t = targets.targets[i];
        const std::string body = "body_" + std::to_string(t.id);
        text += "    - {id: " + std::to_string(t.id) +
                ", position_m: [0.0, 0.0, 0.0], kinematics: " + body +
                ", rcs_sqm: " + real(t.rcs_sqm) + ", coefficient: [" + real(t.coefficient[0]) +
                ", " + real(t.coefficient[1]) + "], fluctuation: swerling_" +
                std::to_string(static_cast<int>(t.fluctuation)) + "}\n";
        bodies += "  " + body +
                  ":\n    type: sampled\n    epoch_gps_ns: " + std::to_string(kEpoch) +
                  "\n    times_s: " + reals_text(targets.times) +
                  "\n    positions_m: " + list3(targets.positions[i]) +
                  "\n    velocities_m_s: " + list3(targets.velocities[i]) + "\n";
      }
      text += bodies;
      text += "radar:\n  collection_id: " + std::to_string(collection_id) +
              "\n  first_window: " + std::to_string(first_window) +
              "\n  carrier_hz: 77.0e9\n  pulses: " + std::to_string(pulses) +
              "\n  prf_hz: 20000\n  samples: 64\n  sample_rate_hz: 4.0e6\n  sample_delay_s: "
              "1.0e-6\n  ";
      std::string ramp_text = ramp_yaml;
      if (!sequence.empty()) {
        std::string list = "[";
        for (std::size_t i = 0; i < sequence.size(); ++i)
          list += (i ? ", " : "") + std::to_string(sequence[i]);
        ramp_text = ramp_text.substr(0, ramp_text.size() - 1) + ", tx_sequence: " + list + "]}";
      }
      text += ramp_text +
              "\n  tx_antenna: {power_gain: 16.0}\n  rx_antenna: {power_gain: 9.0}\n  array:\n    "
              "rx_offsets_body_m: " +
              list3(rx) + "\n";
      if (!tx.empty()) text += "    tx_offsets_body_m: " + list3(tx) + "\n";
      text += "  receiver: {noise: {}";
      if (!phases.empty())
        text += ", phase_error: {phase_rad: " + reals_text(phases) + ", source_id: table}";
      text += "}\noutput: {dir: /tmp/curf-simulator-fmcw}\n";
      // Blocks of at most 512 ramps, as the scenario's default, with work limits the Simulator
      // would size for itself (the limits do not change the IQ).
      const std::int64_t block = pulses_per_block > 0 ? pulses_per_block : pulses > 512 ? 512 : 0;
      if (block > 0)
        text += "execution: {pulses_per_block: " + std::to_string(block) +
                (pulses > 512 ? ", work_limits: {max_carriers: 1000000, max_paths: 100000000, "
                                "max_bytes: 1073741824}"
                              : "") +
                "}\n";
      const bool ddm = !ramp.ddm_doppler_offsets.empty() || !ramp.ddm_phase_codes_rad.empty();
      return ddm ? text : one_direction(text);
    }
  };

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

  // Four dwells of `radar` (first windows `windows`, one per dwell, set by update_timing after
  // the first), each against the scenario configured for it.
  void run_dwells(const DwellRadar& radar, const std::vector<std::int64_t>& windows) {
    Simulator simulator;
    ok(simulator.setup(radar.config(windows[0])), simulator, radar.label + ": setup");
    ok(simulator.update_targets(radar.targets.update()), simulator, radar.label + ": targets");
    std::int64_t offset = 0, collection = 3;
    std::vector<std::set<std::int64_t>> ids;
    std::vector<std::set<std::uint64_t>> values;
    std::optional<Dwell> previous;
    for (std::size_t k = 0; k < windows.size(); ++k) {
      const std::string label = radar.label + ", dwell " + std::to_string(k);
      if (k > 0 && windows[k] != windows[k - 1])
        ok(simulator.update_timing(radar.config(windows[k]).timing),
           simulator,
           label + ": update_timing");
      require(detail::set_probe(simulator, {.record_ids = true}), "set_probe");
      ok(simulator.execute(), simulator, label);
      detail::DwellRecord record;
      require(detail::dwell_record(simulator, record), "dwell_record");
      const std::int64_t first = windows[k] == 0 ? 1 : windows[k];
      require(record.id_offset == offset && record.collection_id == collection,
              label + ": the dwell identity is (" + std::to_string(record.collection_id) + ", " +
                  std::to_string(record.id_offset) + "), expected (" + std::to_string(collection) +
                  ", " + std::to_string(offset) + ")");
      // The first dwell has the targets pending, so it is built anew too.
      if (k == 0)
        require(record.route == detail::Route::rebuilt,
                label + ": the first dwell did not take its pending targets");
      else
        require(record.route == detail::Route::rebuilt && record.reason == kDechirped,
                label + ": not rebuilt for the dechirped timeline (\"" + record.reason + "\")");
      const Dwell dwell = typed_dwell(simulator);
      // One execute() returns the whole dwell, however many blocks ran: [receive channels,
      // every ramp, ADC samples].
      require(dwell.channels == static_cast<std::int64_t>(radar.rx.size()) &&
                  dwell.pulses == radar.pulses && dwell.samples == 64,
              label + ": output shape [" + std::to_string(dwell.channels) + ", " +
                  std::to_string(dwell.pulses) + ", " + std::to_string(dwell.samples) + "]");
      const Example reference = example_from_scenario_text(
          label,
          radar.scenario(dwell.start.gps_ns, first + offset, collection));
      const Dwell expected = run_example(reference, kEpoch);
      const Comparison comparison = agree(dwell, expected, label + " against its scenario");
      require(comparison.agreement == Agreement::bytes, label + ": not byte for byte");
      require(dwell.noise_power > 0, label + ": no noise");
      for (std::size_t p = 0; p < dwell.pulse_info.size(); ++p) {
        const sim::PulseInfo& info = dwell.pulse_info[p];
        require(info.transmission_id == first + offset + static_cast<std::int64_t>(p) &&
                    info.waveform_id == (radar.ramp.sweep == sim::Sweep::triangle ? p % 2 : 0) &&
                    info.transmit_antenna ==
                        (radar.sequence.empty() ? 0 : radar.sequence[p % radar.sequence.size()]),
                label + ": ramp " + std::to_string(p) + " has another ID, law or antenna");
      }
      // The ramps of this dwell start after the last ramp of the previous one: no overlap.
      if (previous) {
        const double since_s =
            static_cast<double>(dwell.start.gps_ns - previous->start.gps_ns) * 1e-9;
        require(since_s + dwell.pulse_times_s.front() > previous->pulse_times_s.back(),
                label + ": its first ramp starts before the previous dwell's last");
      }
      ids.emplace_back(record.transmission_ids.begin(), record.transmission_ids.end());
      values.push_back(sample_values(dwell));
      previous = dwell;
      offset += first + radar.pulses - 1;
      ++collection;
    }
    std::size_t repeated_ids = 0, repeated_values = 0;
    for (std::size_t a = 0; a < ids.size(); ++a)
      for (std::size_t b = a + 1; b < ids.size(); ++b) {
        for (const std::int64_t id : ids[a]) repeated_ids += ids[b].count(id);
        for (const std::uint64_t value : values[a]) repeated_values += values[b].count(value);
      }
    require(repeated_ids == 0 && repeated_values == 0,
            radar.label + ": " + std::to_string(repeated_ids) + " transmission IDs and " +
                std::to_string(repeated_values) + " sample values repeat across dwells");
    std::printf(
        "%s: %zu dwells byte for byte, rebuilt after the first; no ID and no sample "
        "value repeats across them\n",
        radar.label.c_str(),
        windows.size());
  }

  void dwells() {
    DwellRadar sawtooth;
    sawtooth.label = "sawtooth";
    run_dwells(sawtooth, {0, 0, 0, 0});

    DwellRadar triangle;
    triangle.label = "triangle";
    triangle.ramp.sweep = sim::Sweep::triangle;
    triangle.ramp.author_sample_rate_hz = 2.0e8;
    triangle.ramp_yaml =
        "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, sweep: triangle, "
        "author_sample_rate_hz: 2.0e8}";
    run_dwells(triangle, {0, 0, 0, 0});

    DwellRadar tdm;
    tdm.label = "TDM-MIMO";
    tdm.pulses = 16;
    tdm.sequence = {0, 1};
    tdm.tx = {{0.0, 0.0, 0.0}, {0.0, 0.007786817090909091, 0.0}};
    run_dwells(tdm, {0, 0, 0, 0});

    DwellRadar moving;
    moving.label = "sawtooth with first_window 100, 93, 1, 5";
    run_dwells(moving, {100, 93, 1, 5});

    // Ramp origins more than one ramp interval (50 us) or pair period (100 us) before the
    // dwell's start: each dwell lasts its ramps' span, so the dwells do not overlap.
    DwellRadar early;
    early.label = "sawtooth with origin_s -200 us";
    early.ramp.origin_s = -2.0e-4;
    early.ramp_yaml = "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, origin_s: -2.0e-4}";
    run_dwells(early, {0, 0, 0, 0});
    DwellRadar early_triangle;
    early_triangle.label = "triangle with origin_s -150 us";
    early_triangle.ramp.sweep = sim::Sweep::triangle;
    early_triangle.ramp.author_sample_rate_hz = 2.0e8;
    early_triangle.ramp.origin_s = -1.5e-4;
    early_triangle.ramp_yaml =
        "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, sweep: triangle, "
        "author_sample_rate_hz: 2.0e8, origin_s: -1.5e-4}";
    run_dwells(early_triangle, {0, 0, 0, 0});

    // Several blocks: 600 ramps under the default plan (blocks of 512 and 88), 1024 ramps (two
    // blocks of 512), and 8 ramps in blocks of 3.
    DwellRadar long_dwell(0.2);
    long_dwell.label = "600 ramps in blocks of at most 512";
    long_dwell.pulses = 600;
    run_dwells(long_dwell, {0, 0, 0});
    DwellRadar two_blocks(0.3);
    two_blocks.label = "1024 ramps in two blocks of 512";
    two_blocks.pulses = 1024;
    run_dwells(two_blocks, {0, 0, 0});
    DwellRadar blocks;
    blocks.label = "8 ramps in blocks of 3";
    blocks.pulses_per_block = 3;
    run_dwells(blocks, {0, 0, 0});

    // A phase-error table: each dwell's table runs over its own ramps, keyed by their IDs.
    DwellRadar table;
    table.label = "a phase-error table";
    for (int i = 0; i < 8; ++i) table.phases.push_back(0.1 * i - 0.25);
    run_dwells(table, {0, 0, 0});

    // A transmit sequence out of order over three antennas.
    DwellRadar shuffled;
    shuffled.label = "TDM-MIMO with tx_sequence [1, 0, 2]";
    shuffled.pulses = 12;
    shuffled.sequence = {1, 0, 2};
    shuffled.tx = {{0.0, 0.0, 0.0},
                   {0.0, 0.007786817090909091, 0.0},
                   {0.0, 0.015573634181818182, 0.0}};
    run_dwells(shuffled, {0, 0, 0});
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.swerling

  // |IQ| of the largest sample of each ramp of channel 0.
  std::vector<double> ramp_peaks(const Dwell& dwell) {
    const std::vector<float> values = components(dwell);
    std::vector<double> peaks;
    for (std::int64_t p = 0; p < dwell.pulses; ++p) {
      double peak = 0;
      for (std::int64_t s = 0; s < dwell.samples; ++s) {
        const auto i = static_cast<std::size_t>(2 * (p * dwell.samples + s));
        peak = std::max(peak, std::hypot(double(values[i]), double(values[i + 1])));
      }
      peaks.push_back(peak);
    }
    return peaks;
  }

  void swerling() {
    for (int model = 0; model <= 4; ++model) {
      DwellRadar radar;
      const std::vector<TargetRow> one{
          {1, {20.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, 2.0, {1.0, 0.0}, sim::Fluctuation(model)}};
      const Knotted target(one, Epoch{kEpoch}, -1.0e-3, 1.0e-2);
      sim::SimulatorConfig config = radar.config(0);
      config.receiver = {};
      Simulator simulator;
      ok(simulator.setup(config), simulator, "setup");
      ok(simulator.update_targets(target.update()), simulator, "targets");
      ok(simulator.execute(), simulator, "dwell 0");
      const Dwell first = typed_dwell(simulator);
      ok(simulator.execute(), simulator, "dwell 1");
      const Dwell second = typed_dwell(simulator);
      const std::vector<double> a = ramp_peaks(first), b = ramp_peaks(second);
      double low = std::numeric_limits<double>::infinity(), high = 0;
      for (std::size_t p = 0; p < a.size(); ++p) {
        low = std::min(low, b[p] / a[p]);
        high = std::max(high, b[p] / a[p]);
      }
      std::printf("swerling_%d: dwell 1 / dwell 0 peak ratio per ramp in [%.6g, %.6g]\n",
                  model,
                  low,
                  high);
      const std::string label = "swerling_" + std::to_string(model);
      if (model == 0)
        require(first.iq == second.iq, label + ": the two dwells differ");
      else if (model == 1 || model == 3)
        require(high / low < 1 + 1e-4 && std::abs(low - 1) > 1e-3,
                label + ": not one RCS draw per dwell");
      else
        require(high / low > 1.01, label + ": not one RCS draw per ramp");
    }
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.timing

  void timing() {
    for (const bool triangle : {false, true})
      for (const double origin : {0.0, 2.5e-5, -1.0e-5}) {
        DwellRadar radar;
        radar.ramp.origin_s = origin;
        if (triangle) {
          radar.ramp.sweep = sim::Sweep::triangle;
          radar.ramp.author_sample_rate_hz = 2.0e8;
        }
        const std::string label =
            std::string(triangle ? "triangle" : "sawtooth") + ", origin_s " + real(origin);
        const Starts starts = ramp_starts(radar.ramp, kPrf, radar.pulses);
        Simulator simulator;
        ok(simulator.setup(radar.config(0)), simulator, label + ": setup");
        sim::NextDwell next;
        ok(simulator.next_dwell(next), simulator, label + ": next_dwell");
        const std::int64_t end_ns = std::llround(starts.end_s * 1e9);
        // The point scene also takes a snapshot at the dwell's start.
        const double first_query = std::min(starts.times.front(), 0.0);
        const double last_query = std::max(starts.times.back(), 0.0);
        require(next.start.gps_ns == kEpoch && next.first_query_s == first_query &&
                    next.last_query_s == last_query &&
                    next.duration_s == static_cast<double>(end_ns) * 1e-9,
                label + ": next_dwell (" + real(next.first_query_s) + ", " +
                    real(next.last_query_s) + ", " + real(next.duration_s) + ") differs");
        // Knots exactly at the queried instants cover the dwell; one nanosecond short does not.
        const auto targets_at = [&](double first_s, double last_s) {
          const std::vector<TargetRow> one{{1,
                                            {20.0, 0.0, 0.0},
                                            {0.0, 0.0, 0.0},
                                            2.0,
                                            {1.0, 0.0},
                                            sim::Fluctuation::swerling_0}};
          const Knotted target(one, Epoch{kEpoch}, first_s, last_s);
          ok(simulator.update_targets(target.update()), simulator, label + ": targets");
          return simulator.execute();
        };
        expect(targets_at(next.first_query_s + 1e-9, next.last_query_s),
               StatusCode::invalid_argument,
               simulator,
               "targets.times",
               label + ": targets starting late");
        expect(targets_at(next.first_query_s, next.last_query_s - 1e-9),
               StatusCode::invalid_argument,
               simulator,
               "targets.times",
               label + ": targets ending early");
        const std::vector<double> short_times{next.first_query_s, next.last_query_s - 1e-9};
        const std::vector<Vec3> rows{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
        ok(simulator.update_platform({{Epoch{kEpoch}, short_times}, rows, {}, {}}),
           simulator,
           label + ": platform");
        expect(targets_at(next.first_query_s, next.last_query_s),
               StatusCode::invalid_argument,
               simulator,
               "platform.times",
               label + ": platform ending early");
        const std::vector<double> exact_times{next.first_query_s, next.last_query_s};
        ok(simulator.update_platform({{Epoch{kEpoch}, exact_times}, rows, {}, {}}),
           simulator,
           label + ": platform");
        ok(targets_at(next.first_query_s, next.last_query_s),
           simulator,
           label + ": knots exactly at the queried instants");
        const Dwell dwell = typed_dwell(simulator);
        require(std::memcmp(dwell.pulse_times_s.data(),
                            starts.times.data(),
                            starts.times.size() * sizeof(double)) == 0,
                label + ": pulse_times() are not the ramp starts");
        sim::NextDwell after;
        ok(simulator.next_dwell(after), simulator, label + ": next_dwell after a dwell");
        require(after.start.gps_ns == kEpoch + end_ns && after.first_query_s == next.first_query_s,
                label + ": the next dwell does not start where this one ends");
        std::printf("%s: first %.9g s, last %.9g s, duration %.9g s\n",
                    label.c_str(),
                    next.first_query_s,
                    next.last_query_s,
                    next.duration_s);
      }

    // next_dwell() with a pending timing whose ramps (origin -375 us, 7 ramps of 50 us) all
    // start before the dwell: the duration is still the ramps' span, 350 us, and the dwell runs.
    {
      DwellRadar radar;
      radar.ramp.origin_s = -3.75e-4;
      Simulator simulator;
      ok(simulator.setup(radar.config(0)), simulator, "origin -375 us: setup");
      ok(simulator.update_targets(radar.targets.update()), simulator, "origin -375 us: targets");
      sim::Timing seven = radar.config(0).timing;
      seven.pulses = 7;
      ok(simulator.update_timing(seven), simulator, "origin -375 us: update_timing");
      sim::NextDwell next;
      ok(simulator.next_dwell(next),
         simulator,
         "origin -375 us: next_dwell with the pending timing");
      const Starts starts = ramp_starts(radar.ramp, kPrf, 7);
      require(next.duration_s == static_cast<double>(std::llround(starts.end_s * 1e9)) * 1e-9 &&
                  next.duration_s > 0 && next.first_query_s == starts.times.front() &&
                  next.last_query_s == 0.0,
              "origin -375 us: next_dwell (" + real(next.first_query_s) + ", " +
                  real(next.last_query_s) + ", " + real(next.duration_s) + ") differs");
      ok(simulator.execute(), simulator, "origin -375 us: execute");
      sim::NextDwell after;
      ok(simulator.next_dwell(after), simulator, "origin -375 us: next_dwell after");
      require(after.start.gps_ns == kEpoch + std::llround(starts.end_s * 1e9),
              "origin -375 us: the next dwell does not start where this one ends");
      std::printf("origin -375 us with 7 ramps pending: duration %.9g s\n", next.duration_s);
    }

    // The platforms are queried at the ramp starts only: with origin_s +25 us and the knot
    // coverage left to the pipeline (test probe), platform knots from the first ramp's start to
    // the last's run, though the queried interval starts at the dwell's start (for the targets).
    {
      DwellRadar radar;
      radar.ramp.origin_s = 2.5e-5;
      const Starts starts = ramp_starts(radar.ramp, kPrf, radar.pulses);
      sim::SimulatorConfig config = radar.config(0);
      const std::vector<double> times{starts.times.front(), starts.times.back()};
      const std::vector<Vec3> rows{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}};
      sim::Platform platform;
      platform.trajectory = {{Epoch{kEpoch}, times}, rows, {}, {}};
      const std::vector<sim::Platform> platforms{platform};
      config.platforms = platforms;
      Simulator simulator;
      ok(simulator.setup(config), simulator, "platform from the first ramp: setup");
      ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
      expect(simulator.execute(),
             StatusCode::invalid_argument,
             simulator,
             "platform.times",
             "platform knots from the first ramp, coverage checked");
      require(detail::set_probe(simulator, {.skip_coverage = true}), "set_probe");
      ok(simulator.execute(), simulator, "platform knots from the first ramp, coverage skipped");
      std::printf("origin +25 us: platform knots from the first ramp's start run\n");
    }
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.updates

  // The next dwell of `simulator`, whose configuration is now `config`, against a fresh
  // Simulator set up with it at that dwell's identity (record), with the same targets,
  // platform and beam: byte equality.
  void fresh_equal(Simulator& simulator,
                   sim::SimulatorConfig config,
                   const sim::TargetUpdate& targets,
                   const sim::Beam& beam,
                   const std::string& label) {
    ok(simulator.execute(), simulator, label);
    detail::DwellRecord record;
    require(detail::dwell_record(simulator, record), "dwell_record");
    require(record.route == detail::Route::rebuilt && record.reason == kDechirped,
            label + ": not rebuilt for the dechirped timeline (\"" + record.reason + "\")");
    const Dwell dwell = typed_dwell(simulator);
    const std::int64_t first = config.timing.first_window == 0 ? 1 : config.timing.first_window;
    config.timing.first_window = first + record.id_offset;
    config.timing.collection_id = record.collection_id;
    config.epoch = dwell.start;
    Simulator fresh;
    ok(fresh.setup(config), fresh, label + ": fresh setup");
    ok(fresh.update_targets(targets), fresh, label + ": fresh targets");
    ok(fresh.update_beam(beam), fresh, label + ": fresh beam");
    ok(fresh.execute(), fresh, label + ": fresh dwell");
    const Dwell expected = typed_dwell(fresh);
    same(dwell, expected, label);
    same_info(dwell, expected, label);
    std::printf("%s: rebuilt, byte for byte a fresh Simulator\n", label.c_str());
  }

  void updates() {
    DwellRadar radar;
    sim::SimulatorConfig config = radar.config(0);
    config.antenna.transmit.type = config.antenna.receive.type = sim::AntennaType::analytic;
    config.antenna.transmit.az_beamwidth_rad = config.antenna.transmit.el_beamwidth_rad = 0.6;
    config.antenna.receive.az_beamwidth_rad = config.antenna.receive.el_beamwidth_rad = 0.6;
    Simulator simulator;
    ok(simulator.setup(config), simulator, "setup");
    sim::TargetUpdate targets = radar.targets.update();
    ok(simulator.update_targets(targets), simulator, "targets");
    ok(simulator.execute(), simulator, "dwell 0");
    sim::Beam beam;

    const std::vector<TargetRow> moved_rows{
        {7, {15.0, 2.0, 0.0}, {1.0, 1.0, 0.0}, 3.0, {1.0, 0.0}, sim::Fluctuation::swerling_2}};
    const Knotted moved(moved_rows, Epoch{kEpoch}, -1.0e-3, 1.0e-2);
    targets = moved.update();
    ok(simulator.update_targets(targets), simulator, "update_targets");
    fresh_equal(simulator, config, targets, beam, "update_targets");

    const std::vector<double> times{-1.0e-3, 1.0e-2};
    const std::vector<Vec3> path{{0.0, 0.0, 0.0}, {0.011, -0.0055, 0.0}};
    sim::Platform platform;
    platform.trajectory = {{Epoch{kEpoch}, times}, path, {}, {}};
    const std::vector<sim::Platform> platforms{platform};
    ok(simulator.update_platform(platform.trajectory), simulator, "update_platform");
    config.platforms = platforms;
    fresh_equal(simulator, config, targets, beam, "update_platform");

    config.timing.pulses = 16;
    config.timing.prf_hz = 25000.0;
    config.timing.samples = 32;
    config.timing.first_window = 3;
    config.timing.collection_id = 99;  // ignored after the first dwell
    ok(simulator.update_timing(config.timing), simulator, "update_timing");
    fresh_equal(simulator, config, targets, beam, "update_timing");

    config.waveform.carrier_hz = 76.5e9;
    config.waveform.peak_power_w = 2.0;
    config.waveform.tx_loss = 1.5;
    ok(simulator.update_waveform(config.waveform), simulator, "update_waveform");
    fresh_equal(simulator, config, targets, beam, "update_waveform");

    config.receiver.gain = 2.0;
    config.receiver.phase_error = sim::PhaseError{.quadratic_rad = 0.3, .cubic_rad = 0.1};
    ok(simulator.update_receiver(config.receiver), simulator, "update_receiver");
    fresh_equal(simulator, config, targets, beam, "update_receiver");

    beam = {0.2, 0.05};
    ok(simulator.update_beam(beam), simulator, "update_beam");
    fresh_equal(simulator, config, targets, beam, "update_beam");

    // Updates that break a rule are refused at execute() and stay pending; nothing changes.
    const auto refused = [](Simulator& s,
                            const std::function<Status(Simulator&)>& update,
                            const std::function<Status(Simulator&)>& restore,
                            StatusCode code,
                            const char* path,
                            const std::string& label) {
      Epoch start{};
      ok(s.dwell_start(start), s, label + ": dwell_start");
      sim::NextDwell before;
      ok(s.next_dwell(before), s, label + ": next_dwell");
      const Dwell kept = typed_dwell(s);
      ok(update(s), s, label + ": the update");
      expect(s.execute(), code, s, path, label);
      expect(s.execute(), code, s, path, label + " (still pending)");
      Epoch after{};
      ok(s.dwell_start(after), s, label + ": dwell_start after");
      require(after.gps_ns == start.gps_ns && typed_dwell(s).iq == kept.iq,
              label + ": the refusal changed the last dwell");
      ok(restore(s), s, label + ": restoring update");
      sim::NextDwell next;
      ok(s.next_dwell(next), s, label + ": next_dwell after");
      require(next.start.gps_ns == before.start.gps_ns, label + ": the next dwell moved");
      ok(s.execute(), s, label + ": the dwell after the refusal");
    };
    sim::Timing shortened = config.timing;
    shortened.prf_hz = 60000.0;
    refused(
        simulator,
        [&](Simulator& s) { return s.update_timing(shortened); },
        [&](Simulator& s) { return s.update_timing(config.timing); },
        StatusCode::invalid_argument,
        "timing.prf_hz",
        "a ramp interval shorter than the ramp");
    if (detail::receiver_hardware_available()) {
      sim::Receiver stc = config.receiver;
      stc.stc = sim::Stc{.range_m = 100.0};
      refused(
          simulator,
          [&](Simulator& s) { return s.update_receiver(stc); },
          [&](Simulator& s) { return s.update_receiver(config.receiver); },
          StatusCode::not_supported,
          "receiver.stc",
          "STC");
    } else {
      std::printf("SKIPPED (receiver hardware effects not built): STC through update_receiver\n");
    }

    DwellRadar triangle_radar;
    triangle_radar.ramp.sweep = sim::Sweep::triangle;
    triangle_radar.ramp.author_sample_rate_hz = 2.0e8;
    triangle_radar.ramp.history_ramps = 1;
    const sim::SimulatorConfig triangle = triangle_radar.config(0);
    Simulator pairs;
    ok(pairs.setup(triangle), pairs, "triangle setup");
    ok(pairs.update_targets(triangle_radar.targets.update()), pairs, "triangle targets");
    ok(pairs.execute(), pairs, "triangle dwell 0");
    sim::Timing odd = triangle.timing;
    odd.pulses = 7;
    refused(
        pairs,
        [&](Simulator& s) { return s.update_timing(odd); },
        [&](Simulator& s) { return s.update_timing(triangle.timing); },
        StatusCode::invalid_argument,
        "timing.pulses",
        "an odd triangle ramp count");

    DwellRadar tdm_radar;
    tdm_radar.pulses = 16;
    tdm_radar.sequence = {0, 1};
    tdm_radar.tx = {{0.0, 0.0, 0.0}, {0.0, 0.007786817090909091, 0.0}};
    const sim::SimulatorConfig tdm = tdm_radar.config(0);
    Simulator mimo;
    ok(mimo.setup(tdm), mimo, "TDM setup");
    ok(mimo.update_targets(tdm_radar.targets.update()), mimo, "TDM targets");
    ok(mimo.execute(), mimo, "TDM dwell 0");
    sim::Timing partial = tdm.timing;
    partial.pulses = 15;
    refused(
        mimo,
        [&](Simulator& s) { return s.update_timing(partial); },
        [&](Simulator& s) { return s.update_timing(tdm.timing); },
        StatusCode::invalid_argument,
        "ramp.tx_sequence",
        "a ramp count that is no whole number of repetitions");
    sim::Waveform family = tdm.waveform;
    family.family = sim::WaveformFamily::fmcw;
    expect(mimo.update_waveform(family),
           StatusCode::not_supported,
           mimo,
           "waveform.family",
           "the fmcw waveform family through update_waveform");
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.refusals

  struct Refusal {
    std::string label;
    std::function<void(sim::SimulatorConfig&)> edit;
    StatusCode code;
    const char* path;
  };

  void refusals() {
    DwellRadar radar;
    const std::vector<Vec3> two{{0.0, 0.0, 0.0}, {0.0, 0.0078, 0.0}};
    const std::vector<std::int64_t> ids{1, 2, 3, 4, 5, 6, 7, 8};
    const std::vector<double> pattern{5.0e-5, 6.0e-5};
    const std::vector<std::int64_t> negative{0, -1};
    const std::vector<std::int64_t> zero{0};
    const std::vector<std::int64_t> four{0, 1, 0, 1};
    const std::vector<std::int64_t> beyond{0, 2};
    const std::vector<std::int64_t> pair{0, 1};
    const std::vector<std::int64_t> long_sequence(4097, 0);
    const std::vector<sim::Platform> two_platforms(2);
    std::vector<sim::Platform> bistatic(2);
    bistatic[0].role = sim::PlatformRole::transmitter;
    bistatic[1].role = sim::PlatformRole::receiver;
    bistatic[1].entity_id = 2;
    const std::vector<Vec3> apart{{0.0, 0.0, 0.0}, {0.0, 0.5, 0.0}};
    const std::vector<Vec3> on_antenna{{0.0, 0.5, 0.0}, {0.0, 0.01, 0.0}};
    const std::vector<Vec3> off_antenna{{0.0, 0.25, 0.0}, {0.0, 0.01, 0.0}};
    const auto triangle = [](sim::SimulatorConfig& c) {
      c.ramp.sweep = sim::Sweep::triangle;
      c.ramp.author_sample_rate_hz = 2.0e8;
    };
    const auto tdm = [&](sim::SimulatorConfig& c) {
      c.antenna.array->tx_offsets_body_m = two;
      c.ramp.tx_sequence = pair;
    };
    constexpr std::array ddm_offsets{0.0, 0.5};
    std::array<Vec3, 64> many_tx{};
    std::array<double, 64> many_offsets{};
    for (std::size_t tx = 0; tx < many_tx.size(); ++tx) {
      many_tx[tx] = {0, 0.001 * static_cast<double>(tx), 0};
      many_offsets[tx] = static_cast<double>(tx) / static_cast<double>(many_tx.size());
    }
    const auto invalid = StatusCode::invalid_argument;
    const auto unsupported = StatusCode::not_supported;
    std::vector<Refusal> table{
        {"the frequency domain",
         [](auto& c) { c.domain = sim::SampleDomain::frequency; },
         invalid,
         "domain"},
        {"two monostatic platforms",
         [&](auto& c) { c.platforms = two_platforms; },
         invalid,
         "platforms[0].role"},
        {"a transmitter and a receiver platform (bistatic)",
         [&](auto& c) { c.platforms = bistatic; },
         unsupported,
         "mode"},
        {"more than 512 ramps per block",
         [](auto& c) {
           c.timing.pulses = 1024;
           c.advanced.pulses_per_block = 513;
         },
         invalid,
         "advanced.pulses_per_block"},
        {"the fmcw waveform family",
         [](auto& c) { c.waveform.family = sim::WaveformFamily::fmcw; },
         unsupported,
         "waveform.family"},
        {"transmission IDs",
         [&](auto& c) { c.timing.transmission_ids = ids; },
         invalid,
         "timing.transmission_ids"},
        {"history pulses",
         [](auto& c) { c.timing.history_pulses = 1; },
         invalid,
         "timing.history_pulses"},
        {"a staggered PRI",
         [&](auto& c) { c.timing.pri_pattern_s = pattern; },
         unsupported,
         "timing.pri_pattern_s"},
        {"jitter",
         [](auto& c) { c.timing.jitter_bound_s = 1.0e-7; },
         unsupported,
         "timing.jitter_bound_s"},
        {"a negative first window",
         [](auto& c) { c.timing.first_window = -1; },
         invalid,
         "timing.first_window"},
        {"DDM emission IDs beyond the representable range",
         [&](auto& c) {
           c.antenna.array->tx_offsets_body_m = two;
           c.ramp.ddm_doppler_offsets = ddm_offsets;
           c.timing.first_window = std::numeric_limits<std::int64_t>::max() / 2;
         },
         StatusCode::work_limit,
         "timing.first_window"},
        {"DDM history exceeding the transmit-row budget",
         [&](auto& c) {
           c.antenna.array->tx_offsets_body_m = many_tx;
           c.ramp.ddm_doppler_offsets = many_offsets;
           c.timing.pulses = 17;
           c.ramp.history_ramps = 16;
         },
         invalid,
         "ramp.history_ramps"},
        {"no PRF", [](auto& c) { c.timing.prf_hz = 0; }, invalid, "timing.prf_hz"},
        {"no ramp duration", [](auto& c) { c.ramp.duration_s = 0; }, invalid, "ramp.duration_s"},
        {"a zero slope",
         [](auto& c) { c.ramp.slope_hz_per_s = 0; },
         invalid,
         "ramp.slope_hz_per_s"},
        {"an up sweep sloping down",
         [](auto& c) { c.ramp.slope_hz_per_s = -3.0e12; },
         invalid,
         "ramp.slope_hz_per_s"},
        {"a down sweep sloping up",
         [](auto& c) { c.ramp.sweep = sim::Sweep::down; },
         invalid,
         "ramp.slope_hz_per_s"},
        {"a triangle sloping down",
         [&](auto& c) {
           triangle(c);
           c.ramp.slope_hz_per_s = -3.0e12;
         },
         invalid,
         "ramp.slope_hz_per_s"},
        {"an unknown sweep",
         [](auto& c) { c.ramp.sweep = static_cast<sim::Sweep>(9); },
         invalid,
         "ramp.sweep"},
        {"a triangle without an authoring rate",
         [&](auto& c) {
           triangle(c);
           c.ramp.author_sample_rate_hz = 0;
         },
         invalid,
         "ramp.author_sample_rate_hz"},
        {"a sawtooth with an authoring rate",
         [](auto& c) { c.ramp.author_sample_rate_hz = 2.0e8; },
         invalid,
         "ramp.author_sample_rate_hz"},
        {"a triangle beyond Nyquist of its authoring grid",
         [&](auto& c) {
           triangle(c);
           c.ramp.author_sample_rate_hz = 1.0e8;
         },
         invalid,
         "ramp.author_sample_rate_hz"},
        {"a non-finite origin",
         [](auto& c) { c.ramp.origin_s = std::nan(""); },
         invalid,
         "ramp.origin_s"},
        {"negative history ramps",
         [](auto& c) { c.ramp.history_ramps = -1; },
         invalid,
         "ramp.history_ramps"},
        {"a triangle ramp rate above 1 / duration_s (pairs shorter than two ramps)",
         [&](auto& c) {
           triangle(c);
           c.timing.prf_hz = 6.25e4;  // 3200 authoring samples, below the 4000-sample ramp
         },
         invalid,
         "timing.prf_hz"},
        {"a triangle ramp interval off the authoring grid (6000.06 samples)",
         [&](auto& c) {
           triangle(c);
           c.timing.prf_hz = 33333.0;
         },
         invalid,
         "timing.prf_hz"},
        {"a triangle ramp off the authoring grid (4000.2 samples)",
         [&](auto& c) {
           triangle(c);
           c.ramp.duration_s = 2.0001e-5;
         },
         invalid,
         "ramp.duration_s"},
        {"a negative transmit antenna",
         [&](auto& c) { c.ramp.tx_sequence = negative; },
         invalid,
         "ramp.tx_sequence[1]"},
        {"4097 sequence entries",
         [&](auto& c) { c.ramp.tx_sequence = long_sequence; },
         invalid,
         "ramp.tx_sequence"},
        {"a sawtooth interval shorter than the ramp",
         [](auto& c) { c.timing.prf_hz = 60000.0; },
         invalid,
         "timing.prf_hz"},
        {"an odd triangle ramp count",
         [&](auto& c) {
           triangle(c);
           c.timing.pulses = 7;
         },
         invalid,
         "timing.pulses"},
        {"a ramp count that is no whole number of repetitions",
         [&](auto& c) {
           tdm(c);
           c.ramp.tx_sequence = four;
           c.timing.pulses = 6;
         },
         invalid,
         "ramp.tx_sequence"},
        {"a sequence naming a missing antenna",
         [&](auto& c) {
           tdm(c);
           c.ramp.tx_sequence = beyond;
         },
         invalid,
         "ramp.tx_sequence[1]"},
        {"a single transmit antenna named 1",
         [&](auto& c) { c.ramp.tx_sequence = beyond; },
         invalid,
         "ramp.tx_sequence[1]"},
        {"an antenna the sequence never names",
         [&](auto& c) {
           tdm(c);
           c.ramp.tx_sequence = zero;
         },
         invalid,
         "antenna.array.tx_offsets_body_m"},
        {"one and several transmit offsets",
         [&](auto& c) {
           tdm(c);
           c.antenna.array->tx_offset_body_m = Vec3{0.0, 0.0, 0.0};
         },
         invalid,
         "antenna.array.tx_offsets_body_m"},
        {"a negative sample delay",
         [](auto& c) { c.timing.sample_delay_s = -1.0e-6; },
         invalid,
         "timing.sample_delay_s"},
        {"history ramps with a negative sample delay",
         [](auto& c) {
           c.ramp.history_ramps = 1;
           c.timing.sample_delay_s = -1.0e-6;
         },
         invalid,
         "timing.sample_delay_s"},
        {"samples past the ramp end",
         [](auto& c) { c.timing.samples = 78; },
         invalid,
         "timing.samples"},
        {"a delay sampling",
         [](auto& c) {
           c.advanced.synthesis.delay_sampling = sim::DelaySampling::analytic_fractional;
         },
         invalid,
         "advanced.synthesis"},
        {"the direct path without an array",
         [](auto& c) {
           c.antenna.array.reset();
           c.advanced.synthesis.direct_path = true;
         },
         invalid,
         "advanced.synthesis.direct_path"},
        {"the direct path with a receive element at the transmit origin",
         [](auto& c) { c.advanced.synthesis.direct_path = true; },
         invalid,
         "advanced.synthesis.direct_path"},
        {"the direct path with a receive element on a TDM antenna",
         [&](auto& c) {
           c.antenna.array = sim::ReceiveArray{on_antenna, std::nullopt, apart};
           c.ramp.tx_sequence = pair;
           c.advanced.synthesis.direct_path = true;
         },
         invalid,
         "advanced.synthesis.direct_path"},
        {"a first window without one ID to spare",
         [](auto& c) { c.timing.first_window = std::numeric_limits<std::int64_t>::max() - 7; },
         StatusCode::work_limit,
         "timing.first_window"}};
    if (detail::receiver_hardware_available())
      table.push_back({"STC",
                       [](auto& c) { c.receiver.stc = sim::Stc{.range_m = 100.0}; },
                       unsupported,
                       "receiver.stc"});
    Simulator simulator;
    for (const Refusal& refusal : table) {
      sim::SimulatorConfig config = radar.config(0);
      refusal.edit(config);
      expect(simulator.setup(config), refusal.code, simulator, refusal.path, refusal.label);
    }
    sim::SimulatorConfig fmcw_family = radar.config(0);
    fmcw_family.waveform.family = sim::WaveformFamily::fmcw;
    (void)simulator.setup(fmcw_family);
    require(std::strstr(simulator.last_error().message, "SimulatorConfig::mode") != nullptr,
            "the fmcw family refusal does not name the mode");
    std::printf("%zu FMCW refusals with their codes and paths\n", table.size());

    // A triangle off its authoring grid is refused with the nearest whole counts; each
    // suggested value, read back from the message, is on the grid (3333 Hz is 60006.0006
    // samples at 200 MHz, where ten significant digits would land off the grid again). At 4008
    // samples, 1 / prf_hz rounds just below duration_s; the pair is compared in samples.
    const auto not_off_grid = [&](sim::SimulatorConfig& config, const std::string& label) {
      const bool refused = !is_ok(simulator.setup(config));
      const std::string path = simulator.last_error().path;
      require(!refused || (path != "timing.prf_hz" && path != "ramp.duration_s"),
              label + ": refused at " + path + ": " + simulator.last_error().message);
    };
    for (const double prf_hz : {3333.0, 33333.0}) {
      sim::SimulatorConfig config = radar.config(0);
      triangle(config);
      config.timing.prf_hz = prf_hz;
      expect(simulator.setup(config),
             StatusCode::invalid_argument,
             simulator,
             "timing.prf_hz",
             "a triangle ramp interval off the grid");
      const std::string message = simulator.last_error().message;
      std::size_t at = message.find("such as prf_hz ");
      require(at != std::string::npos, "no suggestion in '" + message + "'");
      at += std::strlen("such as prf_hz");
      int count = 0;
      while (at != std::string::npos) {
        char* end = nullptr;
        config.timing.prf_hz = std::strtod(message.c_str() + at + 1, &end);
        not_off_grid(config, "the suggested prf_hz " + std::to_string(config.timing.prf_hz));
        ++count;
        at = message.find(" or ", static_cast<std::size_t>(end - message.c_str()));
        if (at != std::string::npos) at += 3;
      }
      require(count == 2, "two suggestions in '" + message + "'");
    }
    sim::SimulatorConfig samples_4008 = radar.config(0);
    triangle(samples_4008);
    samples_4008.ramp.duration_s = 20.04e-6;
    samples_4008.timing.prf_hz = 49900.199600798405;
    not_off_grid(samples_4008, "a back-to-back triangle of 4008 samples");

    // The last ADC sample just before the ramp end (76 samples: 19.75 us of a 20 us ramp) is
    // accepted; 78 samples (the last at 20.25 us) are refused above.
    sim::SimulatorConfig last_sample = radar.config(0);
    last_sample.timing.samples = 76;
    ok(simulator.setup(last_sample), simulator, "76 samples within the ramp");
    // The direct path with every receive element away from the TDM antennas runs.
    sim::SimulatorConfig direct = radar.config(0);
    direct.antenna.array = sim::ReceiveArray{off_antenna, std::nullopt, apart};
    direct.ramp.tx_sequence = pair;
    direct.advanced.synthesis.direct_path = true;
    ok(simulator.setup(direct), simulator, "the direct path with the elements apart");
    ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
    ok(simulator.execute(), simulator, "a dwell with the direct path");

    // The pulsed waveform's family fields are not read: an unchecked family is accepted.
    sim::SimulatorConfig ignored = radar.config(0);
    ignored.waveform.family = sim::WaveformFamily::lfm;
    ignored.waveform.duration_s = -1;
    ok(simulator.setup(ignored), simulator, "a pulsed waveform's fields are ignored");

    // The ID bound: a first window leaving one ID to spare runs one dwell; the next is
    // refused and the Simulator stays usable.
    sim::SimulatorConfig edge = radar.config(std::numeric_limits<std::int64_t>::max() - 9);
    ok(simulator.setup(edge), simulator, "the last representable first window");
    ok(simulator.update_targets(radar.targets.update()), simulator, "targets");
    ok(simulator.execute(), simulator, "the dwell at the ID bound");
    expect(simulator.execute(),
           StatusCode::work_limit,
           simulator,
           "timing.first_window",
           "the dwell beyond the ID bound");
    sim::NextDwell next;
    ok(simulator.next_dwell(next), simulator, "next_dwell after the ID refusal");

    // The first dwell after setup() with nothing pending runs the prepared pipeline; the
    // second is built for its identity.
    Simulator prepared;
    ok(prepared.setup(radar.config(0)), prepared, "setup");
    ok(prepared.execute(), prepared, "the first dwell");
    detail::DwellRecord record;
    require(detail::dwell_record(prepared, record) && record.route == detail::Route::prepared,
            "the first dwell did not run the prepared pipeline");
    ok(prepared.execute(), prepared, "the second dwell");
    require(detail::dwell_record(prepared, record) && record.route == detail::Route::rebuilt &&
                record.reason == kDechirped,
            "the second dwell was not rebuilt for the dechirped timeline");
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.pulse_doppler

  void pulse_doppler() {
    Base base;
    Simulator simulator;
    ok(simulator.setup(base.config()), simulator, "setup");
    ok(simulator.update_targets(base.targets()), simulator, "targets");
    ok(simulator.execute(), simulator, "dwell 0");
    ok(simulator.execute(), simulator, "dwell 1");
    const Dwell dwell = typed_dwell(simulator);
    for (std::size_t p = 0; p < dwell.pulse_info.size(); ++p)
      require(dwell.pulse_info[p].transmission_id == 65 + static_cast<std::int64_t>(p) &&
                  dwell.pulse_info[p].waveform_id == 0 && dwell.pulse_info[p].transmit_antenna == 0,
              "pulse-Doppler pulse " + std::to_string(p) +
                  ": another transmission ID, law or "
                  "antenna");

    const std::vector<Vec3> rx{{0.0, -0.01, 0.0}, {0.0, 0.01, 0.0}};
    const std::vector<Vec3> one{{0.0, 0.005, 0.0}};
    sim::SimulatorConfig single = base.config();
    single.antenna.array = sim::ReceiveArray{rx, one.front(), {}};
    sim::SimulatorConfig rows = base.config();
    rows.antenna.array = sim::ReceiveArray{rx, std::nullopt, one};
    const auto run = [&](const sim::SimulatorConfig& config) {
      return run_simulator(config, [&](Simulator& s) {
        ok(s.update_targets(base.targets()), s, "targets");
      });
    };
    same(run(rows), run(single), "one row of tx_offsets_body_m against tx_offset_body_m");
    const std::vector<Vec3> two{{0.0, 0.0, 0.0}, {0.0, 0.005, 0.0}};
    rows.antenna.array = sim::ReceiveArray{rx, std::nullopt, two};
    expect(simulator.setup(rows),
           StatusCode::not_supported,
           simulator,
           "antenna.array.tx_offsets_body_m",
           "several transmit antennas in pulse-Doppler");
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.cost

  // Targets in a ring 50 to 150 m out, static, on two knots covering 1 s.
  struct Ring {
    std::vector<double> times{-1.0e-3, 1.0};
    std::vector<std::vector<Vec3>> positions;
    std::vector<sim::TargetTrajectory> targets;
    explicit Ring(std::size_t count) : positions(count) {
      for (std::size_t i = 0; i < count; ++i) {
        const double angle = 0.01 * static_cast<double>(i);
        const double range = 50.0 + static_cast<double>(i % 100);
        positions[i] = {{range * std::cos(angle), range * std::sin(angle), 0.0},
                        {range * std::cos(angle), range * std::sin(angle), 0.0}};
        sim::TargetTrajectory target;
        target.id = static_cast<std::int64_t>(i) + 1;
        target.position_m = positions[i];
        targets.push_back(target);
      }
    }
    sim::TargetUpdate update() const { return {{Epoch{kEpoch}, times}, targets}; }
  };

  // setup(), the first dwell and the mean of `dwells` later dwells, s.
  void time_dwells(const std::string& label,
                   const sim::SimulatorConfig& config,
                   const sim::TargetUpdate& targets,
                   int dwells) {
    Simulator simulator;
    auto start = std::chrono::steady_clock::now();
    ok(simulator.setup(config), simulator, label + ": setup");
    const double setup_s = seconds_since(start);
    ok(simulator.update_targets(targets), simulator, label + ": targets");
    start = std::chrono::steady_clock::now();
    ok(simulator.execute(), simulator, label + ": dwell 0");
    const double first_s = seconds_since(start);
    detail::DwellRecord record;
    start = std::chrono::steady_clock::now();
    for (int k = 0; k < dwells; ++k) ok(simulator.execute(), simulator, label + ": dwell");
    const double later_s = seconds_since(start) / dwells;
    require(detail::dwell_record(simulator, record), "dwell_record");
    const char* route = record.route == detail::Route::in_place  ? "in place"
                        : record.route == detail::Route::rebuilt ? "rebuilt"
                                                                 : "prepared";
    std::printf(
        "%-58s setup %8.1f ms, first dwell %8.1f ms (with a rebuild for the targets), "
        "later dwell %8.1f ms (%s)\n",
        label.c_str(),
        setup_s * 1e3,
        first_s * 1e3,
        later_s * 1e3,
        route);
  }

  void cost() {
    const PointExample example([] {
      sim::Ramp ramp;
      ramp.duration_s = 2.0e-5;
      ramp.slope_hz_per_s = 3.0e12;
      return ramp;
    }());
    // The example's radar with a static platform and five static targets, so the knots cover
    // every timed dwell.
    sim::SimulatorConfig small = example.config();
    small.platforms = {};
    const Ring five(5);
    time_dwells("FMCW example radar, [8, 8, 64], 5 targets", small, five.update(), 10);
    for (const std::size_t count : {std::size_t{10}, std::size_t{100}}) {
      const Ring ring(count);
      const std::vector<Vec3> rx = half_wavelength_rows(8);
      sim::SimulatorConfig fmcw;
      fmcw.mode = sim::Mode::fmcw;
      fmcw.timing.prf_hz = 10000.0;
      fmcw.timing.pulses = 256;
      fmcw.timing.samples = 1024;
      fmcw.timing.sample_rate_hz = 2.0e7;
      fmcw.timing.sample_delay_s = 1.0e-6;
      fmcw.waveform.carrier_hz = 77.0e9;
      fmcw.ramp.duration_s = 6.0e-5;
      fmcw.ramp.slope_hz_per_s = 1.0e12;
      fmcw.antenna.array = sim::ReceiveArray{rx, std::nullopt, {}};
      fmcw.receiver.noise = sim::Noise{};
      fmcw.epoch = Epoch{kEpoch};
      time_dwells("FMCW [8, 256, 1024], " + std::to_string(count) + " targets",
                  fmcw,
                  ring.update(),
                  5);
      sim::SimulatorConfig pd = fmcw;
      pd.mode = sim::Mode::pulse_doppler;
      pd.waveform.family = sim::WaveformFamily::lfm;
      pd.waveform.duration_s = 1.0e-6;
      pd.waveform.bandwidth_hz = 1.0e7;
      time_dwells("pulse-Doppler [8, 256, 1024], " + std::to_string(count) + " targets",
                  pd,
                  ring.update(),
                  5);
    }
  }

  // ------------------------------------------------------------------------------------------
  // fmcw.initial

  void initial() {
    sim::Ramp ramp;
    ramp.duration_s = 2.0e-5;
    ramp.slope_hz_per_s = 3.0e12;
    const PointExample typed(ramp);
    sim::SimulatorConfig config = typed.config();
    config.targets = typed.targets.update();
    const Dwell given = initial_agrees(config, "FMCW targets in the configuration");
    agree(given,
          run_example(example_from_scenario(kPointExample)),
          "fmcw-scenario.yaml against the configuration's targets");
    // Dwell 1 after a target update: rebuilt (a dechirped timeline), as after the updates. The
    // platform stands at the origin here, so its knots need not cover dwell 1.
    const Knotted later(kPointTargets, Epoch{kEpoch}, -1.0e-3, 4.0e-3);
    config.platforms = {};
    Simulator from_config;
    ok(from_config.setup(config), from_config, "setup with targets");
    ok(from_config.execute(), from_config, "dwell 0");
    ok(from_config.update_targets(later.update()), from_config, "update_targets");
    ok(from_config.execute(), from_config, "dwell 1");
    expect_route(from_config, detail::Route::rebuilt, kDechirped, "FMCW dwell 1");
    Simulator from_updates;
    sim::SimulatorConfig bare = config;
    bare.targets.reset();
    ok(from_updates.setup(bare), from_updates, "setup");
    ok(from_updates.update_targets(typed.targets.update()), from_updates, "update_targets 0");
    ok(from_updates.execute(), from_updates, "dwell 0");
    ok(from_updates.update_targets(later.update()), from_updates, "update_targets 1");
    ok(from_updates.execute(), from_updates, "dwell 1");
    same(typed_dwell(from_config), typed_dwell(from_updates), "FMCW dwell 1 against the updates");
    std::printf("initial: FMCW targets in the configuration run the prepared pipeline\n");
  }

  void channel_processing() {
    using namespace curf::signal;
    using curf::coordinates::Position;
    constexpr std::int64_t pulses = 64, samples = 64;
    constexpr double carrier = 77e9, light = 299792458.0;
    constexpr double wavelength = light / carrier;
    constexpr double radial_velocity = -3 * (kPrf / pulses) * wavelength / 2;
    constexpr double range = 8 * light * (4e6 / samples) / (2 * 3e12);
    constexpr double direction_x = 0.8, direction_y = 0.6;
    const std::array<TargetRow, 1> target{
        {{1,
          {range * direction_x, range * direction_y, 0},
          {radial_velocity * direction_x, radial_velocity * direction_y, 0},
          2.0,
          {1.0, 0.0},
          sim::Fluctuation::swerling_0}}};
    const Knotted trajectory(target, Epoch{kEpoch}, -1e-3, 1e-2);
    for (const auto mode : {std::array{1, 1}, std::array{1, 2}, std::array{2, 2}}) {
      const auto transmitters = mode[0], receivers = mode[1];
      const std::int64_t looks = pulses / transmitters;
      DwellRadar radar;
      radar.pulses = pulses;
      radar.rx = half_wavelength_rows(receivers);
      if (transmitters == 2) {
        radar.tx = {{0, 0, 0}, {0, wavelength, 0}};
        radar.sequence = {1, 0};
      }
      Simulator simulator;
      ok(simulator.setup(radar.config(0)), simulator, "channel processing setup");
      ok(simulator.update_targets(trajectory.update()), simulator, "channel processing targets");
      ok(simulator.execute(), simulator, "channel processing source");
      const Dwell raw = typed_dwell(simulator);
      require(raw.channels == receivers && raw.pulses == pulses && raw.samples == samples,
              "channel processing source dimensions");

      using Sample = std::complex<float>;
      const auto cells = static_cast<std::size_t>(receivers * pulses * samples);
      curf_test::Buffer<Sample> iq(cells), grouped(cells), range_profiles(cells), spectra(cells),
          compensated(cells), virtual_channels(cells);
      std::memcpy(iq.data, raw.iq.data(), raw.iq.size());
      const auto chronological_shape = std::array<std::int64_t, 3>{receivers, pulses, samples};
      const auto grouped_shape =
          std::array<std::int64_t, 4>{transmitters, receivers, looks, samples};
      const auto virtual_shape =
          std::array<std::int64_t, 3>{transmitters * receivers, looks, samples};
      const DLDevice device{kDLCUDAManaged, 0};
      const auto source = curf::make_tensor_descriptor(iq.data, chronological_shape, device);
      const auto split = curf::make_tensor_descriptor(grouped.data, grouped_shape, device);
      const auto profiles =
          curf::make_tensor_descriptor(range_profiles.data, grouped_shape, device);
      const auto rd = curf::make_tensor_descriptor(spectra.data, grouped_shape, device);
      const auto corrected = curf::make_tensor_descriptor(compensated.data, grouped_shape, device);
      const auto output =
          curf::make_tensor_descriptor(virtual_channels.data, virtual_shape, device);
      const auto schedule =
          radar.sequence.empty() ? TxSchedule::round_robin(1) : TxSchedule(radar.sequence);
      const curf_test::Stream stream;
      // The embedded simulator's dechirped IQ uses the opposite beat and Doppler
      // signs from the canonical F1 convention for this waveform.
      conjugate<float>(source.dl_tensor(), source.dl_tensor(), stream.value);
      deinterleave_tdm<float>(source.dl_tensor(), split.dl_tensor(), schedule, 1, 0, stream.value);
      range_fft<float>(split.dl_tensor(), profiles.dl_tensor(), stream.value);
      doppler_fft<float>(profiles.dl_tensor(), rd.dl_tensor(), stream.value);
      compensate_tdm<float>(rd.dl_tensor(),
                            corrected.dl_tensor(),
                            schedule,
                            assume_principal_interval,
                            0,
                            2,
                            SpectrumOrdering::centered,
                            stream.value);
      const std::array<Position, 2> tx{{{0, 0, 0}, {0, wavelength, 0}}};
      const std::array<Position, 2> rx{{{0, 0, 0}, {0, wavelength / 2, 0}}};
      assemble_virtual<float>(corrected.dl_tensor(),
                              {std::span(tx).first(transmitters),
                               std::span(rx).first(receivers),
                               AssemblyPolicy::keep_all},
                              output.dl_tensor(),
                              0,
                              1,
                              stream.value);
      curf_test::check(cudaStreamSynchronize(stream.value));
      const auto geometry = curf::coordinates::virtual_array({std::span(tx).first(transmitters),
                                                              std::span(rx).first(receivers),
                                                              AssemblyPolicy::keep_all},
                                                             wavelength);
      const auto channel_count = static_cast<std::int64_t>(geometry.positions.size());
      curf_test::Buffer<float> direction(3);
      curf_test::Buffer<Sample> steering(channel_count);
      curf_test::Buffer<std::uint8_t> direction_valid(1);
      direction[0] = static_cast<float>(std::sqrt(1 - direction_y * direction_y));
      direction[1] = static_cast<float>(direction_y);
      const auto direction_view =
          curf::make_tensor_descriptor(direction.data, std::array<std::int64_t, 2>{1, 3}, device);
      const auto steering_view =
          curf::make_tensor_descriptor(steering.data,
                                       std::array<std::int64_t, 2>{1, channel_count},
                                       device);
      const auto direction_mask = curf_test::vector_view(direction_valid, 1);
      steering_vectors<float>(geometry,
                              direction_view.dl_tensor(),
                              steering_view.dl_tensor(),
                              direction_mask.dl_tensor(),
                              stream.value);
      curf_test::check(cudaStreamSynchronize(stream.value));
      require(direction_valid[0] == 1, "Known simulator direction is valid");
      const auto expected = (looks / 2 + 3) * samples + samples - 8;
      const auto plane = looks * samples;
      const auto* peak =
          std::max_element(virtual_channels.data,
                           virtual_channels.data + plane,
                           [](Sample lhs, Sample rhs) { return std::norm(lhs) < std::norm(rhs); });
      require(peak - virtual_channels.data == expected,
              std::string("known range and velocity land in expected bins, expected ") +
                  std::to_string(expected) + " and observed " +
                  std::to_string(peak - virtual_channels.data));
      for (int tx_index = 0; tx_index < transmitters; ++tx_index) {
        for (int rx_index = 0; rx_index < receivers; ++rx_index) {
          const auto sample =
              virtual_channels[(tx_index * receivers + rx_index) * plane + expected];
          const double phase =
              2 * std::numbers::pi * direction_y * (tx[tx_index].y + rx[rx_index].y) / wavelength;
          const auto response = steering[tx_index * receivers + rx_index];
          require(std::abs(std::arg(sample / (*peak * response))) < 0.08,
                  "Public steering predicts the simulator's relative channel phase");
          const auto observed = std::arg(sample / *peak);
          require(std::abs(std::remainder(observed - phase, 2 * std::numbers::pi)) < 0.08,
                  "known look direction matches virtual-channel phase");
        }
      }
    }
  }

  std::complex<double> iq_sample(const Dwell& dwell, std::int64_t index) {
    std::array<float, 2> parts{};
    std::memcpy(parts.data(), dwell.iq.data() + index * sizeof(parts), sizeof(parts));
    return {parts[0], parts[1]};
  }

  void ddm() {
    constexpr std::array<double, 2> offsets{0.0, 0.5}, initial{0.25, -0.75};
    constexpr std::array<double, 8> codes{0.1, -0.4, 1.8, 0.7, -0.5, 0.2, -0.1, 2.3};
    constexpr std::array<Vec3, 2> tx{{{0.02, 0.0, 0.0}, {0.02, 0.007, 0.0}}};
    for (const bool triangle : {false, true}) {
      DwellRadar radar;
      radar.tx.assign(tx.begin(), tx.end());
      radar.pulses_per_block = 3;  // Split a triangle pair across adjacent blocks.
      if (triangle) {
        radar.ramp.sweep = sim::Sweep::triangle;
        radar.ramp.author_sample_rate_hz = 2.0e8;
        radar.ramp.ddm_phase_codes_rad = codes;
        radar.ramp_yaml =
            "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, sweep: triangle, "
            "author_sample_rate_hz: 2.0e8, ddm: {num_tx: 2, "
            "phase_codes_rad: " +
            reals_text(codes) + "}}";
      } else {
        radar.ramp.ddm_doppler_offsets = offsets;
        radar.ramp.ddm_initial_phase_rad = initial;
        radar.ramp_yaml =
            "ramp: {duration_s: 2.0e-5, slope_hz_per_s: 3.0e12, "
            "ddm: {num_tx: 2, doppler_offsets: " +
            reals_text(offsets) + ", initial_phase_rad: " + reals_text(initial) + "}}";
      }

      // Both independently simulated TXs must share each ramp's Swerling draw.
      const sim::TargetUpdate targets = radar.targets.update();
      sim::SimulatorConfig config = radar.config(9);
      config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::off};
      Simulator simulator;
      ok(simulator.setup(config), simulator, "DDM setup");
      ok(simulator.update_targets(targets), simulator, "DDM targets");
      ok(simulator.execute(), simulator, "DDM execute");
      const Dwell coded = typed_dwell(simulator);
      sim::DdmDescription metadata;
      ok(simulator.ddm_description(metadata), simulator, "DDM capture metadata");
      require(metadata.triangle == triangle && metadata.ramps == radar.pulses &&
                  metadata.num_tx == 2 && metadata.tx_offsets_body_m.size() == tx.size() &&
                  metadata.rx_offsets_body_m.size() == radar.rx.size(),
              "DDM metadata differs from the configured dwell");

      sim::SimulatorConfig uncoded = config;
      uncoded.ramp.ddm_doppler_offsets = {};
      uncoded.ramp.ddm_initial_phase_rad = {};
      uncoded.ramp.ddm_phase_codes_rad = {};
      std::array<Dwell, 2> independent;
      for (std::size_t source = 0; source < tx.size(); ++source) {
        uncoded.antenna.array = sim::ReceiveArray{radar.rx, tx[source], {}};
        independent[source] = typed_run(uncoded, targets);
      }
      double max_error = 0, peak = 0;
      for (std::int64_t rx = 0; rx < coded.channels; ++rx) {
        for (std::int64_t ramp = 0; ramp < coded.pulses; ++ramp) {
          const auto code_index = static_cast<std::size_t>(triangle ? ramp / 2 : ramp);
          for (std::int64_t i = 0; i < coded.samples; ++i) {
            const auto index = (rx * coded.pulses + ramp) * coded.samples + i;
            std::complex<double> truth{};
            for (std::size_t source = 0; source < tx.size(); ++source) {
              const double phase = triangle
                                       ? codes[source * 4 + code_index]
                                       : initial[source] + 2 * std::numbers::pi * offsets[source] *
                                                               static_cast<double>(code_index);
              truth += iq_sample(independent[source], index) * std::polar(1.0, -phase);
            }
            max_error = std::max(max_error, std::abs(iq_sample(coded, index) - truth));
            peak = std::max(peak, std::abs(truth));
          }
        }
      }
      require(peak > 0 && max_error / peak < 2e-6, "DDM differs from coded single-TX echoes");

      // Use the same receiver phase table, noise and Swerling settings in both paths.
      radar.phases.assign(static_cast<std::size_t>(radar.pulses), 0.35);
      const Dwell embedded = typed_run(radar.config(9), radar.targets.update());
      const Example yaml = example_from_scenario_text(triangle ? "DDM triangle" : "DDM sawtooth",
                                                      radar.scenario(kEpoch, 9, 3));
      agree(embedded, run_example(yaml, kEpoch), "FMCW DDM YAML and embedded parity");
    }
  }

  void ddm_point_truth() {
    constexpr int chirps = 64, samples = 64, range_bin = 8;
    constexpr double light = 299792458.0, carrier = 77e9, sample_rate = 4e6;
    constexpr double slope = 3e12, turn = 2 * std::numbers::pi, delay = 1e-6;
    constexpr double wavelength = light / carrier;
    constexpr double range_m = light * range_bin * sample_rate / (2 * slope * samples);
    constexpr double bearing_x = 0.8, bearing_y = 0.6;
    constexpr std::array offsets{0.0, 0.5}, initial{0.38, -0.94};
    for (const bool nonlinear : {false, true}) {
      const int velocity_bin = nonlinear ? -3 : 3;
      const double velocity_mps = -velocity_bin * kPrf * wavelength / (2 * chirps);
      const std::array<TargetRow, 1> targets{
          {{1,
            {range_m * bearing_x, range_m * bearing_y, 0},
            {velocity_mps * bearing_x, velocity_mps * bearing_y, 0},
            2.0,
            {1, 0},
            sim::Fluctuation::swerling_0}}};
      const Knotted target(targets, Epoch{kEpoch}, -1e-3, 1e-2);
      DwellRadar radar;
      radar.pulses = chirps;
      radar.rx = {{0, 0, 0}, {0, wavelength / 2, 0}};
      radar.tx = {{0, 0, 0}, {0, wavelength, 0}};
      std::array<double, 2 * chirps> phases{};
      for (int tx = 0; tx < 2; ++tx)
        for (int k = 0; k < chirps; ++k)
          phases[tx * chirps + k] = nonlinear ? -std::numbers::pi * (2 * tx + 1) * k * k / chirps
                                              : initial[tx] + turn * offsets[tx] * k;
      if (nonlinear)
        radar.ramp.ddm_phase_codes_rad = phases;
      else {
        radar.ramp.ddm_doppler_offsets = offsets;
        radar.ramp.ddm_initial_phase_rad = initial;
      }
      sim::SimulatorConfig config = radar.config(9);
      config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::off};
      const Dwell actual = typed_run(config, target.update());
      const double wavelength_adc =
          light / (carrier + slope * (delay + (samples - 1) / (2 * sample_rate)));
      const double voltage =
          std::sqrt(16.0 * 9.0 * 2.0 / std::pow(4 * std::numbers::pi, 3)) * wavelength_adc;
      for (int rx = 0; rx < 2; ++rx) {
        std::array<std::complex<double>, chirps> observed{}, expected{};
        double peak = 0, error = 0;
        for (int k = 0; k < chirps; ++k) {
          const double r = range_m + velocity_mps * k / kPrf;
          for (int s = 0; s < samples; ++s) {
            const double u = delay + s / sample_rate;
            std::complex<double> truth{};
            for (int tx = 0; tx < 2; ++tx) {
              // Two-leg geometry and the continuous positive-frequency chirp.
              const double rt = std::hypot(r * bearing_x, r * bearing_y - radar.tx[tx][1]);
              const double rr = std::hypot(r * bearing_x, r * bearing_y - radar.rx[rx][1]);
              const double tau = (rt + rr) / light;
              const double phase = turn * tau * (carrier + slope * (u - tau / 2));
              truth += std::polar(voltage / (rt * rr), phases[tx * chirps + k] - phase);
            }
            const auto iq = std::conj(iq_sample(actual, (rx * chirps + k) * samples + s));
            peak = std::max(peak, std::abs(truth));
            error = std::max(error, std::abs(iq - truth));
            const auto range_weight = std::polar(1.0, turn * range_bin * s / samples);
            observed[k] += iq * range_weight;
            expected[k] += truth * range_weight;
          }
        }
        require(peak > 0 && error / peak < 3e-6,
                "coherent DDM IQ differs from the two-leg point-target oracle");
        std::array<double, samples> range_power{};
        for (int bin = 0; bin < samples; ++bin) {
          std::complex<double> coeff{};
          for (int s = 0; s < samples; ++s)
            coeff += std::conj(iq_sample(actual, rx * chirps * samples + s)) *
                     std::polar(1.0, -turn * bin * s / samples);
          range_power[bin] = std::norm(coeff);
        }
        require(std::max_element(range_power.begin(), range_power.end()) - range_power.begin() ==
                    samples - range_bin,
                "DDM point peak is at the wrong beat bin");
        for (int tx = 0; tx < 2; ++tx) {
          std::array<double, chirps> power{};
          std::complex<double> actual_peak{}, expected_peak{};
          for (int d = 0; d < chirps; ++d) {
            std::complex<double> actual_bin{}, expected_bin{};
            for (int k = 0; k < chirps; ++k) {
              const auto weight = std::polar(1.0, -turn * d * k / chirps - phases[tx * chirps + k]);
              actual_bin += observed[k] * weight;
              expected_bin += expected[k] * weight;
            }
            power[d] = std::norm(actual_bin);
            if (d == (velocity_bin + chirps) % chirps) {
              actual_peak = actual_bin;
              expected_peak = expected_bin;
            }
          }
          if (nonlinear) {
            require(std::max_element(power.begin(), power.end()) - power.begin() ==
                        (velocity_bin + chirps) % chirps,
                    "nonlinear DDM per-TX peak is at the wrong radial velocity");
          } else {
            // After derotation the selected TX occupies the band around DC and the
            // other TX occupies the band around Nyquist. Search this TX's band only.
            const auto band_end = power.begin() + chirps / 4;
            const auto band_wrap = power.end() - chirps / 4;
            const auto positive_peak = std::max_element(power.begin(), band_end);
            const auto negative_peak = std::max_element(band_wrap, power.end());
            const auto selected_peak =
                *positive_peak >= *negative_peak ? positive_peak : negative_peak;
            require(selected_peak - power.begin() == (velocity_bin + chirps) % chirps,
                    "linear DDM per-TX peak is at the wrong radial velocity");
          }
          require(std::abs(actual_peak - expected_peak) < std::abs(expected_peak) * 3e-6,
                  "DDM per-TX peak differs in amplitude or phase");
        }
      }
    }
  }

  void ddm_lookback() {
    DwellRadar radar;
    radar.pulses_per_block = 3;
    radar.ramp.history_ramps = 1;
    radar.rx = {{0, 0, 0}};
    // At a 49.5 us round trip, the previous 20 us ramp is the only
    // emission received in the ADC interval at every window after the first.
    constexpr double range = 299792458.0 * 49.5e-6 / 2;
    const std::array<TargetRow, 1> target{
        {{1, {range, 0, 0}, {0, 0, 0}, 1, {1, 0}, sim::Fluctuation::swerling_0}}};
    const Knotted trajectory(target, Epoch{kEpoch}, -1e-3, 2e-3);
    sim::SimulatorConfig config = radar.config(9);
    config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::off};
    const Dwell uncoded = typed_run(config, trajectory.update());
    constexpr std::array offset{0.25};
    config.ramp.ddm_doppler_offsets = offset;
    config.antenna.array.reset();
    Simulator simulator;
    ok(simulator.setup(config), simulator, "single-TX DDM setup");
    sim::DdmDescription description{};
    require(simulator.ddm_description(description).code == StatusCode::invalid_argument &&
                std::strstr(simulator.last_error().message, "no completed FMCW DDM dwell"),
            "DDM metadata should explain why an unfinished dwell has no description");
    ok(simulator.update_targets(trajectory.update()), simulator, "single-TX DDM target");
    ok(simulator.execute(), simulator, "single-TX DDM execute");
    ok(simulator.ddm_description(description), simulator, "single-TX DDM description");
    require(description.num_tx == 1 && description.tx_offsets_body_m.size() == 1 &&
                description.rx_offsets_body_m.size() == 1 &&
                description.tx_offsets_body_m.front() == Vec3{} &&
                description.rx_offsets_body_m.front() == Vec3{},
            "default DDM geometry should expose a TX and RX at the origin");
    const Dwell coded = typed_dwell(simulator);
    double peak = 0, max_error = 0;
    for (std::int64_t ramp = 0; ramp < coded.pulses; ++ramp) {
      const auto weight = std::polar(1.0, -(std::numbers::pi / 2) * static_cast<double>(ramp - 1));
      for (std::int64_t i = 0; i < coded.samples; ++i) {
        const std::int64_t index = ramp * coded.samples + i;
        const auto expected = ramp ? iq_sample(uncoded, index) * weight : std::complex<double>{};
        peak = std::max(peak, std::abs(expected));
        max_error = std::max(max_error, std::abs(iq_sample(coded, index) - expected));
      }
    }
    require(peak > 0 && max_error / peak < 2e-6, "DDM look-back used the wrong emission code");
  }

  const std::map<std::string, std::function<void()>> kChecks{
      {"fmcw.example", example},
      {"fmcw.initial", initial},
      {"fmcw.sweeps", sweeps},
      {"fmcw.dwells", dwells},
      {"fmcw.swerling", swerling},
      {"fmcw.timing", timing},
      {"fmcw.updates", updates},
      {"fmcw.refusals", refusals},
      {"fmcw.pulse_doppler", pulse_doppler},
      {"fmcw.channel_processing", channel_processing},
      {"fmcw.ddm", ddm},
      {"fmcw.ddm_lookback", ddm_lookback},
      {"fmcw.ddm_point_truth", ddm_point_truth},
      {"fmcw.cost", cost}};
}  // namespace

int main(int argc, char** argv) { return simtest::run_checks(argc, argv, kChecks); }

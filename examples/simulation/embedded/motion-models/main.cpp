// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Motion models and explicit pulse times through curf::Simulator: a coastal radar on a
 * 20 m mast watches four targets that the Simulator moves itself, each by one of the scenario's
 * built-in models (sim::MotionModel), so the program hands over no knots per dwell:
 * - the radar's mast: a linear model without velocity (Platform::motion);
 * - a boat on a constant-velocity track;
 * - an aircraft on a constant-turn-rate track;
 * - a hovering helicopter: an oscillation (heave and sway) over a stationary track;
 * - a drone on a sampled model: knots given once, at setup(), covering every dwell.
 * The targets are plain targets on those bodies (TargetUpdate::plain), given in the
 * configuration (SimulatorConfig::targets), so setup() prepares the first dwell and the first
 * execute() runs it. The pulses follow a
 * staggered schedule given as explicit transmit times (Timing::pulse_times_s). The antenna looks
 * at the sector every 2 s (execute(start)); dwell 1 changes the schedule (update_timing), dwell 2
 * sends the helicopter away (update_targets without it).
 *
 * Per dwell and target the program prints the range of the strongest matched-filter lag near the
 * target's true range (its own evaluation of each model at mid-dwell) and its height above the
 * noise floor.
 *
 * Self-check (each dwell): each target present has a peak at least 13 dB above the noise floor
 * (the median lag) within two range bins (30 m) of its true range; the helicopter, once gone,
 * leaves nothing above 6 dB at its range. A failed check is printed; the program exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kSampleRate = 10.0e6;
  constexpr double kSampleDelay = 15.0e-6;  // window from 2250 m
  constexpr Vec3 kMast{0.0, 0.0, 20.0};

  // The program's own evaluation of each model at t seconds after the first dwell's start (the
  // motion reference), for the truth it compares against.
  Vec3 boat(double t) { return {3000.0 - 10.0 * t, 500.0, 2.0}; }
  Vec3 aircraft(double t) {  // 150 m/s at 800 m, heading +y, turning left at 0.05 rad/s
    const double h = std::numbers::pi / 2, w = 0.05, r = 150.0 / w;
    return {5000.0 + r * (std::sin(h + w * t) - std::sin(h)),
            -1000.0 - r * (std::cos(h + w * t) - std::cos(h)),
            800.0};
  }
  Vec3 helicopter(double t) {  // hovering at 300 m: heave 2 m over 4 s, sway 1 m over 6 s
    return {7000.0,
            1500.0 + 1.0 * std::sin(2 * std::numbers::pi * t / 6.0),
            300.0 + 2.0 * std::sin(2 * std::numbers::pi * t / 4.0)};
  }
  Vec3 drone(double t) { return {9000.0, -300.0 + 15.0 * t, 200.0}; }

  // A staggered schedule of `pulses` transmit times, cycling through `intervals`.
  std::vector<double> staggered(std::int64_t pulses, const std::vector<double>& intervals) {
    std::vector<double> times{0.0};
    for (std::int64_t k = 1; k < pulses; ++k)
      times.push_back(times.back() + intervals[static_cast<std::size_t>(k - 1) % intervals.size()]);
    return times;
  }
}  // namespace

int main() {
  // ---- The motion models (the scenario's kinematics section); model i is "m<i>". ----
  std::array<sim::MotionModel, 6> models{};
  models[0] = {.kind = sim::MotionKind::linear, .position_m = kMast};  // the mast
  models[1] = {.kind = sim::MotionKind::track,
               .position_m = boat(0),
               .track = sim::TrackKind::constant_velocity,
               .heading_rad = std::numbers::pi,  // west
               .speed_m_s = 10.0};
  models[2] = {.kind = sim::MotionKind::track,
               .position_m = aircraft(0),
               .track = sim::TrackKind::constant_turn_rate,
               .heading_rad = std::numbers::pi / 2,  // north
               .speed_m_s = 150.0,
               .turn_rate_rad_s = 0.05};
  models[3] = {.kind = sim::MotionKind::track,
               .position_m = {7000.0, 1500.0, 300.0},
               .track = sim::TrackKind::stationary};
  const std::vector<sim::Sinusoid> heave{{2.0, 4.0, 0.0}}, sway{{1.0, 6.0, 0.0}};
  models[4] = {.kind = sim::MotionKind::oscillation, .base = 3, .sway = sway, .heave = heave};
  // The drone's knots: every 0.5 s over the first 5 s, which covers the three looks.
  std::vector<double> drone_times;
  std::vector<Vec3> drone_positions, drone_velocities;
  for (int k = 0; k <= 10; ++k) {
    drone_times.push_back(0.5 * k);
    drone_positions.push_back(drone(0.5 * k));
    drone_velocities.push_back({0.0, 15.0, 0.0});
  }
  models[5] = {
      .kind = sim::MotionKind::sampled,
      .trajectory = {{curf::Epoch{kEpoch}, drone_times}, drone_positions, drone_velocities, {}}};

  // ---- The radar: a 30 x 20 degree beam along +x, a 10 us LFM of 10 MHz, staggered PRIs. ----
  const std::vector<double> first_schedule = staggered(48, {250e-6, 280e-6, 310e-6});
  sim::SimulatorConfig config;
  config.timing.prf_hz = 0;  // the times are explicit
  config.timing.pulses = 48;
  config.timing.pulse_times_s = first_schedule;
  config.timing.samples = 600;  // echo starts from 2250 m to 11.25 km
  config.timing.sample_rate_hz = kSampleRate;
  config.timing.sample_delay_s = kSampleDelay;
  config.waveform.carrier_hz = 3.0e9;  // S band
  config.waveform.peak_power_w = 25.0e3;
  config.waveform.family = sim::WaveformFamily::lfm;
  config.waveform.duration_s = 10.0e-6;
  config.waveform.bandwidth_hz = 10.0e6;
  const sim::AntennaPattern sector{.type = sim::AntennaType::analytic,
                                   .family = sim::PatternFamily::gaussian,
                                   .az_beamwidth_rad = 30.0 * kDegree,
                                   .el_beamwidth_rad = 20.0 * kDegree,
                                   .power_gain = 70.0};
  config.antenna.transmit = config.antenna.receive = sector;
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  const sim::Platform mast{.motion = 0};
  config.platforms = {&mast, 1};
  config.motions = models;
  config.scene.max_targets = 4;
  config.epoch = curf::Epoch{kEpoch};

  // ---- The targets: plain targets at the origin of their bodies. ----
  struct Named {
    const char* name;
    const char* model;
    Vec3 (*truth)(double);
  };
  const std::array<Named, 4> named{{{"boat", "track cv", boat},
                                    {"aircraft", "track turn", aircraft},
                                    {"helicopter", "oscillation", helicopter},
                                    {"drone", "sampled", drone}}};
  const std::array<sim::PlainTarget, 4> everyone{{
      {.id = 1, .rcs_sqm = 50.0, .body = 1},
      {.id = 2, .rcs_sqm = 10.0, .body = 2},
      {.id = 3, .rcs_sqm = 5.0, .body = 4},
      {.id = 4, .rcs_sqm = 1.0, .body = 5},
  }};
  const std::array<sim::PlainTarget, 3> without_helicopter{everyone[0], everyone[1], everyone[3]};
  config.targets = sim::TargetUpdate{.plain = everyone};

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", ms_since(start));
  std::printf(
      "dwell  start_ms  duration_ms  shape           execute_ms  mean_power_W  noise_W   target    "
      "  "
      "model        range_m (true)    peak_dB  change\n");

  const std::vector<double> second_schedule = staggered(48, {300e-6, 340e-6, 320e-6, 290e-6});
  const std::vector<std::complex<double>> replica = lfm_replica(config.waveform, kSampleRate);
  const double bin_m = kSpeedOfLight / 2 / kSampleRate;
  bool good = true;
  for (int index = 0; index < 3; ++index) {
    const char* change = "first dwell (prepared by setup)";
    if (index == 1) {
      sim::Timing timing = config.timing;
      timing.pulse_times_s = second_schedule;
      if (!check(simulator.update_timing(timing), simulator, "update_timing")) return 1;
      change = "pulse times";
    }
    if (index == 2) {
      if (!check(simulator.update_targets({.plain = without_helicopter}),
                 simulator,
                 "update_targets"))
        return 1;
      change = "helicopter gone";
    }
    // The antenna comes back to this sector every 2 s: each dwell starts 2 s after the last
    // one's start (execute(start); the models carry the targets along in between).
    sim::NextDwell next;
    if (!check(simulator.next_dwell(next), simulator, "next_dwell")) return 1;
    const curf::Epoch look{kEpoch + index * std::int64_t{2'000'000'000}};
    start = Clock::now();
    if (!check(simulator.execute(look), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    if (!read_dwell(simulator, dwell)) return 1;

    std::vector<double> power = range_power(dwell, 0, replica);
    std::vector<double> sorted = power;
    const auto median = sorted.begin() + static_cast<std::ptrdiff_t>(sorted.size() / 2);
    std::nth_element(sorted.begin(), median, sorted.end());
    const double floor = *median;
    const double middle = seconds(dwell.start) + next.duration_s / 2;
    for (std::size_t i = 0; i < named.size(); ++i) {
      const bool present = index < 2 || i != 2;
      const double truth = distance(kMast, named[i].truth(middle));
      const double lag = (2 * truth / kSpeedOfLight - kSampleDelay) * kSampleRate;
      const std::size_t peak = peak_lag(power, std::lround(lag) - 2, std::lround(lag) + 2);
      const double measured = kSpeedOfLight / 2 * (kSampleDelay + double(peak) / kSampleRate);
      const double above_db = db(power[peak] / floor);
      if (i == 0)
        std::printf("%5d  %8.3f  %11.3f  [%lld, %lld, %lld]  %10.2f  %12.3e  %8.2e",
                    index,
                    seconds(dwell.start) * 1e3,
                    next.duration_s * 1e3,
                    static_cast<long long>(dwell.host.channels),
                    static_cast<long long>(dwell.host.pulses),
                    static_cast<long long>(dwell.host.samples),
                    execute_ms,
                    dwell.mean_power_w,
                    dwell.noise_w);
      else
        std::printf("%*s", 85, "");
      std::printf("  %-10s  %-11s  %7.1f (%7.1f)  %7.1f  %s\n",
                  named[i].name,
                  named[i].model,
                  measured,
                  truth,
                  above_db,
                  i == 0 ? change : (present ? "" : "(absent)"));
      if (present && (above_db < 13.0 || std::abs(measured - truth) > 2 * bin_m)) {
        std::fprintf(stderr,
                     "dwell %d, %s: no peak 13 dB above the floor within 30 m of %.1f m\n",
                     index,
                     named[i].name,
                     truth);
        good = false;
      }
      if (!present && above_db > 6.0) {
        std::fprintf(stderr,
                     "dwell %d: the absent %s still shows %.1f dB\n",
                     index,
                     named[i].name,
                     above_db);
        good = false;
      }
    }
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

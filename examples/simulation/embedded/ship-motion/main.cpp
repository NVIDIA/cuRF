// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Ships riding the sea through curf::Simulator: an X-band radar on the 25 m mast of a
 * 120 m patrol ship watches a radar reflector on the wheelhouse of a 30 m tug 2 km away.
 * Both ships sail on constant-velocity tracks (the patrol ship east at 6 m/s, the tug west at
 * 4 m/s) and ride a sea-state-4 sea: each is a seakeeping model (MotionKind::seakeeping) whose
 * heave, roll and pitch the model computes from the waves under its waterplane. The radar's
 * platform moves by the patrol ship's model, its antenna offset 23 m above the ship's center of
 * gravity; the reflector is a plain target on the tug's model, given in the configuration,
 * so setup() prepares the first look (the ships' response included) and the first execute() runs
 * it. For the last look the reflector moves to the top of the tug's funnel (update_targets). The
 * sea scatters nothing here (Sea::clutter absent): it is the surface the ships ride. The radar
 * looks every 4 s (execute(start)); every dwell after the first is a pipeline built for it, which
 * computes the ships' response again from a steady start a few minutes of sea before the dwell.
 *
 * Per dwell it prints the reflector's range and radial velocity as the radar measures them
 * (matched filter, then a DFT over the pulses) next to what the two tracks alone predict: the
 * difference is the ships' motion on the waves (the mast top swings by tens of centimeters per
 * second as the patrol ship rolls, and the tug, with the sea on its beam and a roll period of
 * 6.3 s near the waves' period, swings its wheelhouse roof by meters per second).
 *
 * Self-check (each dwell): the range within two range bins (6 m) of the tracks' prediction (the
 * waves move the ships by meters at most), the radial velocity within 6 m/s of it (ship motion,
 * not another target), and in at least one dwell the radial velocity more than one Doppler bin
 * (0.06 m/s) away from it (the ships do move on the waves). A failed check is printed; the
 * program exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kCarrier = 9.41e9;
  constexpr double kWavelength = kSpeedOfLight / kCarrier;
  constexpr double kSampleRate = 60.0e6, kSampleDelay = 12.0e-6;  // window from 1.8 km
  constexpr double kPrf = 1000.0;
  // The tracks: the patrol ship's center of gravity 2 m above the waterline, the tug's 1.02 m
  // above it; the antenna 23 m above the patrol ship's center of gravity, the reflector on the
  // tug's wheelhouse roof, 7 m forward of and 12 m above the tug's.
  constexpr Vec3 kPatrolStart{0.0, 0.0, 2.0}, kPatrolVelocity{6.0, 0.0, 0.0};
  constexpr Vec3 kTugStart{40.0, 2000.0, 1.02}, kTugVelocity{-4.0, 0.0, 0.0};
  constexpr Vec3 kMastTop{0.0, 0.0, 23.0}, kReflector{7.0, 0.0, 12.0};
  constexpr Vec3 kFunnelTop{0.0, 0.0, 20.0};  // the reflector on the last look

  Vec3 along(const Vec3& start, const Vec3& velocity, const Vec3& offset, double t) {
    return {start[0] + velocity[0] * t + offset[0],
            start[1] + velocity[1] * t + offset[1],
            start[2] + velocity[2] * t + offset[2]};
  }
}  // namespace

int main() {
  // ---- The ships: a track each (models 0 and 2) and a hull riding it (models 1 and 3). ----
  std::array<sim::MotionModel, 4> models{};
  models[0] = {.kind = sim::MotionKind::track,
               .position_m = kPatrolStart,
               .track = sim::TrackKind::constant_velocity,
               .heading_rad = 0.0,
               .speed_m_s = 6.0};
  models[1] = {.kind = sim::MotionKind::seakeeping, .base = 0};
  models[1].seakeeping.hull = {.length_m = 120.0,
                               .beam_m = 15.0,
                               .draft_m = 4.5,
                               .center_of_gravity_m = {0.0, 0.0, 2.0},
                               .natural_periods_s = sim::HullModes{7.0, 11.0, 6.0},
                               .damping_ratio = {0.2, 0.1, 0.2}};
  models[2] = {.kind = sim::MotionKind::track,
               .position_m = kTugStart,
               .track = sim::TrackKind::constant_velocity,
               .heading_rad = std::numbers::pi,
               .speed_m_s = 4.0};
  models[3] = {.kind = sim::MotionKind::seakeeping, .base = 2};
  // The tug of the ship-sea example (examples/simulation/scenarios/maritime/ship-sea-sar/study/ships.py).
  models[3].seakeeping.hull = {.length_m = 24.36,
                               .beam_m = 12.14,
                               .draft_m = 3.0,
                               .center_of_gravity_m = {-2.13, 0.0, 1.02},
                               .natural_periods_s = sim::HullModes{4.20, 6.32, 3.64},
                               .damping_ratio = {0.25, 0.08, 0.25}};

  sim::SimulatorConfig config;
  config.timing.prf_hz = kPrf;
  config.timing.pulses = 256;   // 3.9 Hz Doppler bins: 0.06 m/s
  config.timing.samples = 240;  // echo starts from 1.8 km to 2.4 km
  config.timing.sample_rate_hz = kSampleRate;
  config.timing.sample_delay_s = kSampleDelay;
  config.waveform.carrier_hz = kCarrier;
  config.waveform.peak_power_w = 1000.0;
  config.waveform.family = sim::WaveformFamily::lfm;
  config.waveform.duration_s = 1.0e-6;
  config.waveform.bandwidth_hz = 50.0e6;  // 3 m range resolution
  // A 5 x 20 degree beam (26 dB), turned 90 degrees to port (toward the tug).
  const sim::AntennaPattern beam{.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 5.0 * kDegree,
                                 .el_beamwidth_rad = 20.0 * kDegree,
                                 .power_gain = 400.0,
                                 .pattern_to_body = {std::sqrt(0.5), 0.0, 0.0, std::sqrt(0.5)}};
  config.antenna.transmit = config.antenna.receive = beam;
  const std::vector<Vec3> mast_top{kMastTop};
  config.antenna.array =
      sim::ReceiveArray{.rx_offsets_body_m = mast_top, .tx_offset_body_m = kMastTop};
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  const sim::Platform patrol{.motion = 1};  // the radar moves by the patrol ship's hull
  config.platforms = {&patrol, 1};
  config.motions = models;
  // The sea the ships ride: sea state 4, waves running toward +y (on the patrol ship's beam),
  // over 2.5 km x 0.5 km at 2 m around both ships.
  sim::Sea sea;
  sea.surface.seed = 7;
  sea.surface.sea_state = 4;
  sea.surface.direction_deg = 90.0;
  sea.surface.region.center_m = std::array<double, 2>{150.0, 1000.0};
  sea.surface.region.extent_m = std::array<double, 2>{600.0, 2400.0};
  sea.surface.region.spacing_m = 2.0;
  sea.surface.second_order.enabled = false;  // no clutter: Sea::clutter stays absent
  config.sea = sea;
  config.scene.max_targets = 1;
  config.epoch = curf::Epoch{kEpoch};
  // The reflector on the tug (model 3), in the first look's configuration.
  const sim::PlainTarget reflector{.id = 1, .rcs_sqm = 100.0, .position_m = kReflector, .body = 3};
  config.targets = sim::TargetUpdate{.plain = {&reflector, 1}};

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", ms_since(start));
  std::printf(
      "dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   range_m (tracks)    "
      "radial_velocity_m_s (tracks)  wave_motion_m_s\n");

  const std::vector<std::complex<double>> replica = lfm_replica(config.waveform, kSampleRate);
  const double bin_m = kSpeedOfLight / 2 / kSampleRate;
  bool good = true, moved = false;
  for (int index = 0; index < 3; ++index) {
    const curf::Epoch look{kEpoch + index * std::int64_t{4'000'000'000}};
    // The last look: the reflector moved to the top of the tug's funnel.
    const Vec3& mount = index < 2 ? kReflector : kFunnelTop;
    const sim::PlainTarget moved_reflector{.id = 1,
                                           .rcs_sqm = 100.0,
                                           .position_m = kFunnelTop,
                                           .body = 3};
    if (index == 2 && !check(simulator.update_targets({.plain = {&moved_reflector, 1}}),
                             simulator,
                             "update_targets"))
      return 1;
    start = Clock::now();
    if (!check(simulator.execute(look), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    if (!read_dwell(simulator, dwell)) return 1;

    // Range: the strongest matched-filter lag. Velocity: the Doppler peak there, refined by a
    // parabola through the three bins around it.
    const std::vector<double> power = range_power(dwell, 0, replica);
    const std::size_t lag = peak_lag(power, 0, dwell.host.samples - 1);
    const double range = kSpeedOfLight / 2 * (kSampleDelay + double(lag) / kSampleRate);
    std::vector<std::complex<double>> slow;
    for (std::int64_t p = 0; p < dwell.host.pulses; ++p)
      slow.push_back(compress(dwell, 0, p, replica)[lag]);
    const auto n = static_cast<double>(slow.size());
    const auto spectrum = [&](double bin) {
      std::complex<double> sum = 0;
      for (std::size_t p = 0; p < slow.size(); ++p)
        sum += slow[p] * std::polar(1.0, -2 * std::numbers::pi * bin * double(p) / n);
      return std::norm(sum);
    };
    int best = 0;
    for (int b = -int(n) / 2; b < int(n) / 2; ++b)
      if (spectrum(b) > spectrum(best)) best = b;
    const double a = spectrum(best - 1), b0 = spectrum(best), c = spectrum(best + 1);
    const double bin = best + 0.5 * (a - c) / (a - 2 * b0 + c);
    // The echo's phase is -2 pi f tau: a closing target (range falling) has a positive Doppler.
    const double velocity = -bin * kPrf / n * kWavelength / 2;

    // What the tracks alone predict at mid-dwell (no waves, upright ships).
    const double t = seconds(dwell.start) + 0.5 * n / kPrf;
    const Vec3 radar = along(kPatrolStart, kPatrolVelocity, kMastTop, t);
    const Vec3 target = along(kTugStart, kTugVelocity, mount, t);
    const double track_range = distance(radar, target);
    double track_velocity = 0;
    for (int i = 0; i < 3; ++i)
      track_velocity +=
          (target[i] - radar[i]) * (kTugVelocity[i] - kPatrolVelocity[i]) / track_range;
    std::printf(
        "%5d  %8.1f  [%lld, %lld, %lld]  %10.1f  %12.3e  %8.2e  %7.1f (%7.1f)    %11.3f (%7.3f)  "
        "%25.3f\n",
        index,
        seconds(dwell.start) * 1e3,
        static_cast<long long>(dwell.host.channels),
        static_cast<long long>(dwell.host.pulses),
        static_cast<long long>(dwell.host.samples),
        execute_ms,
        dwell.mean_power_w,
        dwell.noise_w,
        range,
        track_range,
        velocity,
        track_velocity,
        velocity - track_velocity);
    if (std::abs(range - track_range) > 2 * bin_m) {
      std::fprintf(stderr,
                   "dwell %d: the reflector's range is not within 6 m of the tracks'\n",
                   index);
      good = false;
    }
    if (std::abs(velocity - track_velocity) > 6.0) {
      std::fprintf(stderr,
                   "dwell %d: the radial velocity is not within 6 m/s of the tracks'\n",
                   index);
      good = false;
    }
    if (std::abs(velocity - track_velocity) > kPrf / n * kWavelength / 2) moved = true;
  }
  if (!moved) {
    std::fprintf(stderr, "no dwell shows the ships' motion on the waves in the radial velocity\n");
    good = false;
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

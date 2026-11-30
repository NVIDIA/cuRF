// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A 77 GHz automotive FMCW radar through curf::Simulator, with TDM-MIMO: two transmit
 * antennas take turns ramp by ramp in front of four receive elements, which makes a virtual
 * array of eight elements half a wavelength apart. The radar sits in the bumper of a car waiting
 * at a junction; the car ahead pulls away and a pedestrian crosses 12 m away, 20 degrees to the
 * left. Three dwells (frames); the third has twice the ramps.
 *
 * Per dwell the program forms what an FMCW processor forms: a range FFT over each ramp's beat
 * samples, a Doppler DFT over each transmit antenna's ramps, and an angle DFT over the virtual
 * array, after removing the Doppler phase the second antenna's later ramps add. It prints the
 * beat frequency, range, radial velocity and azimuth of each target next to the truth.
 *
 * Self-check (each dwell): each target's range within one range bin (0.78 m) of the truth, its
 * radial velocity within one Doppler bin, its azimuth within 3 degrees, and the measured beat
 * frequency within one bin of slope x 2 R / c. A failed check is printed; the program exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kCarrier = 77.0e9;
  constexpr double kWavelength = kSpeedOfLight / kCarrier;  // 3.9 mm
  constexpr double kSlope = 7.5e12;                         // Hz/s: 300 MHz in 40 us
  constexpr double kSampleRate = 10.0e6;
  constexpr double kRadarHeight = 0.5;  // m: the bumper

  struct Target {
    const char* name;
    Vec3 position_m;  // at the first dwell's start
    Vec3 velocity_m_s;
    double rcs_sqm;
  };
  // The car ahead pulls away along the radar's boresight (+x); the pedestrian walks across.
  const std::array<Target, 2> kTargets{{
      {"car", {25.0, 0.0, 0.6}, {3.0, 0.0, 0.0}, 10.0},
      {"pedestrian",
       {12.0 * std::cos(20 * kDegree), 12.0 * std::sin(20 * kDegree), 1.0},
       {0.0, -1.4, 0.0},
       1.0},
  }};
  Vec3 at(const Target& target, double t) {
    return {target.position_m[0] + target.velocity_m_s[0] * t,
            target.position_m[1] + target.velocity_m_s[1] * t,
            target.position_m[2] + target.velocity_m_s[2] * t};
  }

  // The targets at constant velocity on two knots, `first_s` and `last_s` after `start`, with
  // storage for the spans the target update takes.
  struct Knots {
    std::vector<double> times;
    std::array<std::vector<Vec3>, 2> positions, velocities;
    std::vector<sim::TargetTrajectory> targets;
    curf::Epoch start{};

    Knots(curf::Epoch at_start, double first_s, double last_s)
        : times{first_s, last_s}, start(at_start) {
      const double t0 = seconds(at_start);
      for (std::size_t i = 0; i < kTargets.size(); ++i) {
        positions[i] = {at(kTargets[i], t0 + first_s), at(kTargets[i], t0 + last_s)};
        velocities[i] = {kTargets[i].velocity_m_s, kTargets[i].velocity_m_s};
        targets.push_back({.id = std::int64_t(i + 1),
                           .rcs_sqm = kTargets[i].rcs_sqm,
                           .position_m = positions[i],
                           .velocity_m_s = velocities[i]});
      }
    }
    Knots(const Knots&) = delete;
    Knots& operator=(const Knots&) = delete;
    sim::TargetUpdate update() const { return {{start, times}, targets}; }
  };

  // A DFT of `x` at normalized frequency `cycles` (cycles per sample).
  std::complex<double> dft(const std::vector<std::complex<double>>& x, double cycles) {
    std::complex<double> sum = 0, turn = 1;
    const std::complex<double> step = std::polar(1.0, -2 * std::numbers::pi * cycles);
    for (const std::complex<double>& value : x) sum += value * turn, turn *= step;
    return sum;
  }
}  // namespace

int main() {
  // Body frame of the radar: x forward (boresight), y left, z up.
  const double half = kWavelength / 2;
  const std::vector<Vec3> receive{{0.0, 0.0, 0.0},
                                  {0.0, half, 0.0},
                                  {0.0, 2 * half, 0.0},
                                  {0.0, 3 * half, 0.0}};
  const std::vector<Vec3> transmit{{0.0, 0.0, 0.0}, {0.0, 4 * half, 0.0}};
  const std::vector<std::int64_t> sequence{0, 1};  // ramp k transmits from antenna k mod 2

  sim::SimulatorConfig config;
  config.mode = sim::Mode::fmcw;
  config.timing.prf_hz = 20000.0;  // one ramp every 50 us
  config.timing.pulses = 128;      // 64 ramps per transmit antenna
  config.timing.samples = 256;     // 25.6 us of beat signal per ramp
  config.timing.sample_rate_hz = kSampleRate;
  config.timing.sample_delay_s = 2.0e-6;
  config.ramp.duration_s = 40.0e-6;
  config.ramp.slope_hz_per_s = kSlope;
  config.ramp.tx_sequence = sequence;
  config.waveform.carrier_hz = kCarrier;
  config.waveform.peak_power_w = 0.1;  // 20 dBm
  // Patch arrays: 60 degrees wide in azimuth, 15 degrees in elevation, 17 dB.
  const sim::AntennaPattern patch{.type = sim::AntennaType::analytic,
                                  .family = sim::PatternFamily::gaussian,
                                  .az_beamwidth_rad = 60.0 * kDegree,
                                  .el_beamwidth_rad = 15.0 * kDegree,
                                  .power_gain = 50.0};
  config.antenna.transmit = config.antenna.receive = patch;
  config.antenna.array =
      sim::ReceiveArray{.rx_offsets_body_m = receive, .tx_offsets_body_m = transmit};
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 10.0};
  // The radar stands still in the bumper, 0.5 m up: a linear motion model without velocity.
  const sim::MotionModel bumper{.position_m = {0.0, 0.0, kRadarHeight}};
  const sim::Platform car{.motion = 0};
  config.motions = {&bumper, 1};
  config.platforms = {&car, 1};
  config.scene.max_targets = 4;
  config.scene.max_knots = 4;
  config.epoch = curf::Epoch{kEpoch};
  // The first dwell's targets, so setup() prepares that dwell: knots over its ramps, from the
  // start to the next ramp after the last (pulses / prf_hz for a sawtooth from origin 0).
  const Knots first(config.epoch,
                    0.0,
                    static_cast<double>(config.timing.pulses) / config.timing.prf_hz);
  config.targets = first.update();

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", ms_since(start));
  std::printf(
      "dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   target      "
      "beat_kHz (expected)  range_m (true)    velocity_m_s (true)  azimuth_deg (true)\n");

  bool good = true;
  for (int index = 0; index < 3; ++index) {
    if (index == 2) {  // twice the ramps: finer velocity resolution
      sim::Timing timing = config.timing;
      timing.pulses = 256;
      if (!check(simulator.update_timing(timing), simulator, "update_timing")) return 1;
    }
    // From the second dwell on, the targets on two knots over the dwell (the first dwell's are
    // in the configuration).
    sim::NextDwell next;
    if (!check(simulator.next_dwell(next), simulator, "next_dwell")) return 1;
    const double t0 = seconds(next.start);
    if (index > 0) {
      const Knots knots(next.start, next.first_query_s, next.duration_s);
      if (!check(simulator.update_targets(knots.update()), simulator, "update_targets")) return 1;
    }

    start = Clock::now();
    if (!check(simulator.execute(), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    if (!read_dwell(simulator, dwell)) return 1;
    const std::int64_t ramps = dwell.host.pulses, samples = dwell.host.samples;
    const std::int64_t per_tx = ramps / 2;
    const double ramp_interval = 1.0 / config.timing.prf_hz;

    // Range FFT of every ramp of every channel: beat frequency bin k is k fs / samples.
    std::vector<std::vector<std::complex<double>>> range(  // [channel * ramps + ramp][bin]
        static_cast<std::size_t>(dwell.host.channels * ramps));
    for (std::int64_t c = 0; c < dwell.host.channels; ++c)
      for (std::int64_t p = 0; p < ramps; ++p) {
        std::vector<std::complex<double>> beat(static_cast<std::size_t>(samples));
        for (std::int64_t s = 0; s < samples; ++s)
          beat[static_cast<std::size_t>(s)] = dwell.at(c, p, s);
        std::vector<std::complex<double>>& row = range[static_cast<std::size_t>(c * ramps + p)];
        for (std::int64_t k = 0; k < samples / 2; ++k)
          row.push_back(dft(beat, static_cast<double>(k) / static_cast<double>(samples)));
      }

    const double bin_hz = kSampleRate / static_cast<double>(samples);
    const double bin_m = bin_hz * kSpeedOfLight / (2 * kSlope);
    const double velocity_bin = kWavelength / (2 * static_cast<double>(per_tx) * 2 * ramp_interval);
    const double middle = t0 + next.duration_s / 2;
    for (std::size_t i = 0; i < kTargets.size(); ++i) {
      const Vec3 where = at(kTargets[i], middle);
      const Vec3 radar{0.0, 0.0, kRadarHeight};
      const double true_range = distance(where, radar);
      const Vec3 v = kTargets[i].velocity_m_s;
      const double true_velocity =
          (v[0] * where[0] + v[1] * where[1] + v[2] * (where[2] - kRadarHeight)) / true_range;
      const double true_azimuth = std::atan2(where[1], where[0]) / kDegree;
      const double expected_beat = kSlope * 2 * true_range / kSpeedOfLight;

      // The range bin: the strongest within 3 m of the truth, power summed over every ramp and
      // channel.
      const auto truth_bin = static_cast<std::int64_t>(std::lround(expected_beat / bin_hz));
      std::int64_t bin = truth_bin;
      double best = -1;
      for (std::int64_t k = truth_bin - 4; k <= truth_bin + 4; ++k) {
        double power = 0;
        for (const auto& row : range) power += std::norm(row[static_cast<std::size_t>(k)]);
        if (power > best) best = power, bin = k;
      }
      // Doppler: a DFT over each virtual element's ramps (every second ramp), at the strongest
      // velocity. A receding target (positive radial velocity) beats at +2 v / lambda: the beat
      // is LO x conj(RX).
      std::vector<std::vector<std::complex<double>>> slow(8);  // virtual element tx * 4 + rx
      for (std::int64_t c = 0; c < 4; ++c)
        for (std::int64_t p = 0; p < ramps; ++p)
          slow[static_cast<std::size_t>((p % 2) * 4 + c)].push_back(
              range[static_cast<std::size_t>(c * ramps + p)][static_cast<std::size_t>(bin)]);
      const auto per_tx_ramps = static_cast<double>(per_tx);
      double best_doppler = -1, doppler_hz = 0;
      for (std::int64_t d = -per_tx / 2; d < per_tx / 2; ++d) {
        const auto cycles = static_cast<double>(d) / per_tx_ramps;
        double power = 0;
        for (const auto& x : slow) power += std::norm(dft(x, cycles));
        if (power > best_doppler) best_doppler = power, doppler_hz = cycles / (2 * ramp_interval);
      }
      // Angle: the virtual array at that velocity, the second antenna's ramps (one interval
      // later) brought back by their Doppler phase. Element y_v = tx_y + rx_y sees a phase of
      // -2 pi y_v sin(az) / lambda.
      std::vector<std::complex<double>> snapshot;
      for (std::size_t e = 0; e < 8; ++e) {
        std::complex<double> value = dft(slow[e], doppler_hz * 2 * ramp_interval);
        if (e >= 4) value *= std::polar(1.0, -2 * std::numbers::pi * doppler_hz * ramp_interval);
        snapshot.push_back(value);
      }
      double best_angle = -1, azimuth = 0;
      for (int step = -240; step <= 240; ++step) {  // -60 to 60 degrees by 0.25
        const double a = 0.25 * step;
        std::complex<double> sum = 0;
        for (std::size_t e = 0; e < 8; ++e)
          sum += snapshot[e] * std::polar(1.0,
                                          2 * std::numbers::pi * half * double(e) *
                                              std::sin(a * kDegree) / kWavelength);
        if (std::norm(sum) > best_angle) best_angle = std::norm(sum), azimuth = a;
      }
      const double beat = static_cast<double>(bin) * bin_hz;
      const double measured_range = beat * kSpeedOfLight / (2 * kSlope);
      const double velocity = doppler_hz * kWavelength / 2;

      if (i == 0)
        std::printf("%5d  %8.3f  [%lld, %lld, %lld]  %10.2f  %12.3e  %8.2e",
                    index,
                    seconds(dwell.start) * 1e3,
                    static_cast<long long>(dwell.host.channels),
                    static_cast<long long>(ramps),
                    static_cast<long long>(samples),
                    execute_ms,
                    dwell.mean_power_w,
                    dwell.noise_w);
      else
        std::printf("%*s", 74, "");
      std::printf("  %-10s  %7.1f (%7.1f)    %6.2f (%6.2f)    %6.2f (%6.2f)        %6.2f (%6.2f)\n",
                  kTargets[i].name,
                  beat * 1e-3,
                  expected_beat * 1e-3,
                  measured_range,
                  true_range,
                  velocity,
                  true_velocity,
                  azimuth,
                  true_azimuth);
      const auto fail = [&](const char* what, double measured, double truth, double limit) {
        if (std::abs(measured - truth) <= limit) return;
        std::fprintf(stderr,
                     "dwell %d, %s: %s %.3f is not within %.3f of %.3f\n",
                     index,
                     kTargets[i].name,
                     what,
                     measured,
                     limit,
                     truth);
        good = false;
      };
      fail("range (m)", measured_range, true_range, bin_m);
      fail("beat frequency (Hz)", beat, expected_beat, bin_hz);
      fail("radial velocity (m/s)", velocity, true_velocity, velocity_bin);
      fail("azimuth (deg)", azimuth, true_azimuth, 3.0);
    }
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

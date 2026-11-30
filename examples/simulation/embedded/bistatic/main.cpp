// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Bistatic pulse-Doppler through curf::Simulator: an L-band surveillance radar on a
 * 15 m tower transmits; a receiver on an aircraft 8 km away, flying north at 1500 m, listens.
 * Both watch an airliner at 5 km altitude. The configuration carries the first dwell's world
 * (the receiver's and the airliner's knots over it and both beams on the airliner), so setup()
 * prepares that dwell. From the second dwell on the program hands the Simulator the receiver
 * aircraft's knots over the dwell (update_platform with the receiver's entity ID; the
 * transmitter stands still on a motion model) and the airliner's (update_targets), steers the
 * transmit beam and the receive beam each in its own platform's frame (update_beam with a side),
 * and runs the dwell.
 *
 * Per dwell it prints the bistatic range sum R_t + R_r and Doppler of the strongest
 * matched-filter return on the receiver next to their true values from its own flight model.
 *
 * Self-check (each dwell): the range-Doppler peak (matched filter, then a DFT over the pulses)
 * stands at least 20 dB above the noise there; the range sum is within two range bins (60 m) of the
 * truth, and the Doppler within one Doppler bin of the truth (wrapped into the PRF). A failed check
 * is printed; the program exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kCarrier = 1.3e9;  // L band
  constexpr double kWavelength = kSpeedOfLight / kCarrier;
  constexpr double kSampleRate = 10.0e6;
  constexpr double kSampleDelay = 60.0e-6;  // window from a range sum of 18 km
  constexpr double kPrf = 4000.0;
  constexpr std::int64_t kTransmitter = 1, kReceiver = 2;  // entity IDs

  struct State {
    Vec3 position_m, velocity_m_s;
  };
  constexpr Vec3 kTower{0.0, 0.0, 15.0};
  // The receiver aircraft: 8 km east of the tower, 1500 m up, flying north (+y) at 60 m/s.
  State receiver(double t) { return {{8000.0, -1000.0 + 60.0 * t, 1500.0}, {0.0, 60.0, 0.0}}; }
  // The airliner: at 5 km altitude, flying west at 200 m/s.
  State airliner(double t) { return {{12000.0 - 200.0 * t, 6000.0, 5000.0}, {-200.0, 0.0, 0.0}}; }

  double range_rate(const State& from, const State& to) {
    const Vec3 d{to.position_m[0] - from.position_m[0],
                 to.position_m[1] - from.position_m[1],
                 to.position_m[2] - from.position_m[2]};
    const double r = std::hypot(d[0], d[1], d[2]);
    double rate = 0;
    for (int i = 0; i < 3; ++i) rate += d[i] * (to.velocity_m_s[i] - from.velocity_m_s[i]) / r;
    return rate;
  }

  // Azimuth of `to` seen from `from`, in a body frame whose x axis points along `heading_rad`.
  double azimuth(const Vec3& from, const Vec3& to, double heading_rad) {
    return std::remainder(std::atan2(to[1] - from[1], to[0] - from[0]) - heading_rad,
                          2 * std::numbers::pi);
  }

  // The airliner on two knots, `first_s` and `last_s` after `start`, with storage for the spans
  // the target update takes.
  struct Flight {
    std::vector<double> ends;
    std::vector<Vec3> position, velocity;
    sim::TargetTrajectory target;
    curf::Epoch start{};
    Flight(curf::Epoch at, double first_s, double last_s) : ends{first_s, last_s}, start(at) {
      const double t0 = seconds(at);
      position = {airliner(t0 + first_s).position_m, airliner(t0 + last_s).position_m};
      velocity = {airliner(t0).velocity_m_s, airliner(t0).velocity_m_s};
      target = {.id = 1, .rcs_sqm = 20.0, .position_m = position, .velocity_m_s = velocity};
    }
    Flight(const Flight&) = delete;
    Flight& operator=(const Flight&) = delete;
    sim::TargetUpdate update() const { return {{start, ends}, {&target, 1}}; }
  };

  // Each side's beam on the airliner at `t`, in azimuth only, in its own platform's frame (the
  // receiver heads north).
  sim::Beams beams_on_airliner(double t) {
    return {{azimuth(kTower, airliner(t).position_m, 0.0), 0.0},
            {azimuth(receiver(t).position_m, airliner(t).position_m, std::numbers::pi / 2), 0.0}};
  }
}  // namespace

int main() {
  sim::SimulatorConfig config;
  config.timing.prf_hz = kPrf;  // 75 km of unambiguous range sum
  config.timing.pulses = 64;
  config.timing.samples = 400;  // range sums 18 km to 30 km
  config.timing.sample_rate_hz = kSampleRate;
  config.timing.sample_delay_s = kSampleDelay;
  config.waveform.carrier_hz = kCarrier;
  config.waveform.peak_power_w = 20.0e3;
  config.waveform.family = sim::WaveformFamily::lfm;
  config.waveform.duration_s = 10.0e-6;
  config.waveform.bandwidth_hz = 5.0e6;  // 30 m bins of range sum at 10 MHz
  // The surveillance radar's beam: 3 degrees in azimuth, a 20 degree fan in elevation, 30 dB.
  // Only azimuth is steered: a bistatic analytic pattern must not be pitched or rolled.
  config.antenna.transmit = {.type = sim::AntennaType::analytic,
                             .family = sim::PatternFamily::gaussian,
                             .az_beamwidth_rad = 3.0 * kDegree,
                             .el_beamwidth_rad = 20.0 * kDegree,
                             .power_gain = 1000.0};
  // The receiver: a 30 degree by 40 degree beam (15 dB) on the aircraft.
  config.antenna.receive = {.type = sim::AntennaType::analytic,
                            .family = sim::PatternFamily::gaussian,
                            .az_beamwidth_rad = 30.0 * kDegree,
                            .el_beamwidth_rad = 40.0 * kDegree,
                            .power_gain = 30.0};
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  // The transmitter stands on its tower (a linear motion model without velocity); the receiver
  // starts on knots over the first dwell (heading north: attitude 90 degrees about z) so that
  // later knots re-arm the pipeline in place.
  const sim::MotionModel tower{.position_m = kTower};
  const double first_s = static_cast<double>(config.timing.pulses) / kPrf;
  const std::vector<double> first_times{0.0, first_s};
  const std::vector<Vec3> first_path{receiver(0).position_m, receiver(first_s).position_m};
  const std::vector<Vec3> first_velocity{receiver(0).velocity_m_s, receiver(first_s).velocity_m_s};
  const std::array<double, 4> north{std::cos(std::numbers::pi / 4),
                                    0.0,
                                    0.0,
                                    std::sin(std::numbers::pi / 4)};
  const std::vector<std::array<double, 4>> first_attitude{north, north};
  const std::array<sim::Platform, 2> platforms{
      sim::Platform{.role = sim::PlatformRole::transmitter, .entity_id = kTransmitter, .motion = 0},
      sim::Platform{.role = sim::PlatformRole::receiver,
                    .entity_id = kReceiver,
                    .trajectory = {{curf::Epoch{kEpoch}, first_times},
                                   first_path,
                                   first_velocity,
                                   first_attitude}}};
  config.motions = {&tower, 1};
  config.platforms = platforms;
  config.scene.max_targets = 2;
  config.scene.max_knots = 8;
  config.epoch = curf::Epoch{kEpoch};
  // The airliner over the first dwell and both beams on it from the dwell's middle.
  const Flight first_flight(config.epoch, 0.0, first_s);
  config.targets = first_flight.update();
  config.beam = beams_on_airliner(first_s / 2);

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", ms_since(start));
  std::printf(
      "dwell  start_ms  shape           execute_ms  mean_power_W  noise_W   peak_SNR_dB  "
      "range_sum_m (true)    "
      "doppler_Hz (true)  tx_beam_deg  rx_beam_deg  change\n");

  sim::Waveform waveform = config.waveform;
  bool good = true;
  for (int index = 0; index < 3; ++index) {
    sim::NextDwell next;
    if (!check(simulator.next_dwell(next), simulator, "next_dwell")) return 1;
    const double t0 = seconds(next.start);
    const char* change =
        index == 0 ? "first dwell (prepared by setup)" : "receiver knots, airliner, beams";

    // The receiver's knots over this dwell (the first dwell's are in the configuration).
    std::vector<double> times;
    std::vector<Vec3> path, velocity;
    std::vector<std::array<double, 4>> attitude;
    for (int k = 0; k < 5; ++k) {
      times.push_back(next.first_query_s + (next.duration_s - next.first_query_s) * k / 4);
      path.push_back(receiver(t0 + times.back()).position_m);
      velocity.push_back(receiver(t0 + times.back()).velocity_m_s);
      attitude.push_back(north);
    }
    if (index > 0 &&
        !check(
            simulator.update_platform(kReceiver, {{next.start, times}, path, velocity, attitude}),
            simulator,
            "update_platform"))
      return 1;
    // The airliner on two knots over the dwell, and each side's beam on it from the dwell's
    // middle (the first dwell's are in the configuration).
    const double middle = t0 + next.duration_s / 2;
    const sim::Beams beams = beams_on_airliner(middle);
    const double tx_az = beams.transmit.azimuth_rad, rx_az = beams.receive.azimuth_rad;
    if (index > 0) {
      const Flight flight(next.start, next.first_query_s, next.duration_s);
      if (!check(simulator.update_targets(flight.update()), simulator, "update_targets") ||
          !check(simulator.update_beam(sim::AntennaSide::transmit, beams.transmit),
                 simulator,
                 "update_beam") ||
          !check(simulator.update_beam(sim::AntennaSide::receive, beams.receive),
                 simulator,
                 "update_beam"))
        return 1;
    }
    if (index == 2) {  // a shorter pulse: 5 us at the same bandwidth
      waveform.duration_s = 5.0e-6;
      if (!check(simulator.update_waveform(waveform), simulator, "update_waveform")) return 1;
      change = "receiver knots, airliner, beams, 5 us pulse";
    }

    start = Clock::now();
    if (!check(simulator.execute(), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    if (!read_dwell(simulator, dwell)) return 1;

    // Range sum: the strongest matched-filter lag. Doppler: a DFT over the pulses at that lag.
    const std::vector<std::complex<double>> pulse = lfm_replica(waveform, kSampleRate);
    const std::vector<double> power = range_power(dwell, 0, pulse);
    const std::size_t lag = peak_lag(power, 0, dwell.host.samples - 1);
    std::vector<std::complex<double>> slow;
    for (std::int64_t p = 0; p < dwell.host.pulses; ++p)
      slow.push_back(compress(dwell, 0, p, pulse)[lag]);
    double best = -1, doppler = 0;
    const auto pulses = static_cast<double>(dwell.host.pulses);
    for (int d = -32; d < 32; ++d) {
      std::complex<double> sum = 0;
      for (std::size_t p = 0; p < slow.size(); ++p)
        sum += slow[p] * std::polar(1.0, -2 * std::numbers::pi * d * double(p) / pulses);
      if (std::norm(sum) > best) best = std::norm(sum), doppler = d * kPrf / pulses;
    }
    // The range-Doppler peak against the noise at the same place: noise of power N per sample
    // leaves the matched filter with N E (E the replica's energy) and the Doppler DFT with
    // pulses x N E.
    double replica_energy = 0;
    for (const std::complex<double>& value : pulse) replica_energy += std::norm(value);
    const double snr_db = db(best / (pulses * dwell.noise_w * replica_energy));
    const double range_sum =
        kSpeedOfLight * (kSampleDelay + static_cast<double>(lag) / kSampleRate);
    // The truth at mid-dwell: R_t + R_r, and Doppler -(dR_t/dt + dR_r/dt) / lambda wrapped into
    // [-PRF/2, PRF/2) (the echo's phase is -2 pi f tau).
    const State plane = airliner(middle), rx = receiver(middle);
    const State tx{kTower, {0.0, 0.0, 0.0}};
    const double true_sum =
        distance(kTower, plane.position_m) + distance(rx.position_m, plane.position_m);
    const double true_doppler =
        std::remainder(-(range_rate(tx, plane) + range_rate(rx, plane)) / kWavelength, kPrf);
    std::printf(
        "%5d  %8.3f  [%lld, %lld, %lld]  %10.2f  %12.3e  %8.2e  %11.1f  %8.1f (%8.1f)  %7.1f "
        "(%7.1f)  "
        "%11.2f  %11.2f  %s\n",
        index,
        seconds(dwell.start) * 1e3,
        static_cast<long long>(dwell.host.channels),
        static_cast<long long>(dwell.host.pulses),
        static_cast<long long>(dwell.host.samples),
        execute_ms,
        dwell.mean_power_w,
        dwell.noise_w,
        snr_db,
        range_sum,
        true_sum,
        doppler,
        true_doppler,
        tx_az / kDegree,
        rx_az / kDegree,
        change);
    if (!(snr_db >= 20.0)) {
      std::fprintf(stderr, "dwell %d: the peak is only %.1f dB above the noise\n", index, snr_db);
      good = false;
    }
    if (std::abs(range_sum - true_sum) > 2 * kSpeedOfLight / kSampleRate) {
      std::fprintf(stderr, "dwell %d: the range sum is not within two bins of the truth\n", index);
      good = false;
    }
    if (std::abs(std::remainder(doppler - true_doppler, kPrf)) > kPrf / pulses) {
      std::fprintf(stderr, "dwell %d: the Doppler is not within one bin of the truth\n", index);
      good = false;
    }
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

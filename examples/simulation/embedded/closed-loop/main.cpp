// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A closed loop around curf::Simulator: an X-band pulse-Doppler radar on a moving
 * ship watches two aircraft, one in a coordinated turn and one flying straight in. The
 * configuration carries the first dwell's world (the aircraft and the ship on knots over it), so
 * setup() prepares that dwell and the first execute() runs it as prepared. From the second dwell
 * on the program asks the Simulator which interval to cover, evaluates its own flight model at
 * knots over that interval, hands the trajectories over, sometimes changes the phase code,
 * steers the beam or changes the PRF, runs the dwell and reads the raw receive IQ back.
 *
 * Per dwell it prints the start, the shape, the time execute() took, the mean sample power,
 * the declared noise power, and the ranges of the two strongest returns of a matched filter
 * on channel 0 next to the true ranges of the two aircraft at mid-dwell. It checks each dwell
 * (verify_dwell): the shape is the one the timing asks for, the mean power is above 1.5 times
 * the noise power, and each aircraft has a matched-filter peak within two range bins of its
 * true range; a failed check is printed and the program exits with 1.
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <curf/simulator/simulator.hpp>
#include <numbers>
#include <vector>

namespace sim = curf::sim;
using Vec3 = std::array<double, 3>;
using Chip = std::array<double, 2>;

namespace {
  constexpr double kSpeedOfLight = 299792458.0;         // m/s
  constexpr std::int64_t kEpoch = 1400000000000000000;  // GPS ns of the first dwell
  constexpr double kSampleRate = 10.0e6;                // Hz: one sample per chip
  constexpr double kSampleDelay = 5.0e-6;               // s: the window starts at 750 m
  constexpr std::int64_t kSamples = 450;                // the window ends at 7.5 km
  constexpr std::size_t kKnots = 5;                     // knots per trajectory update
  constexpr int kDwells = 8;

  // Print a refused or failed call with the Simulator's detail; false on failure.
  bool check(curf::Status status, const curf::Simulator& simulator, const char* call) {
    if (curf::is_ok(status)) return true;
    const curf::config::Error& error = simulator.last_error();
    std::fprintf(stderr, "%s: %s [%s: %s]\n", call, status.message, error.path, error.message);
    return false;
  }

  // The caller's flight model, in the scene frame (x, y horizontal, z up), t in seconds after
  // kEpoch.
  struct State {
    Vec3 position_m, velocity_m_s;
  };

  // The ship's radar: the antenna is on a mast 20 m above the sea. The ship sails along +x at
  // 8 m/s, bow along +x (identity attitude).
  State ship(double t) { return {{8.0 * t, 0.0, 20.0}, {8.0, 0.0, 0.0}}; }

  // Aircraft 1: a level coordinated turn at 200 m/s and -0.15 rad/s (about 3 g), clockwise
  // around (4000, 1500, 300) m, heading toward the ship at t = 0.
  State turning(double t) {
    const double rate = -0.15, radius = 200.0 / 0.15;
    const double angle = -std::numbers::pi / 2 + rate * t;
    return {{4000.0 + radius * std::cos(angle), 1500.0 + radius * std::sin(angle), 300.0},
            {-radius * rate * std::sin(angle), radius * rate * std::cos(angle), 0.0}};
  }

  // Aircraft 2: straight and level toward the ship at 300 m/s, from 6 km.
  State straight(double t) {
    const Vec3 start{6000.0, 600.0, 500.0}, velocity{-298.0, -34.0, 0.0};
    return {{start[0] + velocity[0] * t, start[1] + velocity[1] * t, start[2] + velocity[2] * t},
            velocity};
  }

  // The flight model at kKnots knots from first_query_s to duration_s after `start`: both
  // aircraft and the ship, with storage for the spans the update calls take.
  struct Flight {
    std::vector<double> offsets = std::vector<double>(kKnots);
    std::vector<Vec3> p1 = std::vector<Vec3>(kKnots), v1 = p1, p2 = p1, v2 = p1, ps = p1, vs = p1;
    std::array<sim::TargetTrajectory, 2> targets;
    curf::Epoch start{};

    Flight(curf::Epoch at, double first_query_s, double duration_s) : start(at) {
      const double t0 = static_cast<double>(at.gps_ns - kEpoch) * 1e-9;
      for (std::size_t k = 0; k < kKnots; ++k) {
        offsets[k] =
            first_query_s + (duration_s - first_query_s) * static_cast<double>(k) / (kKnots - 1);
        const double t = t0 + offsets[k];
        const State a = turning(t), b = straight(t), s = ship(t);
        p1[k] = a.position_m;
        v1[k] = a.velocity_m_s;
        p2[k] = b.position_m;
        v2[k] = b.velocity_m_s;
        ps[k] = s.position_m;
        vs[k] = s.velocity_m_s;
      }
      targets = {
          sim::TargetTrajectory{.id = 1, .rcs_sqm = 5.0, .position_m = p1, .velocity_m_s = v1},
          sim::TargetTrajectory{.id = 2, .rcs_sqm = 10.0, .position_m = p2, .velocity_m_s = v2}};
    }
    Flight(const Flight&) = delete;
    Flight& operator=(const Flight&) = delete;
    sim::TrajectoryTimes knots() const { return {start, offsets}; }
    sim::TargetUpdate update() const { return {knots(), targets}; }
    sim::PlatformTrajectory platform() const { return {knots(), ps, vs, {}}; }
  };

  double distance(const Vec3& a, const Vec3& b) {
    return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  }

  // 13-chip codes of unit magnitude: Barker-13 and P4.
  std::vector<Chip> barker13() {
    std::vector<Chip> chips;
    for (const int sign : {1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1})
      chips.push_back({double(sign), 0.0});
    return chips;
  }
  std::vector<Chip> p4_13() {
    std::vector<Chip> chips;
    for (int k = 0; k < 13; ++k) {
      const double phase = std::numbers::pi * k * k / 13.0 - std::numbers::pi * k;
      chips.push_back({std::cos(phase), std::sin(phase)});
    }
    return chips;
  }

  // Matched filter on channel 0 (one sample per chip), summed incoherently over the pulses;
  // returns the ranges of the two strongest lags at least four lags apart.
  std::array<double, 2> two_peaks(const sim::DwellOutput& host, const std::vector<Chip>& chips) {
    const auto* iq = static_cast<const std::complex<float>*>(host.data);  // channel 0 first
    const auto lags = static_cast<std::size_t>(host.samples) - chips.size() + 1;
    std::vector<double> energy(lags, 0.0);
    for (std::int64_t pulse = 0; pulse < host.pulses; ++pulse) {
      const std::complex<float>* row = iq + pulse * host.samples;
      for (std::size_t lag = 0; lag < lags; ++lag) {
        std::complex<double> sum = 0.0;
        for (std::size_t k = 0; k < chips.size(); ++k)
          sum += std::complex<double>(row[lag + k]) *
                 std::conj(std::complex<double>(chips[k][0], chips[k][1]));
        energy[lag] += std::norm(sum);
      }
    }
    const auto first =
        static_cast<std::size_t>(std::max_element(energy.begin(), energy.end()) - energy.begin());
    std::size_t second = first == 0 ? 1 : 0;
    for (std::size_t lag = 0; lag < lags; ++lag)
      if ((lag + 4 <= first || lag >= first + 4) && energy[lag] > energy[second]) second = lag;
    const auto range = [](std::size_t lag) {
      return kSpeedOfLight / 2 * (kSampleDelay + static_cast<double>(lag) / kSampleRate);
    };
    return {range(first), range(second)};
  }

  // Self-checks of one dwell: its shape is [channels, pulses, kSamples], its mean sample power
  // is above 1.5 times the noise power (both aircraft are in the beam), and each true range
  // has a matched-filter peak within two range bins (2 x 15 m). Prints what failed.
  bool verify_dwell(int dwell,
                    const sim::DwellOutput& host,
                    std::int64_t channels,
                    std::int64_t pulses,
                    double mean_power_w,
                    double noise_w,
                    const std::array<double, 2>& peaks,
                    const std::array<double, 2>& truth) {
    bool good = true;
    if (host.channels != channels || host.pulses != pulses || host.samples != kSamples) {
      std::fprintf(stderr,
                   "dwell %d: shape is not [%lld, %lld, %lld]\n",
                   dwell,
                   static_cast<long long>(channels),
                   static_cast<long long>(pulses),
                   static_cast<long long>(kSamples));
      good = false;
    }
    if (!(mean_power_w > 1.5 * noise_w)) {
      std::fprintf(stderr,
                   "dwell %d: mean power %.3e W is not above 1.5 x noise %.3e W\n",
                   dwell,
                   mean_power_w,
                   noise_w);
      good = false;
    }
    const double bin_m = kSpeedOfLight / 2 / kSampleRate;
    for (const double range : truth)
      if (std::min(std::abs(peaks[0] - range), std::abs(peaks[1] - range)) > 2 * bin_m) {
        std::fprintf(stderr,
                     "dwell %d: no peak within %.0f m of the true range %.1f m\n",
                     dwell,
                     2 * bin_m,
                     range);
        good = false;
      }
    return good;
  }
}  // namespace

int main() {
  // ---- The radar (every value SI; defaults as in a scenario file). ----
  const std::vector<Chip> barker = barker13(), p4 = p4_13();
  sim::SimulatorConfig config;
  config.timing.prf_hz = 5000.0;
  config.timing.pulses = 256;
  config.timing.samples = kSamples;
  config.timing.sample_rate_hz = kSampleRate;
  config.timing.sample_delay_s = kSampleDelay;
  config.waveform.carrier_hz = 9.5e9;
  config.waveform.peak_power_w = 10.0e3;
  config.waveform.family = sim::WaveformFamily::phase_code;
  config.waveform.chip_duration_s = 1.0 / kSampleRate;
  config.waveform.chips = barker;
  // A Gaussian beam 10 degrees wide (26 dB gain) on transmit and receive, boresight along the
  // body +x axis.
  sim::AntennaPattern beam{.type = sim::AntennaType::analytic,
                           .family = sim::PatternFamily::gaussian,
                           .az_beamwidth_rad = 10.0 * std::numbers::pi / 180,
                           .el_beamwidth_rad = 10.0 * std::numbers::pi / 180,
                           .power_gain = 400.0};
  config.antenna.transmit = config.antenna.receive = beam;
  // Four receive channels, half a wavelength apart along the body y axis.
  const double spacing = kSpeedOfLight / config.waveform.carrier_hz / 2;
  const std::vector<Vec3> elements{{0.0, 1.5 * spacing, 0.0},
                                   {0.0, 0.5 * spacing, 0.0},
                                   {0.0, -0.5 * spacing, 0.0},
                                   {0.0, -1.5 * spacing, 0.0}};
  config.antenna.array = sim::ReceiveArray{.rx_offsets_body_m = elements};
  // Thermal noise k T F B at 290 K, noise factor 3, over the sample rate.
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  // Room for 4 targets and 8 knots before an update rebuilds.
  config.scene.max_targets = 4;
  config.scene.max_knots = 8;
  config.epoch = curf::Epoch{kEpoch};
  // The first dwell's world: the aircraft and the ship (one monostatic platform) on knots over
  // the first dwell, [0, pulses / PRF] after the epoch (a pulse-Doppler dwell without history
  // pulses or jitter queries nothing else). setup() prepares that dwell with them.
  const Flight first(config.epoch,
                     0.0,
                     static_cast<double>(config.timing.pulses) / config.timing.prf_hz);
  config.targets = first.update();
  const std::array<sim::Platform, 1> platforms{sim::Platform{.trajectory = first.platform()}};
  config.platforms = platforms;

  // Caller-owned device storage for the dwells from dwell 4 on, large enough for any dwell of
  // this program (4 channels, at most 256 pulses). Declared before the Simulator, so it is
  // freed after the Simulator is destroyed.
  struct DeviceBuffer {
    void* data = nullptr;
    ~DeviceBuffer() { cudaFree(data); }
  } storage;
  const std::size_t storage_bytes = elements.size() * 256 * kSamples * sizeof(std::complex<float>);
  if (cudaMalloc(&storage.data, storage_bytes) != cudaSuccess) {
    std::fprintf(stderr, "cudaMalloc of the caller storage failed\n");
    return 1;
  }

  curf::Simulator simulator;
  auto start = std::chrono::steady_clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf(
      "setup: %.1f ms\n",
      std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
  std::printf(
      "dwell  start_ms  shape            execute_ms  storage  mean_power_W  noise_W"
      "   peak_ranges_m    truth_ranges_m   change\n");

  const std::vector<Chip>* code = &barker;     // the code the matched filter uses
  std::int64_t pulses = config.timing.pulses;  // the pulses of the next dwell
  for (int dwell = 0; dwell < kDwells; ++dwell) {
    const char* change = dwell == 0 ? "first dwell (prepared by setup)" : "knots";
    // 1. Updates that change the dwell's timing come first: next_dwell() reports the interval
    //    with them applied.
    if (dwell == 5) {
      sim::Timing timing = config.timing;
      timing.prf_hz = 4000.0;
      timing.pulses = 200;
      if (!check(simulator.update_timing(timing), simulator, "update_timing")) return 1;
      pulses = timing.pulses;
      change = "knots, PRF 4 kHz, 200 pulses";
    }

    // 2. The dwell the next execute() runs and the interval its knots must cover.
    sim::NextDwell next;
    if (!check(simulator.next_dwell(next), simulator, "next_dwell")) return 1;
    const double t0 = static_cast<double>(next.start.gps_ns - kEpoch) * 1e-9;

    // 3. From the second dwell on, the flight model at kKnots knots from first_query_s to
    //    duration_s after the start (the first dwell's are in the configuration).
    if (dwell > 0) {
      const Flight flight(next.start, next.first_query_s, next.duration_s);
      if (!check(simulator.update_targets(flight.update()), simulator, "update_targets") ||
          !check(simulator.update_platform(flight.platform()), simulator, "update_platform"))
        return 1;
    }

    // 4. Sometimes a new phase code of the same length (applied in place), a beam pointed at
    //    aircraft 1 (a rebuild), or caller storage for the output.
    if (dwell == 3 || dwell == 6) {
      code = dwell == 3 ? &p4 : &barker;
      sim::Waveform waveform = config.waveform;
      waveform.chips = *code;
      if (!check(simulator.update_waveform(waveform), simulator, "update_waveform")) return 1;
      change = dwell == 3 ? "knots, P4 code" : "knots, Barker code, beam";
    }
    if (dwell == 2 || dwell == 6) {
      const Vec3 from = ship(t0).position_m, to = turning(t0).position_m;
      const Vec3 d{to[0] - from[0], to[1] - from[1], to[2] - from[2]};
      const sim::Beam toward{std::atan2(d[1], d[0]), std::atan2(d[2], std::hypot(d[0], d[1]))};
      if (!check(simulator.update_beam(toward), simulator, "update_beam")) return 1;
      if (dwell == 2) change = "knots, beam";
    }
    if (dwell == 4) {
      const sim::OutputStorage caller{storage.data, storage_bytes, curf::Device::cuda};
      if (!check(simulator.set_output_storage(caller), simulator, "set_output_storage")) return 1;
      change = "knots, caller storage";
    }

    // 5. Run the dwell; execute() returns when all of its IQ is written.
    start = std::chrono::steady_clock::now();
    if (!check(simulator.execute(), simulator, "execute")) return 1;
    const double execute_ms =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();

    // 6. The dwell on the device (for a consumer kernel) and on the host (for this printout).
    sim::DwellOutput device, host;
    curf::Epoch begin{};
    double noise_w = 0;
    if (!check(simulator.device_output(device), simulator, "device_output") ||
        !check(simulator.host_output(host), simulator, "host_output") ||
        !check(simulator.dwell_start(begin), simulator, "dwell_start") ||
        !check(simulator.noise_power(noise_w), simulator, "noise_power"))
      return 1;
    const auto* iq = static_cast<const std::complex<float>*>(host.data);
    const std::size_t count = host.bytes / sizeof(std::complex<float>);
    double power = 0;
    for (std::size_t i = 0; i < count; ++i) power += std::norm(std::complex<double>(iq[i]));
    const std::array<double, 2> peaks = two_peaks(host, *code);
    const double middle = t0 + next.duration_s / 2;
    const Vec3 radar = ship(middle).position_m;
    const std::array<double, 2> truth{distance(radar, turning(middle).position_m),
                                      distance(radar, straight(middle).position_m)};
    const double mean_power_w = power / static_cast<double>(count);
    std::printf(
        "%5d  %8.3f  [%lld, %lld, %lld]  %10.2f  %-7s  %12.3e  %8.2e  %7.1f %7.1f  "
        "%7.1f %7.1f   %s\n",
        dwell,
        static_cast<double>(begin.gps_ns - kEpoch) * 1e-6,
        static_cast<long long>(host.channels),
        static_cast<long long>(host.pulses),
        static_cast<long long>(host.samples),
        execute_ms,
        device.data == storage.data ? "caller" : "library",
        mean_power_w,
        noise_w,
        peaks[0],
        peaks[1],
        truth[0],
        truth[1],
        change);
    const auto channels = static_cast<std::int64_t>(elements.size());
    if (!verify_dwell(dwell, host, channels, pulses, mean_power_w, noise_w, peaks, truth)) return 1;
  }
  std::puts("every dwell passed its checks");
  return 0;
}

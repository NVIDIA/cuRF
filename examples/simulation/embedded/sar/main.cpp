// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SAR through curf::Simulator, in fast time and in stepped frequency: an X-band radar
 * on an aircraft 3 km up flies past three corner reflectors 5 km away, two apertures (dwells) in
 * each domain. After each dwell the program reads the collection description (collection()):
 * the pulse times and the antenna phase centers per pulse, the sampling, the waveform and, in
 * the frequency domain, the frequency axis and the scene reference point. That is what an image
 * former needs; the program proves it by backprojecting a small image around each reflector
 * from the raw IQ and the description alone.
 *
 * Self-check (each dwell): every reflector focuses in the backprojected image within 0.5 m of
 * where it stands, and its peak stands at least 15 dB above the image 6 m away. A failed check
 * is printed and the program exits with 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  // The aircraft: 3000 m up, 4000 m south of the scene, flying east (+x) at 100 m/s; at x = -26 m
  // at the first dwell's start so the first aperture is centered on the scene.
  Vec3 aircraft(double t) { return {-25.6 + 100.0 * t, -4000.0, 3000.0}; }
  constexpr Vec3 kVelocity{100.0, 0.0, 0.0};

  // Three trihedral corner reflectors on flat ground (z = 0), 100 m^2 each.
  constexpr std::array<Vec3, 3> kReflectors{
      {{0.0, 0.0, 0.0}, {12.0, 8.0, 0.0}, {-20.0, -6.0, 0.0}}};

  // The backprojected image at x from the description alone, with the range-compressed pulses
  // (time domain) or the frequency samples (frequency domain).
  std::complex<double> pixel(const Vec3& x,
                             const sim::SarDescription& d,
                             const std::vector<std::vector<std::complex<double>>>& compressed,
                             const Dwell& dwell) {
    std::complex<double> sum = 0;
    for (std::int64_t p = 0; p < d.pulses; ++p) {
      const auto i = static_cast<std::size_t>(p);
      const double tau =
          (distance(x, d.transmit_position_m[i]) + distance(x, d.receive_position_m[i])) /
          kSpeedOfLight;
      if (d.domain == sim::SampleDomain::time) {
        // Echo of delay tau peaks at lag (tau - sample_delay) fs, carrier phase -2 pi fc tau.
        const double lag = (tau - d.sample_delay_s) * d.sample_rate_hz;
        const auto l = static_cast<std::size_t>(std::floor(lag));
        if (l + 1 >= compressed[i].size()) continue;
        const double w = lag - std::floor(lag);
        const std::complex<double> g = (1 - w) * compressed[i][l] + w * compressed[i][l + 1];
        sum += g * std::polar(1.0, 2 * std::numbers::pi * d.waveform.carrier_hz * tau);
      } else {
        // Z[p, k] carries exp(-i 2 pi f_k d_p(x)), d_p the delay relative to the scene reference.
        const double reference = (distance(d.scene_reference_m, d.transmit_position_m[i]) +
                                  distance(d.scene_reference_m, d.receive_position_m[i])) /
                                 kSpeedOfLight;
        const double delta = tau - reference;
        std::complex<double> turn =
            std::polar(1.0, 2 * std::numbers::pi * d.first_frequency_hz * delta);
        const std::complex<double> step =
            std::polar(1.0, 2 * std::numbers::pi * d.frequency_step_hz * delta);
        for (std::int64_t k = 0; k < d.samples; ++k, turn *= step) sum += dwell.at(0, p, k) * turn;
      }
    }
    return sum;
  }

  struct Focus {
    double offset_m = 0;     ///< distance from the reflector to the image peak near it
    double contrast_db = 0;  ///< the peak against the mean image power 6 m away
  };

  // The image on a 0.25 m grid 3 m around the reflector, and on a ring 6 m away.
  Focus focus(const Vec3& reflector,
              const sim::SarDescription& d,
              const std::vector<std::vector<std::complex<double>>>& compressed,
              const Dwell& dwell) {
    double best = 0;
    Vec3 at = reflector;
    for (int i = -12; i <= 12; ++i)
      for (int j = -12; j <= 12; ++j) {
        const Vec3 x{reflector[0] + 0.25 * i, reflector[1] + 0.25 * j, 0.0};
        const double power = std::norm(pixel(x, d, compressed, dwell));
        if (power > best) best = power, at = x;
      }
    double ring = 0;
    for (int k = 0; k < 16; ++k) {
      const double angle = 2 * std::numbers::pi * k / 16;
      const Vec3 x{reflector[0] + 6 * std::cos(angle), reflector[1] + 6 * std::sin(angle), 0.0};
      ring += std::norm(pixel(x, d, compressed, dwell)) / 16;
    }
    return {distance(at, reflector), db(best / ring)};
  }

  // One SAR collection of two dwells in `config.domain`; false on a failure or a failed check.
  // Spotlight: the beam pointed at the scene center from the aircraft at `t` (the middle of an
  // aperture).
  sim::Beam spotlight(double t) {
    const Vec3 middle = aircraft(t);
    return {std::atan2(-middle[1], -middle[0]),
            std::atan2(-middle[2], std::hypot(middle[0], middle[1]))};
  }

  bool collect(sim::SimulatorConfig config, const char* label) {
    // The first aperture's world goes into the configuration, so setup() prepares the first
    // dwell: the aircraft's knots over it (in the frequency domain setup() also checks the
    // platform against the scene reference point, and a platform without knots would stand on
    // it, at the origin), the reflectors and the beam.
    const double aperture_s = static_cast<double>(config.timing.pulses) / config.timing.prf_hz;
    const std::vector<double> first_times{0.0, aperture_s};
    const std::vector<Vec3> first_path{aircraft(0.0), aircraft(aperture_s)};
    const std::vector<Vec3> first_velocity{kVelocity, kVelocity};
    const sim::Platform platform{
        .trajectory = {{config.epoch, first_times}, first_path, first_velocity, {}}};
    config.platforms = {&platform, 1};
    // The reflectors stand still: two knots over the first 10 s cover every dwell.
    const std::vector<double> ten_seconds{0.0, 10.0};
    std::vector<std::vector<Vec3>> still;
    std::vector<sim::TargetTrajectory> reflectors;
    still.reserve(kReflectors.size());
    for (const Vec3& reflector : kReflectors) still.push_back({reflector, reflector});
    for (std::size_t i = 0; i < kReflectors.size(); ++i)
      reflectors.push_back({.id = std::int64_t(i + 1), .rcs_sqm = 100.0, .position_m = still[i]});
    config.targets = sim::TargetUpdate{{config.epoch, ten_seconds}, reflectors};
    const sim::Beam first_beam = spotlight(aperture_s / 2);
    config.beam = {first_beam, first_beam};

    curf::Simulator simulator;
    Clock::time_point start = Clock::now();
    if (!check(simulator.setup(config), simulator, "setup")) return false;
    std::printf("%s domain: setup %.1f ms\n", label, ms_since(start));

    std::printf(
        "domain    dwell  start_ms  shape            execute_ms  mean_power_W  noise_W    "
        "aperture_m  PRI_ms  sampling                   focus_m  contrast_dB\n");
    bool good = true;
    for (int dwell_index = 0; dwell_index < 2; ++dwell_index) {
      // The next aperture: the aircraft's knots over the dwell and the beam pointed at the
      // scene center from its middle (the first dwell's are in the configuration).
      sim::NextDwell next;
      if (!check(simulator.next_dwell(next), simulator, "next_dwell")) return false;
      const double t0 = seconds(next.start);
      const std::vector<double> times{next.first_query_s, next.duration_s};
      const std::vector<Vec3> path{aircraft(t0 + times[0]), aircraft(t0 + times[1])};
      const std::vector<Vec3> velocity{kVelocity, kVelocity};
      if (dwell_index > 0 &&
          (!check(simulator.update_platform({{next.start, times}, path, velocity, {}}),
                  simulator,
                  "update_platform") ||
           !check(simulator.update_beam(spotlight(t0 + next.duration_s / 2)),
                  simulator,
                  "update_beam")))
        return false;

      start = Clock::now();
      if (!check(simulator.execute(), simulator, "execute")) return false;
      const double execute_ms = ms_since(start);
      Dwell dwell;
      sim::SarDescription d;
      if (!read_dwell(simulator, dwell) || !check(simulator.collection(d), simulator, "collection"))
        return false;

      // Range compression in the time domain; the frequency domain is used as it comes.
      std::vector<std::vector<std::complex<double>>> compressed;
      if (d.domain == sim::SampleDomain::time) {
        const std::vector<std::complex<double>> replica = lfm_replica(d.waveform, d.sample_rate_hz);
        for (std::int64_t p = 0; p < d.pulses; ++p)
          compressed.push_back(compress(dwell, 0, p, replica));
      }
      double worst_offset = 0, worst_contrast = 1e300;
      for (const Vec3& reflector : kReflectors) {
        const Focus f = focus(reflector, d, compressed, dwell);
        worst_offset = std::max(worst_offset, f.offset_m);
        worst_contrast = std::min(worst_contrast, f.contrast_db);
      }
      const double aperture_m =
          distance(d.transmit_position_m.front(), d.transmit_position_m.back());
      const double pri_ms = (d.transmit_time_s[1] - d.transmit_time_s[0]) * 1e3;
      const bool time = d.domain == sim::SampleDomain::time;
      std::printf(
          "%-9s %5d  %8.1f  [%lld, %lld, %lld]  %10.2f  %12.3e  %9.2e  %10.1f  %6.3f  "
          "%s %6.1f %s %6.2f  %7.2f  %11.1f\n",
          label,
          dwell_index,
          seconds(dwell.start) * 1e3,
          static_cast<long long>(dwell.host.channels),
          static_cast<long long>(dwell.host.pulses),
          static_cast<long long>(dwell.host.samples),
          execute_ms,
          dwell.mean_power_w,
          dwell.noise_w,
          aperture_m,
          pri_ms,
          time ? "fs_MHz" : "f0_GHz",
          time ? d.sample_rate_hz * 1e-6 : d.first_frequency_hz * 1e-9,
          time ? "delay_us" : "step_MHz",
          time ? d.sample_delay_s * 1e6 : d.frequency_step_hz * 1e-6,
          worst_offset,
          worst_contrast);
      if (worst_offset > 0.5) {
        std::fprintf(stderr,
                     "%s dwell %d: a reflector focuses %.2f m from where it stands (limit 0.5 m)\n",
                     label,
                     dwell_index,
                     worst_offset);
        good = false;
      }
      if (worst_contrast < 15.0) {
        std::fprintf(stderr,
                     "%s dwell %d: a reflector stands only %.1f dB above the image 6 m away "
                     "(limit 15 dB)\n",
                     label,
                     dwell_index,
                     worst_contrast);
        good = false;
      }
    }
    return good;
  }
}  // namespace

int main() {
  // ---- The radar: X band, a 4 x 6 degree Gaussian beam, LFM of 100 MHz. ----
  sim::SimulatorConfig config;
  config.mode = sim::Mode::sar;
  config.timing.prf_hz = 1000.0;  // 0.512 s apertures of 51 m: 1.5 m cross-range resolution
  config.timing.pulses = 512;
  config.timing.samples = 512;  // fast time: a 4.3 us window
  config.timing.sample_rate_hz = 120.0e6;
  config.timing.sample_delay_s = 32.5e-6;  // from 4872 m of slant range
  config.waveform.carrier_hz = 9.6e9;
  config.waveform.peak_power_w = 1000.0;
  config.waveform.family = sim::WaveformFamily::lfm;
  config.waveform.duration_s = 2.0e-6;
  config.waveform.bandwidth_hz = 100.0e6;  // 1.5 m range resolution
  const sim::AntennaPattern beam{.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 4.0 * kDegree,
                                 .el_beamwidth_rad = 6.0 * kDegree,
                                 .power_gain = 1500.0};
  config.antenna.transmit = config.antenna.receive = beam;
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  config.scene.max_targets = 4;
  config.scene.max_knots = 4;
  config.epoch = curf::Epoch{kEpoch};

  bool good = collect(config, "time");

  // ---- The same pass in stepped frequency: 128 steps of 1 MHz (150 m unambiguous), each pulse
  // referenced to the scene center, an ideal pulse (a flat spectrum: w_k = 1 for the imager). ----
  config.domain = sim::SampleDomain::frequency;
  config.timing.samples = 128;
  config.timing.sample_rate_hz = 0;  // time-domain fields: 0 in the frequency domain
  config.timing.sample_delay_s = 0;
  config.waveform.family = sim::WaveformFamily::ideal_fd;
  config.waveform.pulse_energy_s = 2.0e-6;
  config.sar.scene_reference_m = {0.0, 0.0, 0.0};
  config.sar.frequency_step_hz = 1.0e6;
  config.sar.delay_support_s = {-0.25e-6, 0.25e-6};  // +-37 m of differential range
  good = collect(config, "frequency") && good;

  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

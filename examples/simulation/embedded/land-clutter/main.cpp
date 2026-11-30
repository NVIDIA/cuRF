// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Land clutter under a moving platform, pulse-Doppler, through curf::Simulator: an
 * X-band radar on a helicopter 1000 m up, flying east at 60 m/s, looks down at farmland 2 to 5 km
 * away. The ground is the land clutter model (an agricultural preset with Weibull statistics),
 * set once by setup(). The configuration carries the first dwell's helicopter knots and beam, 30
 * degrees ahead of broadside, so setup() prepares that dwell; the program then moves the
 * helicopter with knots each dwell and turns the beam to broadside for dwell 2.
 *
 * Per dwell it prints the clutter-to-noise ratio of the whole window and the Doppler centroid of
 * the clutter (the peak of the slow-time spectrum averaged over the window) next to the centroid
 * the beam direction predicts, 2 v cos(azimuth) cos(depression) / lambda.
 *
 * Self-check (each dwell): the clutter-to-noise ratio is above 10 dB, and the Doppler centroid
 * is within 150 Hz of the prediction at the middle of the region (2 dB of beam-weighted spread
 * over the 2 to 5 km of ground range is about 170 Hz). A failed check is printed; the program
 * exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kCarrier = 9.5e9;
  constexpr double kWavelength = kSpeedOfLight / kCarrier;
  constexpr double kPrf = 5000.0;  // 30 km unambiguous; clutter Doppler within +-2 kHz
  constexpr double kSpeed = 60.0, kAltitude = 1000.0;
  Vec3 helicopter(double t) { return {kSpeed * t, 0.0, kAltitude}; }
}  // namespace

int main() {
  sim::SimulatorConfig config;
  config.timing.prf_hz = kPrf;
  config.timing.pulses = 128;  // 39 Hz Doppler bins
  config.timing.samples = 300;
  config.timing.sample_rate_hz = 10.0e6;
  config.timing.sample_delay_s = 13.0e-6;  // slant ranges 1950 m to 6450 m
  config.waveform.carrier_hz = kCarrier;
  config.waveform.peak_power_w = 1000.0;
  config.waveform.family = sim::WaveformFamily::lfm;
  config.waveform.duration_s = 5.0e-6;
  config.waveform.bandwidth_hz = 5.0e6;  // 30 m range resolution, 30 m clutter patches
  // A fan beam, 6 degrees in azimuth and 30 degrees in elevation (24 dB), level: the 30 degree
  // fan covers depression angles of 11 to 27 degrees well enough. Steered in azimuth only.
  const sim::AntennaPattern beam{.type = sim::AntennaType::analytic,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 6.0 * kDegree,
                                 .el_beamwidth_rad = 30.0 * kDegree,
                                 .power_gain = 230.0};
  config.antenna.transmit = config.antenna.receive = beam;
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  // The ground: one annular sector of farmland, 2 to 5 km from the start point, 30 to 120
  // degrees from +x (ahead-left to behind-left of the helicopter). The patch spacing follows the
  // bandwidth (c / 2B = 30 m), about 18,000 patches; no wind (no internal motion).
  sim::ClutterRegion farmland;
  farmland.shape.kind = sim::ClutterShapeKind::annulus;
  farmland.shape.annulus = {{0.0, 0.0}, {2000.0, 5000.0}, std::array<double, 2>{30.0, 120.0}};
  farmland.terrain = {.kind = sim::ClutterTerrainKind::preset,
                      .preset = sim::ClutterTerrainPreset::agricultural_low_relief};
  farmland.distribution = sim::ClutterDistribution{sim::ClutterFamily::weibull, 1.2};
  farmland.seed = 5;
  config.clutter = sim::LandClutter{.max_patches = 30000, .regions = {&farmland, 1}};
  config.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;  // clutter carriers
  config.epoch = curf::Epoch{kEpoch};
  // The first dwell: the helicopter on knots over it (level flight east, nose along +x, the
  // identity attitude) and the beam 30 degrees ahead of broadside, steered in azimuth only.
  const double first_s = static_cast<double>(config.timing.pulses) / kPrf;
  const std::vector<double> first_times{0.0, first_s};
  const std::vector<Vec3> first_path{helicopter(0.0), helicopter(first_s)};
  const std::vector<Vec3> level{{kSpeed, 0.0, 0.0}, {kSpeed, 0.0, 0.0}};
  const sim::Platform aircraft{.trajectory = {{config.epoch, first_times}, first_path, level, {}}};
  config.platforms = {&aircraft, 1};
  const sim::Beam ahead{60.0 * kDegree, 0.0};
  config.beam = {ahead, ahead};

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", ms_since(start));
  std::printf(
      "dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  beam_az_deg  "
      "centroid_Hz (predicted)  change\n");

  bool good = true;
  for (int index = 0; index < 3; ++index) {
    sim::NextDwell next;
    if (!check(simulator.next_dwell(next), simulator, "next_dwell")) return 1;
    const double t0 = seconds(next.start);
    // From the second dwell on, the helicopter over the dwell (the first dwell's knots and
    // beam are in the configuration).
    const char* change = "first dwell (prepared by setup), beam 60 deg";
    const std::vector<double> times{next.first_query_s, next.duration_s};
    const std::vector<Vec3> path{helicopter(t0 + times[0]), helicopter(t0 + times[1])};
    if (index > 0) {
      if (!check(simulator.update_platform({{next.start, times}, path, level, {}}),
                 simulator,
                 "update_platform"))
        return 1;
      change = "platform knots";
    }
    const double azimuth = (index < 2 ? 60.0 : 90.0) * kDegree;
    if (index == 2) {
      if (!check(simulator.update_beam({azimuth, 0.0}), simulator, "update_beam")) return 1;
      change = "platform knots, beam 90 deg";
    }

    start = Clock::now();
    if (!check(simulator.execute(), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    if (!read_dwell(simulator, dwell)) return 1;

    // The slow-time spectrum (Hann window), averaged over every sample of the window.
    const auto pulses = static_cast<std::size_t>(dwell.host.pulses);
    std::vector<double> spectrum(pulses, 0.0);
    for (std::int64_t s = 0; s < dwell.host.samples; ++s)
      for (std::size_t f = 0; f < pulses; ++f) {
        std::complex<double> sum = 0;
        for (std::size_t p = 0; p < pulses; ++p) {
          const double hann =
              0.5 - 0.5 * std::cos(2 * std::numbers::pi * double(p) / double(pulses));
          sum += hann * dwell.at(0, std::int64_t(p), s) *
                 std::polar(1.0, -2 * std::numbers::pi * double(f * p) / double(pulses));
        }
        spectrum[f] += std::norm(sum);
      }
    std::size_t peak = 0;
    for (std::size_t f = 0; f < pulses; ++f)
      if (spectrum[f] > spectrum[peak]) peak = f;
    const double centroid = std::remainder(double(peak) * kPrf / double(pulses), kPrf);
    // The prediction at the region's middle (3.5 km of ground range): an approaching patch's
    // echo has the phase -2 pi f tau with tau falling, a positive Doppler.
    const double depression = std::atan2(kAltitude, 3500.0);
    const double predicted = 2 * kSpeed * std::cos(azimuth) * std::cos(depression) / kWavelength;
    const double cnr_db = db(dwell.mean_power_w / dwell.noise_w - 1);
    std::printf(
        "%5d  %8.3f  [%lld, %lld, %lld]  %10.2f  %12.3e  %8.2e  %6.1f  %11.1f  %8.1f (%8.1f)"
        "      %s\n",
        index,
        seconds(dwell.start) * 1e3,
        static_cast<long long>(dwell.host.channels),
        static_cast<long long>(dwell.host.pulses),
        static_cast<long long>(dwell.host.samples),
        execute_ms,
        dwell.mean_power_w,
        dwell.noise_w,
        cnr_db,
        azimuth / kDegree,
        centroid,
        predicted,
        change);
    if (!(cnr_db > 10.0)) {
      std::fprintf(stderr,
                   "dwell %d: the clutter-to-noise ratio %.1f dB is not above 10 dB\n",
                   index,
                   cnr_db);
      good = false;
    }
    if (std::abs(centroid - predicted) > 150.0) {
      std::fprintf(stderr,
                   "dwell %d: the Doppler centroid %.1f Hz is not within 150 Hz of %.1f Hz\n",
                   index,
                   centroid,
                   predicted);
      good = false;
    }
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SAR over terrain through curf::Simulator: an X-band stepped-frequency SAR on an
 * aircraft 4 km up and 7 km south of a patch of rolling mixed countryside (fields, hedgerows,
 * trees) collects two apertures. The surface (elevation, land cover, canopy, soil) is generated
 * on the GPU from a seed; the terrain clutter turns its ground, canopy and trunks into
 * scatterers with shadowing, speckle and wind-blown vegetation. Set once by setup(), with the
 * first aperture's beam pointed at the scene in the configuration, so setup() prepares the first
 * dwell; every later dwell is a pipeline built for it. Between the apertures the program
 * re-points the beam at the scene (update_beam), as a spotlight does.
 *
 * Per dwell it prints the clutter-to-noise ratio and, from a range profile of each pulse (the
 * frequency samples transformed to differential slant range), the mean power at the ranges the
 * 100 m region covers against the mean power at the ranges outside it.
 *
 * Self-check (each dwell): the clutter-to-noise ratio is above 10 dB, and the region's ranges
 * stand at least 10 dB above the ranges outside it. A failed check is printed; the program exits
 * 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kSpeed = 120.0;
  // The aircraft: 7 km south of the scene center, 4 km up, flying east; the motion model's
  // position at the first dwell's start, which centers the first aperture.
  constexpr Vec3 kStart{-38.4, -7000.0, 4000.0};
  Vec3 aircraft(double t) { return {kStart[0] + kSpeed * t, kStart[1], kStart[2]}; }
  // The beam pointed at the scene center from the aircraft at `t` (heading east: the body frame
  // is the scene frame).
  sim::Beam toward_scene(double t) {
    const Vec3 at = aircraft(t);
    return {std::atan2(-at[1], -at[0]), std::atan2(-at[2], std::hypot(at[0], at[1]))};
  }
}  // namespace

int main() {
  sim::SimulatorConfig config;
  config.mode = sim::Mode::sar;
  config.domain = sim::SampleDomain::frequency;
  config.timing.prf_hz = 400.0;
  config.timing.pulses = 256;   // 0.64 s apertures of 77 m: 1.7 m cross-range resolution
  config.timing.samples = 200;  // frequency steps
  config.waveform.carrier_hz = 9.6e9;
  config.waveform.peak_power_w = 2000.0;
  config.waveform.family = sim::WaveformFamily::ideal_fd;  // a flat spectrum: w_k = 1
  config.waveform.pulse_energy_s = 10.0e-6;
  config.sar.scene_reference_m = {0.0, 0.0, 0.0};
  config.sar.frequency_step_hz = 0.75e6;  // 200 m unambiguous; 150 MHz: 1 m range resolution
  config.sar.delay_support_s = {-0.5e-6, 0.5e-6};
  // The terrain clutter projects diagonal [HH, VV] carriers: the antennas must be polarized.
  // A 3 x 8 degree beam, vertical polarization, 32 dB.
  const sim::AntennaPattern beam{.type = sim::AntennaType::polarized,
                                 .family = sim::PatternFamily::gaussian,
                                 .az_beamwidth_rad = 3.0 * kDegree,
                                 .el_beamwidth_rad = 8.0 * kDegree,
                                 .power_gain = 1600.0,
                                 .polarization = {.kind = sim::PolarizationKind::v}};
  config.antenna.transmit = config.antenna.receive = beam;
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  // The platform flies a straight line (a linear motion model): the clutter's automatic
  // visibility interval reads its poses at setup().
  const sim::MotionModel flight{.position_m = kStart, .velocity_m_s = {kSpeed, 0.0, 0.0}};
  const sim::Platform aircraft_platform{.motion = 0};
  config.motions = {&flight, 1};
  config.platforms = {&aircraft_platform, 1};
  config.epoch = curf::Epoch{kEpoch};

  // ---- The terrain: a 256 m surface at 0.5 m, its clutter over the middle 100 m. ----
  sim::Terrain terrain;
  terrain.surface.seed = 11;
  terrain.surface.origin_m = {-128.0, -128.0};
  terrain.surface.extent_m = {256.0, 256.0};
  terrain.surface.spacing_m = 0.5;
  terrain.surface.preset = sim::SurfacePreset::rolling_mixed;
  terrain.clutter.seed = 3;
  terrain.clutter.region = {{-50.0, -50.0}, {100.0, 100.0}};
  terrain.clutter.patch_spacing_m = 0.5;  // the ideal pulse has no bandwidth for "automatic"
  terrain.clutter.wind_mps = 5.0;
  config.terrain = terrain;
  // The first aperture's beam, from its middle.
  const sim::Beam first_beam =
      toward_scene(0.5 * static_cast<double>(config.timing.pulses) / config.timing.prf_hz);
  config.beam = {first_beam, first_beam};

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", ms_since(start));
  std::printf(
      "dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  "
      "region_vs_outside_dB  beam_az_deg  beam_el_deg  change\n");

  bool good = true;
  for (int index = 0; index < 2; ++index) {
    // Point the beam at the scene center from the middle of this aperture (the first
    // aperture's is in the configuration).
    sim::NextDwell next;
    if (!check(simulator.next_dwell(next), simulator, "next_dwell")) return 1;
    const sim::Beam toward = toward_scene(seconds(next.start) + next.duration_s / 2);
    if (index > 0 && !check(simulator.update_beam(toward), simulator, "update_beam")) return 1;

    start = Clock::now();
    if (!check(simulator.execute(), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    sim::SarDescription d;
    if (!read_dwell(simulator, dwell) || !check(simulator.collection(d), simulator, "collection"))
      return 1;

    // Range profile of each pulse at differential slant range r in [-100, 100) m (one
    // unambiguous span): sum_k Z[p, k] exp(+i 2 pi f_k 2 r / c).
    double inside = 0, outside = 0;
    int inside_count = 0, outside_count = 0;
    for (int bin = -100; bin < 100; ++bin) {
      const double r = bin;
      const std::complex<double> step =
          std::polar(1.0, 4 * std::numbers::pi * d.frequency_step_hz * r / kSpeedOfLight);
      double power = 0;
      for (std::int64_t p = 0; p < d.pulses; ++p) {
        std::complex<double> sum = 0;
        std::complex<double> turn =
            std::polar(1.0, 4 * std::numbers::pi * d.first_frequency_hz * r / kSpeedOfLight);
        for (std::int64_t k = 0; k < d.samples; ++k, turn *= step) sum += dwell.at(0, p, k) * turn;
        power += std::norm(sum);
      }
      // The region spans about +-50 m x cos(30 deg) of slant range, plus the relief.
      if (std::abs(r) <= 50) inside += power, ++inside_count;
      if (std::abs(r) >= 70) outside += power, ++outside_count;
    }
    const double contrast_db = db((inside / inside_count) / (outside / outside_count));
    const double cnr_db = db(dwell.mean_power_w / dwell.noise_w - 1);
    std::printf(
        "%5d  %8.1f  [%lld, %lld, %lld]  %10.1f  %12.3e  %8.2e  %6.1f  %20.1f  %11.2f  %11.2f  "
        "%s\n",
        index,
        seconds(dwell.start) * 1e3,
        static_cast<long long>(dwell.host.channels),
        static_cast<long long>(dwell.host.pulses),
        static_cast<long long>(dwell.host.samples),
        execute_ms,
        dwell.mean_power_w,
        dwell.noise_w,
        cnr_db,
        contrast_db,
        toward.azimuth_rad / kDegree,
        toward.elevation_rad / kDegree,
        index == 0 ? "first dwell (prepared by setup)" : "beam re-pointed (rebuilt)");
    if (!(cnr_db > 10.0)) {
      std::fprintf(stderr,
                   "dwell %d: the clutter-to-noise ratio %.1f dB is not above 10 dB\n",
                   index,
                   cnr_db);
      good = false;
    }
    if (!(contrast_db > 10.0)) {
      std::fprintf(stderr,
                   "dwell %d: the region stands only %.1f dB above the ranges outside it\n",
                   index,
                   contrast_db);
      good = false;
    }
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

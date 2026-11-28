// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief A vessel's wake on the sea through curf::Simulator: an X-band stepped-frequency SAR
 * on an aircraft 3 km up looks at a 32 m patch of a sea-state-3 sea at 35 degrees of grazing. A
 * 60 m vessel (a box hull, its waterline at mid-height) has just crossed the patch at 7 m/s,
 * east along the patch's middle, on a constant-velocity track; its wake is its surfactant film
 * (which damps the short waves), its bubbles and its stern foam over the last two minutes (the
 * Kelvin waves are off: their grids take the most time and memory). The hull does not scatter
 * (MeshMethod::none): the radar sees the vessel through its wake only. Two apertures with the
 * wake, and, for comparison, one aperture of the same sea without the vessel.
 *
 * Needs a build with the complex scene (OptiX): a vessel is a mesh. Without it setup() refuses
 * the vessel with not_supported; the program then prints "skipped: built without the complex
 * scene" and exits 0. The sea and the wake are prepared for every pipeline (about 6 to 10 s
 * each), so the program runs for about 25 s.
 *
 * Per dwell it prints the mean power of range profiles of the pulses (frequency samples to
 * differential slant range) over the patch's ranges, and that against the same aperture of the
 * sea without the vessel. With the same seeds the two Simulators draw the same sea, the same
 * speckle and the same receiver noise, so in dwell 0 the difference is the wake alone.
 *
 * Self-check: the wake darkens the patch, its film damping the short (Bragg) waves the radar
 * sees: dwell 0 at least 1 dB below the sea without the vessel at the same instant, and dwell 1
 * (0.32 s later, a sea of the same statistics) at least 1 dB below it too. A failed check is
 * printed; the program exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <optional>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kSpeed = 100.0;
  constexpr Vec3 kStart{-16.0, -4285.0, 3000.0};  // 35 degrees of grazing at the patch
  constexpr double kGrazing = 35.0 * kDegree;

  // The mean range-profile power over the patch: differential slant ranges within 13 m of the
  // patch center (the 32 m patch at 35 degrees spans about +-13 m).
  double patch_power(const Dwell& dwell, const sim::SarDescription& d) {
    double total = 0;
    int count = 0;
    for (int half_meters = -26; half_meters <= 26; ++half_meters, ++count) {
      const double r = 0.5 * half_meters;
      for (std::int64_t p = 0; p < d.pulses; ++p) {
        std::complex<double> sum = 0;
        std::complex<double> turn =
            std::polar(1.0, 4 * std::numbers::pi * d.first_frequency_hz * r / kSpeedOfLight);
        const std::complex<double> step =
            std::polar(1.0, 4 * std::numbers::pi * d.frequency_step_hz * r / kSpeedOfLight);
        for (std::int64_t k = 0; k < d.samples; ++k, turn *= step) sum += dwell.at(0, p, k) * turn;
        total += std::norm(sum) / static_cast<double>(d.pulses);
      }
    }
    return total / count;
  }
}  // namespace

int main() {
  sim::SimulatorConfig config;
  config.mode = sim::Mode::sar;
  config.domain = sim::SampleDomain::frequency;
  config.timing.prf_hz = 200.0;
  config.timing.pulses = 64;
  config.timing.samples = 128;
  config.waveform.carrier_hz = 9.65e9;
  config.waveform.peak_power_w = 1000.0;
  config.waveform.family = sim::WaveformFamily::ideal_fd;
  config.waveform.pulse_energy_s = 10.0e-6;
  config.sar.frequency_step_hz = 1.5e6;  // 100 m unambiguous, 192 MHz: 0.8 m in range
  config.sar.delay_support_s = {-0.3e-6, 0.3e-6};
  // The sea clutter's carriers are [HH, VV]: a polarized antenna. A 3 x 8 degree beam (32 dB,
  // vertical) mounted 90 degrees left of the track and 35 degrees down: R_z(90) R_y(35).
  const double c = std::cos(kGrazing / 2), s = std::sin(kGrazing / 2), h = std::sqrt(0.5);
  config.antenna.transmit =
      config.antenna.receive = {.type = sim::AntennaType::polarized,
                                .family = sim::PatternFamily::gaussian,
                                .az_beamwidth_rad = 3.0 * kDegree,
                                .el_beamwidth_rad = 8.0 * kDegree,
                                .power_gain = 1600.0,
                                .pattern_to_body = {h * c, -h * s, h * s, h * c},
                                .polarization = {.kind = sim::PolarizationKind::v}};
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  // Model 0: the aircraft (linear). Model 1: the vessel's track, east at 7 m/s; its center 48 m
  // east of the patch center at the first dwell, so its stern is just past the patch.
  const std::array<sim::MotionModel, 2> motions{{
      {.kind = sim::MotionKind::linear, .position_m = kStart, .velocity_m_s = {kSpeed, 0.0, 0.0}},
      {.kind = sim::MotionKind::track,
       .position_m = {48.0, 0.0, 0.0},
       .track = sim::TrackKind::constant_velocity,
       .heading_rad = 0.0,
       .speed_m_s = 7.0},
  }};
  const sim::Platform aircraft{.motion = 0};
  config.motions = motions;
  config.platforms = {&aircraft, 1};
  // The sea: sea state 3 over 160 m at 0.5 m, its clutter on 1 m patches over the middle 32 m.
  sim::Sea sea;
  sea.surface.seed = 7;
  sea.surface.sea_state = 3;
  sea.surface.direction_deg = 270.0;
  sea.surface.region.center_m = std::array<double, 2>{0.0, 0.0};
  sea.surface.region.extent_m = std::array<double, 2>{160.0, 160.0};
  sea.surface.region.spacing_m = 0.5;
  sea.clutter =
      sim::SeaClutter{.seed = 3, .region = {{-16.0, -16.0}, {32.0, 32.0}}, .patch_spacing_m = 1.0};
  config.sea = sea;
  config.epoch = curf::Epoch{kEpoch};

  // ---- The vessel: a 60 x 10 x 8 m box hull riding the track, its center on the waterline. ----
  sim::Mesh hull;
  hull.mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                             .size_x_m = 60.0,
                                             .size_y_m = 10.0,
                                             .size_z_m = 8.0};
  hull.mesh.id = 1;
  hull.kinematics = 1;
  hull.scattering.method = sim::MeshMethod::none;
  sim::WakeVessel vessel{.mesh = 0, .bubble_source_m = 4.5};
  sim::Wakes wakes;
  wakes.components.kelvin = false;
  wakes.max_age_s = 120.0;
  wakes.vessels = {&vessel, 1};
  sim::SimulatorConfig with_wake = config;
  with_wake.meshes = {&hull, 1};
  with_wake.wakes = wakes;

  // Set up first: a build without the complex scene refuses the vessel here.
  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  const curf::Status status = simulator.setup(with_wake);
  if (skipped_without_complex_scene(status, simulator)) return 0;
  if (!check(status, simulator, "setup")) return 1;
  const double wake_setup_ms = ms_since(start);

  // ---- The same sea without the vessel: one aperture for comparison. ----
  curf::Simulator plain;
  start = Clock::now();
  if (!check(plain.setup(config), plain, "setup (plain sea)")) return 1;
  const double plain_setup_ms = ms_since(start);
  start = Clock::now();
  if (!check(plain.execute(), plain, "execute (plain sea)")) return 1;
  const double plain_ms = ms_since(start);
  Dwell plain_dwell;
  sim::SarDescription plain_d;
  if (!read_dwell(plain, plain_dwell) || !check(plain.collection(plain_d), plain, "collection"))
    return 1;
  const double reference = patch_power(plain_dwell, plain_d);
  std::printf("setup: plain sea %.1f ms, with the vessel's wake %.1f ms\n",
              plain_setup_ms,
              wake_setup_ms);
  std::printf(
      "sea    dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   patch_power  "
      "vs_plain_dB\n");
  const auto row = [](const char* sea, int index, const Dwell& dwell, double ms, double power) {
    std::printf("%-5s  %5d  %8.1f  [%lld, %lld, %lld]  %10.1f  %12.3e  %8.2e  %11.3e",
                sea,
                index,
                seconds(dwell.start) * 1e3,
                static_cast<long long>(dwell.host.channels),
                static_cast<long long>(dwell.host.pulses),
                static_cast<long long>(dwell.host.samples),
                ms,
                dwell.mean_power_w,
                dwell.noise_w,
                power);
  };
  row("plain", 0, plain_dwell, plain_ms, reference);
  std::printf("\n");

  bool good = true;
  for (int index = 0; index < 2; ++index) {
    start = Clock::now();
    if (!check(simulator.execute(), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    sim::SarDescription d;
    if (!read_dwell(simulator, dwell) || !check(simulator.collection(d), simulator, "collection"))
      return 1;
    const double power = patch_power(dwell, d);
    const double change = db(power / reference);
    row("wake", index, dwell, execute_ms, power);
    std::printf("  %11.1f\n", change);
    if (!(change <= -1.0)) {
      std::fprintf(stderr,
                   "dwell %d: the patch with the wake is only %.1f dB against the plain sea\n",
                   index,
                   change);
      good = false;
    }
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

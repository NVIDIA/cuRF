// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Meshes through curf::Simulator: an X-band instrumentation radar on a 10 m mast looks
 * at a calibration range. Every mesh is a procedural shape (no file):
 * - a 1 m square plate on a pole 200 m away, facing the radar, scattered by physical optics
 *   (MeshMethod::po);
 * - one traced scene (SimulatorConfig::mesh_scene, MeshMethod::scene): a 0.5 m square trihedral
 *   corner reflector 300 m away, opening toward the radar, and a car-sized box driving toward the
 *   radar at 10 m/s over a 60 m strip of flat ground, all traced together with up to three
 *   bounces (the corner's triple bounce, the car's bounce off the ground).
 * The radar looks every second (execute(start)); the car's own linear motion continues from the
 * first dwell's start, while every dwell is a pipeline built for it.
 *
 * Needs a build with the complex scene (OptiX). Without it setup() refuses the meshes with
 * not_supported; the program then prints "skipped: built without the complex scene" and exits 0.
 *
 * Per dwell it prints the RCS the radar measures for the plate and the corner (from the
 * matched-filter peak, the radar equation and the declared noise power) next to their textbook
 * values, 4 pi A^2 / lambda^2 and 12 pi a^4 / lambda^2, and the range of the car's echo next to
 * the range of its front face.
 *
 * Self-check (each dwell): the plate's RCS within 1 dB of 4 pi A^2 / lambda^2, the corner's
 * within 2 dB of 12 pi a^4 / lambda^2, and the car's echo within 1.5 m (two range bins) of its
 * front face. A failed check is printed; the program exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  constexpr double kCarrier = 10.0e9;
  constexpr double kWavelength = kSpeedOfLight / kCarrier;
  constexpr double kSampleRate = 200.0e6, kSampleDelay = 0.8e-6;  // window from 120 m
  constexpr double kPower = 10.0, kGain = 100.0;
  constexpr Vec3 kRadar{0.0, 0.0, 10.0};
  constexpr Vec3 kPlate{-20.0, 200.0, 10.0};
  constexpr Vec3 kCorner{20.0, 300.0, 1.0};  // the corner's apex, on a 1 m post
  constexpr double kCornerEdge = 0.5;
  constexpr Vec3 kCarStart{0.0, 420.0, 0.75};  // the box's center: its bottom on the ground
  constexpr double kCarSpeed = 10.0, kCarLength = 4.5;

  Vec3 unit(const Vec3& v) {
    const double n = std::hypot(v[0], v[1], v[2]);
    return {v[0] / n, v[1] / n, v[2] / n};
  }
  // The shortest rotation that turns unit vector a onto unit vector b, as [w, x, y, z].
  std::array<double, 4> turn(const Vec3& a, const Vec3& b) {
    const std::array<double, 4> q{1 + a[0] * b[0] + a[1] * b[1] + a[2] * b[2],
                                  a[1] * b[2] - a[2] * b[1],
                                  a[2] * b[0] - a[0] * b[2],
                                  a[0] * b[1] - a[1] * b[0]};
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    return {q[0] / n, q[1] / n, q[2] / n, q[3] / n};
  }
  Vec3 toward_radar(const Vec3& from) {
    return unit({kRadar[0] - from[0], kRadar[1] - from[1], kRadar[2] - from[2]});
  }
}  // namespace

int main() {
  // ---- The meshes. ----
  std::array<sim::Mesh, 4> meshes{};
  // The plate: in its z = 0 plane with normal +z, turned to face the radar.
  meshes[0].mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                                  .width_m = 1.0,
                                                  .height_m = 1.0,
                                                  .subdivisions = 2};
  meshes[0].mesh.id = 1;
  meshes[0].position_m = kPlate;
  meshes[0].attitude = turn({0.0, 0.0, 1.0}, toward_radar(kPlate));
  meshes[0].scattering = {.method = sim::MeshMethod::po, .max_tile_m = 0.25};
  // The corner: its apex at the origin, its plates along +x, +y and +z, so its boresight is
  // (1, 1, 1) / sqrt(3), turned to the radar.
  meshes[1].mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::trihedral,
                                                  .edge_m = kCornerEdge,
                                                  .subdivisions = 1};
  meshes[1].mesh.id = 2;
  meshes[1].position_m = kCorner;
  meshes[1].attitude = turn(unit({1.0, 1.0, 1.0}), toward_radar(kCorner));
  meshes[1].scattering.method = sim::MeshMethod::scene;
  // The car: a 4.5 x 1.8 x 1.5 m box, its length along y, driving toward the radar.
  meshes[2].mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::box,
                                                  .size_x_m = 1.8,
                                                  .size_y_m = kCarLength,
                                                  .size_z_m = 1.5};
  meshes[2].mesh.id = 3;
  meshes[2].position_m = kCarStart;
  meshes[2].velocity_m_s = {0.0, -kCarSpeed, 0.0};
  meshes[2].scattering.method = sim::MeshMethod::scene;
  // The ground under the car: a 20 x 60 m plate at z = 0.
  meshes[3].mesh.procedural = sim::ProceduralMesh{.shape = sim::MeshShape::plate,
                                                  .width_m = 20.0,
                                                  .height_m = 60.0,
                                                  .subdivisions = 8};
  meshes[3].mesh.id = 4;
  meshes[3].position_m = {0.0, 405.0, 0.0};
  meshes[3].scattering.method = sim::MeshMethod::scene;

  sim::SimulatorConfig config;
  config.timing.prf_hz = 10000.0;
  config.timing.pulses = 32;
  config.timing.samples = 680;  // echo starts from 120 m to 630 m
  config.timing.sample_rate_hz = kSampleRate;
  config.timing.sample_delay_s = kSampleDelay;
  config.waveform.carrier_hz = kCarrier;
  config.waveform.peak_power_w = kPower;
  config.waveform.family = sim::WaveformFamily::lfm;
  config.waveform.duration_s = 1.0e-6;
  config.waveform.bandwidth_hz = 50.0e6;  // 3 m resolution, sampled four times over
  // A wide horn: uniform gain of 20 dB over the range (an isotropic pattern with gain).
  config.antenna.transmit = config.antenna.receive = {.power_gain = kGain};
  config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
  const sim::MotionModel mast{.position_m = kRadar};
  const sim::Platform radar{.motion = 0};
  config.motions = {&mast, 1};
  config.platforms = {&radar, 1};
  config.meshes = meshes;
  config.mesh_scene = sim::MeshScene{};
  config.mesh_scene->scattering.max_tile_m = 0.5;
  config.mesh_scene->scattering.max_bounces = 3;
  config.mesh_scene->scattering.max_paths_per_row = 16384;
  config.mesh_scene->scattering.discovery.grid.launch_nodes = 65536;
  config.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;
  config.epoch = curf::Epoch{kEpoch};

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  const curf::Status status = simulator.setup(config);
  if (skipped_without_complex_scene(status, simulator)) return 0;
  if (!check(status, simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", ms_since(start));
  std::printf(
      "dwell  start_ms  shape           execute_ms  mean_power_W  noise_W   plate_RCS_dBsm "
      "(theory)  corner_RCS_dBsm (theory)  car_range_m (front face)\n");

  const std::vector<std::complex<double>> replica = lfm_replica(config.waveform, kSampleRate);
  const auto energy = static_cast<double>(replica.size());  // |u| = 1 per sample
  const double plate_theory = db(4 * std::numbers::pi * 1.0 / (kWavelength * kWavelength));
  const double corner_theory =
      db(12 * std::numbers::pi * std::pow(kCornerEdge, 4) / (kWavelength * kWavelength));
  bool good = true;
  for (int index = 0; index < 3; ++index) {
    const curf::Epoch look{kEpoch + index * std::int64_t{1'000'000'000}};
    start = Clock::now();
    if (!check(simulator.execute(look), simulator, "execute")) return 1;
    const double execute_ms = ms_since(start);
    Dwell dwell;
    if (!read_dwell(simulator, dwell)) return 1;

    const std::vector<double> power = range_power(dwell, 0, replica);
    const auto pulses = static_cast<double>(dwell.host.pulses);
    const auto lag_of = [](double range) {
      return static_cast<std::int64_t>(
          std::lround((2 * range / kSpeedOfLight - kSampleDelay) * kSampleRate));
    };
    // RCS from the matched-filter peak: the echo's power is |peak|^2 / E^2 for a replica of
    // energy E, less the noise the filter passes (N E per pulse); then the radar equation.
    const auto rcs_db = [&](const Vec3& where) {
      const double range = distance(kRadar, where);
      const std::size_t lag = peak_lag(power, lag_of(range) - 4, lag_of(range) + 4);
      const double echo = (power[lag] / pulses - dwell.noise_w * energy) / (energy * energy);
      return db(echo * std::pow(4 * std::numbers::pi, 3) * std::pow(range, 4) /
                (kPower * kGain * kGain * kWavelength * kWavelength));
    };
    const double plate = rcs_db(kPlate), corner = rcs_db(kCorner);
    // The car: its front face at mid-dwell; the strongest lag within 10 m of it.
    const double t = seconds(dwell.start) + 0.5 * pulses / config.timing.prf_hz;
    const Vec3 face{kCarStart[0], kCarStart[1] - kCarSpeed * t - kCarLength / 2, kCarStart[2]};
    const double face_range = distance(kRadar, face);
    const double bin_m = kSpeedOfLight / 2 / kSampleRate;
    const std::size_t car_lag = peak_lag(power, lag_of(face_range) - 13, lag_of(face_range) + 13);
    const double car_range = kSpeedOfLight / 2 * (kSampleDelay + double(car_lag) / kSampleRate);
    std::printf(
        "%5d  %8.1f  [%lld, %lld, %lld]  %10.1f  %12.3e  %8.2e  %14.1f (%6.1f)  %15.1f (%6.1f)  "
        "%11.1f (%7.1f)\n",
        index,
        seconds(dwell.start) * 1e3,
        static_cast<long long>(dwell.host.channels),
        static_cast<long long>(dwell.host.pulses),
        static_cast<long long>(dwell.host.samples),
        execute_ms,
        dwell.mean_power_w,
        dwell.noise_w,
        plate,
        plate_theory,
        corner,
        corner_theory,
        car_range,
        face_range);
    if (std::abs(plate - plate_theory) > 1.0) {
      std::fprintf(stderr, "dwell %d: the plate's RCS is not within 1 dB of theory\n", index);
      good = false;
    }
    if (std::abs(corner - corner_theory) > 2.0) {
      std::fprintf(stderr, "dwell %d: the corner's RCS is not within 2 dB of theory\n", index);
      good = false;
    }
    if (std::abs(car_range - face_range) > 2 * bin_m) {
      std::fprintf(stderr,
                   "dwell %d: the car's echo is not within 1.5 m of its front face\n",
                   index);
      good = false;
    }
  }
  if (!good) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

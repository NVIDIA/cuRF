// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief An embedding program built against the installed SDK, checking the shipped library's
 * output. One LFM radar, one target on a sampled trajectory, five dwells (the second after a
 * new trajectory, the fourth after a PRF change), device and host output; it prints the time of
 * each call. It fails on any error and unless:
 * - each dwell's host_output() bytes equal its device_output() bytes copied to the host;
 * - without receiver noise, the dwell has signal energy (the target contributes);
 * - two Simulators give byte-identical dwells, before and after a target update, one given its
 *   first targets by update_targets() and the other in SimulatorConfig::targets, and the dwell
 *   after the update differs from the one before;
 * - land clutter (the model linked into the Simulator's library, no plug-in file): a clutter
 *   dwell without noise or targets has energy, and two dwells give the same bytes (the clutter's
 *   draws repeat, wind off, the platform at the origin);
 * - terrain (the surface and clutter models linked into the Simulator's library, no plug-in
 *   file): a SAR frequency-domain dwell over a 32 m flat-farmland region without noise or
 *   targets has energy, and a second dwell (a pipeline built for it) gives the same bytes (the
 *   ground repeats, vegetation motion off, the platform standing still);
 * - the sea (the ocean surface and sea clutter models linked into the Simulator's library, no
 *   plug-in file): a pulse-Doppler dwell over a 10 m region of sea-clutter patches without noise
 *   or targets has energy, and a second dwell (a pipeline built for it) differs (the speckle
 *   draws follow the transmission IDs);
 * - a mesh (the complex-scene models linked into the Simulator's library in a build with OptiX,
 *   no plug-in file): a pulse-Doppler dwell of a procedural 2 m plate scattered by physical
 *   optics, without noise or targets, has energy, and a second dwell (a pipeline built for it)
 *   gives the same bytes (everything stands still); in a build without the complex scene setup()
 *   refuses the mesh with not_supported at "meshes" (CURF_CONSUMER_COMPLEX_SCENE, which the
 *   test sets from the build, says which is required; left unset, either is accepted);
 * - vessel wakes (the wake model linked into the Simulator's library, no plug-in file): over the
 *   sea above, a wake without vessels gives the plain sea's bytes in every build, and with the
 *   complex scene a non-scattering box's wake (Kelvin off) changes them;
 * - ship motion (the seakeeping model of the simulation models, no plug-in file): a point target
 *   on a seakeeping hull riding a track over a sea without clutter, without noise, has energy
 *   and differs from the same target on the track alone;
 * - the YAML reader's use count (config::detail::yaml_use_count) is unchanged by the run.
 */
#include <cuda_runtime_api.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/simulator/config/schema.hpp>
#include <curf/simulator/simulator.hpp>
#include <vector>

namespace {
  namespace sim = curf::sim;
  using Clock = std::chrono::steady_clock;
  constexpr std::int64_t kEpoch = 1400000000000000000;

  double since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }
  bool check(curf::Status status, const curf::Simulator& simulator, const char* what) {
    if (curf::is_ok(status)) return true;
    std::fprintf(stderr,
                 "%s failed: %s (%s: %s)\n",
                 what,
                 status.message,
                 simulator.last_error().path,
                 simulator.last_error().message);
    return false;
  }
  bool require(bool condition, const char* what) {
    if (!condition) std::fprintf(stderr, "check failed: %s\n", what);
    return condition;
  }

  sim::SimulatorConfig radar() {
    sim::SimulatorConfig config;
    config.timing.prf_hz = 10000.0;
    config.timing.pulses = 128;
    config.timing.samples = 512;
    config.timing.sample_rate_hz = 20.0e6;
    config.timing.sample_delay_s = 2.0e-6;
    config.waveform.carrier_hz = 9.5e9;
    config.waveform.peak_power_w = 100.0;
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 5.0e6;
    config.antenna.transmit.power_gain = config.antenna.receive.power_gain = 1000.0;
    config.receiver.noise = sim::Noise{};
    config.scene.max_targets = 4;
    config.epoch = curf::Epoch{kEpoch};
    return config;
  }

  // The last dwell's samples: its host_output() bytes, which must equal its device_output()
  // bytes copied to the host. Empty on a failure (already reported).
  std::vector<unsigned char> dwell_bytes(curf::Simulator& simulator, double* host_ms = nullptr) {
    sim::DwellOutput device, host;
    if (!check(simulator.device_output(device), simulator, "device_output")) return {};
    const Clock::time_point start = Clock::now();
    if (!check(simulator.host_output(host), simulator, "host_output")) return {};
    if (host_ms) *host_ms = since(start);
    if (!require(device.bytes == host.bytes && host.bytes > 0 &&
                     host.bytes ==
                         static_cast<std::size_t>(host.channels * host.pulses * host.samples) * 8,
                 "the host and device outputs have the size of the dwell"))
      return {};
    std::vector<unsigned char> copied(device.bytes);
    if (!require(cudaMemcpy(copied.data(), device.data, device.bytes, cudaMemcpyDeviceToHost) ==
                     cudaSuccess,
                 "the device output copies to the host"))
      return {};
    if (!require(std::memcmp(copied.data(), host.data, host.bytes) == 0,
                 "host_output equals device_output copied to the host"))
      return {};
    return copied;
  }

  double energy_of(const std::vector<unsigned char>& bytes) {
    std::vector<float> samples(bytes.size() / sizeof(float));
    std::memcpy(samples.data(), bytes.data(), samples.size() * sizeof(float));
    double energy = 0;
    for (const float value : samples) energy += static_cast<double>(value) * value;
    return energy;
  }

  // Without noise: dwell 0 with `first` (in the configuration when `in_config`, else by
  // update_targets), then dwell 1 after an update to `second`. Empty on a failure.
  std::vector<std::vector<unsigned char>> quiet_dwells(const sim::TargetUpdate& first,
                                                       const sim::TargetUpdate& second,
                                                       bool in_config) {
    sim::SimulatorConfig config = radar();
    config.receiver.noise->mode = sim::NoiseMode::off;
    if (in_config) config.targets = first;
    curf::Simulator simulator;
    if (!check(simulator.setup(config), simulator, "quiet setup") ||
        (!in_config &&
         !check(simulator.update_targets(first), simulator, "quiet update_targets")) ||
        !check(simulator.execute(), simulator, "quiet dwell 0"))
      return {};
    std::vector<std::vector<unsigned char>> dwells{dwell_bytes(simulator)};
    if (!check(simulator.update_targets(second), simulator, "quiet update_targets") ||
        !check(simulator.execute(), simulator, "quiet dwell 1"))
      return {};
    dwells.push_back(dwell_bytes(simulator));
    if (dwells[0].empty() || dwells[1].empty()) return {};
    return dwells;
  }
}  // namespace

int main() {
  const std::uint64_t yaml_before = curf::config::detail::yaml_use_count();
  const sim::SimulatorConfig config = radar();
  const std::vector<double> times{-0.01, 0.1};
  std::vector<std::array<double, 3>> positions{{1000.0, 0.0, 0.0}, {1005.5, 0.0, 0.0}};
  sim::TargetTrajectory target;
  target.id = 1;
  target.rcs_sqm = 10.0;
  target.position_m = positions;

  curf::Simulator simulator;
  Clock::time_point start = Clock::now();
  if (!check(simulator.setup(config), simulator, "setup")) return 1;
  std::printf("setup: %.1f ms\n", since(start));
  if (!check(simulator.update_targets({{curf::Epoch{kEpoch}, times}, {&target, 1}}),
             simulator,
             "update_targets"))
    return 1;
  for (int dwell = 0; dwell < 5; ++dwell) {
    if (dwell == 1) {
      positions = {{1010.0, 0.0, 0.0}, {1015.5, 5.0, 0.0}};
      if (!check(simulator.update_targets({{curf::Epoch{kEpoch}, times}, {&target, 1}}),
                 simulator,
                 "update_targets"))
        return 1;
    }
    if (dwell == 3) {
      sim::Timing timing = config.timing;
      timing.prf_hz = 8000.0;
      if (!check(simulator.update_timing(timing), simulator, "update_timing")) return 1;
    }
    start = Clock::now();
    if (!check(simulator.execute(), simulator, "execute")) return 1;
    const double execute_ms = since(start);
    double host_ms = 0;
    const std::vector<unsigned char> bytes = dwell_bytes(simulator, &host_ms);
    if (bytes.empty()) return 1;
    sim::DwellOutput host;
    curf::Epoch begin{};
    double noise = 0;
    if (!check(simulator.host_output(host), simulator, "host_output") ||
        !check(simulator.dwell_start(begin), simulator, "dwell_start") ||
        !check(simulator.noise_power(noise), simulator, "noise_power"))
      return 1;
    std::printf(
        "dwell %d: start %lld ns, [%lld, %lld, %lld], execute %.1f ms, host copy %.2f ms, "
        "mean power %.3g W, noise power %.3g W\n",
        dwell,
        static_cast<long long>(begin.gps_ns - kEpoch),
        static_cast<long long>(host.channels),
        static_cast<long long>(host.pulses),
        static_cast<long long>(host.samples),
        execute_ms,
        host_ms,
        energy_of(bytes) / static_cast<double>(host.pulses * host.samples),
        noise);
  }

  // Without noise the samples are the target's echo alone: nonzero, reproducible by a second
  // Simulator given the target in its configuration, and changed by a target update.
  const std::vector<std::array<double, 3>> near{{1000.0, 0.0, 0.0}, {1005.5, 0.0, 0.0}};
  const std::vector<std::array<double, 3>> far{{1200.0, 30.0, 0.0}, {1194.5, 30.0, 0.0}};
  sim::TargetTrajectory first = target, second = target;
  first.position_m = near;
  second.position_m = far;
  const sim::TargetUpdate before{{curf::Epoch{kEpoch}, times}, {&first, 1}};
  const sim::TargetUpdate after{{curf::Epoch{kEpoch}, times}, {&second, 1}};
  const std::vector<std::vector<unsigned char>> one = quiet_dwells(before, after, false);
  const std::vector<std::vector<unsigned char>> two = quiet_dwells(before, after, true);
  if (one.empty() || two.empty()) return 1;
  const double energy0 = energy_of(one[0]), energy1 = energy_of(one[1]);
  std::printf("without noise: dwell 0 energy %.3g, dwell 1 energy %.3g (sum of |IQ|^2)\n",
              energy0,
              energy1);
  if (!require(energy0 > 0 && energy1 > 0, "a dwell with a target and no noise has energy") ||
      !require(one[0] == two[0],
               "the targets by update_targets and in the configuration give the same dwell 0") ||
      !require(one[1] == two[1],
               "two Simulators updated alike give the same dwell 1 after the update") ||
      !require(one[0] != one[1], "the target update changes the dwell"))
    return 1;

  // Land clutter: a sigma0 table that holds grazing 0 (the platform stands at the origin).
  {
    const std::vector<double> grazing{0.0, 10.0}, levels{-20.0, -15.0};
    sim::ClutterRegion region;
    region.shape.annulus = {{0.0, 0.0}, {300.0, 2000.0}, std::array<double, 2>{-20.0, 20.0}};
    region.terrain.kind = sim::ClutterTerrainKind::sigma0_table;
    region.terrain.sigma0_table = {grazing, levels};
    region.seed = 11;
    sim::SimulatorConfig clutter = radar();
    clutter.receiver.noise->mode = sim::NoiseMode::off;
    clutter.advanced.device_memory_budget_bytes = std::int64_t{2} << 30;
    clutter.clutter = sim::LandClutter{100000, {&region, 1}};
    curf::Simulator ground;
    start = Clock::now();
    if (!check(ground.setup(clutter), ground, "clutter setup")) return 1;
    const double setup_ms = since(start);
    if (!check(ground.execute(), ground, "clutter dwell 0")) return 1;
    const std::vector<unsigned char> dwell0 = dwell_bytes(ground);
    if (!check(ground.execute(), ground, "clutter dwell 1")) return 1;
    const std::vector<unsigned char> dwell1 = dwell_bytes(ground);
    if (dwell0.empty() || dwell1.empty()) return 1;
    std::printf("land clutter: setup %.1f ms, dwell energy %.3g (sum of |IQ|^2)\n",
                setup_ms,
                energy_of(dwell0));
    if (!require(energy_of(dwell0) > 0, "a clutter dwell without noise has energy") ||
        !require(dwell0 == dwell1, "the clutter's draws repeat across dwells"))
      return 1;
  }

  // Terrain: an X-band stepped-frequency collection of 16 pulses over a 32 m region of a 64 m
  // flat-farmland surface, polarized isotropic V antennas, the platform 6 km up and 6 km south.
  {
    sim::SimulatorConfig sar;
    sar.mode = sim::Mode::sar;
    sar.domain = sim::SampleDomain::frequency;
    sar.timing.prf_hz = 100.0;
    sar.timing.pulses = 16;
    sar.timing.samples = 65;
    sar.waveform.carrier_hz = 9.65e9;
    sar.waveform.family = sim::WaveformFamily::lfm;
    sar.waveform.duration_s = 1.0e-5;
    sar.waveform.bandwidth_hz = 1.65e8;
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::polarized;
    pattern.family = sim::PatternFamily::isotropic;
    pattern.polarization.kind = sim::PolarizationKind::v;
    sar.antenna.transmit = sar.antenna.receive = pattern;
    sim::MotionModel mast;
    mast.position_m = {0.0, -6000.0, 6000.0};
    sim::Platform platform;
    platform.motion = 0;
    sar.platforms = {&platform, 1};
    sar.motions = {&mast, 1};
    sar.epoch = curf::Epoch{kEpoch};
    sar.sar.frequency_step_hz = 2.5e6;
    sim::Terrain terrain;
    terrain.surface.seed = 7;
    terrain.surface.origin_m = {-32.0, -32.0};
    terrain.surface.extent_m = {64.0, 64.0};
    terrain.surface.preset = sim::SurfacePreset::flat_farmland;
    terrain.clutter.region = {{-16.0, -16.0}, {32.0, 32.0}};
    terrain.clutter.components.motion = false;
    sar.terrain = terrain;
    curf::Simulator ground;
    start = Clock::now();
    if (!check(ground.setup(sar), ground, "terrain setup")) return 1;
    const double setup_ms = since(start);
    start = Clock::now();
    if (!check(ground.execute(), ground, "terrain dwell 0")) return 1;
    const double first_ms = since(start);
    const std::vector<unsigned char> dwell0 = dwell_bytes(ground);
    start = Clock::now();
    if (!check(ground.execute(), ground, "terrain dwell 1")) return 1;
    const double second_ms = since(start);
    const std::vector<unsigned char> dwell1 = dwell_bytes(ground);
    if (dwell0.empty() || dwell1.empty()) return 1;
    std::printf(
        "terrain: setup %.1f ms, dwell 0 %.1f ms, dwell 1 (rebuilt) %.1f ms, dwell energy "
        "%.3g (sum of |IQ|^2)\n",
        setup_ms,
        first_ms,
        second_ms,
        energy_of(dwell0));
    if (!require(energy_of(dwell0) > 0, "a terrain dwell without noise has energy") ||
        !require(dwell0 == dwell1, "the terrain's draws repeat across dwells"))
      return 1;
  }

  // The sea: pulse-Doppler from a 60 m mast over a 10 m region of sea-clutter patches at 80 m
  // ground range, the sea over 32 m at 0.25 m without second order, polarized isotropic H
  // antennas, 8 pulses in one block. A second dwell (a pipeline built for it) differs: the
  // speckle draws follow the transmission IDs.
  {
    sim::SimulatorConfig pd;
    pd.timing.prf_hz = 1000.0;
    pd.timing.pulses = 8;
    pd.timing.samples = 100;
    pd.timing.sample_rate_hz = 1.0e8;
    pd.timing.sample_delay_s = 5.0e-7;
    pd.waveform.carrier_hz = 9.65e9;
    pd.waveform.family = sim::WaveformFamily::lfm;
    pd.waveform.duration_s = 1.0e-7;
    pd.waveform.bandwidth_hz = 5.0e7;
    sim::AntennaPattern pattern;
    pattern.type = sim::AntennaType::polarized;
    pattern.family = sim::PatternFamily::isotropic;
    pattern.polarization.kind = sim::PolarizationKind::h;
    pd.antenna.transmit = pd.antenna.receive = pattern;
    sim::MotionModel mast;
    mast.position_m = {0.0, 0.0, 60.0};
    sim::Platform platform;
    platform.motion = 0;
    pd.platforms = {&platform, 1};
    pd.motions = {&mast, 1};
    pd.epoch = curf::Epoch{kEpoch};
    sim::Sea sea;
    sea.surface.seed = 7;
    sea.surface.region.center_m = std::array<double, 2>{85.0, 0.0};
    sea.surface.region.extent_m = std::array<double, 2>{32.0, 32.0};
    sea.surface.region.spacing_m = 0.25;
    sea.surface.second_order.enabled = false;
    sea.clutter.emplace().seed = 3;
    sea.clutter->region = {{80.0, -5.0}, {10.0, 10.0}};
    pd.sea = sea;
    curf::Simulator ocean;
    start = Clock::now();
    if (!check(ocean.setup(pd), ocean, "sea setup")) return 1;
    const double setup_ms = since(start);
    start = Clock::now();
    if (!check(ocean.execute(), ocean, "sea dwell 0")) return 1;
    const double first_ms = since(start);
    const std::vector<unsigned char> dwell0 = dwell_bytes(ocean);
    start = Clock::now();
    if (!check(ocean.execute(), ocean, "sea dwell 1")) return 1;
    const double second_ms = since(start);
    const std::vector<unsigned char> dwell1 = dwell_bytes(ocean);
    if (dwell0.empty() || dwell1.empty()) return 1;
    std::printf(
        "sea: setup %.1f ms, dwell 0 %.1f ms, dwell 1 (rebuilt) %.1f ms, dwell energy %.3g (sum "
        "of |IQ|^2)\n",
        setup_ms,
        first_ms,
        second_ms,
        energy_of(dwell0));
    if (!require(energy_of(dwell0) > 0, "a sea dwell without noise has energy") ||
        !require(dwell0 != dwell1, "the sea clutter's speckle draws differ across dwells"))
      return 1;

    // Vessel wakes over that sea (the wake model linked into the Simulator's library, no
    // plug-in file): without vessels the dwell is the plain sea's, byte for byte, in every build.
    pd.wakes = sim::Wakes{};
    curf::Simulator calm;
    start = Clock::now();
    if (!check(calm.setup(pd), calm, "wake setup")) return 1;
    if (!check(calm.execute(), calm, "wake dwell 0")) return 1;
    std::printf("wake without vessels: setup and dwell %.1f ms\n", since(start));
    if (!require(dwell_bytes(calm) == dwell0, "a wake without vessels is the plain sea")) return 1;
#if CURF_CONSUMER_COMPLEX_SCENE == 1
    // With the complex scene: a 30 m box at 5 m/s whose stern is 5 m beyond the region, a vessel
    // that does not scatter, its wake's film, bubbles and foam over the last 60 s.
    sim::Mesh hull;
    hull.mesh.procedural = sim::ProceduralMesh{};
    hull.mesh.procedural->shape = sim::MeshShape::box;
    hull.mesh.procedural->size_x_m = 30.0;
    hull.mesh.procedural->size_y_m = 6.0;
    hull.mesh.procedural->size_z_m = 4.0;
    hull.position_m = {105.0, 0.0, 0.0};
    hull.velocity_m_s = {5.0, 0.0, 0.0};
    pd.meshes = {&hull, 1};
    sim::WakeVessel vessel;
    vessel.bubble_source_m = 2.0;
    sim::Wakes wakes;
    wakes.components.kelvin = false;
    wakes.max_age_s = 60.0;
    wakes.vessels = {&vessel, 1};
    pd.wakes = wakes;
    curf::Simulator wake;
    start = Clock::now();
    if (!check(wake.setup(pd), wake, "vessel wake setup")) return 1;
    if (!check(wake.execute(), wake, "vessel wake dwell 0")) return 1;
    std::printf("vessel wake: setup and dwell %.1f ms\n", since(start));
    const std::vector<unsigned char> waked = dwell_bytes(wake);
    if (!require(energy_of(waked) > 0 && waked != dwell0, "a vessel's wake changes the sea"))
      return 1;
#endif
  }

  // Ship motion: a static radar 4000 m up, a 1 m^2 target at the center of gravity of a hull
  // with the particulars of an 81 m trawler on a 5 m/s track 2000 m away, riding a sea-state-3
  // sea over 256 m without clutter; 16 pulses, no noise.
  {
    sim::SimulatorConfig pd;
    pd.timing.prf_hz = 100.0;
    pd.timing.pulses = 16;
    pd.timing.samples = 256;
    pd.timing.sample_rate_hz = 67108864.0;
    pd.timing.sample_delay_s = 2.9636e-05;
    pd.waveform.carrier_hz = 9.65e9;
    pd.waveform.family = sim::WaveformFamily::barker13;
    pd.waveform.chip_duration_s = 5.960464477539063e-08;
    pd.receiver.noise = sim::Noise{};
    pd.receiver.noise->mode = sim::NoiseMode::off;
    sim::MotionModel models[3];
    models[0].kind = sim::MotionKind::track;
    models[0].track = sim::TrackKind::constant_velocity;
    models[0].position_m = {0.0, 2000.0, -1.0};
    models[0].heading_rad = 3.141592653589793;
    models[0].speed_m_s = 5.0;
    models[1].kind = sim::MotionKind::seakeeping;
    models[1].base = 0;
    sim::SeakeepingHull& hull = models[1].seakeeping.hull;
    hull.length_m = 81.2;
    hull.beam_m = 15.68;
    hull.draft_m = 6.5;
    hull.center_of_gravity_m = {0.0, 0.0, -1.0};
    hull.natural_periods_s = sim::HullModes{5.97579568911936, 9.831405533686297, 5.175190874602902};
    hull.damping_ratio = {0.25, 0.08, 0.25};
    models[2].position_m = {0.0, 0.0, 4000.0};
    sim::Platform platform;
    platform.motion = 2;
    pd.platforms = {&platform, 1};
    pd.motions = {models, 3};
    pd.epoch = curf::Epoch{kEpoch};
    sim::Sea sea;
    sea.surface.seed = 7;
    sea.surface.direction_deg = 270.0;
    sea.surface.region.center_m = std::array<double, 2>{0.0, 2000.0};
    sea.surface.region.extent_m = std::array<double, 2>{256.0, 256.0};
    sea.surface.region.spacing_m = 1.0;
    sea.surface.second_order.enabled = false;
    pd.sea = sea;
    const auto dwell_on = [&](std::size_t body, const char* label) {
      sim::PlainTarget target;
      target.id = 1;
      target.body = body;
      sim::TargetUpdate update;
      update.plain = {&target, 1};
      curf::Simulator ship;
      if (!check(ship.setup(pd), ship, label) || !check(ship.update_targets(update), ship, label) ||
          !check(ship.execute(), ship, label))
        return std::vector<unsigned char>{};
      return dwell_bytes(ship);
    };
    start = Clock::now();
    const std::vector<unsigned char> riding = dwell_on(1, "seakeeping dwell");
    std::printf("ship motion: setup, update and dwell %.1f ms\n", since(start));
    const std::vector<unsigned char> track = dwell_on(0, "track dwell");
    if (riding.empty() || track.empty()) return 1;
    if (!require(energy_of(riding) > 0, "a target on a seakeeping hull has energy") ||
        !require(riding != track, "the wave response moves the target off its track"))
      return 1;
  }

  // A mesh: a 2 m plate facing the radar 100 m away, physical optics, pulse-Doppler from the
  // origin, 8 pulses in one block. A build without the complex scene refuses it.
  {
    sim::SimulatorConfig pd;
    pd.timing.prf_hz = 1000.0;
    pd.timing.pulses = 8;
    pd.timing.samples = 100;
    pd.timing.sample_rate_hz = 1.0e8;
    pd.timing.sample_delay_s = 2.0e-7;
    pd.waveform.carrier_hz = 1.0e10;
    pd.waveform.family = sim::WaveformFamily::lfm;
    pd.waveform.duration_s = 1.0e-7;
    pd.waveform.bandwidth_hz = 5.0e7;
    pd.epoch = curf::Epoch{kEpoch};
    pd.advanced.device_memory_budget_bytes = std::int64_t{1} << 30;
    sim::Mesh plate;
    plate.mesh.procedural = sim::ProceduralMesh{};
    plate.mesh.procedural->width_m = 2.0;
    plate.mesh.procedural->height_m = 2.0;
    plate.position_m = {0.0, 100.0, 0.0};
    plate.attitude = {0.7071067811865476, 0.7071067811865476, 0.0, 0.0};
    plate.scattering.method = sim::MeshMethod::po;
    plate.scattering.max_tile_m = 0.5;
    pd.meshes = {&plate, 1};
    curf::Simulator scene;
    start = Clock::now();
    const curf::Status status = scene.setup(pd);
    // Unset (-1): the outcome tells which build this is.
    const bool complex_scene = CURF_CONSUMER_COMPLEX_SCENE < 0
                                   ? status.code != curf::StatusCode::not_supported
                                   : CURF_CONSUMER_COMPLEX_SCENE == 1;
    if (!complex_scene) {
      if (!require(status.code == curf::StatusCode::not_supported &&
                       std::strcmp(scene.last_error().path, "meshes") == 0,
                   "a build without the complex scene refuses a mesh at meshes"))
        return 1;
      std::printf("mesh: not built (%s)\n", scene.last_error().message);
    } else {
      if (!check(status, scene, "mesh setup")) return 1;
      const double setup_ms = since(start);
      start = Clock::now();
      if (!check(scene.execute(), scene, "mesh dwell 0")) return 1;
      const double first_ms = since(start);
      const std::vector<unsigned char> dwell0 = dwell_bytes(scene);
      start = Clock::now();
      if (!check(scene.execute(), scene, "mesh dwell 1")) return 1;
      const double second_ms = since(start);
      const std::vector<unsigned char> dwell1 = dwell_bytes(scene);
      if (dwell0.empty() || dwell1.empty()) return 1;
      std::printf(
          "mesh: setup %.1f ms, dwell 0 %.1f ms, dwell 1 (rebuilt) %.1f ms, dwell energy %.3g "
          "(sum of |IQ|^2)\n",
          setup_ms,
          first_ms,
          second_ms,
          energy_of(dwell0));
      if (!require(energy_of(dwell0) > 0, "a mesh dwell without noise has energy") ||
          !require(dwell0 == dwell1, "a mesh standing still repeats across dwells"))
        return 1;
    }
  }

  if (!require(curf::config::detail::yaml_use_count() == yaml_before,
               "the run made no call into the YAML reader"))
    return 1;
  std::puts("installed simulator consumer: PASS");
  return 0;
}

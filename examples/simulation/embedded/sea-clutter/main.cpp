// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The ocean surface and sea clutter through curf::Simulator, in pulse-Doppler and in
 * SAR. A sea-state-4 sea (JONSWAP, the preset's wind) is generated on the GPU; the sea clutter
 * samples it on a grid of 1 m patches (Bragg, specular, breakers, speckle, modulation).
 * - Pulse-Doppler: an X-band coastal radar 25 m up looks out to sea at a patch 500 to 564 m
 *   away, at a grazing angle under 3 degrees; the waves travel toward the radar. Dwell 1 adds a
 *   10 m^2 buoy in the patch (update_targets).
 * - SAR: an X-band stepped-frequency SAR on an aircraft 3 km up looks down at 35 degrees of
 *   grazing at a 32 m patch of the same sea; two apertures, the beam mounted on the patch.
 * The sea is set once by setup(); every dwell after the first is a pipeline built for it (about
 * 5 s each: the sea and the clutter are created again), so this program runs for about 25 s.
 *
 * Per dwell it prints the clutter-to-noise ratio, the contrast between the ranges of the patch
 * and the ranges outside it, and in pulse-Doppler the Doppler centroid of the sea clutter and
 * the buoy's signal-to-clutter ratio.
 *
 * Self-check: in every dwell the patch's ranges stand at least 10 dB above the ranges outside
 * it; in pulse-Doppler the Doppler centroid is positive and below 300 Hz (waves running toward
 * the radar: Bragg waves at 10 Hz plus the orbital and drift motion of the surface) and the buoy
 * stands at least 15 dB above the sea at its range; in SAR the clutter-to-noise ratio is above
 * 3 dB. A failed check is printed; the program exits 1.
 */
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <vector>

#include "example.hpp"

using namespace example;

namespace {
  // The sea both radars see: sea state 4, waves running toward -x (toward the coastal radar).
  sim::Sea sea_around(std::array<double, 2> center_m, sim::SeaPatchRegion patches) {
    sim::Sea sea;
    sea.surface.seed = 7;
    sea.surface.sea_state = 4;
    sea.surface.direction_deg = 180.0;  // the direction the waves travel toward
    sea.surface.region.center_m = center_m;
    sea.surface.region.extent_m = std::array<double, 2>{96.0, 96.0};
    sea.surface.region.spacing_m = 0.25;
    sea.surface.second_order.enabled = false;
    sea.clutter = sim::SeaClutter{.seed = 3, .region = patches, .patch_spacing_m = 1.0};
    return sea;
  }

  // The mounting that turns a pattern's boresight (+x) to azimuth `az` and elevation `el` in
  // the body frame: R_z(az) R_y(-el) as a quaternion [w, x, y, z].
  std::array<double, 4> mounting(double az, double el) {
    const double cz = std::cos(az / 2), sz = std::sin(az / 2);
    const double cy = std::cos(-el / 2), sy = std::sin(-el / 2);
    return {cz * cy, -sz * sy, cz * sy, sz * cy};
  }

  bool fail(const char* what, int dwell, double value, double limit) {
    std::fprintf(stderr, "dwell %d: %s %.1f (limit %.1f)\n", dwell, what, value, limit);
    return false;
  }

  // ---- Pulse-Doppler from the coast. ----
  bool coastal() {
    constexpr double kSampleRate = 60.0e6, kSampleDelay = 3.0e-6;  // window from 450 m
    sim::SimulatorConfig config;
    config.timing.prf_hz = 2000.0;
    config.timing.pulses = 128;  // 15.6 Hz Doppler bins
    config.timing.samples = 132;
    config.timing.sample_rate_hz = kSampleRate;
    config.timing.sample_delay_s = kSampleDelay;
    config.waveform.carrier_hz = 9.4e9;
    config.waveform.peak_power_w = 200.0;
    config.waveform.family = sim::WaveformFamily::lfm;
    config.waveform.duration_s = 1.0e-6;
    config.waveform.bandwidth_hz = 50.0e6;  // 3 m range resolution
    // The sea clutter writes [HH, VV] carriers: a polarized antenna, horizontal (HH). A 2 x 20
    // degree beam, level, 30 dB.
    const sim::AntennaPattern beam{.type = sim::AntennaType::polarized,
                                   .family = sim::PatternFamily::gaussian,
                                   .az_beamwidth_rad = 2.0 * kDegree,
                                   .el_beamwidth_rad = 20.0 * kDegree,
                                   .power_gain = 1000.0,
                                   .polarization = {.kind = sim::PolarizationKind::h}};
    config.antenna.transmit = config.antenna.receive = beam;
    config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
    const sim::MotionModel tower{.position_m = {0.0, 0.0, 25.0}};
    const sim::Platform radar{.motion = 0};
    config.motions = {&tower, 1};
    config.platforms = {&radar, 1};
    config.sea = sea_around({532.0, 0.0}, {{500.0, -16.0}, {64.0, 32.0}});
    config.scene.max_targets = 1;
    config.epoch = curf::Epoch{kEpoch};

    curf::Simulator simulator;
    Clock::time_point start = Clock::now();
    if (!check(simulator.setup(config), simulator, "setup")) return false;
    std::printf("pulse-Doppler setup: %.1f ms\n", ms_since(start));
    std::printf(
        "dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  "
        "patch_vs_outside_dB  centroid_Hz  buoy_SCR_dB  change\n");

    const std::vector<std::complex<double>> replica = lfm_replica(config.waveform, kSampleRate);
    const Vec3 buoy{532.0, 0.0, 1.0};
    const auto lag_of = [&](double range) {
      return (2 * range / kSpeedOfLight - kSampleDelay) * kSampleRate;
    };
    bool good = true;
    for (int index = 0; index < 2; ++index) {
      if (index == 1) {
        const std::vector<double> times{0.0, 10.0};
        const std::vector<Vec3> still{buoy, buoy};
        const sim::TargetTrajectory target{.id = 1, .rcs_sqm = 10.0, .position_m = still};
        if (!check(simulator.update_targets({{curf::Epoch{kEpoch}, times}, {&target, 1}}),
                   simulator,
                   "update_targets"))
          return false;
      }
      start = Clock::now();
      if (!check(simulator.execute(), simulator, "execute")) return false;
      const double execute_ms = ms_since(start);
      Dwell dwell;
      if (!read_dwell(simulator, dwell)) return false;

      // Range: matched-filter power per lag; the patch spans 500 to 564 m of ground range.
      const std::vector<double> power = range_power(dwell, 0, replica);
      double patch = 0, outside = 0;
      int in_count = 0, out_count = 0;
      for (std::size_t l = 0; l + replica.size() < power.size(); ++l) {
        const double range = kSpeedOfLight / 2 * (kSampleDelay + double(l) / kSampleRate);
        if (range >= 505 && range <= 560 && std::abs(range - 532) > 6)
          patch += power[l], ++in_count;
        if (range < 490 || range > 575) outside += power[l], ++out_count;
      }
      const double contrast_db = db((patch / in_count) / (outside / out_count));
      // Doppler centroid: the slow-time spectrum of the compressed patch lags (away from the
      // buoy), its power-weighted mean frequency in [-PRF/2, PRF/2).
      std::vector<double> spectrum(static_cast<std::size_t>(dwell.host.pulses), 0.0);
      std::vector<std::vector<std::complex<double>>> rows;
      for (std::int64_t p = 0; p < dwell.host.pulses; ++p)
        rows.push_back(compress(dwell, 0, p, replica));
      const auto n = static_cast<double>(dwell.host.pulses);
      for (std::size_t l = 0; l < power.size(); ++l) {
        const double range = kSpeedOfLight / 2 * (kSampleDelay + double(l) / kSampleRate);
        if (range < 505 || range > 560 || std::abs(range - 532) <= 6) continue;
        for (std::size_t f = 0; f < spectrum.size(); ++f) {
          std::complex<double> sum = 0;
          for (std::size_t p = 0; p < rows.size(); ++p)
            sum += rows[p][l] * std::polar(1.0, -2 * std::numbers::pi * double(f * p) / n);
          spectrum[f] += std::norm(sum);
        }
      }
      double weight = 0, moment = 0;
      for (std::size_t f = 0; f < spectrum.size(); ++f) {
        const double hz =
            std::remainder(double(f) * config.timing.prf_hz / n, config.timing.prf_hz);
        weight += spectrum[f], moment += spectrum[f] * hz;
      }
      const double centroid = moment / weight;
      // The buoy: the strongest lag within one bin of its range against the patch's mean.
      const auto at =
          static_cast<std::int64_t>(std::lround(lag_of(distance({0.0, 0.0, 25.0}, buoy))));
      const double scr_db = db(power[peak_lag(power, at - 1, at + 1)] / (patch / in_count));
      const double cnr_db = db(dwell.mean_power_w / dwell.noise_w - 1);
      std::array<char, 16> buoy_column{"-"};  // no buoy in dwell 0
      if (index == 1) std::snprintf(buoy_column.data(), buoy_column.size(), "%.1f", scr_db);
      std::printf(
          "%5d  %8.1f  [%lld, %lld, %lld]  %10.1f  %12.3e  %8.2e  %6.1f  %19.1f  %11.1f  %11s  "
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
          centroid,
          buoy_column.data(),
          index == 0 ? "first dwell" : "buoy added (rebuilt)");
      if (!(contrast_db >= 10.0))
        good = fail("patch against outside, dB:", index, contrast_db, 10.0);
      if (!(centroid > 0.0 && centroid < 300.0))
        good = fail("Doppler centroid, Hz:", index, centroid, 300.0);
      if (index == 1 && !(scr_db >= 15.0))
        good = fail("buoy signal-to-clutter, dB:", index, scr_db, 15.0);
    }
    return good;
  }

  // ---- SAR from an aircraft. ----
  bool airborne() {
    constexpr double kSpeed = 100.0;
    // 3 km up, 4.3 km south of the patch: 35 degrees of grazing.
    constexpr Vec3 kStart{-12.8, -4285.0, 3000.0};
    sim::SimulatorConfig config;
    config.mode = sim::Mode::sar;
    config.domain = sim::SampleDomain::frequency;
    config.timing.prf_hz = 400.0;
    config.timing.pulses = 64;
    config.timing.samples = 128;
    config.waveform.carrier_hz = 9.6e9;
    config.waveform.peak_power_w = 1000.0;
    config.waveform.family = sim::WaveformFamily::ideal_fd;
    config.waveform.pulse_energy_s = 10.0e-6;
    config.sar.frequency_step_hz = 1.5e6;  // 100 m unambiguous, 192 MHz
    config.sar.delay_support_s = {-0.3e-6, 0.3e-6};
    // A 3 x 8 degree beam (32 dB, vertical polarization) mounted on the patch: 90 degrees to
    // the left of the track, 35 degrees down. At 5.2 km it is 270 m wide, so the 16 m the
    // aircraft flies per aperture need no re-pointing.
    const sim::AntennaPattern beam{
        .type = sim::AntennaType::polarized,
        .family = sim::PatternFamily::gaussian,
        .az_beamwidth_rad = 3.0 * kDegree,
        .el_beamwidth_rad = 8.0 * kDegree,
        .power_gain = 1600.0,
        .pattern_to_body = mounting(90.0 * kDegree, -std::atan2(kStart[2], -kStart[1])),
        .polarization = {.kind = sim::PolarizationKind::v}};
    config.antenna.transmit = config.antenna.receive = beam;
    config.receiver.noise = sim::Noise{.mode = sim::NoiseMode::hardware, .noise_factor = 3.0};
    const sim::MotionModel flight{.position_m = kStart, .velocity_m_s = {kSpeed, 0.0, 0.0}};
    const sim::Platform aircraft{.motion = 0};
    config.motions = {&flight, 1};
    config.platforms = {&aircraft, 1};
    config.sea = sea_around({0.0, 0.0}, {{-16.0, -16.0}, {32.0, 32.0}});
    config.epoch = curf::Epoch{kEpoch};

    curf::Simulator simulator;
    Clock::time_point start = Clock::now();
    if (!check(simulator.setup(config), simulator, "setup")) return false;
    std::printf("SAR setup: %.1f ms\n", ms_since(start));
    std::printf(
        "dwell  start_ms  shape            execute_ms  mean_power_W  noise_W   CNR_dB  "
        "patch_vs_outside_dB  aircraft_x_m  change\n");
    bool good = true;
    for (int index = 0; index < 2; ++index) {
      start = Clock::now();
      if (!check(simulator.execute(), simulator, "execute")) return false;
      const double execute_ms = ms_since(start);
      Dwell dwell;
      sim::SarDescription d;
      if (!read_dwell(simulator, dwell) || !check(simulator.collection(d), simulator, "collection"))
        return false;
      // Range profiles at differential slant range r in [-50, 50) m: the 32 m patch at 35
      // degrees spans about +-13 m.
      double patch = 0, outside = 0;
      int in_count = 0, out_count = 0;
      for (int r = -50; r < 50; ++r) {
        double power = 0;
        for (std::int64_t p = 0; p < d.pulses; ++p) {
          std::complex<double> sum = 0;
          std::complex<double> turn =
              std::polar(1.0, 4 * std::numbers::pi * d.first_frequency_hz * r / kSpeedOfLight);
          const std::complex<double> step =
              std::polar(1.0, 4 * std::numbers::pi * d.frequency_step_hz * r / kSpeedOfLight);
          for (std::int64_t k = 0; k < d.samples; ++k, turn *= step)
            sum += dwell.at(0, p, k) * turn;
          power += std::norm(sum);
        }
        if (std::abs(r) <= 12) patch += power, ++in_count;
        if (std::abs(r) >= 25) outside += power, ++out_count;
      }
      const double contrast_db = db((patch / in_count) / (outside / out_count));
      const double cnr_db = db(dwell.mean_power_w / dwell.noise_w - 1);
      std::printf(
          "%5d  %8.1f  [%lld, %lld, %lld]  %10.1f  %12.3e  %8.2e  %6.1f  %19.1f  %12.1f  %s\n",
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
          d.transmit_position_m[static_cast<std::size_t>(d.pulses / 2)][0],
          index == 0 ? "first dwell (prepared by setup)" : "next aperture (rebuilt)");
      if (!(contrast_db >= 10.0))
        good = fail("patch against outside, dB:", index, contrast_db, 10.0);
      if (!(cnr_db > 3.0)) good = fail("clutter-to-noise ratio, dB:", index, cnr_db, 3.0);
    }
    return good;
  }
}  // namespace

int main() {
  const bool coast = coastal();
  const bool air = airborne();
  if (!coast || !air) return 1;
  std::puts("every dwell passed its checks");
  return 0;
}

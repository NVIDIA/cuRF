// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief What the example programs share, none of it configuration: reporting a refused call,
 * timing a call, reading a dwell back with its start and noise power, and a host matched filter
 * for an LFM pulse. Each program fills its own sim::SimulatorConfig in plain view.
 */
#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <curf/simulator/simulator.hpp>
#include <numbers>
#include <vector>

namespace example {
  namespace sim = curf::sim;
  using Vec3 = std::array<double, 3>;
  using Clock = std::chrono::steady_clock;

  constexpr double kSpeedOfLight = 299792458.0;         // m/s
  constexpr std::int64_t kEpoch = 1400000000000000000;  // GPS ns of the first dwell
  constexpr double kDegree = std::numbers::pi / 180.0;  // rad

  /** Print a refused or failed call with the Simulator's detail; false on failure. */
  inline bool check(curf::Status status, const curf::Simulator& simulator, const char* call) {
    if (curf::is_ok(status)) return true;
    const curf::config::Error& error = simulator.last_error();
    std::fprintf(stderr, "%s: %s [%s: %s]\n", call, status.message, error.path, error.message);
    return false;
  }

  /**
   * True (after printing the skip line) when `status` is the refusal of a build without the
   * complex scene (OptiX): not_supported at one of the paths that name mesh content.
   */
  inline bool skipped_without_complex_scene(curf::Status status,
                                            const curf::Simulator& simulator) {
    if (status.code != curf::StatusCode::not_supported) return false;
    const char* path = simulator.last_error().path;
    const std::array<const char*, 4> mesh_paths{"meshes",
                                                "mesh_scene",
                                                "sea.hulls",
                                                "wakes.vessels"};
    if (std::ranges::none_of(mesh_paths, [&](const char* p) { return std::strcmp(path, p) == 0; }))
      return false;
    std::printf("skipped: built without the complex scene (%s: %s)\n",
                path,
                simulator.last_error().message);
    return true;
  }

  inline double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  }

  /** Seconds from `reference` to `at`. */
  inline double seconds(curf::Epoch at, curf::Epoch reference = curf::Epoch{kEpoch}) {
    return static_cast<double>(at.gps_ns - reference.gps_ns) * 1e-9;
  }

  inline double distance(const Vec3& a, const Vec3& b) {
    return std::hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
  }

  inline double db(double ratio) { return 10.0 * std::log10(ratio); }

  /** The last dwell on the host, with its start, its declared noise power and its mean power. */
  struct Dwell {
    sim::DwellOutput host;
    curf::Epoch start{};
    double noise_w = 0;       ///< declared noise power per complex sample, W
    double mean_power_w = 0;  ///< mean |IQ|^2 over the whole dwell, W

    /** Sample s of pulse p of channel c. */
    [[nodiscard]] std::complex<double> at(std::int64_t c, std::int64_t p, std::int64_t s) const {
      const auto* iq = static_cast<const std::complex<float>*>(host.data);
      return iq[(c * host.pulses + p) * host.samples + s];
    }
  };

  inline bool read_dwell(curf::Simulator& simulator, Dwell& dwell) {
    if (!check(simulator.host_output(dwell.host), simulator, "host_output") ||
        !check(simulator.dwell_start(dwell.start), simulator, "dwell_start") ||
        !check(simulator.noise_power(dwell.noise_w), simulator, "noise_power"))
      return false;
    const auto* iq = static_cast<const std::complex<float>*>(dwell.host.data);
    const std::size_t count = dwell.host.bytes / sizeof(std::complex<float>);
    double sum = 0;
    for (std::size_t i = 0; i < count; ++i) sum += std::norm(std::complex<double>(iq[i]));
    dwell.mean_power_w = sum / static_cast<double>(count);
    return true;
  }

  /**
   * The baseband LFM pulse of the waveform model, exp(i 2 pi (0.5 (B / T) t^2 - 0.5 B t)) on
   * [0, T), sampled at the receiver's rate.
   */
  inline std::vector<std::complex<double>> lfm_replica(const sim::Waveform& waveform,
                                                       double sample_rate_hz) {
    std::vector<std::complex<double>> replica;
    const double rate = waveform.bandwidth_hz / waveform.duration_s;
    const std::int64_t count = std::llround(waveform.duration_s * sample_rate_hz);
    for (std::int64_t k = 0; k < count; ++k) {
      const double t = static_cast<double>(k) / sample_rate_hz;
      const double phase =
          2 * std::numbers::pi * (0.5 * rate * t * t - 0.5 * waveform.bandwidth_hz * t);
      replica.emplace_back(std::cos(phase), std::sin(phase));
    }
    return replica;
  }

  /**
   * Matched filter of one receive window (channel c, pulse p): lag l correlates the samples from
   * l on with the replica, so an echo whose leading edge is at sample l peaks at lag l. Lags past
   * the end of the window see zeros.
   */
  inline std::vector<std::complex<double>> compress(
      const Dwell& dwell,
      std::int64_t c,
      std::int64_t p,
      const std::vector<std::complex<double>>& replica) {
    std::vector<std::complex<double>> out(static_cast<std::size_t>(dwell.host.samples));
    for (std::int64_t lag = 0; lag < dwell.host.samples; ++lag) {
      std::complex<double> sum = 0;
      for (std::size_t k = 0; k < replica.size() && lag + std::int64_t(k) < dwell.host.samples; ++k)
        sum += dwell.at(c, p, lag + static_cast<std::int64_t>(k)) * std::conj(replica[k]);
      out[static_cast<std::size_t>(lag)] = sum;
    }
    return out;
  }

  /** Matched-filter power per lag, summed over the pulses of channel c (noncoherently). */
  inline std::vector<double> range_power(const Dwell& dwell,
                                         std::int64_t c,
                                         const std::vector<std::complex<double>>& replica) {
    std::vector<double> power(static_cast<std::size_t>(dwell.host.samples), 0.0);
    for (std::int64_t p = 0; p < dwell.host.pulses; ++p) {
      const std::vector<std::complex<double>> row = compress(dwell, c, p, replica);
      for (std::size_t l = 0; l < row.size(); ++l) power[l] += std::norm(row[l]);
    }
    return power;
  }

  /** The lag of the largest value of `power` in [first, last] (clamped to the window). */
  inline std::size_t peak_lag(const std::vector<double>& power,
                              std::int64_t first,
                              std::int64_t last) {
    const auto n = static_cast<std::int64_t>(power.size());
    first = std::max<std::int64_t>(first, 0);
    last = std::min<std::int64_t>(last, n - 1);
    std::int64_t best = first;
    for (std::int64_t l = first; l <= last; ++l)
      if (power[static_cast<std::size_t>(l)] > power[static_cast<std::size_t>(best)]) best = l;
    return static_cast<std::size_t>(best);
  }
}  // namespace example

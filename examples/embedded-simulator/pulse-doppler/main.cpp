// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <complex>
#include <cstdio>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "curf/coordinates/fmcw_axes.hpp"
#include "curf/coordinates/pulsed_axes.hpp"
#include "curf/signal/pulse_compression.hpp"
#include "curf/signal/spectral.hpp"
#include "example.hpp"

namespace {
  using Complex = std::complex<float>;

  void check_cuda(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
  }

  template <typename T>
  struct Buffer {
    explicit Buffer(std::size_t count) {
      check_cuda(cudaMallocManaged(reinterpret_cast<void**>(&data), count * sizeof(T)));
    }
    ~Buffer() { static_cast<void>(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* data = nullptr;
  };
  struct RangeProfile {
    std::vector<double> power;
    std::size_t peak{};
  };

  RangeProfile range_profile(const Complex* map, std::size_t count, std::size_t bins) {
    std::size_t peak = 0;
    for (std::size_t i = 1; i < count; ++i)
      if (std::norm(map[i]) > std::norm(map[peak])) peak = i;
    const auto peak_power = std::norm(map[peak]);
    if (!(peak_power > 0)) throw std::runtime_error("Expected a nonzero target return");
    RangeProfile profile{{}, peak % bins};
    const auto* row = map + peak / bins * bins;
    for (std::size_t i = 0; i < bins; ++i) profile.power.push_back(std::norm(row[i]) / peak_power);
    return profile;
  }

  double to_db(double power) { return 10 * std::log10(std::max(power, 1e-15)); }

  void report_profile(const char* label, const RangeProfile& profile) {
    const auto& power = profile.power;
    auto left = profile.peak, right = profile.peak;
    while (left > 0 && power[left - 1] >= .5) --left;
    while (right + 1 < power.size() && power[right + 1] >= .5) ++right;
    const auto width = right - left + 1;
    while (left > 0 && power[left - 1] < power[left]) --left;
    while (right + 1 < power.size() && power[right + 1] < power[right]) ++right;
    double sidelobe = 0;
    for (std::size_t i = 0; i < power.size(); ++i)
      if (i < left || i > right) sidelobe = std::max(sidelobe, power[i]);
    std::printf("%s: peak sidelobe %.2f dB, half-power width %zu bins\n",
                label,
                to_db(sidelobe),
                width);
  }

  int run_example(bool lfm, bool weighted) {
    using namespace example;
    using namespace curf::coordinates;
    using namespace curf::signal;

    constexpr double sample_rate = 10e6;
    constexpr double carrier = 9.5e9;
    constexpr double prf = 5000;
    constexpr double target_range = 3000;
    constexpr double target_speed = 12;
    constexpr std::array<float, 13> barker{1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1};
    sim::SimulatorConfig config;
    config.epoch = curf::Epoch{kEpoch};
    config.timing = {.prf_hz = prf,
                     .pulses = 64,
                     .samples = 400,
                     .sample_rate_hz = sample_rate,
                     .sample_delay_s = 10e-6};
    constexpr std::int64_t chirp_samples = 64;
    constexpr double chirp_bandwidth = 4.6e6;
    config.waveform.family = lfm ? sim::WaveformFamily::lfm : sim::WaveformFamily::barker13;
    if (lfm) {
      config.waveform.duration_s = chirp_samples / sample_rate;
      config.waveform.bandwidth_hz = chirp_bandwidth;
    }
    config.waveform.chip_duration_s = 1 / sample_rate;
    config.waveform.carrier_hz = carrier;
    config.waveform.peak_power_w = 10000;

    const std::array motions{
        sim::MotionModel{.kind = sim::MotionKind::linear},
        sim::MotionModel{.kind = sim::MotionKind::linear,
                         .position_m = {target_range, 0, 0},
                         .velocity_m_s = {target_speed, 0, 0}},
    };
    const sim::Platform radar{.motion = 0};
    const sim::PlainTarget target{.id = 1, .rcs_sqm = 10, .body = 1};
    config.platforms = {&radar, 1};
    config.motions = motions;
    config.targets = sim::TargetUpdate{.plain = {&target, 1}};

    curf::Simulator simulator;
    sim::DwellOutput dwell;
    if (!check(simulator.setup(config), simulator, "setup") ||
        !check(simulator.execute(), simulator, "execute") ||
        !check(simulator.device_output(dwell), simulator, "device_output"))
      return 1;

    // Borrow the device samples until processing completes, before the next dwell can reuse them.
    const auto count = static_cast<std::size_t>(dwell.channels * dwell.pulses * dwell.samples);
    const auto reference_samples = lfm ? chirp_samples : static_cast<std::int64_t>(barker.size());
    Buffer<Complex> reference(reference_samples), compressed(count), spectrum(count);
    Buffer<std::uint32_t> status(1);
    Buffer<double> range(dwell.samples), frequency(dwell.pulses), velocity(dwell.pulses);
    if (lfm) {
      const auto chirp = lfm_replica(config.waveform, sample_rate);
      std::transform(chirp.begin(), chirp.end(), reference.data, [](std::complex<double> sample) {
        return static_cast<Complex>(sample);
      });
    } else {
      for (std::size_t i = 0; i < barker.size(); ++i) reference.data[i] = {barker[i], 0};
    }

    std::int64_t shape[]{dwell.channels, dwell.pulses, dwell.samples};
    std::int64_t ref_shape[]{reference_samples};
    std::int64_t range_shape[]{dwell.samples}, doppler_shape[]{dwell.pulses};
    const DLDevice device{kDLCUDA, 0}, managed{kDLCUDAManaged, 0};
    const DLDataType iq{kDLComplex, 64, 1}, axis{kDLFloat, 64, 1};
    const DLTensor input{dwell.data, device, 3, iq, shape, nullptr, 0};
    const DLTensor ref{reference.data, managed, 1, iq, ref_shape, nullptr, 0};
    DLTensor profiles{compressed.data, managed, 3, iq, shape, nullptr, 0};
    DLTensor map{spectrum.data, managed, 3, iq, shape, nullptr, 0};
    DLTensor flags{status.data, managed, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    DLTensor ranges{range.data, managed, 1, axis, range_shape, nullptr, 0};
    DLTensor frequencies{frequency.data, managed, 1, axis, doppler_shape, nullptr, 0};
    DLTensor velocities{velocity.data, managed, 1, axis, doppler_shape, nullptr, 0};

    pulse_compress<float>(input, ref, profiles, flags);
    const auto doppler = [&] {
      doppler_fft<float>(profiles,
                         map,
                         1,
                         0,
                         FftNormalization::backward,
                         SpectrumOrdering::centered);
      check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
      if (*status.data != static_cast<std::uint32_t>(ReferenceStatus::success))
        throw std::runtime_error("Pulse compression reported an invalid reference");
    };
    doppler();
    if (weighted) {
      const auto unweighted = range_profile(spectrum.data, count, dwell.samples);
      constexpr double phase_code_bandwidth = 8.4e6;
      const double half_band = (lfm ? chirp_bandwidth : phase_code_bandwidth) / 2;
      const WindowSpec window(WindowType::hamming,
                              30,
                              std::nullopt,
                              4,
                              .5,
                              WindowNormalization::none);
      const auto taps = 2 * reference_samples;
      const PulseWeighting weighting(taps, window, sample_rate, -half_band, half_band);
      pulse_compress<float>(input, ref, weighting, profiles, flags);
      doppler();
      const auto tapered = range_profile(spectrum.data, count, dwell.samples);
      std::printf("%s, raw Hamming, %lld taps (2 × reference length)\n",
                  lfm ? "Broadband LFM" : "Barker-13",
                  static_cast<long long>(taps));
      report_profile("Unweighted", unweighted);
      report_profile("Weighted", tapered);
      std::puts("Range bin  Unweighted (dB)  Weighted (dB)");
      const auto first = tapered.peak > 8 ? tapered.peak - 8 : 0;
      const auto end = std::min(tapered.power.size(), tapered.peak + 9);
      for (auto i = first; i < end; ++i)
        std::printf("%9zu  %15.2f  %13.2f\n",
                    i,
                    to_db(unweighted.power[i]),
                    to_db(tapered.power[i]));
    }
    generate_pulsed_range_axis<double>(ranges,
                                       sample_rate,
                                       config.timing.sample_delay_s,
                                       kSpeedOfLight);
    generate_doppler_frequency_axis<double>(frequencies, 1 / prf);
    generate_velocity_axis<double>(velocities, carrier, 1 / prf);
    check_cuda(cudaStreamSynchronize(cudaStreamPerThread));
    if (*status.data != static_cast<std::uint32_t>(ReferenceStatus::success))
      throw std::runtime_error("Pulse compression reported an invalid reference");

    std::size_t peak = 0;
    for (std::size_t i = 1; i < count; ++i)
      if (std::norm(spectrum.data[i]) > std::norm(spectrum.data[peak])) peak = i;
    const auto range_bin = peak % dwell.samples;
    const auto doppler_bin = (peak / dwell.samples) % dwell.pulses;
    const double measured_range = range.data[range_bin],
                 measured_speed = velocity.data[doppler_bin];
    std::printf("Range %.2f m, Doppler %.2f Hz, radial velocity %+.2f m/s\n",
                measured_range,
                frequency.data[doppler_bin],
                measured_speed);
    const double range_bin_m = kSpeedOfLight / (2 * sample_rate);
    const double velocity_bin_m_s = kSpeedOfLight * prf / (2 * carrier * dwell.pulses);
    if (std::abs(measured_range - target_range) > range_bin_m ||
        std::abs(measured_speed - target_speed) > velocity_bin_m_s)
      throw std::runtime_error("Peak differs from the configured target by more than one bin");
    return 0;
  }
}  // namespace

int main(int argc, char** argv) try {
  if (argc == 1) return run_example(false, false);
  if (argc == 2) {
    const std::string_view mode(argv[1]);
    if (mode == "--weighted-lfm") return run_example(true, true);
    if (mode == "--weighted-phase-code") return run_example(false, true);
  }
  throw std::invalid_argument("Expected --weighted-lfm or --weighted-phase-code");
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <curf/constants.hpp>
#include <curf/coordinates/fmcw_axes.hpp>  // generate_velocity_axis
#include <curf/coordinates/pulsed_axes.hpp>
#include <curf/signal/pulse_compression.hpp>
#include <curf/signal/spectral.hpp>
#include <numbers>

#include "gpu.hpp"

int main() {
  using namespace example;
  using namespace curf::coordinates;
  using namespace curf::signal;

  try {
    constexpr std::int64_t pulses = 16, samples = 64;
    constexpr std::int64_t lag = 12, doppler_bin = -3;
    constexpr double sample_rate = 12e6, pri = 1e-3, carrier = 10e9;
    constexpr double speed = curf::constants::speed_of_light_m_per_s;
    // Dense [channel, pulse, fast-time sample] layout with contiguous fast time.
    constexpr std::array<std::int64_t, 3> shape{1, pulses, samples};
    constexpr std::array<Complex, 13> barker{1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, -1, 1};

    static_assert(lag >= 0 && lag <= samples - static_cast<std::int64_t>(barker.size()),
                  "The delayed code must fit within the sample window");
    static_assert(doppler_bin >= -pulses / 2 && doppler_bin < pulses / 2,
                  "Doppler bin must fit the centered spectrum");

    Stream stream;
    Buffer<Complex> iq(pulses * samples), reference(barker.size());
    Buffer<Complex> profiles(pulses * samples), map(pulses * samples);
    Buffer<std::uint32_t> reference_status(1);
    Buffer<double> range(samples), frequency(pulses), velocity(pulses);
    // Delay a copy of the transmit code by lag samples in each pulse.
    // Phase advances across pulses at one signed Doppler bin.
    std::copy(barker.begin(), barker.end(), reference.data);
    std::fill_n(iq.data, pulses * samples, Complex{});
    for (std::int64_t pulse = 0; pulse < pulses; ++pulse) {
      const Complex phase =
          std::polar(1.0f, static_cast<float>(2 * std::numbers::pi * doppler_bin * pulse / pulses));
      for (std::size_t chip = 0; chip < barker.size(); ++chip)
        iq.data[pulse * samples + lag + chip] = phase * barker[chip];
    }

    // The descriptors carry shape, dtype, and device. The buffers own the samples.
    const curf::TensorDescriptor input = iq.describe(shape);
    const curf::TensorDescriptor code =
        reference.describe(std::array<std::int64_t, 1>{barker.size()});
    const curf::TensorDescriptor compressed = profiles.describe(shape);
    const curf::TensorDescriptor spectrum = map.describe(shape);
    const curf::TensorDescriptor status = reference_status.describe(std::array<std::int64_t, 0>{});
    const curf::TensorDescriptor ranges = range.describe(std::array{samples});
    const curf::TensorDescriptor frequencies = frequency.describe(std::array{pulses});
    const curf::TensorDescriptor velocities = velocity.describe(std::array{pulses});

    // Queue every operation on one stream. The guard waits before storage is released.
    Completion completion(stream.handle);
    // Correlate in fast time, then transform across pulses at each range bin.
    pulse_compress<float>(input.dl_tensor(),
                          code.dl_tensor(),
                          compressed.dl_tensor(),
                          status.dl_tensor(),
                          stream.handle);
    doppler_fft<float>(compressed.dl_tensor(), spectrum.dl_tensor(), stream.handle);
    generate_pulsed_range_axis<double>(ranges.dl_tensor(), sample_rate, 0.0, speed, stream.handle);
    generate_doppler_frequency_axis<double>(frequencies.dl_tensor(), pri, stream.handle);
    generate_velocity_axis<double>(velocities.dl_tensor(), carrier, pri, stream.handle);
    completion.wait();  // GPU outputs are now safe to read on the host.

    // A successful API call can still report an invalid reference in this device scalar.
    if (*reference_status.data != static_cast<std::uint32_t>(ReferenceStatus::success))
      throw std::runtime_error("Invalid pulse-compression reference");

    const std::int64_t peak = peak_bin(map.data, pulses * samples);
    const std::int64_t range_index = peak % samples;
    const std::int64_t doppler_index = peak / samples;
    // Compare the peak with the injected delay and phase. The centered Doppler axis
    // puts DC at pulses / 2. Positive velocity means the target is receding.
    const double expected_range = speed * lag / (2 * sample_rate);
    const double expected_doppler = doppler_bin / (pulses * pri);
    const double expected_velocity = -speed * expected_doppler / (2 * carrier);
    if (range_index != lag || doppler_index != pulses / 2 + doppler_bin ||
        std::abs(range.data[range_index] - expected_range) > 1e-8 ||
        std::abs(frequency.data[doppler_index] - expected_doppler) > 1e-8 ||
        std::abs(velocity.data[doppler_index] - expected_velocity) > 1e-8)
      throw std::runtime_error("Range-Doppler peak disagrees with the generated return");

    std::printf("Range %.2f m, Doppler %.2f Hz, radial velocity %+.2f m/s\n",
                range.data[range_index],
                frequency.data[doppler_index],
                velocity.data[doppler_index]);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

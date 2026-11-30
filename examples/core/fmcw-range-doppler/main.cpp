// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <curf/constants.hpp>
#include <curf/coordinates/fmcw_axes.hpp>
#include <curf/coordinates/pulsed_axes.hpp>
#include <curf/signal/spectral.hpp>
#include <numbers>

#include "gpu.hpp"

int main() {
  using namespace example;
  using namespace curf::coordinates;
  using namespace curf::signal;

  try {
    constexpr std::int64_t ramps = 16, samples = 64;
    constexpr std::int64_t beat_bin = -8, doppler_bin = -3;
    static_assert(beat_bin >= -samples / 2 && beat_bin <= 0,
                  "Beat bin must be between the negative Nyquist bin and zero");
    static_assert(doppler_bin >= -ramps / 2 && doppler_bin < ramps / 2,
                  "Doppler bin must fit the centered spectrum");

    constexpr double sample_rate = 8e6, slope = 20e12, ramp_interval = 50e-6, carrier = 77e9;
    constexpr double speed = curf::constants::speed_of_light_m_per_s;
    // Dense [channel, ramp, fast-time sample] layout with contiguous fast time.
    constexpr std::array<std::int64_t, 3> shape{1, ramps, samples};

    Stream stream;
    Buffer<Complex> iq(ramps * samples), range_fft_output(ramps * samples), map(ramps * samples);
    Buffer<double> range(samples), frequency(ramps), velocity(ramps);

    // The full complex range axis maps negative beat to positive range on an up ramp.
    // Negative slow-time frequency labels a receding target.
    for (std::int64_t ramp = 0; ramp < ramps; ++ramp) {
      for (std::int64_t sample = 0; sample < samples; ++sample) {
        const double cycles = static_cast<double>(beat_bin * sample) / samples +
                              static_cast<double>(doppler_bin * ramp) / ramps;
        iq.data[ramp * samples + sample] =
            std::polar(1.0f, static_cast<float>(2 * std::numbers::pi * cycles));
      }
    }

    // The descriptors carry shape, dtype, and device. The buffers own the samples.
    const curf::TensorDescriptor input = iq.describe(shape);
    const curf::TensorDescriptor range_spectrum = range_fft_output.describe(shape);
    const curf::TensorDescriptor spectrum = map.describe(shape);
    const curf::TensorDescriptor ranges = range.describe(std::array{samples});
    const curf::TensorDescriptor frequencies = frequency.describe(std::array{ramps});
    const curf::TensorDescriptor velocities = velocity.describe(std::array{ramps});

    // Queue every operation on one stream. The guard waits before storage is released.
    Completion completion(stream.handle);
    // The range FFT uses natural order. The Doppler FFT centers DC across ramps.
    range_fft<float>(input.dl_tensor(), range_spectrum.dl_tensor(), stream.handle);
    doppler_fft<float>(range_spectrum.dl_tensor(), spectrum.dl_tensor(), stream.handle);
    generate_fmcw_range_axis<double>(ranges.dl_tensor(),
                                     samples,
                                     sample_rate,
                                     slope,
                                     FmcwRangeSpectrum::complex_full,
                                     speed,
                                     stream.handle);
    generate_doppler_frequency_axis<double>(frequencies.dl_tensor(), ramp_interval, stream.handle);
    generate_velocity_axis<double>(velocities.dl_tensor(), carrier, ramp_interval, stream.handle);
    completion.wait();  // GPU outputs are now safe to read on the host.

    const std::int64_t peak = peak_bin(map.data, ramps * samples);
    const std::int64_t range_index = peak % samples;
    const std::int64_t doppler_index = peak / samples;
    // Compare the peak with the injected tones. Negative beat bins wrap to the
    // end of the range FFT, and the modulo also keeps the zero beat at index zero.
    const double expected_range = -speed * beat_bin * sample_rate / (2 * slope * samples);
    const double expected_doppler = doppler_bin / (ramps * ramp_interval);
    const double expected_velocity = -speed * expected_doppler / (2 * carrier);
    if (range_index != (samples + beat_bin) % samples || doppler_index != ramps / 2 + doppler_bin ||
        std::abs(range.data[range_index] - expected_range) > 1e-8 ||
        std::abs(frequency.data[doppler_index] - expected_doppler) > 1e-8 ||
        std::abs(velocity.data[doppler_index] - expected_velocity) > 1e-8)
      throw std::runtime_error("Range-Doppler peak disagrees with the generated tone");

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

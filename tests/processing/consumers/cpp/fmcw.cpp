// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <curf/coordinates/fmcw_axes.hpp>
#include <curf/signal/conditioning.hpp>
#include <curf/signal/notch.hpp>
#include <curf/signal/reference_chirp.hpp>
#include <curf/signal/spectral.hpp>
#include <curf/tensor.hpp>
#include <numbers>
#include <span>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace {
  namespace sig = curf::signal;
  static_assert(requires(const DLTensor& input,
                         const DLTensor& taps,
                         const DLTensor& output,
                         cudaStream_t stream,
                         const sig::WindowSpec& window) {
    sig::range_fft<float>(input, output);
    sig::range_fft<float>(input, output, 0);
    sig::range_fft<float>(input, output, {});
    sig::range_fft<float>(input, output, stream);
    sig::range_fft<float>(input, output, window, stream);
    sig::range_fft<float>(input, taps, output, 8, sig::FftNormalization::ortho, stream);
    sig::doppler_fft<float>(input, output, {});
    sig::doppler_fft<float>(input, output, 0);
    sig::doppler_fft<float>(input, output, window, stream);
    sig::doppler_fft<float>(input,
                            output,
                            0,
                            4,
                            sig::FftNormalization::backward,
                            sig::SpectrumOrdering::centered,
                            stream);
    sig::windowed_spectrum<float>(input, output, -1, {});
    sig::windowed_spectrum<float>(input, output, -1, 0);
    sig::windowed_spectrum<float>(input, output, -1, window, stream);
    sig::windowed_spectrum<float>(input,
                                  taps,
                                  output,
                                  -1,
                                  8,
                                  sig::FftNormalization::forward,
                                  sig::SpectrumOrdering::uncentered,
                                  stream);
  });

  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
  template <typename T>
  struct Array {
    T* data = nullptr;
    explicit Array(std::size_t count) {
      check(cudaMallocManaged(reinterpret_cast<void**>(&data), count * sizeof(T)));
      for (std::size_t j = 0; j < count; ++j) data[j] = T{};
    }
    ~Array() {
      if (data) {
        static_cast<void>(cudaDeviceSynchronize());
        static_cast<void>(cudaFree(data));
      }
    }
  };

  template <typename T>
  void run() {
    using namespace curf::signal;
    using Value = std::complex<T>;
    Array<Value> input(32), profiles(32), conditioned(32), spectrum(32), filtered(32), reference(8),
        gains(8);
    Array<T> power_values(32), scalar_value(1), ranges(8), velocities(4);
    Array<std::uint32_t> flags(1);
    cudaStream_t stream{};
    check(cudaStreamCreate(&stream));
    const DLDevice device{kDLCUDAManaged, 0};
    const std::array<std::int64_t, 2> shape{4, 8};
    const auto in = curf::make_tensor_descriptor(input.data, shape, device);
    const auto range = curf::make_tensor_descriptor(profiles.data, shape, device);
    const auto clutter = curf::make_tensor_descriptor(conditioned.data, shape, device);
    const auto doppler = curf::make_tensor_descriptor(spectrum.data, shape, device);
    const auto notch = curf::make_tensor_descriptor(filtered.data, shape, device);
    const auto ref =
        curf::make_tensor_descriptor(reference.data, std::array<std::int64_t, 1>{8}, device);
    const auto gain =
        curf::make_tensor_descriptor(gains.data, std::array<std::int64_t, 1>{8}, device);
    const auto r =
        curf::make_tensor_descriptor(ranges.data, std::array<std::int64_t, 1>{8}, device);
    const auto v =
        curf::make_tensor_descriptor(velocities.data, std::array<std::int64_t, 1>{4}, device);
    const auto status =
        curf::make_tensor_descriptor(flags.data, std::array<std::int64_t, 0>{}, device);
    const auto p = curf::make_tensor_descriptor(power_values.data, shape, device);
    const auto sum =
        curf::make_tensor_descriptor(scalar_value.data, std::array<std::int64_t, 0>{}, device);
    for (int j = 0; j < 8; ++j) gains.data[j] = {.5, .25};
    generate_reference_chirp<T>(ref.dl_tensor(), 1e9, 1e6, stream);
    check(cudaStreamSynchronize(stream));
    // A stationary return plus a bin-aligned moving component survives mean removal.
    // Multiplication by the independently generated reference cancels at dechirp.
    constexpr int range_bin = 2, slow_bin = 1;
    const Value correction{T{.5}, T{.25}};
    for (int chirp = 0; chirp < 4; ++chirp)
      for (int sample = 0; sample < 8; ++sample) {
        const long double angle = 2 * std::numbers::pi_v<long double> *
                                  (range_bin * sample / 8.L + slow_bin * chirp / 4.L);
        const Value moving{static_cast<T>(std::cos(angle)), static_cast<T>(std::sin(angle))};
        input.data[chirp * 8 + sample] = (Value{2, 0} + moving) * reference.data[sample];
      }
    dechirp<T>(in.dl_tensor(), ref.dl_tensor(), in.dl_tensor(), -1, stream);
    apply_channel_gains<T>(in.dl_tensor(), gain.dl_tensor(), in.dl_tensor(), -1, stream);
    conjugate<T>(in.dl_tensor(), in.dl_tensor(), stream);
    range_fft<T>(in.dl_tensor(), range.dl_tensor(), stream);
    suppress_clutter<T>(range.dl_tensor(),
                        clutter.dl_tensor(),
                        0,
                        ClutterMethod::mean_subtraction,
                        stream);
    doppler_fft<T>(clutter.dl_tensor(), doppler.dl_tensor(), stream);
    curf::coordinates::generate_fmcw_range_axis<T>(
        r.dl_tensor(),
        8,
        1e6,
        1e9,
        curf::coordinates::FmcwRangeSpectrum::complex_full,
        stream);
    curf::coordinates::generate_velocity_axis<T>(v.dl_tensor(), 10e9, .001, stream);
    velocity_notch<T>(doppler.dl_tensor(),
                      v.dl_tensor(),
                      notch.dl_tensor(),
                      status.dl_tensor(),
                      stream);
    power<T>(notch.dl_tensor(), p.dl_tensor(), stream);
    const std::array<std::int32_t, 2> axes{0, 1};
    power<T>(notch.dl_tensor(), sum.dl_tensor(), std::span(axes), stream);
    check(cudaStreamSynchronize(stream));
    // Conjugation maps +1 slow-time/+2 fast-time tones to -1/-2. Centered
    // Doppler therefore peaks at row 1, with natural-order range bin 6.
    const int peak = 1 * 8 + 6;
    const Value expected = T{32} * std::conj(correction);
    const T expected_power = T{320};
    const T tolerance = std::is_same_v<T, float> ? T{3e-5} : T{2e-13};
    if (flags.data[0] != 0 ||
        std::abs(filtered.data[peak] - expected) > tolerance * std::abs(expected) ||
        std::abs(power_values.data[peak] - expected_power) > tolerance * expected_power ||
        std::abs(scalar_value.data[0] - expected_power) > tolerance * expected_power)
      throw std::runtime_error("Installed moving-tone phase/bin/power composition failed");
    for (int j = 0; j < 32; ++j)
      if (j != peak && std::abs(filtered.data[j]) > tolerance * std::abs(expected))
        throw std::runtime_error("Installed FMCW composition leaked into an unexpected bin");
    const auto required = range_fft_requirements<T>(in.dl_tensor());
    if (required.shape != std::vector<std::int64_t>{4, 8})
      throw std::runtime_error("Installed FMCW requirements failed");
    check(cudaStreamDestroy(stream));
  }
}  // namespace
int main() {
  try {
    run<float>();
    run<double>();
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

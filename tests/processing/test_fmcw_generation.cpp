// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstring>
#include <limits>
#include <vector>

#include "curf/coordinates/fmcw_axes.hpp"
#include "curf/signal/conditioning.hpp"
#include "curf/signal/reference_chirp.hpp"
#include "curf/signal/spectral.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  static_assert(requires(const curf::TensorOutput& output, cudaStream_t stream) {
    curf::signal::generate_reference_chirp<float>(output, 1e9, 1e6, 0);
    curf::signal::generate_reference_chirp<float>(output, 1e9, 1e6, {});
    curf::signal::generate_reference_chirp<float>(output, 1e9, 1e6, curf::signal::host_execution{});
    curf::coordinates::generate_fmcw_range_axis<float>(
        output,
        8,
        1e6,
        1e9,
        curf::coordinates::FmcwRangeSpectrum::complex_full,
        0);
    curf::coordinates::generate_fmcw_range_axis<float>(
        output,
        8,
        1e6,
        1e9,
        curf::coordinates::FmcwRangeSpectrum::complex_full,
        {});
    curf::coordinates::generate_fmcw_range_axis<float>(
        output,
        8,
        1e6,
        1e9,
        curf::coordinates::FmcwRangeSpectrum::complex_full,
        3e8,
        stream);
    curf::coordinates::generate_velocity_axis<float>(output, 10e9, .001, 0);
    curf::coordinates::generate_velocity_axis<float>(output,
                                                     10e9,
                                                     .001,
                                                     curf::signal::SpectrumOrdering::centered,
                                                     {});
    curf::coordinates::generate_velocity_axis<float>(output,
                                                     10e9,
                                                     .001,
                                                     curf::signal::SpectrumOrdering::centered,
                                                     3e8,
                                                     stream);
  });

  using namespace curf_test;  // NOLINT(build/namespaces)

  template <typename T>
  void generators() {
    Stream stream;
    const L budget = std::is_same_v<T, float> ? 2e-6L : 2e-14L;
    for (std::int64_t length : {1, 7, 8}) {
      Buffer<std::complex<T>> reference(2 * length + 2);
      std::vector<std::complex<T>> host(2 * length + 2, {99, 0});
      const std::array<std::int64_t, 1> shape{length}, stride{2};
      const auto device = curf::make_tensor_descriptor(reference.data,
                                                       shape,
                                                       stride,
                                                       DLDevice{kDLCUDAManaged, 0},
                                                       sizeof(std::complex<T>));
      const auto cpu = curf::make_tensor_descriptor(host.data(),
                                                    shape,
                                                    stride,
                                                    DLDevice{kDLCPU, 0},
                                                    sizeof(std::complex<T>));
      for (int sign : {-1, 1}) {
        for (std::int64_t j = 0; j < 2 * length + 2; ++j) reference[j] = {99, 0};
        const double slope = sign * 2.5e9, rate = 2e6;
        curf::signal::generate_reference_chirp<T>(cpu.dl_tensor(),
                                                  slope,
                                                  rate,
                                                  curf::signal::host_execution{});
        curf::signal::generate_reference_chirp<T>(device.dl_tensor(), slope, rate, stream.value);
        for (std::int64_t j = 0; j < length; ++j) {
          const L t = static_cast<L>(j) / rate;
          const Z expected = std::polar(1.L, pi * slope * t * t);
          require(std::abs(wide(reference[1 + 2 * j]) - expected) < budget &&
                      reference[1 + 2 * j] == host[1 + 2 * j],
                  "Reference phase/host-device mismatch");
          require(reference[2 * j] == std::complex<T>{99, 0}, "Reference stride guard changed");
        }
      }
      const auto needed = curf::signal::generate_reference_chirp_requirements<T>(length, 1e9, 1e6);
      require(needed.shape[0] == length && needed.storage_bytes == length * sizeof(std::complex<T>),
              "Reference requirements mismatch");
      for (auto spectrum : {curf::coordinates::FmcwRangeSpectrum::complex_full,
                            curf::coordinates::FmcwRangeSpectrum::real_half}) {
        const std::int64_t bins =
            spectrum == curf::coordinates::FmcwRangeSpectrum::real_half ? length / 2 + 1 : length;
        const auto range_needed =
            curf::coordinates::generate_fmcw_range_axis_requirements<T>(length,
                                                                        1e6,
                                                                        1e9,
                                                                        spectrum,
                                                                        3e8);
        require(range_needed.shape[0] == bins && range_needed.storage_bytes == bins * sizeof(T),
                "Range axis requirements mismatch");
        Buffer<T> ranges(2 * bins + 2);
        const auto out = curf::make_tensor_descriptor(ranges.data,
                                                      std::array<std::int64_t, 1>{bins},
                                                      stride,
                                                      DLDevice{kDLCUDAManaged, 0},
                                                      sizeof(T));
        for (int sign : {-1, 1}) {
          curf::coordinates::generate_fmcw_range_axis<T>(out.dl_tensor(),
                                                         length,
                                                         1e6,
                                                         sign * 1e9,
                                                         spectrum,
                                                         3e8,
                                                         stream.value);
          for (std::int64_t j = 0; j < bins; ++j) {
            const bool real = spectrum == curf::coordinates::FmcwRangeSpectrum::real_half;
            // Independently split the natural DFT labels at the negative Nyquist boundary.
            const L frequency = real || j <= (length - 1) / 2
                                    ? static_cast<L>(j) * 1e6L / length
                                    : -static_cast<L>(length - j) * 1e6L / length;
            const L expected = (real ? 1 : -sign) * 3e8L * frequency / 2e9L;
            require(std::abs(static_cast<L>(ranges[1 + 2 * j]) - expected) <
                        budget * (1 + std::abs(expected)),
                    "Range sign/Nyquist/half-spectrum mismatch");
          }
        }
      }
      const auto velocity_needed =
          curf::coordinates::generate_velocity_axis_requirements<T>(length, 10e9, .001);
      require(
          velocity_needed.shape[0] == length && velocity_needed.storage_bytes == length * sizeof(T),
          "Velocity axis requirements mismatch");
      Buffer<T> velocities(length);
      const auto out = vector_view(velocities, length);
      for (auto ordering :
           {curf::signal::SpectrumOrdering::uncentered, curf::signal::SpectrumOrdering::centered}) {
        curf::coordinates::generate_velocity_axis<T>(out.dl_tensor(),
                                                     10e9,
                                                     .001,
                                                     ordering,
                                                     3e8,
                                                     stream.value);
        for (std::int64_t j = 0; j < length; ++j) {
          L cycles;
          if (ordering == curf::signal::SpectrumOrdering::centered)
            cycles = static_cast<L>(j - length / 2) / length;
          else
            cycles = j <= (length - 1) / 2 ? static_cast<L>(j) / length
                                           : -static_cast<L>(length - j) / length;
          const L expected = -cycles * 3e8L / (2 * 10e9L * .001L);
          require(std::abs(static_cast<L>(velocities[j]) - expected) <
                      budget * (1 + std::abs(expected)),
                  "Velocity sign/order mismatch");
        }
      }
    }
  }

  /// @brief Isolated real-IF targets with independent motion/spatial phase and both slope signs.
  template <typename T>
  void real_if_physics() {
    using namespace curf::signal;
    constexpr int channels = 2, pulses = 16, samples = 32, bins = samples / 2 + 1, beat = 3;
    constexpr L rate = 1e6L, slope = 1e9L, interval = .001L, carrier = 10e9L;
    const L delay = beat * rate / (samples * slope), range = speed * delay / 2;
    Stream stream;
    Buffer<T> input(channels * pulses * samples), ranges(bins), velocities(pulses);
    Buffer<std::complex<T>> profiles(channels * pulses * bins), image(channels * pulses * bins);
    const auto in =
        curf::make_tensor_descriptor(input.data,
                                     std::array<std::int64_t, 3>{channels, pulses, samples},
                                     DLDevice{kDLCUDAManaged, 0});
    const auto profiles_view =
        curf::make_tensor_descriptor(profiles.data,
                                     std::array<std::int64_t, 3>{channels, pulses, bins},
                                     DLDevice{kDLCUDAManaged, 0});
    const auto image_view =
        curf::make_tensor_descriptor(image.data,
                                     std::array<std::int64_t, 3>{channels, pulses, bins},
                                     DLDevice{kDLCUDAManaged, 0});
    const auto range_axis = vector_view(ranges, bins),
               velocity_axis = vector_view(velocities, pulses);
    for (int slope_sign : {-1, 1}) {
      for (int doppler_bin : {-2, 2}) {
        const L velocity = -speed * doppler_bin / (2 * carrier * pulses * interval);
        for (int channel = 0; channel < channels; ++channel)
          for (int pulse = 0; pulse < pulses; ++pulse)
            for (int sample = 0; sample < samples; ++sample) {
              const L propagation = -2 * pi * slope_sign * slope * delay * sample / rate;
              const L motion = -4 * pi * carrier * velocity * pulse * interval / speed;
              const L spatial = channel * .31L;
              input[(channel * pulses + pulse) * samples + sample] =
                  static_cast<T>(std::cos(propagation + motion + spatial));
            }
        range_fft<T>(in.dl_tensor(), profiles_view.dl_tensor(), stream.value);
        if (slope_sign > 0)
          conjugate<T>(profiles_view.dl_tensor(), profiles_view.dl_tensor(), stream.value);
        doppler_fft<T>(profiles_view.dl_tensor(), image_view.dl_tensor(), stream.value);
        curf::coordinates::generate_fmcw_range_axis<T>(
            range_axis.dl_tensor(),
            samples,
            static_cast<double>(rate),
            static_cast<double>(slope_sign * slope),
            curf::coordinates::FmcwRangeSpectrum::real_half,
            stream.value);
        curf::coordinates::generate_velocity_axis<T>(velocity_axis.dl_tensor(),
                                                     static_cast<double>(carrier),
                                                     static_cast<double>(interval),
                                                     stream.value);
        check(cudaStreamSynchronize(stream.value));
        const L budget = std::is_same_v<T, float> ? 2e-5L : 2e-13L;
        const int cell = pulses / 2 + doppler_bin;
        require(std::abs(static_cast<L>(ranges[beat]) - range) < budget * range &&
                    std::abs(static_cast<L>(velocities[cell]) - velocity) <
                        budget * (1 + std::abs(velocity)),
                "Physical target range/velocity labels mismatch");
        for (int channel = 0; channel < channels; ++channel) {
          const Z expected = std::polar(static_cast<L>(samples * pulses) / 2, channel * .31L);
          const Z actual = wide(image[(channel * pulses + cell) * bins + beat]);
          require(std::abs(actual - expected) < budget * std::abs(expected),
                  "Real-IF slope recipe lost amplitude, motion or spatial phase");
        }
      }
    }
  }

  void publication_and_capture() {
    Stream stream;
    Buffer<float> axis(8);
    Buffer<std::complex<float>> chirp(8);
    const auto out = vector_view(axis, 8), reference = vector_view(chirp, 8);
    for (int j = 0; j < 8; ++j) axis[j] = 99;
    require(curf_generate_fmcw_range_axis(&out.dl_tensor(),
                                          8,
                                          std::numeric_limits<double>::max(),
                                          std::numeric_limits<double>::denorm_min(),
                                          CURF_FMCW_COMPLEX_FULL,
                                          std::numeric_limits<double>::max(),
                                          stream.value,
                                          nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Unrepresentable axis values were admitted");
    for (int j = 0; j < 8; ++j)
      require(axis[j] == 99, "Failed generation published partial values");
    cudaGraph_t graph{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    const auto reference_status =
        curf_generate_reference_chirp(&reference.dl_tensor(), 1e9, 1e6, stream.value, nullptr);
    const auto range_status = curf_generate_fmcw_range_axis(&out.dl_tensor(),
                                                            8,
                                                            1e6,
                                                            1e9,
                                                            CURF_FMCW_COMPLEX_FULL,
                                                            3e8,
                                                            stream.value,
                                                            nullptr);
    const auto velocity_status = curf_generate_velocity_axis(&out.dl_tensor(),
                                                             10e9,
                                                             .001,
                                                             CURF_SPECTRUM_CENTERED,
                                                             3e8,
                                                             stream.value,
                                                             nullptr);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphDestroy(graph));
    require(reference_status == CURF_ERROR_NOT_SUPPORTED &&
                range_status == CURF_ERROR_NOT_SUPPORTED &&
                velocity_status == CURF_ERROR_NOT_SUPPORTED,
            "Host-staged generation was admitted during capture");
  }

  void invalid_controls() {
    curf_tensor_requirements output{};
    std::int64_t shape = 99;
    require(curf_generate_reference_chirp_requirements(8,
                                                       0,
                                                       1e6,
                                                       CURF_PRECISION_FLOAT32,
                                                       &output,
                                                       &shape,
                                                       1,
                                                       nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                shape == 99,
            "Zero slope sizing succeeded or changed shape");
    require(curf_generate_fmcw_range_axis_requirements(8,
                                                       1e6,
                                                       1e9,
                                                       CURF_FMCW_COMPLEX_FULL,
                                                       -1,
                                                       CURF_PRECISION_FLOAT32,
                                                       &output,
                                                       &shape,
                                                       1,
                                                       nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Negative propagation speed was admitted");
    require(curf_generate_velocity_axis_requirements(8,
                                                     10e9,
                                                     0,
                                                     CURF_SPECTRUM_CENTERED,
                                                     3e8,
                                                     CURF_PRECISION_FLOAT64,
                                                     &output,
                                                     &shape,
                                                     1,
                                                     nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Zero slow-time interval was admitted");
  }
}  // namespace

int main() {
  try {
    invalid_controls();
    publication_and_capture();
    generators<float>();
    generators<double>();
    real_if_physics<float>();
    real_if_physics<double>();
    std::puts(
        "Reference chirp, physical axes and independent real-IF motion/spatial checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

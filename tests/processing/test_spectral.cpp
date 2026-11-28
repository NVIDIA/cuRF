// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <complex>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

#include "curf/signal/conditioning.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/spectral.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;  // NOLINT(build/namespaces)

  std::size_t elements(const std::vector<std::int64_t>& shape) {
    std::size_t result = 1;
    for (const auto n : shape) result *= n;
    return result;
  }

  std::vector<std::int64_t> coordinates(std::size_t index, const std::vector<std::int64_t>& shape) {
    std::vector<std::int64_t> result(shape.size());
    for (std::size_t axis = shape.size(); axis-- > 0;) {
      result[axis] = index % shape[axis];
      index /= shape[axis];
    }
    return result;
  }

  std::size_t offset(const std::vector<std::int64_t>& coordinates,
                     const std::vector<std::int64_t>& strides) {
    std::size_t result = 1;
    for (std::size_t i = 0; i < coordinates.size(); ++i) result += coordinates[i] * strides[i];
    return result;
  }

  template <typename T, bool Real>
  void numerical(int rank,
                 int axis,
                 int padding,
                 int window_kind,
                 curf::signal::FftNormalization normalization,
                 curf::signal::SpectrumOrdering ordering) {
    using Input = std::conditional_t<Real, T, std::complex<T>>;
    using namespace curf::signal;
    Stream stream;
    std::vector<std::int64_t> shape(rank, 1), strides(rank, 1);
    shape[0] = 2;
    shape[rank / 2] = 3;
    shape[rank - 1] = 5;
    std::int64_t step = 1;
    for (int i = 0; i < rank; ++i) {
      strides[i] = step;
      step *= shape[i];
    }
    const auto samples = shape[axis], length = samples + padding;
    Buffer<Input> input(elements(shape) + 3);
    Buffer<T> coefficients(samples);
    for (std::size_t j = 0; j < elements(shape) + 3; ++j) {
      if constexpr (Real)
        input[j] = static_cast<T>(.25 + .125 * (j % 7));
      else
        input[j] = {static_cast<T>(.25 + .125 * (j % 7)), static_cast<T>(-.5 + .0625 * (j % 11))};
    }
    for (int j = 0; j < samples; ++j) coefficients[j] = static_cast<T>(.25 + .125 * j);
    const auto in = curf::make_tensor_descriptor(input.data,
                                                 shape,
                                                 strides,
                                                 DLDevice{kDLCUDAManaged, 0},
                                                 sizeof(Input));
    const auto taps = vector_view(coefficients, samples);
    const WindowSpec window(WindowType::hann, 30, std::nullopt, 4, .5, WindowNormalization::none);
    curf::TensorRequirements requirements;
    if (window_kind == 0)
      requirements =
          windowed_spectrum_requirements<T>(in.dl_tensor(), axis, length, normalization, ordering);
    else if (window_kind == 1)
      requirements = windowed_spectrum_requirements<T>(in.dl_tensor(),
                                                       taps.dl_tensor(),
                                                       axis,
                                                       length,
                                                       normalization,
                                                       ordering);
    else
      requirements = windowed_spectrum_requirements<T>(in.dl_tensor(),
                                                       axis,
                                                       window,
                                                       length,
                                                       normalization,
                                                       ordering);
    const auto bins = Real ? length / 2 + 1 : length;
    auto output_shape = shape;
    output_shape[axis] = bins;
    require(requirements.shape == output_shape &&
                requirements.storage_bytes == elements(output_shape) * sizeof(std::complex<T>),
            "Spectral requirements shape/size mismatch");
    Buffer<std::complex<T>> output(elements(output_shape) + 3);
    output[0] = output[elements(output_shape) + 1] = {99, 0};
    const auto out = curf::make_tensor_descriptor(output.data,
                                                  output_shape,
                                                  DLDevice{kDLCUDAManaged, 0},
                                                  sizeof(std::complex<T>));
    if (window_kind == 0)
      windowed_spectrum<T>(in.dl_tensor(),
                           out.dl_tensor(),
                           axis,
                           length,
                           normalization,
                           ordering,
                           stream.value);
    else if (window_kind == 1)
      windowed_spectrum<T>(in.dl_tensor(),
                           taps.dl_tensor(),
                           out.dl_tensor(),
                           axis,
                           length,
                           normalization,
                           ordering,
                           stream.value);
    else
      windowed_spectrum<T>(in.dl_tensor(),
                           out.dl_tensor(),
                           axis,
                           window,
                           length,
                           normalization,
                           ordering,
                           stream.value);
    check(cudaStreamSynchronize(stream.value));
    for (std::size_t j = 0; j < elements(output_shape); ++j) {
      auto coordinate = coordinates(j, output_shape);
      const auto bin = ordering == SpectrumOrdering::centered
                           ? (coordinate[axis] + (length + 1) / 2) % length
                           : coordinate[axis];
      Z expected{};
      for (int n = 0; n < samples; ++n) {
        coordinate[axis] = n;
        const Input value = input[offset(coordinate, strides)];
        Z sample;
        if constexpr (Real)
          sample = Z{static_cast<L>(value), 0};
        else
          sample = wide(value);
        L coefficient = window_kind == 1 ? static_cast<L>(coefficients[n]) : 1;
        if (window_kind == 2)
          coefficient =
              samples == 1 ? 1 : static_cast<T>(.5L - .5L * std::cos(2 * pi * n / (samples - 1)));
        expected += sample * coefficient * std::polar(1.L, -2 * pi * bin * n / length);
      }
      if (normalization == FftNormalization::ortho) expected /= std::sqrt(static_cast<L>(length));
      if (normalization == FftNormalization::forward) expected /= length;
      const L budget = std::is_same_v<T, float> ? 3e-6L : 3e-14L;
      require(std::abs(wide(output[j + 1]) - expected) < budget * (1 + std::abs(expected)),
              "Spectrum differs from independent long-double DFT");
    }
    require(output[0] == std::complex<T>{99, 0} &&
                output[elements(output_shape) + 1] == std::complex<T>{99, 0},
            "Spectrum output guard changed");
  }

  template <typename T, bool Real>
  void cases() {
    using namespace curf::signal;
    for (int axis = 0; axis < 3; ++axis)
      for (int padding : {0, 2})
        for (int window : {0, 1, 2})
          for (auto normalization :
               {FftNormalization::backward, FftNormalization::ortho, FftNormalization::forward}) {
            numerical<T, Real>(3,
                               axis,
                               padding,
                               window,
                               normalization,
                               SpectrumOrdering::uncentered);
            if constexpr (!Real)
              numerical<T, Real>(3,
                                 axis,
                                 padding,
                                 window,
                                 normalization,
                                 SpectrumOrdering::centered);
          }
    numerical<T, Real>(128, 64, 2, 1, FftNormalization::backward, SpectrumOrdering::uncentered);
  }
  void metadata_queries() {
    std::int64_t shape[3]{2, 3, 5}, sizes[3]{-1, -1, -1};
    DLTensor input{nullptr, {kDLCUDA, 0}, 3, {kDLFloat, 32, 1}, shape, nullptr, 0};
    curf_tensor_requirements requirements{};
    require(curf_range_fft_requirements(&input,
                                        nullptr,
                                        &requirements,
                                        sizes,
                                        3,
                                        7,
                                        nullptr,
                                        CURF_FFT_BACKWARD,
                                        nullptr) == CURF_SUCCESS &&
                requirements.storage_bytes == 2 * 3 * 4 * 8 && sizes[2] == 4,
            "Metadata-only real range sizing failed");
    const auto before = requirements;
    require(curf_windowed_spectrum_requirements(&input,
                                                nullptr,
                                                &requirements,
                                                sizes,
                                                3,
                                                -1,
                                                7,
                                                nullptr,
                                                CURF_FFT_BACKWARD,
                                                CURF_SPECTRUM_CENTERED,
                                                nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                std::memcmp(&before, &requirements, sizeof(before)) == 0,
            "Centered real sizing changed output or succeeded");
    require(curf_range_fft_requirements(&input,
                                        nullptr,
                                        &requirements,
                                        sizes,
                                        3,
                                        4,
                                        nullptr,
                                        CURF_FFT_BACKWARD,
                                        nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Truncating range FFT sizing succeeded");
    require(curf_doppler_fft_requirements(&input,
                                          nullptr,
                                          &requirements,
                                          sizes,
                                          3,
                                          -2,
                                          0,
                                          nullptr,
                                          CURF_FFT_BACKWARD,
                                          CURF_SPECTRUM_CENTERED,
                                          nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Real Doppler input was admitted");
    auto alias = input;
    alias.dtype = {kDLComplex, 64, 1};
    require(curf_range_fft_requirements(&alias,
                                        nullptr,
                                        &requirements,
                                        shape,
                                        3,
                                        0,
                                        nullptr,
                                        CURF_FFT_BACKWARD,
                                        nullptr) == CURF_ERROR_INVALID_ARGUMENT &&
                shape[0] == 2 && shape[1] == 3 && shape[2] == 5,
            "Sizing overwrote borrowed shape metadata");
  }

  template <typename T>
  void stage_calls() {
    using namespace curf::signal;
    Stream stream;
    Buffer<std::complex<T>> samples(5), output(5);
    const auto in = vector_view(samples, 5), out = vector_view(output, 5);
    for (int i = 0; i < 5; ++i) samples[i] = {static_cast<T>(i + 1), static_cast<T>(.5 * i)};
    range_fft<T>(in.dl_tensor(), out.dl_tensor(), stream.value);
    check(cudaStreamSynchronize(stream.value));
    Z sum{};
    for (int i = 0; i < 5; ++i) sum += wide(samples[i]);
    require(std::abs(wide(output[0]) - sum) < 1e-5L, "Rank-one range shorthand DC mismatch");
    doppler_fft<T>(in.dl_tensor(),
                   out.dl_tensor(),
                   0,
                   0,
                   FftNormalization::backward,
                   SpectrumOrdering::centered,
                   stream.value);
    check(cudaStreamSynchronize(stream.value));
    require(std::abs(wide(output[2]) - sum) < 1e-5L, "Explicit-axis Doppler centering mismatch");
    require(curf_range_fft(&in.dl_tensor(),
                           nullptr,
                           &in.dl_tensor(),
                           0,
                           nullptr,
                           CURF_FFT_BACKWARD,
                           stream.value,
                           nullptr) == CURF_ERROR_INVALID_ARGUMENT,
            "Range FFT admitted input/output alias");
  }
  template <typename T, bool Real>
  void replay() {
    using namespace curf::signal;
    using Input = std::conditional_t<Real, T, std::complex<T>>;
    Stream stream;
    Buffer<Input> input(10);
    Buffer<T> coefficients(5);
    constexpr int bins = Real ? 4 : 7;
    Buffer<std::complex<T>> output(2 * bins);
    std::vector<std::int64_t> shape(9, 1), output_shape(9, 1);
    shape[0] = output_shape[0] = 2;
    shape[8] = 5;
    output_shape[8] = bins;
    const auto in = curf::make_tensor_descriptor(input.data, shape, DLDevice{kDLCUDAManaged, 0});
    const auto out =
        curf::make_tensor_descriptor(output.data, output_shape, DLDevice{kDLCUDAManaged, 0});
    const auto taps = vector_view(coefficients, 5);
    for (int j = 0; j < 10; ++j) input[j] = Input{1};
    for (int j = 0; j < 5; ++j) coefficients[j] = 1;
    const auto run = [&] {
      windowed_spectrum<T>(in.dl_tensor(),
                           taps.dl_tensor(),
                           out.dl_tensor(),
                           -1,
                           7,
                           FftNormalization::backward,
                           SpectrumOrdering::uncentered,
                           stream.value);
    };
    run();
    check(cudaStreamSynchronize(stream.value));
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    run();
    conjugate<T>(out.dl_tensor(), out.dl_tensor(), stream.value);
    check(cudaStreamEndCapture(stream.value, &graph));
    check(cudaGraphInstantiate(&executable, graph, 0));
    // Grow and evict eager FFT lanes while the captured plan must remain alive.
    for (int length = 9; length < 29; ++length) {
      Buffer<std::complex<T>> source(length), destination(length);
      const auto src = vector_view(source, length), dst = vector_view(destination, length);
      for (int j = 0; j < length; ++j) source[j] = {1, 0};
      range_fft<T>(src.dl_tensor(), dst.dl_tensor(), stream.value);
      check(cudaStreamSynchronize(stream.value));
    }
    for (int iteration = 1; iteration <= 3; ++iteration) {
      for (int j = 0; j < 10; ++j) {
        if constexpr (Real)
          input[j] = static_cast<T>(iteration + .125 * j);
        else
          input[j] = {static_cast<T>(iteration + .125 * j), static_cast<T>(-.25 * j)};
      }
      for (int j = 0; j < 5; ++j) coefficients[j] = static_cast<T>(.25 * iteration + .125 * j);
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      for (int row = 0; row < 2; ++row)
        for (int bin = 0; bin < bins; ++bin) {
          Z expected{};
          for (int n = 0; n < 5; ++n) {
            Z sample;
            if constexpr (Real)
              sample = Z{static_cast<L>(input[row * 5 + n]), 0};
            else
              sample = wide(input[row * 5 + n]);
            expected +=
                sample * static_cast<L>(coefficients[n]) * std::polar(1.L, -2 * pi * bin * n / 7);
          }
          const L budget = std::is_same_v<T, float> ? 4e-6L : 4e-14L;
          require(std::abs(wide(output[row * bins + bin]) - std::conj(expected)) <
                      budget * (1 + std::abs(expected)),
                  "Spectral replay lost taps, scratch or retained plan");
        }
    }
    check(cudaGraphExecDestroy(executable));
    check(cudaGraphDestroy(graph));
  }
  // Identical cuFFT signatures share resources across families, while direction,
  // normalization and physical sample centers remain operation-specific.
  template <typename T>
  void sar_coexistence() {
    using namespace curf::signal;
    Stream forward_stream, inverse_stream;
    constexpr int samples = 5, rows = 2;
    for (int length : {8, 9, 12}) {
      Buffer<std::complex<T>> input(rows * samples), forward(rows * length), inverse(rows * length);
      Buffer<T> coefficients(samples);
      const auto in = matrix(input, rows, samples, samples, 1);
      const auto out = matrix(forward, rows, length, length, 1);
      const auto sar = matrix(inverse, rows, length, length, 1);
      const auto taps = vector_view(coefficients, samples);
      const auto run_forward = [&] {
        range_fft<T>(in.dl_tensor(),
                     taps.dl_tensor(),
                     out.dl_tensor(),
                     length,
                     FftNormalization::backward,
                     forward_stream.value);
      };
      const auto run_inverse = [&] {
        sar_range_compress<T>(in.dl_tensor(),
                              taps.dl_tensor(),
                              sar.dl_tensor(),
                              length,
                              FftNormalization::backward,
                              inverse_stream.value);
      };
      for (int j = 0; j < rows * samples; ++j) input[j] = {1, 0};
      for (int j = 0; j < samples; ++j) coefficients[j] = 1;
      run_forward();
      run_inverse();
      check(cudaStreamSynchronize(forward_stream.value));
      check(cudaStreamSynchronize(inverse_stream.value));
      // Complete each exact signature on its capture stream immediately before recording.
      run_forward();
      check(cudaStreamSynchronize(forward_stream.value));
      cudaGraph_t forward_graph{}, inverse_graph{};
      cudaGraphExec_t forward_exec{}, inverse_exec{};
      check(cudaStreamBeginCapture(forward_stream.value, cudaStreamCaptureModeThreadLocal));
      run_forward();
      check(cudaStreamEndCapture(forward_stream.value, &forward_graph));
      check(cudaGraphInstantiate(&forward_exec, forward_graph, 0));
      run_inverse();
      check(cudaStreamSynchronize(inverse_stream.value));
      check(cudaStreamBeginCapture(inverse_stream.value, cudaStreamCaptureModeThreadLocal));
      run_inverse();
      check(cudaStreamEndCapture(inverse_stream.value, &inverse_graph));
      check(cudaGraphInstantiate(&inverse_exec, inverse_graph, 0));
      for (int iteration = 1; iteration <= 3; ++iteration) {
        for (int j = 0; j < rows * samples; ++j)
          input[j] = {static_cast<T>(iteration + .125 * j), static_cast<T>(-.25 * j)};
        for (int j = 0; j < samples; ++j)
          coefficients[j] = static_cast<T>(.25 * iteration + .125 * j);
        for (int captured_forward : {0, 1}) {
          if (captured_forward) {
            check(cudaGraphLaunch(forward_exec, forward_stream.value));
            run_inverse();
          } else {
            run_forward();
            check(cudaGraphLaunch(inverse_exec, inverse_stream.value));
          }
          check(cudaStreamSynchronize(forward_stream.value));
          check(cudaStreamSynchronize(inverse_stream.value));
          for (int row = 0; row < rows; ++row)
            for (int bin = 0; bin < length; ++bin) {
              Z fft{}, profile{};
              L mass = 1;
              for (int j = 0; j < samples; ++j) {
                const Z value = wide(input[row * samples + j]) * static_cast<L>(coefficients[j]);
                fft += value * std::polar(1.L, -2 * pi * bin * j / length);
                profile += value * std::polar(1.L,
                                              2 * pi * (j - samples / 2) *
                                                  (bin - (length - 1) / 2.L) / length);
                mass += std::abs(value);
              }
              profile /= length;
              const L budget = std::is_same_v<T, float> ? 4e-6L : 4e-14L;
              require(std::abs(wide(forward[row * length + bin]) - fft) < budget * mass,
                      "Shared SAR/forward plan changed the forward DFT");
              require(std::abs(wide(inverse[row * length + bin]) - profile) < budget * mass,
                      "Shared forward/SAR plan changed the MatX geometric center");
            }
        }
      }
      check(cudaGraphExecDestroy(inverse_exec));
      check(cudaGraphDestroy(inverse_graph));
      check(cudaGraphExecDestroy(forward_exec));
      check(cudaGraphDestroy(forward_graph));
    }
  }

}  // namespace

int main() {
  try {
    metadata_queries();
    sar_coexistence<float>();
    sar_coexistence<double>();
    replay<float, true>();
    replay<float, false>();
    replay<double, true>();
    replay<double, false>();
    stage_calls<float>();
    stage_calls<double>();
    cases<float, true>();
    cases<float, false>();
    cases<double, true>();
    cases<double, false>();
    std::puts("Independent real/complex spectral DFT, layout and scaling checks passed");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

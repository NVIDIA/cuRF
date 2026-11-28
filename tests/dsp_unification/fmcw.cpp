// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/signal/window.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdio>
#include <curf/core/allocator.hpp>
#include <curf/core/tensor.hpp>
#include <fmcw/fmcw_fft.hpp>
#include <fmcw/kernels.hpp>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace {
  using namespace curf;
  using namespace curf::dsp;

  void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
  }

  void ok(Status status) { require(is_ok(status), status.message); }

  Tensor allocate(MemoryPool& pool,
                  const Stream& stream,
                  DType dtype,
                  std::span<const std::int64_t> shape) {
    Tensor tensor;
    ok(Tensor::allocate(pool, dtype, shape, stream, tensor));
    ok(tensor.record_use(stream));
    return tensor;
  }

  Tensor role(MemoryPool& pool, const Stream& stream, DType dtype, const TensorLayout& layout) {
    return layout.rank ? allocate(pool, stream, dtype, {layout.shape.data(), layout.rank})
                       : Tensor{};
  }

  template <typename T>
  void download(std::vector<T>& output, const Tensor& tensor, const Stream& stream) {
    ok(tensor.record_use(stream));
    ok(tensor.wait_ready(stream));
    ok(cuda_status(cudaMemcpyAsync(output.data(),
                                   tensor.data(),
                                   output.size() * sizeof(T),
                                   cudaMemcpyDeviceToHost,
                                   stream.handle())));
    ok(stream.synchronize());
  }

  void hamming_views(Device window_device) {
    Stream stream;
    ok(Stream::create(0, stream));
    MemoryPool pool;
    ok(MemoryPool::create({Device::cuda, 0, 32u << 20}, pool));
    MemoryPool window_pool;
    ok(MemoryPool::create({window_device, 0, 8u << 20}, window_pool));
    for (const std::int64_t n : {1, 2, 3, 16, 17, 65, 513}) {
      for (const auto mode : {FmcwWindowMode::default_hamming,
                              FmcwWindowMode::supplied,
                              FmcwWindowMode::supplied_as_given}) {
        for (const std::int64_t stride : {0, 1, 2, -2}) {
          if (stride == 0 && n != 1) continue;
          FmcwFftConfig config;
          config.window_mode = mode;
          config.input_rank = 3;
          config.input_shape = {1, 1, n};
          config.num_rx_channels = config.total_chirps = 1;
          config.adc_samples_per_chirp = config.nfft_range = config.window_length = n;
          FmcwFft core;
          FmcwFftRequirements requirements;
          ok(core.plan(config, stream, requirements));
          const auto& shape = requirements.shape;
          FmcwFftStorage storage;
          storage.mean = role(pool, stream, DType::f32, shape.mean);
          storage.packed = role(pool, stream, DType::c64, shape.packed);
          storage.fft = role(pool, stream, DType::c64, shape.fft);
          if (requirements.workspace_bytes) {
            const std::array<std::int64_t, 1> bytes{
                static_cast<std::int64_t>(requirements.workspace_bytes)};
            storage.workspace = allocate(pool, stream, DType::u8, bytes);
          }
          const std::array<std::int64_t, 1> backing_shape{3 + 2 * (n - 1)}, logical_shape{n},
              steps{stride};
          Tensor window = allocate(window_pool, stream, DType::f32, backing_shape);
          std::vector<float> values(static_cast<std::size_t>(backing_shape[0]), -123);
          ok(cuda_status(cudaMemcpyAsync(window.data(),
                                         values.data(),
                                         values.size() * sizeof(float),
                                         cudaMemcpyHostToDevice,
                                         stream.handle())));
          const auto origin = 1 + (stride < 0 ? (n - 1) * -stride : 0);
          if (mode != FmcwWindowMode::default_hamming) {
            for (std::int64_t i = 0; i < n; ++i)
              values[static_cast<std::size_t>(origin + i * stride)] =
                  static_cast<float>(.125 * (1 + i % 13));
            ok(cuda_status(cudaMemcpyAsync(window.data(),
                                           values.data(),
                                           values.size() * sizeof(float),
                                           cudaMemcpyHostToDevice,
                                           stream.handle())));
          }
          FmcwFftView view;
          ok(FmcwFftView::create(window, logical_shape, steps, origin, view));
          ok(core.prepare(view, storage));
          download(values, window, stream);

          std::vector<float> expected(static_cast<std::size_t>(n));
          // Independent analytic coefficients, not another call to the shared generator.
          for (std::int64_t i = 0; i < n; ++i) {
            const long double coefficient =
                n == 1 ? 1.L : .54L - .46L * std::cos(2.L * std::acos(-1.L) * i / (n - 1));
            expected[static_cast<std::size_t>(i)] = mode == FmcwWindowMode::default_hamming
                                                        ? static_cast<float>(coefficient)
                                                        : static_cast<float>(.125 * (1 + i % 13));
          }
          double mean = 0;
          for (const float value : expected) mean += value;
          mean /= static_cast<double>(n);
          if (mode == FmcwWindowMode::supplied_as_given) mean = 1;
          std::vector<bool> written(values.size(), false);
          for (std::int64_t i = 0; i < n; ++i) {
            const auto index = static_cast<std::size_t>(origin + i * stride);
            require(std::abs(values[index] - expected[i] / mean) <= 5e-7,
                    "native signed-stride Hamming mismatch");
            written[index] = true;
          }
          for (std::size_t i = 0; i < values.size(); ++i)
            require(written[i] || values[i] == -123, "window generation overwrote a stride guard");
          ok(core.finish());
        }
      }
    }
  }
  void invalid_supplied_windows() {
    Stream stream;
    ok(Stream::create(0, stream));
    MemoryPool pool;
    ok(MemoryPool::create({Device::cuda, 0, 32u << 20}, pool));
    constexpr std::int64_t n = 8;
    for (auto mode : {FmcwFftMode::range, FmcwFftMode::doppler})
      for (std::int64_t stride : {1, 2, -2})
        for (int invalid : {0, 1, 2}) {
          FmcwFftConfig config;
          config.mode = mode;
          config.window_mode = FmcwWindowMode::supplied;
          config.input_rank = 3;
          config.input_shape = mode == FmcwFftMode::range
                                   ? std::array<std::int64_t, kMaxTensorRank>{1, 1, n}
                                   : std::array<std::int64_t, kMaxTensorRank>{1, n, 1};
          config.num_rx_channels = 1;
          config.total_chirps = mode == FmcwFftMode::range ? 1 : n;
          config.adc_samples_per_chirp = mode == FmcwFftMode::range ? n : 0;
          config.nfft_range = mode == FmcwFftMode::range ? n : 1;
          config.nfft_doppler = mode == FmcwFftMode::range ? 0 : n;
          config.window_length = n;
          FmcwFft core;
          FmcwFftRequirements required;
          ok(core.plan(config, stream, required));
          const auto& shape = required.shape;
          FmcwFftStorage storage;
          storage.mean = role(pool, stream, DType::f32, shape.mean);
          storage.packed = role(pool, stream, DType::c64, shape.packed);
          storage.fft = role(pool, stream, DType::c64, shape.fft);
          if (required.workspace_bytes) {
            const std::array<std::int64_t, 1> bytes{
                static_cast<std::int64_t>(required.workspace_bytes)};
            storage.workspace = allocate(pool, stream, DType::u8, bytes);
          }
          auto input = role(pool, stream, DType::c64, shape.input);
          auto output = role(pool, stream, DType::c64, shape.physical_output);
          const std::array<std::int64_t, 1> backing_shape{2 * n}, logical_shape{n}, steps{stride};
          auto window = allocate(pool, stream, DType::f32, backing_shape);
          const auto origin = stride < 0 ? 2 * (n - 1) : 0;
          std::vector<float> values(2 * n, -123);
          for (std::int64_t j = 0; j < n; ++j) values[origin + j * stride] = 0;
          if (invalid == 0) {
            values[origin] = 1;
            values[origin + stride] = -1;
          }
          if (invalid == 1) values[origin] = std::numeric_limits<float>::infinity();
          if (invalid == 2) values[origin] = std::numeric_limits<float>::quiet_NaN();
          const std::vector<c64> samples(n, c64{1, .5f});
          ok(cuda_status(cudaMemcpyAsync(input.data(),
                                         samples.data(),
                                         n * sizeof(c64),
                                         cudaMemcpyHostToDevice,
                                         stream.handle())));
          ok(cuda_status(cudaMemcpyAsync(window.data(),
                                         values.data(),
                                         values.size() * sizeof(float),
                                         cudaMemcpyHostToDevice,
                                         stream.handle())));
          FmcwFftView in, taps;
          ok(FmcwFftView::from_tensor(input, in));
          ok(FmcwFftView::create(window, logical_shape, steps, origin, taps));
          ok(core.prepare(taps, storage));
          Tensor result;
          ok(core.apply(in, output, result, stream));
          std::vector<c64> actual(n);
          download(actual, output, stream);
          download(values, window, stream);
          for (std::int64_t j = 0; j < n; ++j) {
            require(std::isnan(values[origin + j * stride]),
                    "Native invalid taps lost their nonfinite marker");
            require(!std::isfinite(actual[j].real()) && !std::isfinite(actual[j].imag()),
                    "Native invalid normalization became a successful finite spectrum");
          }
          ok(core.finish());
        }
  }

  // Independent numerical baseline for simulator-native packing, ortho scale and ordering.
  void transform_views() {
    using Z = std::complex<long double>;
    Stream stream;
    ok(Stream::create(0, stream));
    MemoryPool pool;
    ok(MemoryPool::create({Device::cuda, 0, 32u << 20}, pool));
    for (auto mode : {FmcwFftMode::range, FmcwFftMode::doppler})
      for (std::int64_t n : {7, 8})
        for (std::int64_t padding : {0, 3}) {
          FmcwFftConfig config;
          config.mode = mode;
          config.input_rank = 3;
          config.input_shape = mode == FmcwFftMode::range
                                   ? std::array<std::int64_t, kMaxTensorRank>{2, 3, n}
                                   : std::array<std::int64_t, kMaxTensorRank>{2, n, 3};
          config.num_rx_channels = 2;
          config.total_chirps = mode == FmcwFftMode::range ? 3 : n;
          config.adc_samples_per_chirp = mode == FmcwFftMode::range ? n : 0;
          config.nfft_range = mode == FmcwFftMode::range ? n + padding : 3;
          config.nfft_doppler = mode == FmcwFftMode::range ? 0 : n + padding;
          config.window_mode = FmcwWindowMode::supplied_as_given;
          config.window_length = n;
          FmcwFft core;
          FmcwFftRequirements requirements;
          ok(core.plan(config, stream, requirements));
          const auto& shape = requirements.shape;
          FmcwFftStorage storage;
          storage.mean = role(pool, stream, DType::f32, shape.mean);
          storage.packed = role(pool, stream, DType::c64, shape.packed);
          storage.fft = role(pool, stream, DType::c64, shape.fft);
          if (requirements.workspace_bytes) {
            const std::array<std::int64_t, 1> bytes{
                static_cast<std::int64_t>(requirements.workspace_bytes)};
            storage.workspace = allocate(pool, stream, DType::u8, bytes);
          }
          Tensor input = role(pool, stream, DType::c64, shape.input);
          Tensor output = role(pool, stream, DType::c64, shape.physical_output);
          Tensor window = role(pool, stream, DType::f32, shape.window);
          std::vector<c64> source(6 * n), actual(6 * shape.fft_length);
          std::vector<float> coefficients(n);
          for (std::size_t j = 0; j < source.size(); ++j)
            source[j] = {static_cast<float>(.25 + .03125 * j),
                         static_cast<float>(-.5 + .015625 * (j % 7))};
          for (std::int64_t j = 0; j < n; ++j) coefficients[j] = static_cast<float>(.25 + .125 * j);
          ok(cuda_status(cudaMemcpyAsync(input.data(),
                                         source.data(),
                                         source.size() * sizeof(c64),
                                         cudaMemcpyHostToDevice,
                                         stream.handle())));
          ok(cuda_status(cudaMemcpyAsync(window.data(),
                                         coefficients.data(),
                                         coefficients.size() * sizeof(float),
                                         cudaMemcpyHostToDevice,
                                         stream.handle())));
          FmcwFftView samples, taps;
          ok(FmcwFftView::from_tensor(input, samples));
          ok(FmcwFftView::from_tensor(window, taps));
          ok(core.prepare(taps, storage));
          Tensor result;
          ok(core.apply(samples, output, result, stream));
          download(actual, output, stream);
          for (std::int64_t row = 0; row < 6; ++row)
            for (std::int64_t bin = 0; bin < shape.fft_length; ++bin) {
              const auto frequency = mode == FmcwFftMode::doppler
                                         ? (bin + (shape.fft_length + 1) / 2) % shape.fft_length
                                         : bin;
              Z expected{};
              for (std::int64_t j = 0; j < n; ++j) {
                const auto index =
                    mode == FmcwFftMode::range ? row * n + j : (row / 3 * n + j) * 3 + row % 3;
                const auto value = source[index];
                expected +=
                    Z{value.real(), value.imag()} * static_cast<long double>(coefficients[j]) *
                    std::polar(1.L, -2 * std::acos(-1.L) * frequency * j / shape.fft_length);
              }
              expected /= std::sqrt(static_cast<long double>(shape.fft_length));
              const auto value = actual[row * shape.fft_length + bin];
              require(std::abs(Z{value.real(), value.imag()} - expected) <
                          3e-6L * (1 + std::abs(expected)),
                      "Native FMCW transform differs from independent DFT/ortho/order truth");
            }
          ok(core.finish());
        }
  }
  template <typename Input>
  void integer_ingress(DType input_type, std::int64_t length) {
    Stream stream;
    ok(Stream::create(0, stream));
    MemoryPool pool;
    ok(MemoryPool::create({Device::cuda, 0, 1u << 20}, pool));
    constexpr std::array<Input, 20> source{1, 2, -3, 4,  17, -1, 3, 2,  8, 16,
                                           2, 5, 3,  -1, 15, 4,  3, -4, 1, 14};
    constexpr std::array<float, 5> taps{.5f, .25f, -1.f, 2.f, .5f};
    FmcwFftConfig config;
    config.mode = FmcwFftMode::range;
    config.input_dtype = input_type;
    config.input_rank = 3;
    config.input_shape = {2, 2, 5};
    config.num_rx_channels = 2;
    config.total_chirps = 2;
    config.adc_samples_per_chirp = 5;
    config.nfft_range = length;
    config.window_mode = FmcwWindowMode::supplied_as_given;
    config.window_length = 5;
    FmcwFft fft;
    FmcwFftRequirements requirements;
    ok(fft.plan(config, stream, requirements));
    const auto& shape = requirements.shape;
    Tensor input = role(pool, stream, input_type, shape.input);
    Tensor window = role(pool, stream, DType::f32, shape.window);
    Tensor output = role(pool, stream, DType::c64, shape.physical_output);
    ok(cuda_status(cudaMemcpyAsync(input.data(),
                                   source.data(),
                                   sizeof(source),
                                   cudaMemcpyHostToDevice,
                                   stream.handle())));
    ok(cuda_status(cudaMemcpyAsync(window.data(),
                                   taps.data(),
                                   sizeof(taps),
                                   cudaMemcpyHostToDevice,
                                   stream.handle())));
    FmcwFftStorage storage;
    storage.mean = role(pool, stream, DType::f32, shape.mean);
    storage.packed = role(pool, stream, DType::c64, shape.packed);
    storage.fft = role(pool, stream, DType::c64, shape.fft);
    if (requirements.workspace_bytes)
      storage.workspace =
          allocate(pool,
                   stream,
                   DType::u8,
                   std::array{static_cast<std::int64_t>(requirements.workspace_bytes)});
    FmcwFftView input_view, coefficients;
    ok(FmcwFftView::from_tensor(input, input_view));
    ok(FmcwFftView::from_tensor(window, coefficients));
    ok(fft.prepare(coefficients, storage));
    Tensor result;
    ok(fft.apply(input_view, output, result, stream));
    require(result.layout().rank == 3 && result.layout().shape[2] == length,
            "Integer FMCW logical result shape differs");
    std::vector<std::complex<float>> actual(4 * length);
    download(actual, output, stream);
    for (std::int64_t row = 0; row < 4; ++row)
      for (std::int64_t bin = 0; bin < length; ++bin) {
        std::complex<double> expected{};
        for (std::int64_t i = 0; i < std::min<std::int64_t>(5, length); ++i)
          expected += double(source[row * 5 + i]) * taps[i] *
                      std::polar(1., -2 * std::acos(-1.) * bin * i / length);
        expected /= std::sqrt(double(length));
        require(std::abs(std::complex<double>(actual[row * length + bin]) - expected) <
                    2e-6 * (1 + std::abs(expected)),
                "Integer FMCW differs from host DFT");
      }
    ok(fft.finish());
  }

  void receive_channels() {
    Stream stream;
    ok(Stream::create(0, stream));
    MemoryPool pool;
    ok(MemoryPool::create({Device::cuda, 0, 1u << 20}, pool));
    constexpr std::int64_t pixels = 493;
    Tensor output = allocate(pool, stream, DType::c64, std::array{pixels});
    std::vector<std::complex<float>> actual(pixels);
    for (std::int64_t channels : {0, 1, 3, 4, 12, 37}) {
      Tensor input;
      if (channels) input = allocate(pool, stream, DType::c64, std::array{channels, pixels});
      std::vector<std::complex<float>> host(channels * pixels);
      for (std::size_t i = 0; i < host.size(); ++i)
        host[i] = {static_cast<float>(i % 31) / 8, static_cast<float>(i % 17) / 16};
      if (channels)
        ok(cuda_status(cudaMemcpyAsync(input.data(),
                                       host.data(),
                                       host.size() * sizeof(host[0]),
                                       cudaMemcpyHostToDevice,
                                       stream.handle())));
      ok(cuda_status(curf::fmcw_processing::combine_rx(input.data(),
                                                       output.data(),
                                                       channels,
                                                       pixels,
                                                       stream.handle())));
      download(actual, output, stream);
      for (std::int64_t pixel = 0; pixel < pixels; ++pixel) {
        double expected = 0;
        for (std::int64_t channel = 0; channel < channels; ++channel) {
          const auto sample = host[channel * pixels + pixel];
          const double magnitude = std::hypot(sample.real(), sample.imag());
          expected += magnitude * magnitude;
        }
        expected = std::sqrt(expected);
        require(actual[pixel].imag() == 0 &&
                    std::abs(actual[pixel].real() - expected) <= 2e-6 * (1 + expected),
                "Native noncoherent receive reduction differs");
      }
    }
  }
}  // namespace

int main() {
  try {
    hamming_views(Device::cuda);
    hamming_views(Device::cuda_managed);
    invalid_supplied_windows();
    transform_views();
    receive_channels();
    integer_ingress<std::int16_t>(DType::i16, 4);
    integer_ingress<std::int8_t>(DType::i8, 8);
    std::puts("DSP FMCW shared window adapters: PASS");
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

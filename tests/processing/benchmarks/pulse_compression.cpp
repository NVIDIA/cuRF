// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/pulse_compression.hpp"

#include <array>
#include <chrono>
#include <cstdio>
#include <stdexcept>
#include <string_view>

namespace {
  using namespace curf::signal;
  using Clock = std::chrono::steady_clock;

  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  struct Buffer {
    void* data = nullptr;

    explicit Buffer(std::size_t bytes) { check(cudaMalloc(&data, bytes)); }
    ~Buffer() { cudaFree(data); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
  };

  void measure(std::int64_t pulses,
               std::int64_t samples,
               std::int64_t taps,
               CompressionOutput mode,
               const char* name,
               bool weighted) {
    constexpr std::size_t complex_bytes = 2 * sizeof(float);
    constexpr int repetitions = 20;
    const auto stream = cudaStreamPerThread;
    const auto filter_taps = weighted ? 2 * taps : taps;
    const auto bins = mode == CompressionOutput::valid ? samples - filter_taps + 1 : samples;
    const auto support = mode == CompressionOutput::valid ? samples : samples + filter_taps - 1;
    auto fft_length = support;
    while (true) {
      auto remainder = fft_length;
      for (const int prime : {2, 3, 5, 7})
        while (remainder % prime == 0) remainder /= prime;
      if (remainder == 1) break;
      ++fft_length;
    }
    Buffer samples_memory(pulses * samples * complex_bytes);
    Buffer reference_memory(taps * complex_bytes);
    Buffer output_memory(pulses * bins * complex_bytes);
    Buffer status_memory(sizeof(std::uint32_t));
    check(cudaMemsetAsync(samples_memory.data, 0, pulses * samples * complex_bytes, stream));
    check(cudaMemsetAsync(reference_memory.data, 0, taps * complex_bytes, stream));
    check(cudaStreamSynchronize(stream));

    const DLDevice device{kDLCUDA, 0};
    const DLDataType iq{kDLComplex, 64, 1};
    std::int64_t input_shape[]{pulses, samples}, output_shape[]{pulses, bins};
    const DLTensor input{samples_memory.data, device, 2, iq, input_shape, nullptr, 0};
    const DLTensor reference{reference_memory.data, device, 1, iq, &taps, nullptr, 0};
    DLTensor output{output_memory.data, device, 2, iq, output_shape, nullptr, 0};
    DLTensor status{status_memory.data, device, 0, {kDLUInt, 32, 1}, nullptr, nullptr, 0};
    const WindowSpec window(WindowType::hamming,
                            30,
                            std::nullopt,
                            4,
                            .5,
                            WindowNormalization::none);
    const PulseWeighting weighting(filter_taps, window, 1.0, -.23, .23);
    const auto submit = [&] {
      if (weighted) {
        pulse_compress<float>(input,
                              reference,
                              weighting,
                              output,
                              status,
                              -1,
                              mode,
                              CompressionNormalization::none,
                              stream);
        return;
      }
      pulse_compress<float>(input,
                            reference,
                            output,
                            status,
                            -1,
                            mode,
                            CompressionNormalization::none,
                            stream);
    };

    auto start = Clock::now();
    submit();
    check(cudaStreamSynchronize(stream));
    const auto first_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();

    start = Clock::now();
    for (int i = 0; i < repetitions; ++i) submit();
    check(cudaStreamSynchronize(stream));
    const auto warm_us =
        std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repetitions;
    const auto packed_bytes = (pulses + 1) * fft_length * complex_bytes;
    start = Clock::now();
    const auto make_prepared = [&] {
      if (weighted)
        return PreparedPulseCompression<float>(input,
                                               reference,
                                               weighting,
                                               -1,
                                               mode,
                                               CompressionNormalization::none,
                                               stream);
      return PreparedPulseCompression<float>(input,
                                             reference,
                                             -1,
                                             mode,
                                             CompressionNormalization::none,
                                             stream);
    };
    auto prepared = make_prepared();
    const auto prepare_us = std::chrono::duration<double, std::micro>(Clock::now() - start).count();
    prepared.run(input, output, status);
    check(cudaStreamSynchronize(stream));
    start = Clock::now();
    for (int i = 0; i < repetitions; ++i) prepared.run(input, output, status);
    check(cudaStreamSynchronize(stream));
    const auto prepared_warm_us =
        std::chrono::duration<double, std::micro>(Clock::now() - start).count() / repetitions;
    std::printf("%lld,%lld,%lld,%lld,%s,%.2f,%.2f,%.2f,%.2f,%zu\n",
                static_cast<long long>(pulses),
                static_cast<long long>(samples),
                static_cast<long long>(taps),
                static_cast<long long>(filter_taps),
                name,
                first_us,
                warm_us,
                prepare_us,
                prepared_warm_us,
                packed_bytes);
  }
}  // namespace

int main(int argc, char** argv) try {
  const bool weighted = argc == 2 && std::string_view(argv[1]) == "--weighted";
  if (argc != 1 && !weighted) throw std::invalid_argument("Expected --weighted");
  std::puts(
      "pulses,samples,reference_samples,filter_taps,mode,first_us,warm_us,prepare_us,prepared_warm_"
      "us,packed_bytes");
  for (const auto [pulses, samples, taps] :
       {std::array{64, 1024, 13}, std::array{256, 1589, 64}, std::array{512, 2048, 128}}) {
    measure(pulses, samples, taps, CompressionOutput::valid, "valid", weighted);
    measure(pulses, samples, taps, CompressionOutput::input_length, "input_length", weighted);
  }
  return 0;
} catch (const std::exception& error) {
  std::fprintf(stderr, "%s\n", error.what());
  return 1;
}

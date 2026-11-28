// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <complex>
#include <cstdio>
#include <limits>
#include <thread>
#include <vector>

#include "curf/io/sicd_device.hpp"

namespace {
  void cuda_ok(cudaError_t result) {
    if (result != cudaSuccess) throw std::runtime_error(cudaGetErrorString(result));
  }

  struct Stream {
    cudaStream_t value = nullptr;
    Stream() { cuda_ok(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() { cudaStreamDestroy(value); }
  };

  struct Allocation {
    void* value = nullptr;
    explicit Allocation(std::size_t bytes = 16) { cuda_ok(cudaMalloc(&value, bytes)); }
    ~Allocation() { cudaFree(value); }
  };
}  // namespace

int main(int argc, char** argv) {
  if (argc != 3) return 2;
  namespace sicd = curf::io::sicd;
  try {
    Stream stream;
    Allocation allocation;
    int device = 0;
    cuda_ok(cudaGetDevice(&device));
    std::int64_t shape[]{1, 1};
    const DLTensor
        output{allocation.value, {kDLCUDA, device}, 2, {kDLComplex, 128, 1}, shape, nullptr, 0};
    sicd::File source(argv[1]);
    cuda_ok(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeThreadLocal));
    curf_error error = CURF_ERROR_INIT;
    const auto capture_status =
        curf_sicd_read_image_device(nullptr, nullptr, 0, 0, stream.value, &error);
    cudaGraph_t graph = nullptr;
    cuda_ok(cudaStreamEndCapture(stream.value, &graph));
    cuda_ok(cudaGraphDestroy(graph));
    if (capture_status != CURF_ERROR_NOT_SUPPORTED) return 3;

    const auto source_info = source.metadata().info();
    if (source_info.columns > 8192) {
      const std::int64_t pixels = source_info.rows * source_info.columns;
      Allocation wide(static_cast<std::size_t>(pixels * 16));
      std::int64_t wide_shape[]{source_info.rows, source_info.columns};
      std::int64_t strides[]{source_info.columns * 2, 2};
      const DLTensor
          strided{wide.value, {kDLCUDA, device}, 2, {kDLComplex, 64, 1}, wide_shape, strides, 0};
      sicd::read_device<float>(source, strided, 0, 0, stream.value);
      cuda_ok(cudaStreamSynchronize(stream.value));
      float result[2]{};
      const auto* location =
          static_cast<const std::byte*>(wide.value) + (25 * source_info.columns + 31) * 16;
      cuda_ok(cudaMemcpy(result, location, sizeof(result), cudaMemcpyDeviceToHost));
      if (result[0] != 3.25f || result[1] != -2.5f) return 11;
    }
    sicd::Writer writer(argv[2], source.metadata());
    sicd::read_device<double>(source, output, 25, 31, stream.value);
    // This write consumes the prior stream-ordered read and synchronizes its transfer.
    sicd::write_device<double>(writer, output, 25, 31, sicd::Conversion::narrow, stream.value);
    std::array<double, 2> sample{};
    cuda_ok(cudaMemcpy(sample.data(), allocation.value, sizeof(sample), cudaMemcpyDeviceToHost));
    if (sample[0] != 3.25 || sample[1] != -2.5) return 4;

    sample[0] = std::numeric_limits<double>::infinity();
    cuda_ok(cudaMemcpyAsync(allocation.value,
                            sample.data(),
                            sizeof(sample),
                            cudaMemcpyHostToDevice,
                            stream.value));
    const auto before = writer.status();
    try {
      sicd::write_device<double>(writer, output, 25, 32, sicd::Conversion::narrow, stream.value);
      return 5;
    } catch (const curf::Error& exception) {
      if (exception.status() != CURF_ERROR_INVALID_ARGUMENT) return 6;
    }
    if (writer.status().pending_pixels != before.pending_pixels || writer.status().poisoned)
      return 7;
    // Close drains a final queued read.
    sicd::read_device<double>(source, output, 25, 31, stream.value);
    source.close();
    cuda_ok(cudaMemcpy(sample.data(), allocation.value, sizeof(sample), cudaMemcpyDeviceToHost));
    if (sample[0] != 3.25 || sample[1] != -2.5) return 8;
    sicd::File reference(argv[1]);
    const auto read_sample = [&reference] {
      std::array<double, 2> value{};
      std::int64_t shape[]{1, 1};
      const DLTensor tensor{value.data(), {kDLCPU, 0}, 2, {kDLComplex, 128, 1}, shape, nullptr, 0};
      reference.read<double>(tensor, 25, 31);
      return value[0] == 3.25 && value[1] == -2.5;
    };
    bool concurrent_ok = false;
    std::jthread concurrent([&] {
      try {
        concurrent_ok = read_sample();
      } catch (...) {
      }
    });
    const bool local_ok = read_sample();
    concurrent.join();
    if (!local_ok || !concurrent_ok) return 10;
    const auto info = reference.metadata().info();
    std::vector<std::complex<float>> buffer(info.columns);
    const auto copy = [&](std::int64_t row, std::int64_t col, std::int64_t count) {
      std::int64_t window[]{1, count};
      const DLTensor host{buffer.data(), {kDLCPU, 0}, 2, {kDLComplex, 64, 1}, window, nullptr, 0};
      reference.read<float>(host, row, col);
      writer.write<float>(host, row, col);
    };
    for (std::int64_t row = 0; row < info.rows; ++row) {
      if (row == 25) {
        copy(row, 0, 31);
        copy(row, 32, info.columns - 32);
      } else {
        copy(row, 0, info.columns);
      }
    }
    writer.finalize();
    writer.close();
    sicd::File result(argv[2]);
    std::int64_t check_shape[]{1, 1};
    const DLTensor
        host{sample.data(), {kDLCPU, 0}, 2, {kDLComplex, 128, 1}, check_shape, nullptr, 0};
    result.read<double>(host, 25, 31);
    if (sample[0] != 3.25 || sample[1] != -2.5) return 9;
  } catch (const std::exception& exception) {
    std::fprintf(stderr, "%s\n", exception.what());
    return 1;
  }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <cuda_runtime_api.h>
#include <matx.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>

static_assert(sizeof(matx::index_t) == 8);

namespace {
  void check(bool valid, const char* message) {
    if (!valid) throw std::runtime_error(message);
  }

  void cuda_check(cudaError_t code) { check(code == cudaSuccess, cudaGetErrorString(code)); }

  template <typename T>
  void capture_fft(matx::index_t columns) {
    using Complex = cuda::std::complex<T>;
    constexpr matx::index_t rows = 3;
    cudaStream_t stream{};
    cuda_check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    {
      auto input = matx::make_tensor<Complex>({rows, columns});
      auto output = matx::make_tensor<Complex>({rows, columns});
      for (matx::index_t row = 0; row < rows; ++row)
        for (matx::index_t column = 0; column < columns; ++column) input(row, column) = Complex{};
      (output = matx::ifft(input)).run(stream);
      cuda_check(cudaStreamSynchronize(stream));
      for (matx::index_t row = 0; row < rows; ++row)
        for (matx::index_t column = 0; column < columns; ++column)
          output(row, column) = Complex{42, -42};

      cudaGraph_t graph{}, clone{};
      cudaGraphExec_t executable{}, clone_executable{};
      cuda_check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
      (output = matx::ifft(input)).run(stream);
      cuda_check(cudaStreamEndCapture(stream, &graph));
      for (matx::index_t row = 0; row < rows; ++row)
        for (matx::index_t column = 0; column < columns; ++column)
          check(output(row, column) == Complex{42, -42}, "Capture changed the output");
      cuda_check(cudaGraphClone(&clone, graph));
      cuda_check(cudaGraphInstantiate(&executable, graph, 0));
      cuda_check(cudaGraphInstantiate(&clone_executable, clone, 0));
      for (int repeat = 1; repeat <= 3; ++repeat) {
        for (matx::index_t row = 0; row < rows; ++row)
          input(row, 0) = Complex{static_cast<T>(repeat + row), static_cast<T>(repeat - row)};
        cuda_check(cudaGraphLaunch(repeat % 2 ? executable : clone_executable, stream));
        cuda_check(cudaStreamSynchronize(stream));
        for (matx::index_t row = 0; row < rows; ++row)
          for (matx::index_t column = 0; column < columns; ++column) {
            const Complex expected = input(row, 0) / static_cast<T>(columns);
            const T error = cuda::std::abs(output(row, column) - expected);
            check(error <= 256 * std::numeric_limits<T>::epsilon() * (repeat + row + 1) / columns,
                  "FFT replay changed numerics");
          }
      }
      // Another FFT may share scratch safely when all uses are explicitly serialized.
      // This is not a qualification of concurrent use or growth while a graph is idle.
      cudaStream_t unrelated{};
      cuda_check(cudaStreamCreateWithFlags(&unrelated, cudaStreamNonBlocking));
      {
        auto other_input = matx::make_tensor<Complex>({rows, columns});
        auto other_output = matx::make_tensor<Complex>({rows, columns});
        cuda_check(cudaMemsetAsync(other_input.Data(), 0, other_input.Bytes(), unrelated));
        (other_output = matx::ifft(other_input)).run(unrelated);
        cuda_check(cudaStreamSynchronize(unrelated));
        cuda_check(cudaGraphLaunch(executable, stream));
        cuda_check(cudaStreamSynchronize(stream));
        for (matx::index_t row = 0; row < rows; ++row)
          for (matx::index_t column = 0; column < columns; ++column)
            check(cuda::std::abs(output(row, column) - input(row, 0) / static_cast<T>(columns)) <=
                      32 * std::numeric_limits<T>::epsilon(),
                  "Serialized unrelated FFT changed replay");
      }
      // Clear this stream's plan cache while the stream remains valid, after graph retirement
      // below. Inspection is diagnostic only. Never launch either graph after cache growth. In
      // pinned MatX, the plan's internal params retain stream=0 even though cufftSetStream uses the
      // requested stream. Inspect that actual scratch key.
      void* before = matx::detail::GetCache().GetStreamAlloc(nullptr, 0);
      const auto before_bytes = matx::GetAllocMap().allocationMap.at(before).size;
      {
        auto larger_input = matx::make_tensor<Complex>({1024, 1009});
        auto larger_output = matx::make_tensor<Complex>({1024, 1009});
        cuda_check(cudaMemsetAsync(larger_input.Data(), 0, larger_input.Bytes(), stream));
        (larger_output = matx::ifft(larger_input)).run(stream);
        cuda_check(cudaStreamSynchronize(stream));
        void* after = matx::detail::GetCache().GetStreamAlloc(nullptr, 0);
        const auto after_bytes = matx::GetAllocMap().allocationMap.at(after).size;
        std::cout << "component_bytes=" << sizeof(T) << " columns=" << columns
                  << " warmed_capture_replay_clone=pass" << " serialized_unrelated_stream=pass"
                  << " larger_fft_replaced_scratch=" << (before != after)
                  << " scratch_bytes_before=" << before_bytes << " after=" << after_bytes;
        std::size_t current{}, total_before{}, total_after{}, peak{};
        matx::matxGetMemoryStats(&current, &total_before, &peak);
        void* grown = matx::detail::GetCache().GetStreamAlloc(nullptr, after_bytes + (2ULL << 20));
        matx::matxGetMemoryStats(&current, &total_after, &peak);
        std::cout << " cache_growth_new_allocation_bytes=" << total_after - total_before
                  << " cache_growth_reused_virtual_address=" << (grown == after) << '\n';
        cuda_check(cudaGraphExecDestroy(clone_executable));
        cuda_check(cudaGraphExecDestroy(executable));
        cuda_check(cudaGraphDestroy(clone));
        cuda_check(cudaGraphDestroy(graph));
      }
      matx::ClearCaches();
      cuda_check(cudaDeviceSynchronize());
      cuda_check(cudaStreamDestroy(unrelated));
    }
    // MatX scratch uses stream-ordered frees; retire it while its stream is valid.
    matx::ClearCaches();
    cuda_check(cudaStreamSynchronize(stream));
    cuda_check(cudaStreamDestroy(stream));
  }

  void inspect_context_partition() {
    // Use the same thread, device and default stream handle in two CUDA contexts.
    // Inspect cache reuse; do not submit a cached FFT plan in the other context.
    CUcontext primary{}, other{};
    check(cuCtxGetCurrent(&primary) == CUDA_SUCCESS && primary, "Missing primary context");
    void* first = matx::detail::GetCache().GetStreamAlloc(nullptr, 4096);
    CUdevice device{};
    check(cuCtxGetDevice(&device) == CUDA_SUCCESS, "Cannot identify current CUDA device");
    check(cuCtxCreate(&other, nullptr, 0, device) == CUDA_SUCCESS, "Cannot create second context");
    void* second = matx::detail::GetCache().GetStreamAlloc(nullptr, 4096);
    check(cuCtxSetCurrent(primary) == CUDA_SUCCESS, "Cannot restore primary context");
    check(cuCtxDestroy(other) == CUDA_SUCCESS, "Cannot retire second context");
    std::cout << "same_device_second_context_reused_scratch=" << (first == second) << '\n';
  }
}  // namespace

int main() {
  try {
    cuda_check(cudaSetDevice(0));
    for (const matx::index_t columns : {8, 10007}) {
      capture_fft<float>(columns);
      capture_fft<double>(columns);
    }
    inspect_context_partition();
    // All graphs, tensor owners and secondary contexts have retired first.
    matx::ClearCachesAndAllocations();
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime_api.h>
#include <dlfcn.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <limits>
#include <map>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "curf/coordinates/fmcw_axes.hpp"
namespace {
  // Instrument one untimed call only. Single-host-thread workloads use a single stream; queued
  // async frees are not device completion, so requested-byte peaks and pool high-water differ.
  bool observing = false;
  std::map<void*, std::size_t> allocations;
  std::size_t requests = 0, live_bytes = 0, peak_bytes = 0;
  cudaMemPool_t observed_pool = nullptr;

  template <typename Function>
  Function native(const char* name) {
    auto address = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
    if (!address) std::abort();
    return address;
  }

  void allocated(void* pointer, std::size_t bytes) {
    if (observing && pointer) {
      allocations.emplace(pointer, bytes);
      ++requests;
      live_bytes += bytes;
      peak_bytes = std::max(peak_bytes, live_bytes);
    }
  }

  void released(void* pointer) {
    if (!observing) return;
    const auto entry = allocations.find(pointer);
    if (entry != allocations.end()) {
      live_bytes -= entry->second;
      allocations.erase(entry);
    }
  }
}  // namespace

extern "C" cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
  using Function = cudaError_t (*)(void**, std::size_t);
  static const auto function = native<Function>("cudaMalloc");
  const auto status = function(pointer, bytes);
  if (status == cudaSuccess) allocated(*pointer, bytes);
  return status;
}

extern "C" cudaError_t cudaMallocAsync(void** pointer, std::size_t bytes, cudaStream_t stream) {
  using Function = cudaError_t (*)(void**, std::size_t, cudaStream_t);
  static const auto function = native<Function>("cudaMallocAsync");
  const auto status = function(pointer, bytes, stream);
  if (status == cudaSuccess) allocated(*pointer, bytes);
  return status;
}

extern "C" cudaError_t cudaMallocFromPoolAsync(void** pointer,
                                               std::size_t bytes,
                                               cudaMemPool_t pool,
                                               cudaStream_t stream) {
  using Function = cudaError_t (*)(void**, std::size_t, cudaMemPool_t, cudaStream_t);
  static const auto function = native<Function>("cudaMallocFromPoolAsync");
  const auto status = function(pointer, bytes, pool, stream);
  if (status == cudaSuccess) {
    allocated(*pointer, bytes);
    if (observing) observed_pool = pool;
  }
  return status;
}

extern "C" cudaError_t cudaFree(void* pointer) {
  static const auto function = native<decltype(&cudaFree)>("cudaFree");
  const auto status = function(pointer);
  if (status == cudaSuccess) released(pointer);
  return status;
}

extern "C" cudaError_t cudaFreeAsync(void* pointer, cudaStream_t stream) {
  static const auto function = native<decltype(&cudaFreeAsync)>("cudaFreeAsync");
  const auto status = function(pointer, stream);
  if (status == cudaSuccess) released(pointer);
  return status;
}

namespace {
  using Clock = std::chrono::steady_clock;

  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }
  template <class T>
  struct Buffer {
    T* data = nullptr;
    explicit Buffer(std::size_t count) {
      check(cudaMallocManaged(reinterpret_cast<void**>(&data), count * sizeof(T)));
      for (std::size_t j = 0; j < count; ++j) data[j] = T{};
    }
    ~Buffer() {
      if (data) cudaFree(data);
    }
  };

  /// @brief Trace one completed call; disable observation before failure/static teardown.
  template <typename Function>
  void observe(Function function, cudaStream_t stream) {
    allocations.clear();
    requests = live_bytes = peak_bytes = 0;
    observed_pool = nullptr;
    observing = true;
    try {
      function();
      check(cudaStreamSynchronize(stream));
    } catch (...) {
      observing = false;
      throw;
    }
    observing = false;
  }

  /// @brief Separate first-call and warmed completion; trace resources outside timed calls.
  template <typename Function, typename Validate>
  void measure(std::string_view name,
               cudaStream_t stream,
               Function function,
               Validate validate,
               bool capture = true) {
    std::vector<double> enqueue, complete;
    for (int iteration = 0; iteration < 10; ++iteration) {
      check(cudaStreamSynchronize(stream));
      const auto start = Clock::now();
      function();
      const auto submitted = Clock::now();
      check(cudaStreamSynchronize(stream));
      const auto end = Clock::now();
      const auto milliseconds = [](auto interval) {
        return std::chrono::duration<double, std::milli>(interval).count();
      };
      if (iteration == 0) {
        std::printf("%.*s,first,%.6f,%.6f\n",
                    static_cast<int>(name.size()),
                    name.data(),
                    milliseconds(submitted - start),
                    milliseconds(end - start));
      } else {
        enqueue.push_back(milliseconds(submitted - start));
        complete.push_back(milliseconds(end - start));
      }
    }
    std::sort(enqueue.begin(), enqueue.end());
    std::sort(complete.begin(), complete.end());
    std::printf("%.*s,warm,%.6f,%.6f,%.6f,%.6f\n",
                static_cast<int>(name.size()),
                name.data(),
                enqueue[4],
                complete[4],
                complete.front(),
                complete.back());
    validate();
    observe(function, stream);
    validate();
    std::uint64_t pool_peak = 0, pool_reserved = 0;
    if (observed_pool) {
      check(cudaMemPoolGetAttribute(observed_pool, cudaMemPoolAttrUsedMemHigh, &pool_peak));
      check(cudaMemPoolGetAttribute(observed_pool,
                                    cudaMemPoolAttrReservedMemCurrent,
                                    &pool_reserved));
    }
    std::printf("%.*s,resources,requests=%zu,requested_peak_bytes=%zu,pool_used_high=%" PRIu64
                ",pool_reserved=%" PRIu64 "\n",
                static_cast<int>(name.size()),
                name.data(),
                requests,
                peak_bytes,
                pool_peak,
                pool_reserved);
    if (capture) {
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t executable = nullptr;
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      function();
      check(cudaStreamEndCapture(stream, &graph));
      check(cudaGraphInstantiate(&executable, graph, 0));
      std::vector<double> replay;
      for (int iteration = 0; iteration < 10; ++iteration) {
        const auto start = Clock::now();
        check(cudaGraphLaunch(executable, stream));
        check(cudaStreamSynchronize(stream));
        const auto end = Clock::now();
        if (iteration)
          replay.push_back(std::chrono::duration<double, std::milli>(end - start).count());
      }
      std::sort(replay.begin(), replay.end());
      validate();
      std::printf("%.*s,graph_complete_ms,%.6f,min_ms=%.6f,max_ms=%.6f\n",
                  static_cast<int>(name.size()),
                  name.data(),
                  replay[4],
                  replay.front(),
                  replay.back());
      check(cudaGraphExecDestroy(executable));
      check(cudaGraphDestroy(graph));
    }
  }

}  // namespace

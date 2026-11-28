// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <matx.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <numbers>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "curf/interop/matx.hpp"
#include "curf/signal/sar_processing.hpp"

namespace {
  using Clock = std::chrono::steady_clock;

  /// @brief Fail the diagnostic instead of reporting a timing for unsuccessful work.
  void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
  }

  /// @brief Own benchmark execution handles, not numerical resources under investigation.
  struct Execution {
    cudaStream_t stream{};
    cudaEvent_t begin{}, end{};

    Execution() {
      check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
      try {
        check(cudaEventCreate(&begin));
        check(cudaEventCreate(&end));
      } catch (...) {
        if (begin) static_cast<void>(cudaEventDestroy(begin));
        static_cast<void>(cudaStreamDestroy(stream));
        throw;
      }
    }

    Execution(const Execution&) = delete;
    Execution& operator=(const Execution&) = delete;

    ~Execution() {
      static_cast<void>(cudaStreamSynchronize(stream));
      // Shared MatX scratch may have been allocated on the default stream.
      matx::ClearCaches();
      static_cast<void>(cudaDeviceSynchronize());
      static_cast<void>(cudaEventDestroy(begin));
      static_cast<void>(cudaEventDestroy(end));
      static_cast<void>(cudaStreamDestroy(stream));
    }
  };

  /// @brief Return the middle warmed observation; first-call measurements remain separate.
  double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
  }

  /// @brief Exercise the public MatX expression route with cuRF's packing and scale convention.
  /// Scratch is allocated per call, like cuRF's path. MatX manages its own FFT plan/workspace.
  template <typename T, typename Input, typename Output>
  void standard_compression(const Input& input, Output& output, cudaStream_t stream) {
    using Complex = cuda::std::complex<T>;
    const auto rows = input.Size(0), n = input.Size(1), k = output.Size(1);
    auto packed = matx::make_tensor<Complex>({rows, k}, matx::MATX_ASYNC_DEVICE_MEMORY, stream);
    const auto pack = [&](const auto& spectrum) {
      if (n == k) {
        (packed = matx::ifftshift1D(spectrum)).run(stream);
      } else {
        const auto high = n - n / 2;
        auto positive = matx::slice(packed, {0, 0}, {rows, high});
        (positive = matx::slice(spectrum, {0, n / 2}, {rows, n})).run(stream);
        auto padding = matx::slice(packed, {0, high}, {rows, k - n / 2});
        (padding = Complex{}).run(stream);
        auto negative = matx::slice(packed, {0, k - n / 2}, {rows, k});
        (negative = matx::slice(spectrum, {0, 0}, {rows, n / 2})).run(stream);
      }
    };
    if (k % 2 == 0) {
      auto weights = matx::make_tensor<Complex>({n}, matx::MATX_ASYNC_DEVICE_MEMORY, stream);
      const auto bins =
          matx::range<0>(cuda::std::array<matx::index_t, 1>{n}, -(n / 2), matx::index_t{1});
      (weights = matx::expj(matx::as_type<T>(bins) * (std::numbers::pi_v<T> / static_cast<T>(k))))
          .run(stream);
      pack(input * matx::clone<2>(weights, {rows, matx::matxKeepDim}));
    } else {
      pack(input);
    }
    // Disable MatX's default inverse normalization and apply cuRF's once-rounded 1/K.
    (packed = matx::ifft(packed, 0, matx::FFTNorm::FORWARD)).run(stream);
    (output = matx::fftshift1D(packed) * static_cast<T>(1.0 / static_cast<double>(k))).run(stream);
  }

  /// @brief Check sampled outputs against the long-double DFT of two spectral impulses.
  /// This oracle does not depend on either implementation's FFT or shift expressions.
  template <typename T, typename Output>
  void verify(Output& output, int n, cudaStream_t stream) {
    const int rows = static_cast<int>(output.Size(0)), k = static_cast<int>(output.Size(1));
    std::vector<cuda::std::complex<T>> host(static_cast<std::size_t>(rows) * k);
    check(cudaMemcpyAsync(host.data(),
                          output.Data(),
                          host.size() * sizeof(host[0]),
                          cudaMemcpyDeviceToHost,
                          stream));
    check(cudaStreamSynchronize(stream));
    for (int row : {0, rows - 1}) {
      for (int column : {0, 1, k / 2, k - 1}) {
        const long double time = column - (k - 1) / 2.0L;
        const long double angle = 2 * std::numbers::pi_v<long double> * time / k;
        const long double re = (row + 1 + 0.5L * std::cos(angle)) / k;
        const long double im = 0.5L * std::sin(angle) / k;
        const auto actual = host[static_cast<std::size_t>(row) * k + column];
        const long double error = std::hypot(actual.real() - re, actual.imag() - im);
        if (error > 256 * std::numeric_limits<T>::epsilon() * (row + 2) / k)
          throw std::runtime_error("Independent compression DFT check failed");
      }
    }
    if (n < 3)
      throw std::runtime_error("The two-impulse fixture requires at least three input bins");
  }

  /// @brief Separate first use, warmed host/wall/device intervals and MatX allocator observations.
  /// MatX counters exclude cuRF's private pool and cuFFT-internal allocations.
  template <typename Call>
  void measure(const char* route,
               int bits,
               int rows,
               int n,
               int k,
               bool padded,
               Execution& execution,
               Call call) {
    std::vector<double> host, wall, gpu;
    std::size_t current{}, total_before{}, peak{}, total_after{};
    matx::matxGetMemoryStats(&current, &total_before, &peak);
    const auto retained_before = current;
    for (int repeat = 0; repeat < 8; ++repeat) {
      check(cudaStreamSynchronize(execution.stream));
      check(cudaEventRecord(execution.begin, execution.stream));
      const auto a = Clock::now();
      call();
      const auto b = Clock::now();
      check(cudaEventRecord(execution.end, execution.stream));
      check(cudaEventSynchronize(execution.end));
      const auto c = Clock::now();
      float elapsed{};
      check(cudaEventElapsedTime(&elapsed, execution.begin, execution.end));
      const double h = std::chrono::duration<double, std::micro>(b - a).count();
      const double w = std::chrono::duration<double, std::micro>(c - a).count();
      if (repeat == 0) {
        std::cout << route << ',' << bits << ',' << rows << ',' << n << ',' << k << ',' << padded
                  << ",first," << h << ',' << w << ',' << elapsed * 1000 << '\n';
      } else {
        host.push_back(h);
        wall.push_back(w);
        gpu.push_back(elapsed * 1000);
      }
    }
    matx::matxGetMemoryStats(&current, &total_after, &peak);
    std::cout << route << ',' << bits << ',' << rows << ',' << n << ',' << k << ',' << padded
              << ",warm," << median(host) << ',' << median(wall) << ',' << median(gpu) << '\n';
    std::cerr << route << " bits=" << bits << " rows=" << rows << " n=" << n << " k=" << k
              << " padded=" << padded
              << " matx_cumulative_allocation_delta=" << total_after - total_before
              << " matx_retained_before=" << retained_before << " matx_retained_after=" << current
              << '\n';
  }

  /// @brief Use identical payloads and physical strides, alternating which route is timed first.
  template <typename T>
  void scenario(int rows, int n, int k, bool padded, bool reverse, std::string_view route) {
    Execution execution;
    using Complex = cuda::std::complex<T>;
    auto storage = matx::make_tensor<Complex>({rows, n + (padded ? 7 : 0)});
    auto input = matx::slice(storage, {0, 0}, {rows, n});
    auto output = matx::make_tensor<Complex>({rows, k});
    check(cudaMemset(storage.Data(), 0, storage.Bytes()));
    // Finish default-stream initialization before writing managed inputs on the host.
    check(cudaStreamSynchronize(nullptr));
    for (int row = 0; row < rows; ++row) {
      storage(row, n / 2) = Complex{static_cast<T>(row + 1), 0};
      storage(row, n / 2 + 1) = Complex{T{0.5}, 0};
    }
    const auto standard = [&] { standard_compression<T>(input, output, execution.stream); };
    const auto library = [&] {
      curf::signal::sar_range_compress<T>(input,
                                          output,
                                          curf::signal::WindowSpec{},
                                          k,
                                          curf::signal::FftNormalization::backward,
                                          execution.stream);
    };
    const auto run = [&](bool matx) {
      if ((matx && route == "curf") ||
          (!matx && (route == "matx" || route == "matx-retained-pool")))
        return;
      const auto call = [&] {
        if (matx)
          standard();
        else
          library();
      };
      measure(matx ? (route == "matx-retained-pool" ? "matx-retained-pool" : "matx") : "curf",
              sizeof(T) * 8,
              rows,
              n,
              k,
              padded,
              execution,
              call);
      verify<T>(output, n, execution.stream);
    };
    run(!reverse);
    run(reverse);
    check(cudaStreamSynchronize(execution.stream));
  }
}  // namespace

/// @brief Emit local CSV timings; optionally isolate a route for profiler allocation attribution.
int main(int argc, char** argv) {
  try {
    const std::string_view route = argc > 1 ? argv[1] : "both";
    if (route != "both" && route != "matx" && route != "curf" && route != "matx-retained-pool")
      throw std::invalid_argument(
          "Usage: compression_resources [both|matx|curf|matx-retained-pool]");
    // CUDA's ordinary default-pool retention policy is an experimental control, not a cache
    // replacement. This process-local mode exits after the diagnostic; cuRF is unchanged.
    if (route == "matx-retained-pool") {
      cudaMemPool_t pool{};
      check(cudaDeviceGetDefaultMemPool(&pool, 0));
      std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
      check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
    std::cout << "route,bits,rows,n,k,padded,phase,enqueue_us,complete_us,event_us\n";
    for (bool reverse : {false, true}) {
      for (const auto shape : {std::array{3, 8, 8},
                               std::array{3, 10007, 10007},
                               std::array{512, 4096, 4097},
                               std::array{2048, 4096, 4096},
                               std::array{512, 23999, 32769}}) {
        for (bool padded : {false, true}) {
          scenario<float>(shape[0], shape[1], shape[2], padded, reverse, route);
          scenario<double>(shape[0], shape[1], shape[2], padded, reverse, route);
        }
      }
    }
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

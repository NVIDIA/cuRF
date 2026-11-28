// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "curf/features.h"
#include "curf/signal/accumulator.hpp"
#include "curf/signal/autofocus.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/window.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  // Instrument one untimed call only. Single-host-thread workloads use a single stream; queued
  // async frees are not device completion, so requested-byte peaks and pool high-water differ.
  bool observing = false;
  std::map<void*, std::size_t> allocations;
  std::size_t requests = 0, live_bytes = 0, peak_bytes = 0;
  // Each workload uses one processing context and its context-owned scratch pool.
  cudaMemPool_t observed_pool = nullptr;
  std::uint64_t pool_used_before = 0;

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
    observed_pool = pool;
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
  using namespace curf_test;  // NOLINT(build/namespaces)
  using Clock = std::chrono::steady_clock;
  using Backend = curf::signal::BackprojectionBackend;

  /// @brief Trace one completed call; disable observation before failure/static teardown.
  template <typename Function>
  void observe(Function function, cudaStream_t stream) {
    allocations.clear();
    requests = live_bytes = peak_bytes = 0;
    pool_used_before = 0;
    if (observed_pool) {
      std::uint64_t reset = 0;
      check(
          cudaMemPoolGetAttribute(observed_pool, cudaMemPoolAttrUsedMemCurrent, &pool_used_before));
      check(cudaMemPoolSetAttribute(observed_pool, cudaMemPoolAttrUsedMemHigh, &reset));
    }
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

  void report_resources(std::string_view name, const char* phase) {
    std::uint64_t pool_peak = 0, pool_used = 0, pool_reserved = 0;
    if (observed_pool) {
      check(cudaMemPoolGetAttribute(observed_pool, cudaMemPoolAttrUsedMemHigh, &pool_peak));
      check(cudaMemPoolGetAttribute(observed_pool, cudaMemPoolAttrUsedMemCurrent, &pool_used));
      check(cudaMemPoolGetAttribute(observed_pool,
                                    cudaMemPoolAttrReservedMemCurrent,
                                    &pool_reserved));
    }
    std::printf(
        "%.*s,%s,requests=%zu,requested_peak_bytes=%zu,requested_live_bytes=%zu,"
        "pool_used_before=%" PRIu64 ",pool_used_high=%" PRIu64 ",pool_used_after=%" PRIu64
        ",pool_reserved=%" PRIu64 "\n",
        static_cast<int>(name.size()),
        name.data(),
        phase,
        requests,
        peak_bytes,
        live_bytes,
        pool_used_before,
        pool_peak,
        pool_used,
        pool_reserved);
  }

  // Preparation latency includes a completion wait. Trace a separate preparation.
  template <typename Function, typename Retire>
  void measure_preparation(std::string_view name,
                           const char* phase,
                           cudaStream_t stream,
                           Function function,
                           Retire retire) {
    check(cudaStreamSynchronize(stream));
    const auto start = Clock::now();
    function();
    check(cudaStreamSynchronize(stream));
    std::printf("%.*s,prepare,%s,%.6f\n",
                static_cast<int>(name.size()),
                name.data(),
                phase,
                std::chrono::duration<double, std::milli>(Clock::now() - start).count());
    retire();
    check(cudaStreamSynchronize(stream));
    observe(function, stream);
    report_resources(name, (std::string("prepare_resources,") + phase).c_str());
  }

  /// @brief Separate first-call and warmed completion; trace resources outside timed calls.
  template <typename Function, typename Validate, typename Prepare = void (*)()>
  void measure(
      std::string_view name,
      cudaStream_t stream,
      Function function,
      Validate validate,
      Prepare prepare = [] {}) {
    std::vector<double> enqueue, complete;
    for (int iteration = 0; iteration < 10; ++iteration) {
      prepare();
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
    prepare();
    check(cudaStreamSynchronize(stream));
    observe(function, stream);
    validate();
    report_resources(name, "resources");
  }

  struct RecordedGraph {
    cudaGraph_t graph{};
    cudaGraphExec_t executable{};

    ~RecordedGraph() {
      if (executable) static_cast<void>(cudaGraphExecDestroy(executable));
      if (graph) static_cast<void>(cudaGraphDestroy(graph));
    }
  };

  template <typename Function, typename Validate, typename Clear, typename Retire>
  void measure_replay(std::string_view name,
                      cudaStream_t stream,
                      Function function,
                      Validate validate,
                      Clear clear,
                      Retire retire) {
    function();
    check(cudaStreamSynchronize(stream));
    validate();
    clear();
    std::optional<RecordedGraph> replay;
    const auto capture = [&] {
      replay.emplace();
      check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
      try {
        function();
      } catch (...) {
        static_cast<void>(cudaStreamEndCapture(stream, &replay->graph));
        throw;
      }
      check(cudaStreamEndCapture(stream, &replay->graph));
      check(cudaGraphInstantiate(&replay->executable, replay->graph, 0));
    };
    measure_preparation(name, "capture", stream, capture, [&] {
      replay.reset();
      retire();
    });
    measure(name, stream, [&] { check(cudaGraphLaunch(replay->executable, stream)); }, validate);
  }

  /// @brief Repeated source-faithful formation with a nonzero field and independently known centre.
  void formation(std::string_view name, cudaStream_t stream) {
    constexpr int pulses = 512, bins = 1025, side = 256;
    constexpr double spacing = 1, frequency = 9.6e9;
    const bool weighted = name == "retained-subtract";
    const bool subtract = weighted || name == "retained-subtract-unit";
    const bool explicit_tx_rx = name == "txrx-direct" || name == "txrx-anchored";
    const bool replay = name == "formation-replay" || name == "retained-replay";
    const double origin = name.ends_with("-shifted") ? -511.875 : -512;
    Buffer<std::complex<float>> profiles(pulses * bins), image(side * side);
    Buffer<double> positions(pulses * 3), references(pulses * 3);
    Buffer<double> receivers(explicit_tx_rx ? pulses * 3 : 0);
    Buffer<float> weights(weighted ? pulses : 0);
    for (int p = 0; p < pulses; ++p) {
      positions[3 * p] = -500 + 1000.0 * p / (pulses - 1);
      positions[3 * p + 1] = 10000;
      positions[3 * p + 2] = 5000;
      if (explicit_tx_rx) {
        receivers[3 * p] = positions[3 * p] + 125;
        receivers[3 * p + 1] = positions[3 * p + 1];
        receivers[3 * p + 2] = positions[3 * p + 2];
      }
      if (weighted) weights[p] = .5f;
    }
    std::fill_n(profiles.data, profiles.size, std::complex<float>{1, 0});
    const auto input = matrix(profiles, pulses, bins, bins, 1);
    const auto antenna = matrix(positions, pulses, 3, 3, 1);
    const auto reference = matrix(references, pulses, 3, 3, 1);
    const auto output = matrix(image, side, side, side, 1);
    const curf::coordinates::ImageGrid grid(frame(),
                                            {-32, -32, 0},
                                            {0, .25, 0},
                                            {.25, 0, 0},
                                            side,
                                            side);
    Backend backend = Backend::block_taylor_fast;
    if (name == "scalar" || name == "retained-scalar") backend = Backend::direct_fp32;
    if (name == "direct-fp64") backend = Backend::direct_fp64;
    if (name == "direct-fp64-lut") backend = Backend::direct_fp64_phase_lut;
    if (name == "experimental-fused") backend = Backend::block_taylor_expanded_fused;
    if (name == "experimental-vectorized")
      backend = Backend::block_taylor_expanded_fused_phase_lut_vectorized;
    const auto validate = [&] {
      const std::complex<float> expected{subtract ? 0.0f : static_cast<float>(pulses), 0};
      require(std::abs(image[(side / 2) * side + side / 2] - expected) <
                  (backend == Backend::direct_fp32 ? .2f : .01f) * pulses,
              "Formation benchmark lost the independent coherent centre");
    };

    const auto clear_image = [&] {
      // Discard the warm-up output so validation observes the replay result.
      std::fill_n(image.data, image.size, std::complex<float>{});
    };

    if (explicit_tx_rx) {
      const auto receiver = matrix(receivers, pulses, 3, 3, 1);
      const bool anchored = name == "txrx-anchored";
      const curf_backprojection_config config{CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                              anchored
                                                  ? CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64
                                                  : CURF_BACKPROJECTION_DIRECT_FP64,
                                              anchored ? 10000.0 : 0.0};
      measure(
          name,
          stream,
          [&] {
            curf_error error = CURF_ERROR_INIT;
            const auto status = curf_backproject_configured(&input.dl_tensor(),
                                                            &antenna.dl_tensor(),
                                                            &receiver.dl_tensor(),
                                                            &reference.dl_tensor(),
                                                            nullptr,
                                                            &grid.c_record(),
                                                            &output.dl_tensor(),
                                                            spacing,
                                                            origin,
                                                            frequency,
                                                            &config,
                                                            stream,
                                                            &error);
            c_success(status, error);
          },
          validate);
    } else if (name.starts_with("retained")) {
      std::optional<curf::signal::BackprojectionAccumulator<float, double>> owner;
      measure_preparation(
          name,
          "owner",
          stream,
          [&] { owner.emplace(grid, backend, stream); },
          [&] {
            owner->close();
            owner.reset();
          });
      const auto snapshot = [&] {
        owner->copy_image(output.dl_tensor(), stream);
        check(cudaStreamSynchronize(stream));
        validate();
      };
      const auto add = [&] {
        owner->reset(stream);
        owner->add_pulses(input.dl_tensor(),
                          antenna.dl_tensor(),
                          reference.dl_tensor(),
                          spacing,
                          origin,
                          frequency,
                          stream);
      };
      if (weighted) {
        const auto weight = vector_view(weights, pulses);
        measure(
            name,
            stream,
            [&] {
              owner->subtract_pulses(input.dl_tensor(),
                                     antenna.dl_tensor(),
                                     reference.dl_tensor(),
                                     spacing,
                                     origin,
                                     frequency,
                                     weight.dl_tensor(),
                                     stream);
            },
            snapshot,
            [&] {
              owner->reset(stream);
              owner->add_pulses(input.dl_tensor(),
                                antenna.dl_tensor(),
                                reference.dl_tensor(),
                                spacing,
                                origin,
                                frequency,
                                weight.dl_tensor(),
                                stream);
            });
      } else if (subtract) {
        measure(
            name,
            stream,
            [&] {
              owner->subtract_pulses(input.dl_tensor(),
                                     antenna.dl_tensor(),
                                     reference.dl_tensor(),
                                     spacing,
                                     origin,
                                     frequency,
                                     stream);
            },
            snapshot,
            add);
      } else if (replay) {
        measure_replay(
            name,
            stream,
            [&] {
              add();
              owner->copy_image(output.dl_tensor(), stream);
            },
            validate,
            clear_image,
            [&] { owner->wait_for_graph_retirement(); });
        owner->wait_for_graph_retirement();
      } else {
        measure(name, stream, add, snapshot);
      }
      owner->close();
    } else {
      const auto form = [&] {
        curf::signal::backproject<float, double>(input.dl_tensor(),
                                                 antenna.dl_tensor(),
                                                 reference.dl_tensor(),
                                                 grid,
                                                 output.dl_tensor(),
                                                 spacing,
                                                 origin,
                                                 frequency,
                                                 backend,
                                                 stream);
      };
      if (replay) {
        measure_replay(name, stream, form, validate, clear_image, [] {});
      } else {
        measure(name, stream, form, validate);
      }
    }
  }

  /// @brief Real-selection compression dimensions with an analytical two-impulse output check.
  void compression(cudaStream_t stream, bool retained_pool) {
    constexpr int rows = 512, samples = 23999, bins = 32769;
    Buffer<std::complex<float>> input(rows * samples), output(rows * bins);
    for (int row = 0; row < rows; ++row) {
      input[row * samples + samples / 2] = {static_cast<float>(row + 1), 0};
      input[row * samples + samples / 2 + 1] = {.5f, 0};
    }
    const auto source = matrix(input, rows, samples, samples, 1);
    const auto destination = matrix(output, rows, bins, bins, 1);
    const auto operation = [&] {
      curf::signal::sar_range_compress<float>(source.dl_tensor(),
                                              destination.dl_tensor(),
                                              curf::signal::WindowSpec{},
                                              bins,
                                              curf::signal::FftNormalization::backward,
                                              stream);
    };
    if (retained_pool) {
      // Diagnostic process only: observe this library's pool; no public API or default is changed.
      observe(operation, stream);
      require(observed_pool != nullptr, "Compression did not expose a private pool allocation");
      std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
      check(cudaMemPoolSetAttribute(observed_pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
    measure(retained_pool ? "compression-retained-pool" : "compression", stream, operation, [&] {
      for (int row : {0, rows - 1})
        for (int bin : {0, bins / 2, bins - 1}) {
          const int shifted = (bin + (bins + 1) / 2) % bins;
          const auto expected = (std::complex<double>{static_cast<double>(row + 1), 0} +
                                 std::polar(.5, 2 * std::numbers::pi * shifted / bins)) /
                                static_cast<double>(bins);
          require(std::abs(static_cast<std::complex<double>>(output[row * bins + bin]) - expected) <
                      1e-6,
                  "Compression benchmark disagreed with the two-impulse DFT");
        }
    });
  }

  /// @brief Common phase-error point rows at the example's 128x512 auxiliary image dimensions.
  void autofocus(cudaStream_t stream) {
    constexpr int rows = 128, azimuth = 512;
    Buffer<std::complex<float>> image(rows * azimuth);
    Buffer<float> phase(azimuth);
    Buffer<std::int32_t> accepted(1);
    std::vector<std::complex<double>> point(azimuth);
    for (int az = 0; az < azimuth; ++az)
      for (int k = 0; k < azimuth; ++k) {
        const int q = ((azimuth - 1) / 2 - k + azimuth) % azimuth;
        const double error = .6 * std::cos(2 * std::numbers::pi * q / azimuth);
        point[az] += std::polar(1.0 / azimuth, 2 * std::numbers::pi * k * az / azimuth + error);
      }
    for (int row = 0; row < rows; ++row)
      for (int az = 0; az < azimuth; ++az)
        image[row * azimuth + az] = static_cast<std::complex<float>>(
            (1 + row * .01) * point[(az - (3 + 7 * row) % azimuth + azimuth) % azimuth]);
    const auto input = matrix(image, rows, azimuth, azimuth, 1);
    const auto output = vector_view(phase, azimuth);
    const auto count = vector_view(accepted, 1);
    measure(
        "pga",
        stream,
        [&] {
          curf::signal::pga_autofocus<float>(input.dl_tensor(),
                                             nullptr,
                                             &output.dl_tensor(),
                                             nullptr,
                                             nullptr,
                                             &count.dl_tensor(),
                                             1,
                                             5,
                                             .5,
                                             64,
                                             std::numeric_limits<double>::infinity(),
                                             stream);
        },
        [&] {
          require(accepted[0] > 0, "PGA benchmark did not perform accepted correction work");
          for (int az = 0; az < azimuth; ++az)
            require(std::isfinite(phase[az]), "PGA benchmark produced nonfinite phase");
        });
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument(
          "Choose formation, scalar, direct-fp64, direct-fp64-lut, formation-shifted, "
          "formation-replay, retained, retained-shifted, retained-scalar, retained-replay, "
          "retained-subtract, retained-subtract-unit, txrx-direct, txrx-anchored, "
          "experimental-fused, experimental-vectorized, pga, compression or "
          "compression-retained-pool");
    Stream stream;
    const std::string_view name(argv[1]);
    if (name == "compression" || name == "compression-retained-pool")
      compression(stream.value, name == "compression-retained-pool");
    else if (name == "pga")
      autofocus(stream.value);
    else {
      constexpr std::array<std::string_view, 14> standard{"formation",
                                                          "scalar",
                                                          "direct-fp64",
                                                          "direct-fp64-lut",
                                                          "formation-shifted",
                                                          "formation-replay",
                                                          "retained",
                                                          "retained-shifted",
                                                          "retained-scalar",
                                                          "retained-replay",
                                                          "retained-subtract",
                                                          "retained-subtract-unit",
                                                          "txrx-direct",
                                                          "txrx-anchored"};
      if (std::find(standard.begin(), standard.end(), name) != standard.end()) {
        formation(name, stream.value);
      } else if (name == "experimental-fused" || name == "experimental-vectorized") {
        require(CURF_HAS_EXPERIMENTAL_BACKPROJECTION,
                "Experimental workload requires CURF_BUILD_EXPERIMENTAL_BACKPROJECTION=ON");
        formation(name, stream.value);
      } else {
        throw std::invalid_argument("Unknown resource workload");
      }
    }
    return 0;
  } catch (const std::exception& failure) {
    std::fprintf(stderr, "%s\n", failure.what());
    return 1;
  }
}

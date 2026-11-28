// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <cufftXt.h>
#include <dlfcn.h>

#include <atomic>
#include <cmath>
#include <complex>
#include <cstddef>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "curf/signal/accumulator.hpp"
#include "curf/signal/autofocus.hpp"
#include "curf/signal/sar_processing.hpp"
#include "curf/signal/window.hpp"
#include "tests/processing/sar_test_support.hpp"

namespace {
  std::atomic<int> fail_attribute{1}, fail_event{0}, fail_fft_create{0};
  std::atomic<int> plans_created{0}, fft_modes{0};
  std::atomic<std::size_t> pool_allocations{0};
  std::atomic<bool> observe_pga{false}, overwrote_accepted{false};
  std::atomic<void*> accepted_image{nullptr};
  std::atomic<int> candidates{0}, inplace_candidates{0}, pga_image_allocations{0};
  std::atomic<std::size_t> pga_image_bytes{0};

  /// @brief Resolve the actual shared native entry point; injection never touches device state.
  template <typename Function>
  Function original(const char* name) {
    auto result = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
    if (!result) throw std::runtime_error("Cannot resolve CUDA fault-injection target");
    return result;
  }
}  // namespace

/// @brief Fail pool configuration once, after creation succeeded, then permit a real retry.
extern "C" cudaError_t cudaMemPoolSetAttribute(cudaMemPool_t pool,
                                               cudaMemPoolAttr attribute,
                                               void* value) {
  if (fail_attribute.exchange(0)) return cudaErrorInvalidValue;
  static const auto function =
      original<decltype(&cudaMemPoolSetAttribute)>("cudaMemPoolSetAttribute");
  return function(pool, attribute, value);
}

/// @brief Model recoverable completion-recording failure without a fatal GPU error.
extern "C" cudaError_t cudaEventRecord(cudaEvent_t event, cudaStream_t stream) {
  if (fail_event.load() > 0 && fail_event.fetch_sub(1) > 0) return cudaErrorInvalidResourceHandle;
  static const auto function = original<decltype(&cudaEventRecord)>("cudaEventRecord");
  return function(event, stream);
}

/// @brief Refuse one native FFT acquisition before any handle exists, then allow retry.
extern "C" cufftResult cufftCreate(cufftHandle* plan) {
  if (fail_fft_create.exchange(0)) return CUFFT_ALLOC_FAILED;
  static const auto create = original<decltype(&cufftCreate)>("cufftCreate");
  const auto status = create(plan);
  if (status == CUFFT_SUCCESS) ++plans_created;
  return status;
}

/// @brief Observe whether the public PGA workflow executes both aliasing modes with one plan.
extern "C" cufftResult cufftXtExec(cufftHandle plan, void* input, void* output, int direction) {
  fft_modes.fetch_or(input == output ? 1 : 2);
  if (observe_pga) {
    if (direction == CUFFT_FORWARD && input != output) {
      accepted_image = input;
    } else if (direction == CUFFT_INVERSE) {
      ++candidates;
      if (input == output) ++inplace_candidates;
      if (output == accepted_image) overwrote_accepted = true;
    }
  }
  static const auto execute = original<decltype(&cufftXtExec)>("cufftXtExec");
  return execute(plan, input, output, direction);
}

/// @brief Observe MatX image allocations without changing their ownership or allocator.
extern "C" cudaError_t cudaMalloc(void** pointer, std::size_t bytes) {
  using Allocate = cudaError_t (*)(void**, std::size_t);
  static const auto allocate = original<Allocate>("cudaMalloc");
  const auto status = allocate(pointer, bytes);
  if (status == cudaSuccess && observe_pga && bytes == pga_image_bytes) ++pga_image_allocations;
  return status;
}

/// @brief Count real stream-ordered allocations without substituting an allocator.
extern "C" cudaError_t cudaMallocFromPoolAsync(void** pointer,
                                               std::size_t bytes,
                                               cudaMemPool_t pool,
                                               cudaStream_t stream) {
  using Allocate = cudaError_t (*)(void**, std::size_t, cudaMemPool_t, cudaStream_t);
  static const auto allocate = original<Allocate>("cudaMallocFromPoolAsync");
  const auto status = allocate(pointer, bytes, pool, stream);
  if (status == cudaSuccess) ++pool_allocations;
  return status;
}

namespace {
  /// @brief Compare direct, staged and retained images while observing their actual allocations.
  void image_storage() {
    using namespace curf_test;  // NOLINT(build/namespaces)
    using Backend = curf::signal::BackprojectionBackend;
    constexpr int pulses = 3, bins = 65, rows = 17, columns = 19, stride = 2 * columns + 3;
    Stream stream;
    Buffer<std::complex<float>> profiles(pulses * bins), compact(rows * columns + 2),
        padded(rows * stride + 2), snapshot(rows * columns + 2);
    Buffer<double> positions(pulses * 3), references(pulses * 3);
    for (int pulse = 0; pulse < pulses; ++pulse) {
      positions[pulse * 3] = -3 + 3 * pulse;
      positions[pulse * 3 + 1] = 10000;
      positions[pulse * 3 + 2] = 5000;
      for (int bin = 0; bin < bins; ++bin)
        profiles[pulse * bins + bin] = {1 + 0.01f * bin, 0.02f * pulse};
    }
    const auto input = matrix(profiles, pulses, bins, bins, 1);
    const auto antenna = matrix(positions, pulses, 3, 3, 1);
    const auto reference = matrix(references, pulses, 3, 3, 1);
    // An eight-byte offset admits the public complex64 alignment without assuming sixteen bytes.
    const auto direct = matrix(compact, rows, columns, columns, 1, 1);
    const auto staged = matrix(padded, rows, columns, stride, 2, 1);
    const auto observed = matrix(snapshot, rows, columns, columns, 1, 1);
    const curf::coordinates::ImageGrid grid(frame(),
                                            {-1, -1, 0},
                                            {0, .125, 0},
                                            {.25, 0, 0},
                                            rows,
                                            columns);
    constexpr std::complex<float> sentinel{42, -17};

    struct PreparationCase {
      Backend backend;
      std::size_t allocations;
    };

    // Both layouts use the same reference scratch and optional phase LUT.
    for (const auto [backend, allocations] : {PreparationCase{Backend::direct_fp32, 1},
                                              PreparationCase{Backend::direct_mixed, 1},
                                              PreparationCase{Backend::direct_fp64_phase_lut, 2},
                                              PreparationCase{Backend::block_taylor_fast, 2}}) {
      for (std::size_t i = 0; i < compact.size; ++i) compact[i] = sentinel;
      for (std::size_t i = 0; i < padded.size; ++i) padded[i] = sentinel;
      const auto form = [&](const DLTensor& image) {
        const auto before = pool_allocations.load();
        curf::signal::backproject<float, double>(input.dl_tensor(),
                                                 antenna.dl_tensor(),
                                                 reference.dl_tensor(),
                                                 grid,
                                                 image,
                                                 1,
                                                 -32,
                                                 1e6,
                                                 backend,
                                                 stream.value);
        check(cudaStreamSynchronize(stream.value));
        return pool_allocations.load() - before;
      };
      const auto direct_allocations = form(direct.dl_tensor());
      const auto staged_allocations = form(staged.dl_tensor());
      require(direct_allocations == allocations,
              "Backprojection prepared unused or duplicate geometry buffers");
      require(staged_allocations == direct_allocations,
              "Compact float image still allocates a redundant accumulation buffer");
      for (int row = 0; row < rows; ++row)
        for (int column = 0; column < columns; ++column)
          require(compact[1 + row * columns + column] == padded[1 + row * stride + 2 * column],
                  "Direct float image disagreed with staged source arithmetic");
      require(compact[0] == sentinel && compact[compact.size - 1] == sentinel,
              "Direct image changed guard storage");
      for (std::size_t i = 0; i < padded.size; ++i) {
        const auto offset = i ? i - 1 : padded.size;
        if (offset / stride >= rows || offset % stride >= 2 * columns || offset % stride % 2)
          require(padded[i] == sentinel, "Staged image changed padding/guard storage");
      }
      curf::signal::BackprojectionAccumulator<float, double> owner(grid, backend, stream.value);
      const auto before = pool_allocations.load();
      owner.add_pulses(input.dl_tensor(),
                       antenna.dl_tensor(),
                       reference.dl_tensor(),
                       1,
                       -32,
                       1e6,
                       stream.value);
      const auto retained_allocations = pool_allocations.load() - before;
      owner.copy_image(observed.dl_tensor(), stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(retained_allocations == direct_allocations,
              "Retained image allocated additional accumulation staging");
      for (int pixel = 0; pixel < rows * columns; ++pixel)
        require(snapshot[1 + pixel] == compact[1 + pixel],
                "Retained/direct float arithmetic changed");
      owner.close();
      std::cout << "Image storage backend=" << static_cast<unsigned>(backend)
                << " direct_allocations=" << direct_allocations
                << " staged_allocations=" << staged_allocations
                << " retained_allocations=" << retained_allocations << '\n';
    }
  }
}  // namespace

int main() {
  try {
    using namespace curf_test;  // NOLINT(build/namespaces)
    Stream stream;
    Buffer<double> values(33);
    const auto output = vector_view(values, 33);
    const curf::signal::WindowSpec spec(curf::signal::WindowType::taylor);
    const auto generate = [&] {
      curf::signal::generate_window<double>(output.dl_tensor(), spec, stream.value);
    };
    bool refused = false;
    try {
      generate();
    } catch (const curf::Error& error) {
      refused = error.status() == CURF_ERROR_CUDA &&
                error.diagnostic().native_code == cudaErrorInvalidValue;
    }
    require(refused, "Pool-attribute failure lost native diagnostics");
    fail_event = 2;
    refused = false;
    try {
      generate();
    } catch (const curf::Error& error) {
      refused = error.status() == CURF_ERROR_CUDA;
    }
    require(refused, "Completion-record failure was not reported");
    check(cudaStreamSynchronize(stream.value));
    generate();
    check(cudaStreamSynchronize(stream.value));
    long double sum = 0;
    for (std::size_t i = 0; i < values.size; ++i) {
      require(std::isfinite(values[i]), "Recovered coefficient cache published invalid values");
      sum += values[i];
    }
    require(std::abs(sum - 33) < 1e-11L, "Recovered coefficients lost coherent gain");
    Buffer<std::complex<float>> profiles(5), snapshot(1);
    Buffer<double> positions(3), references(3);
    for (int i = 0; i < 5; ++i) profiles[i] = {1, 0};
    positions[0] = 100;
    positions[1] = positions[2] = 0;
    references[0] = references[1] = references[2] = 0;
    const auto input = matrix(profiles, 1, 5, 5, 1);
    const auto antenna = matrix(positions, 1, 3, 3, 1);
    const auto reference = matrix(references, 1, 3, 3, 1);
    const auto image = matrix(snapshot, 1, 1, 1, 1);
    const curf::coordinates::ImageGrid grid(frame(), {0, 0, 0}, {1, 0, 0}, {0, 1, 0}, 1, 1);
    using namespace curf::signal;
    for (const auto model :
         {BackprojectionModel::effective_center, BackprojectionModel::explicit_tx_rx}) {
      BackprojectionAccumulator<float> owner(grid,
                                             {model, BackprojectionBackend::direct_fp64},
                                             stream.value);
      const auto add = [&] {
        const curf::TensorInput rx = model == BackprojectionModel::explicit_tx_rx
                                         ? curf::TensorInput(antenna.dl_tensor())
                                         : curf::TensorInput(nullptr);
        owner.add_pulses(input.dl_tensor(),
                         antenna.dl_tensor(),
                         rx,
                         reference.dl_tensor(),
                         1,
                         -2,
                         1e6,
                         stream.value);
      };
      check(cudaStreamSynchronize(stream.value));
      fail_event = 2;
      refused = false;
      try {
        add();
      } catch (const curf::Error& error) {
        refused = error.status() == CURF_ERROR_CUDA;
      }
      require(refused, "Partial accumulator submission did not report the injected error");
      check(cudaStreamSynchronize(stream.value));
      // A failed add can have changed the image. Reset recovers the numerical state.
      owner.reset(stream.value);
      owner.copy_image(image.dl_tensor(), stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(snapshot[0] == std::complex<float>{}, "Reset did not clear partial image state");
      add();
      owner.copy_image(image.dl_tensor(), stream.value);
      check(cudaStreamSynchronize(stream.value));
      require(std::abs(snapshot[0] - std::complex<float>{1, 0}) < 1e-6f,
              "Accumulator could not be reused after reset");
      owner.close();
    }

    // Native acquisition failure must preserve its error domain/code and leave no cached plan.
    Buffer<std::complex<float>> spectrum(17), compressed(17);
    for (std::size_t i = 0; i < spectrum.size; ++i) spectrum[i] = {};
    spectrum[8] = {17, 0};
    const auto frequency = matrix(spectrum, 1, 17, 17, 1);
    const auto range = matrix(compressed, 1, 17, 17, 1);
    const auto compress = [&] {
      curf::signal::sar_range_compress<float>(frequency.dl_tensor(),
                                              range.dl_tensor(),
                                              stream.value);
    };
    fail_fft_create = 1;
    refused = false;
    try {
      compress();
    } catch (const curf::Error& error) {
      refused = error.status() == CURF_ERROR_OUT_OF_MEMORY &&
                error.diagnostic().domain == CURF_ERROR_DOMAIN_CUFFT &&
                error.diagnostic().native_code == CUFFT_ALLOC_FAILED;
    }
    require(refused, "FFT acquisition failure lost its native error contract");
    compress();
    check(cudaStreamSynchronize(stream.value));
    for (std::size_t i = 0; i < compressed.size; ++i)
      require(std::abs(compressed[i] - std::complex<float>{1, 0}) < 1e-6f,
              "FFT acquisition retry did not form the independent DC profile");
    // A defocused point-target image exercises PGA's in-place and out-of-place complex FFTs.
    // Count actual native resources; independent phase/focus budgets live in test_autofocus.cpp.
    constexpr int ranges = 5, azimuth = 64;
    Buffer<std::complex<float>> defocused(ranges * azimuth);
    Buffer<float> phase(azimuth);
    for (int row = 0; row < ranges; ++row) {
      for (int az = 0; az < azimuth; ++az) {
        Z pixel{};
        for (int k = 0; k < azimuth; ++k) {
          const int q = ((azimuth - 1) / 2 - k + azimuth) % azimuth;
          const L error = 2 * std::cos(2 * pi * q / azimuth + pi / 4);
          pixel += polar(2 * pi * k * (az - 3 - 7 * row) / azimuth + error);
        }
        pixel *= static_cast<L>(row + 1) / azimuth;
        defocused[row * azimuth + az] = {static_cast<float>(pixel.real()),
                                         static_cast<float>(pixel.imag())};
      }
    }
    const auto dirty = matrix(defocused, ranges, azimuth, azimuth, 1);
    const auto estimate = vector_view(phase, azimuth);
    const auto plans_before = plans_created.load();
    fft_modes = 0;
    pga_image_bytes = ranges * azimuth * sizeof(std::complex<float>);
    observe_pga = true;
    curf::signal::pga_autofocus<float>(dirty.dl_tensor(),
                                       nullptr,
                                       &estimate.dl_tensor(),
                                       nullptr,
                                       nullptr,
                                       nullptr,
                                       1,
                                       2,
                                       0.5,
                                       3,
                                       std::numeric_limits<double>::infinity(),
                                       stream.value);
    check(cudaStreamSynchronize(stream.value));
    observe_pga = false;
    require(pga_image_allocations == 3,
            "Phase-only PGA retained more than its packed input and two working images");
    require(inplace_candidates > 0 && inplace_candidates == candidates,
            "PGA did not reuse the candidate spectrum for its inverse FFT");
    require(candidates > 0 && !overwrote_accepted,
            "PGA overwrote its accepted image before candidate sharpness was checked");
    require(fft_modes == 3, "PGA resource regression did not exercise both FFT aliasing modes");
    require(plans_created.load() - plans_before == 1,
            "PGA created duplicate plans for identical compact complex transforms");
    std::cout << "FFT failure/retry passed; PGA aliasing modes=" << fft_modes.load()
              << "; image allocations=" << pga_image_allocations.load()
              << "; new plans=" << plans_created.load() - plans_before << '\n';
    image_storage();
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

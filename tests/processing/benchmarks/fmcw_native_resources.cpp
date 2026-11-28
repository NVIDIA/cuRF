// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <curf/core/allocator.hpp>
#include <curf/core/tensor.hpp>
#include <fmcw/fmcw_fft.hpp>
#include <span>
#include <string>

#include "allocation_measure.hpp"

namespace {
  using namespace curf;
  using namespace curf::dsp;
  void ok(Status status) {
    if (!is_ok(status)) throw std::runtime_error(status.message);
  }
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

  void run(FmcwFftMode mode,
           std::int64_t chirps,
           std::int64_t samples,
           FmcwWindowMode window_mode) {
    Stream stream;
    ok(Stream::create(0, stream));
    MemoryPool pool;
    ok(MemoryPool::create({Device::cuda, 0, 128u << 20}, pool));
    FmcwFftConfig config;
    config.mode = mode;
    config.input_rank = 3;
    config.input_shape = {1, chirps, samples};
    config.num_rx_channels = 1;
    config.total_chirps = chirps;
    config.adc_samples_per_chirp = mode == FmcwFftMode::range ? samples : 0;
    config.nfft_range = samples;
    config.nfft_doppler = mode == FmcwFftMode::range ? 0 : chirps;
    config.window_mode = window_mode;
    config.window_length = mode == FmcwFftMode::range ? samples : chirps;
    FmcwFft core;
    FmcwFftRequirements requirements;
    const auto begin = Clock::now();
    ok(core.plan(config, stream, requirements));
    const auto planned = Clock::now();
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
    auto input = role(pool, stream, DType::c64, shape.input);
    auto output = role(pool, stream, DType::c64, shape.physical_output);
    auto window = role(pool, stream, DType::f32, shape.window);
    std::vector<c64> source(static_cast<std::size_t>(chirps * samples), c64{1, 0});
    std::vector<float> taps(static_cast<std::size_t>(config.window_length), 1);
    if (window_mode == FmcwWindowMode::supplied)
      for (std::size_t j = 0; j < taps.size(); ++j) taps[j] = .25f + .125f * float(j % 7);
    check(cudaMemcpyAsync(input.data(),
                          source.data(),
                          source.size() * sizeof(c64),
                          cudaMemcpyHostToDevice,
                          stream.handle()));
    check(cudaMemcpyAsync(window.data(),
                          taps.data(),
                          taps.size() * sizeof(float),
                          cudaMemcpyHostToDevice,
                          stream.handle()));
    FmcwFftView samples_view, taps_view;
    ok(FmcwFftView::from_tensor(input, samples_view));
    ok(FmcwFftView::from_tensor(window, taps_view));
    ok(stream.synchronize());
    const auto prepare_begin = Clock::now();
    ok(core.prepare(taps_view, storage));
    ok(stream.synchronize());
    const auto prepared = Clock::now();
    const std::string name =
        std::string(mode == FmcwFftMode::range ? "native_range_" : "native_doppler_") +
        (window_mode == FmcwWindowMode::supplied_as_given ? "as_given"
         : window_mode == FmcwWindowMode::supplied        ? "supplied_normalized"
                                                          : "hamming_normalized");
    const auto validate_window = [&] {
      std::vector<float> actual(taps.size());
      check(cudaMemcpy(actual.data(),
                       window.data(),
                       actual.size() * sizeof(float),
                       cudaMemcpyDeviceToHost));
      std::vector<long double> expected(taps.size());
      long double mean = 0;
      for (std::size_t j = 0; j < taps.size(); ++j) {
        expected[j] =
            window_mode == FmcwWindowMode::default_hamming
                ? static_cast<float>(.54L - .46L * std::cos(2 * std::numbers::pi_v<long double> *
                                                            j / (taps.size() - 1)))
                : taps[j];
        mean += expected[j];
      }
      mean = window_mode == FmcwWindowMode::supplied_as_given ? 1 : mean / taps.size();
      for (std::size_t j = 0; j < taps.size(); ++j)
        if (std::abs(actual[j] - expected[j] / mean) > 5e-7L)
          throw std::runtime_error("Native preparation coefficient oracle failed");
    };
    validate_window();
    std::printf(
        "shape,%s,%lld,%lld,fixed_storage_bytes=%zu,workspace_bytes=%zu,plan_ms=%.6f,prepare_"
        "complete_ms=%.6f\n",
        name.c_str(),
        static_cast<long long>(chirps),
        static_cast<long long>(samples),
        requirements.fixed_storage_bytes,
        requirements.workspace_bytes,
        std::chrono::duration<double, std::milli>(planned - begin).count(),
        std::chrono::duration<double, std::milli>(prepared - prepare_begin).count());
    measure(
        name,
        stream.handle(),
        [&] {
          Tensor result;
          ok(core.apply(samples_view, output, result, stream));
        },
        [&] {
          c64 value{};
          const auto index = mode == FmcwFftMode::range ? 0 : chirps / 2;
          check(cudaMemcpy(&value,
                           static_cast<const c64*>(output.data()) + index,
                           sizeof(value),
                           cudaMemcpyDeviceToHost));
          if (std::abs(value.real() - std::sqrt(float(config.window_length))) > .01f ||
              std::abs(value.imag()) > .01f)
            throw std::runtime_error("Native FFT DC oracle failed");
        },
        false);
    ok(core.finish());
    // Each prepare is one-shot: plan a fresh owner outside the measured interval.
    // Caller buffers/storage are reused, and input transfer is completed before timing.
    std::vector<double> preparation;
    for (int trial = 0; trial < 10; ++trial) {
      FmcwFft owner;
      FmcwFftRequirements next;
      ok(owner.plan(config, stream, next));
      check(cudaMemcpyAsync(window.data(),
                            taps.data(),
                            taps.size() * sizeof(float),
                            cudaMemcpyHostToDevice,
                            stream.handle()));
      ok(stream.synchronize());
      if (trial < 9) {
        const auto start = Clock::now();
        ok(owner.prepare(taps_view, storage));
        ok(stream.synchronize());
        preparation.push_back(
            std::chrono::duration<double, std::milli>(Clock::now() - start).count());
      } else {
        observe([&] { ok(owner.prepare(taps_view, storage)); }, stream.handle());
        std::printf("%s,prepare_resources,requests=%zu,requested_peak_bytes=%zu\n",
                    name.c_str(),
                    requests,
                    peak_bytes);
      }
      validate_window();
      ok(owner.finish());
    }
    std::sort(preparation.begin(), preparation.end());
    std::printf("%s,prepare_warm_complete_ms,%.6f,min_ms=%.6f,max_ms=%.6f\n",
                name.c_str(),
                preparation[4],
                preparation.front(),
                preparation.back());
  }
}  // namespace
int main(int argc, char** argv) {
  try {
    cudaMemPool_t pool = nullptr;
    check(cudaDeviceGetDefaultMemPool(&pool, 0));
    std::uint64_t previous = 0;
    check(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &previous));
    const bool retain = argc == 2 && std::string_view(argv[1]) == "--retain-default-pool";
    if (argc > 1 && !retain)
      throw std::runtime_error("Usage: curf_fmcw_native_resources [--retain-default-pool]");
    if (retain) {
      std::uint64_t threshold = UINT64_MAX;
      check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
    }
    for (auto mode : {curf::dsp::FmcwFftMode::range, curf::dsp::FmcwFftMode::doppler}) {
      for (auto window : {curf::dsp::FmcwWindowMode::supplied_as_given,
                          curf::dsp::FmcwWindowMode::supplied,
                          curf::dsp::FmcwWindowMode::default_hamming}) {
        run(mode, 64, 1024, window);
        run(mode, 128, 2048, window);
      }
    }
    check(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &previous));
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <dlfcn.h>
#include <unistd.h>

#include <array>
#include <complex>
#include <cstdio>
#include <cstdlib>
#include <limits>

#include "curf/curf.h"
#include "tests/processing/sar_test_support.hpp"

namespace {
  using namespace curf_test;

  struct CudaCalls {
    unsigned allocations = 0;
    unsigned copies = 0;
    unsigned waits = 0;
  };
  thread_local CudaCalls* observed = nullptr;

  template <typename Function>
  Function runtime_symbol(const char* name) {
    auto function = reinterpret_cast<Function>(dlsym(RTLD_NEXT, name));
    if (!function) std::abort();
    return function;
  }
}  // namespace

extern "C" cudaError_t cudaMalloc(void** data, std::size_t bytes) {
  static const auto call = runtime_symbol<decltype(&cudaMalloc)>("cudaMalloc");
  if (observed) ++observed->allocations;
  return call(data, bytes);
}

extern "C" cudaError_t cudaMallocFromPoolAsync(void** data,
                                               std::size_t bytes,
                                               cudaMemPool_t pool,
                                               cudaStream_t stream) {
  static const auto call =
      runtime_symbol<decltype(&cudaMallocFromPoolAsync)>("cudaMallocFromPoolAsync");
  if (observed) ++observed->allocations;
  return call(data, bytes, pool, stream);
}

extern "C" cudaError_t cudaMallocAsync(void** data, std::size_t bytes, cudaStream_t stream) {
  static const auto call = runtime_symbol<decltype(&cudaMallocAsync)>("cudaMallocAsync");
  if (observed) ++observed->allocations;
  return call(data, bytes, stream);
}

extern "C" cudaError_t cudaMemcpyAsync(void* dst,
                                       const void* src,
                                       std::size_t bytes,
                                       cudaMemcpyKind kind,
                                       cudaStream_t stream) {
  static const auto call = runtime_symbol<decltype(&cudaMemcpyAsync)>("cudaMemcpyAsync");
  if (observed) ++observed->copies;
  return call(dst, src, bytes, kind, stream);
}

extern "C" cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
  static const auto call =
      runtime_symbol<decltype(&cudaStreamSynchronize)>("cudaStreamSynchronize");
  if (observed) ++observed->waits;
  return call(stream);
}

namespace {
  struct WarningCapture {
    FILE* file = std::tmpfile();
    int saved = -1;

    WarningCapture() {
      if (file) {
        std::fflush(stderr);
        saved = dup(STDERR_FILENO);
        if (saved >= 0 && dup2(fileno(file), STDERR_FILENO) >= 0) return;
        if (saved >= 0) close(saved);
        std::fclose(file);
      }
      throw std::runtime_error("Cannot capture assembly warnings");
    }

    ~WarningCapture() {
      std::fflush(stderr);
      dup2(saved, STDERR_FILENO);
      close(saved);
      std::fclose(file);
    }

    long size() const {
      std::fflush(stderr);
      return std::ftell(file);
    }
  };

  enum class Effects { none, warning, upload_and_warning };

  template <typename Call>
  void check_preflight(Call call, curf_status expected, Effects effects = Effects::none) {
    WarningCapture warnings;
    CudaCalls calls;
    observed = &calls;
    const curf_status status = call();
    observed = nullptr;
    require(status == expected, "unexpected preflight status");
    if (effects == Effects::upload_and_warning) {
      require(calls.allocations && calls.copies && calls.waits,
              "valid call must upload its map and wait for staging");
    } else {
      require(!calls.allocations && !calls.copies && !calls.waits,
              "preflight allocates, uploads or waits unexpectedly");
    }
    require((warnings.size() > 0) == (effects != Effects::none),
            "unexpected coincidence warning behavior");
  }

  template <typename T, std::size_t Rank>
  auto tensor(Buffer<T>& buffer, const std::array<std::int64_t, Rank>& shape) {
    return curf::make_tensor_descriptor(buffer.data, shape, DLDevice{kDLCUDAManaged, 0});
  }

  using Sample = std::complex<float>;
  constexpr std::array<curf_array_position, 2> positions{{{0, 0, 0}, {1, 0, 0}}};
  constexpr Sample sentinel{-99, 42};

  void inline_schedule(cudaStream_t stream) {
    constexpr std::array<std::int64_t, 2> firing{1, 0};
    const curf_tdm_schedule schedule{firing.data(), firing.size()};
    Buffer<float> source(4), grouped(4), empty(0);
    const auto in = vector_view(source, 4);
    const auto out = tensor(grouped, std::array<std::int64_t, 2>{2, 2});
    const auto empty_in = tensor(empty, std::array<std::int64_t, 2>{0, 4});
    const auto empty_out = tensor(empty, std::array<std::int64_t, 3>{0, 2, 2});
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    check_preflight(
        [&] {
          return curf_deinterleave_tdm(&in.dl_tensor(),
                                       &out.dl_tensor(),
                                       schedule,
                                       0,
                                       0,
                                       stream,
                                       nullptr);
        },
        CURF_SUCCESS);
    check_preflight(
        [&] {
          return curf_deinterleave_tdm(&empty_in.dl_tensor(),
                                       &empty_out.dl_tensor(),
                                       schedule,
                                       1,
                                       1,
                                       stream,
                                       nullptr);
        },
        CURF_SUCCESS);
    std::array<std::int64_t, 513> large_firing{};
    for (std::size_t i = 0; i < large_firing.size(); ++i)
      large_firing[i] = static_cast<std::int64_t>(i);
    const auto large_in = tensor(empty, std::array<std::int64_t, 2>{0, 513});
    const auto large_out = tensor(empty, std::array<std::int64_t, 3>{0, 513, 1});
    check_preflight(
        [&] {
          return curf_deinterleave_tdm(&large_in.dl_tensor(),
                                       &large_out.dl_tensor(),
                                       {large_firing.data(), large_firing.size()},
                                       1,
                                       1,
                                       stream,
                                       nullptr);
        },
        CURF_ERROR_NOT_SUPPORTED);
    cudaGraph_t graph{};
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    check(cudaGraphDestroy(graph));
    require(nodes == 1, "only the nonempty inline schedule submits a graph node");
  }

  void assembly(cudaStream_t stream) {
    Buffer<Sample> input(4), output(4);
    for (std::size_t i = 0; i < 4; ++i) {
      input[i] = {static_cast<float>(i + 1), 0};
      output[i] = sentinel;
    }
    const auto cube = tensor(input, std::array<std::int64_t, 2>{2, 2});
    const auto assembled = vector_view(output, 4);
    const auto invalid_cube = vector_view(input, 4);
    const auto wrong_shape = vector_view(output, 3);
    const auto alias = vector_view(input, 4);
    auto run = [&](const DLTensor& source, const DLTensor& dest) {
      return curf_assemble_virtual(&source,
                                   curf_virtual_geometry{positions.data(),
                                                         positions.size(),
                                                         positions.data(),
                                                         positions.size(),
                                                         CURF_ASSEMBLY_DEFAULT},
                                   &dest,
                                   0,
                                   1,
                                   stream,
                                   nullptr);
    };
    check_preflight([&] { return run(invalid_cube.dl_tensor(), assembled.dl_tensor()); },
                    CURF_ERROR_INVALID_ARGUMENT);
    check_preflight([&] { return run(cube.dl_tensor(), wrong_shape.dl_tensor()); },
                    CURF_ERROR_INVALID_ARGUMENT);
    check_preflight([&] { return run(cube.dl_tensor(), alias.dl_tensor()); },
                    CURF_ERROR_INVALID_ARGUMENT);
    for (std::size_t i = 0; i < 4; ++i)
      require(output[i] == sentinel && input[i] == Sample(static_cast<float>(i + 1), 0),
              "invalid assembly changes samples");
    check_preflight([&] { return run(cube.dl_tensor(), assembled.dl_tensor()); },
                    CURF_SUCCESS,
                    Effects::upload_and_warning);
    check(cudaStreamSynchronize(stream));
    for (std::size_t i = 0; i < 4; ++i) require(output[i] == input[i], "assembled channel sample");
  }

  curf_status gather(const DLTensor& cube,
                     const DLTensor& indices,
                     const DLTensor* folds,
                     const DLTensor* counts,
                     const DLTensor& samples,
                     const DLTensor& mask,
                     const DLTensor& status,
                     const curf_array_position* tx,
                     cudaStream_t stream) {
    constexpr std::array<std::int64_t, 2> order{0, 1};
    constexpr curf_snapshot_options options{0, 0, CURF_SNAPSHOT_WRAP, CURF_SNAPSHOT_SHIFT};
    return curf_gather_tdm_snapshots_with_geometry(
        &cube,
        &indices,
        folds,
        counts,
        &samples,
        &mask,
        &status,
        curf_tdm_geometry{curf_virtual_geometry{tx,
                                                positions.size(),
                                                positions.data(),
                                                positions.size(),
                                                CURF_ASSEMBLY_DEFAULT},
                          curf_tdm_schedule{order.data(), order.size()}},
        folds ? 0 : CURF_ASSUME_PRINCIPAL_INTERVAL,
        CURF_SPECTRUM_CENTERED,
        options,
        stream,
        nullptr);
  }

  void sparse_tdm(cudaStream_t stream) {
    Buffer<Sample> input(4), output(4);
    Buffer<std::int64_t> indices(2), counts(1), folds(1);
    Buffer<std::uint32_t> status(1);
    Buffer<std::uint8_t> validity(sizeof(std::uint32_t));
    for (std::size_t i = 0; i < 4; ++i) {
      input[i] = {static_cast<float>(i + 1), 0};
      output[i] = sentinel;
      validity[i] = 99;
    }
    counts[0] = 1;
    status[0] = 99;
    const auto cube = tensor(input, std::array<std::int64_t, 4>{2, 2, 1, 1});
    const auto indices_view = tensor(indices, std::array<std::int64_t, 2>{1, 2});
    const auto invalid_indices = tensor(indices, std::array<std::int64_t, 2>{2, 1});
    const auto samples = tensor(output, std::array<std::int64_t, 3>{1, 4, 1});
    const auto wrong_samples = tensor(output, std::array<std::int64_t, 3>{1, 3, 1});
    const auto alias_samples = tensor(input, std::array<std::int64_t, 3>{1, 4, 1});
    const auto fold = vector_view(folds, 1);
    const auto count = vector_view(counts, 1);
    const auto mask = tensor(validity, std::array<std::int64_t, 2>{1, 1});
    const auto flags = vector_view(status, 1);
    auto alias_flags = flags.dl_tensor();
    alias_flags.data = mask.dl_tensor().data;
    auto run = [&](const DLTensor& selections, const DLTensor& dest, const DLTensor& validation) {
      return gather(cube.dl_tensor(),
                    selections,
                    &fold.dl_tensor(),
                    &count.dl_tensor(),
                    dest,
                    mask.dl_tensor(),
                    validation,
                    positions.data(),
                    stream);
    };
    check_preflight(
        [&] { return run(invalid_indices.dl_tensor(), samples.dl_tensor(), flags.dl_tensor()); },
        CURF_ERROR_INVALID_ARGUMENT);
    check_preflight(
        [&] { return run(indices_view.dl_tensor(), wrong_samples.dl_tensor(), flags.dl_tensor()); },
        CURF_ERROR_INVALID_ARGUMENT);
    check_preflight(
        [&] { return run(indices_view.dl_tensor(), alias_samples.dl_tensor(), flags.dl_tensor()); },
        CURF_ERROR_INVALID_ARGUMENT);
    check_preflight([&] { return run(indices_view.dl_tensor(), samples.dl_tensor(), alias_flags); },
                    CURF_ERROR_INVALID_ARGUMENT);
    require(validity[0] == 99 && status[0] == 99, "invalid sparse TDM changes status or mask");
    for (std::size_t i = 0; i < 4; ++i)
      require(output[i] == sentinel && input[i] == Sample(static_cast<float>(i + 1), 0),
              "invalid sparse TDM changes samples");
    check_preflight(
        [&] { return run(indices_view.dl_tensor(), samples.dl_tensor(), flags.dl_tensor()); },
        CURF_SUCCESS,
        Effects::upload_and_warning);
    check(cudaStreamSynchronize(stream));
    require(validity[0] == 1 && status[0] == 0, "valid sparse TDM status and mask");
    for (std::size_t i = 0; i < 4; ++i) require(output[i] == input[i], "sparse TDM channel sample");
  }
  void zero_work(cudaStream_t stream) {
    Buffer<Sample> input(4), output(0);
    Buffer<std::int64_t> indices(0), count(1);
    Buffer<std::uint8_t> validity(0);
    Buffer<std::uint32_t> status(1);
    const auto empty_cube = tensor(output, std::array<std::int64_t, 3>{2, 2, 0});
    const auto empty_assembled = tensor(output, std::array<std::int64_t, 2>{4, 0});
    check_preflight(
        [&] {
          return curf_assemble_virtual(&empty_cube.dl_tensor(),
                                       curf_virtual_geometry{positions.data(),
                                                             positions.size(),
                                                             positions.data(),
                                                             positions.size(),
                                                             CURF_ASSEMBLY_DEFAULT},
                                       &empty_assembled.dl_tensor(),
                                       0,
                                       1,
                                       stream,
                                       nullptr);
        },
        CURF_SUCCESS,
        Effects::warning);

    const auto cube = tensor(input, std::array<std::int64_t, 4>{2, 2, 1, 1});
    const auto selection = tensor(indices, std::array<std::int64_t, 2>{0, 2});
    const auto samples = tensor(output, std::array<std::int64_t, 3>{0, 4, 1});
    const auto mask = tensor(validity, std::array<std::int64_t, 2>{0, 1});
    const auto count_view = vector_view(count, 1);
    const auto flags = vector_view(status, 1);
    for (const std::int64_t active : {0, 1}) {
      count[0] = active;
      status[0] = 99;
      check_preflight(
          [&] {
            return gather(cube.dl_tensor(),
                          selection.dl_tensor(),
                          nullptr,
                          &count_view.dl_tensor(),
                          samples.dl_tensor(),
                          mask.dl_tensor(),
                          flags.dl_tensor(),
                          positions.data(),
                          stream);
          },
          CURF_SUCCESS,
          Effects::warning);
      check(cudaStreamSynchronize(stream));
      require(status[0] == (active == 0 ? 0 : CURF_SNAPSHOT_INVALID_COUNT),
              "zero-row gather validates counts and initializes status");
    }

    Buffer<std::uint32_t> empty_status(0);
    const auto batch_cube = tensor(output, std::array<std::int64_t, 5>{0, 2, 2, 1, 1});
    const auto batch_selection = tensor(indices, std::array<std::int64_t, 3>{0, 1, 2});
    const auto batch_samples = tensor(output, std::array<std::int64_t, 4>{0, 1, 4, 1});
    const auto batch_mask = tensor(validity, std::array<std::int64_t, 3>{0, 1, 1});
    const auto batch_status = vector_view(empty_status, 0);
    check_preflight(
        [&] {
          return gather(batch_cube.dl_tensor(),
                        batch_selection.dl_tensor(),
                        nullptr,
                        nullptr,
                        batch_samples.dl_tensor(),
                        batch_mask.dl_tensor(),
                        batch_status.dl_tensor(),
                        positions.data(),
                        stream);
        },
        CURF_SUCCESS,
        Effects::warning);
  }

  void capture_preflight(cudaStream_t stream) {
    Buffer<Sample> input(4), output(4);
    Buffer<std::int64_t> indices(2);
    Buffer<std::uint8_t> validity(1);
    Buffer<std::uint32_t> status(1);
    const auto cube = tensor(input, std::array<std::int64_t, 4>{2, 2, 1, 1});
    const auto selection = tensor(indices, std::array<std::int64_t, 2>{1, 2});
    const auto samples = tensor(output, std::array<std::int64_t, 3>{1, 4, 1});
    const auto mask = tensor(validity, std::array<std::int64_t, 2>{1, 1});
    const auto flags = vector_view(status, 1);

    const std::array<std::int64_t, 2> order{0, 1};
    auto invalid_positions = positions;
    invalid_positions[0].x = std::numeric_limits<double>::infinity();
    curf_virtual_channel_assembly* prepared = nullptr;
    curf_tdm_virtual_channel_assembly* prepared_tdm = nullptr;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
    const std::array<const std::array<curf_array_position, 2>*, 2> geometries{&positions,
                                                                              &invalid_positions};
    for (const auto* tx : geometries) {
      const curf_status expected =
          tx == &positions ? CURF_ERROR_NOT_SUPPORTED : CURF_ERROR_INVALID_ARGUMENT;
      check_preflight(
          [&] {
            return curf_virtual_channel_assembly_create(
                curf_virtual_geometry{tx->data(),
                                      tx->size(),
                                      positions.data(),
                                      positions.size(),
                                      CURF_ASSEMBLY_DEFAULT},
                stream,
                &prepared,
                nullptr);
          },
          expected);
      check_preflight(
          [&] {
            return curf_tdm_virtual_channel_assembly_create(
                curf_tdm_geometry{curf_virtual_geometry{tx->data(),
                                                        tx->size(),
                                                        positions.data(),
                                                        positions.size(),
                                                        CURF_ASSEMBLY_DEFAULT},
                                  curf_tdm_schedule{order.data(), order.size()}},
                stream,
                &prepared_tdm,
                nullptr);
          },
          expected);
      check_preflight(
          [&] {
            return gather(cube.dl_tensor(),
                          selection.dl_tensor(),
                          nullptr,
                          nullptr,
                          samples.dl_tensor(),
                          mask.dl_tensor(),
                          flags.dl_tensor(),
                          tx->data(),
                          stream);
          },
          expected);
    }
    cudaGraph_t graph = nullptr;
    check(cudaStreamEndCapture(stream, &graph));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    check(cudaGraphDestroy(graph));
    require(nodes == 0 && !prepared && !prepared_tdm,
            "rejected capture must leave the graph and output empty");
  }
}  // namespace

int main() {
  try {
    Stream stream;
    inline_schedule(stream.value);
    assembly(stream.value);
    sparse_tdm(stream.value);
    zero_work(stream.value);
    capture_preflight(stream.value);
    return 0;
  } catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
  }
}

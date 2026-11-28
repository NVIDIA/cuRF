// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cusolverDn.h>

#include <limits>

#include "common/processing/resources.hpp"
#include "solver.hpp"

namespace curf::detail {
  namespace {
    using Index = std::int64_t;
    constexpr std::size_t packed_budget = 32 << 20;
    constexpr std::size_t workspace_budget = 64 << 20;

    struct Workspace {
      std::size_t device = 0, host = 0;
    };
  }  // namespace

  Index hermitian_chunk_size(Index channels, Index items, std::size_t element_bytes) {
    if (channels < 1 || channels > INT64_MAX / channels || items < 1 || !element_bytes)
      throw std::invalid_argument("Invalid packed Hermitian extent");
    const Index cells = channels * channels;
    const auto budget_cells = static_cast<Index>(packed_budget / element_bytes);
    return std::max<Index>(1,
                           std::min({items, Index{128}, INT32_MAX / cells, budget_cells / cells}));
  }

  void solve_packed_hermitian(void* matrices,
                              void* eigenvalues,
                              int* info,
                              Index channels,
                              Index items,
                              cudaDataType complex_type,
                              bool vectors,
                              cudaStream_t stream) {
    if (!matrices || !eigenvalues || !info ||
        (complex_type != CUDA_C_32F && complex_type != CUDA_C_64F))
      throw std::invalid_argument("Invalid packed Hermitian storage or precision");
    const std::size_t real_bytes = complex_type == CUDA_C_32F ? 4 : 8;
    const std::size_t complex_bytes = 2 * real_bytes;
    const auto real_type = complex_type == CUDA_C_32F ? CUDA_R_32F : CUDA_R_64F;
    const auto mode = vectors ? CUSOLVER_EIG_MODE_VECTOR : CUSOLVER_EIG_MODE_NOVECTOR;
    Index maximum = hermitian_chunk_size(channels, items, complex_bytes);
    const Index cells = channels * channels;
    if (items > INT64_MAX / cells / static_cast<Index>(complex_bytes))
      throw std::invalid_argument("Packed Hermitian storage size overflows");
    // The lease retains the stream binding through checked submission.
    const auto solver = resource_cache().device().cusolver(stream);
    const cudaMemPool_t pool = current_device_pool();

    auto* matrix = static_cast<std::byte*>(matrices);
    auto* values = static_cast<std::byte*>(eigenvalues);
    for (Index first = 0; first < items;) {
      Index count = std::min(maximum, items - first);
      auto* a = matrix + first * cells * complex_bytes;
      auto* w = values + first * channels * real_bytes;
      Workspace bytes;
      // Query without launching. A rejected mode or oversized scratch leaves
      // packed input untouched, so it is safe to pick a smaller chunk or SYEVD.
      while (count > 1) {
        const auto status = cusolverDnXsyevBatched_bufferSize(solver.handle,
                                                              solver.parameters,
                                                              mode,
                                                              CUBLAS_FILL_MODE_LOWER,
                                                              channels,
                                                              complex_type,
                                                              a,
                                                              channels,
                                                              real_type,
                                                              w,
                                                              complex_type,
                                                              &bytes.device,
                                                              &bytes.host,
                                                              count);
        if (status == CUSOLVER_STATUS_NOT_SUPPORTED || status == CUSOLVER_STATUS_INVALID_VALUE) {
          count = 1;
          break;
        }
        solver_check(status);
        if (bytes.device <= workspace_budget && bytes.host <= workspace_budget - bytes.device)
          break;
        count /= 2;
      }
      // Reuse any reduced chunk limit for the rest of this solve.
      maximum = count;
      if (count == 1)
        solver_check(cusolverDnXsyevd_bufferSize(solver.handle,
                                                 solver.parameters,
                                                 mode,
                                                 CUBLAS_FILL_MODE_LOWER,
                                                 channels,
                                                 complex_type,
                                                 a,
                                                 channels,
                                                 real_type,
                                                 w,
                                                 complex_type,
                                                 &bytes.device,
                                                 &bytes.host));
      AsyncMemory workspace(std::max<std::size_t>(bytes.device, 1), pool, stream);
      std::vector<std::byte> host(bytes.host);
      try {
        if (count == 1)
          solver_check(cusolverDnXsyevd(solver.handle,
                                        solver.parameters,
                                        mode,
                                        CUBLAS_FILL_MODE_LOWER,
                                        channels,
                                        complex_type,
                                        a,
                                        channels,
                                        real_type,
                                        w,
                                        complex_type,
                                        workspace.data,
                                        bytes.device,
                                        host.data(),
                                        bytes.host,
                                        info + first));
        else
          solver_check(cusolverDnXsyevBatched(solver.handle,
                                              solver.parameters,
                                              mode,
                                              CUBLAS_FILL_MODE_LOWER,
                                              channels,
                                              complex_type,
                                              a,
                                              channels,
                                              real_type,
                                              w,
                                              complex_type,
                                              workspace.data,
                                              bytes.device,
                                              host.data(),
                                              bytes.host,
                                              info + first,
                                              count));
        workspace.release();
        cuda_check(cudaStreamSynchronize(stream));
      } catch (...) {
        static_cast<void>(cudaStreamSynchronize(stream));
        throw;
      }
      first += count;
    }
  }
}  // namespace curf::detail

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The RCS query looks of a chunk of TX rows (see rcs_geometry.hpp).
 *
 * Built with --fmad=false: the looks round as unit_look does on the host.
 */
#include <curf/core/status.hpp>

#include "synthesis/rcs_geometry.hpp"

namespace curf::scene::detail {
  namespace {
    constexpr int kThreads = 256;

    // One thread per (row, target).
    __global__ void rcs_geometry_kernel(const double* state,
                                        const double* transmit,
                                        const double* receive,
                                        std::size_t count,
                                        std::size_t total,
                                        double* tx_look,
                                        double* rx_look) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= total) return;
      const std::size_t row = index / count;
      unit_look(state + 6 * index, transmit + 3 * row, tx_look + 3 * index);
      unit_look(state + 6 * index, receive + 3 * row, rx_look + 3 * index);
    }
  }  // namespace

  Status launch_rcs_geometry(const double* state,
                             const double* transmit,
                             const double* receive,
                             std::size_t rows,
                             std::size_t count,
                             double* tx_look,
                             double* rx_look,
                             cudaStream_t stream) noexcept {
    const std::size_t total = rows * count;
    if (!total) return {StatusCode::ok, nullptr};
    rcs_geometry_kernel<<<(total + kThreads - 1) / kThreads, kThreads, 0, stream>>>(state,
                                                                                    transmit,
                                                                                    receive,
                                                                                    count,
                                                                                    total,
                                                                                    tx_look,
                                                                                    rx_look);
    return cuda_status(cudaGetLastError());
  }
}  // namespace curf::scene::detail

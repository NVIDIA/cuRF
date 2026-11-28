// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device inputs of a surface grid's GAS (see surface_kernels.hpp).
 */
#include <cstddef>

#include "trace/surface_grid.hpp"
#include "trace/surface_kernels.hpp"

namespace curf::complex_scene::trace_detail {
  namespace {
    constexpr unsigned kThreads = 256;

    unsigned blocks_for(unsigned long long count) {
      return static_cast<unsigned>((count + kThreads - 1) / kThreads);
    }

    __global__ void surface_vertices_kernel(const double* vertices_m,
                                            unsigned long long count,
                                            float* gas_vertices_m) {
      const unsigned long long index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= 3 * count) return;
      gas_vertices_m[index] = __double2float_rn(vertices_m[index]);
    }

    __global__ void surface_indices_kernel(unsigned long long nx,
                                           unsigned long long triangles,
                                           std::uint32_t* indices) {
      const unsigned long long triangle = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (triangle >= triangles) return;
      unsigned long long corners[3];
      grid_triangle_vertices(triangle, nx, corners);
      for (int corner = 0; corner < 3; ++corner)
        indices[3 * triangle + corner] = static_cast<std::uint32_t>(corners[corner]);
    }
  }  // namespace

  Status launch_surface_vertices(const double* vertices_m,
                                 std::uint32_t nx,
                                 std::uint32_t ny,
                                 float* gas_vertices_m,
                                 cudaStream_t stream) noexcept {
    const unsigned long long count = (nx + 1ull) * (ny + 1ull);
    if (count == 0) return success();
    surface_vertices_kernel<<<blocks_for(3 * count), kThreads, 0, stream>>>(vertices_m,
                                                                            count,
                                                                            gas_vertices_m);
    return launch_status();
  }

  Status launch_surface_indices(std::uint32_t nx,
                                std::uint32_t ny,
                                std::uint32_t* indices,
                                cudaStream_t stream) noexcept {
    const unsigned long long triangles = 2ull * nx * ny;
    if (triangles == 0) return success();
    surface_indices_kernel<<<blocks_for(triangles), kThreads, 0, stream>>>(nx, triangles, indices);
    return launch_status();
  }

}  // namespace curf::complex_scene::trace_detail

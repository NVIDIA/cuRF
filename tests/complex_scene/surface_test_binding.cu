// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A sea-patch vertex kernel, transcribed (see surface_test_binding.hpp).

#include <cstddef>

#include "surface_test_binding.hpp"

namespace complex_scene_test {
  namespace {
    using curf::complex_scene::PatchLattice;

    constexpr unsigned kThreads = 256;

    __device__ double label_offset_m(std::int32_t first,
                                     std::uint32_t step,
                                     std::int32_t center,
                                     double spacing_m) {
      return double(first + std::int32_t(step) - center) * spacing_m;
    }

    __device__ double interpolated(const float* first,
                                   const float* second,
                                   int column,
                                   double weight) {
      return (1.0 - weight) * double(first[column]) + weight * double(second[column]);
    }

    __global__ void sea_patch_row_vertices_kernel(PatchLattice patch,
                                                  unsigned long long vertex_count,
                                                  const float* samples,
                                                  PreSurfaceColumns columns,
                                                  std::uint32_t first_key,
                                                  std::uint32_t second_key,
                                                  double weight,
                                                  double* vertices_m,
                                                  float* velocities_m_s) {
      const unsigned long long vertex = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (vertex >= vertex_count) return;
      const float* first = samples + (first_key * vertex_count + vertex) * columns.width;
      const float* second = samples + (second_key * vertex_count + vertex) * columns.width;
      const std::uint32_t a = static_cast<std::uint32_t>(vertex % (patch.nx + 1ull));
      const std::uint32_t b = static_cast<std::uint32_t>(vertex / (patch.nx + 1ull));
      double x_m = label_offset_m(patch.i0, a, patch.center_i, patch.spacing_m);
      double y_m = label_offset_m(patch.j0, b, patch.center_j, patch.spacing_m);
      if (columns.displacement >= 0) {
        x_m += interpolated(first, second, columns.displacement, weight);
        y_m += interpolated(first, second, columns.displacement + 1, weight);
      }
      vertices_m[3 * vertex] = x_m;
      vertices_m[3 * vertex + 1] = y_m;
      vertices_m[3 * vertex + 2] = interpolated(first, second, 0, weight);
      for (int axis = 0; axis < 3; ++axis)
        velocities_m_s[3 * vertex + axis] =
            static_cast<float>(interpolated(first, second, 1 + axis, weight));
    }
  }  // namespace

  curf::Status launch_sea_patch_row_vertices(const PatchLattice& patch,
                                             const float* samples,
                                             PreSurfaceColumns columns,
                                             std::uint32_t first_key,
                                             std::uint32_t second_key,
                                             double weight,
                                             double* vertices_m,
                                             float* velocities_m_s,
                                             cudaStream_t stream) noexcept {
    const unsigned long long vertex_count = (patch.nx + 1ull) * (patch.ny + 1ull);
    if (vertex_count == 0) return curf::success();
    const unsigned blocks = static_cast<unsigned>((vertex_count + kThreads - 1) / kThreads);
    sea_patch_row_vertices_kernel<<<blocks, kThreads, 0, stream>>>(patch,
                                                                   vertex_count,
                                                                   samples,
                                                                   columns,
                                                                   first_key,
                                                                   second_key,
                                                                   weight,
                                                                   vertices_m,
                                                                   velocities_m_s);
    return curf::launch_status();
  }

}  // namespace complex_scene_test

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device inputs of a surface grid's GAS: float vertices from the grid's double
 *        vertices, and the grid's index triples (trace/surface_grid.hpp).
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

namespace curf::complex_scene::trace_detail {

  // Queues float x, y, z of the (nx + 1)(ny + 1) double vertices into gas_vertices_m.
  Status launch_surface_vertices(const double* vertices_m,
                                 std::uint32_t nx,
                                 std::uint32_t ny,
                                 float* gas_vertices_m,
                                 cudaStream_t stream) noexcept;

  // Queues the 2 nx ny index triples of the grid's triangles into indices.
  Status launch_surface_indices(std::uint32_t nx,
                                std::uint32_t ny,
                                std::uint32_t* indices,
                                cudaStream_t stream) noexcept;

}  // namespace curf::complex_scene::trace_detail

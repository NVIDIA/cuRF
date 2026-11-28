// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/lattice.h"

#include <array>
#include <cstdint>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/precision.hpp"
#include "common/processing/requirements.hpp"
#include "coordinates/processing/lattice.hpp"

/// @brief Route regular lattice expansion through the shared private MatX implementation.
extern "C" curf_status curf_generate_grid_points(const curf_image_grid* grid,
                                                 const DLTensor* output,
                                                 cudaStream_t stream,
                                                 curf_error* error) {
  return curf::detail::guard_call("curf_generate_grid_points", error, [=] {
    curf::detail::generate_points(grid, nullptr, output, stream);
  });
}

/// @brief Route polar lattice expansion through the shared private MatX implementation.
extern "C" curf_status curf_generate_polar_points(const curf_polar_auxiliary_grid* grid,
                                                  const DLTensor* output,
                                                  cudaStream_t stream,
                                                  curf_error* error) {
  return curf::detail::guard_call("curf_generate_polar_points", error, [=] {
    curf::detail::generate_points(nullptr, grid, output, stream);
  });
}

/// @brief Stage complete compact point storage metadata without touching CUDA or payloads.
extern "C" curf_status curf_sample_points_requirements(curf_tensor_requirements* output,
                                                       std::int64_t* shape,
                                                       std::uint64_t capacity,
                                                       std::int64_t rows,
                                                       std::int64_t columns,
                                                       curf_precision precision,
                                                       curf_error* error) {
  return curf::detail::guard_call("curf_sample_points_requirements", error, [=] {
    curf::detail::validate_precision(precision);
    if (rows < 1 || columns < 1) throw std::invalid_argument("Point extents must be positive");
    const std::array<std::int64_t, 3> axes{rows, columns, 3};
    const DLDataType dtype{kDLFloat, static_cast<std::uint8_t>(precision), 1};
    auto prepared = curf::detail::prepare_tensor_requirements(dtype,
                                                              axes,
                                                              precision / 8,
                                                              precision / 8,
                                                              output,
                                                              shape,
                                                              capacity);
    prepared.publish();
  });
}

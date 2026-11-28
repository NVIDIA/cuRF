// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/precision.hpp"
#include "common/processing/requirements.hpp"
#include "curf/signal/sar.h"

/// @brief Publish compact profile requirements only after the full metadata query validates.
extern "C" curf_status curf_sar_range_compress_requirements(const DLTensor* input,
                                                            curf_tensor_requirements* output,
                                                            std::int64_t* shape,
                                                            std::uint64_t capacity,
                                                            std::int64_t k,
                                                            curf_error* error) {
  return curf::detail::guard_call("curf_sar_range_compress_requirements", error, [=] {
    if (!input || input->ndim < 2 || input->ndim > 8 || !input->shape ||
        input->dtype.code != kDLComplex || (input->dtype.bits != 64 && input->dtype.bits != 128) ||
        input->dtype.lanes != 1) {
      throw std::invalid_argument("Expected complex rank-two through rank-eight metadata");
    }
    std::array<std::int64_t, 8> dimensions{};
    std::uint64_t rows = 1;
    for (int axis = 0; axis < input->ndim - 1; ++axis) {
      if (input->shape[axis] < 0) throw std::invalid_argument("Negative pulse-group extent");
      dimensions[axis] = input->shape[axis];
      rows = curf::detail::checked_span_multiply(rows, input->shape[axis]);
    }
    const auto n = input->shape[input->ndim - 1];
    const auto length = k == 0 ? n : k;
    if (n < 1 || length < n) throw std::invalid_argument("FFT frequency extent/length is invalid");
    if (length > std::numeric_limits<int>::max() || rows > std::numeric_limits<int>::max()) {
      curf_error diagnostic = CURF_ERROR_INIT;
      curf::detail::write_error(&diagnostic,
                                0,
                                0,
                                {},
                                "FFT length/batch exceeds initial cuFFT profile");
      throw curf::Error(CURF_ERROR_NOT_SUPPORTED, diagnostic);
    }
    dimensions[input->ndim - 1] = length;
    const std::span axes(dimensions.data(), input->ndim);
    const std::array regions{
        curf::detail::metadata_region_for(std::span(input, 1)),
        curf::detail::metadata_region_for(std::span(input->shape, input->ndim))};
    auto prepared = curf::detail::prepare_tensor_requirements(input->dtype,
                                                              axes,
                                                              input->dtype.bits / 8,
                                                              input->dtype.bits / 8,
                                                              output,
                                                              shape,
                                                              capacity,
                                                              regions);
    prepared.publish();
  });
}

/// @brief Validate grid/precision and publish compact image storage requirements.
extern "C" curf_status curf_backproject_requirements(const curf_image_grid* grid,
                                                     curf_tensor_requirements* output,
                                                     std::int64_t* shape,
                                                     std::uint64_t capacity,
                                                     curf_precision precision,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_backproject_requirements", error, [=] {
    curf_error diagnostic = CURF_ERROR_INIT;
    const auto status = curf_image_grid_validate(grid, &diagnostic);
    if (status != CURF_SUCCESS) {
      throw curf::Error(status, diagnostic);
    }
    curf::detail::validate_precision(precision);
    const std::array<std::int64_t, 2> axes{grid->rows, grid->columns};
    const DLDataType dtype{kDLComplex, static_cast<std::uint8_t>(precision * 2), 1};
    const auto region = curf::detail::metadata_region_for(std::span(grid, 1));
    auto prepared = curf::detail::prepare_tensor_requirements(dtype,
                                                              axes,
                                                              precision / 4,
                                                              precision / 4,
                                                              output,
                                                              shape,
                                                              capacity,
                                                              std::span(&region, 1));
    prepared.publish();
  });
}

/// @brief Share the compact image-query protocol with the explicit geometry overload.
extern "C" curf_status curf_backproject_points_requirements(const DLTensor* points,
                                                            curf_tensor_requirements* output,
                                                            std::int64_t* shape,
                                                            std::uint64_t capacity,
                                                            curf_precision precision,
                                                            curf_error* error) {
  return curf::detail::guard_call("curf_backproject_points_requirements", error, [=] {
    curf::detail::validate_precision(precision);
    if (!points || points->ndim != 3 || !points->shape || points->dtype.code != kDLFloat ||
        (points->dtype.bits != 32 && points->dtype.bits != 64) || points->dtype.lanes != 1 ||
        points->dtype.bits < precision || points->shape[0] < 1 || points->shape[1] < 1 ||
        points->shape[2] != 3)
      throw std::invalid_argument(
          "Explicit point metadata or sample/geometry precision is invalid");
    const auto pixels = curf::detail::checked_span_multiply(points->shape[0], points->shape[1]);
    if (pixels > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) / 3)
      throw std::invalid_argument("Explicit point element count exceeds signed metadata limits");
    const std::array<std::int64_t, 2> axes{points->shape[0], points->shape[1]};
    const DLDataType dtype{kDLComplex, static_cast<std::uint8_t>(precision * 2), 1};
    const std::array regions{curf::detail::metadata_region_for(std::span(points, 1)),
                             curf::detail::metadata_region_for(std::span(points->shape, 3))};
    auto prepared = curf::detail::prepare_tensor_requirements(dtype,
                                                              axes,
                                                              precision / 4,
                                                              precision / 4,
                                                              output,
                                                              shape,
                                                              capacity,
                                                              regions);
    prepared.publish();
  });
}

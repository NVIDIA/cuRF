// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/accumulator.h"

#include <cstdint>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "signal/sar/backprojection/accumulator.hpp"

extern "C" curf_status curf_backprojection_accumulator_create(
    const curf_image_grid* grid,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    curf_backprojection_backend backend,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_create", error, [=] {
    curf::detail::backprojection_accumulator_create(grid,
                                                    sample,
                                                    geometry,
                                                    backend,
                                                    stream,
                                                    output);
  });
}

extern "C" curf_status curf_backprojection_accumulator_wait_for_graph_retirement(
    const curf_backprojection_accumulator* owner,
    curf_error* error) {
  return curf::detail::guard_call(
      "curf_backprojection_accumulator_wait_for_graph_retirement",
      error,
      [=] { curf::detail::backprojection_accumulator_wait_for_graph_retirement(owner); });
}

extern "C" curf_status curf_backprojection_accumulator_close(
    curf_backprojection_accumulator** owner,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_close", error, [=] {
    curf::detail::backprojection_accumulator_close(owner);
  });
}

extern "C" curf_status curf_backprojection_accumulator_defer_close(
    curf_backprojection_accumulator** owner,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_defer_close", error, [=] {
    curf::detail::backprojection_accumulator_defer_close(owner);
  });
}

extern "C" curf_status curf_backprojection_accumulator_add(curf_backprojection_accumulator* owner,
                                                           const DLTensor* profiles,
                                                           const DLTensor* tx_or_center,
                                                           const DLTensor* rx,
                                                           const DLTensor* references,
                                                           const DLTensor* weights,
                                                           double range_spacing_m,
                                                           double range_origin_m,
                                                           double phase_reference_frequency_hz,
                                                           cudaStream_t stream,
                                                           curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_add", error, [=] {
    curf::detail::backprojection_accumulator_update(owner,
                                                    profiles,
                                                    tx_or_center,
                                                    rx,
                                                    references,
                                                    weights,
                                                    range_spacing_m,
                                                    range_origin_m,
                                                    phase_reference_frequency_hz,
                                                    false,
                                                    stream);
  });
}

extern "C" curf_status curf_backprojection_accumulator_subtract(
    curf_backprojection_accumulator* owner,
    const DLTensor* profiles,
    const DLTensor* tx_or_center,
    const DLTensor* rx,
    const DLTensor* references,
    const DLTensor* weights,
    double range_spacing_m,
    double range_origin_m,
    double phase_reference_frequency_hz,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_subtract", error, [=] {
    curf::detail::backprojection_accumulator_update(owner,
                                                    profiles,
                                                    tx_or_center,
                                                    rx,
                                                    references,
                                                    weights,
                                                    range_spacing_m,
                                                    range_origin_m,
                                                    phase_reference_frequency_hz,
                                                    true,
                                                    stream);
  });
}

extern "C" curf_status curf_backprojection_accumulator_copy_image(
    curf_backprojection_accumulator* owner,
    const DLTensor* image,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_copy_image", error, [=] {
    curf::detail::backprojection_accumulator_copy_image(owner, image, stream);
  });
}

extern "C" curf_status curf_backprojection_accumulator_reset(curf_backprojection_accumulator* owner,
                                                             cudaStream_t stream,
                                                             curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_reset", error, [=] {
    curf::detail::backprojection_accumulator_reset(owner, stream);
  });
}

extern "C" curf_status curf_backprojection_accumulator_get_grid(
    const curf_backprojection_accumulator* owner,
    curf_image_grid* grid,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_get_grid", error, [=] {
    curf::detail::backprojection_accumulator_get_grid(owner, grid);
  });
}

extern "C" curf_status curf_backprojection_accumulator_create_points(
    const DLTensor* points,
    const curf_coordinate_frame* frame,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    curf_backprojection_backend backend,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_create_points", error, [=] {
    curf::detail::backprojection_accumulator_create_points(points,
                                                           frame,
                                                           sample,
                                                           geometry,
                                                           backend,
                                                           stream,
                                                           output);
  });
}

extern "C" curf_status curf_backprojection_accumulator_get_info(
    const curf_backprojection_accumulator* owner,
    curf_backprojection_accumulator_info* info,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_get_info", error, [=] {
    curf::detail::backprojection_accumulator_get_info(owner, info);
  });
}

extern "C" curf_status curf_backprojection_accumulator_replace_grid(
    curf_backprojection_accumulator* owner,
    const curf_image_grid* grid,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_replace_grid", error, [=] {
    curf::detail::backprojection_accumulator_replace_grid(owner, grid, stream);
  });
}

extern "C" curf_status curf_backprojection_accumulator_replace_points(
    curf_backprojection_accumulator* owner,
    const DLTensor* points,
    const curf_coordinate_frame* frame,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_replace_points", error, [=] {
    curf::detail::backprojection_accumulator_replace_points(owner, points, frame, stream);
  });
}

extern "C" curf_status curf_backprojection_accumulator_scroll_rows(
    curf_backprojection_accumulator* owner,
    std::int64_t rows,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_scroll_rows", error, [=] {
    curf::detail::backprojection_accumulator_scroll_rows(owner, rows, stream);
  });
}

extern "C" curf_status curf_backprojection_accumulator_image_requirements(
    const curf_backprojection_accumulator* owner,
    curf_tensor_requirements* output,
    std::int64_t* shape,
    std::uint64_t capacity,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_image_requirements", error, [=] {
    curf::detail::backprojection_accumulator_image_requirements(owner, output, shape, capacity);
  });
}

extern "C" curf_status curf_backprojection_accumulator_create_with_midpoint_options(
    const curf_image_grid* grid,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    const curf_midpoint_options* options,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call(
      "curf_backprojection_accumulator_create_with_midpoint_options",
      error,
      [=] {
        if (!options) throw std::invalid_argument("Midpoint formation options are required");
        curf::detail::backprojection_accumulator_create(grid,
                                                        sample,
                                                        geometry,
                                                        0,
                                                        stream,
                                                        output,
                                                        options);
      });
}

extern "C" curf_status curf_backprojection_accumulator_create_points_with_midpoint_options(
    const DLTensor* points,
    const curf_coordinate_frame* frame,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    const curf_midpoint_options* options,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call(
      "curf_backprojection_accumulator_create_points_with_midpoint_options",
      error,
      [=] {
        if (!options) throw std::invalid_argument("Midpoint formation options are required");
        curf::detail::backprojection_accumulator_create_points(points,
                                                               frame,
                                                               sample,
                                                               geometry,
                                                               0,
                                                               stream,
                                                               output,
                                                               options);
      });
}

extern "C" curf_status curf_backprojection_accumulator_get_midpoint_options(
    const curf_backprojection_accumulator* owner,
    curf_midpoint_options* options,
    curf_error* error) {
  return curf::detail::guard_call(
      "curf_backprojection_accumulator_get_midpoint_options",
      error,
      [=] { curf::detail::backprojection_accumulator_get_midpoint_options(owner, options); });
}

extern "C" curf_status curf_backprojection_accumulator_create_configured(
    const curf_image_grid* grid,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    const curf_backprojection_config* config,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call("curf_backprojection_accumulator_create_configured", error, [=] {
    if (!config) throw std::invalid_argument("Accumulator configuration is required");
    curf::detail::backprojection_accumulator_create(grid,
                                                    sample,
                                                    geometry,
                                                    config->backend,
                                                    stream,
                                                    output,
                                                    nullptr,
                                                    config->model,
                                                    config->minimum_leg_range_m);
  });
}

extern "C" curf_status curf_backprojection_accumulator_create_points_configured(
    const DLTensor* points,
    const curf_coordinate_frame* frame,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    const curf_backprojection_config* config,
    cudaStream_t stream,
    curf_error* error) {
  return curf::detail::guard_call(
      "curf_backprojection_accumulator_create_points_configured",
      error,
      [=] {
        if (!config) throw std::invalid_argument("Accumulator configuration is required");
        curf::detail::backprojection_accumulator_create_points(points,
                                                               frame,
                                                               sample,
                                                               geometry,
                                                               config->backend,
                                                               stream,
                                                               output,
                                                               nullptr,
                                                               config->model,
                                                               config->minimum_leg_range_m);
      });
}

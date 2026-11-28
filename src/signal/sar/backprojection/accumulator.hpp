// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Private exception-based bridge to the shared CUDA implementation. */
#ifndef CURF_SRC_DETAIL_BACKPROJECTION_ACCUMULATOR_HPP_
#define CURF_SRC_DETAIL_BACKPROJECTION_ACCUMULATOR_HPP_

#include <cstdint>

#include "curf/signal/accumulator.h"

namespace curf::detail {
  void backprojection_accumulator_create(
      const curf_image_grid* grid,
      curf_precision sample,
      curf_precision geometry,
      curf_backprojection_backend backend,
      cudaStream_t stream,
      curf_backprojection_accumulator** output,
      const curf_midpoint_options* options = nullptr,
      curf_backprojection_model model = CURF_BACKPROJECTION_EFFECTIVE_CENTER,
      double minimum_leg_range = 0);

  void backprojection_accumulator_wait_for_graph_retirement(
      const curf_backprojection_accumulator* owner);

  void backprojection_accumulator_close(curf_backprojection_accumulator** owner);

  void backprojection_accumulator_defer_close(curf_backprojection_accumulator** owner);

  void backprojection_accumulator_update(curf_backprojection_accumulator* owner,
                                         const DLTensor* profiles,
                                         const DLTensor* positions,
                                         const DLTensor* rx,
                                         const DLTensor* references,
                                         const DLTensor* weights,
                                         double spacing,
                                         double origin,
                                         double frequency,
                                         bool subtract,
                                         cudaStream_t stream);

  void backprojection_accumulator_copy_image(curf_backprojection_accumulator* owner,
                                             const DLTensor* image,
                                             cudaStream_t stream);

  void backprojection_accumulator_reset(curf_backprojection_accumulator* owner,
                                        cudaStream_t stream);

  void backprojection_accumulator_get_grid(const curf_backprojection_accumulator* owner,
                                           curf_image_grid* grid);

  void backprojection_accumulator_create_points(
      const DLTensor* points,
      const curf_coordinate_frame* frame,
      curf_precision sample,
      curf_precision geometry,
      curf_backprojection_backend backend,
      cudaStream_t stream,
      curf_backprojection_accumulator** output,
      const curf_midpoint_options* options = nullptr,
      curf_backprojection_model model = CURF_BACKPROJECTION_EFFECTIVE_CENTER,
      double minimum_leg_range = 0);

  void backprojection_accumulator_get_info(const curf_backprojection_accumulator* owner,
                                           curf_backprojection_accumulator_info* info);

  void backprojection_accumulator_get_midpoint_options(const curf_backprojection_accumulator* owner,
                                                       curf_midpoint_options* options);

  void backprojection_accumulator_replace_grid(curf_backprojection_accumulator* owner,
                                               const curf_image_grid* grid,
                                               cudaStream_t stream);

  void backprojection_accumulator_replace_points(curf_backprojection_accumulator* owner,
                                                 const DLTensor* points,
                                                 const curf_coordinate_frame* frame,
                                                 cudaStream_t stream);

  void backprojection_accumulator_scroll_rows(curf_backprojection_accumulator* owner,
                                              std::int64_t rows,
                                              cudaStream_t stream);

  void backprojection_accumulator_image_requirements(const curf_backprojection_accumulator* owner,
                                                     curf_tensor_requirements* output,
                                                     std::int64_t* shape,
                                                     std::uint64_t capacity);
}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_BACKPROJECTION_ACCUMULATOR_HPP_

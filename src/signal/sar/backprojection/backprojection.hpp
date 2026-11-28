// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_BACKPROJECTION_BACKPROJECTION_HPP_
#define CURF_SRC_DETAIL_BACKPROJECTION_BACKPROJECTION_HPP_

#include <cuda_runtime_api.h>

#include <cstddef>

#include "common/processing/cuda_tensor.hpp"
#include "curf/signal/sar.h"
#include "signal/sar/backprojection/geometry.hpp"

namespace curf::detail {

  /**
   * @brief Borrow validated tensor roles and original host controls for private strategy dispatch.
   *
   * Host grid storage is consumed during the launch call; payload views remain borrowed through
   * GPU completion. Keep controls in their original precision so each adapter preserves its own
   * conversion, phase and interpolation contract. This request owns no resources or image history.
   */
  struct BackprojectionRequest {
    TensorView profiles, positions, references, weights, image;
    const curf_image_grid* grid;
    double spacing, origin, frequency;
    bool accumulate = false;
    PointView points{};
    bool height_verified = false;  ///< Proof for immutable private retained points only.
  };

  /// @brief Submit checked fresh-image formation with separate float64 Tx/Rx legs.
  enum class TwoLegOutput { Overwrite, Add, Subtract };

  void validate_two_leg_config(const curf_image_grid& grid,
                               const curf_backprojection_config& config);
  void validate_two_leg_points(const PointView& points, const curf_backprojection_config& config);
  void validate_two_leg_request(const curf_backprojection_config& config,
                                const BackprojectionRequest& request);

  template <typename T>
  void launch_two_leg_backprojection(const curf_backprojection_config& config,
                                     const BackprojectionRequest& request,
                                     TensorView rx,
                                     cudaStream_t stream,
                                     TwoLegOutput output = TwoLegOutput::Overwrite);

  constexpr bool is_experimental_backprojection(curf_backprojection_backend backend) {
    return backend == CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED ||
           backend == CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED_PHASE_LUT_VECTORIZED;
  }

  template <typename T, typename G>
  void launch_experimental_backprojection(curf_backprojection_backend backend,
                                          const BackprojectionRequest& request,
                                          cudaStream_t stream);

  curf_midpoint_options midpoint_preset(curf_backprojection_backend backend);
  void validate_midpoint_options(const curf_midpoint_options& options);
  void validate_midpoint_height(curf_midpoint_height_mode height,
                                const curf_image_grid* grid,
                                PointView points,
                                cudaStream_t stream);

  struct PreparedMidpoint {
    double bias;
    cudaMemPool_t pool{};
    std::size_t range_bytes{}, image_bytes{}, weighted_bytes{}, lut_bytes{};
  };

  /// @brief Validate numerical controls and workspace before recording owner nodes.
  template <typename T, typename G>
  PreparedMidpoint prepare_backprojection_profile(const curf_midpoint_options& options,
                                                  const BackprojectionRequest& request,
                                                  cudaStream_t stream,
                                                  bool weighted);

  /// @brief Launch the upstream MatX engine with cuRF-owned workspace.
  template <typename T, typename G>
  void launch_backprojection_profile(const curf_midpoint_options& options,
                                     const BackprojectionRequest& request,
                                     const PreparedMidpoint& prepared,
                                     cudaStream_t stream);

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_BACKPROJECTION_BACKPROJECTION_HPP_

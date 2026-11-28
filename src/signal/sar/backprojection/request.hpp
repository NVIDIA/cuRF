// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_BACKPROJECTION_REQUEST_HPP_
#define CURF_SRC_DETAIL_BACKPROJECTION_REQUEST_HPP_

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "curf/error.hpp"
#include "signal/sar/backprojection/backprojection.hpp"

namespace curf::detail {
  /// @brief Validate/convert host controls and tensor roles before submitting configurable
  /// formation.
  template <typename T, typename G>
  BackprojectionRequest backprojection_request(const DLTensor* profiles,
                                               const DLTensor* positions,
                                               const DLTensor* references,
                                               const DLTensor* weights,
                                               const curf_image_grid* grid,
                                               const DLTensor* image,
                                               double spacing,
                                               double origin,
                                               double frequency,
                                               cudaStream_t stream,
                                               bool accumulate = false,
                                               const PointView* points = nullptr) {
    curf_error diagnostic = CURF_ERROR_INIT;
    if (!points) {
      const auto status = curf_image_grid_validate(grid, &diagnostic);
      if (status != CURF_SUCCESS) {
        throw curf::Error(status, diagnostic);
      }
    }
    const auto in = tensor_view(profiles, 2, kDLComplex, sizeof(T) * 16);
    const auto pos = tensor_view(positions, 2, kDLFloat, sizeof(G) * 8);
    const auto ref = tensor_view(references, 2, kDLFloat, sizeof(G) * 8);
    const auto out = tensor_view(image, 2, kDLComplex, sizeof(T) * 16);
    curf::detail::check_stream_context(stream);
    if (in.n1 < 1 || in.n1 > std::numeric_limits<int>::max() || pos.n0 != in.n0 ||
        ref.n0 != in.n0 || pos.n1 != 3 || ref.n1 != 3 ||
        out.n0 != (points ? points->rows : grid->rows) ||
        out.n1 != (points ? points->columns : grid->columns)) {
      throw std::invalid_argument("Backprojection role shapes do not match");
    }
    disjoint(in, out);
    disjoint(pos, out);
    disjoint(ref, out);
    if (points && metadata_regions_overlap(points->region, out.region))
      throw std::invalid_argument("Image output overlaps sample points");
    TensorView w;
    if (weights) {
      w = tensor_view(weights, 1, kDLFloat, sizeof(T) * 8);
      if (w.n0 != in.n0) {
        throw std::invalid_argument("Pulse weight count mismatch");
      }
      disjoint(w, out);
    }
    const curf::detail::BackprojectionRequest request{in,
                                                      pos,
                                                      ref,
                                                      w,
                                                      out,
                                                      grid,
                                                      spacing,
                                                      origin,
                                                      frequency,
                                                      accumulate,
                                                      points ? *points : PointView{}};
    return request;
  }

  inline TensorView receiver_view(const DLTensor* rx, const BackprojectionRequest& request) {
    if (!rx) throw std::invalid_argument("Explicit Tx/Rx requires receiver geometry");
    const auto receiver = tensor_view(rx, 2, kDLFloat, 64);
    if (receiver.n0 != request.profiles.n0 || receiver.n1 != 3)
      throw std::invalid_argument("Rx geometry must have shape [pulses,3]");
    disjoint(receiver, request.image);
    return receiver;
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_BACKPROJECTION_REQUEST_HPP_

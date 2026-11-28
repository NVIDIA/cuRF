// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/features.h"
#include "signal/sar/backprojection/backprojection.hpp"

namespace curf::detail {

  curf_midpoint_options midpoint_preset(curf_backprojection_backend backend) {
    if (is_experimental_backprojection(backend)) {
#if CURF_HAS_EXPERIMENTAL_BACKPROJECTION
      unsupported("Experimental backprojection requires an eager fresh-image call");
#else
      unsupported("Experimental backprojection requires CURF_BUILD_EXPERIMENTAL_BACKPROJECTION=ON");
#endif
    }
    switch (backend) {
      case CURF_BACKPROJECTION_DIRECT_FP64:
        return {};
      case CURF_BACKPROJECTION_DIRECT_MIXED:
        return {CURF_MIDPOINT_MIXED, 0, 0, 0};
      case CURF_BACKPROJECTION_DIRECT_FP64_PHASE_LUT:
        return {CURF_MIDPOINT_DOUBLE, CURF_MIDPOINT_PHASE_LUT, 0, 0};
      case CURF_BACKPROJECTION_DIRECT_MIXED_PHASE_LUT:
        return {CURF_MIDPOINT_MIXED, CURF_MIDPOINT_PHASE_LUT, 0, 0};
      case CURF_BACKPROJECTION_DIRECT_FP32:
        return {CURF_MIDPOINT_FLOAT, 0, 0, 0};
      case CURF_BACKPROJECTION_DIRECT_FP32_PHASE_LUT:
        return {CURF_MIDPOINT_FLOAT, CURF_MIDPOINT_PHASE_LUT, 0, 0};
      case CURF_BACKPROJECTION_DIRECT_COMPENSATED_PHASE_LUT:
        return {CURF_MIDPOINT_FLOAT_FLOAT, CURF_MIDPOINT_PHASE_LUT, 0, 0};
      case CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST:
        return {CURF_MIDPOINT_TAYLOR_FAST, CURF_MIDPOINT_PHASE_LUT, 0, 0};
      default:
        unsupported("Unknown midpoint backprojection backend");
    }
  }

  void validate_midpoint_options(const curf_midpoint_options& options) {
    if (options.compute_mode > CURF_MIDPOINT_FLOAT ||
        (options.features & ~CURF_MIDPOINT_PHASE_LUT) != 0 ||
        options.taylor_order > CURF_MIDPOINT_TAYLOR_THIRD_ORDER ||
        options.height_mode > CURF_MIDPOINT_HEIGHT_FIXED) {
      unsupported("Unknown midpoint backprojection setting");
    }
    if ((options.compute_mode == CURF_MIDPOINT_FLOAT_FLOAT ||
         options.compute_mode == CURF_MIDPOINT_TAYLOR_FAST) &&
        !(options.features & CURF_MIDPOINT_PHASE_LUT)) {
      unsupported("MatX FloatFloat and TaylorFast require the phase LUT");
    }
    if (options.taylor_order == CURF_MIDPOINT_TAYLOR_THIRD_ORDER &&
        options.compute_mode != CURF_MIDPOINT_TAYLOR_FAST) {
      unsupported("Third-order Taylor approximation requires MatX TaylorFast");
    }
  }
}  // namespace curf::detail

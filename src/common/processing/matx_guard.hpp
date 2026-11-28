// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_MATX_GUARD_HPP_
#define CURF_SRC_DETAIL_COMMON_MATX_GUARD_HPP_

#include <matx.h>

#include <utility>

#include "common/processing/diagnostics.hpp"
#include "curf/error.hpp"

namespace curf::detail {
  /// @brief Preserve MatX native failure details at the C diagnostic boundary.
  template <typename Function>
  void invoke_matx(Function&& function) {
    try {
      std::forward<Function>(function)();
    } catch (const matx::detail::matxException& failure) {
      const auto code = failure.e;
      const curf_status status =
          code == matx::matxOutOfMemory    ? CURF_ERROR_OUT_OF_MEMORY
          : code == matx::matxNotSupported ? CURF_ERROR_NOT_SUPPORTED
          : code == matx::matxCudaError    ? CURF_ERROR_CUDA
          : code == matx::matxInvalidParameter || code == matx::matxInvalidDim ||
                  code == matx::matxInvalidSize || code == matx::matxInvalidType
              ? CURF_ERROR_INVALID_ARGUMENT
              : CURF_ERROR_BACKEND;
      curf_error diagnostic = CURF_ERROR_INIT;
      write_error(&diagnostic, CURF_ERROR_DOMAIN_MATX, code, {}, failure.what());
      throw Error(status, diagnostic);
    }
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_MATX_GUARD_HPP_

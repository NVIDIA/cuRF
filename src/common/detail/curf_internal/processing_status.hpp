// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <curf/core/status.hpp>
#include <curf/error.hpp>
#include <new>
#include <stdexcept>
#include <utility>

namespace curf::internal {
  // The native Status borrows static text; never return a pointer into a temporary
  // curf_error. Preserve the category and use the caller's static context.
  inline Status processing_status(curf_status status, const char* context) noexcept {
    switch (status) {
      case CURF_SUCCESS:
        return success();
      case CURF_ERROR_INVALID_ARGUMENT:
        return invalid(context);
      case CURF_ERROR_NOT_SUPPORTED:
        return unsupported(context);
      case CURF_ERROR_OUT_OF_MEMORY:
        return failure(StatusCode::out_of_memory, context);
      case CURF_ERROR_CUDA:
      case CURF_ERROR_BACKEND:
        return failure(StatusCode::cuda_error, context);
      case CURF_ERROR_IO:
        return failure(StatusCode::io_error, context);
      default:
        return failure(StatusCode::internal, context);
    }
  }

  template <typename Function>
  Status processing_call(Function&& function, const char* context) noexcept {
    try {
      return std::forward<Function>(function)();
    } catch (const Error& error) {
      return processing_status(error.status(), context);
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, context);
    } catch (const std::invalid_argument&) {
      return invalid(context);
    } catch (...) {
      return failure(StatusCode::internal, context);
    }
  }
}  // namespace curf::internal

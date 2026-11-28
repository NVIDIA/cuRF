// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Status of a cuFFT result.
 */
#pragma once

#include <cufft.h>

#include <curf/core/status.hpp>

namespace curf::internal {
  // CUFFT_ALLOC_FAILED gives out_of_memory and any other failure cuda_error, both with
  // `message`, which must be static text. cuFFT results are not cudaError_t values, so they are
  // not passed through cuda_status.
  inline Status cufft_status(cufftResult result, const char* message) noexcept {
    if (result == CUFFT_SUCCESS) return success();
    return failure(
        result == CUFFT_ALLOC_FAILED ? StatusCode::out_of_memory : StatusCode::cuda_error,
        message);
  }
}  // namespace curf::internal

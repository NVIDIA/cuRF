// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Status constructors and checks; every SDK call reports errors this way.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <curf/core/types.hpp>
#include <curf/sdk/version.hpp>

namespace curf {
  /** The ok status, with the static message "ok". */
  constexpr Status success() noexcept { return {StatusCode::ok, "ok"}; }

  /** True when `value` carries StatusCode::ok; the message is not inspected. */
  constexpr bool is_ok(Status value) noexcept { return value.code == StatusCode::ok; }

  /**
   * A status with `code` and `message`. The message is stored by pointer, so it
   * must be static or registry-owned storage that outlives every copy.
   */
  constexpr Status failure(StatusCode code, const char* message) noexcept {
    return {code, message};
  }

  /** invalid_argument with `message`, which must be static text. */
  constexpr Status invalid(const char* message) noexcept {
    return failure(StatusCode::invalid_argument, message);
  }

  /** not_supported with `message`, which must be static text. */
  constexpr Status unsupported(const char* message) noexcept {
    return failure(StatusCode::not_supported, message);
  }

  /** work_limit with `message`, which must be static text. */
  constexpr Status work_limit(const char* message) noexcept {
    return failure(StatusCode::work_limit, message);
  }

  /**
   * Converts a CUDA runtime result: cudaSuccess gives ok, cudaErrorMemoryAllocation
   * out_of_memory, and every other error cuda_error with cudaGetErrorString's text.
   */
  inline Status cuda_status(cudaError_t error) noexcept {
    if (error == cudaSuccess) return success();
    return {error == cudaErrorMemoryAllocation ? StatusCode::out_of_memory : StatusCode::cuda_error,
            cudaGetErrorString(error)};
  }

  /**
   * The status of the last kernel launch on the calling host thread:
   * cuda_status(cudaGetLastError()).
   */
  inline Status launch_status() noexcept { return cuda_status(cudaGetLastError()); }

  /**
   * Checks planned work against `limits`. A negative limit or count is
   * invalid_argument; a count above its limit is work_limit. A zero limit
   * allows no work.
   */
  CURF_CORE_EXPORT Status check_work_limits(const WorkLimits& limits,
                                            std::int64_t carriers,
                                            std::int64_t paths,
                                            std::int64_t bytes) noexcept;
}  // namespace curf

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_DIAGNOSTICS_HPP_
#define CURF_SRC_DETAIL_COMMON_DIAGNOSTICS_HPP_

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string_view>

#include "curf/error.h"

namespace curf::detail {

  /// @brief Reset a supplied record without allocating or retaining thread-local state.
  inline void clear_error(curf_error* destination) noexcept {
    if (destination != nullptr) {
      *destination = curf_error CURF_ERROR_INIT;
    }
  }

  /// @brief Copy bounded text, always terminate it, and report byte truncation.
  template <std::size_t Capacity>
  bool copy_error_text(char (&destination)[Capacity], std::string_view source) noexcept {
    static_assert(Capacity > 0);
    const auto count = source.size() < Capacity ? source.size() : Capacity - 1;
    if (count > 0) {
      std::memcpy(destination, source.data(), count);
    }
    destination[count] = '\0';
    return source.size() >= Capacity;
  }

  // Private callers supply the reviewed native domain/code and strings. Stage the whole output
  // locally so an input view may refer to the previous diagnostic without being erased early.
  inline void write_error(curf_error* destination,
                          std::uint32_t domain,
                          std::int64_t native_code,
                          std::string_view operation,
                          std::string_view message) noexcept {
    if (destination == nullptr) {
      return;
    }
    curf_error result = CURF_ERROR_INIT;
    result.domain = domain;
    result.native_code = native_code;
    if (copy_error_text(result.operation, operation)) {
      result.flags |= CURF_ERROR_OPERATION_TRUNCATED;
    }
    if (copy_error_text(result.message, message)) {
      result.flags |= CURF_ERROR_MESSAGE_TRUNCATED;
    }
    *destination = result;
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_DIAGNOSTICS_HPP_

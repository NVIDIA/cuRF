// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @internal @brief Shared precision checks for the header-only numerical facades.
 */
#ifndef CURF_INCLUDE_CURF_DETAIL_NUMERIC_PRECISION_HPP_
#define CURF_INCLUDE_CURF_DETAIL_NUMERIC_PRECISION_HPP_

#include <dlpack/dlpack.h>

#include <type_traits>

#include "curf/error.hpp"

namespace curf::detail {
  template <typename T>
  void check_real_type(const DLTensor& tensor) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    if (tensor.dtype.code != kDLFloat || tensor.dtype.bits != sizeof(T) * 8 ||
        tensor.dtype.lanes != 1) {
      curf::detail::argument_error("check_real_type",
                                   "C++ precision does not match real tensor dtype");
    }
  }

  template <typename T, std::size_t N = sizeof("check_complex_type")>
  void check_complex_type(const DLTensor& tensor,
                          const char (&operation)[N] = "check_complex_type") {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    if (tensor.dtype.code != kDLComplex || tensor.dtype.bits != sizeof(T) * 16 ||
        tensor.dtype.lanes != 1) {
      curf::detail::argument_error(operation, "C++ precision does not match complex tensor dtype");
    }
  }

}  // namespace curf::detail
#endif  // CURF_INCLUDE_CURF_DETAIL_NUMERIC_PRECISION_HPP_

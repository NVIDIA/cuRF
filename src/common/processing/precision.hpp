// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_PRECISION_HPP_
#define CURF_SRC_DETAIL_COMMON_PRECISION_HPP_

#include <stdexcept>
#include <type_traits>

#include "curf/precision.h"

namespace curf::detail {

  template <typename T>
  constexpr curf_precision precision_for() noexcept {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    return std::is_same_v<T, float> ? CURF_PRECISION_FLOAT32 : CURF_PRECISION_FLOAT64;
  }

  inline void validate_precision(curf_precision precision) {
    if (precision != CURF_PRECISION_FLOAT32 && precision != CURF_PRECISION_FLOAT64) {
      throw std::invalid_argument("Component precision must be FLOAT32 or FLOAT64");
    }
  }

  inline void validate_sar_precisions(curf_precision sample, curf_precision geometry) {
    validate_precision(sample);
    validate_precision(geometry);
    if (sample == CURF_PRECISION_FLOAT64 && geometry == CURF_PRECISION_FLOAT32) {
      throw std::invalid_argument("SAR geometry precision cannot be coarser than samples");
    }
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_PRECISION_HPP_

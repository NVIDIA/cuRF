// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_DETAIL_GENERATED_REQUIREMENTS_HPP_
#define CURF_DETAIL_GENERATED_REQUIREMENTS_HPP_
#include <type_traits>

#include "curf/abi.hpp"
#include "curf/error.hpp"
#include "curf/precision.h"
#include "curf/requirements.hpp"

namespace curf::detail {
  template <typename T>
  constexpr curf_precision generated_precision() {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    return sizeof(T) == 4 ? CURF_PRECISION_FLOAT32 : CURF_PRECISION_FLOAT64;
  }

  template <typename Query>
  TensorRequirements generated_query(Query query) {
    check_contract();
    curf_tensor_requirements record{};
    curf_error error = CURF_ERROR_INIT;
    auto status = query(&record, nullptr, 0, &error);
    if (status != CURF_SUCCESS) throw curf::Error(status, error);
    TensorRequirements result{record.dtype,
                              std::vector<std::int64_t>(record.ndim),
                              record.minimum_alignment,
                              record.storage_bytes};
    status = query(&record, result.shape.data(), result.shape.size(), &error);
    if (status != CURF_SUCCESS) throw curf::Error(status, error);
    return result;
  }
}  // namespace curf::detail
#endif

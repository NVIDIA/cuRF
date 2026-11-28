// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_WINDOW_HOST_HPP_
#define CURF_SRC_DETAIL_WINDOW_HOST_HPP_

#include <cstdint>
#include <memory>
#include <vector>

#include "common/processing/scalar_controls.hpp"
#include "curf/signal/window.h"

namespace curf::detail {
  std::vector<double> window_values(const curf_window_spec* source, std::int64_t n);

  template <typename T>
  std::unique_ptr<std::vector<T>> host_window(const curf_window_spec* spec, std::int64_t n) {
    auto result = std::make_unique<std::vector<T>>();
    const auto values = window_values(spec, n);
    result->reserve(values.size());
    for (const auto value : values) {
      result->push_back(curf::detail::convert_control<T>(value, [](double) { return true; }));
    }
    return result;
  }

}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_WINDOW_HOST_HPP_

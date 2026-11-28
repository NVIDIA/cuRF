// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief JSON text of the wake's diagnostics records: numbers that strtod reads back to the
 * same double (null when not finite), pairs and lists.
 */
#pragma once

#include <cstddef>
#include <curf_internal/json.hpp>
#include <string>
#include <vector>

namespace curf::wake {

  using internal::json_number;

  inline std::string json_pair(const double (&values)[2]) {
    return "[" + json_number(values[0]) + "," + json_number(values[1]) + "]";
  }

  inline std::string json_list(const std::vector<double>& values) {
    std::string text = "[";
    for (std::size_t index = 0; index < values.size(); ++index)
      text += (index > 0 ? "," : "") + json_number(values[index]);
    return text + "]";
  }

  // The diagnostics line prefix shared by every record.
  inline constexpr char kDiagnosticsPrefix[] = "curf.wake.vessels diagnostics ";

}  // namespace curf::wake

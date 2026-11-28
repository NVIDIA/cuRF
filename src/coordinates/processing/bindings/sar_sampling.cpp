// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/precision.hpp"
#include "common/processing/requirements.hpp"
#include "curf/signal/sar.h"

/// @brief Derive uniform SAR profile range coordinates and carrier metadata.
extern "C" curf_status curf_derive_sar_range_sampling(curf_sar_range_profile_sampling* output,
                                                      double first,
                                                      double step,
                                                      std::int64_t n,
                                                      std::int64_t k,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_derive_sar_range_sampling", error, [=] {
    if (!output || !std::isfinite(first) || first <= 0 || !std::isfinite(step) || step <= 0 ||
        n < 1 || k < n || !std::isfinite(first + static_cast<double>(n - 1) * step)) {
      throw std::invalid_argument("Invalid ascending uniform SAR frequency sampling");
    }
    const double spacing = (149896229.0 / step) / static_cast<double>(k);
    const curf_sar_range_profile_sampling staged{spacing,
                                                 -(0.5 * static_cast<double>(k - 1) * spacing),
                                                 first + static_cast<double>(n / 2) * step};
    if (!(spacing > 0) || !std::isfinite(spacing) || !std::isfinite(staged.range_origin_m) ||
        !std::isfinite(staged.phase_reference_frequency_hz)) {
      throw std::invalid_argument("Derived SAR sampling is not finite and representable");
    }
    *output = staged;
  });
}

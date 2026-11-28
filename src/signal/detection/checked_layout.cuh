// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_DETECTION_CHECKED_LAYOUT_CUH_
#define CURF_SIGNAL_DETECTION_CHECKED_LAYOUT_CUH_

#include "common/processing/collection_layout.cuh"
#include "curf/signal/sparse.h"

namespace curf::detail::detection {
  using namespace curf::detail::collection;

  inline void check_selection(std::uint32_t ordering, std::uint32_t partial) {
    if ((ordering != CURF_DETECTION_SCAN_ORDER && ordering != CURF_DETECTION_POWER_DESCENDING) ||
        (partial != CURF_REQUIRE_COMPLETE && partial != CURF_ALLOW_PARTIAL))
      throw std::invalid_argument("Detection ordering or partial result policy is invalid");
  }

}  // namespace curf::detail::detection
#endif

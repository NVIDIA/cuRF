// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @internal @brief Shared precision checks used by focused signal headers.
 */
#ifndef CURF_INCLUDE_CURF_DETAIL_SIGNAL_PRECISION_HPP_
#define CURF_INCLUDE_CURF_DETAIL_SIGNAL_PRECISION_HPP_

#include "curf/detail/numeric_precision.hpp"

namespace curf::signal::detail {
  using curf::detail::check_complex_type;
  using curf::detail::check_real_type;
}  // namespace curf::signal::detail
#endif  // CURF_INCLUDE_CURF_DETAIL_SIGNAL_PRECISION_HPP_

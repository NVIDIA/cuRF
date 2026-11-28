// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/simulation/radio/receiver_effect.hpp>
namespace curf::scene::detail {
  // Per-block record and kernel bounds, separate from the configured runtime
  // memory and work budgets. FD collections larger than kMaximumWindows span
  // several blocks. kMaximumHistory counts nominal and fill sources in one
  // selected TX slice.
  inline constexpr std::size_t kMaximumWindows = radio::kMaximumEffectWindows;
  inline constexpr std::size_t kMaximumHistory = 2 * kMaximumWindows;
}  // namespace curf::scene::detail

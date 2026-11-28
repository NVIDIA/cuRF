// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cmath>
#include <cstdint>
#include <numbers>

namespace curf::detail {
  // Callers validate the positive length and root for their own profile.
  template <typename Complex>
  void generate_zadoff_chu_row(Complex* row, std::int64_t length, std::int64_t root) noexcept {
    if (length <= 0) return;
    using Real = typename Complex::value_type;
    const std::uint64_t modulus = 2 * static_cast<std::uint64_t>(length);
    const auto add = [modulus](std::uint64_t a, std::uint64_t b) {
      return a >= modulus - b ? a - (modulus - b) : a + b;
    };
    const auto bits = static_cast<std::uint64_t>(root);
    const std::uint64_t magnitude = root < 0 ? std::uint64_t{0} - bits : bits;
    const std::uint64_t reduced = magnitude % modulus;
    const std::uint64_t step = root < 0 && reduced ? modulus - reduced : reduced;
    const std::uint64_t twice_step = add(step, step);
    std::uint64_t numerator = 0;
    std::uint64_t delta = length % 2 ? twice_step : step;
    for (std::int64_t k = 0; k < length; ++k) {
      const long double phase = -std::numbers::pi_v<long double> * numerator / length;
      row[k] = {static_cast<Real>(std::cos(phase)), static_cast<Real>(std::sin(phase))};
      numerator = add(numerator, delta);
      delta = add(delta, twice_step);
    }
  }
}  // namespace curf::detail

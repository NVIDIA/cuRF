// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_C_API_COORDINATES_GREGORIAN_CALENDAR_HPP_
#define CURF_SRC_C_API_COORDINATES_GREGORIAN_CALENDAR_HPP_

#include <array>
#include <cstdint>

namespace curf::detail {

  // Private calendar arithmetic over the full int32 domain. The public epoch's supported
  // year range/numbering remains a separate validation policy. No historical claims,
  // time-scale conversion, time-of-day validation or leap-second lookup occur here.
  constexpr std::uint32_t gregorian_month_days(std::int32_t year, std::uint32_t month) noexcept {
    if (month < 1 || month > 12) {
      return 0;
    }
    constexpr std::array<std::uint32_t, 12> lengths{31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31};
    const bool leap = year % 4 == 0 && (year % 100 != 0 || year % 400 == 0);
    return lengths[month - 1] + (month == 2 && leap ? 1u : 0u);
  }

  constexpr bool gregorian_date_fields_match(std::int32_t year,
                                             std::uint32_t month,
                                             std::uint32_t day) noexcept {
    return day != 0 && day <= gregorian_month_days(year, month);
  }

}  // namespace curf::detail

#endif  // CURF_SRC_C_API_COORDINATES_GREGORIAN_CALENDAR_HPP_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>

#include "coordinates/processing/bindings/gregorian_calendar.hpp"

namespace {
  void require(bool condition, const char* message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }
}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Expected Gregorian calendar fixture path");
    std::ifstream input(argv[1]);
    std::size_t count = 0;
    require(static_cast<bool>(input >> count) && count > 0, "Missing calendar fixtures");
    std::size_t invalid_months = 0;
    for (std::size_t index = 0; index < count; ++index) {
      std::int32_t year = 0;
      std::uint32_t month = 0;
      std::uint32_t expected_days = 0;
      std::uint64_t mask = 0;
      require(static_cast<bool>(input >> year >> month >> expected_days >> mask),
              "Malformed calendar fixture");
      require(curf::detail::gregorian_month_days(year, month) == expected_days,
              "Month length disagreed with independent date construction");
      invalid_months += expected_days == 0 ? 1u : 0u;
      for (std::uint32_t day = 0; day < 34; ++day) {
        const bool expected = (mask & (std::uint64_t{1} << day)) != 0;
        require(curf::detail::gregorian_date_fields_match(year, month, day) == expected,
                "Date fields disagreed with independent date construction");
      }
      require(!curf::detail::gregorian_date_fields_match(year,
                                                         month,
                                                         std::numeric_limits<std::uint32_t>::max()),
              "UINT32_MAX day was accepted");
    }
    input >> std::ws;
    require(input.eof() && invalid_months > 0 && invalid_months < count,
            "Unexpected fixture data or missing valid/invalid coverage");
    std::cout << count << " independent Gregorian month fixtures and " << count * 35
              << " date-field checks passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}

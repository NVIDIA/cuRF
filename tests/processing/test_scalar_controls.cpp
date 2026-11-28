// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cfenv>  // NOLINT(build/c++11): standard floating-point environment tests.
#include <cstdint>
#include <exception>
#include <fstream>
#include <initializer_list>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/processing/scalar_controls.hpp"

namespace {

  struct Vector {
    std::uint64_t input;
    unsigned status;
    std::uint32_t output;
  };

  void require(bool condition, const char* message) {
    if (!condition) {
      throw std::runtime_error(message);
    }
  }

  template <typename Callable>
  void require_invalid(Callable call) {
    try {
      call();
    } catch (const std::invalid_argument&) {
      return;
    }
    throw std::runtime_error("Expected domain rejection");
  }

  class RestoreRounding {
   public:
    RestoreRounding() : original_(std::fegetround()) {}

    ~RestoreRounding() { std::fesetround(original_); }

   private:
    int original_;
  };

  void check_vector(const Vector& row) {
    const double value = std::bit_cast<double>(row.input);
    const auto any_finite = [](double) { return true; };
    unsigned observed = 0;
    std::uint32_t result = 0;
    try {
      result =
          std::bit_cast<std::uint32_t>(curf::detail::convert_control<float>(value, any_finite));
    } catch (const std::invalid_argument&) {
      observed = 1;
    } catch (const std::out_of_range&) {
      observed = 2;
    }
    if (observed != row.status || (observed == 0 && result != row.output)) {
      throw std::runtime_error("Scalar conversion disagrees with exact oracle; input bits=" +
                               std::to_string(row.input));
    }

    try {
      const auto converted = curf::detail::convert_control<double>(value, any_finite);
      require(row.status != 1 && std::bit_cast<std::uint64_t>(converted) == row.input,
              "Double control did not retain its representation");
    } catch (const std::invalid_argument&) {
      require(row.status == 1, "Finite double control was rejected");
    }
  }

  void check_domains() {
    const auto nonnegative = [](double value) { return value >= 0; };
    const auto positive = [](double value) { return value > 0; };
    const auto below_one = [](double value) { return value < 1; };
    constexpr double tiny = std::numeric_limits<double>::denorm_min();

    const auto zero = curf::detail::convert_control<float>(tiny, nonnegative);
    require(std::bit_cast<std::uint32_t>(zero) == 0, "Zero-permitting underflow failed");
    require_invalid([&] { curf::detail::convert_control<float>(tiny, positive); });
    require_invalid([&] { curf::detail::convert_control<float>(-tiny, nonnegative); });
    require_invalid([&] { curf::detail::convert_control<float>(-0.0, positive); });
    require_invalid([&] { curf::detail::convert_control<float>(0x1.ffffffp-1, below_one); });

    constexpr double smallest_float = 0x1p-149;
    const auto subnormal = curf::detail::convert_control<float>(smallest_float, positive);
    require(std::bit_cast<std::uint32_t>(subnormal) == 1, "Representable subnormal was lost");
    require(curf::detail::convert_control<double>(tiny, positive) == tiny,
            "Explicit double control lost precision");
  }

}  // namespace

int main(int argc, char** argv) {
  try {
    require(argc == 2, "Supply the exact-oracle fixture path");
    std::ifstream input(argv[1]);
    require(input.is_open(), "Cannot open exact conversion vectors");
    std::vector<Vector> rows;
    Vector row{};
    while (input >> std::hex >> row.input >> row.status >> row.output) {
      rows.push_back(row);
    }
    require(input.eof() && !rows.empty(), "Incomplete exact conversion vectors");
    RestoreRounding restore;
    for (const int mode : {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
      require(std::fesetround(mode) == 0, "Cannot select required host rounding mode");
      for (const auto& vector : rows) {
        check_vector(vector);
        require(std::fegetround() == mode, "Conversion changed caller rounding mode");
      }
      check_domains();
      require(std::fegetround() == mode, "Domain checks changed caller rounding mode");
    }
    std::cout << rows.size() << " oracle vectors passed in four rounding modes\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
  return 0;
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_SCALAR_CONTROLS_HPP_
#define CURF_SRC_DETAIL_COMMON_SCALAR_CONTROLS_HPP_

#include <bit>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace curf::detail {

  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559 &&
                std::numeric_limits<float>::digits == 24 &&
                std::numeric_limits<float>::max_exponent == 128);
  static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559 &&
                std::numeric_limits<double>::digits == 53 &&
                std::numeric_limits<double>::max_exponent == 1024);

  // Precondition: shift >= 1. The significand has at most 53 bits, so large shifts round to zero.
  constexpr std::uint64_t round_significand(std::uint64_t significand, unsigned shift) {
    if (shift >= 64) {
      return 0;
    }
    const auto quotient = significand >> shift;
    const auto remainder = significand & ((std::uint64_t{1} << shift) - 1);
    const auto halfway = std::uint64_t{1} << (shift - 1);
    return quotient + (remainder > halfway || (remainder == halfway && (quotient & 1)));
  }

  // Precondition: finite binary64 input inside binary32's finite range.
  // Integer rounding avoids changing or depending on the thread's floating-point environment.
  constexpr float round_control_to_float(double value) {
    const auto bits = std::bit_cast<std::uint64_t>(value);
    const auto sign = static_cast<std::uint32_t>(bits >> 32) & 0x80000000u;
    const auto exponent = static_cast<unsigned>((bits >> 52) & 0x7ffu);
    if (exponent == 0) {
      // Binary64 zero/subnormals are all smaller than half a binary32 subnormal.
      return std::bit_cast<float>(sign);
    }
    const auto significand = (bits & 0x000fffffffffffffull) | (std::uint64_t{1} << 52);
    const int power = static_cast<int>(exponent) - 1023;
    if (power < -126) {
      // Binary32 subnormal units are 2^-149; its top carry is the smallest normal.
      const auto fraction = round_significand(significand, static_cast<unsigned>(-97 - power));
      return std::bit_cast<float>(sign | static_cast<std::uint32_t>(fraction));
    }
    auto rounded = round_significand(significand, 29);
    auto output_exponent = static_cast<std::uint32_t>(power + 127);
    if (rounded == (std::uint64_t{1} << 24)) {
      rounded >>= 1;
      ++output_exponent;
    }
    const auto fraction = static_cast<std::uint32_t>(rounded) & 0x007fffffu;
    return std::bit_cast<float>(sign | (output_exponent << 23) | fraction);
  }

  // A control supplies a pure domain predicate accepting double. Validate both representations:
  // a positive-only control rejects rounded zero; a zero-permitting control accepts underflow.
  // These private exceptions await translation by the reviewed C diagnostic boundary.
  template <typename T, typename Predicate>
  T convert_control(double value, Predicate valid) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    const auto magnitude = std::bit_cast<std::uint64_t>(value) & 0x7fffffffffffffffull;
    if (magnitude >= 0x7ff0000000000000ull || !valid(value)) {
      throw std::invalid_argument("Host control is non-finite or outside its domain");
    }
    if constexpr (std::is_same_v<T, float>) {
      constexpr auto maximum =
          std::bit_cast<std::uint64_t>(static_cast<double>(std::numeric_limits<float>::max()));
      if (magnitude > maximum) {
        throw std::out_of_range("Host control exceeds the component type's finite range");
      }
      const float converted = round_control_to_float(value);
      if (!valid(static_cast<double>(converted))) {
        throw std::invalid_argument("Rounded host control is outside its domain");
      }
      return converted;
    } else {
      return value;
    }
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_SCALAR_CONTROLS_HPP_

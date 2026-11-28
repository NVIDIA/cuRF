// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_INCLUDE_CURF_DETAIL_DTYPE_HPP_
#define CURF_INCLUDE_CURF_DETAIL_DTYPE_HPP_

#include <dlpack/dlpack.h>

#include <complex>
#include <cstdint>
#include <type_traits>

namespace curf::detail {

  // cpplint 2.0.2 does not recognize concept-expression continuation indentation.
  // NOLINTBEGIN(whitespace/indent_namespace)
  template <typename T>
  concept DescriptorScalar =
      !std::is_const_v<T> && !std::is_volatile_v<T> &&
      (std::is_same_v<T, float> || std::is_same_v<T, double> ||
       std::is_same_v<T, std::complex<float>> || std::is_same_v<T, std::complex<double>> ||
       std::is_same_v<T, std::int8_t> || std::is_same_v<T, std::int16_t> ||
       std::is_same_v<T, std::int32_t> || std::is_same_v<T, std::int64_t> ||
       std::is_same_v<T, std::uint8_t> || std::is_same_v<T, std::uint16_t> ||
       std::is_same_v<T, std::uint32_t> || std::is_same_v<T, std::uint64_t> ||
       std::is_same_v<T, bool>);

  // NOLINTEND

  // Descriptor construction support only; operations enforce their own numerical dtype contracts.
  constexpr bool is_descriptor_dtype_supported(DLDataType dtype) noexcept {
    if (dtype.lanes != 1) {
      return false;
    }
    switch (dtype.code) {
      case kDLInt:
      case kDLUInt:
        return dtype.bits == 8 || dtype.bits == 16 || dtype.bits == 32 || dtype.bits == 64;
      case kDLFloat:
        return dtype.bits == 32 || dtype.bits == 64;
      case kDLComplex:
        return dtype.bits == 64 || dtype.bits == 128;
      case kDLBool:
        return dtype.bits == 8;
      default:
        return false;
    }
  }

  template <typename T>
  constexpr DLDataType descriptor_dtype_for() noexcept {
    using Value = std::remove_cv_t<T>;
    constexpr bool signed_integer =
        std::is_same_v<Value, std::int8_t> || std::is_same_v<Value, std::int16_t> ||
        std::is_same_v<Value, std::int32_t> || std::is_same_v<Value, std::int64_t>;
    constexpr bool unsigned_integer =
        std::is_same_v<Value, std::uint8_t> || std::is_same_v<Value, std::uint16_t> ||
        std::is_same_v<Value, std::uint32_t> || std::is_same_v<Value, std::uint64_t>;
    if constexpr (std::is_same_v<Value, float>) {
      static_assert(sizeof(Value) == 4);
      return {kDLFloat, 32, 1};
    } else if constexpr (std::is_same_v<Value, double>) {
      static_assert(sizeof(Value) == 8);
      return {kDLFloat, 64, 1};
    } else if constexpr (std::is_same_v<Value, std::complex<float>>) {
      static_assert(sizeof(Value) == 8);
      return {kDLComplex, 64, 1};
    } else if constexpr (std::is_same_v<Value, std::complex<double>>) {
      static_assert(sizeof(Value) == 16);
      return {kDLComplex, 128, 1};
    } else if constexpr (std::is_same_v<Value, bool>) {
      static_assert(sizeof(Value) == 1);
      return {kDLBool, 8, 1};
    } else if constexpr (signed_integer) {
      return {kDLInt, sizeof(Value) * 8, 1};
    } else if constexpr (unsigned_integer) {
      return {kDLUInt, sizeof(Value) * 8, 1};
    } else {
      static_assert(!std::is_same_v<Value, Value>, "Unsupported descriptor scalar type");
    }
  }

}  // namespace curf::detail

#endif  // CURF_INCLUDE_CURF_DETAIL_DTYPE_HPP_

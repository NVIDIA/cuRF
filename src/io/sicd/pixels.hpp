// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_PIXELS_HPP_
#define CURF_SRC_IO_SICD_PIXELS_HPP_

#include <array>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace curf::io::sicd::detail {
  inline constexpr std::size_t chunk_bytes = 4 * 1024 * 1024;
  using StoredPixel = std::array<std::byte, 8>;

  static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
  static_assert(sizeof(double) == 8 && std::numeric_limits<double>::is_iec559);

  inline void encode_component(std::byte* out, float value) noexcept {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    out[0] = static_cast<std::byte>((bits >> 24) & 0xffu);
    out[1] = static_cast<std::byte>((bits >> 16) & 0xffu);
    out[2] = static_cast<std::byte>((bits >> 8) & 0xffu);
    out[3] = static_cast<std::byte>(bits & 0xffu);
  }

  inline float decode_component(const std::byte* in) noexcept {
    const auto bits = (std::to_integer<std::uint32_t>(in[0]) << 24) |
                      (std::to_integer<std::uint32_t>(in[1]) << 16) |
                      (std::to_integer<std::uint32_t>(in[2]) << 8) |
                      std::to_integer<std::uint32_t>(in[3]);
    return std::bit_cast<float>(bits);
  }

  inline StoredPixel encode_pixel(float real, float imag) noexcept {
    StoredPixel result{};
    encode_component(result.data(), real);
    encode_component(result.data() + 4, imag);
    return result;
  }

  /// @brief Select nearest-even once per narrowing pass, restoring the caller's rounding mode.
  /// Build call sites with floating-point environment access enabled.
  class NearestEven {
   public:
    NearestEven() : previous_(std::fegetround()) {
      if (previous_ == -1 || std::fesetround(FE_TONEAREST) != 0) {
        throw std::runtime_error("Unable to select nearest-even rounding for SICD");
      }
    }

    NearestEven(const NearestEven&) = delete;
    NearestEven& operator=(const NearestEven&) = delete;

    ~NearestEven() { std::fesetround(previous_); }

    float narrow(double value) const {
      constexpr double limit = std::numeric_limits<float>::max();
      if (!std::isfinite(value) || value < -limit || value > limit) {
        throw std::invalid_argument("SICD complex128 component is nonfinite or out of range");
      }
      return static_cast<float>(value);
    }

   private:
    int previous_;
  };
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_PIXELS_HPP_

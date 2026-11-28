// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_CONSUMERS_COMMON_SAR_BACKEND_HPP_
#define CURF_TESTS_CONSUMERS_COMMON_SAR_BACKEND_HPP_

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string_view>
#include <system_error>

#include "curf/signal/sar_processing.hpp"

namespace curf_example {
  using Backend = curf::signal::BackprojectionBackend;

  /// @brief Prefer a named midpoint backend. Numeric selectors are still accepted.
  inline Backend backend_argument(int argc, char** argv) {
    if (argc == 1) return Backend::block_taylor_fast;
    if (argc != 2) throw std::invalid_argument("Usage: example [backend-name]");
    const std::string_view text(argv[1]);
    if (text == "direct_fp64") return Backend::direct_fp64;
    if (text == "direct_mixed") return Backend::direct_mixed;
    if (text == "direct_fp64_phase_lut") return Backend::direct_fp64_phase_lut;
    if (text == "direct_mixed_phase_lut") return Backend::direct_mixed_phase_lut;
    if (text == "direct_fp32") return Backend::direct_fp32;
    if (text == "direct_fp32_phase_lut") return Backend::direct_fp32_phase_lut;
    if (text == "direct_compensated_phase_lut") return Backend::direct_compensated_phase_lut;
    if (text == "block_taylor_fast") return Backend::block_taylor_fast;
    if (text == "block_taylor_expanded_fused") return Backend::block_taylor_expanded_fused;
    if (text == "block_taylor_expanded_fused_phase_lut_vectorized")
      return Backend::block_taylor_expanded_fused_phase_lut_vectorized;
    std::uint32_t value = 0;
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc() || result.ptr != text.data() + text.size())
      throw std::invalid_argument("Unknown midpoint backend");
    return static_cast<Backend>(value);
  }

}  // namespace curf_example
#endif  // CURF_TESTS_CONSUMERS_COMMON_SAR_BACKEND_HPP_

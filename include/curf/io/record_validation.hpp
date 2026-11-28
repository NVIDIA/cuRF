// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cmath>
#include <cstring>
#include <curf/contracts/data.hpp>
#include <curf/core/tensor.hpp>
#include <initializer_list>
namespace curf::scene::detail::processing {
  // Compare every signal quantity and sampling field. Two unspecified (NaN)
  // NESZ values compare equal.
  inline bool identical_signal(const SignalBlockHeader& left,
                               const SignalBlockHeader& right) noexcept {
    return left.contract == right.contract && left.block_index == right.block_index &&
           left.receiver_id == right.receiver_id && left.domain == right.domain &&
           left.unit == right.unit && left.dtype == right.dtype &&
           left.window_order == right.window_order && left.n_ch == right.n_ch &&
           left.n_win == right.n_win && left.n_samp == right.n_samp && left.axis0 == right.axis0 &&
           left.axis_step == right.axis_step && left.noise_power == right.noise_power &&
           (left.nesz_m2 == right.nesz_m2 ||
            (std::isnan(left.nesz_m2) && std::isnan(right.nesz_m2))) &&
           left.cal_constant == right.cal_constant && left.phase_sgn == right.phase_sgn &&
           left.chirps_per_loop == right.chirps_per_loop && left.loops == right.loops;
  }

  // The host_* readers copy one element of a validated host view without
  // assuming pointer alignment.
  inline double host_double(const TensorView& view, std::size_t index) noexcept {
    double result = 0;
    std::memcpy(&result,
                static_cast<const std::byte*>(view.data) + index * sizeof(result),
                sizeof(result));
    return result;
  }

  inline std::int64_t host_id(const TensorView& view, std::size_t index) noexcept {
    std::int64_t result = 0;
    std::memcpy(&result,
                static_cast<const std::byte*>(view.data) + index * sizeof(result),
                sizeof(result));
    return result;
  }

  inline std::uint32_t host_u32(const TensorView& view, std::size_t index) noexcept {
    std::uint32_t result = 0;
    std::memcpy(&result,
                static_cast<const std::byte*>(view.data) + index * sizeof(result),
                sizeof(result));
    return result;
  }

  // Check an input's dtype, device and dense shape (metadata only).
  inline Status shape(const TensorView& value,
                      DType dtype,
                      Device device,
                      std::initializer_list<std::int64_t> dims) noexcept {
    if (value.rank != dims.size() || value.dtype != dtype || value.device != device)
      return invalid("processing input type/rank differs");
    std::size_t axis = 0;
    for (const std::int64_t length : dims)
      if (value.shape[axis++] != length) return invalid("processing input shape differs");
    return validate_dense_view(value);
  }

}  // namespace curf::scene::detail::processing

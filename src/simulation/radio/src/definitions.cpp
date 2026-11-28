// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Reads array geometry into body-frame receive element offsets.
 *
 * PD and FMCW setup call this host reader on an IArrayGeometry model. It
 * rejects pattern IDs and channel weights the radio adapters cannot honor, so
 * a provider's element patterns or combining are never silently dropped.
 */
#include <cmath>
#include <curf/simulation/radio/definitions.hpp>
#include <limits>
#include <utility>

namespace curf::radio {
  Status receive_element_offsets(const IArrayGeometry& model,
                                 std::int32_t maximum_elements,
                                 std::vector<std::array<double, 3>>& output) noexcept {
    const std::int32_t count = model.elements();
    if (maximum_elements < 1 || count < 1)
      return failure(StatusCode::invalid_argument,
                     "array element count and caller limit must be positive");
    if (count > maximum_elements)
      return failure(StatusCode::not_supported, "array element count exceeds this adapter's limit");

    const auto size = static_cast<std::size_t>(count);
    std::vector<std::array<double, 3>> offsets;
    std::vector<std::uint32_t> patterns;
    std::vector<c64> weights;
    if (size > offsets.max_size() || size > patterns.max_size() || size > weights.max_size() / size)
      return failure(StatusCode::invalid_argument, "array setup storage size overflows");
    try {
      offsets.resize(size);
      patterns.resize(size);
      weights.resize(size * size);
    } catch (...) {
      return failure(StatusCode::out_of_memory, "array setup storage allocation failed");
    }

    // The provider fills private storage (f64[E,3] positions, u32[E] pattern
    // IDs, c64[E,E] beam-zero weights), so a provider error never touches output.
    TensorView positions{offsets.data(), DType::f64, Device::host, 2, 0, -1, {count, 3}};
    TensorView pattern_ids{patterns.data(), DType::u32, Device::host, 1, 0, -1, {count}};
    TensorView channel_weights{weights.data(), DType::c64, Device::host, 2, 0, -1, {count, count}};
    Status status = model.element_layout(positions, pattern_ids);
    if (is_ok(status)) status = model.channel_weights(0, channel_weights);
    if (!is_ok(status)) return status;

    // The adapters map one element to one output channel, which only identity
    // weights and pattern ID zero preserve. Device geometry caches are float.
    for (std::size_t row = 0; row < size; ++row) {
      if (patterns[row] != 0)
        return failure(StatusCode::not_supported, "radio adapter requires array pattern ID zero");
      for (double value : offsets[row])
        if (!std::isfinite(value) || std::abs(value) > std::numeric_limits<float>::max())
          return failure(StatusCode::invalid_argument,
                         "array offset must be finite and representable");
      for (std::size_t column = 0; column < size; ++column)
        if (weights[row * size + column] != c64(row == column ? 1 : 0, 0))
          return failure(StatusCode::not_supported,
                         "radio adapter requires identity array channel weights");
    }

    output = std::move(offsets);
    return success();
  }
}  // namespace curf::radio

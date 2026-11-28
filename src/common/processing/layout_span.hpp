// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_LAYOUT_SPAN_HPP_
#define CURF_SRC_DETAIL_COMMON_LAYOUT_SPAN_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/metadata_regions.hpp"

namespace curf::detail {

  // Reachable byte interval relative to logical element zero: [-before, after).
  // An empty tensor touches no bytes. This is metadata arithmetic, not an allocation check.
  struct LayoutSpan {
    bool empty;
    std::uint64_t before;
    std::uint64_t after;
  };

  /// @brief Add unsigned byte quantities while rejecting representational overflow.
  inline std::uint64_t checked_span_add(std::uint64_t left, std::uint64_t right) {
    if (right > std::numeric_limits<std::uint64_t>::max() - left) {
      throw std::out_of_range("Tensor byte span addition overflow");
    }
    return left + right;
  }

  /// @brief Multiply unsigned extents/byte widths without wrapping.
  inline std::uint64_t checked_span_multiply(std::uint64_t left, std::uint64_t right) {
    if (right != 0 && left > std::numeric_limits<std::uint64_t>::max() / right) {
      throw std::out_of_range("Tensor byte span multiplication overflow");
    }
    return left * right;
  }

  /// @brief Bound reachable bytes for signed/broadcast strides without touching payloads.
  inline LayoutSpan analyze_layout_span(std::span<const std::int64_t> shape,
                                        std::span<const std::int64_t> strides,
                                        std::uint64_t element_bytes) {
    if (shape.size() != strides.size() || element_bytes == 0) {
      throw std::invalid_argument("Tensor axis counts or element size are invalid");
    }
    bool empty = false;
    for (const auto extent : shape) {
      if (extent < 0) {
        throw std::invalid_argument("Tensor extent is negative");
      }
      empty |= extent == 0;
    }
    if (empty) {
      return {true, 0, 0};
    }
    LayoutSpan result{false, 0, element_bytes};
    for (std::size_t axis = 0; axis < shape.size(); ++axis) {
      const auto stride = strides[axis];
      // Avoid signed negation of INT64_MIN. Singleton strides have no effect on the span.
      const auto magnitude = stride < 0 ? static_cast<std::uint64_t>(-(stride + 1)) + 1
                                        : static_cast<std::uint64_t>(stride);
      const auto distance = checked_span_multiply(
          checked_span_multiply(static_cast<std::uint64_t>(shape[axis] - 1), magnitude),
          element_bytes);
      if (stride < 0) {
        result.before = checked_span_add(result.before, distance);
      } else {
        result.after = checked_span_add(result.after, distance);
      }
    }
    // A single addressable byte interval must also have a representable total width.
    static_cast<void>(checked_span_add(result.before, result.after));
    return result;
  }

  /// @brief Check every stored compact stride, including empty-axis conventions.
  inline void validate_compact_strides(std::span<const std::int64_t> shape) {
    for (const auto extent : shape) {
      if (extent < 0) {
        throw std::invalid_argument("Tensor extent is negative");
      }
    }
    std::int64_t stride = 1;
    for (std::size_t axis = shape.size(); axis > 1; --axis) {
      const auto factor = shape[axis - 1] > 0 ? shape[axis - 1] : 1;
      if (factor > std::numeric_limits<std::int64_t>::max() / stride) {
        throw std::out_of_range("Compact tensor stride exceeds INT64_MAX");
      }
      stride *= factor;
    }
  }

  // Private preconditions: validated shape/stride products, adequate output capacity, readable
  // input and writable output arrays that are disjoint and not concurrently mutated.
  inline void write_compact_strides_unchecked(std::span<const std::int64_t> shape,
                                              std::span<std::int64_t> output) noexcept {
    std::int64_t stride = 1;
    for (std::size_t axis = shape.size(); axis > 0; --axis) {
      output[axis - 1] = stride;
      if (axis > 1) {
        stride *= shape[axis - 1] > 0 ? shape[axis - 1] : 1;
      }
    }
  }

  // Private metadata builder, not the public initializer. Validate before publishing;
  // leave extra capacity untouched. Compare only the used output prefix against shape.
  inline void make_compact_strides(std::span<const std::int64_t> shape,
                                   std::span<std::int64_t> output) {
    if (output.size() < shape.size()) {
      throw std::invalid_argument("Compact stride storage is too small");
    }
    require_disjoint_metadata(metadata_region_for(shape),
                              metadata_region_for(output.first(shape.size())));
    validate_compact_strides(shape);
    write_compact_strides_unchecked(shape, output);
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_LAYOUT_SPAN_HPP_

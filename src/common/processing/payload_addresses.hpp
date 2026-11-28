// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_PAYLOAD_ADDRESSES_HPP_
#define CURF_SRC_DETAIL_COMMON_PAYLOAD_ADDRESSES_HPP_

#include <cstdint>
#include <limits>
#include <stdexcept>

#include "common/processing/layout_span.hpp"
#include "common/processing/metadata_regions.hpp"

namespace curf::detail {

  struct PayloadAddresses {
    std::uintptr_t data;
    std::uint64_t byte_offset;
    MetadataRegion reachable;
  };

  // Pure integer preflight. A representable address need not refer to accessible storage.
  // Empty normalization follows shape/stride validation; no payload pointers are dereferenced.
  inline PayloadAddresses check_payload_addresses(std::uintptr_t data,
                                                  std::uint64_t byte_offset,
                                                  LayoutSpan span) {
    if (span.empty) {
      return {0, 0, make_metadata_region(0, 0)};
    }
    if (data == 0 || span.after == 0) {
      throw std::invalid_argument("Nonempty tensor requires data and a nonempty byte span");
    }
    static_cast<void>(checked_span_add(span.before, span.after));
    constexpr auto maximum = std::numeric_limits<std::uintptr_t>::max();
    if (byte_offset > maximum - data) {
      throw std::out_of_range("Tensor data plus byte offset overflows uintptr_t");
    }
    const auto origin = data + static_cast<std::uintptr_t>(byte_offset);
    if (span.before > origin || span.after - 1 > maximum - origin) {
      throw std::out_of_range("Reachable tensor addresses exceed uintptr_t range");
    }
    return {data,
            byte_offset,
            {origin - static_cast<std::uintptr_t>(span.before),
             origin + static_cast<std::uintptr_t>(span.after - 1),
             false}};
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_PAYLOAD_ADDRESSES_HPP_

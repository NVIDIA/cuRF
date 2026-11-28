// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_METADATA_REGIONS_HPP_
#define CURF_SRC_DETAIL_COMMON_METADATA_REGIONS_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace curf::detail {

  // Integer address intervals avoid pointer ordering/subtraction across unrelated objects.
  // These checks cannot establish host readability, writability, alignment or lifetime.
  struct MetadataRegion {
    std::uintptr_t first;
    std::uintptr_t last;
    bool empty;
  };

  /// @brief Build a checked inclusive integer address interval; zero bytes means unused.
  inline MetadataRegion make_metadata_region(std::uintptr_t address, std::uintptr_t bytes) {
    if (bytes == 0) {
      return {address, address, true};
    }
    if (bytes - 1 > std::numeric_limits<std::uintptr_t>::max() - address) {
      throw std::out_of_range("Metadata address range overflows uintptr_t");
    }
    return {address, address + (bytes - 1), false};
  }

  /// @brief Check a metadata array byte count before constructing its address interval.
  inline std::uintptr_t metadata_array_bytes(std::size_t count, std::size_t element_bytes) {
    if (element_bytes != 0 && count > std::numeric_limits<std::uintptr_t>::max() / element_bytes) {
      throw std::out_of_range("Metadata array byte size overflows uintptr_t");
    }
    return count * element_bytes;
  }

  /// @brief Describe the used byte region of a borrowed host metadata span.
  template <typename T>
  MetadataRegion metadata_region_for(std::span<T> elements) {
    return make_metadata_region(reinterpret_cast<std::uintptr_t>(elements.data()),
                                metadata_array_bytes(elements.size(), sizeof(T)));
  }

  /// @brief Compare integer intervals without ordering unrelated C++ pointers.
  inline bool metadata_regions_overlap(MetadataRegion left, MetadataRegion right) noexcept {
    return !left.empty && !right.empty && left.first <= right.last && right.first <= left.last;
  }

  /// @brief Reject overlapping writable metadata before any output is published.
  inline void require_disjoint_metadata(MetadataRegion left, MetadataRegion right) {
    if (metadata_regions_overlap(left, right)) {
      throw std::invalid_argument("Writable initializer metadata overlaps another region");
    }
  }

  // Pure preflight. A distinct optional diagnostic is a caller precondition, not an output
  // that this helper may safely use to report its own overlap. Empty regions are unused.
  inline void validate_initializer_metadata_regions(MetadataRegion descriptor,
                                                    MetadataRegion shape,
                                                    MetadataRegion borrowed_strides,
                                                    MetadataRegion generated_strides) {
    require_disjoint_metadata(descriptor, shape);
    require_disjoint_metadata(descriptor, borrowed_strides);
    require_disjoint_metadata(descriptor, generated_strides);
    require_disjoint_metadata(generated_strides, shape);
    require_disjoint_metadata(generated_strides, borrowed_strides);
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_METADATA_REGIONS_HPP_

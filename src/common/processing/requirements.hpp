// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_REQUIREMENTS_HPP_
#define CURF_SRC_DETAIL_COMMON_REQUIREMENTS_HPP_

#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/layout_span.hpp"
#include "common/processing/metadata_regions.hpp"
#include "curf/requirements.h"

namespace curf::detail {

  // The operation validates its supported dtype and supplies its element byte width.
  // No descriptor-helper dtype policy or backend alignment is imposed here.
  inline std::uint64_t compact_storage_bytes(std::span<const std::int64_t> shape,
                                             std::uint64_t element_bytes) {
    if (shape.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        element_bytes == 0) {
      throw std::invalid_argument("Requirements rank or element size is invalid");
    }
    bool empty = false;
    for (const auto extent : shape) {
      if (extent < 0) {
        throw std::invalid_argument("Requirements extent is negative");
      }
      empty |= extent == 0;
    }
    if (empty) {
      return 0;
    }
    auto bytes = element_bytes;
    for (const auto extent : shape) {
      bytes = checked_span_multiply(bytes, static_cast<std::uint64_t>(extent));
    }
    return bytes;
  }

  // Preparation validates one output group without publishing. All borrowed metadata must
  // remain readable and unchanged through publication. For multi-output queries, the adapter
  // also checks cross-group writable overlaps and prepares every group before publishing any.
  struct PreparedTensorRequirements {
    curf_tensor_requirements record;
    std::span<const std::int64_t> shape;
    curf_tensor_requirements* destination;
    std::span<std::int64_t> shape_output;

    /// @brief Publish an already validated record/shape group without further failure points.
    void publish() const noexcept {
      for (std::size_t axis = 0; axis < shape_output.size(); ++axis) {
        shape_output[axis] = shape[axis];
      }
      *destination = record;
    }
  };

  /// @brief Validate one sizing-query output group and stage it for nonthrowing publication.
  inline PreparedTensorRequirements prepare_tensor_requirements(
      DLDataType dtype,
      std::span<const std::int64_t> shape,
      std::uint64_t element_bytes,
      std::uint64_t minimum_alignment,
      curf_tensor_requirements* destination,
      std::int64_t* shape_storage,
      std::uint64_t shape_capacity,
      std::span<const MetadataRegion> borrowed_metadata = {}) {
    if (shape.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max()) ||
        destination == nullptr || minimum_alignment == 0 ||
        (minimum_alignment & (minimum_alignment - 1)) != 0) {
      throw std::invalid_argument("Requirements destination or alignment is invalid");
    }
    if ((shape_storage == nullptr && shape_capacity != 0) ||
        (shape_storage != nullptr && shape_capacity < shape.size())) {
      throw std::invalid_argument("Requirements shape storage or capacity is invalid");
    }
    const auto output = shape_storage == nullptr
                            ? std::span<std::int64_t>{}
                            : std::span<std::int64_t>(shape_storage, shape.size());
    const auto record_region = metadata_region_for(std::span(destination, 1));
    const auto shape_region = metadata_region_for(output);
    const auto input_region = metadata_region_for(shape);
    require_disjoint_metadata(record_region, shape_region);
    require_disjoint_metadata(record_region, input_region);
    require_disjoint_metadata(shape_region, input_region);
    for (const auto input : borrowed_metadata) {
      require_disjoint_metadata(record_region, input);
      require_disjoint_metadata(shape_region, input);
    }
    const curf_tensor_requirements staged{dtype,
                                          static_cast<std::int32_t>(shape.size()),
                                          minimum_alignment,
                                          compact_storage_bytes(shape, element_bytes)};
    return {staged, shape, destination, output};
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_COMMON_REQUIREMENTS_HPP_

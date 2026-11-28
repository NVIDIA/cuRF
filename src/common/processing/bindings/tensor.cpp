// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/tensor.h"

#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/diagnostics.hpp"
#include "common/processing/layout_span.hpp"
#include "common/processing/metadata_regions.hpp"
#include "common/processing/payload_addresses.hpp"
#include "curf/detail/dtype.hpp"
#include "curf/error.h"
#include "curf/error.hpp"

namespace {

  /// @brief Check shared initializer metadata without touching payloads or querying CUDA.
  void validate_common(std::int32_t ndim,
                       const std::int64_t* shape,
                       DLDataType dtype,
                       DLDevice device,
                       const DLTensor* destination) {
    if (destination == nullptr || ndim < 0 || (ndim > 0 && shape == nullptr)) {
      throw std::invalid_argument("Required tensor destination, rank or shape is invalid");
    }
    if (!curf::detail::is_descriptor_dtype_supported(dtype)) {
      throw std::invalid_argument("Tensor descriptor dtype is outside the supported helper set");
    }
    switch (device.device_type) {
      case kDLCPU:
      case kDLCUDAHost:
      case kDLCUDAManaged:
        if (device.device_id != 0) {
          throw std::invalid_argument(
              "CPU, CUDAHost and CUDAManaged metadata requires device ID 0");
        }
        break;
      case kDLCUDA:
        if (device.device_id < 0) {
          throw std::invalid_argument("CUDA metadata requires a nonnegative device ordinal");
        }
        break;
      default: {
        curf_error diagnostic = CURF_ERROR_INIT;
        curf::detail::write_error(&diagnostic,
                                  CURF_ERROR_DOMAIN_NONE,
                                  0,
                                  {},
                                  "Tensor descriptor device kind is not supported");
        throw curf::Error(CURF_ERROR_NOT_SUPPORTED, diagnostic);
      }
    }
  }

  /// @brief Check descriptor/axis output separation before either initializer publishes metadata.
  void validate_regions(DLTensor* destination,
                        std::span<const std::int64_t> shape,
                        std::span<const std::int64_t> borrowed_strides,
                        std::span<std::int64_t> generated_strides) {
    curf::detail::validate_initializer_metadata_regions(
        curf::detail::metadata_region_for(std::span(destination, 1)),
        curf::detail::metadata_region_for(shape),
        curf::detail::metadata_region_for(borrowed_strides),
        curf::detail::metadata_region_for(generated_strides));
  }

}  // namespace

/// @brief Validate all borrowed metadata before publishing an explicit-stride descriptor.
extern "C" curf_status curf_tensor_init(void* data,
                                        std::int32_t ndim,
                                        std::int64_t* shape,
                                        std::int64_t* strides,
                                        DLDataType dtype,
                                        DLDevice device,
                                        std::uint64_t byte_offset,
                                        DLTensor* destination,
                                        curf_error* error) {
  return curf::detail::guard_call("curf_tensor_init", error, [=] {
    validate_common(ndim, shape, dtype, device, destination);
    if (ndim > 0 && strides == nullptr) {
      throw std::invalid_argument("Explicit tensor strides are required for positive rank");
    }
    const auto rank = static_cast<std::size_t>(ndim);
    const auto axes =
        rank == 0 ? std::span<const std::int64_t>{} : std::span<const std::int64_t>(shape, rank);
    const auto steps =
        rank == 0 ? std::span<const std::int64_t>{} : std::span<const std::int64_t>(strides, rank);
    validate_regions(destination, axes, steps, {});
    const auto span = curf::detail::analyze_layout_span(axes, steps, dtype.bits / 8);
    const auto addresses =
        curf::detail::check_payload_addresses(reinterpret_cast<std::uintptr_t>(data),
                                              byte_offset,
                                              span);
    const DLTensor staged{span.empty ? nullptr : data,
                          device,
                          ndim,
                          dtype,
                          rank == 0 ? nullptr : shape,
                          rank == 0 ? nullptr : strides,
                          addresses.byte_offset};
    *destination = staged;
  });
}

/// @brief Validate address/stride arithmetic before publishing compact descriptor metadata.
extern "C" curf_status curf_tensor_init_compact(void* data,
                                                std::int32_t ndim,
                                                std::int64_t* shape,
                                                DLDataType dtype,
                                                DLDevice device,
                                                std::uint64_t byte_offset,
                                                DLTensor* destination,
                                                std::int64_t* stride_storage,
                                                std::uint64_t stride_capacity,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_tensor_init_compact", error, [=] {
    validate_common(ndim, shape, dtype, device, destination);
    if (ndim > 0 &&
        (stride_storage == nullptr || stride_capacity < static_cast<std::uint64_t>(ndim))) {
      throw std::invalid_argument("Compact tensor stride storage or capacity is invalid");
    }
    const auto rank = static_cast<std::size_t>(ndim);
    const auto axes =
        rank == 0 ? std::span<const std::int64_t>{} : std::span<const std::int64_t>(shape, rank);
    const auto steps =
        rank == 0 ? std::span<std::int64_t>{} : std::span<std::int64_t>(stride_storage, rank);
    validate_regions(destination, axes, {}, steps);
    curf::detail::validate_compact_strides(axes);
    bool empty = false;
    for (const auto extent : axes) {
      empty |= extent == 0;
    }
    auto bytes = static_cast<std::uint64_t>(dtype.bits / 8);
    if (!empty) {
      for (const auto extent : axes) {
        bytes = curf::detail::checked_span_multiply(bytes, static_cast<std::uint64_t>(extent));
      }
    }
    const auto addresses =
        curf::detail::check_payload_addresses(reinterpret_cast<std::uintptr_t>(data),
                                              byte_offset,
                                              {empty, 0, empty ? 0 : bytes});
    const DLTensor staged{empty ? nullptr : data,
                          device,
                          ndim,
                          dtype,
                          rank == 0 ? nullptr : shape,
                          rank == 0 ? nullptr : stride_storage,
                          addresses.byte_offset};
    // No validation or throwing work follows publication. Metadata/diagnostics are disjoint.
    curf::detail::write_compact_strides_unchecked(axes, steps);
    *destination = staged;
  });
}

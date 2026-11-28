// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/autofocus.h"

#include <array>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "signal/sar/autofocus/autofocus.hpp"

/// @brief Dispatch selective PGA through the single private numerical implementation.
extern "C" curf_status curf_pga_autofocus(const DLTensor* image,
                                          const DLTensor* corrected,
                                          const DLTensor* phase,
                                          const DLTensor* sharpness,
                                          const DLTensor* termination,
                                          const DLTensor* iterations,
                                          std::int32_t axis,
                                          std::int64_t max_iterations,
                                          double fraction,
                                          std::int64_t scatterers,
                                          double max_span,
                                          cudaStream_t stream,
                                          curf_error* error) {
  return curf::detail::guard_call("curf_pga_autofocus", error, [=] {
    curf::detail::pga_autofocus(image,
                                corrected,
                                phase,
                                sharpness,
                                termination,
                                iterations,
                                axis,
                                max_iterations,
                                fraction,
                                scatterers,
                                max_span,
                                stream);
  });
}

/// @brief Stage all optional output descriptions before publishing any metadata.
extern "C" curf_status curf_pga_autofocus_requirements(const DLTensor* image,
                                                       curf_pga_requirements* output,
                                                       std::int64_t* shape,
                                                       std::uint64_t capacity,
                                                       std::int32_t axis,
                                                       std::int64_t max_iterations,
                                                       curf_error* error) {
  return curf::detail::guard_call("curf_pga_autofocus_requirements", error, [=] {
    using curf::detail::metadata_region_for;
    using curf::detail::require_disjoint_metadata;
    if (!image || image->ndim != 2 || !image->shape || !output || axis < 0 || axis > 1 ||
        max_iterations < 1 || max_iterations > std::numeric_limits<std::int32_t>::max() ||
        image->dtype.code != kDLComplex || image->dtype.lanes != 1 ||
        (image->dtype.bits != 64 && image->dtype.bits != 128) || image->shape[axis] < 2 ||
        image->shape[1 - axis] < 1 || (shape == nullptr && capacity != 0) ||
        (shape != nullptr && capacity < 4))
      throw std::invalid_argument("Invalid PGA requirements metadata or storage");
    if (image->shape[0] > std::numeric_limits<int>::max() ||
        image->shape[1] > std::numeric_limits<int>::max()) {
      curf_error diagnostic = CURF_ERROR_INIT;
      curf::detail::write_error(&diagnostic, 0, 0, {}, "PGA axes exceed FFT/count profile");
      throw curf::Error(CURF_ERROR_NOT_SUPPORTED, diagnostic);
    }
    const auto record = metadata_region_for(std::span(output, 1));
    const auto dimensions = metadata_region_for(std::span(shape, shape ? 4 : 0));
    require_disjoint_metadata(record, dimensions);
    for (const auto borrowed : {metadata_region_for(std::span(image, 1)),
                                metadata_region_for(std::span(image->shape, 2))}) {
      require_disjoint_metadata(record, borrowed);
      require_disjoint_metadata(dimensions, borrowed);
    }
    const std::array<std::int64_t, 4> axes{image->shape[0],
                                           image->shape[1],
                                           image->shape[axis],
                                           max_iterations + 1};
    const std::array<std::int64_t, 1> phase_axes{axes[2]}, trace_axes{axes[3]};
    const auto bytes =
        curf::detail::compact_storage_bytes(std::span(axes.data(), 2), image->dtype.bits / 8);
    const auto component = static_cast<std::uint8_t>(image->dtype.bits / 2);
    const curf_pga_requirements staged{
        {image->dtype, 2, image->dtype.bits / 8U, bytes},
        {{kDLFloat, component, 1},
         1,
         component / 8U,
         curf::detail::compact_storage_bytes(phase_axes, component / 8U)},
        {{kDLFloat, 64, 1}, 1, 8, curf::detail::compact_storage_bytes(trace_axes, 8)},
        {{kDLInt, 32, 1}, 0, 4, 4},
        {{kDLInt, 32, 1}, 0, 4, 4}};
    if (shape) {
      for (int index = 0; index < 4; ++index) shape[index] = axes[index];
    }
    *output = staged;
  });
}

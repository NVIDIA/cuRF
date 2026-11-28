// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/conditioning.h"

#include <array>
#include <cstdint>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/requirements.hpp"
#include "signal/conditioning/conditioning.hpp"

/// @brief Stage the complete output/status metadata group before publishing any caller storage.
extern "C" curf_status curf_normalize_window_requirements(const DLTensor* coefficients,
                                                          curf_processing_requirements* output,
                                                          std::int64_t* shape,
                                                          std::uint64_t capacity,
                                                          curf_window_normalization normalization,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_normalize_window_requirements", error, [=] {
    if (!coefficients || coefficients->ndim != 1 || !coefficients->shape ||
        coefficients->shape[0] < 1 || coefficients->dtype.code != kDLFloat ||
        (coefficients->dtype.bits != 32 && coefficients->dtype.bits != 64) ||
        coefficients->dtype.lanes != 1 || !output ||
        (normalization != CURF_WINDOW_NORMALIZATION_NONE &&
         normalization != CURF_WINDOW_NORMALIZATION_COHERENT_GAIN))
      throw std::invalid_argument("Window normalization requirements have invalid metadata/mode");
    const std::array<std::int64_t, 1> axes{coefficients->shape[0]};
    const std::array inputs{curf::detail::metadata_region_for(std::span(coefficients, 1)),
                            curf::detail::metadata_region_for(std::span(coefficients->shape, 1))};
    const auto record = curf::detail::metadata_region_for(std::span(output, 1));
    for (const auto input : inputs) curf::detail::require_disjoint_metadata(record, input);
    auto primary = curf::detail::prepare_tensor_requirements(coefficients->dtype,
                                                             axes,
                                                             coefficients->dtype.bits / 8,
                                                             coefficients->dtype.bits / 8,
                                                             &output->output,
                                                             shape,
                                                             capacity,
                                                             inputs);
    curf::detail::require_disjoint_metadata(
        record,
        curf::detail::metadata_region_for(primary.shape_output));
    curf_processing_requirements staged{};
    staged.output = primary.record;
    if (normalization == CURF_WINDOW_NORMALIZATION_COHERENT_GAIN) {
      staged.flags = CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
      staged.validation_status = {{kDLUInt, 32, 1}, 0, 4, 4};
    }
    primary.publish();
    *output = staged;
  });
}

extern "C" curf_status curf_apply_window(const DLTensor* input,
                                         const DLTensor* coefficients,
                                         const DLTensor* output,
                                         std::int32_t axis,
                                         cudaStream_t stream,
                                         curf_error* error) {
  return curf::detail::guard_call("curf_apply_window", error, [=] {
    curf::detail::apply_window(input, coefficients, output, axis, stream);
  });
}

extern "C" curf_status curf_apply_phase(const DLTensor* input,
                                        const DLTensor* phase,
                                        const DLTensor* output,
                                        std::int32_t axis,
                                        curf_phase_sign sign,
                                        cudaStream_t stream,
                                        curf_error* error) {
  return curf::detail::guard_call("curf_apply_phase", error, [=] {
    curf::detail::apply_phase(input, phase, output, axis, sign, stream);
  });
}

extern "C" curf_status curf_normalize_window(const DLTensor* coefficients,
                                             const DLTensor* output,
                                             const DLTensor* device_status,
                                             curf_window_normalization mode,
                                             cudaStream_t stream,
                                             curf_error* error) {
  return curf::detail::guard_call("curf_normalize_window", error, [=] {
    curf::detail::normalize_window(coefficients, output, device_status, mode, stream);
  });
}

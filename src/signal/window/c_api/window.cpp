// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/window.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_tensor.hpp"
#include "signal/window/host.hpp"

/// @brief Check selectors and only the family parameters active for this specification.
extern "C" curf_status curf_window_spec_validate(const curf_window_spec* spec, curf_error* error) {
  const char* reason = nullptr;
  if (!spec) {
    reason = "Window spec is null";
  } else if (spec->type < 1 || spec->type > 10 || spec->normalization < 1 ||
             spec->normalization > 2 || spec->has_kaiser_beta > 1) {
    reason = "Unknown window family, normalization or beta flag";
  } else if ((spec->type == 6 && !spec->has_kaiser_beta) || spec->type == 7 || spec->type == 8) {
    if (!std::isfinite(spec->sidelobe_attenuation_db) || spec->sidelobe_attenuation_db <= 0) {
      reason = "Window attenuation must be finite and positive";
    }
  }
  if (!reason && spec->type == 6 && spec->has_kaiser_beta &&
      (!std::isfinite(spec->kaiser_beta) || spec->kaiser_beta < 0)) {
    reason = "Kaiser beta must be finite and nonnegative";
  }
  if (!reason && spec->type == 8 && spec->taylor_nbar < 1) {
    reason = "Taylor nbar must be positive";
  }
  if (!reason && spec->type == 10 &&
      (!std::isfinite(spec->tukey_alpha) || spec->tukey_alpha < 0 || spec->tukey_alpha > 1)) {
    reason = "Tukey alpha must be in [0,1]";
  }
  if (reason) {
    curf::detail::write_error(error, 0, 0, "curf_window_spec_validate", reason);
    return CURF_ERROR_INVALID_ARGUMENT;
  }
  curf::detail::clear_error(error);
  return CURF_SUCCESS;
}

namespace {

  /// @brief Generate into temporary host coefficients before publishing the caller's strided
  /// output.
  template <typename T>
  void generate_host(const DLTensor* output, const curf_window_spec* spec) {
    const auto view = curf::detail::tensor_view(output, 1, kDLFloat, sizeof(T) * 8, true);
    if (output->device.device_type != kDLCPU)
      throw std::invalid_argument("Explicit host window generation requires CPU storage");
    if (view.n0 < 1) throw std::invalid_argument("Window length must be positive");
    const auto values = curf::detail::host_window<T>(spec, view.n0);
    for (std::int64_t i = 0; i < view.n0; ++i)
      static_cast<T*>(view.data)[i * view.s0] = (*values)[i];
  }
}  // namespace

/// @brief Dispatch explicit CPU coefficient generation from the output dtype.
extern "C" curf_status curf_generate_window_host(const DLTensor* output,
                                                 const curf_window_spec* spec,
                                                 curf_error* error) {
  return curf::detail::guard_call("curf_generate_window_host", error, [=] {
    if (!output || output->dtype.code != kDLFloat)
      throw std::invalid_argument("Window output must have a real floating dtype");
    if (output->dtype.bits == 32)
      generate_host<float>(output, spec);
    else if (output->dtype.bits == 64)
      generate_host<double>(output, spec);
    else
      throw std::invalid_argument("Window output must have float32/64 dtype");
  });
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "curf/signal/window.h"
#include "signal/window/gpu.hpp"

/// @brief Dispatch GPU coefficient generation from the output dtype.
extern "C" curf_status curf_generate_window(const DLTensor* output,
                                            const curf_window_spec* spec,
                                            cudaStream_t stream,
                                            curf_error* error) {
  return curf::detail::guard_call("curf_generate_window", error, [=] {
    if (!output || output->dtype.code != kDLFloat ||
        (output->dtype.bits != 32 && output->dtype.bits != 64)) {
      throw std::invalid_argument("Window output requires real float32/float64");
    }
    if (output->dtype.bits == 32) {
      curf::detail::generate_window_gpu<float>(output, spec, stream);
    } else {
      curf::detail::generate_window_gpu<double>(output, spec, stream);
    }
  });
}

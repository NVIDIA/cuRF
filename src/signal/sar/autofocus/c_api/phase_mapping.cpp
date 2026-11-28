// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/phase_mapping.h"

#include "common/processing/c_api_guard.hpp"
#include "signal/sar/autofocus/phase_mapping.hpp"

/// @brief Preserve C diagnostics while forwarding through the shared phase-transfer implementation.
extern "C" curf_status curf_map_pga_phase(const DLTensor* input,
                                          const DLTensor* output,
                                          double source_origin,
                                          double source_step,
                                          double pulse_origin,
                                          double pulse_step,
                                          cudaStream_t stream,
                                          curf_error* error) {
  return curf::detail::guard_call("curf_map_pga_phase", error, [=] {
    curf::detail::map_pga_phase(input,
                                output,
                                source_origin,
                                source_step,
                                pulse_origin,
                                pulse_step,
                                stream);
  });
}

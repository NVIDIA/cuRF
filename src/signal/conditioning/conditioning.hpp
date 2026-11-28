// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file @brief Private exception-based bridge to the shared CUDA implementation. */
#ifndef CURF_SRC_DETAIL_CONDITIONING_CONDITIONING_HPP_
#define CURF_SRC_DETAIL_CONDITIONING_CONDITIONING_HPP_

#include <cstdint>

#include "curf/signal/conditioning.h"

namespace curf::detail {
  void apply_window(const DLTensor* input,
                    const DLTensor* coefficients,
                    const DLTensor* output,
                    std::int32_t axis,
                    cudaStream_t stream);

  void apply_phase(const DLTensor* input,
                   const DLTensor* phase,
                   const DLTensor* output,
                   std::int32_t axis,
                   curf_phase_sign sign,
                   cudaStream_t stream);

  void normalize_window(const DLTensor* coefficients,
                        const DLTensor* output,
                        const DLTensor* device_status,
                        curf_window_normalization mode,
                        cudaStream_t stream);
}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_CONDITIONING_CONDITIONING_HPP_

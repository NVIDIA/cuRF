// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_WINDOW_GPU_HPP_
#define CURF_SRC_DETAIL_WINDOW_GPU_HPP_

#include <cuda_runtime_api.h>

#include "curf/signal/window.h"

namespace curf::detail {

  /**
   * @brief Validate a CUDA/managed destination and enqueue sample-precision window generation.
   * @tparam T Real coefficient type, selected from the output dtype at the C boundary.
   *
   * Evaluate shared closed forms on the device and use cached host preparation for
   * Chebyshev/Taylor. The caller retains output through completion. Capture and
   * coefficient-resource lifetime follow the existing window profile without adding ownership.
   */
  template <typename T>
  void generate_window_gpu(const DLTensor* output,
                           const curf_window_spec* spec,
                           cudaStream_t stream);

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_WINDOW_GPU_HPP_

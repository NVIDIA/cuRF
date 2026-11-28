// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_RANGE_COMPRESSION_RANGE_COMPRESSION_HPP_
#define CURF_SRC_DETAIL_RANGE_COMPRESSION_RANGE_COMPRESSION_HPP_

#include <cuda_runtime_api.h>

#include <cstdint>

#include "curf/signal/sar.h"

namespace curf::detail {

  /**
   * @brief Validate borrowed roles and enqueue SAR packing, inverse FFT and output scaling.
   * @tparam T Complex sample component type, fixed by the C boundary's dtype dispatch.
   *
   * Shared CUDA kernels apply window coefficients, pack spectra and publish shifted output.
   * The context-isolated cuFFT resource path supplies the inverse transform. Preserve supplied
   * window scale, carrier rotation, padding and normalization. The caller retains payloads through
   * stream completion. Cached plans/coefficients and stream-ordered scratch use the qualified
   * eager-warm/graph-retirement protocol; captured scratch is graph-owned.
   */
  template <typename T>
  void range_compress(const DLTensor* input,
                      const DLTensor* taps,
                      const DLTensor* output,
                      const curf_window_spec* spec,
                      std::int64_t length,
                      curf_fft_normalization normalization,
                      cudaStream_t stream);

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_RANGE_COMPRESSION_RANGE_COMPRESSION_HPP_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COMMON_FFT_HPP_
#define CURF_SRC_DETAIL_COMMON_FFT_HPP_

#include <cuda_runtime_api.h>

#include <cstdint>
#include <cuda/std/complex>

namespace curf::detail {
  /**
   * @brief Transform compact complex rows using checked context-bound cuFFT plans.
   * @details Forward is unscaled; inverse scales by the reciprocal transform length in sample
   * precision. Private allocated payloads have shape [rows,length] with positive extents at most
   * INT_MAX. Input/output may match exactly. Caller owns storage through completion. Capture is
   * rejected.
   */
  template <typename T>
  void fft_matrix(cuda::std::complex<T>* input,
                  cuda::std::complex<T>* output,
                  std::int64_t rows,
                  std::int64_t length,
                  bool inverse,
                  cudaStream_t stream);
}  // namespace curf::detail
#endif  // CURF_SRC_DETAIL_COMMON_FFT_HPP_

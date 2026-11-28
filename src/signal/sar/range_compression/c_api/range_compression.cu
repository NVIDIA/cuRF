// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "curf/signal/sar.h"
#include "signal/sar/range_compression/range_compression.hpp"

/// @brief Dispatch sample-precision compression without exposing backend template types.
extern "C" curf_status curf_sar_range_compress(const DLTensor* input,
                                               const DLTensor* taps,
                                               const DLTensor* output,
                                               const curf_window_spec* window,
                                               std::int64_t length,
                                               curf_fft_normalization normalization,
                                               cudaStream_t stream,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_sar_range_compress", error, [=] {
    if (!input || input->dtype.code != kDLComplex ||
        (input->dtype.bits != 64 && input->dtype.bits != 128)) {
      throw std::invalid_argument("Compression requires complex64/complex128 input");
    }
    if (input->dtype.bits == 64) {
      curf::detail::range_compress<float>(input,
                                          taps,
                                          output,
                                          window,
                                          length,
                                          normalization,
                                          stream);
    } else {
      curf::detail::range_compress<double>(input,
                                           taps,
                                           output,
                                           window,
                                           length,
                                           normalization,
                                           stream);
    }
  });
}

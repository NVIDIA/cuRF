// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cuda_runtime.h>
#include <cufft.h>

#include <algorithm>
#include <cstdint>
#include <cuda/std/complex>
#include <curf_internal/spectrum_pack.cuh>

namespace curf::detail {
  __host__ __device__ constexpr std::int64_t reversed_reference_index(std::int64_t tap,
                                                                      std::int64_t length) {
    return length - tap - 1;
  }

  // One packed reference row in convolution order. The reader supplies the
  // profile's conjugation, taper or normalization for each original tap.
  template <typename Complex, typename Read>
  __device__ void pack_reversed_reference(Complex* output,
                                          std::int64_t length,
                                          std::int64_t taps,
                                          std::int64_t first,
                                          std::int64_t step,
                                          Read read) {
    for (std::int64_t i = first; i < length; i += step)
      output[i] = i < taps ? read(reversed_reference_index(i, taps)) : Complex{};
  }

  struct SharedReferenceRow {
    __device__ std::int64_t offset(std::int64_t) const { return 0; }
  };

  template <typename T, typename Rows>
  __global__ void multiply_reference_spectrum(Rows rows,
                                              cuda::std::complex<T>* input,
                                              const cuda::std::complex<T>* reference,
                                              std::int64_t count,
                                              std::int64_t length) {
    for (std::int64_t i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += gridDim.x * blockDim.x)
      input[i] *= reference[rows.offset(i / length) * length + i % length];
  }

  template <typename T, typename Rows>
  void launch_reference_product(Rows rows,
                                cuda::std::complex<T>* input,
                                const cuda::std::complex<T>* reference,
                                std::int64_t count,
                                std::int64_t length,
                                cudaStream_t stream) {
    if (!count) return;
    constexpr int threads = 256;
    const auto blocks = std::min<std::int64_t>(1 + (count - 1) / threads, 65535);
    multiply_reference_spectrum<<<blocks, threads, 0, stream>>>(rows,
                                                                input,
                                                                reference,
                                                                count,
                                                                length);
  }
  template <typename T, typename Reader, typename RefRows, typename Transform, typename Check>
  bool submit_pulse_correlation(Reader read,
                                RefRows references,
                                cuda::std::complex<T>* packed,
                                cuda::std::complex<T>* spectrum,
                                cuda::std::complex<T>* result,
                                const cuda::std::complex<T>* reference,
                                std::int64_t samples,
                                std::int64_t length,
                                std::int64_t count,
                                cudaStream_t stream,
                                Transform transform,
                                Check check_launch) {
    if (count <= 0) return true;
    constexpr unsigned threads = 256;
    const auto blocks =
        static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / threads, 65535));
    pack_spectrum_rows<<<blocks, threads, 0, stream>>>(packed, read, samples, length, count);
    if (!check_launch() || !transform(packed, spectrum, CUFFT_FORWARD)) return false;
    launch_reference_product(references, spectrum, reference, count, length, stream);
    return check_launch() && transform(spectrum, result, CUFFT_INVERSE);
  }
}  // namespace curf::detail

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "batched_gemm.cuh"

namespace curf::detail::beamforming {
  template <class T>
  __global__ void transpose_weights(const Complex<T>* input,
                                    Complex<T>* output,
                                    Index channels,
                                    Index beams,
                                    Index count) {
    const Index matrix_size = channels * beams;
    for (Index i = Index{blockIdx.x} * blockDim.x + threadIdx.x; i < count;
         i += Index{gridDim.x} * blockDim.x) {
      const Index cell = i % matrix_size;
      output[i - cell + cell % channels * beams + cell / channels] = input[i];
    }
  }

  template <class T>
  bool dense_contract(const Description& d, const RuntimeLayout& output, cudaStream_t stream) {
    if (d.beams < 2 || d.rows.data || d.items > INT32_MAX || !d.data.is_compact() ||
        !d.steering.is_compact() || !output.is_compact())
      return false;
    cudaStreamCaptureStatus capture{};
    cuda_check(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) return false;

    using Gemm = spatial::ZeroWorkspaceBatchedGemm<T>;
    const auto batch = static_cast<int>(d.items);
    const Index weight_stride = d.item_steering ? d.beams * d.channels : 0;
    // Column-major X^T * W^H writes row-major Y without conjugating samples.
    const spatial::BatchedGemmMatrix x = Gemm::matrix(d.payload,
                                                      d.channels,
                                                      d.payload,
                                                      d.channels * d.payload,
                                                      batch,
                                                      CUBLASLT_ORDER_COL);
    const spatial::BatchedGemmMatrix w =
        Gemm::matrix(d.beams, d.channels, d.beams, weight_stride, batch, CUBLASLT_ORDER_COL);
    const spatial::BatchedGemmMatrix y =
        Gemm::matrix(d.payload, d.beams, d.payload, d.beams * d.payload, batch, CUBLASLT_ORDER_COL);
    std::optional<Gemm> gemm = Gemm::select(resource_cache().device().blas(),
                                            CUBLAS_OP_C,
                                            x,
                                            w,
                                            y,
                                            d.data.data,
                                            nullptr,
                                            output.data);
    if (!gemm) return false;
    const Index weights_count = d.item_steering ? d.steering.count : d.beams * d.channels;
    AsyncMemory packed(checked_span_multiply(weights_count, sizeof(Complex<T>)),
                       temporary_pool(),
                       stream);
    transpose_weights<<<linear_blocks(weights_count), threads, 0, stream>>>(
        static_cast<const Complex<T>*>(d.steering.data),
        static_cast<Complex<T>*>(packed.data),
        d.channels,
        d.beams,
        weights_count);
    cuda_check(cudaGetLastError());
    gemm->submit(d.data.data, packed.data, output.data, T{1}, stream);
    packed.release();
    return true;
  }

}  // namespace curf::detail::beamforming

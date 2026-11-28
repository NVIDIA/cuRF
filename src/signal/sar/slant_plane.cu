// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda/std/complex>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_tensor.hpp"
#include "curf/coordinates/math.hpp"
#include "curf/signal/sar.h"

namespace curf::detail {
  namespace {
    constexpr unsigned columns_per_block = 32, rows_per_block = 8;

    dim3 blocks_for(TensorView matrix) {
      return {static_cast<unsigned>(
                  std::min<std::int64_t>(1 + (matrix.n1 - 1) / columns_per_block, 65535)),
              static_cast<unsigned>(
                  std::min<std::int64_t>(1 + (matrix.n0 - 1) / rows_per_block, 65535))};
    }

    template <typename T>
    __global__ void mask_fx(TensorView history, TensorView valid) {
      auto* samples = static_cast<cuda::std::complex<T>*>(history.data);
      const auto* intervals = static_cast<const std::int64_t*>(valid.data);
      for (std::int64_t pulse = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
           pulse < history.n0;
           pulse += gridDim.y * blockDim.y) {
        const auto* interval = intervals + pulse * valid.s0;
        for (std::int64_t sample = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             sample < history.n1;
             sample += gridDim.x * blockDim.x) {
          if (sample < interval[0] || sample >= interval[valid.s1])
            samples[pulse * history.s0 + sample * history.s1] = {};
        }
      }
    }

    template <typename T>
    __global__ void center_carrier(TensorView image,
                                   std::int64_t scp_row,
                                   std::int64_t scp_column,
                                   double row_cycles,
                                   double column_cycles) {
      using Value = cuda::std::complex<T>;
      auto* pixels = static_cast<Value*>(image.data);
      for (std::int64_t row = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
           row < image.n0;
           row += gridDim.y * blockDim.y) {
        const double row_phase = -reduced_product(row_cycles, static_cast<double>(row - scp_row));
        for (std::int64_t column = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
             column < image.n1;
             column += gridDim.x * blockDim.x) {
          const c128 phase = phase_value(
              row_phase - reduced_product(column_cycles, static_cast<double>(column - scp_column)));
          pixels[row * image.s0 + column * image.s1] *=
              Value(static_cast<T>(phase.real()), static_cast<T>(phase.imag()));
        }
      }
    }

    TensorView complex_matrix(const DLTensor* tensor) {
      if (!tensor || (tensor->dtype.bits != 64 && tensor->dtype.bits != 128))
        throw std::invalid_argument("SAR conditioning requires complex64 or complex128");
      return tensor_view(tensor, 2, kDLComplex, tensor->dtype.bits);
    }

    void mask(const DLTensor* history, const DLTensor* valid, cudaStream_t stream) {
      const TensorView samples = complex_matrix(history);
      const TensorView intervals = tensor_view(valid, 2, kDLInt, 64);
      if (intervals.n0 != samples.n0 || intervals.n1 != 2)
        throw std::invalid_argument("SAR FX intervals must be [pulse, 2]");
      disjoint(intervals, samples);
      check_stream_context(stream);
      if (!samples.n0 || !samples.n1) return;
      const dim3 threads(columns_per_block, rows_per_block);
      if (history->dtype.bits == 64)
        mask_fx<float><<<blocks_for(samples), threads, 0, stream>>>(samples, intervals);
      else
        mask_fx<double><<<blocks_for(samples), threads, 0, stream>>>(samples, intervals);
      cuda_check(cudaGetLastError());
    }

    void center(const DLTensor* image,
                std::int64_t scp_row,
                std::int64_t scp_column,
                double row_cycles,
                double column_cycles,
                cudaStream_t stream) {
      const TensorView pixels = complex_matrix(image);
      if (scp_row < 0 || scp_row >= pixels.n0 || scp_column < 0 || scp_column >= pixels.n1 ||
          !std::isfinite(row_cycles) || !std::isfinite(column_cycles))
        throw std::invalid_argument(
            "SAR carrier centring requires a valid reference pixel and carrier");
      check_stream_context(stream);
      const dim3 blocks = blocks_for(pixels), threads(columns_per_block, rows_per_block);
      if (image->dtype.bits == 64)
        center_carrier<float><<<blocks, threads, 0, stream>>>(pixels,
                                                              scp_row,
                                                              scp_column,
                                                              row_cycles,
                                                              column_cycles);
      else
        center_carrier<double><<<blocks, threads, 0, stream>>>(pixels,
                                                               scp_row,
                                                               scp_column,
                                                               row_cycles,
                                                               column_cycles);
      cuda_check(cudaGetLastError());
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_sar_mask_fx(const DLTensor* phase_history,
                                        const DLTensor* valid_intervals,
                                        cudaStream_t stream,
                                        curf_error* error) {
  return curf::detail::guard_call("curf_sar_mask_fx", error, [=] {
    curf::detail::mask(phase_history, valid_intervals, stream);
  });
}

extern "C" curf_status curf_sar_center_spatial_carrier(const DLTensor* image,
                                                       std::int64_t reference_row,
                                                       std::int64_t reference_column,
                                                       double row_cycles_per_sample,
                                                       double column_cycles_per_sample,
                                                       cudaStream_t stream,
                                                       curf_error* error) {
  return curf::detail::guard_call("curf_sar_center_spatial_carrier", error, [=] {
    curf::detail::center(image,
                         reference_row,
                         reference_column,
                         row_cycles_per_sample,
                         column_cycles_per_sample,
                         stream);
  });
}

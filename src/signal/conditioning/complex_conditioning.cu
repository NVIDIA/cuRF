// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <cuda/std/complex>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_layout.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/conditioning.h"

namespace curf::detail {
  namespace {
    enum class ComplexOperation { conjugate, dechirp, gains };

    template <typename T, ComplexOperation Operation>
    __global__ void runtime_complex_kernel(RuntimeIndex input,
                                           RuntimeIndex output,
                                           const cuda::std::complex<T>* coefficients,
                                           std::int64_t coefficient_stride,
                                           std::int64_t axis_length,
                                           std::int64_t trailing,
                                           std::int64_t count) {
      using Value = cuda::std::complex<T>;
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           index < count;
           index += step) {
        const Value sample = static_cast<const Value*>(input.data)[input.offset(index)];
        Value result;
        if constexpr (Operation == ComplexOperation::conjugate) {
          result = cuda::std::conj(sample);
        } else {
          const Value coefficient =
              coefficients[((trailing == 1 ? index : index / trailing) % axis_length) *
                           coefficient_stride];
          if constexpr (Operation == ComplexOperation::dechirp)
            result = sample * cuda::std::conj(coefficient);
          else
            result = sample * coefficient;
        }
        static_cast<Value*>(output.data)[output.offset(index)] = result;
      }
    }

    template <typename T, ComplexOperation Operation>
    void complex_runtime(const DLTensor* input,
                         const DLTensor* coefficients,
                         const DLTensor* output,
                         int axis,
                         cudaStream_t stream) {
      const auto in = runtime_layout(input, kDLComplex, sizeof(T) * 16);
      const auto out = runtime_layout(output, kDLComplex, sizeof(T) * 16);
      if (in.shape != out.shape) throw std::invalid_argument("Complex output shape differs");
      runtime_primary_alias(in, out);
      TensorLayout values{};
      std::int64_t axis_length = 1, trailing = 1;
      if constexpr (Operation != ComplexOperation::conjugate) {
        if (axis < 0) axis += input->ndim;
        if (axis < 0 || axis >= input->ndim)
          throw std::invalid_argument("Complex coefficient axis is invalid");
        values = device_layout(coefficients, kDLComplex, sizeof(T) * 16);
        if (values.rank != 1 || values.shape[0] != in.shape[axis])
          throw std::invalid_argument("Complex coefficient length differs");
        if (metadata_regions_overlap(values.region, out.region))
          throw std::invalid_argument("Complex output overlaps coefficients");
        axis_length = in.shape[axis];
        if (in.count)
          for (std::size_t i = axis + 1; i < in.shape.size(); ++i) trailing *= in.shape[i];
      }
      check_stream_context(stream);
      if (!in.count) return;
      const auto blocks =
          static_cast<unsigned>(std::min<std::int64_t>(1 + (in.count - 1) / 256, 65535));
      const auto index = [](const RuntimeLayout& layout) {
        if (!layout.is_compact()) return runtime_index(layout);
        RuntimeIndex compact;
        compact.data = layout.data;
        compact.rank = 1;
        compact.shape[0] = layout.count;
        compact.strides[0] = 1;
        return compact;
      };
      runtime_complex_kernel<T, Operation>
          <<<blocks, 256, 0, stream>>>(index(in),
                                       index(out),
                                       static_cast<const cuda::std::complex<T>*>(values.data),
                                       values.strides[0],
                                       axis_length,
                                       trailing,
                                       in.count);
      cuda_check(cudaGetLastError());
    }

    template <ComplexOperation Operation>
    void complex_dispatch(const DLTensor* input,
                          const DLTensor* coefficients,
                          const DLTensor* output,
                          int axis,
                          cudaStream_t stream) {
      if (!input || input->dtype.code != kDLComplex || input->dtype.lanes != 1)
        throw std::invalid_argument("Complex conditioning requires complex float/double samples");
      if (input->dtype.bits == 64)
        complex_runtime<float, Operation>(input, coefficients, output, axis, stream);
      else if (input->dtype.bits == 128)
        complex_runtime<double, Operation>(input, coefficients, output, axis, stream);
      else
        throw std::invalid_argument("Complex conditioning precision is unsupported");
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_conjugate(const DLTensor* input,
                                      const DLTensor* output,
                                      cudaStream_t stream,
                                      curf_error* error) {
  return curf::detail::guard_call("curf_conjugate", error, [=] {
    curf::detail::complex_dispatch<curf::detail::ComplexOperation::conjugate>(input,
                                                                              nullptr,
                                                                              output,
                                                                              0,
                                                                              stream);
  });
}

extern "C" curf_status curf_dechirp(const DLTensor* input,
                                    const DLTensor* coefficients,
                                    const DLTensor* output,
                                    int32_t axis,
                                    cudaStream_t stream,
                                    curf_error* error) {
  return curf::detail::guard_call("curf_dechirp", error, [=] {
    curf::detail::complex_dispatch<curf::detail::ComplexOperation::dechirp>(input,
                                                                            coefficients,
                                                                            output,
                                                                            axis,
                                                                            stream);
  });
}

extern "C" curf_status curf_apply_channel_gains(const DLTensor* input,
                                                const DLTensor* coefficients,
                                                const DLTensor* output,
                                                int32_t axis,
                                                cudaStream_t stream,
                                                curf_error* error) {
  return curf::detail::guard_call("curf_apply_channel_gains", error, [=] {
    curf::detail::complex_dispatch<curf::detail::ComplexOperation::gains>(input,
                                                                          coefficients,
                                                                          output,
                                                                          axis,
                                                                          stream);
  });
}

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cuda/std/complex>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/conditioning.h"

namespace curf::detail {
  namespace {
    RuntimeLayout collection_role(const DLTensor* tensor,
                                  int code,
                                  int bits,
                                  const std::vector<std::int64_t>& prefix) {
      if (prefix.empty()) {
        if (!tensor ||
            (tensor->ndim != 0 && (tensor->ndim != 1 || !tensor->shape || tensor->shape[0] != 1)))
          throw std::invalid_argument(
              "Unbatched count/status requires a scalar or length-one view");
        auto vector = *tensor;
        std::int64_t one = 1;
        vector.ndim = 1;
        vector.shape = &one;
        vector.strides = &one;
        auto result = runtime_layout(&vector, code, bits);
        result.shape.clear();
        result.strides.clear();
        return result;
      }
      auto result = runtime_layout(tensor, code, bits);
      if (result.shape != prefix)
        throw std::invalid_argument("Count/status shape must equal the prefix preceding row_axis");
      return result;
    }

    __global__ void validate_gain_counts(RuntimeIndex counts,
                                         RuntimeIndex status,
                                         std::int64_t items,
                                         std::int64_t capacity) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto item = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
           item < items;
           item += step) {
        const auto count = static_cast<const std::int64_t*>(counts.data)[counts.offset(item)];
        static_cast<std::uint32_t*>(status.data)[status.offset(item)] =
            count < 0 || count > capacity ? CURF_ROW_COUNT_STATUS_INVALID_COUNT
                                          : CURF_ROW_COUNT_STATUS_SUCCESS;
      }
    }

    template <typename T>
    __global__ void apply_counted_gains(RuntimeIndex input,
                                        RuntimeIndex output,
                                        RuntimeIndex counts,
                                        RuntimeIndex status,
                                        const cuda::std::complex<T>* gains,
                                        std::int64_t gain_stride,
                                        std::int64_t capacity,
                                        std::int64_t payload,
                                        std::int64_t channel_length,
                                        std::int64_t channel_trailing,
                                        std::int64_t count) {
      using Value = cuda::std::complex<T>;
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step) {
        const auto item = i / (capacity * payload), row = (i / payload) % capacity;
        const auto flags = static_cast<const std::uint32_t*>(status.data)[status.offset(item)];
        Value result{};
        if (!flags) {
          const auto active = static_cast<const std::int64_t*>(counts.data)[counts.offset(item)];
          if (row < active) {
            const auto channel = (i / channel_trailing) % channel_length;
            // Neither the sample nor gain is addressed for an inactive/invalid row.
            result = static_cast<const Value*>(input.data)[input.offset(i)] *
                     gains[channel * gain_stride];
          }
        }
        static_cast<Value*>(output.data)[output.offset(i)] = result;
      }
    }

    unsigned gain_blocks(std::int64_t count) {
      return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / 256, 65535));
    }

    template <typename T>
    void counted_gains(const DLTensor* input,
                       const DLTensor* gains,
                       const DLTensor* count,
                       const DLTensor* output,
                       const DLTensor* status,
                       int channel_axis,
                       int row_axis,
                       cudaStream_t stream) {
      const auto in = runtime_layout(input, kDLComplex, sizeof(T) * 16);
      const auto out = runtime_layout(output, kDLComplex, sizeof(T) * 16);
      if (in.shape != out.shape) throw std::invalid_argument("Counted gain output shape differs");
      if (row_axis < 0) row_axis += input->ndim;
      if (channel_axis < 0) channel_axis += input->ndim;
      if (row_axis < 0 || channel_axis <= row_axis || channel_axis >= input->ndim)
        throw std::invalid_argument("Counted gain axes require row_axis < channel_axis");
      runtime_primary_alias(in, out);
      const auto coefficients = tensor_view(gains, 1, kDLComplex, sizeof(T) * 16);
      if (coefficients.n0 != in.shape[channel_axis])
        throw std::invalid_argument("Gain length differs from channel axis");
      const std::vector<std::int64_t> prefix(in.shape.begin(), in.shape.begin() + row_axis);
      const auto counts = collection_role(count, kDLInt, 64, prefix);
      const auto flags = collection_role(status, kDLUInt, 32, prefix);
      if (metadata_regions_overlap(coefficients.region, out.region) ||
          metadata_regions_overlap(counts.region, out.region))
        throw std::invalid_argument("Output overlaps gain/count inputs");
      const std::array regions{in.region, out.region, coefficients.region, counts.region};
      for (const auto region : regions)
        if (metadata_regions_overlap(flags.region, region))
          throw std::invalid_argument("Count status overlaps numerical storage");
      check_stream_context(stream);
      if (!counts.count) return;
      validate_gain_counts<<<gain_blocks(counts.count), 256, 0, stream>>>(runtime_index(counts),
                                                                          runtime_index(flags),
                                                                          counts.count,
                                                                          in.shape[row_axis]);
      cuda_check(cudaGetLastError());
      if (!in.count) return;
      std::int64_t payload = 1, trailing = 1;
      for (std::size_t axis = row_axis + 1; axis < in.shape.size(); ++axis)
        payload *= in.shape[axis];
      for (std::size_t axis = channel_axis + 1; axis < in.shape.size(); ++axis)
        trailing *= in.shape[axis];
      apply_counted_gains<T><<<gain_blocks(in.count), 256, 0, stream>>>(
          runtime_index(in),
          runtime_index(out),
          runtime_index(counts),
          runtime_index(flags),
          static_cast<const cuda::std::complex<T>*>(coefficients.data),
          coefficients.s0,
          in.shape[row_axis],
          payload,
          in.shape[channel_axis],
          trailing,
          in.count);
      cuda_check(cudaGetLastError());
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_apply_channel_gains_counted(const DLTensor* input,
                                                        const DLTensor* gains,
                                                        const DLTensor* valid_rows,
                                                        const DLTensor* output,
                                                        const DLTensor* row_count_status,
                                                        int32_t channel_axis,
                                                        int32_t row_axis,
                                                        cudaStream_t stream,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_apply_channel_gains_counted", error, [=] {
    if (!input || input->dtype.code != kDLComplex || input->dtype.lanes != 1)
      throw std::invalid_argument("Counted gains require complex float/double samples");
    if (input->dtype.bits == 64)
      curf::detail::counted_gains<float>(input,
                                         gains,
                                         valid_rows,
                                         output,
                                         row_count_status,
                                         channel_axis,
                                         row_axis,
                                         stream);
    else if (input->dtype.bits == 128)
      curf::detail::counted_gains<double>(input,
                                          gains,
                                          valid_rows,
                                          output,
                                          row_count_status,
                                          channel_axis,
                                          row_axis,
                                          stream);
    else
      throw std::invalid_argument("Counted gain precision is unsupported");
  });
}

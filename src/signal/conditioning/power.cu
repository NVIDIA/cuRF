// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <cstdint>
#include <curf_internal/receive_power.cuh>
#include <vector>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/matx_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/conditioning.h"

namespace curf::detail {
  namespace {
    struct PowerShape {
      RuntimeLayout input, retained, reduced;
      int bits;
      bool reduces_leading_axis;
    };

    std::int64_t power_count(const std::vector<std::int64_t>& shape) {
      if (std::find(shape.begin(), shape.end(), 0) != shape.end()) return 0;
      std::uint64_t result = 1;
      for (const auto n : shape) result = checked_span_multiply(result, n);
      if (result > INT64_MAX) throw std::invalid_argument("Power reduction extent overflows");
      return static_cast<std::int64_t>(result);
    }

    PowerShape power_shape(const DLTensor* input,
                           const std::int32_t* axes,
                           std::uint64_t axis_count,
                           bool execution) {
      if (!input || input->dtype.code != kDLComplex ||
          (input->dtype.bits != 64 && input->dtype.bits != 128) ||
          axis_count > static_cast<std::uint64_t>(std::max(input->ndim, 0)) ||
          (axis_count && !axes))
        throw std::invalid_argument("Power requires complex float/double samples and valid axes");
      PowerShape result;
      result.bits = input->dtype.bits / 2;
      result.input = runtime_layout(input, kDLComplex, input->dtype.bits, execution);
      std::vector<bool> selected(result.input.shape.size());
      for (std::uint64_t i = 0; i < axis_count; ++i) {
        int axis = axes[i];
        if (axis < 0) axis += input->ndim;
        if (axis < 0 || axis >= input->ndim || selected[axis])
          throw std::invalid_argument("Power reduction axes are invalid or duplicated");
        selected[axis] = true;
      }
      result.reduces_leading_axis = axis_count == 1 && selected[0];
      result.retained.data = result.reduced.data = result.input.data;
      for (std::size_t axis = 0; axis < selected.size(); ++axis) {
        auto& role = selected[axis] ? result.reduced : result.retained;
        role.shape.push_back(result.input.shape[axis]);
        role.strides.push_back(result.input.strides[axis]);
      }
      result.retained.count = power_count(result.retained.shape);
      result.reduced.count = power_count(result.reduced.shape);
      return result;
    }

    RuntimeLayout power_output(const DLTensor* output, int bits) {
      if (output && output->ndim == 0) {
        auto vector = *output;
        std::int64_t one = 1;
        vector.ndim = 1;
        vector.shape = vector.strides = &one;
        auto result = runtime_layout(&vector, kDLFloat, bits);
        result.shape.clear();
        result.strides.clear();
        return result;
      }
      return runtime_layout(output, kDLFloat, bits);
    }

    template <typename T>
    __global__ void pack_power(RuntimeIndex retained,
                               RuntimeIndex reduced,
                               cuda::std::complex<T>* packed,
                               std::int64_t reductions,
                               std::int64_t count) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step) {
        const auto offset = retained.offset(i / reductions) + reduced.offset(i % reductions);
        packed[i] = static_cast<const cuda::std::complex<T>*>(retained.data)[offset];
      }
    }

    template <typename T>
    __global__ void publish_power(const T* source, RuntimeIndex output, std::int64_t count) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step)
        static_cast<T*>(output.data)[output.offset(i)] = source ? source[i] : T{0};
    }

    template <typename T>
    __global__ void elementwise_power(RuntimeIndex input, RuntimeIndex output, std::int64_t count) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step) {
        const auto value = static_cast<const cuda::std::complex<T>*>(input.data)[input.offset(i)];
        static_cast<T*>(output.data)[output.offset(i)] = receive_power<T, false>(value);
      }
    }

    unsigned power_blocks(std::int64_t count) {
      return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / 256, 65535));
    }

    template <typename T>
    void execute_power(const PowerShape& shape, const DLTensor* output, cudaStream_t stream) {
      const auto out = power_output(output, sizeof(T) * 8);
      if (out.shape != shape.retained.shape)
        throw std::invalid_argument("Power output must remove exactly the selected axes");
      if (metadata_regions_overlap(shape.input.region, out.region))
        throw std::invalid_argument("Complex input and real power output must be disjoint");
      check_stream_context(stream);
      if (!out.count) return;
      // A 32-pixel tile has 16 channel lanes per pixel. Bound the serial channel
      // work relative to the number of pixels available for parallel execution.
      const bool enough_pixels =
          out.count >= 256 && (!shape.reduced.count || (shape.reduced.count - 1) / 16 < out.count);
      if (shape.reduced.shape.empty()) {
        elementwise_power<T>
            <<<power_blocks(out.count), 256, 0, stream>>>(runtime_index(shape.input),
                                                          runtime_index(out),
                                                          out.count);
      } else if (!shape.reduced.count) {
        publish_power<T>
            <<<power_blocks(out.count), 256, 0, stream>>>(nullptr, runtime_index(out), out.count);
      } else if (shape.reduces_leading_axis && enough_pixels && shape.input.is_compact() &&
                 out.is_compact()) {
        launch_receive_power<T>(shape.input.data, out.data, shape.reduced.count, out.count, stream);
      } else {
        invoke_matx([&] {
          auto packed =
              matx::make_tensor<cuda::std::complex<T>>({shape.retained.count, shape.reduced.count},
                                                       matx::MATX_ASYNC_DEVICE_MEMORY,
                                                       stream);
          auto result = matx::make_tensor<T>({out.count}, matx::MATX_ASYNC_DEVICE_MEMORY, stream);
          pack_power<T>
              <<<power_blocks(shape.input.count), 256, 0, stream>>>(runtime_index(shape.retained),
                                                                    runtime_index(shape.reduced),
                                                                    packed.Data(),
                                                                    shape.reduced.count,
                                                                    shape.input.count);
          cuda_check(cudaGetLastError());
          (result = matx::sum(matx::abs2(packed), {1})).run(stream);
          publish_power<T><<<power_blocks(out.count), 256, 0, stream>>>(result.Data(),
                                                                        runtime_index(out),
                                                                        out.count);
          cuda_check(cudaGetLastError());
        });
      }
      cuda_check(cudaGetLastError());
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_power(const DLTensor* input,
                                  const DLTensor* output,
                                  const int32_t* axes,
                                  uint64_t axis_count,
                                  cudaStream_t stream,
                                  curf_error* error) {
  return curf::detail::guard_call("curf_power", error, [=] {
    const auto shape = curf::detail::power_shape(input, axes, axis_count, true);
    if (shape.bits == 32)
      curf::detail::execute_power<float>(shape, output, stream);
    else
      curf::detail::execute_power<double>(shape, output, stream);
  });
}

extern "C" curf_status curf_power_requirements(const DLTensor* input,
                                               const int32_t* axes,
                                               uint64_t axis_count,
                                               curf_tensor_requirements* output,
                                               int64_t* shape_storage,
                                               uint64_t shape_capacity,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_power_requirements", error, [=] {
    const auto shape = curf::detail::power_shape(input, axes, axis_count, false);
    std::vector<curf::detail::MetadataRegion> borrowed{
        curf::detail::metadata_region_for(std::span(input, 1)),
        curf::detail::metadata_region_for(std::span(input->shape, input->ndim)),
        curf::detail::metadata_region_for(std::span(axes, axis_count))};
    if (input->strides)
      borrowed.push_back(curf::detail::metadata_region_for(std::span(input->strides, input->ndim)));
    const DLDataType dtype{kDLFloat, static_cast<std::uint8_t>(shape.bits), 1};
    auto staged = curf::detail::prepare_tensor_requirements(dtype,
                                                            shape.retained.shape,
                                                            shape.bits / 8,
                                                            shape.bits / 8,
                                                            output,
                                                            shape_storage,
                                                            shape_capacity,
                                                            borrowed);
    staged.publish();
  });
}

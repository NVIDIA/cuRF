// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <cuda/std/cmath>
#include <cuda/std/complex>
#include <type_traits>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/cuda_layout.hpp"
#include "common/processing/matx_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/runtime_layout.hpp"
#include "curf/signal/conditioning.h"

namespace curf::detail {
  namespace {
    struct ClutterShape {
      RuntimeLayout input;
      std::vector<std::int64_t> output;
      int axis, bits;
      std::int64_t samples, output_samples, trailing = 1, rows;
      bool complex;
    };

    ClutterShape clutter_shape(const DLTensor* input,
                               const DLTensor* weights,
                               int axis,
                               curf_clutter_method method,
                               bool execution) {
      if (!input || (input->dtype.code != kDLFloat && input->dtype.code != kDLComplex) ||
          method < CURF_CLUTTER_NONE || method > CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH)
        throw std::invalid_argument("Clutter dtype or method is invalid");
      const bool complex = input->dtype.code == kDLComplex;
      const int bits = input->dtype.bits / (complex ? 2 : 1);
      if ((bits != 32 && bits != 64) || input->dtype.bits != bits * (complex ? 2 : 1))
        throw std::invalid_argument("Clutter requires float/double component precision");
      auto in = runtime_layout(input, input->dtype.code, input->dtype.bits, execution);
      if (axis < 0) axis += input->ndim;
      if (axis < 0 || axis >= input->ndim) throw std::invalid_argument("Clutter axis is invalid");
      const auto samples = in.shape[axis];
      const int loss = method == CURF_CLUTTER_SINGLE_DELAY   ? 1
                       : method == CURF_CLUTTER_DOUBLE_DELAY ? 2
                                                             : 0;
      if (samples <= loss || (method == CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH && samples < 2))
        throw std::invalid_argument("Clutter sample axis is too short");
      if (weights) {
        const auto values = runtime_layout(weights, kDLFloat, bits, execution);
        if (values.shape.size() != 1 || values.shape[0] != samples)
          throw std::invalid_argument("Clutter weights must match the unfiltered axis");
      }
      ClutterShape result{std::move(in), {}, axis, bits, samples, samples - loss, 1, 0, complex};
      result.output = result.input.shape;
      result.output[axis] = result.output_samples;
      result.rows = result.input.count / samples;
      if (result.rows)
        for (std::size_t i = axis + 1; i < result.output.size(); ++i)
          result.trailing *= result.output[i];
      return result;
    }

    unsigned clutter_blocks(std::int64_t count) {
      return static_cast<unsigned>(std::min<std::int64_t>(1 + (count - 1) / 256, 65535));
    }

    template <typename Value, typename T>
    __global__ void delay_clutter(RuntimeIndex input,
                                  RuntimeIndex output,
                                  std::int64_t samples,
                                  std::int64_t bins,
                                  std::int64_t trailing,
                                  std::int64_t axis_stride,
                                  std::int64_t count,
                                  curf_clutter_method method) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step) {
        const std::int64_t pulse_row = i / trailing;
        const std::int64_t outer = pulse_row / bins;
        const std::int64_t sample = pulse_row - outer * bins;
        const std::int64_t index = i + outer * (samples - bins) * trailing;
        const auto* data = static_cast<const Value*>(input.data);
        const std::int64_t base = input.offset(index);
        Value result = data[base];
        if (method == CURF_CLUTTER_SINGLE_DELAY)
          result = data[base + axis_stride] - result;
        else if (method == CURF_CLUTTER_DOUBLE_DELAY ||
                 method == CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH) {
          const bool preserve = method == CURF_CLUTTER_DOUBLE_DELAY_PRESERVE_LENGTH;
          if (preserve && sample == 0) {
            result = data[base + axis_stride] - result;
          } else if (preserve && sample == samples - 1) {
            result -= data[base - axis_stride];
          } else {
            const std::int64_t center_index = preserve ? base : base + axis_stride;
            const Value first = preserve ? data[base - axis_stride] : result;
            const Value center = preserve ? result : data[center_index];
            // The length-preserving profile retains the simulator's complex
            // multiplication and its cross terms for nonfinite operands.
            const Value twice = preserve ? Value{2} * center : center * T{2};
            result = first - twice + data[center_index + axis_stride];
          }
        }
        static_cast<Value*>(output.data)[output.offset(i)] = result;
      }
    }

    template <typename Value, typename T, typename Wide>
    __global__ void pack_clutter(RuntimeIndex input,
                                 Wide* packed,
                                 const T* weights,
                                 std::int64_t weight_stride,
                                 std::int64_t samples,
                                 std::int64_t trailing,
                                 std::int64_t count) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step) {
        const auto row = i / samples, sample = i % samples;
        const auto logical =
            (row / trailing) * samples * trailing + row % trailing + sample * trailing;
        const Wide value = static_cast<const Value*>(input.data)[input.offset(logical)];
        packed[i] = weights ? value * static_cast<double>(weights[sample * weight_stride]) : value;
      }
    }

    struct ClutterDenominatorFlags {
      __host__ __device__ std::uint32_t operator()(double denominator) const {
        return !cuda::std::isfinite(denominator) ? CURF_WINDOW_STATUS_NONFINITE_DENOMINATOR
               : denominator == 0                ? CURF_WINDOW_STATUS_ZERO_DENOMINATOR
                                                 : CURF_WINDOW_STATUS_SUCCESS;
      }
    };

    template <typename Value, typename Wide>
    __global__ void subtract_clutter(RuntimeIndex input,
                                     RuntimeIndex output,
                                     const Wide* numerators,
                                     const double* denominator,
                                     const std::uint32_t* status,
                                     std::int64_t samples,
                                     std::int64_t trailing,
                                     std::int64_t count) {
      const auto step = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
      for (auto i = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
           i += step) {
        const auto row = i / samples, sample = i % samples;
        const auto logical =
            (row / trailing) * samples * trailing + row % trailing + sample * trailing;
        Value result{};
        if (!status || !*status) {
          const Wide value = static_cast<const Value*>(input.data)[input.offset(logical)];
          result = static_cast<Value>(value - numerators[row] / *denominator);
        }
        static_cast<Value*>(output.data)[output.offset(logical)] = result;
      }
    }

    template <typename T, bool Complex>
    void execute_clutter(const ClutterShape& shape,
                         const DLTensor* weights,
                         const DLTensor* output,
                         const DLTensor* device_status,
                         curf_clutter_method method,
                         cudaStream_t stream) {
      using Value = std::conditional_t<Complex, cuda::std::complex<T>, T>;
      using Wide = std::conditional_t<Complex, cuda::std::complex<double>, double>;
      const auto out = runtime_layout(output, Complex ? kDLComplex : kDLFloat, sizeof(Value) * 8);
      if (out.shape != shape.output) throw std::invalid_argument("Clutter output shape mismatch");
      if (method == CURF_CLUTTER_NONE)
        runtime_primary_alias(shape.input, out);
      else if (metadata_regions_overlap(shape.input.region, out.region))
        throw std::invalid_argument("Clutter reduction/delay output must be disjoint");
      TensorView values{}, flags{};
      const bool weighted = weights && method == CURF_CLUTTER_MEAN_SUBTRACTION;
      if (weights) {
        values = tensor_view(weights, 1, kDLFloat, sizeof(T) * 8);
        if (metadata_regions_overlap(values.region, out.region))
          throw std::invalid_argument("Clutter output overlaps weights");
      }
      if (weighted && !device_status)
        throw std::invalid_argument("Supplied weighted projection requires a status scalar");
      if (device_status) {
        flags = device_scalar(device_status, kDLUInt, 32);
        for (const auto& region : std::array{shape.input.region, out.region, values.region})
          if (metadata_regions_overlap(flags.region, region))
            throw std::invalid_argument("Clutter status overlaps numerical storage");
      }
      check_stream_context(stream);
      invoke_matx([&] {
        auto status =
            matx::detail::tensor_impl_t<std::uint32_t, 0>(static_cast<std::uint32_t*>(flags.data),
                                                          cuda::std::array<matx::index_t, 0>{});
        if (method != CURF_CLUTTER_MEAN_SUBTRACTION) {
          if (device_status) (status = CURF_WINDOW_STATUS_SUCCESS).run(stream);
          if (out.count)
            delay_clutter<Value, T>
                <<<clutter_blocks(out.count), 256, 0, stream>>>(runtime_index(shape.input),
                                                                runtime_index(out),
                                                                shape.samples,
                                                                shape.output_samples,
                                                                shape.trailing,
                                                                shape.input.strides[shape.axis],
                                                                out.count,
                                                                method);
          cuda_check(cudaGetLastError());
          return;
        }
        auto denominator = matx::make_tensor<double>({}, matx::MATX_ASYNC_DEVICE_MEMORY, stream);
        if (weighted) {
          const auto coefficients =
              matx::detail::tensor_impl_t<T, 1>(static_cast<T*>(values.data),
                                                cuda::std::array<matx::index_t, 1>{shape.samples},
                                                cuda::std::array<matx::index_t, 1>{values.s0});
          (denominator = matx::sum(matx::as_type<double>(coefficients))).run(stream);
          (status = matx::apply(ClutterDenominatorFlags{}, denominator)).run(stream);
        } else {
          (denominator = static_cast<double>(shape.samples)).run(stream);
          if (device_status) (status = CURF_WINDOW_STATUS_SUCCESS).run(stream);
        }
        if (!shape.rows) return;
        auto packed = matx::make_tensor<Wide>({shape.rows, shape.samples},
                                              matx::MATX_ASYNC_DEVICE_MEMORY,
                                              stream);
        auto numerators =
            matx::make_tensor<Wide>({shape.rows}, matx::MATX_ASYNC_DEVICE_MEMORY, stream);
        pack_clutter<Value, T, Wide><<<clutter_blocks(shape.input.count), 256, 0, stream>>>(
            runtime_index(shape.input),
            packed.Data(),
            weighted ? static_cast<const T*>(values.data) : nullptr,
            values.s0,
            shape.samples,
            shape.trailing,
            shape.input.count);
        cuda_check(cudaGetLastError());
        (numerators = matx::sum(packed, {1})).run(stream);
        subtract_clutter<Value, Wide><<<clutter_blocks(out.count), 256, 0, stream>>>(
            runtime_index(shape.input),
            runtime_index(out),
            numerators.Data(),
            denominator.Data(),
            static_cast<const std::uint32_t*>(flags.data),
            shape.samples,
            shape.trailing,
            out.count);
        cuda_check(cudaGetLastError());
      });
    }

    void clutter(const DLTensor* input,
                 const DLTensor* weights,
                 const DLTensor* output,
                 const DLTensor* status,
                 int axis,
                 curf_clutter_method method,
                 cudaStream_t stream) {
      const auto shape = clutter_shape(input, weights, axis, method, true);
      if (shape.bits == 32) {
        if (shape.complex)
          execute_clutter<float, true>(shape, weights, output, status, method, stream);
        else
          execute_clutter<float, false>(shape, weights, output, status, method, stream);
      } else {
        if (shape.complex)
          execute_clutter<double, true>(shape, weights, output, status, method, stream);
        else
          execute_clutter<double, false>(shape, weights, output, status, method, stream);
      }
    }
  }  // namespace
}  // namespace curf::detail

extern "C" curf_status curf_suppress_clutter(const DLTensor* input,
                                             const DLTensor* weights,
                                             const DLTensor* output,
                                             const DLTensor* device_status,
                                             int32_t axis,
                                             curf_clutter_method method,
                                             cudaStream_t stream,
                                             curf_error* error) {
  return curf::detail::guard_call("curf_suppress_clutter", error, [=] {
    curf::detail::clutter(input, weights, output, device_status, axis, method, stream);
  });
}

extern "C" curf_status curf_suppress_clutter_requirements(const DLTensor* input,
                                                          const DLTensor* weights,
                                                          curf_processing_requirements* output,
                                                          int64_t* shape_storage,
                                                          uint64_t shape_capacity,
                                                          int32_t axis,
                                                          curf_clutter_method method,
                                                          curf_error* error) {
  return curf::detail::guard_call("curf_suppress_clutter_requirements", error, [=] {
    const auto shape = curf::detail::clutter_shape(input, weights, axis, method, false);
    if (!output) throw std::invalid_argument("Clutter requirements output is null");
    std::vector<curf::detail::MetadataRegion> borrowed;
    for (const auto* tensor : {input, weights}) {
      if (!tensor) continue;
      borrowed.push_back(curf::detail::metadata_region_for(std::span(tensor, 1)));
      borrowed.push_back(curf::detail::metadata_region_for(std::span(tensor->shape, tensor->ndim)));
      if (tensor->strides)
        borrowed.push_back(
            curf::detail::metadata_region_for(std::span(tensor->strides, tensor->ndim)));
    }
    const auto record = curf::detail::metadata_region_for(std::span(output, 1));
    for (const auto region : borrowed) curf::detail::require_disjoint_metadata(record, region);
    auto primary = curf::detail::prepare_tensor_requirements(input->dtype,
                                                             shape.output,
                                                             input->dtype.bits / 8,
                                                             input->dtype.bits / 8,
                                                             &output->output,
                                                             shape_storage,
                                                             shape_capacity,
                                                             borrowed);
    curf::detail::require_disjoint_metadata(
        record,
        curf::detail::metadata_region_for(primary.shape_output));
    curf_processing_requirements staged{};
    staged.output = primary.record;
    if (weights && method == CURF_CLUTTER_MEAN_SUBTRACTION) {
      staged.flags = CURF_REQUIREMENTS_HAS_VALIDATION_STATUS;
      staged.validation_status = {{kDLUInt, 32, 1}, 0, 4, 4};
    }
    primary.publish();
    *output = staged;
  });
}

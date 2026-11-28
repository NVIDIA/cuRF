// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Simulator CA-CFAR adapter for the shared training-ring core.
 *
 * Complete-map execution shares clipped-ring training with checked CFAR.
 * This profile retains the simulator's component-width power, raw sum and
 * thresholded ratio.
 */
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <curf_internal/native_stream.hpp>
#include <curf_internal/native_tensor.hpp>
#include <iterator>
#include <limits>
#include <span>
#include <type_traits>

#include "detection/cfar_internal.hpp"
#include "detection/cfar_training.cuh"

namespace curf::dsp {
  namespace {
    // Byte and shape arithmetic must fit int64; element indices and strides
    // stay within int32.
    using Span = internal::ByteSpan;
    constexpr std::size_t kMaximumIndex =
        static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
    constexpr unsigned kThreads = 256;

    // Input dtypes of the complete-map apply.
    bool supported(DType dtype) noexcept {
      return dtype == DType::f32 || dtype == DType::f64 || dtype == DType::c64 ||
             dtype == DType::c128;
    }

    // Power, noise and metric use the input's real component type.
    DType component_dtype(DType dtype) noexcept {
      return dtype == DType::f32 || dtype == DType::c64 ? DType::f32 : DType::f64;
    }

    // Validate the dtype, mask and grid sizes and the index limits before any
    // storage is touched.
    Status validate_geometry(DType dtype, const CfarOptions& options) noexcept {
      if (!dtype_size(dtype)) return invalid("CFAR input dtype is unknown");
      if (!supported(dtype)) return unsupported("CFAR input dtype is outside this arithmetic core");
      if (options.num_pulses < 0 || options.num_samples < 0)
        return invalid("CFAR configured grid has a negative axis");
      if (!options.num_pulses || !options.num_samples)
        return unsupported("CFAR configured empty grid is outside this core");

      const std::int64_t mask_doppler =
          2 * (static_cast<std::int64_t>(options.doppler_train) + options.doppler_guard) + 1;
      const std::int64_t mask_range =
          2 * (static_cast<std::int64_t>(options.range_train) + options.range_guard) + 1;
      std::size_t mask_elements = 0, grid_elements = 0;
      if (!internal::checked_size_product(static_cast<std::size_t>(mask_doppler),
                                          static_cast<std::size_t>(mask_range),
                                          mask_elements) ||
          !internal::checked_size_product(static_cast<std::size_t>(options.num_pulses),
                                          static_cast<std::size_t>(options.num_samples),
                                          grid_elements))
        return invalid("CFAR configured shape product overflows");
      std::size_t bytes = 0;
      if (!internal::checked_size_product(grid_elements, sizeof(double), bytes))
        return invalid("CFAR configured byte count overflows");

      // Overflow checks come first, then 32-bit index limits.
      if (static_cast<std::size_t>(mask_doppler) > kMaximumIndex ||
          static_cast<std::size_t>(mask_range) > kMaximumIndex || mask_elements > kMaximumIndex ||
          grid_elements > kMaximumIndex ||
          static_cast<std::size_t>(options.num_pulses) > kMaximumIndex ||
          static_cast<std::size_t>(options.num_samples) > kMaximumIndex)
        return unsupported("CFAR configured geometry exceeds index32");

      return success();
    }

    // Check a tensor's metadata and compute the byte interval its nonnegative
    // strides reach, then check that interval against its allocation. Zero
    // strides (broadcast reads) are allowed. No CUDA call or data read.
    Status tensor_span(const Tensor& tensor, Span& result) noexcept {
      const TensorLayout& layout = tensor.layout();
      const std::size_t width = dtype_size(tensor.dtype());
      const Status status = internal::native_tensor_span(tensor, width, result);
      if (!is_ok(status)) return status;
      if (!internal::gpu_memory(tensor.device())) {
        if (tensor.device() != Device::host && tensor.device() != Device::host_pinned)
          return invalid("CFAR tensor memory category is unknown");
        return unsupported("CFAR requires CUDA or managed tensor storage");
      }
      if (tensor.device_id() < 0) return invalid("CFAR tensor device ID is negative");

      if (layout.elements > kMaximumIndex || result.bytes / width > kMaximumIndex)
        return unsupported("CFAR tensor span exceeds index32");
      for (std::size_t i = 0; i < layout.rank; ++i)
        if (static_cast<std::size_t>(layout.shape[i]) > kMaximumIndex ||
            static_cast<std::size_t>(layout.strides[i]) > kMaximumIndex)
          return unsupported("CFAR tensor shape or stride exceeds index32");
      return success();
    }

    // Require a dense tensor with exactly this dtype, shape and device, then
    // check its allocation span. Used for outputs and coefficient storage.
    Status dense_role(const Tensor& tensor,
                      DType dtype,
                      std::span<const std::int64_t> shape,
                      int device,
                      Span& span) noexcept {
      if (!tensor.valid() || tensor.dtype() != dtype || tensor.layout().rank != shape.size() ||
          !tensor.dense())
        return invalid("CFAR provided storage has the wrong dtype, rank or dense layout");
      for (std::size_t i = 0; i < shape.size(); ++i)
        if (tensor.layout().shape[i] != shape[i])
          return invalid("CFAR provided storage shape differs");

      const Status status = tensor_span(tensor, span);
      if (!is_ok(status)) return status;
      if (tensor.device_id() != device) return invalid("CFAR tensor devices differ");
      return success();
    }

    // Reject any pair of aliased roles before a kernel can write one of them.
    Status disjoint(std::span<const Span> spans) noexcept {
      for (std::size_t i = 0; i < spans.size(); ++i)
        for (std::size_t j = 0; j < i; ++j)
          if (internal::overlap(spans[i], spans[j]))
            return invalid("CFAR input, output, setup and scratch roles must be disjoint");
      return success();
    }

    // Number of 256-thread blocks covering count elements. Callers skip empty
    // work instead of launching a zero-block grid.
    unsigned blocks(std::size_t count) noexcept {
      return static_cast<unsigned>((count + kThreads - 1) / kThreads);
    }

    // Input descriptor passed by value to stride-aware kernels. Shape and
    // strides are in elements.
    struct InputArray {
      const void* data = nullptr;
      std::int64_t shape[kMaxTensorRank]{};
      std::int64_t strides[kMaxTensorRank]{};
      std::uint8_t rank = 0;
    };

    InputArray input_array(const cfar_detail::Array& input) noexcept {
      InputArray result;
      result.data = input.data();
      result.rank = input.layout().rank;
      for (std::size_t i = 0; i < result.rank; ++i) {
        result.shape[i] = input.layout().shape[i];
        result.strides[i] = input.layout().strides[i];
      }
      return result;
    }

    // Element offset of row-major logical index i, including zero (broadcast)
    // strides. The caller checked the rank and stride bounds.
    __device__ std::size_t logical_offset(InputArray input, std::size_t i) {
      std::size_t offset = 0;
      for (int axis = static_cast<int>(input.rank) - 1; axis >= 0; --axis) {
        offset += (i % input.shape[axis]) * input.strides[axis];
        i /= input.shape[axis];
      }
      return offset;
    }

    // Round magnitude to component precision before applying the power exponent.
    // This preserves the simulator reference's hypot and pow arithmetic.
    template <typename T, typename Real>
    __global__ void store_power(InputArray input, Real* power, std::size_t count, Real exponent) {
      const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const T sample = static_cast<const T*>(input.data)[logical_offset(input, i)];
      Real magnitude;
      if constexpr (std::is_same_v<T, c64>)
        magnitude = hypotf(sample.real(), sample.imag());
      else if constexpr (std::is_same_v<T, c128>)
        magnitude = hypot(sample.real(), sample.imag());
      else if constexpr (std::is_same_v<T, float>)
        magnitude = fabsf(sample);
      else
        magnitude = fabs(sample);
      if constexpr (std::is_same_v<Real, float>)
        power[i] = powf(magnitude, exponent);
      else
        power[i] = pow(magnitude, exponent);
    }

    __device__ curf::detail::detection::TrainingRing stage_ring(const CfarOptions& options,
                                                                int rows,
                                                                int columns,
                                                                int row,
                                                                int column) {
      return {curf::detail::detection::training_axis(row,
                                                     rows,
                                                     options.doppler_guard,
                                                     options.doppler_train + options.doppler_guard),
              curf::detail::detection::training_axis(column,
                                                     columns,
                                                     options.range_guard,
                                                     options.range_train + options.range_guard)};
    }

    __device__ double ca_coefficient(double pfa, std::int64_t training_count) {
      // The zero-count coefficient is +infinity, so zero training power still
      // produces the simulator's NaN ratio.
      return expm1(-log(pfa) / static_cast<double>(training_count));
    }

    __global__ void stage_coefficients(double pfa, double* alpha, std::size_t count) {
      const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
      if (i < count) alpha[i] = ca_coefficient(pfa, static_cast<std::int64_t>(i));
    }

    template <typename Real, bool Reverse, bool UseTable>
    __global__ void evaluate_ca(const Real* power,
                                Real* noise,
                                Real* metric,
                                const double* alpha,
                                CfarOptions options,
                                int rows,
                                int columns,
                                unsigned count) {
      // Stage admission bounds both the plane and the total grid at INT32_MAX.
      const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
      if (i >= count) return;
      const unsigned plane = static_cast<unsigned>(rows) * columns;
      const unsigned cell = i % plane;
      const unsigned base = i - cell;
      const int row = static_cast<int>(cell / columns);
      const int column = static_cast<int>(cell % columns);
      const auto ring = stage_ring(options, rows, columns, row, column);
      const std::int64_t coefficient = rows == options.num_pulses && columns == options.num_samples
                                           ? ring.count()
                                           : stage_ring(options,
                                                        static_cast<int>(options.num_pulses),
                                                        static_cast<int>(options.num_samples),
                                                        options.num_pulses == 1 ? 0 : row,
                                                        options.num_samples == 1 ? 0 : column)
                                                 .count();
      double scale;
      if constexpr (UseTable)
        scale = alpha[coefficient];
      else
        scale = ca_coefficient(options.false_alarm_probability, coefficient);
      const auto training = curf::detail::detection::ca_training<false, Reverse>(
          ring,
          [&](int y, int x) { return power[base + static_cast<unsigned>(y) * columns + x]; });
      // Round both the sum and the ratio at the published precision. Preserve
      // NaNs and apply the strict ratio cut to the rounded value.
      const auto stored_noise = static_cast<Real>(training.power);
      const auto ratio = static_cast<Real>(static_cast<double>(power[i]) /
                                           (static_cast<double>(stored_noise) * scale));
      noise[i] = stored_noise;
      metric[i] = ratio <= Real{1} ? Real{0} : ratio;
    }

    // Preserve component-width magnitude and power rounding before the shared CA traversal.
    template <typename T, typename Real>
    Status apply_planes(const cfar_detail::Array& input,
                        const cfar_detail::Outputs& output,
                        const Tensor& alpha,
                        const CfarOptions& options,
                        const Stream& stream) {
      const std::size_t count = input.layout().elements;
      auto* power = static_cast<Real*>(output.power.data());
      auto* noise = static_cast<Real*>(output.noise.data());
      auto* metric = static_cast<Real*>(output.metric.data());

      store_power<T, Real><<<blocks(count), kThreads, 0, stream.handle()>>>(input_array(input),
                                                                            power,
                                                                            count,
                                                                            Real{2});
      const Status status = cuda_status(cudaPeekAtLastError());
      if (!is_ok(status)) return status;

      const std::uint8_t rank = input.layout().rank;
      const auto rows = static_cast<int>(input.layout().shape[rank - 2]);
      const auto columns = static_cast<int>(input.layout().shape[rank - 1]);
      const std::int64_t mask_rows =
          2 * (std::int64_t{options.doppler_train} + options.doppler_guard) + 1;
      const std::int64_t mask_columns =
          2 * (std::int64_t{options.range_train} + options.range_guard) + 1;
      const bool reverse = mask_rows * mask_columns > static_cast<std::int64_t>(rows) * columns;
      const auto* coefficients = static_cast<const double*>(alpha.data());
      const unsigned elements = static_cast<unsigned>(count);
      const auto evaluate = [&]<bool UseTable>() {
        const unsigned grid = blocks(count);
        if (reverse)
          evaluate_ca<Real, true, UseTable><<<grid, kThreads, 0, stream.handle()>>>(power,
                                                                                    noise,
                                                                                    metric,
                                                                                    coefficients,
                                                                                    options,
                                                                                    rows,
                                                                                    columns,
                                                                                    elements);
        else
          evaluate_ca<Real, false, UseTable><<<grid, kThreads, 0, stream.handle()>>>(power,
                                                                                     noise,
                                                                                     metric,
                                                                                     coefficients,
                                                                                     options,
                                                                                     rows,
                                                                                     columns,
                                                                                     elements);
      };
      if (coefficients)
        evaluate.template operator()<true>();
      else
        evaluate.template operator()<false>();
      return cuda_status(cudaPeekAtLastError());
    }
  }  // namespace

  namespace cfar_detail {
    namespace {
      // Check that a stage descriptor is dense rank 3 on the GPU and that its
      // address arithmetic and index bounds are valid. The descriptor carries
      // no allocation, so the runtime is responsible for its lifetime.
      Status array_span(const Array& value, Span& span) noexcept {
        if (value.layout().rank != 3) return invalid("CFAR Stage descriptor must have rank3");
        TensorLayout dense;
        const Status status =
            dense_layout(value.type, {value.layout().shape.data(), value.layout().rank}, dense);
        if (!is_ok(status)) return status;
        if (dense.shape != value.layout().shape || dense.strides != value.layout().strides ||
            dense.elements != value.layout().elements || dense.bytes != value.layout().bytes)
          return invalid("CFAR Stage descriptor must have its exact dense rank3 layout");
        if (!internal::gpu_memory(value.memory) || value.device < 0)
          return invalid("CFAR Stage descriptor requires device storage");

        const std::uintptr_t address = reinterpret_cast<std::uintptr_t>(value.data());
        if ((dense.bytes && !address) || (!dense.bytes && address) ||
            address % dtype_size(value.type) ||
            dense.bytes > std::numeric_limits<std::uintptr_t>::max() - address)
          return invalid("CFAR Stage descriptor span is malformed");
        span = {address, dense.bytes};

        if (dense.elements > kMaximumIndex)
          return unsupported("CFAR Stage descriptor exceeds index32");
        for (std::size_t i = 0; i < dense.rank; ++i)
          if (static_cast<std::size_t>(dense.shape[i]) > kMaximumIndex ||
              static_cast<std::size_t>(dense.strides[i]) > kMaximumIndex)
            return unsupported("CFAR Stage shape or stride exceeds index32");
        return success();
      }
    }  // namespace

    // Validate the dense [batch, Doppler, range] stage profile.
    Status stage_configuration(DType dtype,
                               std::span<const std::int64_t> shape,
                               const CfarOptions& options) noexcept {
      if (shape.size() != 3) return invalid("CFAR Stage input shape must have rank3");
      TensorLayout layout;
      Status status = dense_layout(dtype, shape, layout);
      if (!is_ok(status)) return status;
      status = validate_geometry(dtype, options);
      if (!is_ok(status)) return status;

      if (shape[1] <= 0 || shape[2] <= 0)
        return unsupported("CFAR empty last axes are outside this core");
      if (layout.elements > kMaximumIndex) return unsupported("CFAR Stage input exceeds index32");
      for (std::size_t i = 0; i < 3; ++i)
        if (static_cast<std::size_t>(layout.shape[i]) > kMaximumIndex ||
            static_cast<std::size_t>(layout.strides[i]) > kMaximumIndex)
          return unsupported("CFAR Stage input shape or stride exceeds index32");
      if (layout.elements && ((options.num_pulses != 1 && options.num_pulses != shape[1]) ||
                              (options.num_samples != 1 && options.num_samples != shape[2])))
        return invalid("CFAR configured alpha cannot broadcast into the actual slice");

      return success();
    }

    std::int64_t stage_coefficient_count(const CfarOptions& options) noexcept {
      if (!is_ok(validate_geometry(DType::f64, options))) return 0;
      const std::int64_t rows = options.num_pulses, columns = options.num_samples;
      const auto width = [](std::int64_t extent, std::uint32_t train, std::uint32_t guard) {
        return std::min(extent, 2 * (std::int64_t{train} + guard) + 1);
      };
      // The clipped outer rectangle contains the CUT. Its maximum area
      // therefore bounds the length of the table, including the zero entry.
      const std::int64_t bound = width(rows, options.doppler_train, options.doppler_guard) *
                                 width(columns, options.range_train, options.range_guard);
      return bound < rows * columns ? bound : 0;
    }

    Status prepare_stage(const CfarOptions& options,
                         const Tensor& alpha,
                         const Stream& stream) noexcept {
      Status status = validate_geometry(DType::f64, options);
      if (!is_ok(status)) return status;
      if (!(options.false_alarm_probability > 0 && options.false_alarm_probability < 1))
        return invalid("CFAR false-alarm probability must be in (0, 1)");
      const std::int64_t shape[] = {stage_coefficient_count(options)};
      if (!shape[0]) {
        if (alpha.valid()) return invalid("CFAR coefficient storage is unused");
        if (stream.device_id() < 0) return invalid("CFAR requires a CUDA stream");
        status = internal::require_owning_stream(stream, stream.device_id());
        return is_ok(status) ? stream_admission(stream, true) : status;
      }
      Span coefficients;
      status = dense_role(alpha, DType::f64, shape, stream.device_id(), coefficients);
      if (is_ok(status)) status = internal::require_owning_stream(stream, alpha.device_id());
      if (is_ok(status)) status = stream_admission(stream, true);
      if (is_ok(status)) status = alpha.record_use(stream);
      if (is_ok(status)) status = alpha.wait_ready(stream);
      if (!is_ok(status)) return status;
      const std::size_t count = alpha.layout().elements;
      stage_coefficients<<<blocks(count), kThreads, 0, stream.handle()>>>(
          options.false_alarm_probability,
          static_cast<double*>(alpha.data()),
          count);
      status = cuda_status(cudaPeekAtLastError());
      return is_ok(status) ? stream.synchronize() : status;
    }

    // Check the stage's input and output descriptors together with the
    // coefficients. Metadata only: the stream is queried and work
    // submitted later.
    Status stage_preflight(DType dtype,
                           const Array& input,
                           const Outputs& output,
                           const CfarOptions& options,
                           const Tensor& alpha,
                           const Stream& stream) noexcept {
      if (input.type != dtype) return invalid("CFAR Stage input dtype differs");
      if (!(options.false_alarm_probability > 0 && options.false_alarm_probability < 1))
        return invalid("CFAR false-alarm probability must be in (0, 1)");
      Status status =
          stage_configuration(dtype, {input.layout().shape.data(), input.layout().rank}, options);
      if (!is_ok(status)) return status;

      // Span order: input, power, noise, metric, alpha.
      std::array<Span, 5> spans{};
      status = array_span(input, spans[0]);
      if (!is_ok(status)) return status;
      const Array* outputs[] = {&output.power, &output.noise, &output.metric};
      for (std::size_t i = 0; i < std::size(outputs); ++i) {
        const Array& value = *outputs[i];
        if (value.type != component_dtype(dtype) || value.device != input.device ||
            value.layout().shape != input.layout().shape)
          return invalid("CFAR Stage output dtype, device or shape differs");
        status = array_span(value, spans[i + 1]);
        if (!is_ok(status)) return status;
      }

      const std::int64_t shape[] = {stage_coefficient_count(options)};
      if (shape[0])
        status = dense_role(alpha, DType::f64, shape, input.device, spans[4]);
      else if (alpha.valid())
        return invalid("CFAR coefficient storage is unused");
      if (is_ok(status)) status = disjoint(spans);
      if (is_ok(status)) status = internal::require_owning_stream(stream, input.device);
      return status;
    }

    // Query capture even for empty work; nonempty work also checks the current
    // and stream devices before anything is submitted.
    Status stream_admission(const Stream& stream, bool nonempty) noexcept {
      const Status status = internal::refuse_capture(stream);
      if (!is_ok(status) || !nonempty) return status;
      return internal::require_current_stream_device(stream);
    }

    // Dispatch the admitted dtype; nothing waits for the submitted kernels.
    Status run(DType dtype,
               const Array& input,
               const Outputs& output,
               const Tensor& alpha,
               const CfarOptions& options,
               const Stream& stream) noexcept {
      if (!input.layout().elements) return success();
      switch (dtype) {
        case DType::f32:
          return apply_planes<float, float>(input, output, alpha, options, stream);
        case DType::f64:
          return apply_planes<double, double>(input, output, alpha, options, stream);
        case DType::c64:
          return apply_planes<c64, float>(input, output, alpha, options, stream);
        case DType::c128:
          return apply_planes<c128, double>(input, output, alpha, options, stream);
        default:
          return failure(StatusCode::internal, "CFAR prepared dtype is invalid");
      }
    }
  }  // namespace cfar_detail
}  // namespace curf::dsp

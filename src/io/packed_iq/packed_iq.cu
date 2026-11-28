// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <cuda/std/complex>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/collection_layout.cuh"
#include "curf/io/packed_iq.h"

namespace curf::detail {
  namespace {
    using namespace collection;

    bool bit_order(std::uint32_t order) {
      return order == CURF_PACKED_LSB_FIRST || order == CURF_PACKED_MSB_FIRST;
    }

    std::uint64_t component_bytes(const curf_packed_iq_component& component,
                                  const curf_packed_iq_layout& layout) {
      const auto width = component.width_bits;
      if (!width || width > 32 || !bit_order(component.stream_bit_order) ||
          !bit_order(component.code_bit_order) ||
          (component.byte_order != CURF_PACKED_LITTLE_ENDIAN &&
           component.byte_order != CURF_PACKED_BIG_ENDIAN) ||
          component.mapping < CURF_PACKED_UNSIGNED || component.mapping > CURF_PACKED_CODE_LEVELS ||
          !std::isfinite(component.scale) || !std::isfinite(component.bias))
        throw std::invalid_argument("Invalid packed I/Q component encoding");
      if (!layout.sample_count) return 0;

      const auto logical_samples = std::min(layout.samples_per_row, layout.sample_count);
      const auto last = layout.sample_count - 1;
      const auto row = last / layout.samples_per_row;
      const auto column = last % layout.samples_per_row;
      if (logical_samples > 1 && component.sample_stride_bits < width)
        throw std::invalid_argument("Packed I/Q component samples overlap");
      const auto row_width =
          checked_span_add(checked_span_multiply(logical_samples - 1, component.sample_stride_bits),
                           width);
      if (row && component.row_stride_bits < row_width)
        throw std::invalid_argument("Packed I/Q component rows overlap");

      const auto last_row = checked_span_multiply(row, component.row_stride_bits);
      const auto last_column = checked_span_multiply(column, component.sample_stride_bits);
      const auto last_bit =
          checked_span_add(component.start_bit,
                           checked_span_add(last_row, checked_span_add(last_column, width - 1)));
      return last_bit / 8 + 1;
    }

    std::uint64_t byte_count(const curf_packed_iq_layout* layout) {
      if (!layout || layout->sample_count < 0 || layout->samples_per_row <= 0)
        throw std::invalid_argument("Invalid packed I/Q sample extents");
      return std::max(component_bytes(layout->i, *layout), component_bytes(layout->q, *layout));
    }

    __device__ std::uint32_t extract(const RuntimeIndex& bytes,
                                     const curf_packed_iq_component& component,
                                     std::uint64_t start) {
      // Load each intersected byte once. Normalize the window to stream-bit order
      // before splitting it into the code's possibly short final chunk.
      const unsigned lead = start & 7U;
      const unsigned nbytes = (lead + component.width_bits + 7) / 8;
      const std::uint64_t first = start >> 3;
      std::uint64_t window = 0;
      for (unsigned i = 0; i < nbytes; ++i) {
        unsigned value = read<std::uint8_t>(bytes, first + i);
        if (component.stream_bit_order == CURF_PACKED_MSB_FIRST) value = __brev(value) >> 24;
        window |= static_cast<std::uint64_t>(value) << (8 * i);
      }
      window >>= lead;
      std::uint32_t code = 0;
      for (unsigned offset = 0; offset < component.width_bits; offset += 8) {
        const unsigned width = min(8U, component.width_bits - offset);
        unsigned chunk = (window >> offset) & ((1U << width) - 1);
        if (component.code_bit_order == CURF_PACKED_MSB_FIRST)
          chunk = __brev(chunk) >> (32 - width);
        const unsigned shift = component.byte_order == CURF_PACKED_LITTLE_ENDIAN
                                   ? offset
                                   : component.width_bits - offset - width;
        code |= chunk << shift;
      }
      return code;
    }

    template <typename T>
    __device__ T decode(const RuntimeIndex& bytes,
                        const RuntimeIndex& levels,
                        const curf_packed_iq_component& component,
                        std::int64_t row,
                        std::int64_t column) {
      const auto start = component.start_bit + row * component.row_stride_bits +
                         column * component.sample_stride_bits;
      const auto code = extract(bytes, component, start);
      const std::int64_t midpoint = INT64_C(1) << (component.width_bits - 1);
      double mapped = code;
      switch (component.mapping) {
        case CURF_PACKED_TWOS_COMPLEMENT:
          if (code >= midpoint) mapped = static_cast<std::int64_t>(code) - 2 * midpoint;
          break;
        case CURF_PACKED_OFFSET_BINARY:
          mapped = static_cast<std::int64_t>(code) - midpoint;
          break;
        case CURF_PACKED_CODE_LEVELS:
          mapped = read<T>(levels, code);
          break;
      }
      return static_cast<T>(fma(mapped, component.scale, component.bias));
    }

    template <typename T>
    __global__ void decode_kernel(curf_packed_iq_layout spec,
                                  RuntimeIndex bytes,
                                  RuntimeIndex i_levels,
                                  RuntimeIndex q_levels,
                                  RuntimeIndex output,
                                  RuntimeIndex status) {
      using Complex = cuda::std::complex<T>;
      for (std::int64_t index = blockIdx.x * blockDim.x + threadIdx.x; index < spec.sample_count;
           index += gridDim.x * blockDim.x) {
        const auto row = index / spec.samples_per_row;
        const auto column = index % spec.samples_per_row;
        T real = decode<T>(bytes, i_levels, spec.i, row, column);
        T imag = decode<T>(bytes, q_levels, spec.q, row, column);
        if (!isfinite(real) || !isfinite(imag)) {
          flag(status, 0, CURF_PACKED_INVALID_VALUE);
          real = static_cast<T>(CUDART_NAN);
          imag = real;
        }
        write(output, index, Complex(real, imag));
      }
    }

    RuntimeLayout lookup(const DLTensor* levels,
                         int bits,
                         const curf_packed_iq_component& component) {
      if (component.mapping == CURF_PACKED_CODE_LEVELS)
        return role(levels, kDLFloat, bits, {INT64_C(1) << component.width_bits});
      if (levels) throw std::invalid_argument("Packed I/Q lookup requires code-level mapping");
      return {};
    }
  }  // namespace
}  // namespace curf::detail

using namespace curf::detail;
using namespace curf::detail::collection;

extern "C" curf_status curf_decode_packed_iq_requirements(const curf_packed_iq_layout* layout,
                                                          curf_precision precision,
                                                          curf_processing_requirements* output,
                                                          std::uint64_t* minimum_input_bytes,
                                                          curf_error* error) {
  return guard_call("curf_decode_packed_iq_requirements", error, [&] {
    const auto bytes = byte_count(layout);
    if (!output || !minimum_input_bytes ||
        (precision != CURF_PRECISION_FLOAT32 && precision != CURF_PRECISION_FLOAT64))
      throw std::invalid_argument("Invalid packed I/Q sizing outputs or precision");
    const auto record = metadata_region_for(std::span(output, 1));
    const auto count = metadata_region_for(std::span(minimum_input_bytes, 1));
    const auto source = metadata_region_for(std::span(layout, 1));
    require_disjoint_metadata(record, count);
    require_disjoint_metadata(record, source);
    require_disjoint_metadata(count, source);
    const curf_processing_requirements result{
        requirement({layout->sample_count}, kDLComplex, static_cast<std::uint8_t>(2 * precision)),
        requirement({}, kDLUInt, 32),
        CURF_REQUIREMENTS_HAS_VALIDATION_STATUS};
    *output = result;
    *minimum_input_bytes = bytes;
  });
}

extern "C" curf_status curf_decode_packed_iq(const DLTensor* bytes,
                                             const curf_packed_iq_layout* layout,
                                             const DLTensor* i_levels,
                                             const DLTensor* q_levels,
                                             const DLTensor* output,
                                             const DLTensor* device_status,
                                             cudaStream_t stream,
                                             curf_error* error) {
  return guard_call("curf_decode_packed_iq", error, [&] {
    const auto needed = byte_count(layout);
    const auto source = runtime_layout(bytes, kDLUInt, 8);
    if (source.shape.size() != 1 || static_cast<std::uint64_t>(source.count) < needed)
      throw std::invalid_argument("Packed I/Q source buffer is truncated or not a byte vector");
    if (!output || (output->dtype.bits != 64 && output->dtype.bits != 128))
      throw std::invalid_argument("Packed I/Q requires complex float or double output");
    const int bits = output->dtype.bits;
    const auto destination = role(output, kDLComplex, bits, {layout->sample_count});
    const auto status = role(device_status, kDLUInt, 32, {});
    const auto in_phase = lookup(i_levels, bits / 2, layout->i);
    const auto quadrature = lookup(q_levels, bits / 2, layout->q);
    disjoint({&source, &in_phase, &quadrature}, {&destination, &status});
    check_stream_context(stream);
    cuda_check(cudaMemsetAsync(status.data, 0, sizeof(std::uint32_t), stream));
    if (!layout->sample_count) return;
    const auto grid = blocks(layout->sample_count);
    if (bits == 64)
      decode_kernel<float><<<grid, threads, 0, stream>>>(*layout,
                                                         runtime_index(source),
                                                         runtime_index(in_phase),
                                                         runtime_index(quadrature),
                                                         runtime_index(destination),
                                                         runtime_index(status));
    else
      decode_kernel<double><<<grid, threads, 0, stream>>>(*layout,
                                                          runtime_index(source),
                                                          runtime_index(in_phase),
                                                          runtime_index(quadrature),
                                                          runtime_index(destination),
                                                          runtime_index(status));
    cuda_check(cudaGetLastError());
  });
}

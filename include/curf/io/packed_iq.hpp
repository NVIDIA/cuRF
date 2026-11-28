// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_IO_PACKED_IQ_HPP_
#define CURF_IO_PACKED_IQ_HPP_

#include <type_traits>

#include "curf/detail/numeric_precision.hpp"
#include "curf/io/packed_iq.h"
#include "curf/requirements.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::io {
  using PackedIqComponent = curf_packed_iq_component;
  using PackedIqLayout = curf_packed_iq_layout;

  enum class BitOrder : std::uint32_t {
    lsb_first = CURF_PACKED_LSB_FIRST,
    msb_first = CURF_PACKED_MSB_FIRST
  };
  enum class ByteOrder : std::uint32_t {
    little = CURF_PACKED_LITTLE_ENDIAN,
    big = CURF_PACKED_BIG_ENDIAN
  };
  enum class PackedMapping : std::uint32_t {
    unsigned_integer = CURF_PACKED_UNSIGNED,
    twos_complement = CURF_PACKED_TWOS_COMPLEMENT,
    offset_binary = CURF_PACKED_OFFSET_BINARY,
    code_levels = CURF_PACKED_CODE_LEVELS
  };

  struct PackedIqComponentSpec {
    std::uint64_t start_bit, sample_stride_bits, row_stride_bits;
    std::uint32_t width_bits;
    BitOrder stream_bit_order, code_bit_order;
    ByteOrder byte_order;
    PackedMapping mapping;
    double scale = 1;
    double bias = 0;
  };

  constexpr PackedIqComponent make_packed_iq_component(const PackedIqComponentSpec& spec) {
    return {spec.start_bit,
            spec.sample_stride_bits,
            spec.row_stride_bits,
            spec.width_bits,
            static_cast<std::uint32_t>(spec.stream_bit_order),
            static_cast<std::uint32_t>(spec.code_bit_order),
            static_cast<std::uint32_t>(spec.byte_order),
            static_cast<std::uint32_t>(spec.mapping),
            spec.scale,
            spec.bias};
  }

  struct PackedIqRequirements {
    TensorRequirements samples;
    TensorRequirements status;
    std::uint64_t minimum_input_bytes;
  };

  template <typename T>
  PackedIqRequirements decode_packed_iq_requirements(const PackedIqLayout& layout) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    check_contract();
    curf_processing_requirements result{};
    std::uint64_t bytes = 0;
    curf_error error = CURF_ERROR_INIT;
    constexpr auto precision =
        std::is_same_v<T, float> ? CURF_PRECISION_FLOAT32 : CURF_PRECISION_FLOAT64;
    const auto status =
        curf_decode_packed_iq_requirements(&layout, precision, &result, &bytes, &error);
    curf::detail::checked(status, error);
    return {{result.output.dtype,
             {layout.sample_count},
             result.output.minimum_alignment,
             result.output.storage_bytes},
            {result.validation_status.dtype,
             {},
             result.validation_status.minimum_alignment,
             result.validation_status.storage_bytes},
            bytes};
  }

  template <typename T>
  void decode_packed_iq(const TensorInput& bytes,
                        const PackedIqLayout& layout,
                        const TensorOutput& samples,
                        const TensorOutput& device_status,
                        const TensorInput& i_levels = {},
                        const TensorInput& q_levels = {},
                        cudaStream_t stream = cudaStreamPerThread) {
    const auto& output = samples.tensor();
    curf::detail::check_complex_type<T>(output);
    curf_error error = CURF_ERROR_INIT;
    const auto status = curf_decode_packed_iq(&bytes.tensor(),
                                              &layout,
                                              i_levels.get(),
                                              q_levels.get(),
                                              &output,
                                              &device_status.tensor(),
                                              stream,
                                              &error);
    curf::detail::checked(status, error);
  }
}  // namespace curf::io
#endif

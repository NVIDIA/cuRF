// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "common/processing/cuda_tensor.hpp"
#include "common/processing/scalar_controls.hpp"
#include "io/cphd/reader.hpp"

namespace curf::detail::cphd {
  namespace {

    /// @brief Interpret serialized big-endian bits without alignment assumptions or lossy casts.
    template <typename UInt>
    UInt big_endian(const std::byte* bytes) {
      UInt value = 0;
      for (std::size_t i = 0; i < sizeof(UInt); ++i)
        value = (value << 8) | std::to_integer<unsigned int>(bytes[i]);
      return value;
    }

    /// @brief Validate a raw input/output interval before host access; capacity is not allocation
    /// proof.
    MetadataRegion raw_region(const void* pointer, std::uint64_t bytes, std::uint64_t capacity) {
      if (bytes > static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) ||
          bytes > capacity || (bytes && !pointer))
        throw std::invalid_argument("CPHD byte span is null or too small");
      return make_metadata_region(reinterpret_cast<std::uintptr_t>(pointer), bytes);
    }

    struct NativeFormat {
      int code;
      std::uint64_t components;
    };

    /// @brief Admit exact native 64-bit scalar/homogeneous formats, preserving unknown schemas as
    /// raw.
    NativeFormat native_format(const curf_cphd_pvp_field& field) {
      auto format = text(field.format.data, field.format.size);
      int code = -1;
      std::uint64_t components = 0;
      std::set<std::string_view> names;
      auto add = [&](std::string_view word) {
        const int next = word == "F8"   ? kDLFloat
                         : word == "I8" ? kDLInt
                         : word == "U8" ? kDLUInt
                                        : -1;
        if (next < 0 || (code >= 0 && next != code))
          unsupported("PVP numeric decoding requires homogeneous F8, I8 or U8 words");
        code = next;
        ++components;
      };
      if (format.find('=') == format.npos) {
        add(format);
      } else {
        while (!format.empty()) {
          const auto equals = format.find('='), end = format.find(';');
          if (equals == 0 || equals == format.npos || end == format.npos || equals >= end ||
              !names.insert(format.substr(0, equals)).second)
            unsupported("Unsupported PVP compound format grammar");
          add(format.substr(equals + 1, end - equals - 1));
          format.remove_prefix(end + 1);
        }
        if (components < 2) unsupported("PVP compound format requires at least two components");
      }
      if (components > std::numeric_limits<std::uint64_t>::max() / 8 ||
          field.size_bytes != components * 8)
        throw std::invalid_argument("PVP format and declared size disagree");
      return {code, components};
    }

    /// @brief Check the decoded signal role without reading file data or initializing CUDA.
    TensorView signal_output(const DLTensor* output, std::int64_t vectors, std::int64_t samples) {
      if (!output || output->dtype.code != kDLComplex ||
          (output->dtype.bits != 64 && output->dtype.bits != 128) || vectors < 0 || samples < 1)
        throw std::invalid_argument("CPHD host output requires complex64/128 and valid extents");
      auto view = tensor_view(output, 2, kDLComplex, output->dtype.bits, true);
      if (view.n0 != vectors || view.n1 != samples)
        throw std::invalid_argument("CPHD decoded output shape differs from the request");
      return view;
    }

    /// @brief Preserve source sample-precision scale rounding and multiplication, with checked
    /// overflow.
    template <typename T>
    void signal_values(const std::byte* bytes,
                       const TensorView& output,
                       const TensorView& scales,
                       curf_cphd_sample_format format) {
      for (std::int64_t row = 0; row < output.n0; ++row) {
        const T factor = scales.data ? convert_control<T>(
                                           static_cast<const double*>(scales.data)[row * scales.s0],
                                           [](double) { return true; })
                                     : T{1};
        for (std::int64_t column = 0; column < output.n1; ++column) {
          const auto* source = bytes + (row * output.n1 + column) * format;
          const auto component = [&](const std::byte* value) -> T {
            if (format == CURF_CPHD_CF8)
              return static_cast<T>(std::bit_cast<float>(big_endian<std::uint32_t>(value)));
            if (format == CURF_CPHD_CI4)
              return static_cast<T>(std::bit_cast<std::int16_t>(big_endian<std::uint16_t>(value)));
            return static_cast<T>(std::bit_cast<std::int8_t>(big_endian<std::uint8_t>(value)));
          };
          const T real = component(source), imag = component(source + format / 2);
          const T scaled_real = scales.data ? real * factor : real;
          const T scaled_imag = scales.data ? imag * factor : imag;
          if (scales.data && ((std::isfinite(real) && !std::isfinite(scaled_real)) ||
                              (std::isfinite(imag) && !std::isfinite(scaled_imag))))
            throw std::invalid_argument("CPHD scaling exceeds finite output precision");
          static_cast<std::complex<T>*>(
              output.data)[row * output.s0 + column * output.s1] = {scaled_real, scaled_imag};
        }
      }
    }

    /// @brief Create a compact CPU destination for one already-sized native field read.
    DLTensor scale_tensor(std::vector<double>& values, std::int64_t* count) {
      DLTensor tensor{};
      tensor.data = values.data();
      tensor.device = {kDLCPU, 0};
      tensor.ndim = 1;
      tensor.dtype = {kDLFloat, 64, 1};
      tensor.shape = count;
      return tensor;
    }
  }  // namespace

  void decode_field(const void* records,
                    std::uint64_t capacity,
                    const curf_cphd_pvp_field& field,
                    std::uint64_t stride,
                    const DLTensor* output,
                    std::int64_t vectors) {
    if (vectors < 0 || !stride || stride % 8 || field.offset_bytes % 8 ||
        field.size_bytes > stride || field.offset_bytes > stride - field.size_bytes)
      throw std::invalid_argument("PVP field placement or vector extent is invalid");
    const auto format = native_format(field);
    const auto field_offset = field.offset_bytes;
    const int rank = format.components == 1 ? 1 : 2;
    const auto view = tensor_view(output, rank, format.code, 64, true);
    if (view.n0 != vectors ||
        (rank == 2 && view.n1 != static_cast<std::int64_t>(format.components)))
      throw std::invalid_argument("Native PVP output shape differs from its field");
    const auto bytes = checked_span_multiply(vectors, stride);
    require_disjoint_metadata(view.region, raw_region(records, bytes, capacity));
    const auto* raw = static_cast<const std::byte*>(records);
    for (std::int64_t row = 0; row < vectors; ++row) {
      for (std::uint64_t column = 0; column < format.components; ++column) {
        const auto bits = big_endian<std::uint64_t>(raw + row * stride + field_offset + column * 8);
        const auto index =
            row * view.s0 + (rank == 2 ? static_cast<std::int64_t>(column) * view.s1 : 0);
        if (format.code == kDLFloat)
          static_cast<double*>(view.data)[index] = std::bit_cast<double>(bits);
        else if (format.code == kDLInt)
          static_cast<std::int64_t*>(view.data)[index] = std::bit_cast<std::int64_t>(bits);
        else
          static_cast<std::uint64_t*>(view.data)[index] = bits;
      }
    }
  }

  void encode_field(const DLTensor* input,
                    const curf_cphd_pvp_field& field,
                    void* records,
                    std::uint64_t capacity,
                    std::uint64_t stride,
                    std::int64_t vectors) {
    if (vectors < 0 || !stride || stride % 8 || field.offset_bytes % 8 ||
        field.size_bytes > stride || field.offset_bytes > stride - field.size_bytes)
      throw std::invalid_argument("PVP field placement or vector extent is invalid");
    const auto format = native_format(field);
    const int rank = format.components == 1 ? 1 : 2;
    const auto view = tensor_view(input, rank, format.code, 64, true);
    if (view.n0 != vectors ||
        (rank == 2 && view.n1 != static_cast<std::int64_t>(format.components)))
      throw std::invalid_argument("Native PVP input shape differs from its field");
    const auto bytes = checked_span_multiply(vectors, stride);
    require_disjoint_metadata(view.region, raw_region(records, bytes, capacity));
    const auto field_offset = field.offset_bytes;
    auto* raw = static_cast<std::byte*>(records);
    for (std::int64_t row = 0; row < vectors; ++row)
      for (std::uint64_t column = 0; column < format.components; ++column) {
        const auto index =
            row * view.s0 + (rank == 2 ? static_cast<std::int64_t>(column) * view.s1 : 0);
        const auto bits =
            format.code == kDLFloat
                ? std::bit_cast<std::uint64_t>(static_cast<const double*>(view.data)[index])
            : format.code == kDLInt
                ? std::bit_cast<std::uint64_t>(static_cast<const std::int64_t*>(view.data)[index])
                : static_cast<const std::uint64_t*>(view.data)[index];
        auto* destination = raw + row * stride + field_offset + column * 8;
        for (int i = 0; i < 8; ++i) destination[i] = static_cast<std::byte>(bits >> ((7 - i) * 8));
      }
  }

  void decode_signal(const void* stored,
                     std::uint64_t capacity,
                     const DLTensor* amp,
                     const DLTensor* output,
                     curf_cphd_sample_format format,
                     std::int64_t vectors,
                     std::int64_t samples,
                     curf_cphd_amplitude_scaling scaling) {
    if (format != CURF_CPHD_CF8 && format != CURF_CPHD_CI4 && format != CURF_CPHD_CI2)
      unsupported("Unsupported CPHD signal encoding");
    const auto view = signal_output(output, vectors, samples);
    const auto bytes = checked_span_multiply(checked_span_multiply(vectors, samples), format);
    const auto input_region = raw_region(stored, bytes, capacity);
    require_disjoint_metadata(input_region, view.region);
    TensorView scales;
    if ((scaling != CURF_CPHD_SCALING_NONE && scaling != CURF_CPHD_SCALING_AMP_SF) ||
        (scaling == CURF_CPHD_SCALING_AMP_SF) != (amp != nullptr))
      throw std::invalid_argument("CPHD scaling mode and AmpSF presence disagree");
    if (amp) {
      scales = tensor_view(amp, 1, kDLFloat, 64, true);
      if (scales.n0 != vectors)
        throw std::invalid_argument("AmpSF vector count differs from decoded signal");
      require_disjoint_metadata(scales.region, view.region);
      require_disjoint_metadata(scales.region, input_region);
      for (std::int64_t i = 0; i < vectors; ++i)
        if (!std::isfinite(static_cast<const double*>(scales.data)[i * scales.s0]))
          throw std::invalid_argument("AmpSF factors must be finite");
    }
    if (output->dtype.bits == 64)
      signal_values<float>(static_cast<const std::byte*>(stored), view, scales, format);
    else
      signal_values<double>(static_cast<const std::byte*>(stored), view, scales, format);
  }

  void read_field(const Reader& file,
                  const DLTensor* output,
                  std::int64_t channel,
                  std::int64_t first,
                  std::int64_t count,
                  std::string_view name) {
    const auto& field = file.field(name);
    const auto size = file.size(channel, count, true);
    auto records = std::make_unique_for_overwrite<std::byte[]>(size);
    file.read(records.get(), size, channel, first, count, true);
    decode_field(records.get(), size, field, file.schema().record_bytes, output, count);
  }

  void read_signal(const Reader& file,
                   const DLTensor* output,
                   std::int64_t channel,
                   std::int64_t first,
                   std::int64_t count) {
    const auto info = file.channel(channel);
    signal_output(output, count, info.samples);
    const auto bytes = file.size(channel, count, false);
    auto stored = std::make_unique_for_overwrite<std::byte[]>(bytes);
    // Validate/read the exact range even for zero-count operations.
    file.read(stored.get(), bytes, channel, first, count, false);
    std::vector<double> scales;
    DLTensor amp{};
    if (file.metadata().has_amp_sf) {
      scales.resize(static_cast<std::size_t>(count));
      amp = scale_tensor(scales, &count);
      read_field(file, &amp, channel, first, count, "AmpSF");
    }
    decode_signal(stored.get(),
                  bytes,
                  file.metadata().has_amp_sf ? &amp : nullptr,
                  output,
                  file.metadata().sample_format,
                  count,
                  info.samples,
                  file.metadata().has_amp_sf ? CURF_CPHD_SCALING_AMP_SF : CURF_CPHD_SCALING_NONE);
  }
}  // namespace curf::detail::cphd

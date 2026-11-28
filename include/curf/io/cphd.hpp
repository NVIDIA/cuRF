// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked header-only CPHD ownership, metadata snapshots and host decoding.
 */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_HPP_
#define CURF_INCLUDE_CURF_IO_CPHD_HPP_
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>  // NOLINT(build/c++17): native paths are part of the C++20 facade.
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "curf/abi.hpp"
#include "curf/error.hpp"
#include "curf/io/cphd.h"
#include "curf/io/cphd_metadata.hpp"
#include "curf/tensor_argument.hpp"

namespace curf::io::cphd {
  namespace detail {
    /** @brief Refuse either mismatched DSO before reading layout-dependent records. */
    inline void check_io_contract() {
      check_contract();
      const auto* digest = curf_io_contract_digest();
      if (!digest || std::strcmp(digest, CURF_CONTRACT_DIGEST) != 0)
        throw std::runtime_error("cuRF I/O contract fingerprint mismatch");
    }

    using curf::detail::checked;

    /** @brief Copy a borrowed file string into a lifetime-independent snapshot. */
    inline std::string snapshot_string(curf_cphd_string value) {
      return {value.data, static_cast<std::size_t>(value.size)};
    }

    /** @brief Retain explicit C++ sample/native precision checks before generic C dtype dispatch.
     */
    template <typename T, bool Complex>
    void precision(const DLTensor& tensor) {
      static_assert(Complex ? (std::is_same_v<T, float> || std::is_same_v<T, double>)
                            : (std::is_same_v<T, double> || std::is_same_v<T, std::int64_t> ||
                               std::is_same_v<T, std::uint64_t>));
      constexpr int code = Complex                           ? kDLComplex
                           : std::is_same_v<T, double>       ? kDLFloat
                           : std::is_same_v<T, std::int64_t> ? kDLInt
                                                             : kDLUInt;
      if (tensor.dtype.code != code || tensor.dtype.bits != sizeof(T) * (Complex ? 16 : 8) ||
          tensor.dtype.lanes != 1) {
        curf::detail::argument_error("cphd precision",
                                     "Explicit precision differs from the output dtype");
      }
    }
  }  // namespace detail

  /**
   * @brief Move-only owner of one synchronous CPHD file and immutable metadata snapshots.
   *
   * Construction reads metadata only. Const positional reads may run concurrently; close, moves
   * and destruction must not race any use. Metadata references expire on close/move/destruction;
   * explicitly copied values remain independent. No pulse cursor or playback is owned. Device
   * convenience calls retain staging; close drains its queued uses. The bound CUDA context must
   * outlive those resources.
   */
  class File {
   public:
    /** @brief Open a native POSIX path; reject unsupported profiles and malformed file layouts. */
    explicit File(const std::filesystem::path& path) {
      detail::check_io_contract();
      const auto& bytes = path.native();
      curf_cphd_file* raw = nullptr;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_open(bytes.data(), bytes.size(), &raw, &error), error);
      handle_.reset(raw);
      curf_cphd_metadata metadata{};
      detail::checked(curf_cphd_get_metadata(raw, &metadata, &error), error);
      metadata_ = {detail::snapshot_string(metadata.version),
                   detail::snapshot_string(metadata.xml),
                   static_cast<SampleFormat>(metadata.sample_format),
                   static_cast<SampleDomain>(metadata.sample_domain),
                   metadata.fourier_sign,
                   metadata.has_amp_sf != 0,
                   metadata.channel_count};
      for (std::uint64_t i = 0; i < metadata.channel_count; ++i) {
        curf_cphd_channel_info channel{};
        detail::checked(curf_cphd_get_channel(raw, &channel, static_cast<std::int64_t>(i), &error),
                        error);
        channels_.push_back({detail::snapshot_string(channel.identifier),
                             channel.vectors,
                             channel.samples,
                             channel.signal_byte_offset,
                             channel.pvp_byte_offset});
      }
      curf_cphd_pvp_schema schema{};
      detail::checked(curf_cphd_get_pvp_schema(raw, &schema, &error), error);
      schema_.record_bytes = schema.record_bytes;
      for (std::uint64_t i = 0; i < schema.field_count; ++i) {
        const auto& field = schema.fields[i];
        schema_.fields.push_back({detail::snapshot_string(field.name),
                                  detail::snapshot_string(field.format),
                                  field.offset_bytes,
                                  field.size_bytes});
      }
    }

    /** @brief Release the file without throwing; use close() to observe a native close failure. */
    ~File() = default;
    File(File&&) noexcept = default;
    File& operator=(File&&) noexcept = default;
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    /** @brief Borrow the value snapshot; copy it explicitly before retiring this owner. */
    const Metadata& metadata() const {
      native_handle();
      return metadata_;
    }

    /** @brief Borrow one channel's snapshot; index must be in the declared channel range. */
    const ChannelInfo& channel(std::int64_t index) const {
      native_handle();
      if (index < 0 || static_cast<std::uint64_t>(index) >= channels_.size())
        curf::detail::argument_error("cphd channel", "CPHD channel index is out of range");
      return channels_[static_cast<std::size_t>(index)];
    }

    /** @brief Borrow the schema; an explicit value copy is usable after this file closes. */
    const PvpSchema& pvp_schema() const {
      native_handle();
      return schema_;
    }

    /** @brief Query compact stored signal bytes for count whole vectors without reading payload. */
    std::size_t stored_signal_bytes(std::int64_t channel, std::int64_t count) const {
      std::uint64_t signal = 0, pvp = 0;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_read_sizes(native_handle(), &signal, &pvp, channel, count, &error),
                      error);
      return static_cast<std::size_t>(signal);
    }

    /** @brief Query compact PVP bytes for count records; this schema is shared across channels. */
    std::size_t pvp_record_bytes(std::int64_t count) const {
      native_handle();
      if (count < 0 || static_cast<std::uint64_t>(count) >
                           static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max()) /
                               schema_.record_bytes)
        curf::detail::argument_error("cphd record size", "PVP byte count is negative or overflows");
      return static_cast<std::size_t>(count) * schema_.record_bytes;
    }

    /** @brief Read the exact selected vector range into caller-owned compact host byte storage. */
    void read_stored_signal(std::span<std::byte> output,
                            std::int64_t channel,
                            std::int64_t first,
                            std::int64_t count) const {
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_read_stored_signal(native_handle(),
                                                   output.data(),
                                                   output.size(),
                                                   channel,
                                                   first,
                                                   count,
                                                   &error),
                      error);
    }

    /** @brief Read native records once for subsequent decoding of several fields. */
    void read_pvp_records(std::span<std::byte> output,
                          std::int64_t channel,
                          std::int64_t first,
                          std::int64_t count) const {
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_read_pvp_records(native_handle(),
                                                 output.data(),
                                                 output.size(),
                                                 channel,
                                                 first,
                                                 count,
                                                 &error),
                      error);
    }

    /** @brief Consume the handle even on native close failure; a repeated close is a no-op. */
    void close() {
      detail::check_io_contract();
      auto* raw = handle_.release();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_close(&raw, &error), error);
    }

    /** @brief Borrow the C resource for this owner's lifetime, without transferring ownership. */
    curf_cphd_file* native_handle() const {
      detail::check_io_contract();
      if (!handle_) curf::detail::argument_error("cphd file", "CPHD file is closed or moved from");
      return handle_.get();
    }

   private:
    struct Release {
      void operator()(curf_cphd_file* file) const noexcept { curf_cphd_close(&file, nullptr); }
    };

    std::unique_ptr<curf_cphd_file, Release> handle_;
    Metadata metadata_{};
    std::vector<ChannelInfo> channels_;
    PvpSchema schema_{};
  };

  /** @brief Decode caller-owned saved native records using a copied schema, synchronously on host.
   */
  template <typename TField>
  void decode_pvp_field(std::span<const std::byte> records,
                        const PvpSchema& schema,
                        const TensorOutput& output,
                        std::string_view name,
                        std::int64_t vectors) {
    detail::check_io_contract();
    const auto& output_tensor = output.tensor();
    detail::precision<TField, false>(output_tensor);
    for (const auto& field : schema.fields) {
      if (field.name != name) continue;
      const curf_cphd_pvp_field native{{field.name.data(), field.name.size()},
                                       {field.format.data(), field.format.size()},
                                       field.offset_bytes,
                                       field.size_bytes};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_decode_pvp_field(records.data(),
                                                 records.size(),
                                                 &native,
                                                 schema.record_bytes,
                                                 &output_tensor,
                                                 vectors,
                                                 &error),
                      error);
      return;
    }
    curf::detail::argument_error("cphd field", "Requested CPHD PVP field is absent");
  }

  /** @brief Read a native field in its exact declared double/int64/uint64 precision. */
  template <typename TField>
  void read_pvp_field(File& file,
                      const TensorOutput& output,
                      std::int64_t channel,
                      std::int64_t first,
                      std::int64_t count,
                      std::string_view field) {
    detail::check_io_contract();
    const auto& output_tensor = output.tensor();
    detail::precision<TField, false>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_read_pvp_field(file.native_handle(),
                                             &output_tensor,
                                             channel,
                                             first,
                                             count,
                                             field.data(),
                                             field.size(),
                                             &error),
                    error);
  }

  /**
   * @brief Caller-owned output views for native position/frequency/SIGNAL metadata.
   * @details Null members omit fields; no resource or payload ownership. Position/frequency outputs
   * use native double precision, SIGNAL uses int64. Producer metadata is adapted after
   * compatibility checking.
   */
  struct SarMetadataOutputs {
    TensorOutput transmit_position_m;
    TensorOutput receive_position_m;
    TensorOutput reference_position_m;
    TensorOutput frequency_origin_hz;
    TensorOutput frequency_step_hz;
    TensorOutput signal;

    /** @brief Resolve associated writable descriptors after I/O compatibility validation. */
    curf_cphd_sar_metadata_outputs native() const {
      detail::check_io_contract();
      return {transmit_position_m.get(),
              receive_position_m.get(),
              reference_position_m.get(),
              frequency_origin_hz.get(),
              frequency_step_hz.get(),
              signal.get()};
    }
  };

  /**
   * @brief Read standard native SAR fields from one common channel/vector range on the host.
   * @details Uses bounded shared staging and validates standard formats and disjoint output views.
   * Missing requested fields throw NOT_SUPPORTED; malformed standard fields throw IO. No implicit
   * midpoint, axis reduction, validity filtering, sign conversion or CUDA submission takes place.
   * Outputs are invalid after any failure; close must not race this synchronous call.
   */
  inline void read_sar_metadata(File& file,
                                const SarMetadataOutputs& outputs,
                                std::int64_t channel,
                                std::int64_t first,
                                std::int64_t count) {
    detail::check_io_contract();
    const auto native_outputs = outputs.native();
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_read_sar_metadata(file.native_handle(),
                                                &native_outputs,
                                                channel,
                                                first,
                                                count,
                                                &error),
                    error);
  }

  /// @brief Optional native timing, valid-frequency and ECF velocity tensor outputs.
  struct SpotlightOutputs {
    TensorOutput tx_time_s, rx_time_s, fx_min_hz, fx_max_hz;
    TensorOutput tx_velocity_mps, rx_velocity_mps;
  };

  /// @brief Read fixed-SRP monostatic FX spotlight metadata and selected PVPs together.
  /// @details Returned strings borrow storage until file close.
  inline curf_cphd_spotlight_metadata read_spotlight(File& file,
                                                     const SarMetadataOutputs& sar,
                                                     const SpotlightOutputs& support,
                                                     std::int64_t channel,
                                                     std::int64_t first,
                                                     std::int64_t count) {
    const curf_cphd_spotlight_outputs outputs{sar.native(),
                                              support.tx_time_s.get(),
                                              support.rx_time_s.get(),
                                              support.fx_min_hz.get(),
                                              support.fx_max_hz.get(),
                                              support.tx_velocity_mps.get(),
                                              support.rx_velocity_mps.get()};
    curf_cphd_spotlight_metadata result{};
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_read_spotlight(file.native_handle(),
                                             &outputs,
                                             &result,
                                             channel,
                                             first,
                                             count,
                                             &error),
                    error);
    return result;
  }

  /** @brief Decode stored signal with explicit scale metadata; output precision remains checked in
   * C++. */
  template <typename T>
  void decode_signal_host(std::span<const std::byte> stored,
                          const TensorInput& scales,
                          const TensorOutput& output,
                          SampleFormat format,
                          std::int64_t vectors,
                          std::int64_t samples,
                          AmplitudeScaling scaling) {
    detail::check_io_contract();
    const auto* scales_tensor = scales.get();
    const auto& output_tensor = output.tensor();
    detail::precision<T, true>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_decode_signal_host(stored.data(),
                                                 stored.size(),
                                                 scales_tensor,
                                                 &output_tensor,
                                                 static_cast<curf_cphd_sample_format>(format),
                                                 vectors,
                                                 samples,
                                                 static_cast<curf_cphd_amplitude_scaling>(scaling),
                                                 &error),
                    error);
  }

  /** @brief Read a selected range with its declared AmpSF into caller CPU/pinned complex storage.
   */
  template <typename T>
  void read_signal_host(File& file,
                        const TensorOutput& output,
                        std::int64_t channel,
                        std::int64_t first,
                        std::int64_t count) {
    detail::check_io_contract();
    const auto& output_tensor = output.tensor();
    detail::precision<T, true>(output_tensor);
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_read_signal_host(file.native_handle(),
                                               &output_tensor,
                                               channel,
                                               first,
                                               count,
                                               &error),
                    error);
  }

  /** @brief Copy every ordered metadata entry; the result survives file close. */
  inline ProductMetadata read_product_metadata(const File& file) {
    detail::check_io_contract();
    const curf_cphd_metadata_entry* entries = nullptr;
    std::uint64_t count = 0;
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_get_product_metadata(file.native_handle(), &entries, &count, &error),
                    error);
    ProductMetadata result;
    result.entries.reserve(count);
    for (std::uint64_t i = 0; i < count; ++i)
      result.entries.push_back({entries[i].parent,
                                entries[i].kind,
                                detail::snapshot_string(entries[i].name),
                                detail::snapshot_string(entries[i].value)});
    return result;
  }

  /** @brief Query the count of native support arrays without loading payloads. */
  inline std::uint64_t support_array_count(const File& file) {
    detail::check_io_contract();
    std::uint64_t count = 0;
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_support_array_count(file.native_handle(), &count, &error), error);
    return count;
  }

  /** @brief Copy one native support-array descriptor, independent of file lifetime. */
  inline SupportArrayInfo support_array_info(const File& file, std::uint64_t index) {
    detail::check_io_contract();
    curf_cphd_support_info output{};
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_get_support_array(file.native_handle(), &output, index, &error),
                    error);
    return {detail::snapshot_string(output.identifier),
            output.rows,
            output.columns,
            output.bytes_per_element,
            output.byte_offset};
  }

  /** @brief Read encoded support rows into caller host bytes, without interpreting ElementFormat.
   */
  inline void read_support_array(const File& file,
                                 std::span<std::byte> output,
                                 std::uint64_t index,
                                 std::uint64_t first,
                                 std::uint64_t count) {
    detail::check_io_contract();
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_read_support_array(file.native_handle(),
                                                 output.data(),
                                                 output.size(),
                                                 index,
                                                 first,
                                                 count,
                                                 &error),
                    error);
  }

  /** @brief Query conservative device-read staging without CUDA initialization or output buffers.
   */
  template <typename T>
  ReadRequirements signal_read_requirements(const File& file,
                                            std::int64_t channel,
                                            std::int64_t count) {
    static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>);
    detail::check_io_contract();
    ReadRequirements output{};
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_signal_read_requirements(file.native_handle(),
                                                       &output,
                                                       channel,
                                                       count,
                                                       sizeof(T) * 8,
                                                       &error),
                    error);
    return output;
  }

  /** @brief Encode one native field, preserving every byte outside that field. */
  template <typename TField>
  void encode_pvp_field(const TensorInput& values,
                        const PvpSchema& schema,
                        std::span<std::byte> records,
                        std::string_view field_name,
                        std::int64_t vectors) {
    detail::check_io_contract();
    const auto& input = values.tensor();
    detail::precision<TField, false>(input);
    for (const auto& field : schema.fields) {
      if (field.name != field_name) continue;
      const curf_cphd_pvp_field native{{field.name.data(), field.name.size()},
                                       {field.format.data(), field.format.size()},
                                       field.offset_bytes,
                                       field.size_bytes};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_encode_pvp_field(&input,
                                                 &native,
                                                 records.data(),
                                                 records.size(),
                                                 schema.record_bytes,
                                                 vectors,
                                                 &error),
                      error);
      return;
    }
    curf::detail::argument_error("cphd field", "Requested CPHD PVP field is absent");
  }

}  // namespace curf::io::cphd
#endif  // CURF_INCLUDE_CURF_IO_CPHD_HPP_

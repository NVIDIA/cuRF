// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked, header-only CPHD writer ownership and bounded host operations.
 */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_WRITER_HPP_
#define CURF_INCLUDE_CURF_IO_CPHD_WRITER_HPP_
#include <cstddef>
#include <cstdint>
#include <filesystem>  // NOLINT(build/c++17): standalone C++20 facade.
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "curf/io/cphd.hpp"
#include "curf/io/cphd_writer.h"

namespace curf::io::cphd {
  /** @brief Explicit final-publication policy. No existing destination is replaced by default. */
  enum class CreateMode : std::uint32_t {
    exclusive = CURF_CPHD_CREATE_EXCLUSIVE,
    replace = CURF_CPHD_CREATE_REPLACE
  };

  /** @brief Explicit lossy-conversion permissions; exact mode never silently quantizes or clips. */
  enum class WriteConversion : std::uint32_t {
    exact = CURF_CPHD_CONVERSION_EXACT,
    float_narrowing = CURF_CPHD_ALLOW_FLOAT_NARROWING,
    integer_rounding = CURF_CPHD_ALLOW_INTEGER_ROUNDING,
    narrowing_and_rounding = CURF_CPHD_ALLOW_FLOAT_NARROWING | CURF_CPHD_ALLOW_INTEGER_ROUNDING
  };

  /** @brief Current coverage and terminal state; counts do not imply crash durability. */
  using WriterStatus = curf_cphd_writer_status;

  /**
   * @brief Move-only unpublished CPHD product with caller-supplied scientific metadata.
   * Dimensions are fixed at construction; layout is derived privately. Serialize all calls on one
   * writer. Bounded writes own request-local staging only. finalize() publishes a complete product;
   * destruction aborts incomplete work and never overwrites a destination. Use close() to report
   * cleanup errors. The caller retains all input payloads through each synchronous write call.
   */
  class Writer {
   public:
    /** @brief Deep-copy metadata and create an unpublished sibling file; no scientific defaults. */
    Writer(const std::filesystem::path& path,
           const ProductMetadata& metadata,
           CreateMode mode = CreateMode::exclusive) {
      detail::check_io_contract();
      std::vector<curf_cphd_metadata_entry> entries;
      entries.reserve(metadata.entries.size());
      for (const auto& entry : metadata.entries)
        entries.push_back({entry.parent,
                           entry.kind,
                           {entry.name.data(), entry.name.size()},
                           {entry.value.data(), entry.value.size()}});
      const auto& filename = path.native();
      curf_cphd_writer* owner = nullptr;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_writer_create(filename.data(),
                                              filename.size(),
                                              entries.data(),
                                              entries.size(),
                                              &owner,
                                              static_cast<curf_cphd_create_mode>(mode),
                                              &error),
                      error);
      handle_.reset(owner);
    }

    /** @brief Abort unpublished work without throwing; explicit close reports cleanup failures. */
    ~Writer() = default;
    /** @brief Transfer the resource without finalizing either product. */
    Writer(Writer&&) noexcept = default;
    /** @brief Abort prior incomplete ownership and take the incoming product. */
    Writer& operator=(Writer&&) noexcept = default;
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    /** @brief Borrow the checked opaque owner; moved-from/closed objects cannot be used. */
    curf_cphd_writer* native_handle() const {
      detail::check_io_contract();
      if (!handle_) curf::detail::argument_error("cphd writer", "Writer is closed or moved from");
      return handle_.get();
    }

    /** @brief Abort incomplete work, consume ownership and report native cleanup failures. */
    void close() {
      detail::check_io_contract();
      auto* owner = handle_.release();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_writer_close(&owner, &error), error);
    }

    /** @brief Verify coverage and publish atomically; incomplete coverage remains repairable. */
    void finalize() {
      detail::check_io_contract();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_writer_finalize(native_handle(), &error), error);
    }

    /** @brief Read missing unit counts and current interval-ledger allocation. */
    WriterStatus status() const {
      detail::check_io_contract();
      WriterStatus result{};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_writer_get_status(native_handle(), &result, &error), error);
      return result;
    }

    /** @brief Copy recalculated metadata/XML; snapshot remains valid after writer close. */
    Metadata metadata() const {
      detail::check_io_contract();
      curf_cphd_metadata result{};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_writer_get_metadata(native_handle(), &result, &error), error);
      return {detail::snapshot_string(result.version),
              detail::snapshot_string(result.xml),
              static_cast<SampleFormat>(result.sample_format),
              static_cast<SampleDomain>(result.sample_domain),
              result.fourier_sign,
              result.has_amp_sf != 0,
              result.channel_count};
    }

    /** @brief Write an exact stored-byte vector interval without scaling or conversion. */
    void write_stored_signal(std::span<const std::byte> bytes,
                             std::int64_t channel,
                             std::int64_t first,
                             std::int64_t count) {
      detail::check_io_contract();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_write_stored_signal(native_handle(),
                                                    bytes.data(),
                                                    bytes.size(),
                                                    channel,
                                                    first,
                                                    count,
                                                    &error),
                      error);
    }

    /** @brief Write native PVP records before any scaled numerical samples that depend on them. */
    void write_pvp_records(std::span<const std::byte> bytes,
                           std::int64_t channel,
                           std::int64_t first,
                           std::int64_t count) {
      detail::check_io_contract();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_write_pvp_records(native_handle(),
                                                  bytes.data(),
                                                  bytes.size(),
                                                  channel,
                                                  first,
                                                  count,
                                                  &error),
                      error);
    }

    /** @brief Write complete encoded support rows; the caller owns ElementFormat interpretation. */
    void write_support_array(std::span<const std::byte> bytes,
                             std::uint64_t index,
                             std::uint64_t first,
                             std::uint64_t count) {
      detail::check_io_contract();
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_cphd_write_support_array(native_handle(),
                                                    bytes.data(),
                                                    bytes.size(),
                                                    index,
                                                    first,
                                                    count,
                                                    &error),
                      error);
    }

   private:
    struct Deleter {
      void operator()(curf_cphd_writer* owner) const noexcept {
        static_cast<void>(curf_cphd_writer_close(&owner, nullptr));
      }
    };

    std::unique_ptr<curf_cphd_writer, Deleter> handle_;
  };

  /** @brief Encode and write caller host/pinned samples with optional matching native factors. */
  template <typename T>
  void write_signal_host(Writer& writer,
                         const TensorInput& samples,
                         const TensorInput& scales,
                         std::int64_t channel,
                         std::int64_t first,
                         std::int64_t count,
                         WriteConversion conversion = WriteConversion::exact) {
    detail::check_io_contract();
    const auto& input = samples.tensor();
    detail::precision<T, true>(input);
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_cphd_write_signal_host(writer.native_handle(),
                                                &input,
                                                scales.get(),
                                                channel,
                                                first,
                                                count,
                                                static_cast<curf_cphd_conversion>(conversion),
                                                &error),
                    error);
  }

  /** @brief Encode/write with authoritative file factors, without supplying a duplicate tensor. */
  template <typename T>
  void write_signal_host(Writer& writer,
                         const TensorInput& samples,
                         std::int64_t channel,
                         std::int64_t first,
                         std::int64_t count,
                         WriteConversion conversion = WriteConversion::exact) {
    write_signal_host<T>(writer, samples, nullptr, channel, first, count, conversion);
  }
}  // namespace curf::io::cphd
#endif  // CURF_INCLUDE_CURF_IO_CPHD_WRITER_HPP_

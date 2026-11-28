// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++20 SICD metadata ownership and structured authoring.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_METADATA_HPP_
#define CURF_INCLUDE_CURF_IO_SICD_METADATA_HPP_

#include <array>
#include <cstring>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "curf/abi.hpp"
#include "curf/error.hpp"
#include "curf/io/sicd_metadata.h"

namespace curf::io::sicd {
  using Entry = curf_sicd_entry;
  using Window = curf_sicd_window;
  using Grid = curf_sicd_grid;
  using Info = curf_sicd_info;
  using Corner = curf_sicd_corner;

  namespace detail {
    using curf::detail::checked;

    inline void check_sicd_contract() {
      check_contract();
      const auto* digest = curf_sicd_contract_digest();
      if (!digest || std::strcmp(digest, CURF_CONTRACT_DIGEST) != 0)
        throw std::runtime_error("cuRF SICD contract fingerprint mismatch");
    }
  }  // namespace detail

  class Metadata;

  /// Immutable borrow through the lifetime of the reader or metadata owner.
  class MetadataView {
   public:
    const curf_sicd_metadata* native_handle() const noexcept { return handle_; }

    Info info() const {
      Info result{};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_metadata_get_info(handle_, &result, &error), error);
      return result;
    }

    std::span<const Entry> entries() const {
      const Entry* result = nullptr;
      std::uint64_t count = 0;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_metadata_get_entries(handle_, &result, &count, &error), error);
      return {result, count};
    }

    std::pair<std::uint64_t, std::uint64_t> copy_requirements() const {
      std::pair<std::uint64_t, std::uint64_t> result{};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_metadata_copy(handle_,
                                              nullptr,
                                              0,
                                              nullptr,
                                              0,
                                              &result.first,
                                              &result.second,
                                              &error),
                      error);
      return result;
    }

    void copy(std::span<Entry> entries, std::span<char> strings) const {
      curf_error error = CURF_ERROR_INIT;
      std::uint64_t count = 0;
      std::uint64_t bytes = 0;
      detail::checked(curf_sicd_metadata_copy(handle_,
                                              entries.data(),
                                              entries.size(),
                                              strings.data(),
                                              strings.size(),
                                              &count,
                                              &bytes,
                                              &error),
                      error);
    }

    Metadata crop(Window window, const std::array<Corner, 4>& corners) const;

    curf_image_grid to_image_grid() const {
      curf_image_grid grid{};
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_metadata_to_image_grid(handle_, &grid, &error), error);
      return grid;
    }

   private:
    friend class File;
    friend class Metadata;
    explicit MetadataView(const curf_sicd_metadata* handle) noexcept : handle_(handle) {}
    const curf_sicd_metadata* handle_;
  };

  class Metadata {
    struct Delete {
      void operator()(curf_sicd_metadata* handle) const { curf_sicd_metadata_destroy(&handle); }
    };

   public:
    explicit Metadata(std::span<const Entry> entries) {
      detail::check_sicd_contract();
      curf_sicd_metadata* handle = nullptr;
      curf_error error = CURF_ERROR_INIT;
      detail::checked(curf_sicd_metadata_create(entries.data(), entries.size(), &handle, &error),
                      error);
      handle_.reset(handle);
    }

    /// @brief Take ownership of metadata returned by a checked C creation function.
    static Metadata adopt(curf_sicd_metadata* handle) { return Metadata(handle); }

    MetadataView view() const noexcept { return MetadataView(handle_.get()); }

   private:
    friend class MetadataView;
    explicit Metadata(curf_sicd_metadata* handle) : handle_(handle) {}
    std::unique_ptr<curf_sicd_metadata, Delete> handle_;
  };

  inline Metadata MetadataView::crop(Window window, const std::array<Corner, 4>& corners) const {
    curf_sicd_metadata* out = nullptr;
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_sicd_metadata_crop(handle_, window, corners.data(), &out, &error), error);
    return Metadata(out);
  }

  struct MetadataEntry {
    std::uint64_t parent;
    curf_sicd_metadata_kind kind;
    std::string name, value;
  };

  class ProductMetadata {
   public:
    std::uint64_t add_element(std::uint64_t parent, std::string name, std::string value = {}) {
      entries.push_back({parent, CURF_SICD_ELEMENT, std::move(name), {}});
      const std::uint64_t element = entries.size() - 1;
      if (!value.empty()) add_text(element, std::move(value));
      return element;
    }

    void add_attribute(std::uint64_t parent, std::string name, std::string value) {
      entries.push_back({parent, CURF_SICD_ATTRIBUTE, std::move(name), std::move(value)});
    }

    void add_text(std::uint64_t parent, std::string value) {
      entries.push_back({parent, CURF_SICD_TEXT, {}, std::move(value)});
    }

    void add_file_field(std::string name, std::string value) {
      entries.push_back({CURF_SICD_ROOT, CURF_SICD_FILE_FIELD, std::move(name), std::move(value)});
    }

    void add_image_field(std::string name, std::string value) {
      entries.push_back({CURF_SICD_ROOT, CURF_SICD_IMAGE_FIELD, std::move(name), std::move(value)});
    }

    void add_des_field(std::string name, std::string value) {
      entries.push_back({CURF_SICD_ROOT, CURF_SICD_DES_FIELD, std::move(name), std::move(value)});
    }

    Metadata build() const {
      std::vector<Entry> borrowed;
      borrowed.reserve(entries.size());
      for (const auto& entry : entries)
        borrowed.push_back({entry.parent,
                            entry.kind,
                            {entry.name.data(), entry.name.size()},
                            {entry.value.data(), entry.value.size()}});
      return Metadata(borrowed);
    }

    std::vector<MetadataEntry> entries;
  };

  inline std::pair<Grid, std::array<Corner, 4>> grid_from_image_grid(const curf_image_grid& grid,
                                                                     std::int64_t scp_row,
                                                                     std::int64_t scp_column) {
    detail::check_sicd_contract();
    std::pair<Grid, std::array<Corner, 4>> result{};
    curf_error error = CURF_ERROR_INIT;
    detail::checked(curf_sicd_grid_from_image_grid(&grid,
                                                   &result.first,
                                                   result.second.data(),
                                                   scp_row,
                                                   scp_column,
                                                   &error),
                    error);
    return result;
  }
}  // namespace curf::io::sicd

#endif  // CURF_INCLUDE_CURF_IO_SICD_METADATA_HPP_

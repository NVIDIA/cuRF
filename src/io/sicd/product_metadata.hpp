// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_PRODUCT_METADATA_HPP_
#define CURF_SRC_IO_SICD_PRODUCT_METADATA_HPP_

#include <array>
#include <string>
#include <vector>

#include "curf/io/sicd_metadata.h"
#include "io/sicd/metadata.hpp"

namespace curf::io::sicd::detail {
  struct Entry {
    std::uint64_t parent;
    curf_sicd_metadata_kind kind;
    std::string name;
    std::string value;
  };

  struct Metadata {
    std::string xml;
    NitfFields fields;
    MetadataInfo info;
    std::vector<Entry> entries;
    std::vector<curf_sicd_entry> views;
  };

  Metadata import_metadata(Product product);
  Metadata create_metadata(const curf_sicd_entry* entries, std::uint64_t count);
  Metadata crop_metadata(const Metadata& metadata,
                         curf_sicd_window window,
                         const std::array<curf_sicd_corner, 4>& corners);
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_PRODUCT_METADATA_HPP_

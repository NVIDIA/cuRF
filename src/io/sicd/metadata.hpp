// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_METADATA_HPP_
#define CURF_SRC_IO_SICD_METADATA_HPP_

#include <array>
#include <cstdint>

#include "io/sicd/nitf.hpp"

namespace curf::io::sicd::detail {
  enum class Profile : std::uint32_t {
    monostatic_1_3 = 1,
    monostatic_1_4 = 2,
    bistatic_1_4 = 3,
  };

  enum class GridType : std::uint32_t {
    rgazim = 1,
    rgzero = 2,
    xrgycr = 3,
    xctyat = 4,
    plane = 5,
  };

  enum class ImagePlane : std::uint32_t {
    other = 1,
    ground = 2,
    slant = 3,
  };

  struct GridAxis {
    std::array<double, 3> unit_ecef;
    double spacing_m;
  };

  struct MetadataInfo {
    Profile profile;
    GridType grid_type;
    ImagePlane image_plane;
    std::uint64_t first_row, first_column, rows, columns;
    std::uint64_t full_rows, full_columns, scp_row, scp_column;
    std::array<double, 3> scp_ecef_m;
    GridAxis row, column;
  };

  /// @brief Inspect the numeric geometry and check profile discriminants against the NITF header.
  MetadataInfo inspect_metadata(const NitfProduct& product);

  struct Product {
    NitfProduct container;
    MetadataInfo info;
  };

  /// @brief Read the container and typed metadata without reading any pixels.
  Product read_product(int fd);
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_METADATA_HPP_

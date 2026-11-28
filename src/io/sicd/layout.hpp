// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_LAYOUT_HPP_
#define CURF_SRC_IO_SICD_LAYOUT_HPP_

#include <cstdint>
#include <stdexcept>

namespace curf::io::sicd::detail {
  inline constexpr std::uint64_t pixel_bytes = 8;
  inline constexpr std::uint64_t max_segment_bytes = 9'999'999'998;
  inline constexpr std::uint64_t max_dimension = 99'999'999;
  inline constexpr std::uint64_t max_explicit_block_size = 8'192;

  struct ImageLayout {
    std::uint64_t rows;
    std::uint64_t columns;

    ImageLayout(std::uint64_t row_count, std::uint64_t column_count)
        : rows(row_count), columns(column_count) {
      if (rows == 0 || columns == 0 || rows > max_dimension || columns > max_dimension ||
          rows > max_segment_bytes / pixel_bytes / columns) {
        throw std::invalid_argument("SICD image does not fit one NITF segment");
      }
    }

    std::uint64_t pixels() const noexcept { return rows * columns; }
    std::uint64_t bytes() const noexcept { return pixels() * pixel_bytes; }

    std::uint64_t block_width() const noexcept {
      return columns <= max_explicit_block_size ? columns : 0;
    }

    std::uint64_t block_height() const noexcept {
      return rows <= max_explicit_block_size ? rows : 0;
    }
  };

  struct Window {
    std::uint64_t row;
    std::uint64_t column;
    std::uint64_t rows;
    std::uint64_t columns;

    void validate(const ImageLayout& layout) const {
      if (row > layout.rows || column > layout.columns || rows > layout.rows - row ||
          columns > layout.columns - column) {
        throw std::invalid_argument("SICD image window exceeds the stored extent");
      }
    }
  };
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_LAYOUT_HPP_

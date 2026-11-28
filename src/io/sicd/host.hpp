// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_HOST_HPP_
#define CURF_SRC_IO_SICD_HOST_HPP_

#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>
#include <span>

#include "io/sicd/layout.hpp"

namespace curf::io::sicd::detail {
  struct TensorView {
    Window window;
    std::byte* data;
    std::uint64_t row_stride;
    std::uint64_t column_stride;
    std::uint64_t sample_bytes;

    std::byte* pixel(std::uint64_t y, std::uint64_t x) const noexcept {
      return data + (y * row_stride + x * column_stride) * sample_bytes;
    }
  };

  TensorView tensor_view(const DLTensor& tensor,
                         ImageLayout layout,
                         std::int64_t row,
                         std::int64_t column,
                         bool device = false);

  void read_bytes(int fd, std::span<std::byte> bytes, std::uint64_t offset);
  void write_bytes(int fd, std::span<const std::byte> bytes, std::uint64_t offset);

  void read_host(int fd, ImageLayout layout, std::uint64_t offset, TensorView output);
  void validate_write(TensorView input, bool narrow);
  void write_host(int fd, ImageLayout layout, std::uint64_t offset, TensorView input, bool narrow);
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_HOST_HPP_

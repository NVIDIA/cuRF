// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_IO_SICD_NITF_HPP_
#define CURF_SRC_IO_SICD_NITF_HPP_

#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>

#include "io/sicd/layout.hpp"

namespace curf::io::sicd::detail {
  using HeaderFields = std::map<std::string, std::string, std::less<>>;

  struct NitfFields {
    HeaderFields file;
    HeaderFields image;
    HeaderFields des;
  };

  struct UnsupportedNitf : std::runtime_error {
    using std::runtime_error::runtime_error;
  };

  struct NitfProduct {
    ImageLayout layout;
    std::uint64_t image_offset;
    std::string xml;
    NitfFields fields;
  };

  struct NitfHeaders {
    std::string file;
    std::string image;
    std::string des;

    std::uint64_t image_offset() const noexcept { return file.size() + image.size(); }
  };

  /// @brief Read and validate headers and bounded XML with positional reads. The fd is borrowed.
  NitfProduct read_nitf(int fd);

  /// @brief Build headers from supplied identification, security, and XML-derived fields.
  NitfHeaders make_nitf_headers(ImageLayout layout,
                                const NitfFields& fields,
                                std::uint64_t xml_size);
}  // namespace curf::io::sicd::detail

#endif  // CURF_SRC_IO_SICD_NITF_HPP_

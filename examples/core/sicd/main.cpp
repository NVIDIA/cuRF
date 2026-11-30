// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <charconv>
#include <complex>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <vector>

#include "curf/io/sicd_writer.hpp"

namespace {
  template <typename T>
  T number(std::string_view text) {
    T value{};
    const auto result = std::from_chars(text.data(), text.data() + text.size(), value);
    if (result.ec != std::errc{} || result.ptr != text.data() + text.size())
      throw std::invalid_argument("Invalid window coordinate or geographic corner");
    return value;
  }
}  // namespace

int main(int argc, char** argv) {
  namespace sicd = curf::io::sicd;
  try {
    if (argc != 2 && argc != 15) {
      std::cerr << "Usage: curf_sicd_example INPUT [OUTPUT ROW COL ROWS COLS "
                   "FRFC_LAT FRFC_LON FRLC_LAT FRLC_LON LRLC_LAT LRLC_LON LRFC_LAT LRFC_LON]\n";
      return 2;
    }
    sicd::File input(argv[1]);
    const auto info = input.metadata().info();
    std::cout << "Profile " << info.profile << ", " << info.rows << " rows, " << info.columns
              << " columns, full-image offset (" << info.first_row << ", " << info.first_column
              << ")\n";
    if (argc == 2) return 0;
    const sicd::Window window{number<std::int64_t>(argv[3]),
                              number<std::int64_t>(argv[4]),
                              number<std::int64_t>(argv[5]),
                              number<std::int64_t>(argv[6])};
    std::array<sicd::Corner, 4> corners{};
    for (std::size_t i = 0; i < corners.size(); ++i)
      corners[i] = {number<double>(argv[7 + 2 * i]), number<double>(argv[8 + 2 * i])};
    const auto cropped = input.metadata().crop(window, corners);
    sicd::Writer output(argv[2], cropped.view());
    constexpr std::int64_t pixels_per_chunk = 512 * 1024;
    std::vector<std::complex<float>> buffer(std::min(window.columns, pixels_per_chunk));
    for (std::int64_t y = 0; y < window.rows; ++y) {
      for (std::int64_t x = 0; x < window.columns;) {
        const auto count = std::min(window.columns - x, pixels_per_chunk);
        std::int64_t shape[]{1, count};
        const DLTensor
            tensor{buffer.data(), {kDLCPU, 0}, 2, {kDLComplex, 64, 1}, shape, nullptr, 0};
        input.read<float>(tensor, window.row + y, window.column + x);
        output.write<float>(tensor, y, x);
        x += count;
      }
    }
    output.finalize();
    output.close();
    input.close();
  } catch (const std::exception& exception) {
    std::cerr << exception.what() << '\n';
    return 1;
  }
}

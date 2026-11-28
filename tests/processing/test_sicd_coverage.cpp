// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "io/sicd/coverage.hpp"

int main() {
  using curf::io::sicd::detail::Coverage;
  using curf::io::sicd::detail::ImageLayout;
  constexpr std::uint64_t largest_extent = 99'999'999;
  const ImageLayout tall(largest_extent, 1);
  const ImageLayout wide(1, largest_extent);
  if (tall.bytes() != 799'999'992 || wide.bytes() != tall.bytes() || tall.block_height() != 0 ||
      wide.block_width() != 0)
    return 4;
  try {
    const ImageLayout too_wide(1, largest_extent + 1);
    return 5;
  } catch (const std::invalid_argument&) {
  }

  Coverage coverage(ImageLayout(600'000, 2));
  try {
    coverage.prepare({0, 0, 600'000, 1});
    return 1;
  } catch (const std::invalid_argument&) {
  }
  if (coverage.pending() != 1'200'000 || coverage.bytes() != 0) return 2;
  coverage.prepare({0, 0, 600'000, 2});
  coverage.commit();
  return (coverage.pending() == 0 && coverage.intervals() == 1) ? 0 : 3;
}

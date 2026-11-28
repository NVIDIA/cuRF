// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <curf/coordinates/math.hpp>

namespace curf::scene::detail::backprojection {
  using DVec = Vec3;
  // Pixels per side of an anchor block; a block of threads covers one.
  inline constexpr int kBlockSide = 16;
  inline constexpr int kBlockPixels = kBlockSide * kBlockSide;

}  // namespace curf::scene::detail::backprojection

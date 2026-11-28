// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Constants shared by the ocean-surface modules.
 */
#pragma once

namespace curf::ocean_surface {
  // The largest N of a cascade tile: the plan's maximum tile size.
  inline constexpr int kMaxTileSize = 4096;

  // JONSWAP peak widths below and at the peak, and above it (spectrum/spectrum.cpp and the
  // device quadrature of spectrum/spectral_moments.cu).
  inline constexpr double kJonswapSigmaBelowPeak = 0.07;
  inline constexpr double kJonswapSigmaAbovePeak = 0.09;

  // exp(-z) is 0 in double for z above about 745: the Pierson-Moskowitz shape is 0 where
  // 1.25 x^-4 reaches it.
  inline constexpr double kExpUnderflowArgument = 745.0;
}  // namespace curf::ocean_surface

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_FFT_HPP_
#define CURF_SIGNAL_FFT_HPP_
#include <cstdint>

#include "curf/signal/fft.h"
namespace curf::signal {
  /// @brief BACKWARD leaves forward DFT unscaled and scales inverse DFT by 1/N.
  enum class FftNormalization : std::uint32_t { backward = 1, ortho = 2, forward = 3 };
  enum class SpectrumOrdering : std::uint32_t { uncentered = 1, centered = 2 };
}  // namespace curf::signal
#endif

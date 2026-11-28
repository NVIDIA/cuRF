// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <curf/coordinates/math.hpp>
#include <curf/core/host_device.hpp>

namespace curf::scene::detail {
  // Time between two oscillator origins, split as whole seconds, nanoseconds
  // and residual cycles so a large GPS epoch never enters one double.
  struct PhaseClock {
    std::int64_t seconds = 0;
    std::int32_t nanos = 0;
    double cycles = 0;
  };

  // Fractional cycles accumulated over `clock` at `frequency_hz`. Whole hertz
  // times whole seconds is an integer number of cycles, so only the
  // fractional part of the frequency multiplies the seconds.
  CURF_HOST_DEVICE inline double reference_cycles(PhaseClock clock, double frequency_hz) {
    return reduced_product(frequency_hz - floor(frequency_hz), static_cast<double>(clock.seconds)) +
           reduced_product(frequency_hz, static_cast<double>(clock.nanos) * 1e-9) + clock.cycles;
  }
}  // namespace curf::scene::detail

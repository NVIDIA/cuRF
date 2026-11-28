// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <curf/core/status.hpp>
namespace curf::receiver_hw {
  // How the quantization step is set from the input description.
  enum class AdcRange : std::uint8_t { noise_lsb, headroom_db, full_scale };

  // Resolve the step (LSB) in FP64 from the per-quadrature input noise
  // deviation s_q = sqrt(noise_power / 2):
  //   noise_lsb:   step = s_q / value
  //   headroom_db: step = s_q 10^(value / 20) / 2^(bits - 1)
  //   full_scale:  step = value / 2^(bits - 1)
  // Automatic ranging (the first two) needs noise_power > 0. Fails when the
  // step or the full scale 2^(bits - 1) step is not a normal, finite f32.
  // `bits` (2 to 24) and a positive `value` are the constructor's to check.
  Status adc_step(int bits,
                  AdcRange range,
                  double value,
                  double noise_power,
                  double& step) noexcept;

}  // namespace curf::receiver_hw

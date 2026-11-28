// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include "src/adc_math.hpp"

#include <cmath>
#include <limits>
namespace curf::receiver_hw {
  Status adc_step(int bits,
                  AdcRange range,
                  double value,
                  double noise_power,
                  double& step) noexcept {
    const double half_range = std::ldexp(1.0, bits - 1);
    double result = 0;
    if (range == AdcRange::full_scale) {
      result = value / half_range;
    } else {
      if (!(noise_power > 0))
        return invalid("adc: automatic ranging needs receiver noise; set full_scale_sqrt_w");
      const double deviation = std::sqrt(noise_power / 2);
      result = range == AdcRange::noise_lsb ? deviation / value
                                            : deviation * std::pow(10.0, value / 20) / half_range;
    }
    // The step and the full scale stay normal, finite f32 values with room for
    // the output rounding.
    if (!std::isfinite(result) || result < static_cast<double>(std::numeric_limits<float>::min()) ||
        result * half_range > static_cast<double>(std::numeric_limits<float>::max()) / 16)
      return invalid("adc: the quantization step or full scale leaves the normal f32 range");
    step = result;
    return success();
  }

}  // namespace curf::receiver_hw

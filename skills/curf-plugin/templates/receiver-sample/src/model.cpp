// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief YOUR FILE: the effect's setup. Write this file whole.
 *
 * It must define plugin_model::make_constants() and describe_output(), as
 * model.hpp declares them. The version here belongs to the placeholder effect
 * in effect.hpp.
 */
#include "model.hpp"

#include <stdexcept>

namespace plugin_model {
  Constants make_constants(const Parameters& parameters) {
    if (parameters.clip_sqrt_w <= 0) throw std::invalid_argument("clip_sqrt_w must be positive");
    return {static_cast<float>(parameters.gain_i),
            static_cast<float>(parameters.gain_q),
            static_cast<float>(parameters.clip_sqrt_w)};
  }

  // Each rail holds half of the complex noise power and is scaled by its own
  // gain. Unequal gains unbalance I and Q. The formula holds while the noise
  // is well below the clip level.
  SignalStatistics describe_output(const Constants& constants, const SignalStatistics& in) {
    SignalStatistics out = in;
    const double gain_i = constants.gain_i, gain_q = constants.gain_q;
    out.noise_power = in.noise_power * (gain_i * gain_i + gain_q * gain_q) / 2;
    const bool balanced = constants.gain_i == constants.gain_q;
    out.proper_noise = in.proper_noise && (balanced || in.noise_power == 0);
    out.complex_linear = false;  // clipping is not linear
    return out;
  }
}  // namespace plugin_model

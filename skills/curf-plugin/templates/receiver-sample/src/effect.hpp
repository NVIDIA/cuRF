// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief YOUR FILE: the effect on one sample. Write this file whole.
 *
 * It must define plugin_model::Constants and plugin_model::apply_sample(), as
 * below. The version here is the placeholder the template ships with: a
 * separate gain on the I and Q rails, then a clip of each rail, ported from
 * original/effect.py. model.hpp includes this file, so it is compiled for
 * the GPU inside the plug-in and for the host inside the check tool. Keep the
 * include of effect_types.hpp: it defines Sample, SampleContext and
 * PLUGIN_MODEL_DEVICE.
 */
#pragma once

#include <cmath>

#include "effect_types.hpp"

namespace plugin_model {
  // What apply_sample() needs, worked out once from the parameters. Plain
  // numbers only (float, double, integers): it is copied to the GPU by value.
  struct Constants {
    float gain_i, gain_q, clip;
  };

  // Rules for apply_sample():
  // - The result depends only on `in`, `constants` and `at`: no memory of
  //   other samples, no global variables, no loops over other samples.
  // - Use the precision the original code uses. If it works in double and
  //   rounds, clips or compares with a threshold, convert in.re and in.im to
  //   double, compute in double and convert the result back to float;
  //   otherwise a sample near a rounding boundary lands on the other side.
  // - Use the C math functions (sqrt, fabs, fmin, fmax, floor, round, cos,
  //   sin, exp, tanh, atan2, or their float forms with an f suffix): they
  //   exist on the GPU and on the host. std::min, std::max, std::clamp and
  //   std::abs do not exist on the GPU; the build refuses them.
  // - No printing, no file access, no exceptions, no memory allocation.
  PLUGIN_MODEL_DEVICE inline Sample apply_sample(const Constants& constants,
                                                 Sample in,
                                                 const SampleContext& /*at*/) {
    const float i = fminf(fmaxf(constants.gain_i * in.re, -constants.clip), constants.clip);
    const float q = fminf(fmaxf(constants.gain_q * in.im, -constants.clip), constants.clip);
    return {i, q};
  }
}  // namespace plugin_model

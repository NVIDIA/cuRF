// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief What the effect's sources must define. DO NOT EDIT.
 *
 * The effect is src/effect.hpp (Constants and apply_sample) and src/model.cpp
 * (make_constants and describe_output), with its parameters in
 * src/parameters.def. Those three files are yours; this one, the cuRF
 * side (effect.cu) and the check tool (tests/model_dump.cpp) are not.
 */
#pragma once

#include "effect.hpp"
#include "effect_types.hpp"

namespace plugin_model {
  /** Work out the Constants once from the parameters. May throw std::exception. */
  Constants make_constants(const Parameters& parameters);

  /**
   * The statistics of the signal after the effect, given those before it.
   * Return `in` unchanged if the effect alters none of them.
   */
  SignalStatistics describe_output(const Constants& constants, const SignalStatistics& in);
}  // namespace plugin_model

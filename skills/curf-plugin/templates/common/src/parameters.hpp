// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Parameters struct, generated from parameters.def. DO NOT EDIT.
 */
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace plugin_model {
#define PLUGIN_MODEL_TYPE_real double
#define PLUGIN_MODEL_TYPE_integer std::int64_t
#define PLUGIN_MODEL_TYPE_text std::string

  /** The values of the parameters listed in parameters.def, in SI units. */
  struct Parameters {
#define PARAM(kind, name, dimension, description, fallback, minimum, maximum) \
  PLUGIN_MODEL_TYPE_##kind name{};
#include "parameters.def"
#undef PARAM
  };
}  // namespace plugin_model

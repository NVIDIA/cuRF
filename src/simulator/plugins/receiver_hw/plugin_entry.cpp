// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Entry points of the receiver hardware plug-in curf.receiver_hw: it registers the
 * receiver effects curf.receiver_hw.stc, .filter and .adc. No CUDA work happens here.
 */
#include "curf_plugin_build.hpp"
#include "src/registration.hpp"

CURF_DEFINE_PLUGIN(curf::receiver_hw::register_effects)

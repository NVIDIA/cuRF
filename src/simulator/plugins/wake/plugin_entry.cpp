// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Entry points of the dynamically loaded vessel-wake plugin. The manifest describes
 * this binary's SDK, compiler and CUDA build; registration adds curf.wake.vessels, with no
 * CUDA work.
 */
#include <cuda_runtime_api.h>

#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"
#include "model/wake_model.hpp"

CURF_DEFINE_PLUGIN(curf::wake::register_wake_model)

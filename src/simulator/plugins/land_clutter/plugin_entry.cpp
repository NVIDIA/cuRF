// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Entry points of the dynamically loaded land-clutter plug-in.
 *
 * The manifest describes this binary's SDK, compiler and CUDA build. Registration adds
 * the curf.land_clutter.clutter scattering mechanism (stage/mechanism.hpp) as one transaction;
 * no CUDA work happens here.
 */
#include <cuda_runtime_api.h>

#include <curf/simulator/runtime/registry.hpp>

#include "curf_plugin_build.hpp"
#include "stage/mechanism.hpp"

CURF_DEFINE_PLUGIN(curf::land_clutter::register_clutter)

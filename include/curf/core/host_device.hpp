// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CURF_HOST_DEVICE marks a function that host code and CUDA device code both call,
 * such as the shared sea-surface physics in curf/core/sea_surface/.
 */
#pragma once

#if defined(__CUDACC__)
#define CURF_HOST_DEVICE __host__ __device__
#else
#define CURF_HOST_DEVICE
#endif

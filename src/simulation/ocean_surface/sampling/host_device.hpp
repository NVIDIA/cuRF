// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief CURF_OCEAN_HD marks inline math shared by the host and the GPU kernels.
 */
#pragma once

#ifndef CURF_OCEAN_HD
#if defined(__CUDACC__)
#define CURF_OCEAN_HD __host__ __device__
#else
#define CURF_OCEAN_HD
#endif
#endif

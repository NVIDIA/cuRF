// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Symbol visibility macro for the curf_dsp shared library.
 */
#pragma once

#if defined(_WIN32)
#if defined(CURF_DSP_BUILD)
#define CURF_DSP_EXPORT __declspec(dllexport)
#else
#define CURF_DSP_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_DSP_EXPORT __attribute__((visibility("default")))
#endif

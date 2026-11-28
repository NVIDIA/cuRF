// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Defines CURF_CONTRACTS_EXPORT for symbols of the shared contracts library.
 */
#pragma once

#if defined(_WIN32)
#if defined(CURF_CONTRACTS_BUILD)
#define CURF_CONTRACTS_EXPORT __declspec(dllexport)
#else
#define CURF_CONTRACTS_EXPORT __declspec(dllimport)
#endif
#else
#define CURF_CONTRACTS_EXPORT __attribute__((visibility("default")))
#endif

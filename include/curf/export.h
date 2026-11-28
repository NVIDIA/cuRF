// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Shared-library visibility annotations for the public C boundary.
 */

#ifndef CURF_INCLUDE_CURF_EXPORT_H_
#define CURF_INCLUDE_CURF_EXPORT_H_

#if defined(__GNUC__) || defined(__clang__)
#define CURF_API __attribute__((visibility("default")))
#else
#define CURF_API
#endif

#endif  // CURF_INCLUDE_CURF_EXPORT_H_

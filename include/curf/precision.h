// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Component precision selectors for tensor-free creation and sizing queries.
 */

#ifndef CURF_INCLUDE_CURF_PRECISION_H_
#define CURF_INCLUDE_CURF_PRECISION_H_

#include <stdint.h>

/**
 * @brief Select the real component precision when no tensor determines it.
 *
 * Tensor-free creation/requirements queries only. Ordinary operations dispatch from DLPack.
 * These are component widths: complex64 samples select FLOAT32, complex128 select FLOAT64.
 * All other values (including zero) are INVALID_ARGUMENT. SAR permits float/float,
 * float/double and double/double samples/geometry; resources retain their creation precision.
 */
typedef uint32_t curf_precision;

#define CURF_PRECISION_FLOAT32 UINT32_C(32)
#define CURF_PRECISION_FLOAT64 UINT32_C(64)

#endif  // CURF_INCLUDE_CURF_PRECISION_H_

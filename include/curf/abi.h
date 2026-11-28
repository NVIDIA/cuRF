// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C bootstrap for verifying the installed public contract before record access.
 */

#ifndef CURF_INCLUDE_CURF_ABI_H_
#define CURF_INCLUDE_CURF_ABI_H_

#include "curf/contract.h"
#include "curf/export.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Return the loaded library's exact public C contract fingerprint.
 *
 * Library-owned, NUL-terminated lowercase SHA-256 string. Never free or modify it.
 * Valid for the loaded library's lifetime. This call allocates nothing and accesses
 * no caller records, CUDA context, stream or thread-local diagnostic state.
 *
 * @return Library-owned text valid until the loaded library is retired.
 */
CURF_API const char* curf_contract_digest(void);

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_ABI_H_

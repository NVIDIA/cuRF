// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_REQUIREMENTS_PROBE_H_
#define CURF_TESTS_REQUIREMENTS_PROBE_H_

#include <stdint.h>

#include "curf/error.h"
#include "curf/requirements.h"

#ifdef __cplusplus
extern "C" {
#endif

// Test-only adapter: no public generic sizing query or numerical operation is installed.
curf_status curf_test_requirements(int32_t ndim,
                                   const int64_t* shape,
                                   uint64_t element_bytes,
                                   uint64_t alignment,
                                   curf_tensor_requirements* destination,
                                   int64_t* shape_storage,
                                   uint64_t shape_capacity,
                                   curf_error* error);
int curf_test_requirements_oracle(const char* path);

#ifdef __cplusplus
}
#endif

#endif  // CURF_TESTS_REQUIREMENTS_PROBE_H_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_ERROR_BOUNDARY_PROBE_H_
#define CURF_TESTS_ERROR_BOUNDARY_PROBE_H_

#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/error.h"
#include "curf/precision.h"

#ifdef __cplusplus
extern "C" {
#endif

// Test-only C-linkage fixtures; these are never installed or exported by libcurf.
int32_t curf_test_descriptor_dtype(DLDataType dtype);
DLDataType curf_test_inferred_dtype(int32_t index);
curf_status curf_test_error_case(int32_t scenario, curf_error* diagnostic);
curf_status curf_test_precisions(curf_precision sample,
                                 curf_precision geometry,
                                 curf_error* diagnostic);
curf_status curf_test_mapped_error(curf_status status,
                                   uint32_t domain,
                                   int64_t native_code,
                                   curf_error* diagnostic);

#ifdef __cplusplus
}
#endif

#endif  // CURF_TESTS_ERROR_BOUNDARY_PROBE_H_

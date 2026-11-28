// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_BACKPROJECTION_C_DRIVER_H_
#define CURF_TESTS_BACKPROJECTION_C_DRIVER_H_

#include "curf/signal/sar.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Exercise a separately compiled strict-C11 caller with the same backend selectors. */
curf_status backprojection_c_driver(const DLTensor* profiles,
                                    const DLTensor* positions,
                                    const DLTensor* references,
                                    const DLTensor* weights,
                                    const curf_image_grid* grid,
                                    const DLTensor* image,
                                    double spacing,
                                    double origin,
                                    double frequency,
                                    curf_backprojection_backend backend,
                                    cudaStream_t stream,
                                    curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_TESTS_BACKPROJECTION_C_DRIVER_H_

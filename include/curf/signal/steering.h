// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_STEERING_H_
#define CURF_SIGNAL_STEERING_H_

#include "curf/coordinates/array_geometry.h"
#include "curf/requirements.h"
#include "curf/signal/window.h"

typedef struct curf_steering_requirements {
  curf_tensor_requirements steering, validity;
} curf_steering_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** Generate unconjugated (Q,C) steering from real (Q,3) directions. A supplied
 * taper is real (C) with finite coefficients, in channel order. A generated
 * window uses qualified lattice order. At most one taper form is supplied.
 * Invalid directions write zero weights and validity zero. Geometry is copied
 * by value through 256 channels, including during capture. Larger arrays stage
 * geometry, may wait on the stream, and reject capture. */
CURF_API curf_status curf_steering_vectors(curf_array_view array,
                                           const DLTensor* directions,
                                           const DLTensor* taper,
                                           const DLTensor* steering,
                                           const DLTensor* validity,
                                           const curf_window_spec* window,
                                           cudaStream_t stream,
                                           curf_error* error);
/** Concatenate the steering (Q,C) and validity (Q) shapes in caller storage.
 * Queries read host metadata only. */
CURF_API curf_status curf_steering_vectors_requirements(curf_array_view array,
                                                        const DLTensor* directions,
                                                        const DLTensor* taper,
                                                        const curf_window_spec* window,
                                                        curf_steering_requirements* output,
                                                        int64_t* shapes,
                                                        uint64_t capacity,
                                                        curf_error* error);

#ifdef __cplusplus
}
#endif

#endif

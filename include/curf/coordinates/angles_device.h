// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_ANGLES_DEVICE_H_
#define CURF_COORDINATES_ANGLES_DEVICE_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include "curf/coordinates/array_geometry.h"

#ifdef __cplusplus
extern "C" {
#endif

/** Convert (...,2) angles to (...,3) canonical directions, or the reverse.
 * Input and output share a real precision. Invalid rows are zero with validity
 * zero. Validity is uint8 (...), a scalar for one vector. The direction-cosine inverse accepts the
 * forward hemisphere. Tensor layouts must be disjoint. The maximum input rank is eight. */
CURF_API curf_status curf_angles_to_directions(const DLTensor* angles,
                                               const DLTensor* directions,
                                               const DLTensor* validity,
                                               curf_angle_convention convention,
                                               cudaStream_t stream,
                                               curf_error* error);
CURF_API curf_status curf_directions_to_angles(const DLTensor* directions,
                                               const DLTensor* angles,
                                               const DLTensor* validity,
                                               curf_angle_convention convention,
                                               cudaStream_t stream,
                                               curf_error* error);

#ifdef __cplusplus
}
#endif
#endif

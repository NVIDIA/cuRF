// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/** @file
 * @brief Virtual array geometry and channel ordering.
 */
#ifndef CURF_COORDINATES_VIRTUAL_ARRAY_H_
#define CURF_COORDINATES_VIRTUAL_ARRAY_H_

#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"

typedef struct curf_array_position {
  double x, y, z;
} curf_array_position;

typedef uint32_t curf_assembly_policy;
#define CURF_ASSEMBLY_DEFAULT UINT32_C(0)
#define CURF_ASSEMBLY_KEEP_ALL UINT32_C(1)
#define CURF_ASSEMBLY_DEDUP UINT32_C(2)
#define CURF_ASSEMBLY_AVERAGE UINT32_C(3)

/** Borrow geometry arrays for the duration of the call. */
typedef struct curf_virtual_geometry {
  const curf_array_position* tx;
  uint64_t tx_count;
  const curf_array_position* rx;
  uint64_t rx_count;
  curf_assembly_policy policy;
} curf_virtual_geometry;

#ifdef __cplusplus
extern "C" {
#endif

/** Output is in TX-major/RX-minor order, after the selected reduction.
 * A null output with capacity zero queries the required number of positions.
 * Wavelength and position coordinates are in meters. */
CURF_API curf_status curf_virtual_array(curf_virtual_geometry array,
                                        double wavelength,
                                        curf_array_position* output,
                                        uint64_t capacity,
                                        uint64_t* channels,
                                        curf_error* error);

#ifdef __cplusplus
}
#endif
#endif

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SIGNAL_ANGLE_SELECTION_H_
#define CURF_SIGNAL_ANGLE_SELECTION_H_

#include <cuda_runtime_api.h>

#include "curf/coordinates/array_geometry.h"
#include "curf/requirements.h"

/** @brief Per-item selection outcomes shared with combined subspace estimation. */
#define CURF_ANGLE_SELECTION_SUCCESS UINT32_C(0)
#define CURF_ANGLE_SELECTION_INACTIVE_ROW UINT32_C(1)
#define CURF_ANGLE_SELECTION_INVALID_REQUESTED_COUNT UINT32_C(2)
#define CURF_ANGLE_SELECTION_NO_VALID_LOOKS UINT32_C(3)
#define CURF_ANGLE_SELECTION_INVALID_DATA UINT32_C(4)
#define CURF_ANGLE_SELECTION_NO_SOLUTION UINT32_C(5)
#define CURF_ANGLE_SELECTION_INCOMPLETE UINT32_C(6)

#define CURF_ANGLE_SELECTION_REQUIRE_COMPLETE UINT8_C(0)
#define CURF_ANGLE_SELECTION_TOP_RESULTS UINT8_C(1)
#define CURF_ANGLE_SELECTION_NATIVE UINT8_C(0)
#define CURF_ANGLE_SELECTION_BARTLETT_POWER UINT8_C(1)

/** @brief Compact sizing for a bounded angle result and its side outputs. */
typedef struct curf_angle_selection_requirements {
  curf_tensor_requirements angles, written_count, overflow, status, row_count_status;
  uint32_t flags;  ///< CURF_REQUIREMENTS_HAS_VALIDATION_STATUS indicates row_count_status.
} curf_angle_selection_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Select bounded angles from a caller-supplied spectrum.
 * Optional uint8 validity uses the scan extents, with or without the exact item prefix.
 * Counts denote the requested model, independent of output capacity.
 * The angles output is (P...,A,2), with NaN in unused slots. written_count
 * is int64, overflow is uint8, and status is uint32, all shaped (P...).
 */
CURF_API curf_status curf_select_list_angles(const DLTensor* spectrum,
                                             const DLTensor* directions,
                                             const DLTensor* direction_validity,
                                             const DLTensor* valid_rows,
                                             int32_t requested_count,
                                             const DLTensor* requested_counts,
                                             const DLTensor* angles,
                                             const DLTensor* written_count,
                                             const DLTensor* overflow,
                                             const DLTensor* status,
                                             const DLTensor* row_count_status,
                                             double minimum_separation_rad,
                                             uint8_t partial_results,
                                             curf_angle_convention convention,
                                             cudaStream_t stream,
                                             curf_error* error);

/** @brief Select bounded angles from a caller-supplied spectrum.
 * Optional uint8 validity uses the scan extents, with or without the exact item prefix.
 * Counts denote the requested model, independent of output capacity.
 * The angles output is (P...,A,2), with NaN in unused slots. written_count
 * is int64, overflow is uint8, and status is uint32, all shaped (P...).
 */
CURF_API curf_status curf_select_grid_angles(const DLTensor* spectrum,
                                             const double* azimuth,
                                             uint64_t azimuth_count,
                                             const double* elevation,
                                             uint64_t elevation_count,
                                             const DLTensor* direction_validity,
                                             const DLTensor* valid_rows,
                                             int32_t requested_count,
                                             const DLTensor* requested_counts,
                                             const DLTensor* angles,
                                             const DLTensor* written_count,
                                             const DLTensor* overflow,
                                             const DLTensor* status,
                                             const DLTensor* row_count_status,
                                             double minimum_separation_rad,
                                             uint8_t partial_results,
                                             curf_angle_convention convention,
                                             uint8_t refine,
                                             cudaStream_t stream,
                                             curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_select_list_angles_requirements(const DLTensor* spectrum,
                                                          const DLTensor* directions,
                                                          const DLTensor* direction_validity,
                                                          const DLTensor* valid_rows,
                                                          int32_t requested_count,
                                                          const DLTensor* requested_counts,
                                                          double minimum_separation_rad,
                                                          uint8_t partial_results,
                                                          curf_angle_convention convention,
                                                          int64_t angle_capacity,
                                                          curf_angle_selection_requirements* result,
                                                          int64_t* shapes,
                                                          uint64_t shape_capacity,
                                                          curf_error* error);

/** @brief Validate the host-side inputs and return compact output sizing. */
CURF_API curf_status curf_select_grid_angles_requirements(const DLTensor* spectrum,
                                                          const double* azimuth,
                                                          uint64_t azimuth_count,
                                                          const double* elevation,
                                                          uint64_t elevation_count,
                                                          const DLTensor* direction_validity,
                                                          const DLTensor* valid_rows,
                                                          int32_t requested_count,
                                                          const DLTensor* requested_counts,
                                                          double minimum_separation_rad,
                                                          uint8_t partial_results,
                                                          curf_angle_convention convention,
                                                          uint8_t refine,
                                                          int64_t angle_capacity,
                                                          curf_angle_selection_requirements* result,
                                                          int64_t* shapes,
                                                          uint64_t shape_capacity,
                                                          curf_error* error);

#ifdef __cplusplus
}
#endif

#endif  // CURF_SIGNAL_ANGLE_SELECTION_H_

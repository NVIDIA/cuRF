// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief GPU expansion of explicit regular and polar Cartesian point lattices.
 */
#ifndef CURF_INCLUDE_CURF_COORDINATES_LATTICE_H_
#define CURF_INCLUDE_CURF_COORDINATES_LATTICE_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/coordinates/grid.h"
#include "curf/coordinates/polar.h"
#include "curf/coordinates/surface.h"
#include "curf/error.h"
#include "curf/export.h"
#include "curf/precision.h"
#include "curf/requirements.h"

#ifdef __cplusplus
extern "C" {
#endif
/**
 * @brief Expand origin + row*row_step + column*column_step into real [H,W,3] GPU points.
 * @details Output is float32/64 with positive injective strides/offsets, matching grid extents.
 * Coordinates are evaluated in double and rounded into output precision. Caller retains payload
 * through completion; host grid metadata is copied during the call. No frame conversion occurs.
 * Captured payloads/context survive graph retirement; geometry controls are fixed in its nodes.
 * @param[in] grid Regular Cartesian frame, origin, steps and extents.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_generate_grid_points(const curf_image_grid* grid,
                                               const DLTensor* output,
                                               cudaStream_t stream,
                                               curf_error* error);

/**
 * @brief Expand constant-range/bearing polar geometry into real [H,W,3] GPU points.
 * @details Layout, evaluation precision and lifetime rules match generate_grid_points. The
 * formula uses the explicit polar apex/directions/range/bearing controls without inferring
 * trajectory, Nyquist sampling, phase order or terrain. Captured geometry controls stay fixed.
 * @param[in] grid Polar apex/directions and explicit range/bearing controls.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_generate_polar_points(const curf_polar_auxiliary_grid* grid,
                                                const DLTensor* output,
                                                cudaStream_t stream,
                                                curf_error* error);

/**
 * @brief Generate float64 ECEF [rows,columns,3] points on a curved WGS84 surface.
 * @details Positive injective strides/offsets work. numerical_status is mandatory uint32 rank
 * zero or [1], cleared each call. Bit 1 means a point failed the one-micrometre height residual
 * check; failed coordinates become zero and MUST NOT be used for formation. Inspect after stream
 * completion. No allocation or host synchronization. Captured surface values are fixed; output
 * and status storage/context survive graph retirement. Unknown surface changes require recapture.
 * @param[in] surface Validated constant-height local surface; copied into the launch.
 * @param[out] output Borrowed caller-owned float64 GPU point storage.
 * @param[out] numerical_status Disjoint caller-owned uint32 GPU status scalar.
 * @param[in] stream Borrowed CUDA stream.
 * @param[out] error Optional host-submission diagnostic.
 */
CURF_API curf_status curf_generate_wgs84_surface_points(const curf_wgs84_surface* surface,
                                                        const DLTensor* output,
                                                        const DLTensor* numerical_status,
                                                        cudaStream_t stream,
                                                        curf_error* error);

/**
 * @brief Query compact real [rows,columns,3] point storage for positive extents and 32/64 bits.
 * @details Metadata-only two-pass sizing; no CUDA/payload access. Failure preserves outputs.
 * @param[out] requirements Caller-owned sizing record; unchanged on validation failure.
 * @param[out] shape_storage Caller-owned shape output, measured in int64 elements.
 * @param[in] shape_capacity Capacity of shape_storage in int64 elements.
 * @param[in] rows Positive requested row count.
 * @param[in] columns Positive requested column count.
 * @param[in] geometry_precision Output geometry component width, 32 or 64 bits.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_sample_points_requirements(curf_tensor_requirements* requirements,
                                                     int64_t* shape_storage,
                                                     uint64_t shape_capacity,
                                                     int64_t rows,
                                                     int64_t columns,
                                                     curf_precision geometry_precision,
                                                     curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_COORDINATES_LATTICE_H_

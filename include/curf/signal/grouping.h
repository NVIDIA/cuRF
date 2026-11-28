// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_GROUPING_H_
#define CURF_SIGNAL_GROUPING_H_

#include "curf/signal/sparse.h"

#define CURF_DBSCAN_COMPONENT_ORDER UINT32_C(1)
#define CURF_DBSCAN_SIZE_DESCENDING UINT32_C(2)
#define CURF_DBSCAN_MAX_ROWS INT64_C(16384)
#define CURF_DBSCAN_EUCLIDEAN UINT32_C(1)
#define CURF_DBSCAN_MANHATTAN UINT32_C(2)
#define CURF_DBSCAN_NOISE INT64_C(-1)
#define CURF_DBSCAN_INACTIVE INT64_C(-2)
#define CURF_GROUP_INVALID_LABEL UINT32_C(0x1000)
#define CURF_GROUP_INVALID_COUNT UINT32_C(0x2000)
#define CURF_GROUP_EMPTY UINT32_C(0x4000)
#define CURF_GROUP_INVALID_WEIGHT UINT32_C(0x8000)
#define CURF_GROUP_FIRST UINT32_C(1)
#define CURF_GROUP_ARGMAX UINT32_C(2)
#define CURF_GROUP_CENTROID UINT32_C(3)
#define CURF_GROUP_NEAREST_MEMBER UINT32_C(4)
#define CURF_GROUP_NEAREST_CENTROID_MEMBER UINT32_C(5)

typedef struct curf_dbscan_requirements {
  curf_tensor_requirements labels, cluster_count, status, sizes, sizes_overflow;
} curf_dbscan_requirements;

typedef struct curf_group_requirements {
  curf_tensor_requirements representatives, centers, group_status, status;
} curf_group_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** Float/double points B+(N,F), int64 labels B+(N), and device counts/status B.
 * Radius is a positive scalar or one value per feature (zero ignores that feature).
 * The normalized Euclidean radius is inclusive and min_points includes self.
 * Core roots and ambiguous border assignments favor the smallest core row.
 * Optional sizes B+(H) and overflow B describe sizes without limiting labels.
 * Inactive/invalid rows use -2; active noise uses -1. Other usable rows remain
 * assigned when a point is invalid. Output storage must be disjoint.
 * Supports CUDA Graph capture with fixed tensor addresses and capacities.
 */
CURF_API curf_status curf_dbscan(const DLTensor* points,
                                 const DLTensor* valid_rows,
                                 const DLTensor* upstream_status,
                                 const double* radii,
                                 uint64_t radius_count,
                                 int64_t min_points,
                                 uint32_t ordering,
                                 const DLTensor* labels,
                                 const DLTensor* cluster_count,
                                 const DLTensor* status,
                                 const DLTensor* sizes,
                                 const DLTensor* sizes_overflow,
                                 cudaStream_t stream,
                                 curf_error* error);

/** Like curf_dbscan, with an explicit distance metric and optional uint8 core mask B+(N).
 * An all-zero radius vector makes all valid rows neighbors.
 */
CURF_API curf_status curf_dbscan_ex(const DLTensor* points,
                                    const DLTensor* valid_rows,
                                    const DLTensor* upstream_status,
                                    const double* radii,
                                    uint64_t radius_count,
                                    int64_t min_points,
                                    uint32_t ordering,
                                    const DLTensor* labels,
                                    const DLTensor* cluster_count,
                                    const DLTensor* status,
                                    const DLTensor* sizes,
                                    const DLTensor* sizes_overflow,
                                    uint32_t metric,
                                    const DLTensor* core_mask,
                                    cudaStream_t stream,
                                    curf_error* error);

/** Query DBSCAN scratch on the execution device. Set histogram to 1 when
 * requesting cluster sizes or size-descending order, and 0 otherwise.
 */
CURF_API curf_status curf_dbscan_workspace_size(int64_t collections,
                                                int64_t capacity,
                                                uint8_t histogram,
                                                uint64_t* bytes,
                                                cudaStream_t stream,
                                                curf_error* error);

/** Extended DBSCAN using a disjoint, 256-byte aligned CUDA byte vector.
 * Retain the workspace on the supplied stream through the last use.
 */
CURF_API curf_status curf_dbscan_with_workspace(const DLTensor* points,
                                                const DLTensor* valid_rows,
                                                const DLTensor* upstream_status,
                                                const double* radii,
                                                uint64_t radius_count,
                                                int64_t min_points,
                                                uint32_t ordering,
                                                const DLTensor* labels,
                                                const DLTensor* cluster_count,
                                                const DLTensor* status,
                                                const DLTensor* sizes,
                                                const DLTensor* sizes_overflow,
                                                uint32_t metric,
                                                const DLTensor* core_mask,
                                                const DLTensor* workspace,
                                                cudaStream_t stream,
                                                curf_error* error);

/** Shape storage concatenates B+(N), B, and B+(size_capacity). */
CURF_API curf_status curf_dbscan_requirements_query(const DLTensor* points,
                                                    int64_t size_capacity,
                                                    curf_dbscan_requirements* output,
                                                    int64_t* shapes,
                                                    uint64_t shape_capacity,
                                                    curf_error* error);

/** Labels B+(N) use -1 for noise, -2 for an excluded row, or a compact group ID. Use one group
 * count for all batches or device counts shaped B, with host_group_count zero in the latter case.
 * Capacity comes from the output group extent H. Points B+(N,F) support up to 64 features.
 * Scores/weights B+(N), supplied centers and center output B+(H,F), and
 * representative rows and optional group status B+(H).
 *
 * FIRST and ARGMAX require representatives; ARGMAX takes finite row scores.
 * CENTROID requires centers and accepts optional finite nonnegative weights.
 * NEAREST_MEMBER takes supplied centers and returns representatives.
 * NEAREST_CENTROID_MEMBER takes optional weights and returns representatives
 * with optional centers. Exact selection ties favor the lower input row.
 * Empty/invalid groups return NaN centers and -1 representatives.
 */
CURF_API curf_status curf_group_reduce(uint32_t operation,
                                       const DLTensor* labels,
                                       const DLTensor* valid_rows,
                                       int64_t host_group_count,
                                       const DLTensor* device_group_count,
                                       const DLTensor* upstream_status,
                                       const DLTensor* points,
                                       const DLTensor* scores_or_weights,
                                       const DLTensor* supplied_centers,
                                       const DLTensor* representatives,
                                       const DLTensor* centers,
                                       const DLTensor* group_status,
                                       const DLTensor* status,
                                       cudaStream_t stream,
                                       curf_error* error);

/** When points are supplied, size centers from their precision and feature extent.
 * Shape storage concatenates B+(H), optional B+(H,F), and B. */
CURF_API curf_status curf_group_requirements_query(const DLTensor* labels,
                                                   const DLTensor* points,
                                                   int64_t capacity,
                                                   curf_group_requirements* output,
                                                   int64_t* shapes,
                                                   uint64_t shape_capacity,
                                                   curf_error* error);

#ifdef __cplusplus
}
#endif
#endif

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_SPARSE_H_
#define CURF_SIGNAL_SPARSE_H_

#include <cuda_runtime_api.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/requirements.h"

#define CURF_DETECTION_SCAN_ORDER UINT32_C(1)
#define CURF_DETECTION_POWER_DESCENDING UINT32_C(2)
#define CURF_REQUIRE_COMPLETE UINT32_C(1)
#define CURF_ALLOW_PARTIAL UINT32_C(2)
#define CURF_SPARSE_INCOMPLETE UINT32_C(0x100)
#define CURF_SPARSE_INVALID_COUNT UINT32_C(0x200)
#define CURF_SPARSE_INVALID_INDEX UINT32_C(0x400)
#define CURF_SPARSE_INVALID_VALUE UINT32_C(0x800)

typedef struct curf_sparse_requirements {
  curf_tensor_requirements coordinates, written_count, overflow, status;
} curf_sparse_requirements;

typedef struct curf_expansion_requirements {
  curf_tensor_requirements parent_rows, child_slots, written_count, overflow, status;
} curf_expansion_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** Clipped local maxima. Axes are unique logical axes and radii are >=0.
 * Negative axes count back from the trailing axis (-1).
 * With candidates, only enabled cells participate. Ties favor the lower
 * row-major logical index. Nonfinite values are ineligible.
 */
CURF_API curf_status curf_local_maxima(const DLTensor* values,
                                       const DLTensor* candidates,
                                       const int32_t* axes,
                                       const int64_t* radii,
                                       uint32_t axis_count,
                                       const DLTensor* maxima,
                                       cudaStream_t stream,
                                       curf_error* error);

/** Shape-only query for the same-shaped uint8 maxima mask. */
CURF_API curf_status curf_local_maxima_requirements(const DLTensor* values,
                                                    const int32_t* axes,
                                                    const int64_t* radii,
                                                    uint32_t axis_count,
                                                    curf_tensor_requirements* output,
                                                    int64_t* shapes,
                                                    uint64_t shape_capacity,
                                                    curf_error* error);

/** The trailing grid_rank axes are one collection. Coordinates are
 * B+(capacity,grid_rank), with int64 counts, uint8 overflow and uint32 status
 * of shape B (scalar for no B). The valid prefix has length written_count.
 * Overflow is visible in both policies; require_complete additionally sets
 * INCOMPLETE. Power ordering requires finite values for eligible cells.
 */
CURF_API curf_status curf_compact_detections(const DLTensor* mask,
                                             const DLTensor* values,
                                             uint32_t grid_rank,
                                             const DLTensor* coordinates,
                                             const DLTensor* written_count,
                                             const DLTensor* overflow,
                                             const DLTensor* status,
                                             uint32_t ordering,
                                             uint32_t partial_results,
                                             cudaStream_t stream,
                                             curf_error* error);

/** Query scan-order compaction scratch for the total number of cells across collections.
 * Query and execute on the same CUDA device. The size includes CUB temporary storage.
 */
CURF_API curf_status curf_compact_detections_scan_workspace_size(int64_t cells,
                                                                 uint64_t* bytes,
                                                                 cudaStream_t stream,
                                                                 curf_error* error);

/** Scan-order compaction using a disjoint, 256-byte aligned CUDA byte vector.
 * Retain the workspace on the supplied stream through the last use.
 */
CURF_API curf_status curf_compact_detections_scan_with_workspace(const DLTensor* mask,
                                                                 uint32_t grid_rank,
                                                                 const DLTensor* coordinates,
                                                                 const DLTensor* written_count,
                                                                 const DLTensor* overflow,
                                                                 const DLTensor* status,
                                                                 uint32_t partial_results,
                                                                 const DLTensor* workspace,
                                                                 cudaStream_t stream,
                                                                 curf_error* error);

/** Outputs concatenated shapes for coordinates and B. */
CURF_API curf_status curf_compact_detections_requirements(const DLTensor* mask,
                                                          uint32_t grid_rank,
                                                          int64_t capacity,
                                                          curf_sparse_requirements* output,
                                                          int64_t* shapes,
                                                          uint64_t shape_capacity,
                                                          curf_error* error);

/** Indices B+(N), axis a shared real vector or B+(L), output B+(N).
 * Optional int64 counts and uint32 upstream_status are shaped B. Write NaN
 * for inactive and invalid rows and OR any collection validation into status.
 */
CURF_API curf_status curf_lookup_detection_coordinates(const DLTensor* indices,
                                                       const DLTensor* valid_rows,
                                                       const DLTensor* axis,
                                                       const DLTensor* upstream_status,
                                                       const DLTensor* output,
                                                       const DLTensor* status,
                                                       cudaStream_t stream,
                                                       curf_error* error);

/** Child counts B+(N) are bounded by child_extent. Flatten in parent/slot
 * order to int64 parent_rows and child_slots of shape B+(capacity). Optional
 * valid_rows, upstream_status and upstream_overflow are shaped B. Inactive
 * output rows are -1. Invalid per-parent counts leave the collection empty.
 */
CURF_API curf_status curf_expand_detection_results(const DLTensor* child_counts,
                                                   const DLTensor* valid_rows,
                                                   int64_t child_extent,
                                                   const DLTensor* upstream_status,
                                                   const DLTensor* upstream_overflow,
                                                   const DLTensor* parent_rows,
                                                   const DLTensor* child_slots,
                                                   const DLTensor* written_count,
                                                   const DLTensor* overflow,
                                                   const DLTensor* status,
                                                   uint32_t partial_results,
                                                   cudaStream_t stream,
                                                   curf_error* error);

/** Gather float32/64 and signed or unsigned 8/16/32/64-bit attributes.
 * Source B+(parent_capacity,child_extent,A...) gathers into B+(N,A...)
 * using expansion indices of shape B+(N). If child_slots is null, source
 * has shape B+(parent_capacity,A...). Invalid or inactive rows are
 * filled with NaN for floating-point attributes and zero for integer attributes.
 * Status carries upstream bits and any validation outcome.
 */
CURF_API curf_status curf_gather_detection_results(const DLTensor* source,
                                                   const DLTensor* parent_rows,
                                                   const DLTensor* child_slots,
                                                   const DLTensor* valid_rows,
                                                   const DLTensor* upstream_status,
                                                   const DLTensor* output,
                                                   const DLTensor* status,
                                                   cudaStream_t stream,
                                                   curf_error* error);

/** Size the gathered payload and batch status without reading device counts.
 * Pass null shapes with zero shape_capacity to query ranks only. Otherwise
 * shapes receives output->output.ndim extents and shape_capacity must be at
 * least that many entries. The validation shape reuses the leading
 * output->validation_status.ndim extents.
 */
CURF_API curf_status curf_gather_detection_requirements(const DLTensor* source,
                                                        const DLTensor* parent_rows,
                                                        curf_processing_requirements* output,
                                                        int64_t* shapes,
                                                        uint64_t shape_capacity,
                                                        curf_error* error);

/** Size a gather with null child_slots from source B+(parent_capacity,A...).
 * Pass null shapes with zero shape_capacity to query ranks only. Otherwise
 * shapes receives output->output.ndim extents and shape_capacity must be at
 * least that many entries. The validation shape reuses the leading
 * output->validation_status.ndim extents.
 */
CURF_API curf_status curf_gather_parent_requirements(const DLTensor* source,
                                                     const DLTensor* parent_rows,
                                                     curf_processing_requirements* output,
                                                     int64_t* shapes,
                                                     uint64_t shape_capacity,
                                                     curf_error* error);

/** Output shape equals indices; validation shape is its leading prefix.
 * values must be a shared real vector or match the indices' leading
 * collection dimensions with its own trailing axis. Only metadata is read. */
CURF_API curf_status curf_detection_mapping_requirements(const DLTensor* indices,
                                                         const DLTensor* values,
                                                         curf_processing_requirements* output,
                                                         int64_t* shapes,
                                                         uint64_t shape_capacity,
                                                         curf_error* error);

/** Shape storage concatenates the common parent/slot shape and collection shape. */
CURF_API curf_status curf_expand_detection_requirements(const DLTensor* child_counts,
                                                        int64_t capacity,
                                                        curf_expansion_requirements* output,
                                                        int64_t* shapes,
                                                        uint64_t shape_capacity,
                                                        curf_error* error);

#ifdef __cplusplus
}
#endif
#endif

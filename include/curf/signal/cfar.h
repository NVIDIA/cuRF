// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_CFAR_H_
#define CURF_SIGNAL_CFAR_H_

#include "curf/signal/sparse.h"

#define CURF_CFAR_CA UINT32_C(1)
#define CURF_CFAR_GO UINT32_C(2)
#define CURF_CFAR_SO UINT32_C(3)
#define CURF_CFAR_OS UINT32_C(4)
#define CURF_CFAR_CLIPPED UINT32_C(1)
#define CURF_CFAR_CIRCULAR UINT32_C(2)
#define CURF_CFAR_ANALYTIC UINT32_C(1)
#define CURF_CFAR_MONTE_CARLO UINT32_C(2)
#define CURF_CFAR_IMPORTED UINT32_C(3)
#define CURF_CFAR_NATIVE_TABLE UINT32_C(1)
#define CURF_CFAR_HOLOSCAN_TABLE UINT32_C(2)
#define CURF_CFAR_HOLOSCAN_LEGACY_TABLE UINT32_C(3)
#define CURF_CFAR_NO_REFERENCES UINT32_C(1)
#define CURF_CFAR_INVALID_POWER UINT32_C(2)
#define CURF_CFAR_UNREPRESENTABLE UINT32_C(4)
#define CURF_CFAR_INVALID_THRESHOLD UINT32_C(8)
#define CURF_CFAR_LOW_TAIL UINT32_C(1)
#define CURF_CFAR_LOW_COVERAGE UINT32_C(2)
#define CURF_CFAR_DOPPLER_SEED_XOR UINT64_C(0xd2b74407b1ce6e93)
#define CURF_CFAR_DEFAULT_SEED UINT64_C(0x4355524600000001)

/** A reusable value identifying the geometry and statistic calibrated by a table.
 * Axis 0 is the sole axis in 1D and Doppler in 2D. Axis 1 is range in 2D
 * and must contain zeros in 1D. os_rank is zero-based for OS and zero otherwise.
 */
typedef struct curf_cfar_stencil {
  uint32_t method, dimensions, boundary;
  int64_t extent[2], guard[2], training[2], os_rank;
} curf_cfar_stencil;

typedef struct curf_cfar_calibration curf_cfar_calibration;

typedef struct curf_cfar_calibration_info {
  curf_cfar_stencil stencil;
  int64_t independent_looks;
  uint32_t method, algorithm_version, table_format, warnings;
  uint64_t coefficients, geometries, trials_per_geometry, total_trials, tail_rank, seed;
  double pfa, relative_error, confidence, coverage, expected_tail_events;
} curf_cfar_calibration_info;

typedef struct curf_cfar_requirements {
  curf_tensor_requirements grid, cell_status, coordinates, written_count, overflow, status,
      diagnostic;
} curf_cfar_requirements;

#ifdef __cplusplus
extern "C" {
#endif

/** Host-only query. Zero trials selects automatic budgeting for sampled paths.
 * Use relative_error=0.10 and confidence=0.95 for the recommended profile.
 * relative_error and confidence must be in (0, 1) for every method.
 * Coverage is per geometry under independent equal-scale Gamma looks and an
 * independent CUT. Only direct Monte Carlo returns sampling-quality fields.
 */
CURF_API curf_status curf_cfar_plan(const curf_cfar_stencil* stencil,
                                    int64_t independent_looks,
                                    double pfa,
                                    double relative_error,
                                    double confidence,
                                    uint64_t trials,
                                    uint64_t seed,
                                    curf_cfar_calibration_info* info,
                                    curf_error* error);

/** Prepare on the current device outside capture. Preparation waits for upload
 * and any sampling work. Use the same parameter ranges as curf_cfar_plan.
 * If sampled calibration sets warning flags, preparation writes a diagnostic
 * to stderr. The flags remain available through curf_cfar_get. The caller
 * retains the handle across all queued and captured uses and destroys it on
 * its original device after retirement.
 */
CURF_API curf_status curf_cfar_prepare(const curf_cfar_stencil* stencil,
                                       int64_t independent_looks,
                                       double pfa,
                                       double relative_error,
                                       double confidence,
                                       uint64_t trials,
                                       uint64_t seed,
                                       cudaStream_t stream,
                                       curf_cfar_calibration** output,
                                       curf_error* error);

/** Import host coefficients. CA/OS use reference-count indexing in both formats.
 * Native GO/SO tables index compressed stencil positions in logical axis order.
 * Native imports accept a count larger than the table and ignore trailing entries.
 * HOLOSCAN_TABLE accepts the compact index and available-axis statistic from
 * Holoscan Radar 1.0. HOLOSCAN_LEGACY_TABLE covers older tables only when
 * the source and current statistics agree for every reachable cell. Imported
 * provenance does not assert achieved Pfa. get() exposes the normalized native order.
 */
CURF_API curf_status curf_cfar_import(const curf_cfar_stencil* stencil,
                                      int64_t independent_looks,
                                      uint32_t table_format,
                                      const double* coefficients,
                                      uint64_t count,
                                      cudaStream_t stream,
                                      curf_cfar_calibration** output,
                                      curf_error* error);
/** Query host metadata and the borrowed coefficient table. Supply at least
 * one output. When supplied together, the two output regions must be disjoint.
 */
CURF_API curf_status curf_cfar_get(const curf_cfar_calibration* calibration,
                                   curf_cfar_calibration_info* info,
                                   const double** coefficients,
                                   curf_error* error);
/** Destroy on the original CUDA context. A context validation failure leaves
 * the handle live for retry. Once CUDA free is attempted the host handle is
 * consumed, including when a CUDA runtime error is reported. */
CURF_API curf_status curf_cfar_destroy(curf_cfar_calibration* calibration, curf_error* error);

/** Shape-only query. Shape storage concatenates grid, coordinates, status and
 * diagnostic shapes. Cell status shares the grid shape.
 * Counts and overflow share the status shape. Axis selects the tested 1D
 * dimension and accepts negative indices from the trailing axis (-1). For
 * 2D use axis=-1 and the trailing Doppler/range grid.
 */
CURF_API curf_status curf_cfar_requirements_query(const DLTensor* power,
                                                  uint32_t dimensions,
                                                  int32_t axis,
                                                  int64_t capacity,
                                                  curf_cfar_requirements* output,
                                                  int64_t* shapes,
                                                  uint64_t shape_capacity,
                                                  curf_error* error);

/** Compute dense outputs, sparse outputs, or both. See sparse.h for ordering.
 * Optional dense arrays match power. Cells with invalid thresholds have NaN
 * diagnostics and their status bit set. A valid zero threshold uses strict
 * power>threshold; its margin is +Inf for positive power, zero otherwise.
 * Optional peak_radii is indexed by tested grid axis (null disables NMS).
 * Sparse diagnostics share coordinates' written prefix. All outputs disjoint.
 */
CURF_API curf_status curf_cfar(const DLTensor* power,
                               const curf_cfar_calibration* calibration,
                               int32_t axis,
                               const DLTensor* thresholds,
                               const DLTensor* noise,
                               const DLTensor* margin,
                               const DLTensor* cell_status,
                               const DLTensor* coordinates,
                               const DLTensor* written_count,
                               const DLTensor* overflow,
                               const DLTensor* status,
                               const DLTensor* sparse_thresholds,
                               const DLTensor* sparse_noise,
                               const DLTensor* sparse_margin,
                               const int64_t* peak_radii,
                               uint32_t ordering,
                               uint32_t partial_results,
                               cudaStream_t stream,
                               curf_error* error);

/** Use a supplied absolute threshold in the same linear power units as power.
 * A nonnull threshold_map must match power's shape and dtype, including batch
 * axes, and takes precedence over scalar_threshold. Otherwise scalar_threshold
 * must be finite, nonnegative and within the power dtype's range. It is rounded
 * to that dtype before comparison. A positive scalar that rounds to zero is
 * rejected. Map cells with invalid thresholds report
 * CURF_CFAR_INVALID_THRESHOLD and produce NaN diagnostics.
 *
 * Dimensions, axis, output roles, strict comparison, and peak suppression
 * follow curf_cfar. The threshold map is a read-only input disjoint from
 * outputs. No calibration or noise estimate is needed. Work is asynchronous
 * and supports CUDA Graph capture.
 */
CURF_API curf_status curf_cfar_with_threshold(const DLTensor* power,
                                              double scalar_threshold,
                                              const DLTensor* threshold_map,
                                              uint32_t dimensions,
                                              int32_t axis,
                                              const DLTensor* thresholds,
                                              const DLTensor* margin,
                                              const DLTensor* cell_status,
                                              const DLTensor* coordinates,
                                              const DLTensor* written_count,
                                              const DLTensor* overflow,
                                              const DLTensor* status,
                                              const DLTensor* sparse_thresholds,
                                              const DLTensor* sparse_margin,
                                              const int64_t* peak_radii,
                                              uint32_t ordering,
                                              uint32_t partial_results,
                                              cudaStream_t stream,
                                              curf_error* error);

/** Functional analytic/sampled preparation followed by the same evaluation.
 * The call waits for completion. Plan before using automatic trials for
 * sampled calibration, especially at low Pfa or with many geometries.
 * Use prepared execution for repeated frames, replay or asynchronous use.
 */
CURF_API curf_status curf_cfar_calibrated(const DLTensor* power,
                                          const curf_cfar_stencil* stencil,
                                          int64_t independent_looks,
                                          double pfa,
                                          double relative_error,
                                          double confidence,
                                          uint64_t trials,
                                          uint64_t seed,
                                          int32_t axis,
                                          const DLTensor* thresholds,
                                          const DLTensor* noise,
                                          const DLTensor* margin,
                                          const DLTensor* cell_status,
                                          const DLTensor* coordinates,
                                          const DLTensor* written_count,
                                          const DLTensor* overflow,
                                          const DLTensor* status,
                                          const DLTensor* sparse_thresholds,
                                          const DLTensor* sparse_noise,
                                          const DLTensor* sparse_margin,
                                          const int64_t* peak_radii,
                                          uint32_t ordering,
                                          uint32_t partial_results,
                                          cudaStream_t stream,
                                          curf_error* error);

/** Size cascade coordinates and collection metadata with
 * curf_cfar_requirements_query using dimensions = 2 and axis = -1. Each
 * optional cascade diagnostic uses the returned diagnostic requirements.
 */
CURF_API curf_status curf_cfar_cascade(const DLTensor* power,
                                       const curf_cfar_calibration* range,
                                       const curf_cfar_calibration* doppler,
                                       const DLTensor* coordinates,
                                       const DLTensor* written_count,
                                       const DLTensor* overflow,
                                       const DLTensor* status,
                                       const DLTensor* range_thresholds,
                                       const DLTensor* range_noise,
                                       const DLTensor* doppler_thresholds,
                                       const DLTensor* doppler_noise,
                                       const int64_t* peak_radii,
                                       uint32_t ordering,
                                       uint32_t partial_results,
                                       cudaStream_t stream,
                                       curf_error* error);

/** Functional cascade. Prepare both directional calibrations and wait for
 * completion. Supply separate targets and stencils for the two passes.
 * Plan both sampled fits before requesting automatic trials at low Pfa.
 * Doppler preparation uses seed XOR CURF_CFAR_DOPPLER_SEED_XOR.
 */
CURF_API curf_status curf_cfar_cascade_calibrated(const DLTensor* power,
                                                  const curf_cfar_stencil* range,
                                                  const curf_cfar_stencil* doppler,
                                                  int64_t independent_looks,
                                                  double range_pfa,
                                                  double doppler_pfa,
                                                  double relative_error,
                                                  double confidence,
                                                  uint64_t trials,
                                                  uint64_t seed,
                                                  const DLTensor* coordinates,
                                                  const DLTensor* written_count,
                                                  const DLTensor* overflow,
                                                  const DLTensor* status,
                                                  const DLTensor* range_thresholds,
                                                  const DLTensor* range_noise,
                                                  const DLTensor* doppler_thresholds,
                                                  const DLTensor* doppler_noise,
                                                  const int64_t* peak_radii,
                                                  uint32_t ordering,
                                                  uint32_t partial_results,
                                                  cudaStream_t stream,
                                                  curf_error* error);

#ifdef __cplusplus
}
#endif
#endif

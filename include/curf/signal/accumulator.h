// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Persistent configurable SAR image formation without retained pulse history.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_ACCUMULATOR_H_
#define CURF_INCLUDE_CURF_SIGNAL_ACCUMULATOR_H_

#include "curf/signal/sar.h"

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Opaque owner of one image, copied grid and creation-bound precision/backend. */
typedef struct curf_backprojection_accumulator curf_backprojection_accumulator;

/** @brief Host-only snapshot of retained geometry and creation-bound numerical choices. */
typedef struct curf_backprojection_accumulator_info {
  curf_precision sample_precision;      ///< Sample/image component width.
  curf_precision geometry_precision;    ///< Position/point component width.
  curf_backprojection_model model;      ///< Fixed propagation model.
  curf_backprojection_backend backend;  ///< Fixed numerical profile.
  double minimum_leg_range_m;           ///< Bound for anchored Tx/Rx, zero otherwise.
  uint32_t flags;               ///< Geometry, subtraction and graph-retirement presence bits.
  int64_t rows;                 ///< Positive image row count.
  int64_t columns;              ///< Positive image column count.
  curf_coordinate_frame frame;  ///< Copied Cartesian metadata, valid in either mode.
} curf_backprojection_accumulator_info;

#define CURF_ACCUMULATOR_REGULAR_GRID UINT32_C(1)
#define CURF_ACCUMULATOR_SUBTRACTION_ALLOWED UINT32_C(2)
#define CURF_ACCUMULATOR_CAPTURE_REFERENCES UINT32_C(4)

/**
 * @brief Create a zero image on a copied regular grid in the stream's current CUDA context.
 *
 * Precision pairs are 32/32, 32/64 and 64/64. Backend cannot change while retaining an image.
 * The output handle is unchanged on failure. Host calls on an owner must not overlap.
 * MatX forms each pulse tile in the selected compute mode and combines contributions
 * with the retained image in its storage type.
 * The context must outlive the owner. Queued operations borrow payloads through completion.
 * @param[in] grid Regular grid frame, origin, steps and extents.
 * @param[out] output Receives the owned image handle on success; unchanged on failure.
 * @param[in] sample_precision Sample/image component width, 32 or 64 bits.
 * @param[in] geometry_precision Geometry component width, 32 or 64 bits, at least sample_precision.
 * @param[in] backend Explicit strategy selector; no implicit fallback.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_create(const curf_image_grid* grid,
                                       curf_backprojection_accumulator** output,
                                       curf_precision sample_precision,
                                       curf_precision geometry_precision,
                                       curf_backprojection_backend backend,
                                       cudaStream_t stream,
                                       curf_error* error);

/**
 * @brief Wait for host acknowledgement after all captured graph references are retired.
 *
 * Retire every graph, executable and clone before calling; outstanding launches may finish
 * while this waits. A live external reference prevents completion. This host wait submits no
 * CUDA work. Keep the owner, context and borrowed payloads alive and exclude concurrent owner
 * calls throughout. It does not repair device faults or retire graph objects for the caller.
 * @param[in] owner Live image owner.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_backprojection_accumulator_wait_for_graph_retirement(
    const curf_backprojection_accumulator* owner,
    curf_error* error);

/**
 * @brief Drain queued uses, release owned resources and null the caller's handle.
 *
 * A null handle value is a successful no-op. Failure preserves the handle for retry;
 * explicit close reports observed CUDA errors. May run with another context current.
 * Retained graph references refuse close without consuming the handle. After retiring all
 * graphs/executables/clones, wait_for_graph_retirement observes asynchronous acknowledgement;
 * keep the CUDA context alive through successful close. defer_close transfers ownership for
 * exception-safe cleanup without waiting for external graph destruction.
 * @param[in,out] owner Handle storage; nulled on success and preserved on close failure.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_backprojection_accumulator_close(curf_backprojection_accumulator** owner,
                                                           curf_error* error);

/**
 * @brief Relinquish the handle and defer cleanup until captured graph references retire.
 *
 * Null handle values are successful no-ops. The handle becomes null on successful handoff;
 * this does not report completion or cleanup success. It never waits for external graph
 * destruction, so it is safe during exception unwinding in an unfinished capture. Graphs
 * keep the numerical storage alive; final cleanup runs on a library host thread under the
 * creation context, never inside a CUDA callback. The caller must end/discard the capture,
 * retire all graphs/executables/clones and preserve borrowed payloads through completion.
 * Use explicit close before context teardown to observe cleanup and report errors. Deferred
 * cleanup requires the context to remain alive; uncertain completion or an invalid context
 * conservatively retains storage. Deferred cleanup errors cannot be returned to this caller.
 * @param[in,out] owner Handle storage; successful handoff consumes the handle.
 * @param[out] error Optional disjoint handoff diagnostic, not an asynchronous cleanup result.
 */
CURF_API curf_status
curf_backprojection_accumulator_defer_close(curf_backprojection_accumulator** owner,
                                            curf_error* error);

/**
 * @brief Add caller-supplied original pulse contributions to the retained image.
 *
 * Roles, units and backend restrictions match curf_backproject. Optional real weights[P]
 * use sample precision. Calls order their work across streams using an owner event. There is
 * no pulse registry or rollback after partial submission. Qualified fixed-geometry capture
 * requires successful, completed eager preparation on the recording stream. The caller observes
 * completion before capture; this cannot be queried on a capturing stream. Payloads survive
 * graph retirement. While
 * CAPTURE_REFERENCES is set, only the same capture and host queries may use this owner; eager
 * calls/close/replacement/scroll are refused. Serialize all launches/clones sharing its image.
 * Retire every graph/executable/clone, then wait for CAPTURE_REFERENCES to clear before close.
 * CUDA release callbacks are asynchronous even after graph destruction. PGA and geometry
 * transitions stay outside capture; installed share/curf/docs/reference/core/sar.md describes
 * the matrix.
 * @param[in,out] owner Live accumulator handle; host calls on it must be serialized.
 * @param[in] profiles Borrowed complex [P,K] range profiles in sample precision.
 * @param[in] tx_or_center Borrowed real [P,3] transmit or midpoint positions in metres.
 * @param[in] rx Borrowed real [P,3] receive positions for explicit Tx/Rx, null for midpoint.
 * @param[in] references Borrowed real [P,3] phase-reference positions in geometry precision, in
 * metres.
 * @param[in] weights Optional real [P] aperture weights in sample precision; null selects unit
 * weights.
 * @param[in] range_spacing_m Positive profile-bin spacing in metres.
 * @param[in] range_origin_m Differential range represented by profile bin zero, in metres.
 * @param[in] phase_reference_frequency_hz Matching carrier/reference frequency in hertz.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_backprojection_accumulator_add(curf_backprojection_accumulator* owner,
                                                         const DLTensor* profiles,
                                                         const DLTensor* tx_or_center,
                                                         const DLTensor* rx,
                                                         const DLTensor* references,
                                                         const DLTensor* weights,
                                                         double range_spacing_m,
                                                         double range_origin_m,
                                                         double phase_reference_frequency_hz,
                                                         cudaStream_t stream,
                                                         curf_error* error);

/**
 * @brief Remove original weighted contributions using the same numerical strategy.
 *
 * Caller supplies the original measurements, geometry, sampling and weights. Rounding may
 * leave a bounded residual. No membership inference is performed. Unsupported after scrolling
 * until reset/replacement; signed weights do not provide an eviction protocol.
 * @param[in,out] owner Live accumulator handle; host calls on it must be serialized.
 * @param[in] profiles Borrowed complex [P,K] range profiles in sample precision.
 * @param[in] tx_or_center Borrowed real [P,3] transmit or midpoint positions in metres.
 * @param[in] rx Borrowed real [P,3] receive positions for explicit Tx/Rx, null for midpoint.
 * @param[in] references Borrowed real [P,3] phase-reference positions in geometry precision, in
 * metres.
 * @param[in] weights Optional real [P] aperture weights in sample precision; null selects unit
 * weights.
 * @param[in] range_spacing_m Positive profile-bin spacing in metres.
 * @param[in] range_origin_m Differential range represented by profile bin zero, in metres.
 * @param[in] phase_reference_frequency_hz Matching carrier/reference frequency in hertz.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_subtract(curf_backprojection_accumulator* owner,
                                         const DLTensor* profiles,
                                         const DLTensor* tx_or_center,
                                         const DLTensor* rx,
                                         const DLTensor* references,
                                         const DLTensor* weights,
                                         double range_spacing_m,
                                         double range_origin_m,
                                         double phase_reference_frequency_hz,
                                         cudaStream_t stream,
                                         curf_error* error);

/** @brief Copy the image to caller-owned same-precision [H,W] storage; no new internal image.
 * @param[in,out] owner Live accumulator handle; host calls on it must be serialized.
 * @param[out] image Caller-owned snapshot payload; descriptor metadata remains read-only.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_copy_image(curf_backprojection_accumulator* owner,
                                           const DLTensor* image,
                                           cudaStream_t stream,
                                           curf_error* error);

/** @brief Clear the image and removal restriction while retaining geometry and capacity.
 * @param[in,out] owner Live accumulator handle; host calls on it must be serialized.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_backprojection_accumulator_reset(curf_backprojection_accumulator* owner,
                                                           cudaStream_t stream,
                                                           curf_error* error);

/** @brief Copy the current regular-grid metadata; does not wait for GPU image completion.
 * @param[in] owner Live accumulator handle; host calls on it must be serialized.
 * @param[out] grid Caller-owned copy of the retained regular grid metadata.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_get_grid(const curf_backprojection_accumulator* owner,
                                         curf_image_grid* grid,
                                         curf_error* error);

/**
 * @brief Copy explicit points[H,W,3] and construct a zero retained image.
 *
 * Points use creation geometry precision and remain borrowed until the queued copy completes.
 * This owns no pulse data. get_grid returns NOT_SUPPORTED in explicit-point mode; get_info
 * describes the shape/frame without inventing a regular grid. Other creation rules are shared.
 * @param[in] sample_points Real [H,W,3] Cartesian points in geometry precision, in metres.
 * @param[in] frame Cartesian frame metadata shared by points, trajectory and references.
 * @param[out] output Receives the owned image handle on success; unchanged on failure.
 * @param[in] sample_precision Sample/image component width, 32 or 64 bits.
 * @param[in] geometry_precision Geometry component width, 32 or 64 bits, at least sample_precision.
 * @param[in] backend Explicit strategy selector; no implicit fallback.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_create_points(const DLTensor* sample_points,
                                              const curf_coordinate_frame* frame,
                                              curf_backprojection_accumulator** output,
                                              curf_precision sample_precision,
                                              curf_precision geometry_precision,
                                              curf_backprojection_backend backend,
                                              cudaStream_t stream,
                                              curf_error* error);

/** @brief Create a retained image owning a copy of configured explicit points. */
CURF_API curf_status
curf_backprojection_accumulator_create_points_configured(const DLTensor* points,
                                                         const curf_coordinate_frame* frame,
                                                         curf_backprojection_accumulator** output,
                                                         curf_precision sample,
                                                         curf_precision geometry,
                                                         const curf_backprojection_config* config,
                                                         cudaStream_t stream,
                                                         curf_error* error);

/** @brief Copy shape/frame/mode and numerical choices without waiting for image completion.
 * @param[in] owner Live accumulator handle; host calls on it must be serialized.
 * @param[out] info Caller-owned snapshot of geometry mode, extents, precision and backend.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_get_info(const curf_backprojection_accumulator* owner,
                                         curf_backprojection_accumulator_info* info,
                                         curf_error* error);

/**
 * @brief Copy a new regular grid and clear the image; no pulse-history replay is implied.
 *
 * Supported for midpoint and direct Tx/Rx owners. Drains prior uses before freeing old resources.
 * On successful replacement, snapshots already queued describe their old geometry and the new image
 * permits original-data subtraction.
 * @param[in,out] owner Live accumulator handle; host calls on it must be serialized.
 * @param[in] grid Regular grid frame, origin, steps and extents.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_replace_grid(curf_backprojection_accumulator* owner,
                                             const curf_image_grid* grid,
                                             cudaStream_t stream,
                                             curf_error* error);

/** @brief Copy new explicit points/frame and clear the image, with the same replacement rules.
 * @param[in,out] owner Live accumulator handle; host calls on it must be serialized.
 * @param[in] sample_points Real [H,W,3] Cartesian points in geometry precision, in metres.
 * @param[in] frame Cartesian frame metadata shared by points, trajectory and references.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_replace_points(curf_backprojection_accumulator* owner,
                                               const DLTensor* sample_points,
                                               const curf_coordinate_frame* frame,
                                               cudaStream_t stream,
                                               curf_error* error);

/**
 * @brief Advance a regular grid by whole rows, preserving overlap and zeroing new rows.
 *
 * Accepts zero as a no-op or 0 < rows < image rows. The origin advances by rows*row_step.
 * A nonzero scroll disables subtraction until reset/replacement. Explicit-point mode is
 * unsupported. Anchored Tx/Rx also requires its creation grid. The caller decides cadence and
 * supplies new contributions; old aperture coverage is not reconstructed in newly exposed rows.
 * This host transition is outside capture.
 * @param[in,out] owner Live accumulator handle; host calls on it must be serialized.
 * @param[in] rows Whole-row forward displacement; zero is a no-op, otherwise less than image rows.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_scroll_rows(curf_backprojection_accumulator* owner,
                                            int64_t rows,
                                            cudaStream_t stream,
                                            curf_error* error);

/**
 * @brief Query compact image storage for either geometry mode using the two-pass shape protocol.
 *
 * Host metadata only. A null shape buffer with zero capacity queries the fixed requirements;
 * a second call supplies capacity in int64 elements. Failures preserve all output metadata.
 * @param[in] owner Live accumulator handle; host calls on it must be serialized.
 * @param[out] requirements Caller-owned sizing record; unchanged on validation failure.
 * @param[out] shape Caller-owned shape storage, measured in int64 elements.
 * @param[in] capacity Capacity of shape, in int64 elements; zero performs the first query pass.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status
curf_backprojection_accumulator_image_requirements(const curf_backprojection_accumulator* owner,
                                                   curf_tensor_requirements* requirements,
                                                   int64_t* shape,
                                                   uint64_t capacity,
                                                   curf_error* error);

/** @brief Create a retained image with explicit MatX controls. Metadata backend is zero. */
CURF_API curf_status curf_backprojection_accumulator_create_with_midpoint_options(
    const curf_image_grid* grid,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    const curf_midpoint_options* options,
    cudaStream_t stream,
    curf_error* error);

/** @brief Create a retained image with explicit MatX controls. Metadata backend is zero. */
CURF_API curf_status curf_backprojection_accumulator_create_points_with_midpoint_options(
    const DLTensor* points,
    const curf_coordinate_frame* frame,
    curf_backprojection_accumulator** output,
    curf_precision sample,
    curf_precision geometry,
    const curf_midpoint_options* options,
    cudaStream_t stream,
    curf_error* error);

/** @brief Read the resolved controls for a midpoint owner. */
CURF_API curf_status
curf_backprojection_accumulator_get_midpoint_options(const curf_backprojection_accumulator* owner,
                                                     curf_midpoint_options* options,
                                                     curf_error* error);

/** @brief Create a zero image with creation-bound propagation and backend.
 * For anchored Tx/Rx the caller guarantees the minimum leg distance across both sensors,
 * the entire image grid and all submitted pulses. Each update checks its sampling against
 * that bound. Explicit Tx/Rx requires float64 geometry and supports fixed-geometry replay.
 * For anchored Tx/Rx the bound applies to each replay. Direct Tx/Rx
 * also supports configured explicit points, replacement and affine scrolling.
 */
CURF_API curf_status
curf_backprojection_accumulator_create_configured(const curf_image_grid* grid,
                                                  curf_backprojection_accumulator** output,
                                                  curf_precision sample,
                                                  curf_precision geometry,
                                                  const curf_backprojection_config* config,
                                                  cudaStream_t stream,
                                                  curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_ACCUMULATOR_H_

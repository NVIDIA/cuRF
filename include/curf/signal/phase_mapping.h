// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Explicit uniform-coordinate phase transfer, independent of phase application.
 */
#ifndef CURF_INCLUDE_CURF_SIGNAL_PHASE_MAPPING_H_
#define CURF_INCLUDE_CURF_SIGNAL_PHASE_MAPPING_H_

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>

#include "curf/error.h"
#include "curf/export.h"

#ifdef __cplusplus
extern "C" {
#endif
/**
 * @brief Linearly sample an unwrapped PGA error vector at explicitly supplied pulse coordinates.
 *
 * Input real float32/64 [A], A>=2; output same dtype [P], P>=1. Both lengths are at most INT_MAX
 * in the initial profile. Source coordinates are source_origin+i*source_step; pulse coordinates
 * are pulse_origin+j*pulse_step. Coordinates share an explicit caller-defined physical unit
 * (for example seconds or projected metres). All controls are finite; source_step is positive
 * and pulse_step is nonzero, permitting reverse traversal. Every query lies inside the closed
 * source span; extrapolation, periodic wrapping, phase unwrapping and length-based stretching
 * are rejected or absent. Equal lengths alone never select identity.
 *
 * The caller establishes the auxiliary-image Fourier relationship and emission order first.
 * This function estimates no phase and multiplies no profiles. Constant/linear ambiguity remains.
 * Positive strides/offsets work; output is disjoint from input. Phase values must be finite and
 * unwrapped; host validation does not read them. Double coordinates determine interpolation;
 * the result uses sample component precision. Caller payloads survive stream completion.
 * Captured payloads/context survive graph retirement; coordinate controls are fixed in its nodes.
 * Host success reports submission, not numerical/geolocation proof.
 * @param[in] phase_error Borrowed real [A] unwrapped source phase-error vector in radians.
 * @param[out] pulse_phase_error Caller-owned real [P] phase vector in radians, matching source
 * dtype.
 * @param[in] source_origin Physical coordinate of source index zero, in caller-selected units.
 * @param[in] source_step Positive physical spacing of source coordinates, in the same units.
 * @param[in] pulse_origin Physical coordinate of pulse index zero, in the same units.
 * @param[in] pulse_step Nonzero signed physical spacing of pulse coordinates, in the same units.
 * @param[in] stream Borrowed CUDA execution stream.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_map_pga_phase(const DLTensor* phase_error,
                                        const DLTensor* pulse_phase_error,
                                        double source_origin,
                                        double source_step,
                                        double pulse_origin,
                                        double pulse_step,
                                        cudaStream_t stream,
                                        curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_SIGNAL_PHASE_MAPPING_H_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#ifndef CURF_SIGNAL_NOTCH_H_
#define CURF_SIGNAL_NOTCH_H_
#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/requirements.h"
#include "curf/signal/fft.h"

#define CURF_NOTCH_STATUS_SUCCESS UINT32_C(0)
#define CURF_NOTCH_STATUS_NONFINITE_AXIS UINT32_C(1)
#define CURF_NOTCH_STATUS_NONMONOTONIC_AXIS UINT32_C(2)
#define CURF_NOTCH_STATUS_NONUNIFORM_AXIS UINT32_C(4)
#define CURF_NOTCH_STATUS_INVALID_SPACING UINT32_C(8)
#ifdef __cplusplus
extern "C" {
#endif
/**
 * @brief Apply a physical-velocity notch to complex (...,Doppler,Range) samples.
 * The real axis matches Doppler and component precision. Arbitrary-rank layouts use
 * the separated-positive-stride rule documented by curf_windowed_spectrum and
 * docs/reference/core/tensors.md; not every injective layout is admitted. Output is disjoint
 * from samples/axis. Required uint32 status has the leading input shape before Doppler/Range;
 * unbatched status may be scalar or [1]. Every call initializes status. Invalid axes produce
 * invalid zero output placeholders. Center is finite; widths are finite/nonnegative. cyclic is 0/1;
 * order is explicit. Noncyclic axes must be strictly monotonic in centered logical order; cyclic
 * axes additionally require a full uniform grid within precision-derived rounding bounds.
 * Uncentered order admits the declared fftfreq wrap. A finite singleton axis is valid.
 * The nearest bin is nulled even at zero width; transition uses a raised cosine.
 * Payload validation stays on device and replays; no host status readback is performed.
 */
CURF_API curf_status curf_velocity_notch(const DLTensor* input,
                                         const DLTensor* velocity_axis,
                                         const DLTensor* output,
                                         const DLTensor* device_status,
                                         double center_velocity,
                                         double stop_half_width,
                                         double transition_width,
                                         uint32_t cyclic,
                                         curf_spectrum_ordering ordering,
                                         cudaStream_t stream,
                                         curf_error* error);
/**
 * @brief Metadata-only sizing. Validation-status shape is the leading
 * validation_status.ndim entries of the returned primary shape_storage.
 */
CURF_API curf_status curf_velocity_notch_requirements(const DLTensor* input,
                                                      const DLTensor* velocity_axis,
                                                      curf_processing_requirements* output,
                                                      int64_t* shape_storage,
                                                      uint64_t shape_capacity,
                                                      double center_velocity,
                                                      double stop_half_width,
                                                      double transition_width,
                                                      uint32_t cyclic,
                                                      curf_spectrum_ordering ordering,
                                                      curf_error* error);
#ifdef __cplusplus
}
#endif
#endif

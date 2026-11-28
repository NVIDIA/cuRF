// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Allocation-free borrowed DLPack descriptor initialization.
 */

#ifndef CURF_INCLUDE_CURF_TENSOR_H_
#define CURF_INCLUDE_CURF_TENSOR_H_

#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Initialize a borrowed tensor descriptor with explicit element strides.
 *
 * Host-only metadata initialization; no payload access, CUDA queries or enqueued work.
 * Check the C contract before calling. Destination is required and may be uninitialized.
 * Shape/strides are borrowed read-only during calls, despite DLTensor's mutable pointer
 * fields. Metadata arrays must survive the descriptor's last host use. Payload ownership,
 * live allocation capacity, execution alignment and accessibility remain caller/operation
 * responsibilities. Helpers neither allocate metadata/payload storage nor imply execution
 * support for a described layout.
 *
 * Accept float32/64, complex64/128, int/uint8/16/32/64 and bool8, all lanes=1.
 * Other dtype tuples are INVALID_ARGUMENT. Accept CPU, CUDA, CUDAHost and CUDAManaged;
 * other device kinds are NOT_SUPPORTED. CUDA IDs must be nonnegative; other accepted kinds
 * require ID 0. Device availability is not queried. Rank must be nonnegative. For rank>0,
 * arrays contain ndim readable int64 elements; extents are nonnegative and explicit
 * strides may be signed/zero. Rank 0 ignores axis pointers and stores null shape/strides.
 *
 * Nonempty tensors, including scalars, require non-null data. Address/offset/span arithmetic
 * must be representable. Empty payloads normalize to null data and zero byte_offset.
 * Writable descriptor/stride regions must not overlap input metadata or one another;
 * borrowed shape and strides may overlap each other. The optional diagnostic MUST be
 * disjoint from all metadata as a caller precondition. Valid readable/writable host
 * storage is also required. On failure, preserve destination and generated stride storage;
 * diagnostics report status/native context. On success, clear supplied diagnostics.
 *
 * @param[in] data Borrowed payload allocation; never read by this helper.
 * @param[in] ndim Rank; zero describes a scalar.
 * @param[in] shape Borrowed extents, readable through the last host use of the descriptor.
 * @param[in] strides Borrowed signed element strides with the same lifetime as shape.
 * @param[in] dtype DLPack scalar encoding, validated against the descriptor helper profile.
 * @param[in] device Declared placement; device availability is not queried.
 * @param[in] byte_offset Byte displacement from data to the logical first element.
 * @param[out] destination Caller-owned descriptor, published only after validation succeeds.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS, or an argument/unsupported-device status without output mutation.
 */
CURF_API curf_status curf_tensor_init(void* data,
                                      int32_t ndim,
                                      int64_t* shape,
                                      int64_t* strides,  // [in] metadata
                                      DLDataType dtype,
                                      DLDevice device,
                                      uint64_t byte_offset,
                                      DLTensor* destination,
                                      curf_error* error);  // [out] metadata, optional diagnostic

/**
 * @brief Initialize a borrowed descriptor and write explicit compact strides.
 *
 * Generate row-major strides right to left from 1, multiplying by max(extent,1).
 * Each stored stride must fit int64, even for empty shapes. No unused outermost
 * product is required; reachable byte spans are checked separately. For rank>0,
 * stride_storage is required and stride_capacity >= ndim, measured in int64 elements.
 * Write/use exactly ndim elements for overlap checks; excess capacity is untouched.
 * For rank 0 ignore storage/capacity, store null shape/strides and touch no axis storage.
 * Other invalid pointers/rank/extents/capacity/arithmetic/overlap are INVALID_ARGUMENT.
 *
 * Payload, dtype/device, borrowing and diagnostic rules match curf_tensor_init().
 * @param[in] data Borrowed payload allocation; never read by this helper.
 * @param[in] ndim Rank; zero describes a scalar.
 * @param[in] shape Borrowed extents with descriptor metadata lifetime.
 * @param[in] dtype DLPack scalar encoding within the helper profile.
 * @param[in] device Declared placement, without querying device availability.
 * @param[in] byte_offset Byte displacement to the logical first element.
 * @param[out] destination Descriptor published only on success.
 * @param[out] stride_storage Caller-owned computed strides, retained through last host use.
 * @param[in] stride_capacity Number of int64 elements available in stride_storage.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS, or a validation status leaving descriptor/stride outputs unchanged.
 * @see curf_tensor_init
 */
CURF_API curf_status curf_tensor_init_compact(void* data,
                                              int32_t ndim,
                                              int64_t* shape,  // [in] metadata
                                              DLDataType dtype,
                                              DLDevice device,
                                              uint64_t byte_offset,
                                              DLTensor* destination,
                                              int64_t* stride_storage,
                                              uint64_t stride_capacity,  // [out] metadata
                                              curf_error* error);  // [out] optional diagnostic

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_TENSOR_H_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Shared compact-storage records and two-pass sizing-query protocol.
 */

#ifndef CURF_INCLUDE_CURF_REQUIREMENTS_H_
#define CURF_INCLUDE_CURF_REQUIREMENTS_H_

#include <dlpack/dlpack.h>
#include <stdint.h>

/**
 * @brief Describe compact payload storage required by an operation.
 *
 * Compact allocation guidance; this record owns no storage. Shape is returned separately
 * through each query's caller buffer. Scalars require one element; any zero extent requires
 * zero bytes. Alignment is a positive power of two in bytes. Dtype, roles and alignment
 * values are operation-specific. A permitted strided execution output remains permitted.
 *
 * @par Query protocol
 * Query protocol: destination is required. NULL shape_storage with capacity 0 requests
 * only the fixed record, including required rank. Otherwise capacity is in int64 elements
 * and must cover rank; only that prefix is written. NULL storage with nonzero capacity is
 * invalid, including for scalars. Failures preserve all record/shape outputs. Writable
 * metadata must be disjoint from other metadata; a separate diagnostic is a precondition.
 * This header declares the common record, not a generic public sizing operation.
 */
typedef struct curf_tensor_requirements {
  DLDataType dtype;            ///< Operation-specific scalar encoding.
  int32_t ndim;                ///< Rank; shape storage is supplied separately.
  uint64_t minimum_alignment;  ///< Positive power-of-two alignment, in bytes.
  uint64_t storage_bytes;      ///< Compact allocation byte count; zero for empty tensors.
} curf_tensor_requirements;

/** @brief Primary storage plus an optional required device-validation scalar or tensor. */
typedef struct curf_processing_requirements {
  curf_tensor_requirements output;             ///< Primary output allocation metadata.
  curf_tensor_requirements validation_status;  ///< Active only when HAS_VALIDATION_STATUS is set.
  uint32_t flags;  ///< Presence bits; inactive records are zero initialized.
} curf_processing_requirements;

#define CURF_REQUIREMENTS_HAS_VALIDATION_STATUS UINT32_C(1)

#endif  // CURF_INCLUDE_CURF_REQUIREMENTS_H_

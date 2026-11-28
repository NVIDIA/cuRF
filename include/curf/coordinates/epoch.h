// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Explicit native epoch metadata and structural calendar validation.
 */

#ifndef CURF_INCLUDE_CURF_COORDINATES_EPOCH_H_
#define CURF_INCLUDE_CURF_COORDINATES_EPOCH_H_

#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"

/**
 * @brief Identify the time scale of a raw epoch reference.
 */
typedef uint32_t curf_time_scale;

#define CURF_TIME_SCALE_UTC UINT32_C(1)
#define CURF_TIME_SCALE_TAI UINT32_C(2)

/**
 * @brief Explicit Gregorian reference time and a separate elapsed-seconds offset.
 *
 * Raw metadata: a Gregorian reference in the stated scale and a separate seconds offset.
 * Keep integer seconds, fractional seconds and elapsed seconds separate. No fixed origin
 * or conversion to an absolute timestamp is implied. The record owns no resources.
 * Aggregate initialization performs no validation; call curf_frame_epoch_validate explicitly.
 */
typedef struct curf_frame_epoch {
  curf_time_scale time_scale;          ///< Declared scale of the Gregorian reference.
  int32_t reference_year;              ///< Positive proleptic Gregorian year.
  uint32_t reference_month;            ///< Month 1..12.
  uint32_t reference_day;              ///< Day valid for the reference month/year.
  uint32_t reference_hour;             ///< Hour 0..23.
  uint32_t reference_minute;           ///< Minute 0..59.
  uint32_t reference_second;           ///< Second label, including structurally permitted UTC 60.
  double reference_fractional_second;  ///< Finite fractional reference second in [0,1).
  double elapsed_seconds;  ///< Separate finite signed offset from the reference, in seconds.
} curf_frame_epoch;

#ifdef __cplusplus
extern "C" {
#endif

/**
 * @brief Validate epoch field structure without interpreting a historical instant.
 *
 * Structural validation only: UTC/TAI; years 1..INT32_MAX; proleptic Gregorian dates;
 * hours 0..23, minutes 0..59, seconds 0..59. UTC also permits 60 at 23:59 on a month's
 * final day, without verifying that a leap second occurred. TAI never permits 60.
 * Fractional seconds must be finite in [0,1); elapsed seconds may be any finite double.
 * Signed zeros and subnormals are accepted. No normalization or conversion is performed.
 * Returns SUCCESS or INVALID_ARGUMENT (including a null epoch), leaving input unchanged.
 * The epoch is initialized, readable host storage; optional error storage must be disjoint.
 * Supplied diagnostics are cleared on success and initialized on failure, with domain NONE.
 * Allocates nothing and performs no CUDA calls or synchronization. C callers must check
 * curf_contract_digest against their headers before passing layout-dependent records.
 *
 * @param[in] epoch Initialized, readable host record; never modified.
 * @param[out] error Optional disjoint diagnostic record, cleared on success.
 * @return CURF_SUCCESS or CURF_ERROR_INVALID_ARGUMENT, including for a null record.
 */
CURF_API curf_status curf_frame_epoch_validate(const curf_frame_epoch* epoch, curf_error* error);

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_COORDINATES_EPOCH_H_

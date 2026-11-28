// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Bounded CPHD 1.1.0 authoring with explicit publication and no CUDA headers.
 */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_WRITER_H_
#define CURF_INCLUDE_CURF_IO_CPHD_WRITER_H_
#include "curf/io/cphd.h"
#ifdef __cplusplus
extern "C" {
#endif

/** @brief One unpublished product; serialize calls, and close explicitly to observe errors. */
typedef struct curf_cphd_writer curf_cphd_writer;

/** @brief Destination publication policy; exclusive creation is the default C++ policy. */
typedef uint32_t curf_cphd_create_mode;
#define CURF_CPHD_CREATE_EXCLUSIVE UINT32_C(0)
#define CURF_CPHD_CREATE_REPLACE UINT32_C(1)

/** @brief Explicit lossy-conversion permissions; combine flags with bitwise OR. */
typedef uint32_t curf_cphd_conversion;
#define CURF_CPHD_CONVERSION_EXACT UINT32_C(0)
#define CURF_CPHD_ALLOW_FLOAT_NARROWING UINT32_C(1)
#define CURF_CPHD_ALLOW_INTEGER_ROUNDING UINT32_C(2)

/** @brief Current completeness and interval-ledger costs; not a durability guarantee. */
typedef struct curf_cphd_writer_status {
  uint64_t pending_signal_vectors;
  uint64_t pending_pvp_vectors;
  uint64_t pending_support_rows;
  uint64_t coverage_intervals;
  uint64_t coverage_capacity_bytes;
  uint32_t finalized;
  uint32_t poisoned;
} curf_cphd_writer_status;

/**
 * @brief Copy structured metadata, derive storage layout and create a private sibling temporary.
 * @param[in] path Destination counted native path; never overwritten without explicit REPLACE.
 * @param[in] path_bytes Filename bytes, excluding terminator.
 * @param[in] entries Complete caller-supplied product metadata; no scientific fields are invented.
 * @param[in] count Entry count, at most one million; parents precede children, exactly one root.
 * @param[out] output Receives an owner only on success, unchanged on failure.
 * @param[in] mode EXCLUSIVE or REPLACE. Publication waits until successful finalize.
 * @param[out] error Optional disjoint diagnostic.
 * @details Recomputes Data offsets/counts and block layout. Required scientific sections must be
 * supplied. Runtime validation checks supported structural/layout invariants, not the full XSD or
 * scientific truth. Schema validation remains an independent authoring qualification requirement.
 */
CURF_API curf_status curf_cphd_writer_create(const char* path,
                                             uint64_t path_bytes,
                                             const curf_cphd_metadata_entry* entries,
                                             uint64_t count,
                                             curf_cphd_writer** output,
                                             curf_cphd_create_mode mode,
                                             curf_error* error);

/** @brief Abort/close and consume a handle; never implicitly finalize.
 * @param[in,out] writer Consumed/null on return. Removes an unpublished temporary.
 * @param[out] error Optional disjoint diagnostic. Close does not race another call.
 */
CURF_API curf_status curf_cphd_writer_close(curf_cphd_writer** writer, curf_error* error);

/** @brief Borrow recalculated XML/format metadata until writer close.
 * @param[in] writer Live writer.
 * @param[out] output Receives metadata; unchanged on failure.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_writer_get_metadata(const curf_cphd_writer* writer,
                                                   curf_cphd_metadata* output,
                                                   curf_error* error);

/** @brief Observe missing coverage, ledger allocation and terminal state without modifying it.
 * @param[in] writer Live writer, including finalized/poisoned state.
 * @param[out] output Receives current status.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_writer_get_status(const curf_cphd_writer* writer,
                                                 curf_cphd_writer_status* output,
                                                 curf_error* error);

/** @brief Write exact stored bytes, without conversion, into a nonoverlapping vector interval.
 * @param[in,out] writer Live unpublished writer; I/O failure poisons it.
 * @param[in] bytes Borrowed host bytes, consumed synchronously; exact requested size required.
 * @param[in] size Available bytes, exactly count*samples*encoding width.
 * @param[in] channel Channel index.
 * @param[in] first First vector.
 * @param[in] count Whole vector count; zero is a validated no-op.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_write_stored_signal(curf_cphd_writer* writer,
                                                   const void* bytes,
                                                   uint64_t size,
                                                   int64_t channel,
                                                   int64_t first,
                                                   int64_t count,
                                                   curf_error* error);

/** @brief Write complete native PVP records to a nonoverlapping vector interval.
 * @param[in,out] writer Live unpublished writer; PVP-first ordering applies to numerical samples.
 * @param[in] bytes Borrowed native big-endian records, including caller-initialized padding.
 * @param[in] size Exactly count*record_bytes. Existing PVP coverage cannot be rewritten.
 * @param[in] channel Channel index.
 * @param[in] first First vector.
 * @param[in] count Whole record count.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_write_pvp_records(curf_cphd_writer* writer,
                                                 const void* bytes,
                                                 uint64_t size,
                                                 int64_t channel,
                                                 int64_t first,
                                                 int64_t count,
                                                 curf_error* error);

/** @brief Write encoded support-array rows without interpreting their declared ElementFormat.
 * @param[in,out] writer Live unpublished writer.
 * @param[in] bytes Borrowed host bytes.
 * @param[in] size Exactly count*columns*bytes_per_element.
 * @param[in] index Support-array index.
 * @param[in] first First row.
 * @param[in] count Whole row count; zero is validated.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_write_support_array(curf_cphd_writer* writer,
                                                   const void* bytes,
                                                   uint64_t size,
                                                   uint64_t index,
                                                   uint64_t first,
                                                   uint64_t count,
                                                   curf_error* error);

/**
 * @brief Encode finite complex host/pinned samples, then synchronously write a whole vector range.
 * @param[in,out] writer Live unpublished writer. Callers serialize all access.
 * @param[in] samples Complex64/128 [count,samples], positive injective strides.
 * @param[in] amp_sf Optional float64 [count] factors, exactly equal to native PVP values; null
 * means use native factors. Without declared AmpSF, a supplied factor tensor is invalid.
 * @param[in] channel Channel index.
 * @param[in] first First vector.
 * @param[in] count Whole vector count.
 * @param[in] conversion Explicit permissions; default EXACT rejects precision loss.
 * @param[out] error Optional disjoint diagnostic.
 * @details PVPs must precede scaled samples. Factors are finite/nonzero. Divide in float64 under
 * nearest/ties-even, then convert once. Integer rounding and double-to-CF8 narrowing require
 * explicit permissions; no clipping. Validation/encoding finish before file writes. Request-local
 * encoded/PVP staging is proportional to this bounded selection, never the declared collection.
 */
CURF_API curf_status curf_cphd_write_signal_host(curf_cphd_writer* writer,
                                                 const DLTensor* samples,
                                                 const DLTensor* amp_sf,
                                                 int64_t channel,
                                                 int64_t first,
                                                 int64_t count,
                                                 curf_cphd_conversion conversion,
                                                 curf_error* error);

/**
 * @brief Verify complete coverage, close the temporary and atomically publish the destination.
 * @param[in,out] writer Incomplete coverage leaves it writable; I/O failure poisons it.
 * @param[out] error Optional disjoint diagnostic. Repeated successful finalize is a no-op.
 * @details Required support/PVP/signal regions must all be covered. EXCLUSIVE refuses an existing
 * destination even if another process creates it during writing. No fsync/crash-durability promise.
 */
CURF_API curf_status curf_cphd_writer_finalize(curf_cphd_writer* writer, curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_IO_CPHD_WRITER_H_

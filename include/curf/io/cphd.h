// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Optional CPHD 1.1.0 FX/TOA uncompressed inspection and synchronous bounded host
 * reads. */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_H_
#define CURF_INCLUDE_CURF_IO_CPHD_H_
#include <dlpack/dlpack.h>
#include <stdint.h>

#include "curf/error.h"
#include "curf/export.h"
#include "curf/io/cphd_metadata.h"
#include "curf/precision.h"
#ifdef __cplusplus
extern "C" {
#endif

/** @brief Opaque open-file resource. Never copy its ownership or close concurrently with use. */
typedef struct curf_cphd_file curf_cphd_file;

/** @brief Return the I/O DSO's contract fingerprint without accessing caller layouts or CUDA. */
CURF_API const char* curf_io_contract_digest(void);

/**
 * @brief Open a counted POSIX path and parse metadata without loading signal/PVP payloads.
 * @param[in] path Input filename bytes; embedded NUL is invalid. Copied before return.
 * @param[in] path_bytes Byte count, excluding any terminator.
 * @param[out] output Receives ownership only on success; previous value is unchanged on failure.
 * @param[out] error Optional disjoint caller diagnostic, cleared on success.
 * @return Status; unsupported profiles return NOT_SUPPORTED and malformed files return IO.
 */
CURF_API curf_status curf_cphd_open(const char* path,
                                    uint64_t path_bytes,
                                    curf_cphd_file** output,
                                    curf_error* error);

/**
 * @brief Close and consume/null a handle, including when native close reports failure.
 * Null handles are successful no-ops. Metadata views expire. Host uses must have completed.
 * @param[in,out] file Handle storage; close consumes and nulls it even when cleanup reports
 * failure.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_close(curf_cphd_file** file, curf_error* error);

/** @brief Borrow immutable file metadata; output is unchanged on failure.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] output Caller-owned metadata record; contained views borrow the open file.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_get_metadata(const curf_cphd_file* file,
                                            curf_cphd_metadata* output,
                                            curf_error* error);
/** @brief Borrow one channel's metadata by zero-based index; no payload reads.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] output Caller-owned metadata record; contained views borrow the open file.
 * @param[in] channel Zero-based index of the CPHD channel.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_get_channel(const curf_cphd_file* file,
                                           curf_cphd_channel_info* output,
                                           int64_t channel,
                                           curf_error* error);
/** @brief Borrow the native PVP schema; the file need not provide SAR geometry fields.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] output Caller-owned metadata record; contained views borrow the open file.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_get_pvp_schema(const curf_cphd_file* file,
                                              curf_cphd_pvp_schema* output,
                                              curf_error* error);
/** @brief Query checked raw signal and PVP byte counts for count complete vectors.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] signal_bytes Receives the checked stored signal byte count for the requested vectors.
 * @param[out] pvp_bytes Receives the checked native PVP byte count for the requested vectors.
 * @param[in] channel Zero-based index of the CPHD channel.
 * @param[in] count Number of complete vectors to read; zero selects a validated no-op.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_read_sizes(const curf_cphd_file* file,
                                          uint64_t* signal_bytes,
                                          uint64_t* pvp_bytes,
                                          int64_t channel,
                                          int64_t count,
                                          curf_error* error);
/**
 * @brief Read exact stored signal bytes into caller host storage, without scientific conversions.
 * Select [first,first+count) vectors and every stored sample. Count zero is a validated no-op.
 * Capacity is bytes; output may be partially written on I/O failure. No cursor is advanced.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] output Caller-owned result record; failure publication follows the contract above.
 * @param[in] capacity Writable capacity of output, in bytes.
 * @param[in] channel Zero-based index of the CPHD channel.
 * @param[in] first Zero-based index of the first vector in the selected channel.
 * @param[in] count Number of complete vectors to read; zero selects a validated no-op.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_read_stored_signal(const curf_cphd_file* file,
                                                  void* output,
                                                  uint64_t capacity,
                                                  int64_t channel,
                                                  int64_t first,
                                                  int64_t count,
                                                  curf_error* error);
/** @brief Read exact native PVP records with the same range/capacity/failure rules as signal.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] output Caller-owned result record; failure publication follows the contract above.
 * @param[in] capacity Writable capacity of output, in bytes.
 * @param[in] channel Zero-based index of the CPHD channel.
 * @param[in] first Zero-based index of the first vector in the selected channel.
 * @param[in] count Number of complete vectors to read; zero selects a validated no-op.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_read_pvp_records(const curf_cphd_file* file,
                                                void* output,
                                                uint64_t capacity,
                                                int64_t channel,
                                                int64_t first,
                                                int64_t count,
                                                curf_error* error);
/**
 * @brief Decode a native F8/I8/U8 scalar or homogeneous compound from caller-owned records.
 * CPU/pinned output dtype must match the declared native word type exactly. Scalar fields use
 * [vectors], compounds use [vectors,components]. Positive nonoverlapping strides are supported.
 * Inputs/output must be disjoint and remain valid through this synchronous call. The field and
 * record stride may come from a copied schema after closing its source file. No CUDA work.
 * @param[in] records Borrowed host buffer containing complete native PVP records.
 * @param[in] record_capacity Readable capacity of records, in bytes.
 * @param[in] field Native PVP field descriptor, including its format, offset and byte size.
 * @param[in] record_bytes Byte distance between successive native PVP records.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] vectors Number of complete source vectors/records; nonnegative.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_decode_pvp_field(const void* records,
                                                uint64_t record_capacity,
                                                const curf_cphd_pvp_field* field,
                                                uint64_t record_bytes,
                                                const DLTensor* output,
                                                int64_t vectors,
                                                curf_error* error);
/** @brief Read/decode a native field directly; field is a counted name and no cast is implicit.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] channel Zero-based index of the CPHD channel.
 * @param[in] first Zero-based index of the first vector in the selected channel.
 * @param[in] count Number of complete vectors to read; zero selects a validated no-op.
 * @param[in] field Counted schema key, including nested paths or escaped AddedPVP names.
 * @param[in] field_bytes Length of the field key in bytes, excluding any terminator.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_read_pvp_field(const curf_cphd_file* file,
                                              const DLTensor* output,
                                              int64_t channel,
                                              int64_t first,
                                              int64_t count,
                                              const char* field,
                                              uint64_t field_bytes,
                                              curf_error* error);

/**
 * @brief Borrowed output views for standard native CPHD SAR metadata; owns no storage.
 * @details Each null field is omitted. Non-null fields must have disjoint CPU/pinned payloads
 * and match the selected vector count. Descriptor/axis storage and this record must remain
 * readable and disjoint from writable payloads throughout the synchronous read.
 */
typedef struct curf_cphd_sar_metadata_outputs {
  const DLTensor* transmit_position_m;   ///< Float64 [count,3], native ECF X/Y/Z metres.
  const DLTensor* receive_position_m;    ///< Float64 [count,3], native ECF X/Y/Z metres.
  const DLTensor* reference_position_m;  ///< Float64 [count,3], native SRP ECF X/Y/Z metres.
  const DLTensor* frequency_origin_hz;   ///< Float64 [count], native FX-domain SC0 in hertz.
  const DLTensor* frequency_step_hz;     ///< Float64 [count], native FX-domain SCSS in hertz.
  const DLTensor* signal;                ///< Optional request: int64 [count], native SIGNAL values.
} curf_cphd_sar_metadata_outputs;

/**
 * @brief Read selected standard SAR PVP fields together using bounded request-local host staging.
 * @details Current file profile is CPHD 1.1.0 FX/TOA uncompressed. At least one output is required.
 * Positions must declare X=F8;Y=F8;Z=F8;, frequency fields F8, and SIGNAL I8. Missing requested
 * fields return NOT_SUPPORTED; malformed standard declarations return IO. SIGNAL is never
 * synthesized or used to discard vectors. All requested fields retain source vector order and
 * native precision. Supports the generic native decoder's positive, nonoverlapping host strides and
 * byte offsets. Validates all outputs, field declarations and their pairwise address-span overlap
 * before reading. A later read/decode failure can leave partial output; discard every output on
 * failure. Staging targets 1 MiB of complete records, growing to one record when larger, with a
 * hard 64 MiB record limit. Count zero validates the request without payload reads or staging. This
 * call performs no CUDA work or finite-value, sign, common-axis or midpoint conversion.
 * @param[in] file Borrowed open CPHD handle; do not close concurrently with this call.
 * @param[in] outputs Caller-owned borrowed output-view record; descriptors are read-only.
 * @param[in] channel Zero-based CPHD channel index, shared by every requested field.
 * @param[in] first First selected vector, shared by every requested field.
 * @param[in] count Number of consecutive vectors; nonnegative, bounded by the channel.
 * @param[out] error Optional disjoint per-call diagnostic, cleared on success.
 */
CURF_API curf_status curf_cphd_read_sar_metadata(const curf_cphd_file* file,
                                                 const curf_cphd_sar_metadata_outputs* outputs,
                                                 int64_t channel,
                                                 int64_t first,
                                                 int64_t count,
                                                 curf_error* error);

/** @brief Additional outputs for the native monostatic FX spotlight profile. */
typedef struct curf_cphd_spotlight_outputs {
  curf_cphd_sar_metadata_outputs sar;
  const DLTensor* tx_time_s;        ///< Float64 [count], collection-relative TxTime.
  const DLTensor* rx_time_s;        ///< Float64 [count], collection-relative RcvTime.
  const DLTensor* fx_min_hz;        ///< Float64 [count], inclusive FX1.
  const DLTensor* fx_max_hz;        ///< Float64 [count], inclusive FX2.
  const DLTensor* tx_velocity_mps;  ///< Float64 [count,3], ECF TxVel.
  const DLTensor* rx_velocity_mps;  ///< Float64 [count,3], ECF RcvVel.
} curf_cphd_spotlight_outputs;

/** @brief Collection facts. Strings borrow immutable storage from the open CPHD file. */
typedef struct curf_cphd_spotlight_metadata {
  curf_cphd_string collector, core_name, classification, collect_start;
  curf_cphd_string tx_polarization, rx_polarization;
  double srp_m[3];
  double collect_duration_s, collected_min_hz, collected_max_hz;
} curf_cphd_spotlight_metadata;

/** @brief Validate fixed-SRP spotlight and read all requested PVPs in one bounded pass.
 * Collection duration spans transmission and reception in all channels, independent of
 * the selected window. Endpoint PVP records may be read separately for this metadata.
 * As with the native SAR reader, discard tensor outputs after I/O failure.
 */
CURF_API curf_status curf_cphd_read_spotlight(const curf_cphd_file* file,
                                              const curf_cphd_spotlight_outputs* outputs,
                                              curf_cphd_spotlight_metadata* metadata,
                                              int64_t channel,
                                              int64_t first,
                                              int64_t count,
                                              curf_error* error);

/**
 * @brief Decode CF8 bytes into CPU/pinned complex64/128 [vectors,samples], dispatching by dtype.
 * Raw bytes, optional float64 [vectors] AmpSF and output must be disjoint. NONE requires null
 * AmpSF; AMP_SF requires matching factors. Finite factors are required; finite scaling overflow
 * fails and may leave partial numerical output. No conjugation or Fourier/domain conversion.
 * Output padding is untouched. Success means host completion; this call submits no CUDA work.
 * @param[in] stored Borrowed host buffer of stored big-endian signal bytes.
 * @param[in] capacity Readable capacity of stored, in bytes.
 * @param[in] amp_sf Float64 [vectors] host scale factors for AMP_SF; null for NONE.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] format Declared stored sample encoding; this profile supports CF8, CI4 and CI2.
 * @param[in] vectors Number of complete source vectors/records; nonnegative.
 * @param[in] samples Positive number of complex samples per vector.
 * @param[in] scaling Explicit amplitude policy: raw NONE or application of supplied AMP_SF.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_decode_signal_host(const void* stored,
                                                  uint64_t capacity,
                                                  const DLTensor* amp_sf,
                                                  const DLTensor* output,
                                                  curf_cphd_sample_format format,
                                                  int64_t vectors,
                                                  int64_t samples,
                                                  curf_cphd_amplitude_scaling scaling,
                                                  curf_error* error);
/**
 * @brief Read CF8 and matching declared AmpSF, then decode into the exact caller host view.
 * Uses request-local bounded staging and applies no SGN/geometry/sampling conversion. No CUDA.
 * @param[in] file Borrowed open CPHD handle; metadata views remain tied to its lifetime.
 * @param[out] output Caller-owned output payload; descriptor metadata is read-only.
 * @param[in] channel Zero-based index of the CPHD channel.
 * @param[in] first Zero-based index of the first vector in the selected channel.
 * @param[in] count Number of complete vectors to read; zero selects a validated no-op.
 * @param[out] error Optional disjoint per-call diagnostic.
 */
CURF_API curf_status curf_cphd_read_signal_host(const curf_cphd_file* file,
                                                const DLTensor* output,
                                                int64_t channel,
                                                int64_t first,
                                                int64_t count,
                                                curf_error* error);

/** @brief Borrow all ordered metadata entries, including standard sections and extensions.
 * @param[in] file Open file; entries and strings expire on close.
 * @param[out] entries Receives the immutable structured metadata array.
 * @param[out] count Receives the number of entries. Outputs must be disjoint.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_get_product_metadata(const curf_cphd_file* file,
                                                    const curf_cphd_metadata_entry** entries,
                                                    uint64_t* count,
                                                    curf_error* error);

/** @brief Inspect one native support array without loading its payload.
 * @param[in] file Open file.
 * @param[out] output Borrowed array identity and checked byte layout.
 * @param[in] index Zero-based support-array index.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_get_support_array(const curf_cphd_file* file,
                                                 curf_cphd_support_info* output,
                                                 uint64_t index,
                                                 curf_error* error);

/** @brief Query the number of support arrays, including zero.
 * @param[in] file Open file.
 * @param[out] count Receives the support-array count.
 * @param[out] error Optional disjoint diagnostic.
 */
CURF_API curf_status curf_cphd_support_array_count(const curf_cphd_file* file,
                                                   uint64_t* count,
                                                   curf_error* error);

/** @brief Read native support-array bytes for a bounded interval of whole rows synchronously.
 * @param[in] file Open file.
 * @param[out] output Caller host storage; remains unchanged for validation failures.
 * @param[in] capacity Available output bytes.
 * @param[in] index Support-array index.
 * @param[in] first First row, inclusive.
 * @param[in] count Number of rows; zero is a validated no-op.
 * @param[out] error Optional disjoint diagnostic. I/O failure can leave a written prefix.
 */
CURF_API curf_status curf_cphd_read_support_array(const curf_cphd_file* file,
                                                  void* output,
                                                  uint64_t capacity,
                                                  uint64_t index,
                                                  uint64_t first,
                                                  uint64_t count,
                                                  curf_error* error);

/** @brief Query worst-case staging for a bounded device read without initializing CUDA.
 * @param[in] file Open file.
 * @param[out] output Receives request byte counts; unchanged on failure.
 * @param[in] channel Channel index.
 * @param[in] count Number of whole vectors.
 * @param[in] precision Sample component width, 32 or 64.
 * @param[out] error Optional disjoint diagnostic.
 * @details Reports encoded scratch even when compact CF8 can avoid it. Host staging includes
 * eight-byte alignment before factors. Does not query current retained capacities.
 */
CURF_API curf_status curf_cphd_signal_read_requirements(const curf_cphd_file* file,
                                                        curf_cphd_read_requirements* output,
                                                        int64_t channel,
                                                        int64_t count,
                                                        curf_precision precision,
                                                        curf_error* error);

/** @brief Encode one native homogeneous F8/I8/U8 PVP field without changing other bytes.
 * @param[in] values Host/pinned native values, with the field's exact dtype and shape.
 * @param[in] field Field placement and format.
 * @param[out] records Caller-owned complete record storage, disjoint from input.
 * @param[in] capacity Available record bytes.
 * @param[in] record_bytes Positive record stride in bytes, divisible by eight.
 * @param[in] vectors Number of records.
 * @param[out] error Optional disjoint diagnostic. Validation precedes output writes.
 */
CURF_API curf_status curf_cphd_encode_pvp_field(const DLTensor* values,
                                                const curf_cphd_pvp_field* field,
                                                void* records,
                                                uint64_t capacity,
                                                uint64_t record_bytes,
                                                int64_t vectors,
                                                curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_IO_CPHD_H_

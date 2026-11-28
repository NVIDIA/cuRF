// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Borrowed CPHD inspection values, independent of CUDA and XML libraries.
 */
#ifndef CURF_INCLUDE_CURF_IO_CPHD_METADATA_H_
#define CURF_INCLUDE_CURF_IO_CPHD_METADATA_H_
#include <stdint.h>

/** @brief Borrow immutable bytes through the open file's lifetime; not necessarily terminated. */
typedef struct curf_cphd_string {
  const char* data;
  uint64_t size;
} curf_cphd_string;

/** @brief Standard stored sample encoding, in bytes per complete complex sample. */
typedef uint32_t curf_cphd_sample_format;
#define CURF_CPHD_CF8 UINT32_C(8)
#define CURF_CPHD_CI4 UINT32_C(4)
#define CURF_CPHD_CI2 UINT32_C(2)

/** @brief Native stored sample domain; metadata does not perform domain conversion. */
typedef uint32_t curf_cphd_sample_domain;
#define CURF_CPHD_FX UINT32_C(1)
#define CURF_CPHD_TOA UINT32_C(2)

/** @brief Explicit decoder scaling policy; file-aware reads always honor declared AmpSF. */
typedef uint32_t curf_cphd_amplitude_scaling;
#define CURF_CPHD_SCALING_NONE UINT32_C(0)
#define CURF_CPHD_SCALING_AMP_SF UINT32_C(1)

/** @brief A field's native placement and format; unknown numeric formats remain inspectable. */
typedef struct curf_cphd_pvp_field {
  curf_cphd_string name;
  curf_cphd_string format;
  uint64_t offset_bytes;
  uint64_t size_bytes;
} curf_cphd_pvp_field;

/** @brief Immutable borrowed PVP schema; copy strings and fields before closing the file. */
typedef struct curf_cphd_pvp_schema {
  uint64_t record_bytes;
  uint64_t field_count;
  const curf_cphd_pvp_field* fields;
} curf_cphd_pvp_schema;

/** @brief File metadata snapshot. XML is preserved for inspection, not a parser object. */
typedef struct curf_cphd_metadata {
  curf_cphd_string version;
  curf_cphd_string xml;
  curf_cphd_sample_format sample_format;
  curf_cphd_sample_domain sample_domain;
  int32_t fourier_sign;
  uint32_t has_amp_sf;
  uint64_t channel_count;
} curf_cphd_metadata;

/** @brief One channel's declared extents and offsets relative to their respective blocks. */
typedef struct curf_cphd_channel_info {
  curf_cphd_string identifier;
  int64_t vectors;
  int64_t samples;
  uint64_t signal_byte_offset;
  uint64_t pvp_byte_offset;
} curf_cphd_channel_info;

/** @brief One support array's native byte layout; offsets are relative to the support block. */
typedef struct curf_cphd_support_info {
  curf_cphd_string identifier;
  uint64_t rows;
  uint64_t columns;
  uint64_t bytes_per_element;
  uint64_t byte_offset;
} curf_cphd_support_info;

/** @brief Structured metadata entry kinds. Attributes and text retain their native spelling. */
typedef uint32_t curf_cphd_metadata_kind;
#define CURF_CPHD_METADATA_ELEMENT UINT32_C(0)
#define CURF_CPHD_METADATA_ATTRIBUTE UINT32_C(1)
#define CURF_CPHD_METADATA_TEXT UINT32_C(2)
#define CURF_CPHD_METADATA_COMMENT UINT32_C(3)
/** @brief Additional non-layout ASCII header key/value, parent index zero; not an XML child. */
#define CURF_CPHD_METADATA_HEADER UINT32_C(4)
#define CURF_CPHD_METADATA_ROOT UINT64_MAX

/**
 * @brief Ordered metadata entry; parent is an earlier element index, or ROOT for the root.
 * Names retain namespace prefixes and declarations. Element values are empty; text is explicit.
 * Strings and this array are borrowed through file lifetime, or through writer creation for input.
 * No XML parser objects or scientific defaults cross the boundary.
 */
typedef struct curf_cphd_metadata_entry {
  uint64_t parent;
  curf_cphd_metadata_kind kind;
  curf_cphd_string name;
  curf_cphd_string value;
} curf_cphd_metadata_entry;

/**
 * @brief Per-request staging estimates, excluding allocator bookkeeping and existing capacity.
 * Private buffers retain their peak capacities until close; actual retained capacity may therefore
 * exceed the current request. Decoded output bytes are caller-owned and excluded from staging.
 */
typedef struct curf_cphd_read_requirements {
  uint64_t stored_signal_bytes;
  uint64_t pvp_bytes;
  uint64_t output_bytes;
  uint64_t pinned_host_bytes;
  uint64_t encoded_device_bytes;
  uint64_t scale_device_bytes;
} curf_cphd_read_requirements;

#endif  // CURF_INCLUDE_CURF_IO_CPHD_METADATA_H_

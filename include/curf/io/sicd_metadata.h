// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Host-only SICD metadata, profile identifiers, and geometry.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_METADATA_H_
#define CURF_INCLUDE_CURF_IO_SICD_METADATA_H_

#include <stdint.h>

#include "curf/coordinates/grid.h"
#include "curf/error.h"
#include "curf/export.h"

typedef struct curf_sicd_file curf_sicd_file;
typedef struct curf_sicd_writer curf_sicd_writer;
typedef struct curf_sicd_metadata curf_sicd_metadata;

typedef uint32_t curf_sicd_profile;
#define CURF_SICD_MONOSTATIC_1_3 UINT32_C(1)
#define CURF_SICD_MONOSTATIC_1_4 UINT32_C(2)
#define CURF_SICD_BISTATIC_1_4 UINT32_C(3)

typedef uint32_t curf_sicd_grid_type;
#define CURF_SICD_RGAZIM UINT32_C(1)
#define CURF_SICD_RGZERO UINT32_C(2)
#define CURF_SICD_XRGYCR UINT32_C(3)
#define CURF_SICD_XCTYAT UINT32_C(4)
#define CURF_SICD_PLANE UINT32_C(5)

typedef uint32_t curf_sicd_image_plane;
#define CURF_SICD_IMAGE_PLANE_OTHER UINT32_C(1)
#define CURF_SICD_IMAGE_PLANE_GROUND UINT32_C(2)
#define CURF_SICD_IMAGE_PLANE_SLANT UINT32_C(3)

typedef uint32_t curf_sicd_metadata_kind;
#define CURF_SICD_ELEMENT UINT32_C(0)
#define CURF_SICD_ATTRIBUTE UINT32_C(1)
#define CURF_SICD_TEXT UINT32_C(2)
#define CURF_SICD_COMMENT UINT32_C(3)
#define CURF_SICD_FILE_FIELD UINT32_C(4)
#define CURF_SICD_IMAGE_FIELD UINT32_C(5)
#define CURF_SICD_DES_FIELD UINT32_C(6)
#define CURF_SICD_ROOT UINT64_MAX

typedef struct curf_sicd_string {
  const char* data;
  uint64_t size;
} curf_sicd_string;

typedef struct curf_sicd_entry {
  uint64_t parent;
  curf_sicd_metadata_kind kind;
  curf_sicd_string name, value;
} curf_sicd_entry;

typedef struct curf_sicd_window {
  int64_t row, column, rows, columns;
} curf_sicd_window;

typedef struct curf_sicd_grid {
  curf_sicd_grid_type grid_type;
  curf_sicd_image_plane image_plane;
  int64_t full_rows, full_columns, scp_row, scp_column;
  double scp_ecef_m[3], row_unit_ecef[3], column_unit_ecef[3];
  double row_spacing_m, column_spacing_m;
} curf_sicd_grid;

typedef struct curf_sicd_info {
  curf_sicd_profile profile;
  int64_t first_row, first_column, rows, columns;
  curf_sicd_grid grid;
} curf_sicd_info;

typedef struct curf_sicd_corner {
  double latitude_deg, longitude_deg;
} curf_sicd_corner;

typedef uint32_t curf_sicd_write_conversion;
#define CURF_SICD_NATIVE_WRITE UINT32_C(0)
#define CURF_SICD_NARROW_WRITE UINT32_C(1)

typedef uint32_t curf_sicd_create_mode;
#define CURF_SICD_EXCLUSIVE UINT32_C(0)
#define CURF_SICD_REPLACE UINT32_C(1)

typedef struct curf_sicd_writer_status {
  uint64_t pending_pixels, coverage_intervals, coverage_bytes, coverage_limit_bytes;
  uint32_t finalized, poisoned;
} curf_sicd_writer_status;

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Return the checked SICD SDK fingerprint without inspecting any caller layout. */
CURF_API const char* curf_sicd_contract_digest(void);

/** @brief Copy structured entries into an owned SICD metadata object. Publish only on success. */
CURF_API curf_status curf_sicd_metadata_create(const curf_sicd_entry* entries,
                                               uint64_t count,
                                               curf_sicd_metadata** out,
                                               curf_error* error);
/** @brief Destroy and clear an owned metadata handle. File-borrowed metadata belongs to the file.
 */
CURF_API void curf_sicd_metadata_destroy(curf_sicd_metadata** metadata);
/** @brief Inspect the stored extent and original full-image geometry. */
CURF_API curf_status curf_sicd_metadata_get_info(const curf_sicd_metadata* metadata,
                                                 curf_sicd_info* out,
                                                 curf_error* error);
/** @brief Borrow immutable metadata records and counted strings through metadata lifetime. */
CURF_API curf_status curf_sicd_metadata_get_entries(const curf_sicd_metadata* metadata,
                                                    const curf_sicd_entry** entries,
                                                    uint64_t* count,
                                                    curf_error* error);
/** @brief Return the stored affine WGS84 ECEF lattice in metres for a PLANE grid. */
CURF_API curf_status curf_sicd_metadata_to_image_grid(const curf_sicd_metadata* metadata,
                                                      curf_image_grid* out,
                                                      curf_error* error);
/** @brief Derive SICD PLANE geometry and four geographic corners in decimal degrees. */
CURF_API curf_status curf_sicd_grid_from_image_grid(const curf_image_grid* grid,
                                                    curf_sicd_grid* out,
                                                    curf_sicd_corner corners[4],
                                                    int64_t scp_row,
                                                    int64_t scp_column,
                                                    curf_error* error);
/** @brief Query sizes with empty buffers or copy into disjoint caller-owned entry and string
 * arrays. */
CURF_API curf_status curf_sicd_metadata_copy(const curf_sicd_metadata* metadata,
                                             curf_sicd_entry* entries,
                                             uint64_t entry_capacity,
                                             char* strings,
                                             uint64_t string_capacity,
                                             uint64_t* entry_count,
                                             uint64_t* string_bytes,
                                             curf_error* error);
/** @brief Create metadata for a stored-image crop with caller-supplied corners in decimal degrees.
 */
CURF_API curf_status curf_sicd_metadata_crop(const curf_sicd_metadata* metadata,
                                             curf_sicd_window window,
                                             const curf_sicd_corner corners[4],
                                             curf_sicd_metadata** out,
                                             curf_error* error);

#ifdef __cplusplus
}
#endif

#endif  // CURF_INCLUDE_CURF_IO_SICD_METADATA_H_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief Checked monostatic SICD 1.3.0 slant-plane metadata authoring.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_SLANT_PLANE_H_
#define CURF_INCLUDE_CURF_IO_SICD_SLANT_PLANE_H_

#include "curf/io/sicd_metadata.h"

struct curf_sar_slant_plane_geometry;

/** @brief Source collection facts. The processed extents live in the resolved geometry. */
typedef struct curf_sicd_slant_plane_collection {
  curf_sicd_string collector, core_name, classification, collect_start;
  curf_sicd_string tx_polarization, rx_polarization;
  double duration_s, collected_min_hz, collected_max_hz;
} curf_sicd_slant_plane_collection;

/** @brief NITF provenance and the height used to project image corners. */
typedef struct curf_sicd_slant_plane_provenance {
  curf_sicd_string nitf_station;
  curf_sicd_string nitf_file_timestamp;  ///< UTC YYYYMMDDhhmmss. Empty uses current UTC.
  curf_sicd_string nitf_classification, processing;
  const double* corner_height_m;  ///< Null uses the geometry's SCP height.
} curf_sicd_slant_plane_provenance;

#ifdef __cplusplus
extern "C" {
#endif

/** @brief Create checked metadata for pixels formed and carrier-centred on the supplied grid.
 * Derives NITF IDATIM from the collection start, normalized to UTC. The application
 * is responsible for matching the NITF marking to the SICD collection classification.
 * Input records and strings are borrowed during this synchronous call. The resulting metadata
 * is independent of input storage. On failure leaves out unchanged.
 */
CURF_API curf_status
curf_sicd_metadata_create_slant_plane(const struct curf_sar_slant_plane_geometry* geometry,
                                      const curf_sicd_slant_plane_collection* collection,
                                      const curf_sicd_slant_plane_provenance* provenance,
                                      curf_sicd_metadata** out,
                                      curf_error* error);

#ifdef __cplusplus
}
#endif
#endif  // CURF_INCLUDE_CURF_IO_SICD_SLANT_PLANE_H_

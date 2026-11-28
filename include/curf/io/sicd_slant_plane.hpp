// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/**
 * @file
 * @brief C++ ownership wrapper for checked SICD slant-plane authoring.
 */
#ifndef CURF_INCLUDE_CURF_IO_SICD_SLANT_PLANE_HPP_
#define CURF_INCLUDE_CURF_IO_SICD_SLANT_PLANE_HPP_

#include <optional>
#include <string_view>

#include "curf/io/sicd_metadata.hpp"
#include "curf/io/sicd_slant_plane.h"

namespace curf::io::sicd {
  struct SlantPlaneCollection {
    std::string_view collector, core_name, classification, collect_start;
    std::string_view tx_polarization, rx_polarization;
    double duration_s, collected_min_hz, collected_max_hz;
  };

  struct SlantPlaneProvenance {
    std::string_view nitf_station, nitf_classification, processing;
    std::string_view nitf_file_timestamp{};
    std::optional<double> corner_height_m{};
  };

  /// @brief Author checked monostatic slant-plane metadata using the resolved processed extents.
  inline Metadata make_slant_plane_metadata(const curf_sar_slant_plane_geometry& geometry,
                                            const SlantPlaneCollection& collection,
                                            const SlantPlaneProvenance& provenance) {
    detail::check_sicd_contract();
    curf_sicd_metadata* out = nullptr;
    curf_error error = CURF_ERROR_INIT;
    const auto field = [](std::string_view value) -> curf_sicd_string {
      return {value.data(), value.size()};
    };
    const curf_sicd_slant_plane_collection source{field(collection.collector),
                                                  field(collection.core_name),
                                                  field(collection.classification),
                                                  field(collection.collect_start),
                                                  field(collection.tx_polarization),
                                                  field(collection.rx_polarization),
                                                  collection.duration_s,
                                                  collection.collected_min_hz,
                                                  collection.collected_max_hz};
    const curf_sicd_slant_plane_provenance publication{
        field(provenance.nitf_station),
        field(provenance.nitf_file_timestamp),
        field(provenance.nitf_classification),
        field(provenance.processing),
        provenance.corner_height_m ? &*provenance.corner_height_m : nullptr};
    detail::checked(
        curf_sicd_metadata_create_slant_plane(&geometry, &source, &publication, &out, &error),
        error);
    return Metadata::adopt(out);
  }
}  // namespace curf::io::sicd
#endif  // CURF_INCLUDE_CURF_IO_SICD_SLANT_PLANE_HPP_

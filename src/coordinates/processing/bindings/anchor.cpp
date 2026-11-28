// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/anchor.h"

#include <cmath>

#include "common/processing/diagnostics.hpp"
#include "curf/error.h"

namespace {

  // Static messages and nonthrowing checks keep both success and failure allocation-free.
  const char* invalid_anchor_reason(const curf_geodetic_anchor* anchor) noexcept {
    if (anchor == nullptr) {
      return "Geodetic anchor record is null";
    }
    if (!std::isfinite(anchor->latitude_deg) || anchor->latitude_deg < -90 ||
        anchor->latitude_deg > 90) {
      return "Geodetic anchor latitude_deg must be finite in [-90,90]";
    }
    if (!std::isfinite(anchor->longitude_deg) || anchor->longitude_deg < -180 ||
        anchor->longitude_deg > 180) {
      return "Geodetic anchor longitude_deg must be finite in [-180,180]";
    }
    if (!std::isfinite(anchor->ellipsoid_height_m)) {
      return "Geodetic anchor ellipsoid_height_m must be finite";
    }
    return nullptr;
  }

}  // namespace

/// @brief Validate angular domains and finite ellipsoidal height without normalization.
extern "C" curf_status curf_geodetic_anchor_validate(const curf_geodetic_anchor* anchor,
                                                     curf_error* error) {
  if (const auto* reason = invalid_anchor_reason(anchor); reason != nullptr) {
    curf::detail::write_error(error,
                              CURF_ERROR_DOMAIN_NONE,
                              0,
                              "curf_geodetic_anchor_validate",
                              reason);
    return CURF_ERROR_INVALID_ARGUMENT;
  }
  curf::detail::clear_error(error);
  return CURF_SUCCESS;
}

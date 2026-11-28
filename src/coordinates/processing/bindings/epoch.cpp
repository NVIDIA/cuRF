// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/epoch.h"

#include <cmath>

#include "common/processing/diagnostics.hpp"
#include "coordinates/processing/bindings/gregorian_calendar.hpp"
#include "curf/error.h"

namespace {

  // Static messages and nonthrowing checks keep both success and failure allocation-free.
  const char* invalid_epoch_reason(const curf_frame_epoch* epoch) noexcept {
    if (epoch == nullptr) {
      return "Epoch record is null";
    }
    if (epoch->time_scale != CURF_TIME_SCALE_UTC && epoch->time_scale != CURF_TIME_SCALE_TAI) {
      return "Epoch time scale must be UTC or TAI";
    }
    if (epoch->reference_year < 1) {
      return "Epoch reference year must be positive";
    }
    if (!curf::detail::gregorian_date_fields_match(epoch->reference_year,
                                                   epoch->reference_month,
                                                   epoch->reference_day)) {
      return "Epoch reference date is outside the Gregorian calendar profile";
    }
    if (epoch->reference_hour > 23 || epoch->reference_minute > 59) {
      return "Epoch reference hour or minute is out of range";
    }
    if (epoch->reference_second > 59 &&
        !(epoch->reference_second == 60 && epoch->time_scale == CURF_TIME_SCALE_UTC &&
          epoch->reference_hour == 23 && epoch->reference_minute == 59 &&
          epoch->reference_day ==
              curf::detail::gregorian_month_days(epoch->reference_year, epoch->reference_month))) {
      return "Epoch reference second is not structurally admissible";
    }
    if (!std::isfinite(epoch->reference_fractional_second) ||
        epoch->reference_fractional_second < 0 || epoch->reference_fractional_second >= 1) {
      return "Epoch reference fractional second must be finite in [0,1)";
    }
    if (!std::isfinite(epoch->elapsed_seconds)) {
      return "Epoch elapsed seconds must be finite";
    }
    return nullptr;
  }

}  // namespace

/// @brief Check calendar/scale structure while retaining possible native UTC leap-second labels.
extern "C" curf_status curf_frame_epoch_validate(const curf_frame_epoch* epoch, curf_error* error) {
  if (const auto* reason = invalid_epoch_reason(epoch); reason != nullptr) {
    curf::detail::write_error(error,
                              CURF_ERROR_DOMAIN_NONE,
                              0,
                              "curf_frame_epoch_validate",
                              reason);
    return CURF_ERROR_INVALID_ARGUMENT;
  }
  curf::detail::clear_error(error);
  return CURF_SUCCESS;
}

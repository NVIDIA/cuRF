// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <float.h>
#include <limits.h>
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/coordinates/epoch.h"
#include "curf/error.h"

static int check(const curf_frame_epoch* epoch, curf_status expected) {
  unsigned char original[sizeof(curf_frame_epoch)];
  curf_error diagnostic;
  const curf_error cleared = CURF_ERROR_INIT;
  if (epoch != NULL) {
    memcpy(original, epoch, sizeof(original));
  }
  memset(&diagnostic, 0xa5, sizeof(diagnostic));
  if (curf_frame_epoch_validate(epoch, &diagnostic) != expected ||
      curf_frame_epoch_validate(epoch, NULL) != expected ||
      (epoch != NULL && memcmp(original, epoch, sizeof(original)) != 0)) {
    return 0;
  }
  if (expected == CURF_SUCCESS) {
    return memcmp(&diagnostic, &cleared, sizeof(diagnostic)) == 0;
  }
  return diagnostic.domain == CURF_ERROR_DOMAIN_NONE && diagnostic.native_code == 0 &&
         diagnostic.flags == 0 && strcmp(diagnostic.operation, "curf_frame_epoch_validate") == 0 &&
         diagnostic.message[0] != '\0' &&
         memchr(diagnostic.message, 0, sizeof(diagnostic.message)) != NULL;
}

int main(void) {
  const char* digest = curf_contract_digest();
  if (digest == NULL || strcmp(digest, CURF_CONTRACT_DIGEST) != 0) {
    return 1;
  }
  const curf_frame_epoch baseline = {CURF_TIME_SCALE_UTC, 2026, 11, 30, 23, 59, 60, 0.5, -1};
  curf_frame_epoch epoch = baseline;
  if (!check(NULL, CURF_ERROR_INVALID_ARGUMENT) || !check(&epoch, CURF_SUCCESS)) {
    return 1;
  }
  // An unannounced/nonhistorical second-60 label remains structurally admissible.
  const int32_t years[] = {INT32_MIN, -1, 0, 1, 1900, 2000, 2100, 10000, INT32_MAX};
  for (size_t index = 0; index < sizeof(years) / sizeof(years[0]); ++index) {
    epoch = baseline;
    epoch.reference_year = years[index];
    if (!check(&epoch, years[index] > 0 ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT)) {
      return 1;
    }
  }
  const uint32_t scales[] = {0, CURF_TIME_SCALE_UTC, CURF_TIME_SCALE_TAI, 3, UINT32_MAX};
  for (size_t index = 0; index < sizeof(scales) / sizeof(scales[0]); ++index) {
    epoch = baseline;
    epoch.time_scale = scales[index];
    epoch.reference_second = 59;
    const int valid = scales[index] == CURF_TIME_SCALE_UTC || scales[index] == CURF_TIME_SCALE_TAI;
    if (!check(&epoch, valid ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT)) {
      return 1;
    }
    epoch.reference_second = 60;
    if (!check(&epoch,
               scales[index] == CURF_TIME_SCALE_UTC ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT)) {
      return 1;
    }
  }
  // Boundary mutations of every unsigned calendar/time field.
  const uint32_t values[] = {0, 1, 12, 13, 23, 24, 29, 30, 31, 59, 60, 61, UINT32_MAX};
  for (size_t index = 0; index < sizeof(values) / sizeof(values[0]); ++index) {
    const uint32_t value = values[index];
    for (int field = 0; field < 5; ++field) {
      epoch = baseline;
      epoch.reference_second = 59;
      int valid = 0;
      switch (field) {
        case 0:
          epoch.reference_month = value;
          epoch.reference_day = 1;
          valid = value >= 1 && value <= 12;
          break;
        case 1:
          epoch.reference_day = value;
          valid = value >= 1 && value <= 30;
          break;
        case 2:
          epoch.reference_hour = value;
          valid = value <= 23;
          break;
        case 3:
          epoch.reference_minute = value;
          valid = value <= 59;
          break;
        default:
          epoch.reference_second = value;
          valid = value <= 60;
          break;
      }
      if (!check(&epoch, valid ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT)) {
        return 1;
      }
    }
  }
  for (int field = 0; field < 3; ++field) {
    epoch = baseline;
    if (field == 0) {
      epoch.reference_day = 29;
    } else if (field == 1) {
      epoch.reference_hour = 22;
    } else {
      epoch.reference_minute = 58;
    }
    if (!check(&epoch, CURF_ERROR_INVALID_ARGUMENT)) {
      return 1;
    }
  }
  const double fractions[] = {-INFINITY,
                              -DBL_MAX,
                              -DBL_TRUE_MIN,
                              -0.0,
                              0.0,
                              DBL_TRUE_MIN,
                              0.5,
                              0x1.fffffffffffffp-1,
                              1,
                              DBL_MAX,
                              INFINITY,
                              NAN};
  for (size_t index = 0; index < sizeof(fractions) / sizeof(fractions[0]); ++index) {
    epoch = baseline;
    epoch.reference_fractional_second = fractions[index];
    const int valid = isfinite(fractions[index]) && fractions[index] >= 0 && fractions[index] < 1;
    if (!check(&epoch, valid ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT)) {
      return 1;
    }
    epoch = baseline;
    epoch.elapsed_seconds = fractions[index];
    if (!check(&epoch, isfinite(fractions[index]) ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT)) {
      return 1;
    }
  }
  puts("C epoch boundaries, diagnostics and byte-preservation checks passed");
  return 0;
}

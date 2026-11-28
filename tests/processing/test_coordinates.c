// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/coordinates/frame.h"
#include "curf/coordinates/grid.h"

int curf_test_coordinates_c(void) {
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) return 0;
  curf_coordinate_frame frame = {0};
  frame.ellipsoid = CURF_ELLIPSOID_WGS84;
  frame.anchor.latitude_deg = NAN;
  frame.epoch.reference_fractional_second = NAN;
  for (uint32_t kind = 0; kind <= 5; ++kind)
    for (uint32_t flags = 0; flags < 8; ++flags) {
      frame.frame_type = kind;
      frame.flags = flags;
      const int valid = kind >= 1 && kind <= 4 && flags == 0;
      unsigned char copy[sizeof(frame)];
      memcpy(copy, &frame, sizeof(frame));
      curf_error error = CURF_ERROR_INIT;
      if ((curf_coordinate_frame_validate(&frame, &error) == CURF_SUCCESS) != valid ||
          memcmp(copy, &frame, sizeof(frame)) != 0)
        return 0;
      if (!valid && (error.domain != 0 || error.native_code != 0 ||
                     strcmp(error.operation, "curf_coordinate_frame_validate") != 0))
        return 0;
    }
  frame.frame_type = 4;
  frame.flags = 0;
  curf_image_grid grid = {0};
  grid.frame = frame;
  grid.rows = 3;
  grid.columns = 5;
  grid.row_step_m[1] = 2;
  grid.column_step_m[0] = 1;
  grid.column_step_m[1] = 0.25;
  if (curf_image_grid_validate(&grid, NULL) != CURF_SUCCESS) return 0;
  grid.column_step_m[0] = 0;
  if (curf_image_grid_validate(&grid, NULL) != CURF_ERROR_INVALID_ARGUMENT) return 0;
  grid.column_step_m[0] = 1;
  for (int exponent = -900; exponent <= 900; exponent += 900) {
    const double scale = ldexp(1, exponent);
    grid.row_step_m[0] = 0.7 * scale;
    grid.row_step_m[1] = 0.1 * scale;
    grid.column_step_m[0] = 3 * grid.row_step_m[0];
    grid.column_step_m[1] = 3 * grid.row_step_m[1];
    grid.column_step_m[2] = 0;
    if (curf_image_grid_validate(&grid, NULL) != CURF_ERROR_INVALID_ARGUMENT) return 0;
    grid.column_step_m[2] = 1e-15 * scale;
    if (curf_image_grid_validate(&grid, NULL) != CURF_ERROR_INVALID_ARGUMENT) return 0;
    grid.column_step_m[2] = 1e-10 * scale;
    if (curf_image_grid_validate(&grid, NULL) != CURF_SUCCESS) return 0;
  }
  grid.rows = INT64_MAX;
  if (curf_image_grid_validate(&grid, NULL) != CURF_ERROR_INVALID_ARGUMENT) return 0;
  if (curf_coordinate_frame_validate(NULL, NULL) != CURF_ERROR_INVALID_ARGUMENT ||
      curf_image_grid_validate(NULL, NULL) != CURF_ERROR_INVALID_ARGUMENT)
    return 0;
  return 1;
}

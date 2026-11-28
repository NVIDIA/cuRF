// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/transform.h"

#include <string.h>

#include "curf/abi.h"

/** @brief Exercise the C-only anchor, transform and caller-owned output boundary. */
int curf_test_transform_c(void) {
  curf_ecef_enu_transform t;
  curf_geodetic_anchor anchor = {0, 0, 0};
  double input[3] = {6378138, 2, 3}, output[3] = {0, 0, 0};
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) return 1;
  if (curf_ecef_enu_from_anchor(&t, &anchor, NULL, NULL) != CURF_SUCCESS) return 2;
  if (curf_transform_position(&t, input, output, CURF_TRANSFORM_ECEF_TO_ENU, NULL) != CURF_SUCCESS)
    return 3;
  if (output[0] != 2 || output[1] != 3 || output[2] != 1) return 4;
  {
    curf_cartesian_frame ecef, ned;
    curf_cartesian_transform cartesian;
    if (curf_cartesian_frame_from_anchor(&ecef, CURF_COORDINATE_FRAME_ECEF, NULL, NULL, NULL) !=
            CURF_SUCCESS ||
        curf_cartesian_frame_from_anchor(&ned, CURF_COORDINATE_FRAME_NED, &anchor, NULL, NULL) !=
            CURF_SUCCESS ||
        curf_cartesian_transform_create(&cartesian, &ecef, &ned, NULL) != CURF_SUCCESS ||
        curf_cartesian_transform_position(&cartesian, input, output, NULL) != CURF_SUCCESS)
      return 5;
    return output[0] == 3 && output[1] == 2 && output[2] == -1 ? 0 : 6;
  }
}

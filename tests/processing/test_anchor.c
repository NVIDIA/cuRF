// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <float.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/coordinates/anchor.h"
#include "curf/error.h"
#include "tests/processing/anchor_cases.h"

static int check(const curf_geodetic_anchor* anchor, curf_status expected, const char* field) {
  unsigned char original[sizeof(curf_geodetic_anchor)];
  curf_error diagnostic;
  const curf_error cleared = CURF_ERROR_INIT;
  if (anchor != NULL) {
    memcpy(original, anchor, sizeof(original));
  }
  memset(&diagnostic, 0xa5, sizeof(diagnostic));
  if (curf_geodetic_anchor_validate(anchor, &diagnostic) != expected ||
      curf_geodetic_anchor_validate(anchor, NULL) != expected ||
      (anchor != NULL && memcmp(original, anchor, sizeof(original)) != 0)) {
    return 0;
  }
  if (expected == CURF_SUCCESS) {
    return memcmp(&diagnostic, &cleared, sizeof(diagnostic)) == 0;
  }
  return diagnostic.domain == CURF_ERROR_DOMAIN_NONE && diagnostic.native_code == 0 &&
         diagnostic.flags == 0 &&
         strcmp(diagnostic.operation, "curf_geodetic_anchor_validate") == 0 &&
         diagnostic.message[0] != '\0' &&
         diagnostic.message[sizeof(diagnostic.message) - 1] == '\0' &&
         (field == NULL || strstr(diagnostic.message, field) != NULL);
}

int main(void) {
  const char* digest = curf_contract_digest();
  if (digest == NULL || strcmp(digest, CURF_CONTRACT_DIGEST) != 0 ||
      !check(NULL, CURF_ERROR_INVALID_ARGUMENT, NULL)) {
    return 1;
  }
  const char* fields[] = {"latitude_deg", "longitude_deg", "ellipsoid_height_m"};
  const size_t count = sizeof(curf_test_anchor_cases) / sizeof(curf_test_anchor_cases[0]);
  for (size_t index = 0; index < count; ++index) {
    for (unsigned int field = 0; field < 3; ++field) {
      curf_geodetic_anchor anchor = {37.25, -122.5, -12.5};
      const double value = curf_test_anchor_cases[index].value;
      if (field == 0) {
        anchor.latitude_deg = value;
      } else if (field == 1) {
        anchor.longitude_deg = value;
      } else {
        anchor.ellipsoid_height_m = value;
      }
      const int accepted = (curf_test_anchor_cases[index].valid_field_mask & (1u << field)) != 0;
      if (!check(&anchor, accepted ? CURF_SUCCESS : CURF_ERROR_INVALID_ARGUMENT, fields[field])) {
        fprintf(stderr, "Anchor case %zu, field %s failed\n", index, fields[field]);
        return 1;
      }
    }
  }
  // Distinct endpoint encodings are admissible and remain unchanged; no wrapping occurs.
  const curf_geodetic_anchor endpoints[] = {{90, 180, DBL_MAX},
                                            {-90, -180, -DBL_MAX},
                                            {-0.0, -0.0, -0.0},
                                            {DBL_TRUE_MIN, -DBL_TRUE_MIN, DBL_TRUE_MIN}};
  for (size_t index = 0; index < sizeof(endpoints) / sizeof(endpoints[0]); ++index) {
    if (!check(&endpoints[index], CURF_SUCCESS, NULL)) {
      return 1;
    }
  }
  printf("C anchor: %zu field cases, endpoints, nulls, diagnostics and preservation passed\n",
         count * 3);
  return 0;
}

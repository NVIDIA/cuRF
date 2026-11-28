// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <dlpack/dlpack.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/error.h"
#include "curf/precision.h"
#include "tests/processing/error_boundary_probe.h"

_Static_assert(sizeof(curf_status) == 4 && (curf_status)-1 < 0, "C status must be signed 32-bit");
_Static_assert(sizeof(curf_precision) == 4 && (curf_precision)-1 > 0,
               "C precision must be unsigned 32-bit");
_Static_assert(CURF_PRECISION_FLOAT32 == 32 && CURF_PRECISION_FLOAT64 == 64,
               "C precision selectors must identify component widths");

static int is_clear(const curf_error* diagnostic) {
  const curf_error zero = CURF_ERROR_INIT;
  return diagnostic->domain == zero.domain && diagnostic->flags == zero.flags &&
         diagnostic->native_code == zero.native_code &&
         memcmp(diagnostic->operation, zero.operation, sizeof(zero.operation)) == 0 &&
         memcmp(diagnostic->message, zero.message, sizeof(zero.message)) == 0;
}

static int check_precisions(void) {
  const struct {
    curf_precision sample;
    curf_precision geometry;
    curf_status expected;
  } cases[] = {{CURF_PRECISION_FLOAT32, CURF_PRECISION_FLOAT32, CURF_SUCCESS},
               {CURF_PRECISION_FLOAT32, CURF_PRECISION_FLOAT64, CURF_SUCCESS},
               {CURF_PRECISION_FLOAT64, CURF_PRECISION_FLOAT64, CURF_SUCCESS},
               {CURF_PRECISION_FLOAT64, CURF_PRECISION_FLOAT32, CURF_ERROR_INVALID_ARGUMENT}};

  curf_error diagnostic = CURF_ERROR_INIT;
  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    memset(&diagnostic, 0x7f, sizeof(diagnostic));
    if (curf_test_precisions(cases[i].sample, cases[i].geometry, &diagnostic) !=
            cases[i].expected ||
        curf_test_precisions(cases[i].sample, cases[i].geometry, NULL) != cases[i].expected) {
      return 0;
    }
    if (cases[i].expected == CURF_SUCCESS) {
      if (!is_clear(&diagnostic)) {
        return 0;
      }
    } else if (diagnostic.domain != CURF_ERROR_DOMAIN_NONE || diagnostic.native_code != 0 ||
               strcmp(diagnostic.operation, "curf_test_precisions") != 0 ||
               diagnostic.message[0] == '\0') {
      return 0;
    }
  }
  const curf_precision invalid[] = {0, 1, 2, 16, 31, 33, 63, 65, 128, UINT32_MAX};
  for (size_t i = 0; i < sizeof(invalid) / sizeof(invalid[0]); ++i) {
    if (curf_test_precisions(invalid[i], CURF_PRECISION_FLOAT64, &diagnostic) !=
            CURF_ERROR_INVALID_ARGUMENT ||
        curf_test_precisions(CURF_PRECISION_FLOAT32, invalid[i], &diagnostic) !=
            CURF_ERROR_INVALID_ARGUMENT ||
        curf_test_precisions(invalid[i], invalid[i], NULL) != CURF_ERROR_INVALID_ARGUMENT) {
      return 0;
    }
  }
  return 1;
}

static int check_descriptor_dtypes(void) {
  const DLDataType allowed[] = {{kDLFloat, 32, 1},
                                {kDLFloat, 64, 1},
                                {kDLComplex, 64, 1},
                                {kDLComplex, 128, 1},
                                {kDLInt, 8, 1},
                                {kDLInt, 16, 1},
                                {kDLInt, 32, 1},
                                {kDLInt, 64, 1},
                                {kDLUInt, 8, 1},
                                {kDLUInt, 16, 1},
                                {kDLUInt, 32, 1},
                                {kDLUInt, 64, 1},
                                {kDLBool, 8, 1}};
  const size_t count = sizeof(allowed) / sizeof(allowed[0]);
  for (size_t i = 0; i < count; ++i) {
    const DLDataType inferred = curf_test_inferred_dtype((int32_t)i);
    if (inferred.code != allowed[i].code || inferred.bits != allowed[i].bits ||
        inferred.lanes != allowed[i].lanes) {
      return 0;
    }
  }
  // Boundary tuples cover supported widths, adjacent widths and unknown selectors.
  const uint32_t codes[] = {0, 1, 2, 3, 4, 5, 6, 7, UINT8_MAX};
  const uint32_t widths[] = {0, 1, 2, 7, 8, 15, 16, 31, 32, 33, 63, 64, 127, 128, 129, UINT8_MAX};
  for (size_t c = 0; c < sizeof(codes) / sizeof(codes[0]); ++c) {
    const uint32_t code = codes[c];
    for (size_t w = 0; w < sizeof(widths) / sizeof(widths[0]); ++w) {
      const uint32_t bits = widths[w];
      const DLDataType candidate = {(uint8_t)code, (uint8_t)bits, 1};
      int32_t expected = 0;
      for (size_t i = 0; i < count; ++i) {
        if (code == allowed[i].code && bits == allowed[i].bits) {
          expected = 1;
        }
      }
      if (curf_test_descriptor_dtype(candidate) != expected) {
        return 0;
      }
    }
  }
  const uint16_t lane_values[] = {0, 1, 2, UINT16_MAX};
  for (size_t i = 0; i < count; ++i) {
    for (size_t l = 0; l < sizeof(lane_values) / sizeof(lane_values[0]); ++l) {
      const uint16_t lanes = lane_values[l];
      DLDataType candidate = allowed[i];
      candidate.lanes = (uint16_t)lanes;
      if (curf_test_descriptor_dtype(candidate) != (lanes == 1 ? 1 : 0)) {
        return 0;
      }
    }
  }
  return 1;
}

int main(void) {
  const char* digest = curf_contract_digest();
  if (digest == NULL || strcmp(digest, CURF_CONTRACT_DIGEST) != 0) {
    return 1;
  }
  if (!check_precisions() || !check_descriptor_dtypes()) {
    return 1;
  }
  const curf_status statuses[] = {CURF_SUCCESS,
                                  CURF_ERROR_INVALID_ARGUMENT,
                                  CURF_ERROR_NOT_SUPPORTED,
                                  CURF_ERROR_OUT_OF_MEMORY,
                                  CURF_ERROR_CUDA,
                                  CURF_ERROR_BACKEND,
                                  CURF_ERROR_IO,
                                  CURF_ERROR_INTERNAL};
  const uint32_t domains[] = {CURF_ERROR_DOMAIN_NONE,
                              CURF_ERROR_DOMAIN_CUDA_RUNTIME,
                              CURF_ERROR_DOMAIN_CUDA_DRIVER,
                              CURF_ERROR_DOMAIN_CUFFT,
                              CURF_ERROR_DOMAIN_MATX,
                              CURF_ERROR_DOMAIN_SYSTEM};
  for (size_t i = 0; i < sizeof(statuses) / sizeof(statuses[0]); ++i) {
    if (statuses[i] != (curf_status)i) {
      return 1;
    }
  }
  for (size_t i = 0; i < sizeof(domains) / sizeof(domains[0]); ++i) {
    if (domains[i] != (uint32_t)i) {
      return 1;
    }
  }
  const curf_status expected[] = {CURF_SUCCESS,
                                  CURF_ERROR_INVALID_ARGUMENT,
                                  CURF_ERROR_INVALID_ARGUMENT,
                                  CURF_ERROR_OUT_OF_MEMORY,
                                  CURF_ERROR_INTERNAL,
                                  CURF_ERROR_INTERNAL};
  curf_error diagnostic = CURF_ERROR_INIT;
  for (size_t scenario = 0; scenario < sizeof(expected) / sizeof(expected[0]); ++scenario) {
    memset(&diagnostic, 0x7f, sizeof(diagnostic));
    if (curf_test_error_case((int32_t)scenario, &diagnostic) != expected[scenario] ||
        curf_test_error_case((int32_t)scenario, NULL) != expected[scenario]) {
      return 1;
    }
    if (scenario == 0) {
      if (!is_clear(&diagnostic)) {
        return 1;
      }
    } else if (diagnostic.domain != CURF_ERROR_DOMAIN_NONE || diagnostic.native_code != 0 ||
               diagnostic.flags != 0 || diagnostic.message[0] == '\0' ||
               strcmp(diagnostic.operation, "curf_test_error_case") != 0) {
      return 1;
    }
  }
  // Native data is synthetic: these tests qualify transport, not backend error mappings.
  for (size_t i = 1; i < sizeof(statuses) / sizeof(statuses[0]); ++i) {
    const uint32_t domain = domains[i % (sizeof(domains) / sizeof(domains[0]) - 1) + 1];
    if (curf_test_mapped_error(statuses[i], domain, INT64_MIN, &diagnostic) != statuses[i] ||
        curf_test_mapped_error(statuses[i], domain, INT64_MIN, NULL) != statuses[i] ||
        diagnostic.domain != domain || diagnostic.native_code != INT64_MIN ||
        diagnostic.flags != CURF_ERROR_MESSAGE_TRUNCATED ||
        strcmp(diagnostic.operation, "curf_test_mapped_error") != 0 ||
        strlen(diagnostic.message) != 511) {
      return 1;
    }
  }
  if (curf_test_mapped_error(-99, UINT32_MAX, INT64_MAX, &diagnostic) != -99 ||
      diagnostic.domain != UINT32_MAX || diagnostic.native_code != INT64_MAX ||
      curf_test_mapped_error(CURF_SUCCESS, 0, 0, &diagnostic) != CURF_ERROR_INTERNAL ||
      curf_test_error_case(0, &diagnostic) != CURF_SUCCESS || !is_clear(&diagnostic)) {
    return 1;
  }
  puts("C11 boundary translation, native details, truncation and success reset passed");
  return 0;
}

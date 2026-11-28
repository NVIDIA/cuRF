// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "curf/abi.h"
#include "tests/processing/requirements_probe.h"

#define CHECK(condition)                                 \
  do {                                                   \
    if (!(condition)) {                                  \
      fprintf(stderr, "Check failed at %d\n", __LINE__); \
      return 0;                                          \
    }                                                    \
  } while (0)

static int is_clear(const curf_error* error) {
  const curf_error zero = CURF_ERROR_INIT;
  return memcmp(error, &zero, sizeof(zero)) == 0;
}

static int check_protocol(void) {
  const int64_t shape[] = {2, 3};
  int64_t output[] = {-11, -11, -11, -11};
  curf_tensor_requirements record;
  memset(&record, 0x5a, sizeof(record));
  curf_error error;
  memset(&error, 0x5a, sizeof(error));
  CHECK(curf_test_requirements(2, shape, 4, 16, &record, NULL, 0, &error) == CURF_SUCCESS);
  CHECK(is_clear(&error) && record.ndim == 2 && record.dtype.code == kDLFloat &&
        record.dtype.bits == 32 && record.dtype.lanes == 1 && record.minimum_alignment == 16 &&
        record.storage_bytes == 24 && output[0] == -11);
  CHECK(curf_test_requirements(2, shape, 4, 16, &record, output + 1, UINT64_MAX, NULL) ==
        CURF_SUCCESS);
  CHECK(output[0] == -11 && output[1] == 2 && output[2] == 3 && output[3] == -11);
  CHECK(curf_test_requirements(0, NULL, 8, UINT64_C(1) << 63, &record, NULL, 0, NULL) ==
        CURF_SUCCESS);
  CHECK(record.ndim == 0 && record.storage_bytes == 8 &&
        record.minimum_alignment == (UINT64_C(1) << 63));
  CHECK(curf_test_requirements(0, NULL, 8, 1, &record, output, UINT64_MAX, &error) == CURF_SUCCESS);
  CHECK(is_clear(&error) && output[0] == -11 && output[1] == 2 && output[2] == 3);
  const int64_t empty[] = {INT64_MAX, INT64_MAX, 0, INT64_MAX};
  CHECK(curf_test_requirements(4, empty, 16, 8, &record, output, 4, &error) == CURF_SUCCESS);
  CHECK(record.ndim == 4 && record.storage_bytes == 0 &&
        memcmp(output, empty, sizeof(output)) == 0);
  for (unsigned int bit = 0; bit < 64; ++bit) {
    const uint64_t alignment = UINT64_C(1) << bit;
    CHECK(curf_test_requirements(0, NULL, 1, alignment, &record, NULL, 0, NULL) == CURF_SUCCESS);
    CHECK(record.minimum_alignment == alignment && record.storage_bytes == 1);
  }
  int64_t high_rank[64];
  int64_t high_output[65];
  for (size_t i = 0; i < 64; ++i) {
    high_rank[i] = 1;
    high_output[i] = -7;
  }
  high_output[64] = -7;
  CHECK(curf_test_requirements(64, high_rank, 1, 1, &record, high_output, 65, NULL) ==
        CURF_SUCCESS);
  CHECK(record.ndim == 64 && record.storage_bytes == 1 && high_output[64] == -7 &&
        memcmp(high_rank, high_output, sizeof(high_rank)) == 0);
  return 1;
}

static int check_failures(void) {
  const struct {
    int32_t rank;
    int64_t shape[4];
    uint64_t bytes;
    uint64_t alignment;
    int null_shape;
    int null_record;
    int null_output;
    uint64_t capacity;
  } cases[] = {{2, {2, 3}, 4, 4, 0, 0, 0, 1},
               {2, {2, 3}, 4, 4, 0, 0, 1, 1},
               {0, {0}, 4, 4, 1, 0, 1, 1},
               {2, {2, 3}, 4, 4, 0, 1, 0, 2},
               {-1, {0}, 4, 4, 1, 0, 0, 2},
               {2, {2, 3}, 4, 4, 1, 0, 0, 2},
               {2, {0, -1}, 4, 4, 0, 0, 0, 2},
               {2, {INT64_MAX, 3}, 1, 4, 0, 0, 0, 2},
               {1, {INT64_MAX}, 4, 4, 0, 0, 0, 2},
               {0, {0}, 0, 4, 1, 0, 0, 2},
               {1, {0}, 4, 0, 0, 0, 0, 2},
               {0, {0}, 4, 3, 1, 0, 0, 2},
               {1, {0}, 4, UINT64_MAX, 0, 0, 0, 2}};

  for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); ++i) {
    curf_tensor_requirements record;
    memset(&record, 0xa5, sizeof(record));
    unsigned char saved[sizeof(record)];
    memcpy(saved, &record, sizeof(record));
    int64_t output[] = {-11, -11, -11, -11};
    const int64_t original[] = {-11, -11, -11, -11};
    curf_error error = CURF_ERROR_INIT;
    for (int diagnostic = 0; diagnostic < 2; ++diagnostic) {
      CHECK(curf_test_requirements(cases[i].rank,
                                   cases[i].null_shape ? NULL : cases[i].shape,
                                   cases[i].bytes,
                                   cases[i].alignment,
                                   cases[i].null_record ? NULL : &record,
                                   cases[i].null_output ? NULL : output,
                                   cases[i].capacity,
                                   diagnostic ? &error : NULL) == CURF_ERROR_INVALID_ARGUMENT);
      CHECK(memcmp(saved, &record, sizeof(record)) == 0 &&
            memcmp(output, original, sizeof(output)) == 0);
    }
    CHECK(error.domain == CURF_ERROR_DOMAIN_NONE && error.native_code == 0 && error.flags == 0 &&
          strcmp(error.operation, "curf_test_requirements") == 0 && error.message[0] != '\0');
  }
  return 1;
}

static int check_aliases(void) {
  const int64_t axes[] = {2, 3};
  for (int role = 0; role < 3; ++role) {
    union {
      curf_tensor_requirements record;
      int64_t axes[8];
    } storage;

    memset(&storage, 0x5a, sizeof(storage));
    storage.axes[0] = 2;
    storage.axes[1] = 3;
    unsigned char original[sizeof(storage)];
    memcpy(original, &storage, sizeof(storage));
    int64_t output[] = {-11, -11};
    curf_tensor_requirements record;
    memset(&record, 0x5a, sizeof(record));
    unsigned char saved[sizeof(record)];
    memcpy(saved, &record, sizeof(record));
    curf_error error = CURF_ERROR_INIT;
    CHECK(curf_test_requirements(2,
                                 role == 0 || role == 1 ? storage.axes : axes,
                                 4,
                                 4,
                                 role == 1 ? &record : &storage.record,
                                 role == 0 ? output : storage.axes + 1,
                                 2,
                                 &error) == CURF_ERROR_INVALID_ARGUMENT);
    CHECK(memcmp(original, &storage, sizeof(storage)) == 0 &&
          memcmp(saved, &record, sizeof(record)) == 0 && output[0] == -11 && output[1] == -11);
  }
  // Only the used output prefix is writable: borrowed axes may occupy unused capacity.
  int64_t adjacent[] = {-11, -11, 2, 3};
  curf_tensor_requirements record;
  CHECK(curf_test_requirements(2, adjacent + 2, 4, 4, &record, adjacent, 4, NULL) == CURF_SUCCESS);
  CHECK(adjacent[0] == 2 && adjacent[1] == 3 && adjacent[2] == 2 && adjacent[3] == 3);
  return 1;
}

int main(int argc, char** argv) {
  const char* digest = curf_contract_digest();
  if (argc != 2 || digest == NULL || strcmp(digest, CURF_CONTRACT_DIGEST) != 0 ||
      !check_protocol() || !check_failures() || !check_aliases() ||
      !curf_test_requirements_oracle(argv[1])) {
    return 1;
  }
  puts("Shared requirements records and private caller-buffer protocol checks passed");
  return 0;
}

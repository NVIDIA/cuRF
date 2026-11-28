// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <dlpack/dlpack.h>
#include <limits.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "curf/curf.h"

#define REQUIRE(condition)                                                    \
  do {                                                                        \
    if (!(condition)) {                                                       \
      fprintf(stderr, "Tensor contract check failed at line %d\n", __LINE__); \
      return 0;                                                               \
    }                                                                         \
  } while (0)

static int is_clear(const curf_error* error) {
  const curf_error zero = CURF_ERROR_INIT;
  return memcmp(error, &zero, sizeof(zero)) == 0;
}

static int check_types_devices(void) {
  const DLDataType types[] = {{kDLFloat, 32, 1},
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
  const DLDevice devices[] = {{kDLCPU, 0},
                              {kDLCUDA, 0},
                              {kDLCUDA, INT32_MAX},
                              {kDLCUDAHost, 0},
                              {kDLCUDAManaged, 0}};
  unsigned char payload[512] = {0};
  int64_t shape[] = {2, 3};
  int64_t steps[] = {1, 2};
  for (size_t type = 0; type < sizeof(types) / sizeof(types[0]); ++type) {
    for (size_t dev = 0; dev < sizeof(devices) / sizeof(devices[0]); ++dev) {
      DLTensor result;  // Uninitialized destination is permitted.
      curf_error error;
      memset(&error, 0x7f, sizeof(error));
      REQUIRE(curf_tensor_init(payload,
                               2,
                               shape,
                               steps,
                               types[type],
                               devices[dev],
                               1,
                               &result,
                               &error) == CURF_SUCCESS);
      REQUIRE(is_clear(&error) && result.data == payload && result.shape == shape &&
              result.strides == steps && result.ndim == 2 && result.byte_offset == 1 &&
              result.dtype.code == types[type].code && result.dtype.bits == types[type].bits &&
              result.dtype.lanes == 1 && result.device.device_type == devices[dev].device_type &&
              result.device.device_id == devices[dev].device_id);
      int64_t generated[] = {-99, -99, -99};
      REQUIRE(curf_tensor_init_compact(payload,
                                       2,
                                       shape,
                                       types[type],
                                       devices[dev],
                                       0,
                                       &result,
                                       generated,
                                       3,
                                       &error) == CURF_SUCCESS);
      REQUIRE(is_clear(&error) && result.shape == shape && result.strides == generated &&
              generated[0] == 3 && generated[1] == 1 && generated[2] == -99 &&
              result.data == payload && result.ndim == 2 && result.byte_offset == 0 &&
              result.dtype.code == types[type].code && result.dtype.bits == types[type].bits &&
              result.dtype.lanes == 1 && result.device.device_type == devices[dev].device_type &&
              result.device.device_id == devices[dev].device_id);
    }
  }
  // Input metadata is borrowed and never copied or mutated by the C initializer.
  shape[0] = 1;
  DLTensor result;
  REQUIRE(curf_tensor_init(payload, 2, shape, shape, types[0], devices[0], 0, &result, NULL) ==
          CURF_SUCCESS);
  REQUIRE(result.shape == shape && result.strides == shape);
  shape[1] = 2;
  REQUIRE(result.shape[1] == 2 && result.strides[1] == 2);
  return 1;
}

static int check_scalar_empty_views(void) {
  unsigned char payload[512] = {0};
  const DLDataType dtype = {kDLFloat, 32, 1};
  const DLDevice device = {kDLCPU, 0};
  DLTensor result;
  REQUIRE(curf_tensor_init(payload, 0, NULL, NULL, dtype, device, 4, &result, NULL) ==
          CURF_SUCCESS);
  REQUIRE(result.ndim == 0 && result.shape == NULL && result.strides == NULL &&
          result.data == payload && result.byte_offset == 4);
  // Rank zero ignores storage pointers/capacity, even a pointer into its own output.
  REQUIRE(curf_tensor_init_compact(payload,
                                   0,
                                   NULL,
                                   dtype,
                                   device,
                                   0,
                                   &result,
                                   (int64_t*)&result.byte_offset,
                                   UINT64_MAX,
                                   NULL) == CURF_SUCCESS);
  REQUIRE(result.shape == NULL && result.strides == NULL);
  int64_t empty_shape[] = {2, 0, 3};
  int64_t generated[] = {-99, -99, -99, -99};
  REQUIRE(curf_tensor_init_compact(payload,
                                   3,
                                   empty_shape,
                                   dtype,
                                   device,
                                   UINT64_MAX,
                                   &result,
                                   generated,
                                   4,
                                   NULL) == CURF_SUCCESS);
  REQUIRE(result.data == NULL && result.byte_offset == 0 && result.shape == empty_shape &&
          generated[0] == 3 && generated[1] == 3 && generated[2] == 1 && generated[3] == -99);
  int64_t arbitrary[] = {INT64_MIN, 0, INT64_MAX};
  REQUIRE(
      curf_tensor_init(NULL, 3, empty_shape, arbitrary, dtype, device, UINT64_MAX, &result, NULL) ==
      CURF_SUCCESS);
  REQUIRE(result.data == NULL && result.byte_offset == 0 && result.strides == arbitrary);
  int64_t reverse_shape[] = {4};
  int64_t reverse_steps[] = {-1};
  REQUIRE(curf_tensor_init(payload,
                           1,
                           reverse_shape,
                           reverse_steps,
                           dtype,
                           device,
                           12,
                           &result,
                           NULL) == CURF_SUCCESS);
  REQUIRE(result.strides[0] == -1 && result.byte_offset == 12 && result.data == payload);
  int64_t broadcast_shape[] = {INT64_MAX, INT64_MAX};
  int64_t broadcast_steps[] = {0, 0};
  REQUIRE(curf_tensor_init(payload,
                           2,
                           broadcast_shape,
                           broadcast_steps,
                           dtype,
                           device,
                           0,
                           &result,
                           NULL) == CURF_SUCCESS);
  int64_t singleton_shape[] = {1, 1};
  REQUIRE(
      curf_tensor_init(payload, 2, singleton_shape, arbitrary, dtype, device, 0, &result, NULL) ==
      CURF_SUCCESS);
  // No backend rank cap is imposed on metadata construction.
  int64_t many_shape[64];
  int64_t many_steps[64];
  for (size_t i = 0; i < 64; ++i) {
    many_shape[i] = 1;
    many_steps[i] = INT64_MIN;
  }
  REQUIRE(curf_tensor_init(payload, 64, many_shape, many_steps, dtype, device, 0, &result, NULL) ==
          CURF_SUCCESS);
  REQUIRE(curf_tensor_init_compact(payload,
                                   64,
                                   many_shape,
                                   dtype,
                                   device,
                                   0,
                                   &result,
                                   many_steps,
                                   64,
                                   NULL) == CURF_SUCCESS);
  for (size_t i = 0; i < 64; ++i) {
    REQUIRE(many_steps[i] == 1);
  }
  return 1;
}

static int check_failures(void) {
  for (int compact = 0; compact <= 1; ++compact) {
    for (int scenario = 0; scenario < 18; ++scenario) {
      if (!compact && (scenario == 15 || scenario == 16)) {
        continue;
      }
      unsigned char payload[512] = {0};
      void* data = payload;
      int32_t rank = 3;
      int64_t shape[] = {2, 3, 4};
      int64_t steps[] = {12, 4, 1, -99};
      int64_t* shape_arg = shape;
      int64_t* steps_arg = steps;
      DLDataType dtype = {kDLFloat, 32, 1};
      DLDevice device = {kDLCPU, 0};
      uint64_t offset = 0;
      uint64_t capacity = 4;
      curf_status expected = CURF_ERROR_INVALID_ARGUMENT;
      switch (scenario) {
        case 0:
          rank = -1;
          break;
        case 1:
          shape_arg = NULL;
          break;
        case 2:
          steps_arg = NULL;
          break;
        case 3:
          dtype.bits = 16;
          break;
        case 4:
          dtype.lanes = 0;
          break;
        case 5:
          dtype.code = UINT8_MAX;
          break;
        case 6:
          shape[1] = -1;
          break;
        case 7:
          device.device_type = kDLOpenCL;
          expected = CURF_ERROR_NOT_SUPPORTED;
          break;
        case 8:
          device = (DLDevice){kDLCUDA, -1};
          break;
        case 9:
          device.device_id = 1;
          break;
        case 10:
          device = (DLDevice){kDLCUDAHost, 1};
          break;
        case 11:
          device = (DLDevice){kDLCUDAManaged, 1};
          break;
        case 12:
          offset = UINT64_MAX;
          break;
        case 13:
          data = NULL;
          break;
        case 14:
          rank = 2;
          shape[0] = INT64_MAX;
          shape[1] = INT64_MAX;
          steps[0] = INT64_MAX;
          steps[1] = INT64_MAX;
          break;
        case 15:
          capacity = 0;
          break;
        case 16:
          shape[0] = 0;
          shape[1] = INT64_MAX;
          shape[2] = 2;
          break;
        case 17:
          device.device_type = (DLDeviceType)INT32_MAX;
          expected = CURF_ERROR_NOT_SUPPORTED;
          break;
        default:
          return 0;
      }
      int64_t original_shape[3];
      int64_t original_steps[4];
      memcpy(original_shape, shape, sizeof(shape));
      memcpy(original_steps, steps, sizeof(steps));
      DLTensor destination;
      memset(&destination, 0x5a, sizeof(destination));
      unsigned char original[sizeof(destination)];
      memcpy(original, &destination, sizeof(destination));
      curf_error diagnostic;
      for (int with_diagnostic = 0; with_diagnostic <= 1; ++with_diagnostic) {
        memset(&diagnostic, 0x7f, sizeof(diagnostic));
        curf_error* error = with_diagnostic ? &diagnostic : NULL;
        const curf_status status = compact ? curf_tensor_init_compact(data,
                                                                      rank,
                                                                      shape_arg,
                                                                      dtype,
                                                                      device,
                                                                      offset,
                                                                      &destination,
                                                                      steps_arg,
                                                                      capacity,
                                                                      error)
                                           : curf_tensor_init(data,
                                                              rank,
                                                              shape_arg,
                                                              steps_arg,
                                                              dtype,
                                                              device,
                                                              offset,
                                                              &destination,
                                                              error);
        REQUIRE(status == expected && memcmp(original, &destination, sizeof(destination)) == 0 &&
                memcmp(original_shape, shape, sizeof(shape)) == 0 &&
                memcmp(original_steps, steps, sizeof(steps)) == 0);
        if (with_diagnostic) {
          REQUIRE(diagnostic.domain == CURF_ERROR_DOMAIN_NONE && diagnostic.native_code == 0 &&
                  diagnostic.flags == 0 && diagnostic.message[0] != '\0' &&
                  strcmp(diagnostic.operation,
                         compact ? "curf_tensor_init_compact" : "curf_tensor_init") == 0);
        }
      }
    }
  }
  float scalar = 0;
  const DLDataType dtype = {kDLFloat, 32, 1};
  const DLDevice device = {kDLCPU, 0};
  REQUIRE(curf_tensor_init(&scalar, 0, NULL, NULL, dtype, device, 0, NULL, NULL) ==
          CURF_ERROR_INVALID_ARGUMENT);
  REQUIRE(curf_tensor_init_compact(&scalar, 0, NULL, dtype, device, 0, NULL, NULL, 0, NULL) ==
          CURF_ERROR_INVALID_ARGUMENT);
  DLTensor output;
  REQUIRE(curf_tensor_init(NULL, 0, NULL, NULL, dtype, device, 0, &output, NULL) ==
          CURF_ERROR_INVALID_ARGUMENT);
  REQUIRE(curf_tensor_init_compact(NULL, 0, NULL, dtype, device, 0, &output, NULL, 0, NULL) ==
          CURF_ERROR_INVALID_ARGUMENT);
  int64_t one[] = {1};
  int64_t generated[] = {77};
  REQUIRE(curf_tensor_init_compact(&scalar, 1, one, dtype, device, 0, NULL, generated, 1, NULL) ==
          CURF_ERROR_INVALID_ARGUMENT);
  REQUIRE(generated[0] == 77);
  int64_t empty[] = {0};
  const DLDevice unsupported = {kDLROCM, 0};
  REQUIRE(curf_tensor_init(NULL, 1, empty, one, dtype, unsupported, 0, &output, NULL) ==
          CURF_ERROR_NOT_SUPPORTED);
  REQUIRE(curf_tensor_init_compact(NULL,
                                   1,
                                   empty,
                                   dtype,
                                   unsupported,
                                   0,
                                   &output,
                                   generated,
                                   1,
                                   NULL) == CURF_ERROR_NOT_SUPPORTED);
  return 1;
}

static int check_metadata_overlap(void) {
  float payload[64] = {0};
  const DLDataType dtype = {kDLFloat, 32, 1};
  const DLDevice device = {kDLCPU, 0};
  int64_t shape[] = {2};
  int64_t steps[] = {1};
  DLTensor output;
  memset(&output, 0x5a, sizeof(output));
  unsigned char original[sizeof(output)];
  memcpy(original, &output, sizeof(output));
  REQUIRE(curf_tensor_init(payload,
                           1,
                           (int64_t*)&output.byte_offset,
                           steps,
                           dtype,
                           device,
                           0,
                           &output,
                           NULL) == CURF_ERROR_INVALID_ARGUMENT);
  REQUIRE(memcmp(original, &output, sizeof(output)) == 0);
  REQUIRE(curf_tensor_init(payload,
                           1,
                           shape,
                           (int64_t*)&output.byte_offset,
                           dtype,
                           device,
                           0,
                           &output,
                           NULL) == CURF_ERROR_INVALID_ARGUMENT);
  REQUIRE(memcmp(original, &output, sizeof(output)) == 0);
  REQUIRE(curf_tensor_init_compact(payload,
                                   1,
                                   shape,
                                   dtype,
                                   device,
                                   0,
                                   &output,
                                   (int64_t*)&output.byte_offset,
                                   1,
                                   NULL) == CURF_ERROR_INVALID_ARGUMENT);
  REQUIRE(memcmp(original, &output, sizeof(output)) == 0);
  for (size_t start = 0; start < 5; ++start) {
    int64_t buffer[] = {99, 99, 2, 0, 3, 99, 99, 99};
    int64_t saved[8];
    memcpy(saved, buffer, sizeof(saved));
    REQUIRE(curf_tensor_init_compact(payload,
                                     3,
                                     buffer + 2,
                                     dtype,
                                     device,
                                     0,
                                     &output,
                                     buffer + start,
                                     3,
                                     NULL) == CURF_ERROR_INVALID_ARGUMENT);
    REQUIRE(memcmp(original, &output, sizeof(output)) == 0 &&
            memcmp(saved, buffer, sizeof(saved)) == 0);
  }
  // Only the used output prefix participates in overlap checks, not excess capacity.
  int64_t capacity_buffer[] = {99, 99, 99, 2, 0, 3, 99, 99};
  REQUIRE(curf_tensor_init_compact(payload,
                                   3,
                                   capacity_buffer + 3,
                                   dtype,
                                   device,
                                   0,
                                   &output,
                                   capacity_buffer,
                                   8,
                                   NULL) == CURF_SUCCESS);
  const int64_t expected[] = {3, 3, 1, 2, 0, 3, 99, 99};
  REQUIRE(memcmp(expected, capacity_buffer, sizeof(expected)) == 0);
  return 1;
}

int main(void) {
  const char* actual = curf_contract_digest();
  if (actual == NULL || strcmp(actual, CURF_CONTRACT_DIGEST) != 0) {
    fputs("cuRF C contract mismatch before tensor calls\n", stderr);
    return 1;
  }
  if (!check_types_devices() || !check_scalar_empty_views() || !check_failures() ||
      !check_metadata_overlap()) {
    return 1;
  }
  puts("Public C tensor initializers: types/devices, views, diagnostics and preservation passed");
  return 0;
}

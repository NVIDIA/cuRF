// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <dlpack/dlpack.h>
#include <float.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

#include "curf/curf.h"

_Static_assert(sizeof(curf_status) == 4 && (curf_status)-1 < 0, "Status must be signed 32-bit");
_Static_assert(sizeof(curf_precision) == 4 && (curf_precision)-1 > 0 &&
                   CURF_PRECISION_FLOAT32 == 32 && CURF_PRECISION_FLOAT64 == 64,
               "Precision must be an unsigned component-width selector");
_Static_assert(sizeof(curf_error) == 592 && _Alignof(curf_error) == 8,
               "Unexpected diagnostic layout");
_Static_assert(offsetof(curf_error, domain) == 0 && offsetof(curf_error, flags) == 4 &&
                   offsetof(curf_error, native_code) == 8 &&
                   offsetof(curf_error, operation) == 16 && offsetof(curf_error, message) == 80,
               "Unexpected diagnostic field offsets");

_Static_assert(sizeof(curf_tensor_requirements) == 24 && _Alignof(curf_tensor_requirements) == 8 &&
                   offsetof(curf_tensor_requirements, dtype) == 0 &&
                   offsetof(curf_tensor_requirements, ndim) == 4 &&
                   offsetof(curf_tensor_requirements, minimum_alignment) == 8 &&
                   offsetof(curf_tensor_requirements, storage_bytes) == 16,
               "Unexpected requirements layout");

_Static_assert(sizeof(curf_time_scale) == 4 && (curf_time_scale)-1 > 0 &&
                   CURF_TIME_SCALE_UTC == 1 && CURF_TIME_SCALE_TAI == 2,
               "Unexpected epoch time-scale representation");
_Static_assert(sizeof(curf_coordinate_frame_type) == 4 && (curf_coordinate_frame_type)-1 > 0 &&
                   CURF_COORDINATE_FRAME_ECEF == 1 && CURF_COORDINATE_FRAME_ENU == 2 &&
                   CURF_COORDINATE_FRAME_NED == 3 && CURF_COORDINATE_FRAME_SCENE_LOCAL == 4,
               "Unexpected coordinate-frame selectors");
_Static_assert(sizeof(curf_ellipsoid) == 4 && (curf_ellipsoid)-1 > 0 && CURF_ELLIPSOID_WGS84 == 1,
               "Unexpected ellipsoid selector");
_Static_assert(sizeof(curf_geodetic_anchor) == 24 && _Alignof(curf_geodetic_anchor) == 8 &&
                   offsetof(curf_geodetic_anchor, latitude_deg) == 0 &&
                   offsetof(curf_geodetic_anchor, longitude_deg) == 8 &&
                   offsetof(curf_geodetic_anchor, ellipsoid_height_m) == 16,
               "Unexpected geodetic anchor layout");
_Static_assert(sizeof(double) == 8 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 &&
                   sizeof(curf_frame_epoch) == 48 && _Alignof(curf_frame_epoch) == 8,
               "Unexpected epoch layout");
_Static_assert(offsetof(curf_frame_epoch, time_scale) == 0 &&
                   offsetof(curf_frame_epoch, reference_year) == 4 &&
                   offsetof(curf_frame_epoch, reference_month) == 8 &&
                   offsetof(curf_frame_epoch, reference_day) == 12 &&
                   offsetof(curf_frame_epoch, reference_hour) == 16 &&
                   offsetof(curf_frame_epoch, reference_minute) == 20 &&
                   offsetof(curf_frame_epoch, reference_second) == 24 &&
                   offsetof(curf_frame_epoch, reference_fractional_second) == 32 &&
                   offsetof(curf_frame_epoch, elapsed_seconds) == 40,
               "Unexpected epoch field offsets");

_Static_assert(sizeof(curf_coordinate_frame) == 88 &&
                   offsetof(curf_coordinate_frame, anchor) == 16 &&
                   offsetof(curf_coordinate_frame, epoch) == 40,
               "Frame record layout");

int main(void) {
  const char* actual = curf_contract_digest();
  const int matches = actual != NULL && strcmp(actual, CURF_CONTRACT_DIGEST) == 0;
  if (!matches) {
    fputs("cuRF C contract mismatch\n", stderr);
    return 1;
  }
  const curf_error error = CURF_ERROR_INIT;
  if (error.domain != 0 || error.flags != 0 || error.native_code != 0 ||
      error.operation[0] != '\0' || error.message[0] != '\0') {
    return 1;
  }
  int devices = 0;
  if (cudaGetDeviceCount(&devices) != cudaSuccess || devices < 1) {
    fputs("A CUDA-capable GPU is required\n", stderr);
    return 1;
  }
  const DLDataType sample_dtype = {kDLComplex, 64, 1};
  if (sample_dtype.bits != 64 || !CURF_HAS_SIGNAL || !CURF_HAS_SIMULATION) {
    return 1;
  }
  // Illustrative metadata value only; no generic requirements query is exported.
  const curf_tensor_requirements requirements = {{kDLFloat, 32, 1}, 2, 4, 48};
  if (requirements.ndim != 2 || requirements.storage_bytes != 48) {
    return 1;
  }
  // Named metadata and explicit field validation do not perform coordinate conversion.
  const curf_geodetic_anchor anchor = {.latitude_deg = 37.25,
                                       .longitude_deg = -122.5,
                                       .ellipsoid_height_m = -12.5};
  const curf_geodetic_anchor copied_anchor = anchor;
  if (copied_anchor.latitude_deg != 37.25 || copied_anchor.longitude_deg != -122.5 ||
      copied_anchor.ellipsoid_height_m != -12.5) {
    return 1;
  }
  if (curf_geodetic_anchor_validate(&anchor, NULL) != CURF_SUCCESS) {
    return 1;
  }
  // Raw initialization does not validate; the explicit call checks structure only.
  const curf_frame_epoch epoch = {CURF_TIME_SCALE_UTC, 2026, 11, 11, 1, 2, 3, 0.125, 0x1p-40};
  const curf_frame_epoch copied_epoch = epoch;
  if (copied_epoch.reference_year != 2026 || copied_epoch.reference_fractional_second != 0.125 ||
      copied_epoch.elapsed_seconds != 0x1p-40) {
    return 1;
  }
  if (curf_frame_epoch_validate(&epoch, NULL) != CURF_SUCCESS) {
    return 1;
  }
  float payload[12] = {0};
  int64_t shape[] = {3, 4};
  int64_t strides[2];
  DLTensor compact;
  DLTensor explicit_view;
  curf_error diagnostic = CURF_ERROR_INIT;
  const DLDataType dtype = {kDLFloat, 32, 1};
  const DLDevice device = {kDLCPU, 0};
  if (curf_tensor_init_compact(payload,
                               2,
                               shape,
                               dtype,
                               device,
                               0,
                               &compact,
                               strides,
                               2,
                               &diagnostic) != CURF_SUCCESS ||
      curf_tensor_init(payload, 2, shape, strides, dtype, device, 0, &explicit_view, &diagnostic) !=
          CURF_SUCCESS ||
      compact.data != payload || explicit_view.strides != strides || strides[0] != 4 ||
      strides[1] != 1 || diagnostic.message[0] != '\0') {
    return 1;
  }
  printf("cuRF %s: matching C11 contract\n", CURF_VERSION_STRING);
  return 0;
}

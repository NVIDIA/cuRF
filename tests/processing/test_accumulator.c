// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>

#include "curf/signal/accumulator.h"

/** @brief Run the opaque owner from strict C11 with an independent zero-delay target. */
int main(void) {
  void* samples = NULL;
  void* positions = NULL;
  void* references = NULL;
  void* output = NULL;
  curf_backprojection_accumulator* owner = NULL;
  curf_error error = CURF_ERROR_INIT;
  int64_t point_shape[3] = {1, 1, 3};
  DLTensor points = {0};
  curf_tensor_requirements point_image = {0};
  points.ndim = 3;
  points.shape = point_shape;
  points.dtype = (DLDataType){kDLFloat, 64, 1};
  if (curf_backproject_points_requirements(&points,
                                           &point_image,
                                           NULL,
                                           0,
                                           CURF_PRECISION_FLOAT32,
                                           &error) != CURF_SUCCESS ||
      point_image.minimum_alignment != 8 || point_image.storage_bytes != 8)
    return 1;

  int result = 1;
  float host_samples[20];
  const double host_positions[6] = {0, 100, 50, 0, 100, 50};
  const double host_references[6] = {0};
  float host_output[2] = {0};
  int64_t profile_shape[2] = {2, 5}, position_shape[2] = {2, 3}, image_shape[2] = {1, 1};
  int64_t profile_strides[2] = {5, 1}, position_strides[2] = {3, 1}, image_strides[2] = {1, 1};
  DLTensor profiles = {0}, antenna = {0}, reference = {0}, image = {0};
  curf_image_grid grid = {0};
  int i;
  grid.frame.frame_type = CURF_COORDINATE_FRAME_SCENE_LOCAL;
  grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
  grid.rows = 1;
  grid.columns = 1;
  grid.row_step_m[0] = 1;
  grid.column_step_m[1] = 1;
  for (i = 0; i < 20; i += 2) {
    host_samples[i] = 1;
    host_samples[i + 1] = .25f;
  }
  if (cudaMalloc(&samples, sizeof(host_samples)) != cudaSuccess ||
      cudaMalloc(&positions, sizeof(host_positions)) != cudaSuccess ||
      cudaMalloc(&references, sizeof(host_references)) != cudaSuccess ||
      cudaMalloc(&output, sizeof(host_output)) != cudaSuccess)
    goto cleanup;
  if (cudaMemcpy(samples, host_samples, sizeof(host_samples), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(positions, host_positions, sizeof(host_positions), cudaMemcpyHostToDevice) !=
          cudaSuccess ||
      cudaMemcpy(references, host_references, sizeof(host_references), cudaMemcpyHostToDevice) !=
          cudaSuccess)
    goto cleanup;
  profiles.data = samples;
  profiles.device.device_type = kDLCUDA;
  profiles.ndim = 2;
  profiles.dtype = (DLDataType){kDLComplex, 64, 1};
  profiles.shape = profile_shape;
  profiles.strides = profile_strides;
  antenna = profiles;
  antenna.data = positions;
  antenna.dtype = (DLDataType){kDLFloat, 64, 1};
  antenna.shape = position_shape;
  antenna.strides = position_strides;
  reference = antenna;
  reference.data = references;
  image = profiles;
  image.data = output;
  image.shape = image_shape;
  image.strides = image_strides;
  if (curf_backprojection_accumulator_create(&grid,
                                             &owner,
                                             CURF_PRECISION_FLOAT32,
                                             CURF_PRECISION_FLOAT64,
                                             CURF_BACKPROJECTION_DIRECT_FP64,
                                             cudaStreamPerThread,
                                             &error) != CURF_SUCCESS ||
      curf_backprojection_accumulator_add(owner,
                                          &profiles,
                                          &antenna,
                                          &antenna,
                                          &reference,
                                          NULL,
                                          1,
                                          -2,
                                          1e6,
                                          cudaStreamPerThread,
                                          &error) != CURF_ERROR_INVALID_ARGUMENT ||
      curf_backprojection_accumulator_add(owner,
                                          &profiles,
                                          &antenna,
                                          NULL,
                                          &reference,
                                          NULL,
                                          1,
                                          -2,
                                          1e6,
                                          cudaStreamPerThread,
                                          &error) != CURF_SUCCESS ||
      curf_backprojection_accumulator_copy_image(owner, &image, cudaStreamPerThread, &error) !=
          CURF_SUCCESS ||
      curf_backprojection_accumulator_close(&owner, &error) != CURF_SUCCESS || owner != NULL ||
      curf_backprojection_accumulator_close(&owner, &error) != CURF_SUCCESS ||
      curf_backprojection_accumulator_defer_close(&owner, &error) != CURF_SUCCESS ||
      curf_backprojection_accumulator_defer_close(NULL, &error) != CURF_ERROR_INVALID_ARGUMENT)
    goto cleanup;
  if (cudaMemcpy(host_output, output, sizeof(host_output), cudaMemcpyDeviceToHost) != cudaSuccess)
    goto cleanup;
  if (host_output[0] != 2 || host_output[1] != .5f) goto cleanup;
  const curf_backprojection_config txrx = {CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                           CURF_BACKPROJECTION_DIRECT_FP64,
                                           0};
  curf_backprojection_accumulator_info actual = {0};
  if (curf_backprojection_accumulator_create_configured(&grid,
                                                        &owner,
                                                        CURF_PRECISION_FLOAT32,
                                                        CURF_PRECISION_FLOAT32,
                                                        &txrx,
                                                        cudaStreamPerThread,
                                                        &error) != CURF_ERROR_NOT_SUPPORTED ||
      owner != NULL ||
      curf_backprojection_accumulator_create_configured(&grid,
                                                        &owner,
                                                        CURF_PRECISION_FLOAT32,
                                                        CURF_PRECISION_FLOAT64,
                                                        &txrx,
                                                        cudaStreamPerThread,
                                                        &error) != CURF_SUCCESS ||
      curf_backprojection_accumulator_get_info(owner, &actual, &error) != CURF_SUCCESS ||
      actual.model != txrx.model || actual.backend != txrx.backend ||
      curf_backprojection_accumulator_add(owner,
                                          &profiles,
                                          &antenna,
                                          &antenna,
                                          &reference,
                                          NULL,
                                          1,
                                          -2,
                                          1e6,
                                          cudaStreamPerThread,
                                          &error) != CURF_SUCCESS ||
      curf_backprojection_accumulator_copy_image(owner, &image, cudaStreamPerThread, &error) !=
          CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
      cudaMemcpy(host_output, output, sizeof(host_output), cudaMemcpyDeviceToHost) != cudaSuccess ||
      host_output[0] != 2 || host_output[1] != .5f ||
      curf_backprojection_accumulator_subtract(owner,
                                               &profiles,
                                               &antenna,
                                               &antenna,
                                               &reference,
                                               NULL,
                                               1,
                                               -2,
                                               1e6,
                                               cudaStreamPerThread,
                                               &error) != CURF_SUCCESS ||
      curf_backprojection_accumulator_copy_image(owner, &image, cudaStreamPerThread, &error) !=
          CURF_SUCCESS ||
      curf_backprojection_accumulator_close(&owner, &error) != CURF_SUCCESS ||
      cudaMemcpy(host_output, output, sizeof(host_output), cudaMemcpyDeviceToHost) != cudaSuccess ||
      host_output[0] != 0 || host_output[1] != 0)
    goto cleanup;
  result = 0;
cleanup:
  if (result) fprintf(stderr, "C accumulator failed: %s\n", error.message);
  if (curf_backprojection_accumulator_close(&owner, NULL) != CURF_SUCCESS) return 1;
  (void)cudaFree(samples);
  (void)cudaFree(positions);
  (void)cudaFree(references);
  (void)cudaFree(output);
  return result;
}

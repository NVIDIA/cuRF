// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "curf/curf.h"

typedef struct sample {
  float real, imag;
} sample;

_Static_assert(sizeof(sample) == 8, "DLPack complex64 storage");

int main(void) {
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) {
    return 1;
  }

  enum { pulses = 3, frequencies = 8, bins = 17, pixels = 9 };

  cudaStream_t stream = NULL;
  sample *history = NULL, *profiles = NULL, *image = NULL;
  double *positions = NULL, *references = NULL;
  curf_error error = CURF_ERROR_INIT;
  curf_status status = CURF_SUCCESS;
  cudaError_t cuda_status = cudaSuccess;
  int result = 1;
#define GPU(call)                                 \
  do {                                            \
    cuda_status = (call);                         \
    if (cuda_status != cudaSuccess) goto cleanup; \
  } while (0)
#define RADAR(call)                           \
  do {                                        \
    status = (call);                          \
    if (status != CURF_SUCCESS) goto cleanup; \
  } while (0)
  GPU(cudaStreamCreate(&stream));
  GPU(cudaMallocManaged((void **)&history,
                        pulses * frequencies * sizeof(sample),
                        cudaMemAttachGlobal));
  GPU(cudaMallocManaged((void **)&profiles, pulses * bins * sizeof(sample), cudaMemAttachGlobal));
  GPU(cudaMallocManaged((void **)&image, pixels * sizeof(sample), cudaMemAttachGlobal));
  GPU(cudaMallocManaged((void **)&positions, pulses * 3 * sizeof(double), cudaMemAttachGlobal));
  GPU(cudaMallocManaged((void **)&references, pulses * 3 * sizeof(double), cudaMemAttachGlobal));
  for (int p = 0; p < pulses; ++p) {
    // A 15 km standoff keeps the small grid within the Taylor profile's far-field domain.
    positions[p * 3] = -20 + 20 * p;
    positions[p * 3 + 1] = -12000;
    positions[p * 3 + 2] = 9000;
    references[p * 3] = references[p * 3 + 1] = references[p * 3 + 2] = 0;
    for (int j = 0; j < frequencies; ++j) {
      history[p * frequencies + j] = (sample){0.75f, -0.25f};
    }
  }
  int64_t history_shape[2] = {pulses, frequencies}, profile_shape[2] = {pulses, bins};
  int64_t position_shape[2] = {pulses, 3}, image_shape[2] = {3, 3};
  int64_t history_strides[2], profile_strides[2], position_strides[2], reference_strides[2],
      image_strides[2];
  DLTensor history_view, profile_view, position_view, reference_view, image_view;
  const DLDevice device = {kDLCUDAManaged, 0};
  const DLDataType samples = {kDLComplex, 64, 1}, geometry = {kDLFloat, 64, 1};
  RADAR(curf_tensor_init_compact(history,
                                 2,
                                 history_shape,
                                 samples,
                                 device,
                                 0,
                                 &history_view,
                                 history_strides,
                                 2,
                                 &error));
  RADAR(curf_tensor_init_compact(profiles,
                                 2,
                                 profile_shape,
                                 samples,
                                 device,
                                 0,
                                 &profile_view,
                                 profile_strides,
                                 2,
                                 &error));
  RADAR(curf_tensor_init_compact(positions,
                                 2,
                                 position_shape,
                                 geometry,
                                 device,
                                 0,
                                 &position_view,
                                 position_strides,
                                 2,
                                 &error));
  RADAR(curf_tensor_init_compact(references,
                                 2,
                                 position_shape,
                                 geometry,
                                 device,
                                 0,
                                 &reference_view,
                                 reference_strides,
                                 2,
                                 &error));
  RADAR(curf_tensor_init_compact(image,
                                 2,
                                 image_shape,
                                 samples,
                                 device,
                                 0,
                                 &image_view,
                                 image_strides,
                                 2,
                                 &error));
  curf_image_grid grid = {0};
  grid.frame.frame_type = CURF_COORDINATE_FRAME_SCENE_LOCAL;
  grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
  grid.origin_m[0] = grid.origin_m[1] = -1;
  grid.row_step_m[1] = grid.column_step_m[0] = 1;
  grid.rows = grid.columns = 3;
  curf_sar_range_profile_sampling sampling;
  RADAR(curf_derive_sar_range_sampling(&sampling, 1e9, 20e6, frequencies, bins, &error));
  RADAR(curf_sar_range_compress(&history_view,
                                NULL,
                                &profile_view,
                                NULL,
                                bins,
                                CURF_FFT_BACKWARD,
                                stream,
                                &error));
  RADAR(curf_backproject(&profile_view,
                         &position_view,
                         &reference_view,
                         NULL,
                         &grid,
                         &image_view,
                         sampling.range_spacing_m,
                         sampling.range_origin_m,
                         sampling.phase_reference_frequency_hz,
                         CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST,
                         stream,
                         &error));
  GPU(cudaStreamSynchronize(stream));
  if (fabs(image[4].real - (0.75 * pulses * frequencies / bins)) > 2e-6 ||
      fabs(image[4].imag + (0.25 * pulses * frequencies / bins)) > 2e-6) {
    fprintf(stderr,
            "Unexpected target pixel: %.9g %.9g\n",
            (double)image[4].real,
            (double)image[4].imag);
    goto cleanup;
  }
  for (int i = 0; i < pixels; ++i) {
    printf("pixel %d %.9g %.9g\n", i, (double)image[i].real, (double)image[i].imag);
  }
  const curf_backprojection_config direct = {CURF_BACKPROJECTION_EXPLICIT_TX_RX,
                                             CURF_BACKPROJECTION_DIRECT_FP64,
                                             0};
  RADAR(curf_backproject_configured(&profile_view,
                                    &position_view,
                                    &position_view,
                                    &reference_view,
                                    NULL,
                                    &grid,
                                    &image_view,
                                    sampling.range_spacing_m,
                                    sampling.range_origin_m,
                                    sampling.phase_reference_frequency_hz,
                                    &direct,
                                    stream,
                                    &error));
  GPU(cudaStreamSynchronize(stream));
  if (fabs(image[4].real - (0.75 * pulses * frequencies / bins)) > 2e-6 ||
      fabs(image[4].imag + (0.25 * pulses * frequencies / bins)) > 2e-6) {
    fprintf(stderr, "Unexpected coincident Tx/Rx target pixel\n");
    goto cleanup;
  }
  // The reference pixel has zero differential path. Move it to the first and
  // last bins of the same profile to check the half-open interpolation interval.
  for (int p = 0; p < pulses; ++p) profiles[p * bins] = (sample){0.25f, 0.5f};
  for (int first_bin = 0; first_bin <= 1; ++first_bin) {
    const double origin = first_bin ? 0.0 : -(bins - 1);
    RADAR(curf_backproject_configured(&profile_view,
                                      &position_view,
                                      &position_view,
                                      &reference_view,
                                      NULL,
                                      &grid,
                                      &image_view,
                                      1.0,
                                      origin,
                                      sampling.phase_reference_frequency_hz,
                                      &direct,
                                      stream,
                                      &error));
    GPU(cudaStreamSynchronize(stream));
    const sample expected = first_bin
                                ? (sample){pulses * profiles[0].real, pulses * profiles[0].imag}
                                : (sample){0.0f, 0.0f};
    if (fabs(image[4].real - expected.real) > 2e-6 || fabs(image[4].imag - expected.imag) > 2e-6) {
      fprintf(stderr, "Unexpected Tx/Rx interpolation endpoint\n");
      goto cleanup;
    }
  }
  // Singleton profiles and empty apertures both overwrite the existing image.
  for (int empty = 0; empty <= 1; ++empty) {
    profile_shape[1] = empty ? bins : 1;
    profile_shape[0] = position_shape[0] = empty ? 0 : pulses;
    RADAR(curf_backproject_configured(&profile_view,
                                      &position_view,
                                      &position_view,
                                      &reference_view,
                                      NULL,
                                      &grid,
                                      &image_view,
                                      1.0,
                                      0.0,
                                      sampling.phase_reference_frequency_hz,
                                      &direct,
                                      stream,
                                      &error));
    GPU(cudaStreamSynchronize(stream));
    for (int i = 0; i < pixels; ++i) {
      if (image[i].real != 0 || image[i].imag != 0) goto cleanup;
    }
  }
  result = 0;
cleanup:
  if (status != CURF_SUCCESS) {
    fprintf(stderr, "%s: %s\n", error.operation, error.message);
  }
  if (cuda_status != cudaSuccess) {
    fprintf(stderr, "%s\n", cudaGetErrorString(cuda_status));
  }
  // Payloads remain live until all queued calls complete, including on failure.
  if (stream && cudaStreamSynchronize(stream) != cudaSuccess) {
    return 1;
  }
  if (references) {
    cudaFree(references);
  }
  if (positions) {
    cudaFree(positions);
  }
  if (image) {
    cudaFree(image);
  }
  if (profiles) {
    cudaFree(profiles);
  }
  if (history) {
    cudaFree(history);
  }
  if (stream) {
    cudaStreamDestroy(stream);
  }
  return result;
#undef RADAR
#undef GPU
}

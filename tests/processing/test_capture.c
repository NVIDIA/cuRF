// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "curf/curf.h"

/** @brief Exercise warmed compression/formation capture and changing-payload replay in strict C11.
 */
int main(int argc, char **argv) {
  const int two_leg = argc == 2 && strcmp(argv[1], "explicit_tx_rx") == 0;
  if (argc != 1 && !two_leg) return EXIT_FAILURE;
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) return EXIT_FAILURE;
  float *history = NULL, *profiles = NULL, *image = NULL;
  double *positions = NULL, *references = NULL;
  cudaStream_t stream = NULL;
  if (cudaMallocManaged((void **)&history, 12 * sizeof(float), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&profiles, 12 * sizeof(float), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&image, 2 * sizeof(float), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&positions, 6 * sizeof(double), 1) != cudaSuccess ||
      cudaMallocManaged((void **)&references, 6 * sizeof(double), 1) != cudaSuccess ||
      cudaStreamCreate(&stream) != cudaSuccess)
    return EXIT_FAILURE;
  memset(references, 0, 6 * sizeof(double));
  memset(positions, 0, 6 * sizeof(double));
  positions[1] = positions[4] = 100;
  for (int i = 0; i < 6; ++i) {
    history[2 * i] = 1;
    history[2 * i + 1] = 0.25f;
  }
  int64_t sample_shape[2] = {2, 3}, image_shape[2] = {1, 1};
  int64_t a_stride[2], b_stride[2], p_stride[2], r_stride[2], image_stride[2];
  const DLDataType complex_type = {kDLComplex, 64, 1}, real = {kDLFloat, 64, 1};
  const DLDevice device = {kDLCUDAManaged, 0};
  DLTensor raw, compressed, antenna, reference, out;
  curf_error error = CURF_ERROR_INIT;
  if (curf_tensor_init_compact(history,
                               2,
                               sample_shape,
                               complex_type,
                               device,
                               0,
                               &raw,
                               a_stride,
                               2,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(profiles,
                               2,
                               sample_shape,
                               complex_type,
                               device,
                               0,
                               &compressed,
                               b_stride,
                               2,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(positions,
                               2,
                               sample_shape,
                               real,
                               device,
                               0,
                               &antenna,
                               p_stride,
                               2,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(references,
                               2,
                               sample_shape,
                               real,
                               device,
                               0,
                               &reference,
                               r_stride,
                               2,
                               &error) != CURF_SUCCESS ||
      curf_tensor_init_compact(image,
                               2,
                               image_shape,
                               complex_type,
                               device,
                               0,
                               &out,
                               image_stride,
                               2,
                               &error) != CURF_SUCCESS)
    return EXIT_FAILURE;
  curf_image_grid grid = {0};
  grid.frame.frame_type = CURF_COORDINATE_FRAME_SCENE_LOCAL;
  grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
  grid.rows = grid.columns = 1;
  grid.row_step_m[0] = grid.column_step_m[1] = 1;
  const curf_backprojection_config config = {
      two_leg ? CURF_BACKPROJECTION_EXPLICIT_TX_RX : CURF_BACKPROJECTION_EFFECTIVE_CENTER,
      CURF_BACKPROJECTION_DIRECT_FP64,
      0};
  if (curf_sar_range_compress(&raw,
                              NULL,
                              &compressed,
                              NULL,
                              0,
                              CURF_FFT_BACKWARD,
                              stream,
                              &error) != CURF_SUCCESS ||
      curf_backproject_configured(&compressed,
                                  &antenna,
                                  two_leg ? &antenna : NULL,
                                  &reference,
                                  NULL,
                                  &grid,
                                  &out,
                                  1,
                                  -1,
                                  1e8,
                                  &config,
                                  stream,
                                  &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return EXIT_FAILURE;
  image[0] = 42;
  image[1] = -17;
  cudaGraph_t graph = NULL;
  cudaGraphExec_t executable = NULL;
  if (cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) != cudaSuccess ||
      curf_sar_range_compress(&raw,
                              NULL,
                              &compressed,
                              NULL,
                              0,
                              CURF_FFT_BACKWARD,
                              stream,
                              &error) != CURF_SUCCESS ||
      curf_backproject_configured(&compressed,
                                  &antenna,
                                  two_leg ? &antenna : NULL,
                                  &reference,
                                  NULL,
                                  &grid,
                                  &out,
                                  1,
                                  -1,
                                  1e8,
                                  &config,
                                  stream,
                                  &error) != CURF_SUCCESS ||
      cudaStreamEndCapture(stream, &graph) != cudaSuccess || image[0] != 42 || image[1] != -17 ||
      cudaGraphInstantiateWithFlags(&executable, graph, 0) != cudaSuccess) {
    fprintf(stderr,
            "capture failure %s: %s native %" PRId64 "\n",
            error.operation,
            error.message,
            error.native_code);
    return EXIT_FAILURE;
  }
  for (int iteration = 1; iteration <= 3; ++iteration) {
    for (int sample = 0; sample < 6; ++sample) history[2 * sample] = (float)iteration;
    if (cudaGraphLaunch(executable, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess || fabsf(image[0] - 2 * iteration) > 1e-5f ||
        fabsf(image[1] - 0.5f) > 1e-5f)
      return EXIT_FAILURE;
  }
  cudaGraphExecDestroy(executable);
  cudaGraphDestroy(graph);
  cudaFree(image);
  cudaFree(references);
  cudaFree(positions);
  cudaFree(profiles);
  cudaFree(history);
  cudaStreamDestroy(stream);
  return EXIT_SUCCESS;
}

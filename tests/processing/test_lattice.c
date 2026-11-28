// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda_runtime_api.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "curf/curf.h"

/** @brief Qualify strict C11 numerical geometry, allocation query and GPU expansion. */
int main(void) {
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) != 0) return EXIT_FAILURE;
  curf_image_grid grid = {0};
  grid.frame.frame_type = CURF_COORDINATE_FRAME_SCENE_LOCAL;
  grid.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
  grid.origin_m[1] = 10000;
  grid.row_step_m[1] = 1;
  grid.column_step_m[0] = 1;
  grid.rows = grid.columns = 1;
  const double first[3] = {-20, 0, 0}, last[3] = {20, 0, 0}, center[3] = {0, 0, 0};
  const double reference[3] = {0, 10000, 0};
  curf_polar_auxiliary_grid polar;
  curf_error error = CURF_ERROR_INIT;
  if (curf_derive_pga_auxiliary_grid(first,
                                     last,
                                     center,
                                     reference,
                                     &grid,
                                     &polar,
                                     299792458.0 / 0.03,
                                     0.75,
                                     7,
                                     8,
                                     &error) != CURF_SUCCESS)
    return EXIT_FAILURE;
  curf_tensor_requirements sizes;
  int64_t shape[3], strides[3];
  if (curf_sample_points_requirements(&sizes, shape, 3, 7, 8, CURF_PRECISION_FLOAT64, &error) !=
      CURF_SUCCESS)
    return EXIT_FAILURE;
  double* points = NULL;
  cudaStream_t stream = NULL;
  if (cudaMallocManaged((void**)&points, sizes.storage_bytes, 1) != cudaSuccess ||
      cudaStreamCreate(&stream) != cudaSuccess)
    return EXIT_FAILURE;
  DLTensor output;
  const DLDataType dtype = {kDLFloat, 64, 1};
  const DLDevice device = {kDLCUDAManaged, 0};
  if (curf_tensor_init_compact(points, 3, shape, dtype, device, 0, &output, strides, 3, &error) !=
          CURF_SUCCESS ||
      curf_generate_polar_points(&polar, &output, stream, &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess)
    return EXIT_FAILURE;
  for (int row = 0; row < 7; ++row)
    for (int col = 0; col < 8; ++col) {
      const double radius = 10000 + (row - 3) * 0.75;
      const double theta = (col - 4) * 0.000375;
      const int offset = (row * 8 + col) * 3;
      if (fabs(points[offset] - radius * sin(theta)) > 1e-10 ||
          fabs(points[offset + 1] - radius * cos(theta)) > 1e-10 || points[offset + 2] != 0)
        return EXIT_FAILURE;
    }
  cudaFree(points);
  cudaStreamDestroy(stream);
  return EXIT_SUCCESS;
}

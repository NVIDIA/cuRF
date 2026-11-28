// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <curf/signal/beamforming.h>
#include <math.h>
#include <stdio.h>

typedef struct {
  _Alignas(8) float x[4], a[4], y[2], r[8], w[4];
  float p, directions[3], angles[2];
  int64_t written;
  uint32_t status, angle_status;
  uint8_t overflow;
} Storage;

static DLTensor tensor(void* data, int rank, int64_t* shape, uint8_t code, uint8_t bits) {
  DLTensor result = {data, {kDLCUDAManaged, 0}, rank, {code, bits, 1}, shape, NULL, 0};
  return result;
}

int main(void) {
  Storage* data = NULL;
  if (cudaMallocManaged((void**)&data, sizeof(*data), cudaMemAttachGlobal) != cudaSuccess) return 1;
  *data = (Storage){.x = {1, 2, 2, -1},
                    .a = {1, 0, 0, 1},
                    .r = {2, 0, 0, 0, 0, 0, 2, 0},
                    .directions = {1, 0, 0}};
  DLTensor x = tensor(data->x, 1, (int64_t[]){2}, kDLComplex, 64);
  DLTensor a = tensor(data->a, 2, (int64_t[]){1, 2}, kDLComplex, 64);
  DLTensor y = tensor(data->y, 1, (int64_t[]){1}, kDLComplex, 64);
  DLTensor r = tensor(data->r, 2, (int64_t[]){2, 2}, kDLComplex, 64);
  DLTensor w = tensor(data->w, 2, (int64_t[]){1, 2}, kDLComplex, 64);
  DLTensor p = tensor(&data->p, 1, (int64_t[]){1}, kDLFloat, 32);
  DLTensor s = tensor(&data->status, 1, (int64_t[]){1}, kDLUInt, 32);
  DLTensor directions = tensor(data->directions, 2, (int64_t[]){1, 3}, kDLFloat, 32);
  DLTensor angles = tensor(data->angles, 2, (int64_t[]){1, 2}, kDLFloat, 32);
  DLTensor written = tensor(&data->written, 0, NULL, kDLInt, 64);
  DLTensor overflow = tensor(&data->overflow, 0, NULL, kDLUInt, 8);
  DLTensor status = tensor(&data->angle_status, 0, NULL, kDLUInt, 32);
  const curf_angle_convention convention = CURF_ANGLE_DEFAULTS;
  curf_angle_selection_requirements angle_req = {0};
  curf_tensor_requirements direction_req = {0};
  curf_processing_requirements req = {0};
  curf_error error = CURF_ERROR_INIT;
  curf_prepared_mvdr* prepared = NULL;
  const cudaStream_t stream = cudaStreamPerThread;
  int result = 1;
  if (curf_beamform_requirements(&x, &a, NULL, 0, &req, NULL, 0, &error) ||
      req.output.storage_bytes != sizeof(data->y) ||
      curf_beamform(&x, &a, NULL, &y, NULL, 0, stream, &error) ||
      curf_prepared_mvdr_create(&r, &prepared, stream, &error) ||
      curf_mvdr_prepared(prepared, &a, NULL, &w, &p, &s, stream, &error))
    goto done;
  if (cudaStreamSynchronize(stream) != cudaSuccess || data->status || data->y[0] != 0 ||
      data->y[1] != 0 || fabsf(data->p - 1) > 1e-6f || fabsf(data->w[3] - .5f) > 1e-6f)
    goto done;
  if (curf_estimate_mvdr_prepared_requirements(prepared,
                                               &a,
                                               &directions,
                                               NULL,
                                               1,
                                               NULL,
                                               0,
                                               CURF_ANGLE_SELECTION_REQUIRE_COMPLETE,
                                               convention,
                                               1,
                                               NULL,
                                               &direction_req,
                                               &angle_req,
                                               NULL,
                                               0,
                                               &error) ||
      direction_req.storage_bytes != sizeof(uint32_t) ||
      angle_req.angles.storage_bytes != sizeof(data->angles) ||
      curf_estimate_mvdr_prepared(prepared,
                                  &a,
                                  &directions,
                                  NULL,
                                  1,
                                  NULL,
                                  NULL,
                                  &s,
                                  &angles,
                                  &written,
                                  &overflow,
                                  &status,
                                  0,
                                  CURF_ANGLE_SELECTION_REQUIRE_COMPLETE,
                                  convention,
                                  stream,
                                  &error) ||
      cudaStreamSynchronize(stream) != cudaSuccess || data->status || data->angle_status ||
      data->written != 1 || data->overflow || data->angles[0] != 0 || data->angles[1] != 0)
    goto done;
  result = 0;
done:
  if (result) fprintf(stderr, "Beamforming consumer: %s\n", error.message);
  if (curf_prepared_mvdr_destroy(prepared, &error)) result = 1;
  if (cudaFree(data) != cudaSuccess) result = 1;
  return result;
}

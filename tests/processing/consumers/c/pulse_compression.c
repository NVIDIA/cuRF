// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/signal/pulse_compression.h"

#include <math.h>
#include <stdio.h>

#include "curf/coordinates/pulsed_axes.h"

int main(void) {
  float* values = NULL;
  uint32_t* flag = NULL;
  curf_prepared_pulse_compression* prepared = NULL;
  int64_t samples = 3, taps = 2, bins = 4, shape = 0;
  DLTensor input = {NULL, {kDLCUDAManaged, 0}, 1, {kDLComplex, 64, 1}, &samples, NULL, 0};
  DLTensor ref = input, out = input, status = input, range = input;
  ref.shape = &taps;
  out.shape = &bins;
  status.ndim = 0;
  status.shape = NULL;
  status.dtype = (DLDataType){kDLUInt, 32, 1};
  range.shape = &bins;
  range.dtype = (DLDataType){kDLFloat, 32, 1};
  curf_error error = CURF_ERROR_INIT;
  curf_processing_requirements requirements = {0};
  int result = 1;
  if (curf_pulse_compress_requirements(&input,
                                       &ref,
                                       0,
                                       CURF_COMPRESSION_FULL,
                                       CURF_COMPRESSION_NONE,
                                       &requirements,
                                       &shape,
                                       1,
                                       &error) != CURF_SUCCESS ||
      shape != bins || requirements.validation_status.storage_bytes != sizeof(*flag))
    goto cleanup;
  if (cudaMallocManaged((void**)&values, 22 * sizeof(float), cudaMemAttachGlobal) != cudaSuccess ||
      cudaMallocManaged((void**)&flag, sizeof(*flag), cudaMemAttachGlobal) != cudaSuccess)
    goto cleanup;
  input.data = values;
  ref.data = values + 6;
  out.data = values + 10;
  range.data = values + 18;
  status.data = flag;
  for (int i = 0; i < 10; ++i) values[i] = 0;
  values[2] = 1;
  values[6] = 1;
  values[9] = 1;
  if (curf_pulse_compress(&input,
                          &ref,
                          &out,
                          &status,
                          0,
                          CURF_COMPRESSION_FULL,
                          CURF_COMPRESSION_NONE,
                          cudaStreamPerThread,
                          &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess || *flag != CURF_REFERENCE_SUCCESS)
    goto cleanup;
  if (fabsf(values[13] + 1) > 1e-6f || fabsf(values[14] - 1) > 1e-6f) goto cleanup;
  /* A one-element vector accepts scalar status while requirements report rank zero. */
  int64_t one = 1;
  status.ndim = 1;
  status.shape = &one;
  if (curf_pulse_compress(&input,
                          &ref,
                          &out,
                          &status,
                          0,
                          CURF_COMPRESSION_FULL,
                          CURF_COMPRESSION_NONE,
                          cudaStreamPerThread,
                          &error) != CURF_SUCCESS)
    goto cleanup;
  if (curf_prepared_pulse_compression_create(&input,
                                             &ref,
                                             0,
                                             CURF_COMPRESSION_FULL,
                                             CURF_COMPRESSION_NONE,
                                             cudaStreamPerThread,
                                             &prepared,
                                             &error) != CURF_SUCCESS ||
      curf_prepared_pulse_compression_run(prepared,
                                          &input,
                                          &out,
                                          &status,
                                          cudaStreamPerThread,
                                          &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
      *flag != CURF_REFERENCE_SUCCESS || fabsf(values[13] + 1) > 1e-6f)
    goto cleanup;
  if (curf_generate_pulsed_range_axis(&range, 1e7, -1e-7, 3e8, cudaStreamPerThread, &error) !=
          CURF_SUCCESS ||
      fabsf(values[18] + 15) > 1e-5f || fabsf(values[19]) > 1e-5f)
    goto cleanup;
  curf_weighted_compression_requirements prepared_req = {0};
  shape = 0;
  if (curf_prepared_pulse_compression_requirements(prepared,
                                                   &prepared_req,
                                                   &shape,
                                                   1,
                                                   NULL,
                                                   0,
                                                   &error) != CURF_SUCCESS ||
      shape != bins || prepared_req.first_lag != -1 ||
      prepared_req.tensors.validation_status.ndim != 0)
    goto cleanup;
  shape = 99;
  if (curf_prepared_pulse_compression_requirements(prepared,
                                                   &prepared_req,
                                                   &shape,
                                                   0,
                                                   NULL,
                                                   0,
                                                   &error) != CURF_ERROR_INVALID_ARGUMENT ||
      shape != 99 || prepared_req.first_lag != -1)
    goto cleanup;
  if (curf_prepared_pulse_compression_wait_for_graph_retirement(prepared, &error) != CURF_SUCCESS ||
      curf_prepared_pulse_compression_close(&prepared, &error) != CURF_SUCCESS || prepared)
    goto cleanup;
  const curf_window_spec window = CURF_WINDOW_DEFAULTS;
  const curf_pulse_weighting weighting = {2, &window, NULL, CURF_SPECTRUM_UNCENTERED, 1, -.5, .5};
  curf_weighted_compression_requirements weighted_req = {0};
  if (curf_pulse_compress_weighted_requirements(&input,
                                                &ref,
                                                &weighting,
                                                0,
                                                CURF_COMPRESSION_FULL,
                                                CURF_COMPRESSION_NONE,
                                                &weighted_req,
                                                &shape,
                                                1,
                                                NULL,
                                                0,
                                                &error) != CURF_SUCCESS ||
      shape != bins || weighted_req.first_lag != -1 ||
      curf_pulse_compress_weighted(&input,
                                   &ref,
                                   &weighting,
                                   &out,
                                   &status,
                                   0,
                                   CURF_COMPRESSION_FULL,
                                   CURF_COMPRESSION_NONE,
                                   cudaStreamPerThread,
                                   &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
      *flag != CURF_REFERENCE_SUCCESS || fabsf(values[13] + 1) > 1e-6f)
    goto cleanup;
  result = 0;

cleanup:
  curf_prepared_pulse_compression_destroy(prepared);
  if (result) fprintf(stderr, "D1 C consumer failed: %s\n", error.message);
  if (values) cudaFree(values);
  if (flag) cudaFree(flag);
  return result;
}

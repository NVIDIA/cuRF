// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <curf/curf.h>
#include <math.h>
#include <stdio.h>

enum { channels = 4, scans = 3 };

typedef struct Storage {
  _Alignas(8) float samples[2 * channels], responses[2 * scans * channels];
  _Alignas(8) float covariance[2 * channels * channels], loaded[2 * channels * channels];
  _Alignas(8) float eigenvectors[2 * channels * channels];
  float eigenvalues[channels], scan_angles[scans][2], directions[scans][3];
  float power[scans], angles[1][2], residual;
  uint8_t valid[scans], overflow;
  int64_t written, looks;
  int32_t sources;
  uint32_t status;
} Storage;

static DLTensor tensor(void* data, int32_t rank, int64_t* shape, uint8_t code, uint8_t bits) {
  return (DLTensor){data, {kDLCUDAManaged, 0}, rank, {code, bits, 1}, shape, NULL, 0};
}

static void reset_angle_outputs(Storage* data) {
  data->angles[0][0] = NAN;
  data->angles[0][1] = NAN;
  data->written = -1;
  data->overflow = UINT8_MAX;
  data->status = UINT32_MAX;
}

static int angles_match(const Storage* data, double azimuth, cudaStream_t stream) {
  return cudaStreamSynchronize(stream) == cudaSuccess && data->status == 0 && data->written == 1 &&
         !data->overflow && fabs(data->angles[0][0] - azimuth) < 2e-4 &&
         fabs(data->angles[0][1]) < 2e-4;
}

#define CHECK_CALL(call)                                 \
  do {                                                   \
    if ((call) != CURF_SUCCESS) {                        \
      fprintf(stderr, "%s: %s\n", #call, error.message); \
      goto cleanup;                                      \
    }                                                    \
  } while (0)

int main(void) {
  const double azimuth[] = {-.5235987755982988, 0, .5235987755982988}, elevation[] = {0};
  const double peak = azimuth[scans - 1];
  const curf_angle_convention convention = CURF_ANGLE_DEFAULTS;
  const curf_direction axis = {0, 1, 0}, reference = {1, 0, 0};
  const uint8_t complete = CURF_ANGLE_SELECTION_REQUIRE_COMPLETE;
  const cudaStream_t stream = cudaStreamPerThread;
  curf_error error = CURF_ERROR_INIT;
  curf_array_position positions[channels];
  uint64_t count = 0;
  int64_t selected[channels];
  Storage* data = NULL;
  int result = 1;
  if (cudaMallocManaged((void**)&data, sizeof(*data), cudaMemAttachGlobal) != cudaSuccess) return 1;
  // A +30 degree plane wave on a half-wavelength y-axis ULA has phase steps of pi/2.
  *data = (Storage){.samples = {1, 0, 0, 1, -1, 0, 0, -1}};
  for (int i = 0; i < scans; ++i) data->scan_angles[i][0] = (float)azimuth[i];

  CHECK_CALL(curf_uniform_linear(channels,
                                 .5,
                                 axis,
                                 (curf_array_position){0, 0, 0},
                                 1,
                                 positions,
                                 channels,
                                 &count,
                                 &error));
  if (count != channels) goto cleanup;
  const curf_array_view array = {positions, count, 1};
  CHECK_CALL(curf_select_uniform_subarray(array,
                                          NULL,
                                          0,
                                          channels,
                                          selected,
                                          NULL,
                                          channels,
                                          &count,
                                          &error));
  if (count != channels || selected[0] != 0 || selected[channels - 1] != channels - 1) goto cleanup;

  const DLTensor scan_angles = tensor(data->scan_angles, 2, (int64_t[]){scans, 2}, kDLFloat, 32);
  const DLTensor directions = tensor(data->directions, 2, (int64_t[]){scans, 3}, kDLFloat, 32);
  const DLTensor valid = tensor(data->valid, 1, (int64_t[]){scans}, kDLUInt, 8);
  const DLTensor responses =
      tensor(data->responses, 2, (int64_t[]){scans, channels}, kDLComplex, 64);
  const DLTensor response = tensor(data->responses + 2 * (scans - 1) * channels,
                                   1,
                                   (int64_t[]){channels},
                                   kDLComplex,
                                   64);
  const DLTensor samples = tensor(data->samples, 2, (int64_t[]){channels, 1}, kDLComplex, 64);
  const DLTensor covariance =
      tensor(data->covariance, 2, (int64_t[]){channels, channels}, kDLComplex, 64);
  const DLTensor loaded = tensor(data->loaded, 2, (int64_t[]){channels, channels}, kDLComplex, 64);
  const DLTensor vectors =
      tensor(data->eigenvectors, 2, (int64_t[]){channels, channels}, kDLComplex, 64);
  const DLTensor values = tensor(data->eigenvalues, 1, (int64_t[]){channels}, kDLFloat, 32);
  const DLTensor power = tensor(data->power, 1, (int64_t[]){scans}, kDLFloat, 32);
  const DLTensor grid = tensor(data->power, 2, (int64_t[]){scans, 1}, kDLFloat, 32);
  const DLTensor angles = tensor(data->angles, 2, (int64_t[]){1, 2}, kDLFloat, 32);
  const DLTensor baseline = tensor(data->angles, 1, (int64_t[]){2}, kDLFloat, 32);
  const DLTensor looks = tensor(&data->looks, 0, NULL, kDLInt, 64);
  const DLTensor sources = tensor(&data->sources, 0, NULL, kDLInt, 32);
  const DLTensor written = tensor(&data->written, 0, NULL, kDLInt, 64);
  const DLTensor overflow = tensor(&data->overflow, 0, NULL, kDLUInt, 8);
  const DLTensor status = tensor(&data->status, 0, NULL, kDLUInt, 32);
  const DLTensor residual = tensor(&data->residual, 0, NULL, kDLFloat, 32);

  CHECK_CALL(
      curf_angles_to_directions(&scan_angles, &directions, &valid, convention, stream, &error));
  CHECK_CALL(
      curf_steering_vectors(array, &directions, NULL, &responses, &valid, NULL, stream, &error));
  CHECK_CALL(curf_covariance(&samples, NULL, NULL, &covariance, &looks, NULL, stream, &error));
  const int64_t subarray_counts[] = {1};
  CHECK_CALL(curf_spatial_smoothing(&covariance,
                                    array,
                                    NULL,
                                    &loaded,
                                    NULL,
                                    subarray_counts,
                                    1,
                                    0,
                                    stream,
                                    &error));
  CHECK_CALL(curf_forward_backward_average(&loaded, array, NULL, &vectors, NULL, stream, &error));
  CHECK_CALL(curf_diagonal_load_relative(&vectors, NULL, &loaded, NULL, .25, stream, &error));
  if (cudaStreamSynchronize(stream) != cudaSuccess || fabsf(data->loaded[0] - 1.25f) > 2e-5f ||
      fabsf(data->loaded[3] + 1) > 2e-5f)
    goto cleanup;
  CHECK_CALL(curf_diagonal_load_absolute(&covariance, NULL, &loaded, NULL, .25, stream, &error));
  CHECK_CALL(curf_covariance_eigendecompose(&loaded,
                                            NULL,
                                            &values,
                                            &vectors,
                                            &status,
                                            NULL,
                                            stream,
                                            &error));
  if (cudaStreamSynchronize(stream) != cudaSuccess || data->status || data->looks != 1 ||
      fabsf(data->eigenvalues[0] - .25f) > 2e-5f || fabsf(data->eigenvalues[3] - 4.25f) > 2e-5f)
    goto cleanup;
  CHECK_CALL(curf_estimate_num_sources_eft(&values,
                                           &looks,
                                           NULL,
                                           &sources,
                                           &status,
                                           NULL,
                                           .05,
                                           2,
                                           0,
                                           stream,
                                           &error));
  if (cudaStreamSynchronize(stream) != cudaSuccess || data->sources ||
      data->status != CURF_EFT_INSUFFICIENT_LOOKS)
    goto cleanup;

  CHECK_CALL(curf_music_spectrum_from_eigendecomposition(&values,
                                                         &vectors,
                                                         &responses,
                                                         &valid,
                                                         NULL,
                                                         1,
                                                         NULL,
                                                         &power,
                                                         &status,
                                                         NULL,
                                                         stream,
                                                         &error));
  if (cudaStreamSynchronize(stream) != cudaSuccess || data->status ||
      data->power[2] < 100 * fmaxf(data->power[0], data->power[1]))
    goto cleanup;
  reset_angle_outputs(data);
  CHECK_CALL(curf_estimate_music_from_covariance(&loaded,
                                                 &responses,
                                                 &directions,
                                                 &valid,
                                                 NULL,
                                                 1,
                                                 NULL,
                                                 &power,
                                                 &angles,
                                                 &written,
                                                 &overflow,
                                                 &status,
                                                 NULL,
                                                 0,
                                                 complete,
                                                 convention,
                                                 stream,
                                                 &error));
  if (!angles_match(data, peak, stream)) goto cleanup;

  const uint8_t ordering = CURF_ANGLE_SELECTION_NATIVE;
  reset_angle_outputs(data);
  CHECK_CALL(curf_estimate_root_music_from_covariance(&loaded,
                                                      array,
                                                      reference,
                                                      NULL,
                                                      1,
                                                      NULL,
                                                      &angles,
                                                      &written,
                                                      &overflow,
                                                      &status,
                                                      NULL,
                                                      ordering,
                                                      complete,
                                                      convention,
                                                      stream,
                                                      &error));
  if (!angles_match(data, peak, stream)) goto cleanup;
  reset_angle_outputs(data);
  CHECK_CALL(curf_estimate_esprit_from_covariance(&loaded,
                                                  array,
                                                  reference,
                                                  NULL,
                                                  1,
                                                  NULL,
                                                  &angles,
                                                  &written,
                                                  &overflow,
                                                  &status,
                                                  NULL,
                                                  ordering,
                                                  complete,
                                                  convention,
                                                  stream,
                                                  &error));
  if (!angles_match(data, peak, stream)) goto cleanup;

  CHECK_CALL(curf_bartlett_spectrum_from_covariance(&covariance,
                                                    &responses,
                                                    &valid,
                                                    NULL,
                                                    &power,
                                                    NULL,
                                                    stream,
                                                    &error));
  if (cudaStreamSynchronize(stream) != cudaSuccess || fabsf(data->power[2] - 16) > 2e-5f ||
      fabsf(data->power[0]) > 2e-5f || fabsf(data->power[1]) > 2e-5f)
    goto cleanup;
  reset_angle_outputs(data);
  CHECK_CALL(curf_select_list_angles(&power,
                                     &directions,
                                     &valid,
                                     NULL,
                                     1,
                                     NULL,
                                     &angles,
                                     &written,
                                     &overflow,
                                     &status,
                                     NULL,
                                     0,
                                     complete,
                                     convention,
                                     stream,
                                     &error));
  if (!angles_match(data, peak, stream)) goto cleanup;
  reset_angle_outputs(data);
  CHECK_CALL(curf_select_grid_angles(&grid,
                                     azimuth,
                                     scans,
                                     elevation,
                                     1,
                                     NULL,
                                     NULL,
                                     1,
                                     NULL,
                                     &angles,
                                     &written,
                                     &overflow,
                                     &status,
                                     NULL,
                                     0,
                                     complete,
                                     convention,
                                     0,
                                     stream,
                                     &error));
  if (!angles_match(data, peak, stream)) goto cleanup;
  reset_angle_outputs(data);
  CHECK_CALL(curf_estimate_bartlett_from_covariance(&covariance,
                                                    &responses,
                                                    &directions,
                                                    &valid,
                                                    NULL,
                                                    1,
                                                    NULL,
                                                    NULL,
                                                    &angles,
                                                    &written,
                                                    &overflow,
                                                    &status,
                                                    NULL,
                                                    0,
                                                    complete,
                                                    convention,
                                                    stream,
                                                    &error));
  if (!angles_match(data, peak, stream)) goto cleanup;
  CHECK_CALL(curf_rank_one_residual(&samples,
                                    &response,
                                    NULL,
                                    NULL,
                                    &residual,
                                    &status,
                                    NULL,
                                    stream,
                                    &error));
  if (cudaStreamSynchronize(stream) != cudaSuccess || data->status || fabsf(data->residual) > 1e-6f)
    goto cleanup;
  CHECK_CALL(curf_rank_one_residual_from_angles(&samples,
                                                &baseline,
                                                NULL,
                                                array,
                                                convention,
                                                NULL,
                                                &residual,
                                                &status,
                                                NULL,
                                                stream,
                                                &error));
  if (cudaStreamSynchronize(stream) != cudaSuccess || data->status || fabsf(data->residual) > 1e-6f)
    goto cleanup;
  result = 0;

cleanup:
  if (result) fprintf(stderr, "F3 C consumer failed\n");
  (void)cudaStreamSynchronize(stream);
  (void)cudaFree(data);
  return result;
}

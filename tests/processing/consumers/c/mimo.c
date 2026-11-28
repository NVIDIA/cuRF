// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <curf/curf.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>

typedef struct Storage {
  float chronological[4], split[4];
  float spectrum[4], samples[4];
  int64_t indices[2], count;
  uint8_t valid;
  uint32_t status;
} Storage;

static DLTensor tensor(void* data, int32_t rank, int64_t* shape, uint8_t code, uint8_t bits) {
  DLTensor value = {data, {kDLCUDAManaged, 0}, rank, {code, bits, 1}, shape, NULL, 0};
  return value;
}

int main(void) {
  Storage* buffer = NULL;
  int result = 1;
  const int64_t firing[] = {1, 0};
  curf_tdm_virtual_channel_assembly* prepared = NULL;
  const curf_array_position tx[] = {{0, 0, 0}, {1, 0, 0}}, rx[] = {{0, 0, 0}};
  const curf_virtual_geometry array = {tx, 2, rx, 1, CURF_ASSEMBLY_KEEP_ALL};
  const curf_tdm_geometry geometry = {array, {firing, 2}};
  const cudaStream_t stream = cudaStreamPerThread;
  curf_error error = CURF_ERROR_INIT;
  curf_tensor_requirements layout = {0};
  curf_snapshot_requirements snapshot = {0};
  const curf_snapshot_options options = {0, 0, CURF_SNAPSHOT_WRAP, CURF_SNAPSHOT_SHIFT};
  int64_t layout_shape[2], snapshot_shape[5];

  if (cudaMallocManaged((void**)&buffer, sizeof(*buffer), cudaMemAttachGlobal) != cudaSuccess)
    return 1;
  *buffer = (Storage){.chronological = {1, 2, 3, 4}, .spectrum = {2, 0, 3, 0}, .count = 1};
  DLTensor time = tensor(buffer->chronological, 1, (int64_t[]){4}, kDLFloat, 32);
  DLTensor split = tensor(buffer->split, 2, (int64_t[]){2, 2}, kDLFloat, 32);
  DLTensor spectrum = tensor(buffer->spectrum, 4, (int64_t[]){2, 1, 1, 1}, kDLComplex, 64);
  DLTensor selection = tensor(buffer->indices, 2, (int64_t[]){1, 2}, kDLInt, 64);
  DLTensor count = tensor(&buffer->count, 0, NULL, kDLInt, 64);
  DLTensor samples = tensor(buffer->samples, 3, (int64_t[]){1, 2, 1}, kDLComplex, 64);
  DLTensor mask = tensor(&buffer->valid, 2, (int64_t[]){1, 1}, kDLUInt, 8);
  DLTensor status = tensor(&buffer->status, 0, NULL, kDLUInt, 32);

  if (curf_deinterleave_tdm_requirements(&time,
                                         &layout,
                                         layout_shape,
                                         2,
                                         (curf_tdm_schedule){firing, 2},
                                         0,
                                         0,
                                         &error) != CURF_SUCCESS ||
      layout.ndim != 2 || layout_shape[0] != 2 || layout_shape[1] != 2 ||
      curf_deinterleave_tdm(&time, &split, (curf_tdm_schedule){firing, 2}, 0, 0, stream, &error) !=
          CURF_SUCCESS ||
      curf_gather_tdm_snapshots_with_geometry_requirements(&spectrum,
                                                           &selection,
                                                           NULL,
                                                           &count,
                                                           &snapshot,
                                                           snapshot_shape,
                                                           5,
                                                           geometry,
                                                           CURF_ASSUME_PRINCIPAL_INTERVAL,
                                                           CURF_SPECTRUM_CENTERED,
                                                           options,
                                                           &error) != CURF_SUCCESS ||
      snapshot.samples.storage_bytes != sizeof(buffer->samples) ||
      curf_gather_tdm_snapshots_with_geometry(&spectrum,
                                              &selection,
                                              NULL,
                                              &count,
                                              &samples,
                                              &mask,
                                              &status,
                                              geometry,
                                              CURF_ASSUME_PRINCIPAL_INTERVAL,
                                              CURF_SPECTRUM_CENTERED,
                                              options,
                                              stream,
                                              &error) != CURF_SUCCESS)
    goto cleanup;
  if (cudaStreamSynchronize(stream) != cudaSuccess || buffer->split[0] != 2 ||
      buffer->split[1] != 4 || buffer->split[2] != 1 || buffer->split[3] != 3 ||
      buffer->samples[0] != 2 || buffer->samples[2] != 3 || buffer->valid != 1 ||
      buffer->status != 0)
    goto cleanup;

  curf_tdm_geometry short_geometry = geometry;
  short_geometry.schedule.transmitters = 1;
  if (curf_tdm_virtual_channel_assembly_create(short_geometry, stream, &prepared, &error) !=
          CURF_ERROR_INVALID_ARGUMENT ||
      prepared != NULL || curf_tdm_virtual_channel_assembly_as_virtual(NULL) != NULL ||
      curf_tdm_virtual_channel_assembly_create(geometry, stream, &prepared, &error) != CURF_SUCCESS)
    goto cleanup;
  uint64_t channels = 0;
  if (curf_virtual_channel_assembly_geometry(curf_tdm_virtual_channel_assembly_as_virtual(prepared),
                                             1.0,
                                             NULL,
                                             0,
                                             &channels,
                                             &error) != CURF_SUCCESS ||
      channels != 2 ||
      curf_gather_tdm_snapshots(&spectrum,
                                &selection,
                                NULL,
                                &count,
                                prepared,
                                &samples,
                                &mask,
                                &status,
                                CURF_ASSUME_PRINCIPAL_INTERVAL,
                                CURF_SPECTRUM_CENTERED,
                                options,
                                stream,
                                &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess || buffer->samples[0] != 2 ||
      buffer->samples[2] != 3 || buffer->status != 0 || buffer->valid != 1)
    goto cleanup;

  const int64_t duplicate[] = {0, 0};
  DLTensor alias = split;
  alias.data = time.data;
  if (curf_deinterleave_tdm_requirements(&time,
                                         &layout,
                                         NULL,
                                         0,
                                         (curf_tdm_schedule){duplicate, 2},
                                         0,
                                         0,
                                         &error) != CURF_ERROR_INVALID_ARGUMENT ||
      curf_deinterleave_tdm_requirements(&time,
                                         &layout,
                                         NULL,
                                         0,
                                         (curf_tdm_schedule){firing, 2},
                                         1,
                                         0,
                                         &error) != CURF_ERROR_INVALID_ARGUMENT ||
      curf_deinterleave_tdm(&time, &alias, (curf_tdm_schedule){firing, 2}, 0, 0, stream, &error) !=
          CURF_ERROR_INVALID_ARGUMENT)
    goto cleanup;
  const double offsets[] = {0.0, 0.5};
  const curf_ddm_band_spec bands = {offsets, 2, 0};
  curf_ddm_power_requirements power_requirements = {0};
  DLTensor mixed = tensor(buffer->spectrum, 3, (int64_t[]){1, 2, 1}, kDLComplex, 64);
  DLTensor power = tensor(buffer->split, 2, (int64_t[]){1, 1}, kDLFloat, 32);
  if (curf_fold_ddm_power_requirements(&mixed,
                                       bands,
                                       0,
                                       1,
                                       &power_requirements,
                                       layout_shape,
                                       2,
                                       &error) != CURF_SUCCESS ||
      power_requirements.nominal_looks != 2 ||
      curf_fold_ddm_power(&mixed, &power, bands, 0, 1, stream, &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess || buffer->split[0] != 13.f)
    goto cleanup;
  curf_ddm_band_requirements band_requirements = {0};
  curf_ddm_snapshot_requirements ddm_requirements = {0};
  const curf_virtual_channel_assembly* virtual_map =
      curf_tdm_virtual_channel_assembly_as_virtual(prepared);
  DLTensor separated = tensor(buffer->samples, 4, (int64_t[]){2, 1, 1, 1}, kDLComplex, 64);
  DLTensor codes = tensor(buffer->samples, 2, (int64_t[]){1, 2}, kDLComplex, 64);
  DLTensor correlated = tensor(buffer->chronological, 4, (int64_t[]){1, 1, 2, 1}, kDLComplex, 64);
  if (curf_demultiplex_ddm_bands_requirements(&mixed,
                                              bands,
                                              1,
                                              0,
                                              &band_requirements,
                                              NULL,
                                              0,
                                              &error) != CURF_SUCCESS ||
      band_requirements.centered_axis_start != 1 ||
      curf_demultiplex_ddm_bands(&mixed, NULL, &separated, bands, 1, 0, stream, &error) !=
          CURF_SUCCESS ||
      curf_gather_ddm_snapshots_requirements(&mixed,
                                             &selection,
                                             NULL,
                                             NULL,
                                             NULL,
                                             bands,
                                             array,
                                             CURF_ASSUME_PRINCIPAL_INTERVAL,
                                             options,
                                             &ddm_requirements,
                                             NULL,
                                             0,
                                             &error) != CURF_SUCCESS ||
      curf_gather_ddm_snapshots(&mixed,
                                &selection,
                                NULL,
                                NULL,
                                NULL,
                                &samples,
                                &mask,
                                &status,
                                bands,
                                array,
                                CURF_ASSUME_PRINCIPAL_INTERVAL,
                                options,
                                stream,
                                &error) != CURF_SUCCESS ||
      curf_gather_ddm_snapshots_prepared_requirements(&mixed,
                                                      &selection,
                                                      NULL,
                                                      NULL,
                                                      NULL,
                                                      bands,
                                                      virtual_map,
                                                      CURF_ASSUME_PRINCIPAL_INTERVAL,
                                                      options,
                                                      &ddm_requirements,
                                                      NULL,
                                                      0,
                                                      &error) != CURF_SUCCESS ||
      curf_gather_ddm_snapshots_prepared(&mixed,
                                         &selection,
                                         NULL,
                                         NULL,
                                         NULL,
                                         &samples,
                                         &mask,
                                         &status,
                                         bands,
                                         virtual_map,
                                         CURF_ASSUME_PRINCIPAL_INTERVAL,
                                         options,
                                         stream,
                                         &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess || buffer->status != 0 || buffer->valid != 1 ||
      buffer->samples[0] != 3.f || buffer->samples[2] != 2.f ||
      curf_generate_zadoff_chu_codes((int64_t[]){1}, 1, &codes, stream, &error) != CURF_SUCCESS ||
      curf_correlate_ddm_codes_requirements(&mixed, &codes, 1, 0, &layout, NULL, 0, &error) !=
          CURF_SUCCESS ||
      curf_correlate_ddm_codes(&mixed, &codes, &correlated, 1, 0, stream, &error) != CURF_SUCCESS ||
      cudaStreamSynchronize(stream) != cudaSuccess ||
      fabsf(buffer->chronological[0] - 2.5f) > 1e-5f ||
      fabsf(buffer->chronological[1] + 0.5f) > 1e-5f)
    goto cleanup;
  result = 0;

cleanup:
  if (result) fprintf(stderr, "F2 C consumer failed: %s\n", error.message);
  (void)cudaStreamSynchronize(stream);
  curf_tdm_virtual_channel_assembly_destroy(prepared);
  (void)cudaFree(buffer);
  return result;
}

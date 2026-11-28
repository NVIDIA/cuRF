// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/io/cphd.h"

#define VERIFY(expression)                                         \
  do {                                                             \
    if (!(expression)) {                                           \
      fprintf(stderr, "CPHD check failed at line %d\n", __LINE__); \
      return 1;                                                    \
    }                                                              \
  } while (0)

_Static_assert(sizeof(curf_cphd_sar_metadata_outputs) == 6 * sizeof(void*),
               "CPHD native metadata output view ABI");
_Static_assert(offsetof(curf_cphd_sar_metadata_outputs, signal) == 5 * sizeof(void*),
               "CPHD optional SIGNAL view offset");
_Static_assert(sizeof(curf_cphd_string) == 16, "CPHD borrowed string ABI");
_Static_assert(sizeof(curf_cphd_pvp_field) == 48, "CPHD field ABI");
_Static_assert(sizeof(curf_cphd_pvp_schema) == 24, "CPHD schema ABI");
_Static_assert(sizeof(curf_cphd_metadata) == 56, "CPHD metadata ABI");
_Static_assert(sizeof(curf_cphd_channel_info) == 48, "CPHD channel ABI");
_Static_assert(offsetof(curf_cphd_metadata, channel_count) == 48, "CPHD count offset");
_Static_assert(offsetof(curf_cphd_pvp_field, offset_bytes) == 32, "CPHD field offset");

/** @brief Exercise the real C11 file/diagnostic/CF8 boundary with independent fixture values. */
int main(int argc, char** argv) {
  VERIFY(argc == 3);
  VERIFY(strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) == 0);
  VERIFY(strcmp(curf_io_contract_digest(), CURF_CONTRACT_DIGEST) == 0);
  curf_error error = CURF_ERROR_INIT;
  curf_cphd_file* file = NULL;
  VERIFY(curf_cphd_open(argv[1], strlen(argv[1]), &file, &error) == CURF_SUCCESS);
  curf_cphd_metadata metadata;
  VERIFY(curf_cphd_get_metadata(file, &metadata, &error) == CURF_SUCCESS);
  VERIFY(metadata.channel_count == 2 && metadata.fourier_sign == -1 && metadata.has_amp_sf == 1);
  uint64_t signal = 0, pvp = 0;
  VERIFY(curf_cphd_read_sizes(file, &signal, &pvp, 1, 2, &error) == CURF_SUCCESS);
  VERIFY(signal == 48 && pvp == 80);
  int64_t shape[2] = {2, 3};
  int64_t strides[2] = {1, 4};
  float samples[28];
  for (int i = 0; i < 28; ++i) samples[i] = 99.0F;
  DLTensor tensor = {0};
  tensor.data = samples;
  tensor.device.device_type = kDLCPU;
  tensor.ndim = 2;
  tensor.dtype.code = kDLComplex;
  tensor.dtype.bits = 64;
  tensor.dtype.lanes = 1;
  tensor.shape = shape;
  tensor.strides = strides;
  tensor.byte_offset = 8;
  VERIFY(curf_cphd_read_signal_host(file, &tensor, 1, 1, 2, &error) == CURF_SUCCESS);
  VERIFY(samples[2] == 22.0F && samples[3] == -22.0F);
  VERIFY(samples[4] == -12.0F && samples[5] == 12.0F);
  VERIFY(samples[0] == 99.0F && samples[6] == 99.0F && samples[27] == 99.0F);
  VERIFY(curf_cphd_read_stored_signal(file, NULL, 0, 1, 3, 0, &error) == CURF_SUCCESS);
  VERIFY(curf_cphd_read_pvp_records(file, NULL, 0, 1, 4, 0, &error) == CURF_ERROR_INVALID_ARGUMENT);
  VERIFY(error.operation[0] && error.message[0]);
  curf_cphd_channel_info sentinel = {0};
  sentinel.vectors = 77;
  VERIFY(curf_cphd_get_channel(file, &sentinel, -1, NULL) == CURF_ERROR_INVALID_ARGUMENT);
  VERIFY(sentinel.vectors == 77);
  VERIFY(curf_cphd_close(&file, &error) == CURF_SUCCESS && file == NULL);
  VERIFY(curf_cphd_close(&file, &error) == CURF_SUCCESS && error.message[0] == 0);
  VERIFY(curf_cphd_open(argv[2], strlen(argv[2]), &file, &error) == CURF_SUCCESS);
  double frequencies[2] = {0, 0};
  int64_t frequency_shape[1] = {2};
  DLTensor frequency = {0};
  frequency.data = frequencies;
  frequency.device.device_type = kDLCPU;
  frequency.ndim = 1;
  frequency.dtype.code = kDLFloat;
  frequency.dtype.bits = 64;
  frequency.dtype.lanes = 1;
  frequency.shape = frequency_shape;
  curf_cphd_sar_metadata_outputs native = {0};
  native.frequency_origin_hz = &frequency;
  VERIFY(curf_cphd_read_sar_metadata(file, &native, 1, 2, 2, &error) == CURF_SUCCESS);
  VERIFY(frequencies[0] == 9601000014.0 && frequencies[1] == 9601000021.0);
  VERIFY(curf_cphd_close(&file, &error) == CURF_SUCCESS);
  puts("CPHD C11 values, strides, exact counts and diagnostics passed");
  return 0;
}

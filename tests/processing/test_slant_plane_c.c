// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdio.h>
#include <string.h>

#include "curf/abi.h"
#include "curf/contract.h"
#include "curf/io/cphd.h"
#include "curf/io/sicd_slant_plane.h"
#include "curf/signal/sar_slant_plane.h"

static curf_sicd_string convert(curf_cphd_string input) {
  return (curf_sicd_string){input.data, input.size};
}

int main(int argc, char** argv) {
  enum { P = 128 };
  curf_error error = CURF_ERROR_INIT;
  curf_cphd_file* file = NULL;
  curf_sar_slant_plane_setup* setup = NULL;
  curf_sicd_metadata* metadata = NULL;
  int result = 1;
  if (argc != 2 || strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) ||
      strcmp(curf_io_contract_digest(), CURF_CONTRACT_DIGEST) ||
      strcmp(curf_sicd_contract_digest(), CURF_CONTRACT_DIGEST))
    return 1;
  if (curf_cphd_open(argv[1], strlen(argv[1]), &file, &error) != CURF_SUCCESS) goto done;

  double xyz[5][P * 3], scalars[6][P];
  int64_t shape[] = {P, 3};
  DLTensor positions[5] = {0}, vectors[6] = {0};
  for (int i = 0; i < 5; ++i)
    positions[i] = (DLTensor){xyz[i], {kDLCPU, 0}, 2, {kDLFloat, 64, 1}, shape, NULL, 0};
  for (int i = 0; i < 6; ++i)
    vectors[i] = (DLTensor){scalars[i], {kDLCPU, 0}, 1, {kDLFloat, 64, 1}, shape, NULL, 0};
  const curf_cphd_spotlight_outputs outputs = {
      .sar = {&positions[0], &positions[1], &positions[2], &vectors[0], &vectors[1], NULL},
      .tx_time_s = &vectors[2],
      .rx_time_s = &vectors[3],
      .fx_min_hz = &vectors[4],
      .fx_max_hz = &vectors[5],
      .tx_velocity_mps = &positions[3],
      .rx_velocity_mps = &positions[4]};
  curf_cphd_spotlight_metadata source;
  if (curf_cphd_read_spotlight(file, &outputs, &source, 0, 0, P, &error) != CURF_SUCCESS) goto done;
  const curf_sar_aperture_inputs aperture =
      {&positions[0], &positions[1], &positions[2], &vectors[0], &vectors[1], 64, 65};
  const curf_sar_spotlight_support support =
      {&vectors[2], &vectors[3], &vectors[4], &vectors[5], &positions[3], &positions[4]};
  const curf_sar_slant_plane_request request = {{source.srp_m[0], source.srp_m[1], source.srp_m[2]},
                                                31,
                                                37,
                                                .85,
                                                1,
                                                CURF_BACKPROJECTION_EFFECTIVE_CENTER,
                                                .02,
                                                .1};
  curf_sar_slant_plane_view view;
  if (curf_sar_slant_plane_resolve(&aperture, &support, &request, &setup, &error) != CURF_SUCCESS ||
      curf_sar_slant_plane_get(setup, &view, &error) != CURF_SUCCESS || view.product.arp.order != 2)
    goto done;

  const curf_sicd_slant_plane_collection collection = {
      .collector = convert(source.collector),
      .core_name = convert(source.core_name),
      .classification = convert(source.classification),
      .collect_start = {"2026-01-01T01:30:00.123+01:30", 29},
      .tx_polarization = convert(source.tx_polarization),
      .rx_polarization = convert(source.rx_polarization),
      .duration_s = source.collect_duration_s,
      .collected_min_hz = source.collected_min_hz,
      .collected_max_hz = source.collected_max_hz};
  curf_sicd_slant_plane_provenance provenance = {.nitf_station = {"cuRF", sizeof("cuRF") - 1},
                                                 .nitf_file_timestamp = {"20260101000000", 14},
                                                 .nitf_classification = {"U", 1},
                                                 .processing = {"backprojection", 14},
                                                 .corner_height_m = NULL};
  curf_sicd_info info;
  if (curf_sicd_metadata_create_slant_plane(&view.product,
                                            &collection,
                                            &provenance,
                                            &metadata,
                                            &error) != CURF_SUCCESS ||
      curf_sicd_metadata_get_info(metadata, &info, &error) != CURF_SUCCESS ||
      info.rows != request.rows || info.columns != request.columns)
    goto done;
  const curf_sicd_entry* entries = NULL;
  uint64_t count = 0;
  if (curf_sicd_metadata_get_entries(metadata, &entries, &count, &error) != CURF_SUCCESS) goto done;
  int image_timestamp = 0;
  for (uint64_t i = 0; i < count; ++i) {
    if (entries[i].kind == CURF_SICD_IMAGE_FIELD && entries[i].name.size == 6 &&
        memcmp(entries[i].name.data, "IDATIM", 6) == 0 && entries[i].value.size == 14 &&
        memcmp(entries[i].value.data, "20260101000000", 14) == 0)
      image_timestamp = 1;
  }
  if (!image_timestamp || source.classification.size != 12 ||
      memcmp(source.classification.data, "UNCLASSIFIED", 12) != 0)
    goto done;
  provenance.nitf_file_timestamp = (curf_sicd_string){"20260230000000", 14};
  curf_sicd_metadata* const original = metadata;
  if (curf_sicd_metadata_create_slant_plane(&view.product,
                                            &collection,
                                            &provenance,
                                            &metadata,
                                            &error) != CURF_ERROR_INVALID_ARGUMENT ||
      metadata != original)
    goto done;
  result = 0;

done:
  if (result) fprintf(stderr, "C11 slant-plane authoring: %s\n", error.message);
  curf_sicd_metadata_destroy(&metadata);
  curf_sar_slant_plane_destroy(&setup);
  curf_cphd_close(&file, &error);
  return result;
}

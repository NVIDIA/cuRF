// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdio.h>
#include <string.h>

#include "common/cphd_scene.h"
#include "curf/abi.h"
#include "curf/io/cphd_device.h"

/** @brief Bounded CPHD-to-image composition through the installed C11 interface. */
int main(int argc, char** argv) {
  if (argc < 2) {
    fprintf(stderr, "CPHD path is required\n");
    return 1;
  }
  if (strcmp(curf_contract_digest(), CURF_CONTRACT_DIGEST) ||
      strcmp(curf_io_contract_digest(), CURF_CONTRACT_DIGEST))
    return 1;
  curf_cphd_file* file = NULL;
  curf_error error = CURF_ERROR_INIT;
  CphdExampleScene scene = {0};
  CphdExampleGpu gpu = {0};
  curf_status status = curf_cphd_open(argv[1], strlen(argv[1]), &file, &error);
  int result = 1;
  if (cphd_example_status(status, &error) || cphd_example_scene(file, argc, argv, &scene) ||
      cphd_example_allocate(&scene, &gpu))
    goto done;
  curf_sar_range_profile_sampling sampling;
  status = curf_derive_sar_range_sampling(&sampling,
                                          scene.first_frequency,
                                          scene.frequency_step,
                                          scene.samples,
                                          scene.fft_length,
                                          &error);
  if (cphd_example_status(status, &error)) goto done;
  status = curf_cphd_read_signal_device(file,
                                        &gpu.history_view,
                                        scene.channel,
                                        scene.first,
                                        scene.count,
                                        gpu.stream,
                                        &error);
  if (cphd_example_status(status, &error)) goto done;
  status = curf_sar_range_compress(&gpu.history_view,
                                   NULL,
                                   &gpu.profile_view,
                                   NULL,
                                   scene.fft_length,
                                   CURF_FFT_BACKWARD,
                                   gpu.stream,
                                   &error);
  if (cphd_example_status(status, &error)) goto done;
  const DLTensor* rx =
      scene.formation.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX ? &gpu.receive_view : NULL;
  status = curf_backproject_configured(&gpu.profile_view,
                                       &gpu.position_view,
                                       rx,
                                       &gpu.reference_view,
                                       NULL,
                                       &scene.grid,
                                       &gpu.image_view,
                                       sampling.range_spacing_m,
                                       sampling.range_origin_m,
                                       sampling.phase_reference_frequency_hz,
                                       &scene.formation,
                                       gpu.stream,
                                       &error);
  if (cphd_example_status(status, &error)) goto done;
  result = cphd_example_print(&scene, &gpu);
done:
  status = curf_cphd_close(&file, &error);
  if (cphd_example_status(status, &error)) result = 1;
  cphd_example_release(&scene, &gpu);
  return result;
}

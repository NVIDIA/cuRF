// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_TESTS_CONSUMERS_COMMON_CPHD_SCENE_H_
#define CURF_TESTS_CONSUMERS_COMMON_CPHD_SCENE_H_
#include <cuda_runtime_api.h>
#include <stdint.h>

#include "curf/io/cphd.h"
#include "curf/signal/sar.h"
#ifdef __cplusplus
extern "C" {
#endif

/** @brief Application-owned selection and explicit ECEF grid; no product metadata is invented. */
typedef struct CphdExampleScene {
  int64_t channel, first, count, samples, fft_length;
  curf_backprojection_config formation;
  double first_frequency, frequency_step;
  double* positions;
  double* receive;
  double* references;
  curf_image_grid grid;
} CphdExampleScene;

/** @brief Caller-owned CUDA payloads and descriptors shared by the C/C++ workflow examples. */
typedef struct CphdExampleGpu {
  cudaStream_t stream;
  void *history, *profiles, *positions, *receive, *references, *image;
  DLTensor history_view, profile_view, position_view, receive_view, reference_view, image_view;
  int64_t history_shape[2], profile_shape[2], geometry_shape[2], image_shape[2];
} CphdExampleGpu;

/** @brief Parse explicit policy/selection and read native PVP; returns zero on success. */
int cphd_example_scene(curf_cphd_file* file, int argc, char** argv, CphdExampleScene* scene);
/** @brief Allocate bounded example payloads and enqueue the native geometry upload. */
int cphd_example_allocate(const CphdExampleScene* scene, CphdExampleGpu* gpu);
/** @brief Wait and print row/column/real/imaginary values; this is not a SICD product writer. */
int cphd_example_print(const CphdExampleScene* scene, const CphdExampleGpu* gpu);
/** @brief Drain queued work before releasing example-owned CPU/GPU payloads. */
void cphd_example_release(CphdExampleScene* scene, CphdExampleGpu* gpu);
/** @brief Print observed diagnostics and return nonzero for a failed C operation. */
int cphd_example_status(curf_status status, const curf_error* error);
#ifdef __cplusplus
}
#endif
#endif  // CURF_TESTS_CONSUMERS_COMMON_CPHD_SCENE_H_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <cuda.h>
#include <curf/signal/beamforming.h>
#include <curf/signal/covariance.h>
#include <stdio.h>

#define DRIVER(call)                                     \
  do {                                                   \
    CUresult status = (call);                            \
    if (status != CUDA_SUCCESS) {                        \
      fprintf(stderr, "%s failed: %d\n", #call, status); \
      return 1;                                          \
    }                                                    \
  } while (0)
#define RUNTIME(call)                                                        \
  do {                                                                       \
    cudaError_t status = (call);                                             \
    if (status != cudaSuccess) {                                             \
      fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(status)); \
      return 1;                                                              \
    }                                                                        \
  } while (0)

int main(void) {
  DRIVER(cuInit(0));
  CUdevice device;
  DRIVER(cuDeviceGet(&device, 0));
  unsigned long long previous = 0;
  for (int iteration = 0; iteration != 2; ++iteration) {
    CUcontext context;
    unsigned long long identity = 0;
    DRIVER(cuCtxCreate(&context, NULL, 0, device));
    DRIVER(cuCtxGetId(context, &identity));
    if (identity == previous) return 1;
    previous = identity;
    float values[32 * 64 * 2];
    for (size_t i = 0; i < sizeof(values) / sizeof(*values); i += 2) {
      values[i] = 1;
      values[i + 1] = 2;
    }
    void *input = NULL, *output = NULL, *counts = NULL;
    RUNTIME(cudaMalloc(&input, sizeof(values)));
    RUNTIME(cudaMalloc(&output, 32 * 32 * 2 * sizeof(float)));
    RUNTIME(cudaMalloc(&counts, sizeof(int64_t)));
    RUNTIME(cudaMemcpy(input, values, sizeof(values), cudaMemcpyHostToDevice));
    int64_t input_shape[] = {32, 64}, output_shape[] = {32, 32};
    const DLTensor x = {input, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, input_shape, NULL, 0};
    const DLTensor y = {output, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, output_shape, NULL, 0};
    const DLTensor n = {counts, {kDLCUDA, 0}, 0, {kDLInt, 64, 1}, NULL, NULL, 0};
    curf_error error = CURF_ERROR_INIT;
    if (curf_covariance(&x, NULL, NULL, &y, &n, NULL, cudaStreamPerThread, &error) !=
        CURF_SUCCESS) {
      fprintf(stderr, "%s\n", error.message);
      return 1;
    }
    RUNTIME(cudaStreamSynchronize(cudaStreamPerThread));
    float actual[2];
    int64_t looks = 0;
    RUNTIME(cudaMemcpy(actual, output, sizeof(actual), cudaMemcpyDeviceToHost));
    RUNTIME(cudaMemcpy(&looks, counts, sizeof(looks), cudaMemcpyDeviceToHost));
    if (actual[0] != 5 || actual[1] != 0 || looks != 64) return 1;
    // Preparation and evaluation use different streams. Foreign-context close must leave the
    // handle available to the owning context, which retires it while evaluation is queued.
    const float covariance[] = {2, 0, 0, 0, 0, 0, 3, 0};
    const float steering[] = {1, 0, 0, 0};
    RUNTIME(cudaMemcpy(output, covariance, sizeof(covariance), cudaMemcpyHostToDevice));
    RUNTIME(cudaMemcpy(input, steering, sizeof(steering), cudaMemcpyHostToDevice));
    int64_t matrix_shape[] = {2, 2}, response_shape[] = {1, 2}, spectrum_shape[] = {1};
    const DLTensor matrix = {output, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, matrix_shape, NULL, 0};
    const DLTensor response =
        {input, {kDLCUDA, 0}, 2, {kDLComplex, 64, 1}, response_shape, NULL, 0};
    const DLTensor spectrum = {counts, {kDLCUDA, 0}, 1, {kDLFloat, 32, 1}, spectrum_shape, NULL, 0};
    const DLTensor outcome =
        {(char*)counts + sizeof(float), {kDLCUDA, 0}, 1, {kDLUInt, 32, 1}, spectrum_shape, NULL, 0};
    const float direction_data[] = {1, 0, 0};
    RUNTIME(cudaMemcpy((char*)input + sizeof(steering),
                       direction_data,
                       sizeof(direction_data),
                       cudaMemcpyHostToDevice));
    int64_t direction_shape[] = {1, 3};
    const DLTensor directions =
        {input, {kDLCUDA, 0}, 2, {kDLFloat, 32, 1}, direction_shape, NULL, sizeof(steering)};
    const DLTensor angles = {output, {kDLCUDA, 0}, 2, {kDLFloat, 32, 1}, response_shape, NULL, 64};
    const DLTensor written = {output, {kDLCUDA, 0}, 0, {kDLInt, 64, 1}, NULL, NULL, 80};
    const DLTensor overflow = {output, {kDLCUDA, 0}, 0, {kDLUInt, 8, 1}, NULL, NULL, 88};
    const DLTensor angle_outcome = {output, {kDLCUDA, 0}, 0, {kDLUInt, 32, 1}, NULL, NULL, 92};
    const curf_angle_convention convention = CURF_ANGLE_DEFAULTS;
    curf_prepared_mvdr* prepared = NULL;
    if (curf_prepared_mvdr_create(&matrix, &prepared, cudaStreamPerThread, &error) !=
        CURF_SUCCESS) {
      fprintf(stderr, "%s\n", error.message);
      return 1;
    }
    CUcontext foreign;
    DRIVER(cuCtxCreate(&foreign, NULL, 0, device));
    if (curf_mvdr_prepared(prepared,
                           &response,
                           NULL,
                           NULL,
                           &spectrum,
                           &outcome,
                           cudaStreamPerThread,
                           &error) != CURF_ERROR_INVALID_ARGUMENT ||
        curf_estimate_mvdr_prepared(prepared,
                                    &response,
                                    &directions,
                                    NULL,
                                    1,
                                    NULL,
                                    NULL,
                                    &outcome,
                                    &angles,
                                    &written,
                                    &overflow,
                                    &angle_outcome,
                                    0,
                                    CURF_ANGLE_SELECTION_REQUIRE_COMPLETE,
                                    convention,
                                    cudaStreamPerThread,
                                    &error) != CURF_ERROR_INVALID_ARGUMENT ||
        curf_prepared_mvdr_destroy(prepared, &error) != CURF_ERROR_INVALID_ARGUMENT)
      return 1;
    DRIVER(cuCtxDestroy(foreign));
    DRIVER(cuCtxSetCurrent(context));
    cudaStream_t evaluation = NULL;
    RUNTIME(cudaStreamCreateWithFlags(&evaluation, cudaStreamNonBlocking));
    if (curf_mvdr_prepared(prepared,
                           &response,
                           NULL,
                           NULL,
                           &spectrum,
                           &outcome,
                           evaluation,
                           &error) != CURF_SUCCESS ||
        curf_estimate_mvdr_prepared(prepared,
                                    &response,
                                    &directions,
                                    NULL,
                                    1,
                                    NULL,
                                    NULL,
                                    &outcome,
                                    &angles,
                                    &written,
                                    &overflow,
                                    &angle_outcome,
                                    0,
                                    CURF_ANGLE_SELECTION_REQUIRE_COMPLETE,
                                    convention,
                                    evaluation,
                                    &error) ||
        curf_prepared_mvdr_destroy(prepared, &error) != CURF_SUCCESS) {
      fprintf(stderr, "%s\n", error.message);
      return 1;
    }
    RUNTIME(cudaStreamSynchronize(evaluation));
    float power = 0;
    uint32_t direction_status = CURF_MVDR_INVALID_COVARIANCE;
    RUNTIME(cudaMemcpy(&power, spectrum.data, sizeof(power), cudaMemcpyDeviceToHost));
    RUNTIME(cudaMemcpy(&direction_status,
                       outcome.data,
                       sizeof(direction_status),
                       cudaMemcpyDeviceToHost));
    if (power < 1.99999f || power > 2.00001f || direction_status != CURF_MVDR_SUCCESS) return 1;
    int64_t written_value = 0;
    uint8_t overflow_value = 1;
    uint32_t angle_status = CURF_ANGLE_SELECTION_NO_SOLUTION;
    RUNTIME(cudaMemcpy(&written_value,
                       (char*)output + written.byte_offset,
                       sizeof(written_value),
                       cudaMemcpyDeviceToHost));
    RUNTIME(cudaMemcpy(&overflow_value,
                       (char*)output + overflow.byte_offset,
                       sizeof(overflow_value),
                       cudaMemcpyDeviceToHost));
    RUNTIME(cudaMemcpy(&angle_status,
                       (char*)output + angle_outcome.byte_offset,
                       sizeof(angle_status),
                       cudaMemcpyDeviceToHost));
    if (written_value != 1 || overflow_value || angle_status != CURF_ANGLE_SELECTION_SUCCESS)
      return 1;
    RUNTIME(cudaStreamDestroy(evaluation));
    RUNTIME(cudaFree(counts));
    RUNTIME(cudaFree(output));
    RUNTIME(cudaFree(input));
    DRIVER(cuCtxDestroy(context));
  }
  puts("Dense covariance and prepared MVDR verified across two successive CUDA contexts.");
  return 0;
}

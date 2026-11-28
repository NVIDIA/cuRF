// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
#include <math.h>
#include <stdio.h>
#include <string.h>

#include "curf/curf.h"

struct detection_device_data {
  float power[3];
  int64_t indices[3];
  int64_t count;
  uint8_t overflow;
  uint32_t status;
  uint8_t maxima[3];
  float locations[3], gathered[3];
  _Alignas(8) float decoded[2];
  int64_t labels[3], groups, representatives[3], parents[3], slots[3], written;
  int64_t children[3];
  uint8_t packed_byte;
  uint32_t lookup_status, cluster_status, group_status, expansion_status, gather_status,
      codec_status;
  uint8_t expansion_overflow;
};

static int execute_operators(struct detection_device_data* data,
                             const DLTensor* power,
                             const DLTensor* coordinates,
                             const DLTensor* count,
                             const DLTensor* overflow,
                             const DLTensor* status) {
  int64_t vector_shape[] = {3}, point_shape[] = {3, 1}, sample_shape[] = {1};
  const DLDevice device = power->device;
  const DLDataType real = {kDLFloat, 32, 1}, byte = {kDLUInt, 8, 1};
  const DLDataType index = {kDLInt, 64, 1}, flags = {kDLUInt, 32, 1};
  const DLTensor maxima = {data->maxima, device, 1, byte, vector_shape, NULL, 0};
  const DLTensor indices = {data->indices, device, 1, index, vector_shape, NULL, 0};
  const DLTensor locations = {data->locations, device, 1, real, vector_shape, NULL, 0};
  const DLTensor points = {data->locations, device, 2, real, point_shape, NULL, 0};
  const DLTensor labels = {data->labels, device, 1, index, vector_shape, NULL, 0};
  const DLTensor groups = {&data->groups, device, 0, index, NULL, NULL, 0};
  const DLTensor representatives = {data->representatives, device, 1, index, vector_shape, NULL, 0};
  const DLTensor children = {data->children, device, 1, index, vector_shape, NULL, 0};
  const DLTensor parents = {data->parents, device, 1, index, vector_shape, NULL, 0};
  const DLTensor slots = {data->slots, device, 1, index, vector_shape, NULL, 0};
  const DLTensor written = {&data->written, device, 0, index, NULL, NULL, 0};
  const DLTensor gathered = {data->gathered, device, 1, real, vector_shape, NULL, 0};
  const DLTensor lookup_status = {&data->lookup_status, device, 0, flags, NULL, NULL, 0};
  const DLTensor cluster_status = {&data->cluster_status, device, 0, flags, NULL, NULL, 0};
  const DLTensor group_status = {&data->group_status, device, 0, flags, NULL, NULL, 0};
  const DLTensor expansion_status = {&data->expansion_status, device, 0, flags, NULL, NULL, 0};
  const DLTensor expansion_overflow = {&data->expansion_overflow, device, 0, byte, NULL, NULL, 0};
  const DLTensor gather_status = {&data->gather_status, device, 0, flags, NULL, NULL, 0};
  const DLTensor codec_status = {&data->codec_status, device, 0, flags, NULL, NULL, 0};
  const DLTensor bytes = {&data->packed_byte, device, 1, byte, sample_shape, NULL, 0};
  const DLTensor decoded = {data->decoded, device, 1, {kDLComplex, 64, 1}, sample_shape, NULL, 0};
  const DLTensor attributes = {data->power, device, 2, real, point_shape, NULL, 0};
  const int32_t axis = -1;
  const int64_t radius = 1;
  const double distance = 1;
  const cudaStream_t stream = cudaStreamPerThread;
  const curf_packed_iq_component phase = {0,
                                          8,
                                          8,
                                          4,
                                          CURF_PACKED_LSB_FIRST,
                                          CURF_PACKED_LSB_FIRST,
                                          CURF_PACKED_LITTLE_ENDIAN,
                                          CURF_PACKED_UNSIGNED,
                                          1,
                                          0};
  curf_packed_iq_layout packed = {1, 1, phase, phase};
  packed.q.start_bit = 4;
  data->children[0] = 1;
  data->packed_byte = 0x73;
  curf_error error = CURF_ERROR_INIT;
#define CHECK_CALL(operation, ...)                                   \
  do {                                                               \
    if (operation(__VA_ARGS__, stream, &error) != CURF_SUCCESS) {    \
      fprintf(stderr, "%s failed: %s\n", #operation, error.message); \
      return 1;                                                      \
    }                                                                \
  } while (0)
  CHECK_CALL(curf_cfar_with_threshold,
             power,
             1.0,
             NULL,
             1,
             axis,
             NULL,
             NULL,
             NULL,
             coordinates,
             count,
             overflow,
             status,
             NULL,
             NULL,
             NULL,
             CURF_DETECTION_SCAN_ORDER,
             CURF_REQUIRE_COMPLETE);
  if (cudaStreamSynchronize(stream) != cudaSuccess || data->count != 1 || data->indices[0] != 1 ||
      data->overflow || data->status) {
    fprintf(stderr, "C11 supplied threshold output mismatch\n");
    return 1;
  }
  CHECK_CALL(curf_local_maxima, power, NULL, &axis, &radius, 1, &maxima);
  CHECK_CALL(curf_compact_detections,
             &maxima,
             power,
             1,
             coordinates,
             count,
             overflow,
             status,
             CURF_DETECTION_POWER_DESCENDING,
             CURF_REQUIRE_COMPLETE);
  CHECK_CALL(curf_lookup_detection_coordinates,
             &indices,
             count,
             power,
             status,
             &locations,
             &lookup_status);
  CHECK_CALL(curf_dbscan,
             &points,
             count,
             &lookup_status,
             &distance,
             1,
             1,
             CURF_DBSCAN_COMPONENT_ORDER,
             &labels,
             &groups,
             &cluster_status,
             NULL,
             NULL);
  CHECK_CALL(curf_dbscan_ex,
             &points,
             count,
             &lookup_status,
             &distance,
             1,
             1,
             CURF_DBSCAN_COMPONENT_ORDER,
             &labels,
             &groups,
             &cluster_status,
             NULL,
             NULL,
             CURF_DBSCAN_MANHATTAN,
             NULL);
  uint64_t scratch_bytes = 0;
  CHECK_CALL(curf_dbscan_workspace_size, 1, 3, 0, &scratch_bytes);
  void* scratch = NULL;
  if (!scratch_bytes || cudaMalloc(&scratch, (size_t)scratch_bytes) != cudaSuccess) return 1;
  int64_t scratch_shape[] = {(int64_t)scratch_bytes};
  int device_id;
  if (cudaGetDevice(&device_id) != cudaSuccess) {
    cudaFree(scratch);
    return 1;
  }
  const DLTensor workspace = {scratch, {kDLCUDA, device_id}, 1, byte, scratch_shape, NULL, 0};
  const curf_status dbscan = curf_dbscan_with_workspace(&points,
                                                        count,
                                                        &lookup_status,
                                                        &distance,
                                                        1,
                                                        1,
                                                        CURF_DBSCAN_COMPONENT_ORDER,
                                                        &labels,
                                                        &groups,
                                                        &cluster_status,
                                                        NULL,
                                                        NULL,
                                                        CURF_DBSCAN_MANHATTAN,
                                                        NULL,
                                                        &workspace,
                                                        stream,
                                                        &error);
  const cudaError_t dbscan_sync = cudaStreamSynchronize(stream);
  const cudaError_t scratch_free = cudaFree(scratch);
  if (dbscan != CURF_SUCCESS || dbscan_sync != cudaSuccess || scratch_free != cudaSuccess) {
    fprintf(stderr, "C11 explicit DBSCAN workspace failed: %s\n", error.message);
    return 1;
  }
  CHECK_CALL(curf_group_reduce,
             CURF_GROUP_FIRST,
             &labels,
             count,
             0,
             &groups,
             &cluster_status,
             NULL,
             NULL,
             NULL,
             &representatives,
             NULL,
             NULL,
             &group_status);
  CHECK_CALL(curf_expand_detection_results,
             &children,
             count,
             1,
             &group_status,
             overflow,
             &parents,
             &slots,
             &written,
             &expansion_overflow,
             &expansion_status,
             CURF_REQUIRE_COMPLETE);
  CHECK_CALL(curf_gather_detection_results,
             &attributes,
             &parents,
             &slots,
             &written,
             &expansion_status,
             &gathered,
             &gather_status);
  CHECK_CALL(curf_decode_packed_iq, &bytes, &packed, NULL, NULL, &decoded, &codec_status);
#undef CHECK_CALL
  if (cudaStreamSynchronize(stream) != cudaSuccess) return 1;
  const int failed = data->count != 1 || data->indices[0] != 1 || data->locations[0] != 16 ||
                     data->groups != 1 || data->labels[0] != 0 || data->representatives[0] != 0 ||
                     data->written != 1 || data->parents[0] != 0 || data->slots[0] != 0 ||
                     data->gathered[0] != 1 || !isnan(data->gathered[1]) || data->decoded[0] != 3 ||
                     data->decoded[1] != 7 || data->overflow || data->status ||
                     data->lookup_status || data->cluster_status || data->group_status ||
                     data->expansion_overflow || data->expansion_status || data->gather_status ||
                     data->codec_status;
  if (failed) fprintf(stderr, "C11 GPU operator output mismatch\n");
  return failed;
}

static int execute_detection(void) {
  struct detection_device_data* data = NULL;
  if (cudaMallocManaged((void**)&data, sizeof(*data), cudaMemAttachGlobal) != cudaSuccess) return 1;
  data->power[0] = data->power[2] = 1.0f;
  data->power[1] = 16.0f;
  const DLDevice device = {kDLCUDAManaged, 0};
  int64_t axis_shape[] = {3}, index_shape[] = {3, 1};
  const DLTensor power = {data->power, device, 1, {kDLFloat, 32, 1}, axis_shape, NULL, 0};
  const DLTensor indices = {data->indices, device, 2, {kDLInt, 64, 1}, index_shape, NULL, 0};
  const DLTensor count = {&data->count, device, 0, {kDLInt, 64, 1}, NULL, NULL, 0};
  const DLTensor overflow = {&data->overflow, device, 0, {kDLUInt, 8, 1}, NULL, NULL, 0};
  const DLTensor status = {&data->status, device, 0, {kDLUInt, 32, 1}, NULL, NULL, 0};
  const curf_cfar_stencil stencil = {CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {3, 0}, {0, 0}, {1, 0}, 0};
  curf_error error = CURF_ERROR_INIT;
  const curf_status rc = curf_cfar_calibrated(&power,
                                              &stencil,
                                              1,
                                              .25,
                                              .1,
                                              .95,
                                              0,
                                              42,
                                              -1,
                                              NULL,
                                              NULL,
                                              NULL,
                                              NULL,
                                              &indices,
                                              &count,
                                              &overflow,
                                              &status,
                                              NULL,
                                              NULL,
                                              NULL,
                                              NULL,
                                              CURF_DETECTION_SCAN_ORDER,
                                              CURF_REQUIRE_COMPLETE,
                                              cudaStreamPerThread,
                                              &error);
  int failed = rc != CURF_SUCCESS || cudaStreamSynchronize(cudaStreamPerThread) != cudaSuccess ||
               data->count != 1 || data->indices[0] != 1 || data->indices[1] != -1 ||
               data->overflow || data->status;
  if (failed) fprintf(stderr, "C11 sparse execution failed: %s\n", error.message);
  if (!failed) failed = execute_operators(data, &power, &indices, &count, &overflow, &status);
  return cudaFree(data) != cudaSuccess || failed;
}

int main(int argc, char** argv) {
  const curf_cfar_stencil stencil = {CURF_CFAR_CA, 1, CURF_CFAR_CLIPPED, {7, 0}, {1, 0}, {2, 0}, 0};
  curf_cfar_calibration_info plan = {0};
  curf_error error = CURF_ERROR_INIT;
  if (curf_cfar_plan(&stencil, 2, 1e-4, .1, .95, 0, 53, &plan, &error) != CURF_SUCCESS ||
      plan.method != CURF_CFAR_ANALYTIC || plan.trials_per_geometry || plan.coefficients != 5) {
    fprintf(stderr, "C11 analytic plan failed: %s\n", error.message);
    return 1;
  }

  int64_t input_shape[] = {2, 7};
  const DLTensor power = {NULL, {kDLCUDA, 0}, 2, {kDLFloat, 32, 1}, input_shape, NULL, 0};
  curf_cfar_requirements result = {0};
  int64_t shapes[8] = {0};
  if (curf_cfar_requirements_query(&power, 1, -1, 3, &result, shapes, 8, &error) != CURF_SUCCESS ||
      result.coordinates.ndim != 3 || shapes[2] != 2 || shapes[3] != 3 || shapes[4] != 1 ||
      result.written_count.storage_bytes != 2 * sizeof(int64_t)) {
    fprintf(stderr, "C11 sparse requirements failed: %s\n", error.message);
    return 1;
  }

  const curf_packed_iq_component phase = {0,
                                          4,
                                          16,
                                          2,
                                          CURF_PACKED_LSB_FIRST,
                                          CURF_PACKED_LSB_FIRST,
                                          CURF_PACKED_LITTLE_ENDIAN,
                                          CURF_PACKED_UNSIGNED,
                                          1,
                                          0};
  curf_packed_iq_layout packed = {5, 4, phase, phase};
  packed.q.start_bit = 2;
  curf_processing_requirements codec = {0};
  uint64_t bytes = 0;
  if (curf_decode_packed_iq_requirements(&packed, CURF_PRECISION_FLOAT32, &codec, &bytes, &error) !=
          CURF_SUCCESS ||
      bytes != 3 || codec.output.storage_bytes != 5 * 8 || codec.validation_status.ndim != 0) {
    fprintf(stderr, "C11 packed decode requirements failed: %s\n", error.message);
    return 1;
  }
  return argc > 1 && strcmp(argv[1], "--host") == 0 ? 0 : execute_detection();
}

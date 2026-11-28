// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "common/cphd_scene.h"

#include <ctype.h>
#include <errno.h>
#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "curf/abi.h"

/** @brief Keep example failures readable without creating a second library error framework. */
static int failure(const char* message) {
  fprintf(stderr, "%s\n", message);
  return 1;
}

int cphd_example_status(curf_status status, const curf_error* error) {
  if (status == CURF_SUCCESS) return 0;
  fprintf(stderr, "%s: %s (status=%" PRId32 ")\n", error->operation, error->message, status);
  return 1;
}

/** @brief Accept only a complete nonnegative integer; range/product bounds are checked later. */
static int integer(const char* text, int64_t* output) {
  char* end = NULL;
  errno = 0;
  const intmax_t value = strtoimax(text, &end, 10);
  if (errno || end == text || *end || value < 0 || value > INT64_MAX)
    return failure("Expected a nonnegative integer selection");
  *output = (int64_t)value;
  return 0;
}

static int backend_selector(const char* text, int64_t* backend) {
  if (!strcmp(text, "direct_fp64"))
    *backend = CURF_BACKPROJECTION_DIRECT_FP64;
  else if (!strcmp(text, "block_taylor_fast"))
    *backend = CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST;
  else if (!strcmp(text, "block_taylor_two_leg_fp64"))
    *backend = CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64;
  else
    return integer(text, backend);
  return 0;
}

/** @brief Describe a compact borrowed host/device matrix without retaining stack metadata. */
static DLTensor matrix(void* data, int64_t* shape, int code, int bits, int device) {
  DLTensor view = {0};
  view.data = data;
  view.device.device_type = (DLDeviceType)device;
  view.ndim = 2;
  view.dtype.code = (uint8_t)code;
  view.dtype.bits = (uint8_t)bits;
  view.dtype.lanes = 1;
  view.shape = shape;
  return view;
}

/** @brief Decode one named field from the once-read record subset, preserving vector alignment. */
static int field(const curf_cphd_pvp_schema* schema,
                 const void* records,
                 uint64_t bytes,
                 const char* name,
                 void* output,
                 int64_t count,
                 int64_t components,
                 int code) {
  const size_t length = strlen(name);
  for (uint64_t i = 0; i < schema->field_count; ++i) {
    const curf_cphd_pvp_field* item = &schema->fields[i];
    if (item->name.size != length || memcmp(item->name.data, name, length)) continue;
    int64_t shape[2] = {count, components};
    DLTensor view = matrix(output, shape, code, 64, kDLCPU);
    if (components == 1) view.ndim = 1;
    curf_error error = CURF_ERROR_INIT;
    const curf_status status = curf_cphd_decode_pvp_field(records,
                                                          bytes,
                                                          item,
                                                          schema->record_bytes,
                                                          &view,
                                                          count,
                                                          &error);
    return cphd_example_status(status, &error);
  }
  fprintf(stderr, "Required native PVP field is absent: %s\n", name);
  return 1;
}

/** @brief Require a caller-supplied Cartesian lattice; infer no terrain, DEM or product metadata.
 */
static int read_grid(const char* path, curf_image_grid* grid) {
  FILE* input = fopen(path, "r");
  if (!input) return failure("Cannot open ECEF grid file");
  const int read = fscanf(input,
                          "%" SCNd64 " %" SCNd64 " %lf %lf %lf %lf %lf %lf %lf %lf %lf",
                          &grid->rows,
                          &grid->columns,
                          &grid->origin_m[0],
                          &grid->origin_m[1],
                          &grid->origin_m[2],
                          &grid->row_step_m[0],
                          &grid->row_step_m[1],
                          &grid->row_step_m[2],
                          &grid->column_step_m[0],
                          &grid->column_step_m[1],
                          &grid->column_step_m[2]);
  int trailing = EOF;
  if (read == 11) {
    do {
      trailing = fgetc(input);
    } while (trailing != EOF && isspace((unsigned char)trailing));
  }
  const int io_error = ferror(input);
  const int close_error = fclose(input);
  if (read != 11 || trailing != EOF || io_error || close_error)
    return failure("Grid file requires rows columns, origin[3], row_step[3], column_step[3]");
  grid->frame.frame_type = CURF_COORDINATE_FRAME_ECEF;
  grid->frame.ellipsoid = CURF_ELLIPSOID_WGS84;
  curf_error error = CURF_ERROR_INIT;
  const curf_status status = curf_image_grid_validate(grid, &error);
  if (cphd_example_status(status, &error)) return 1;
  if (grid->rows > 1048576 / grid->columns)
    return failure("Limit the example grid to 1,048,576 pixels");
  return 0;
}

int cphd_example_scene(curf_cphd_file* file, int argc, char** argv, CphdExampleScene* scene) {
  if ((argc != 9 && argc != 11) ||
      (strcmp(argv[8], "--holoscan-common-axis-midpoint") && strcmp(argv[8], "--explicit-tx-rx")))
    return failure(
        "Usage: PATH CHANNEL FIRST COUNT FFT_LENGTH BACKEND ECEF_GRID "
        "{--holoscan-common-axis-midpoint|--explicit-tx-rx} [--minimum-leg-range-m METRES]");
  const int explicit_tx_rx = strcmp(argv[8], "--explicit-tx-rx") == 0;
  int64_t backend = 0;
  if (integer(argv[2], &scene->channel) || integer(argv[3], &scene->first) ||
      integer(argv[4], &scene->count) || integer(argv[5], &scene->fft_length) ||
      backend_selector(argv[6], &backend) || scene->count < 1 || read_grid(argv[7], &scene->grid))
    return failure("Invalid example selection or grid");
  if (explicit_tx_rx ? backend != CURF_BACKPROJECTION_DIRECT_FP64 &&
                           backend != CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64
                     : (backend < CURF_BACKPROJECTION_DIRECT_FP64 ||
                        backend > CURF_BACKPROJECTION_DIRECT_COMPENSATED_PHASE_LUT) &&
                           backend != CURF_BACKPROJECTION_BLOCK_TAYLOR_FAST)
    return failure("Unsupported propagation/backend combination");
  scene->formation.model =
      explicit_tx_rx ? CURF_BACKPROJECTION_EXPLICIT_TX_RX : CURF_BACKPROJECTION_EFFECTIVE_CENTER;
  scene->formation.backend = (curf_backprojection_backend)backend;
  if (backend == CURF_BACKPROJECTION_BLOCK_TAYLOR_TWO_LEG_FP64) {
    if (argc != 11 || strcmp(argv[9], "--minimum-leg-range-m"))
      return failure("Anchored Tx/Rx requires --minimum-leg-range-m");
    char* end = NULL;
    const double bound = strtod(argv[10], &end);
    if (end == argv[10] || *end || !isfinite(bound) || bound <= 0)
      return failure("Minimum leg range must be finite and positive");
    scene->formation.minimum_leg_range_m = bound;
  } else if (argc != 9) {
    return failure("Minimum leg range applies only to anchored Tx/Rx");
  }
  curf_error error = CURF_ERROR_INIT;
  curf_cphd_metadata metadata;
  curf_cphd_channel_info channel;
  curf_cphd_pvp_schema schema;
  curf_status status = curf_cphd_get_metadata(file, &metadata, &error);
  if (cphd_example_status(status, &error)) return 1;
  if (metadata.sample_domain != CURF_CPHD_FX) return failure("Example requires FX-domain CPHD");
  if (metadata.fourier_sign != -1)
    return failure("Example requires SGN=-1; explicitly convert positive-sign data separately");
  status = curf_cphd_get_channel(file, &channel, scene->channel, &error);
  if (cphd_example_status(status, &error)) return 1;
  scene->samples = channel.samples;
  uint64_t signal_bytes = 0, pvp_bytes = 0;
  status =
      curf_cphd_read_sizes(file, &signal_bytes, &pvp_bytes, scene->channel, scene->count, &error);
  if (cphd_example_status(status, &error)) return 1;
  if (scene->first > channel.vectors || scene->count > channel.vectors - scene->first ||
      signal_bytes > (64ULL << 20) || pvp_bytes > (64ULL << 20) ||
      scene->fft_length < scene->samples || scene->fft_length > INT32_MAX ||
      (uint64_t)scene->count > (256ULL << 20) / 8 / (uint64_t)scene->fft_length)
    return failure("Example limits: 64 MiB signal/PVP, 256 MiB profiles, valid positive FFT/range");
  status = curf_cphd_get_pvp_schema(file, &schema, &error);
  if (cphd_example_status(status, &error)) return 1;
  void* records = malloc((size_t)pvp_bytes);
  double* sc0 = calloc((size_t)scene->count, sizeof(double));
  double* scss = calloc((size_t)scene->count, sizeof(double));
  scene->receive = calloc((size_t)scene->count * 3, sizeof(double));
  scene->positions = calloc((size_t)scene->count * 3, sizeof(double));
  scene->references = calloc((size_t)scene->count * 3, sizeof(double));
  int result = 1;
  if (!records || !sc0 || !scss || !scene->receive || !scene->positions || !scene->references) {
    failure("Cannot allocate bounded scene metadata");
    goto done;
  }
  status = curf_cphd_read_pvp_records(file,
                                      records,
                                      pvp_bytes,
                                      scene->channel,
                                      scene->first,
                                      scene->count,
                                      &error);
  if (cphd_example_status(status, &error) ||
      field(&schema, records, pvp_bytes, "SC0", sc0, scene->count, 1, kDLFloat) ||
      field(&schema, records, pvp_bytes, "SCSS", scss, scene->count, 1, kDLFloat) ||
      field(&schema, records, pvp_bytes, "TxPos", scene->positions, scene->count, 3, kDLFloat) ||
      field(&schema, records, pvp_bytes, "RcvPos", scene->receive, scene->count, 3, kDLFloat) ||
      field(&schema, records, pvp_bytes, "SRPPos", scene->references, scene->count, 3, kDLFloat))
    goto done;
  // Native validity is preserved by I/O. This example refuses an invalid selected pulse.
  for (uint64_t i = 0; i < schema.field_count; ++i) {
    if (schema.fields[i].name.size != 6 || memcmp(schema.fields[i].name.data, "SIGNAL", 6))
      continue;
    int64_t* valid = calloc((size_t)scene->count, sizeof(int64_t));
    if (!valid) {
      failure("Cannot allocate selected validity flags");
      goto done;
    }
    const int invalid_format =
        field(&schema, records, pvp_bytes, "SIGNAL", valid, scene->count, 1, kDLInt);
    int invalid_pulse = 0;
    for (int64_t p = 0; p < scene->count; ++p)
      if (valid[p] != 1) invalid_pulse = 1;
    free(valid);
    if (invalid_format || invalid_pulse) {
      failure("Example refuses selected pulses without SIGNAL=1; no implicit filtering");
      goto done;
    }
  }
  scene->first_frequency = sc0[0];
  scene->frequency_step = scss[0];
  double max_frequency_drift = 0, max_baseline = 0, phase_bound = 0;
  for (int64_t p = 0; p < scene->count; ++p) {
    if (!isfinite(sc0[p]) || !isfinite(scss[p]) || sc0[p] <= 0 || scss[p] <= 0) {
      failure("Frequency start and step must be finite and positive");
      goto done;
    }
    if (explicit_tx_rx && (sc0[p] != sc0[0] || scss[p] != scss[0])) {
      failure("Explicit Tx/Rx requires identical native SC0 and SCSS across selected pulses");
      goto done;
    }
    if (!explicit_tx_rx && (fabs(sc0[p] - sc0[0]) > 1e-5 * fmax(fabs(sc0[0]), fabs(sc0[p])) ||
                            fabs(scss[p] - scss[0]) > 1e-5 * fmax(fabs(scss[0]), fabs(scss[p])))) {
      failure("Per-vector frequencies fail the explicit Holoscan common-axis policy");
      goto done;
    }
    const double drift = fabs(sc0[p] - sc0[0]) + (scene->samples - 1) * fabs(scss[p] - scss[0]);
    max_frequency_drift = fmax(max_frequency_drift, drift);
    double baseline = 0;
    for (int j = 0; j < 3; ++j) {
      const int64_t index = p * 3 + j;
      if (!isfinite(scene->positions[index]) || !isfinite(scene->receive[index]) ||
          !isfinite(scene->references[index])) {
        failure("Nonfinite native positions/references");
        goto done;
      }
      baseline = hypot(baseline, scene->positions[index] - scene->receive[index]);
      if (!explicit_tx_rx)
        scene->positions[index] = 0.5 * (scene->positions[index] + scene->receive[index]);
    }
    max_baseline = fmax(max_baseline, baseline);
    for (int corner = 0; corner < 4; ++corner) {
      double distance = 0;
      for (int j = 0; j < 3; ++j) {
        const double x = scene->grid.origin_m[j] +
                         (corner & 1 ? scene->grid.rows - 1 : 0) * scene->grid.row_step_m[j] +
                         (corner & 2 ? scene->grid.columns - 1 : 0) * scene->grid.column_step_m[j];
        distance = hypot(distance, x - scene->references[p * 3 + j]);
      }
      // Triangle inequality bounds differential range by distance to the pulse reference.
      phase_bound = fmax(phase_bound, 4 * acos(-1) * drift * distance / 299792458.0);
    }
  }
  fprintf(stderr,
          "policy=%s max_frequency_drift_hz=%.12g "
          "axis_phase_bound_rad=%.12g max_tx_rx_separation_m=%.12g\n",
          explicit_tx_rx ? "explicit-tx-rx" : "holoscan-common-axis-midpoint",
          max_frequency_drift,
          phase_bound,
          max_baseline);
  result = 0;
done:
  free(records);
  free(sc0);
  free(scss);
  return result;
}

int cphd_example_allocate(const CphdExampleScene* scene, CphdExampleGpu* gpu) {
  const uint64_t history = (uint64_t)scene->count * scene->samples * 8;
  const uint64_t profiles = (uint64_t)scene->count * scene->fft_length * 8;
  const uint64_t geometry = (uint64_t)scene->count * 3 * sizeof(double);
  const uint64_t image = (uint64_t)scene->grid.rows * scene->grid.columns * 8;
  const int explicit_tx_rx = scene->formation.model == CURF_BACKPROJECTION_EXPLICIT_TX_RX;
  if (cudaStreamCreate(&gpu->stream) != cudaSuccess ||
      cudaMalloc(&gpu->history, history) != cudaSuccess ||
      cudaMalloc(&gpu->profiles, profiles) != cudaSuccess ||
      cudaMalloc(&gpu->positions, geometry) != cudaSuccess ||
      (explicit_tx_rx && cudaMalloc(&gpu->receive, geometry) != cudaSuccess) ||
      cudaMalloc(&gpu->references, geometry) != cudaSuccess ||
      cudaMalloc(&gpu->image, image) != cudaSuccess)
    return failure("Cannot allocate bounded CUDA example payloads");
  gpu->history_shape[0] = gpu->profile_shape[0] = gpu->geometry_shape[0] = scene->count;
  gpu->history_shape[1] = scene->samples;
  gpu->profile_shape[1] = scene->fft_length;
  gpu->geometry_shape[1] = 3;
  gpu->image_shape[0] = scene->grid.rows;
  gpu->image_shape[1] = scene->grid.columns;
  gpu->history_view = matrix(gpu->history, gpu->history_shape, kDLComplex, 64, kDLCUDA);
  gpu->profile_view = matrix(gpu->profiles, gpu->profile_shape, kDLComplex, 64, kDLCUDA);
  gpu->position_view = matrix(gpu->positions, gpu->geometry_shape, kDLFloat, 64, kDLCUDA);
  if (explicit_tx_rx)
    gpu->receive_view = matrix(gpu->receive, gpu->geometry_shape, kDLFloat, 64, kDLCUDA);
  gpu->reference_view = matrix(gpu->references, gpu->geometry_shape, kDLFloat, 64, kDLCUDA);
  gpu->image_view = matrix(gpu->image, gpu->image_shape, kDLComplex, 64, kDLCUDA);
  if (cudaMemcpyAsync(gpu->positions,
                      scene->positions,
                      geometry,
                      cudaMemcpyHostToDevice,
                      gpu->stream) != cudaSuccess ||
      (explicit_tx_rx && cudaMemcpyAsync(gpu->receive,
                                         scene->receive,
                                         geometry,
                                         cudaMemcpyHostToDevice,
                                         gpu->stream) != cudaSuccess) ||
      cudaMemcpyAsync(gpu->references,
                      scene->references,
                      geometry,
                      cudaMemcpyHostToDevice,
                      gpu->stream) != cudaSuccess)
    return failure("Cannot upload native geometry");
  return 0;
}

int cphd_example_print(const CphdExampleScene* scene, const CphdExampleGpu* gpu) {
  const size_t pixels = (size_t)scene->grid.rows * scene->grid.columns;
  float* values = malloc(pixels * 2 * sizeof(float));
  if (!values) return failure("Cannot allocate image download");
  const int failed =
      cudaStreamSynchronize(gpu->stream) != cudaSuccess ||
      cudaMemcpy(values, gpu->image, pixels * 8, cudaMemcpyDeviceToHost) != cudaSuccess;
  if (!failed) {
    for (int64_t row = 0; row < scene->grid.rows; ++row)
      for (int64_t column = 0; column < scene->grid.columns; ++column) {
        const size_t index = (size_t)(row * scene->grid.columns + column) * 2;
        if (!isfinite(values[index]) || !isfinite(values[index + 1])) {
          free(values);
          return failure("Nonfinite image output");
        }
        printf("%" PRId64 " %" PRId64 " %.9g %.9g\n",
               row,
               column,
               (double)values[index],
               (double)values[index + 1]);
      }
  }
  free(values);
  return failed ? failure("CUDA image completion/download failed") : 0;
}

void cphd_example_release(CphdExampleScene* scene, CphdExampleGpu* gpu) {
  if (gpu->stream && cudaStreamSynchronize(gpu->stream) != cudaSuccess) return;
  if (gpu->history) (void)cudaFree(gpu->history);
  if (gpu->profiles) (void)cudaFree(gpu->profiles);
  if (gpu->positions) (void)cudaFree(gpu->positions);
  if (gpu->receive) (void)cudaFree(gpu->receive);
  if (gpu->references) (void)cudaFree(gpu->references);
  if (gpu->image) (void)cudaFree(gpu->image);
  if (gpu->stream) (void)cudaStreamDestroy(gpu->stream);
  free(scene->positions);
  free(scene->receive);
  free(scene->references);
}

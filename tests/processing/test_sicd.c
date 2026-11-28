// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "curf/io/sicd_writer.h"

#define CHECK(call)                                                 \
  do {                                                              \
    const curf_status status = (call);                              \
    if (status != CURF_SUCCESS) {                                   \
      fprintf(stderr, "%s: %d %s\n", #call, status, error.message); \
      return 1;                                                     \
    }                                                               \
  } while (0)

int main(int argc, char** argv) {
  if (argc != 4 && argc != 5) return 2;
  const curf_sicd_create_mode mode =
      argc == 5 && strcmp(argv[4], "replace") == 0 ? CURF_SICD_REPLACE : CURF_SICD_EXCLUSIVE;
  curf_error error = CURF_ERROR_INIT;
  const curf_sicd_string path = {argv[1], strlen(argv[1])};
  const curf_sicd_string destination = {argv[2], strlen(argv[2])};
  const uint32_t profile = (uint32_t)strtoul(argv[3], NULL, 10);
  curf_sicd_file* file = NULL;
  CHECK(curf_sicd_open(path, &file, &error));
  const curf_sicd_metadata* imported = NULL;
  CHECK(curf_sicd_get_metadata(file, &imported, &error));
  curf_image_grid affine = {0};
  affine.frame.frame_type = CURF_COORDINATE_FRAME_ECEF;
  affine.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
  affine.rows = 3;
  affine.columns = 3;
  affine.origin_m[0] = 6378137.0;
  affine.row_step_m[2] = 10.0;
  affine.column_step_m[1] = 20.0;
  curf_sicd_grid plane = {0};
  curf_sicd_corner corners[4] = {0};
  CHECK(curf_sicd_grid_from_image_grid(&affine, &plane, corners, 1, 1, &error));
  if (plane.grid_type != CURF_SICD_PLANE || plane.scp_ecef_m[1] != 20.0 ||
      plane.scp_ecef_m[2] != 10.0 || plane.row_spacing_m != 10.0 ||
      plane.column_spacing_m != 20.0 || corners[0].latitude_deg != 0.0 ||
      corners[0].longitude_deg != 0.0 || corners[1].longitude_deg < 0.00035 ||
      corners[1].longitude_deg > 0.00036 || corners[3].latitude_deg < 0.00018 ||
      corners[3].latitude_deg > 0.00019)
    return 8;
  printf("affine corners");
  for (size_t i = 0; i < 4; ++i)
    printf(" %.17g %.17g", corners[i].latitude_deg, corners[i].longitude_deg);
  puts("");
  curf_sicd_info info = {0};
  CHECK(curf_sicd_metadata_get_info(imported, &info, &error));
  if (info.profile != profile || info.rows <= 0 || info.columns <= 0) return 3;
  curf_image_grid stored = {0};
  const curf_status grid_status = curf_sicd_metadata_to_image_grid(imported, &stored, &error);
  if (info.grid.grid_type == CURF_SICD_PLANE) {
    if (grid_status != CURF_SUCCESS || stored.rows != info.rows || stored.columns != info.columns ||
        stored.frame.frame_type != CURF_COORDINATE_FRAME_ECEF)
      return 9;
  } else if (grid_status != CURF_ERROR_NOT_SUPPORTED) {
    return 9;
  }
  uint64_t count = 0;
  uint64_t bytes = 0;
  CHECK(curf_sicd_metadata_copy(imported, NULL, 0, NULL, 0, &count, &bytes, &error));
  curf_sicd_entry* entries = malloc(sizeof(*entries) * count);
  char* strings = malloc(bytes);
  if (!entries || !strings) return 4;
  CHECK(curf_sicd_metadata_copy(imported, entries, count, strings, bytes, &count, &bytes, &error));
  curf_sicd_metadata* metadata = NULL;
  CHECK(curf_sicd_metadata_create(entries, count, &metadata, &error));
  free(entries);
  free(strings);

  curf_sicd_writer* writer = NULL;
  CHECK(curf_sicd_writer_create(destination, metadata, &writer, mode, &error));
  curf_sicd_metadata_destroy(&metadata);
  if (curf_sicd_writer_finalize(writer, &error) != CURF_ERROR_INVALID_ARGUMENT) return 5;
  float* row = calloc((size_t)info.columns, 4 * sizeof(float));
  if (!row) return 6;
  int64_t shape[] = {1, info.columns};
  int64_t strides[] = {2 * info.columns, 2};
  const DLTensor tensor = {row, {kDLCPU, 0}, 2, {kDLComplex, 64, 1}, shape, strides, 0};
  for (int64_t y = info.rows; y-- > 0;) {
    CHECK(curf_sicd_read_image_host(file, &tensor, y, 0, &error));
    CHECK(curf_sicd_write_image_host(writer, &tensor, y, 0, CURF_SICD_NATIVE_WRITE, &error));
    if (y == info.rows - 1 &&
        curf_sicd_write_image_host(writer, &tensor, y, 0, CURF_SICD_NATIVE_WRITE, &error) !=
            CURF_ERROR_INVALID_ARGUMENT)
      return 7;
  }
  free(row);
  CHECK(curf_sicd_writer_finalize(writer, &error));
  CHECK(curf_sicd_writer_finalize(writer, &error));
  CHECK(curf_sicd_writer_close(&writer, &error));
  CHECK(curf_sicd_close(&file, &error));
  return 0;
}

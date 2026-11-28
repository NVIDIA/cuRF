// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_COORDINATES_ARRAY_GEOMETRY_H_
#define CURF_COORDINATES_ARRAY_GEOMETRY_H_

#include "curf/coordinates/virtual_array.h"

/** Borrow ordered array-local positions in meters for the duration of a call. */
typedef struct curf_array_view {
  const curf_array_position* positions;
  uint64_t channels;
  double wavelength_m;
} curf_array_view;

typedef struct curf_direction {
  double x, y, z;
} curf_direction;

typedef uint32_t curf_aperture_kind;
#define CURF_APERTURE_IRREGULAR UINT32_C(0)
#define CURF_APERTURE_ULA UINT32_C(1)
#define CURF_APERTURE_URA UINT32_C(2)

/** A filled aperture's ordered physical step vectors, with the first axis varying fastest for a
 * URA. */
typedef struct curf_aperture {
  curf_aperture_kind kind;
  uint64_t first_count, second_count;
  curf_array_position first_step_m, second_step_m;
  uint8_t canonical_order;
} curf_aperture;

typedef uint32_t curf_angle_preset;
#define CURF_ANGLE_RADAR_BORESIGHT UINT32_C(0)
#define CURF_ANGLE_ROS_REP103 UINT32_C(1)
#define CURF_ANGLE_ISO8855_FLU UINT32_C(2)
#define CURF_ANGLE_AEROSPACE_NED UINT32_C(3)
#define CURF_ANGLE_PHYSICS_SPHERICAL UINT32_C(4)
#define CURF_ANGLE_GEODETIC_ENU UINT32_C(5)
#define CURF_ANGLE_GEODETIC_NED UINT32_C(6)
#define CURF_ANGLE_DIRECTION_COSINE UINT32_C(7)
#define CURF_ANGLE_CUSTOM UINT32_C(8)

/** Custom signed axes use ±1 for X, ±2 for Y and ±3 for Z. Angles are radians.
 * zenith is zero for elevation from the horizon and one for polar angle. */
typedef struct curf_angle_convention {
  curf_angle_preset preset;
  int32_t boresight_axis, azimuth_axis, elevation_axis;
  uint32_t zenith;
} curf_angle_convention;
#define CURF_ANGLE_DEFAULTS \
  { CURF_ANGLE_RADAR_BORESIGHT, 1, 2, 3, 0 }

#ifdef __cplusplus
extern "C" {
#endif

/** Output arrays are optional when capacity is zero. Count is always required. */
CURF_API curf_status curf_uniform_linear(uint64_t channels,
                                         double spacing_m,
                                         curf_direction axis,
                                         curf_array_position origin,
                                         double wavelength_m,
                                         curf_array_position* output,
                                         uint64_t capacity,
                                         uint64_t* count,
                                         curf_error* error);
CURF_API curf_status curf_uniform_rectangular(uint64_t ny,
                                              uint64_t nz,
                                              double dy_m,
                                              double dz_m,
                                              curf_array_position origin,
                                              double wavelength_m,
                                              curf_array_position* output,
                                              uint64_t capacity,
                                              uint64_t* count,
                                              curf_error* error);
CURF_API curf_status curf_center_array(curf_array_view array,
                                       curf_array_position* output,
                                       uint64_t capacity,
                                       uint64_t* count,
                                       curf_error* error);

/** A null indices pointer with index_count zero selects automatically. Otherwise
 * the supplied channels must form a filled aperture. The optional output buffers
 * for indices and positions share capacity and contain count entries. */
CURF_API curf_status curf_select_uniform_subarray(curf_array_view array,
                                                  const int64_t* indices,
                                                  uint64_t index_count,
                                                  uint64_t minimum,
                                                  int64_t* selected,
                                                  curf_array_position* positions,
                                                  uint64_t capacity,
                                                  uint64_t* count,
                                                  curf_error* error);
CURF_API curf_status curf_classify_aperture(curf_array_view array,
                                            curf_aperture* output,
                                            curf_error* error);
/** Correspondences may share channels across the two lists. Each list is unique. */
CURF_API curf_status curf_validate_array_shift(curf_array_view array,
                                               const int64_t* reference,
                                               const int64_t* shifted,
                                               uint64_t pair_count,
                                               curf_array_position* shift_m,
                                               curf_error* error);

CURF_API curf_status curf_angle_convention_validate(curf_angle_convention convention,
                                                    curf_error* error);
CURF_API curf_status curf_angles_to_direction(double first,
                                              double second,
                                              curf_angle_convention convention,
                                              curf_direction* output,
                                              curf_error* error);
CURF_API curf_status curf_direction_to_angles(curf_direction direction,
                                              curf_angle_convention convention,
                                              double* first,
                                              double* second,
                                              curf_error* error);
/** Outputs have naz*nel entries. Elevation varies fastest. Invalid grid rows
 * contain the zero direction and validity zero. */
CURF_API curf_status curf_scan_directions(const double* azimuth,
                                          uint64_t naz,
                                          const double* elevation,
                                          uint64_t nel,
                                          curf_angle_convention convention,
                                          curf_direction* directions,
                                          uint8_t* validity,
                                          uint64_t capacity,
                                          uint64_t* count,
                                          curf_error* error);

#ifdef __cplusplus
}
#endif

#endif

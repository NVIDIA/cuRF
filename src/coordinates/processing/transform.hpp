// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_COORDINATES_TRANSFORM_HPP_
#define CURF_SRC_DETAIL_COORDINATES_TRANSFORM_HPP_
#include "curf/coordinates/transform.h"
#ifdef __CUDACC__
#define CURF_TRANSFORM_HD __host__ __device__
#else
#define CURF_TRANSFORM_HD
#endif
namespace curf::detail {
  /** @brief Evaluate a complete triple in double before publishing any component. */
  CURF_TRANSFORM_HD inline void transform_triple(const curf_ecef_enu_transform& t,
                                                 const double* input,
                                                 double* output,
                                                 bool inverse,
                                                 bool vector) {
    double source[3];
    for (int i = 0; i < 3; ++i)
      source[i] = input[i] - ((!inverse && !vector) ? t.origin_m[i] : 0.0);
    for (int i = 0; i < 3; ++i) {
      double value = 0;
      for (int j = 0; j < 3; ++j)
        value += (inverse ? t.rotation[j * 3 + i] : t.rotation[i * 3 + j]) * source[j];
      output[i] = value + ((inverse && !vector) ? t.origin_m[i] : 0.0);
    }
  }

  /** @brief Only numerical controls enter graph nodes; frame metadata stays at the host boundary.
   */
  struct CartesianControls {
    double rotation[9];
    double input_origin_m[3];
    double output_origin_m[3];
  };

  /** @brief Borrow legacy controls without changing the established numerical path. */
  inline const curf_ecef_enu_transform& execution_controls(const curf_ecef_enu_transform& t) {
    return t;
  }

  /** @brief Copy compact numerical controls, excluding inactive optional frame metadata. */
  inline CartesianControls execution_controls(const curf_cartesian_transform& t) {
    CartesianControls result{};
    for (int i = 0; i < 9; ++i) result.rotation[i] = t.rotation[i];
    for (int i = 0; i < 3; ++i) {
      result.input_origin_m[i] = t.input_origin_m[i];
      result.output_origin_m[i] = t.output_origin_m[i];
    }
    return result;
  }

  /** @brief Evaluate conditioned controls; inverse is expressed by a separate value. */
  CURF_TRANSFORM_HD inline void transform_triple(const CartesianControls& t,
                                                 const double* input,
                                                 double* output,
                                                 bool,
                                                 bool vector) {
    double source[3];
    for (int j = 0; j < 3; ++j) source[j] = input[j] - (vector ? 0.0 : t.input_origin_m[j]);
    for (int i = 0; i < 3; ++i) {
      double value = 0;
      for (int j = 0; j < 3; ++j) value += t.rotation[i * 3 + j] * source[j];
      output[i] = value + (vector ? 0.0 : t.output_origin_m[i]);
    }
  }

  /** @brief Host operation shares the same numerical controls as the MatX executor. */
  inline void transform_triple(const curf_cartesian_transform& t,
                               const double* input,
                               double* output,
                               bool inverse,
                               bool vector) {
    transform_triple(execution_controls(t), input, output, inverse, vector);
  }
}  // namespace curf::detail

#undef CURF_TRANSFORM_HD
#endif  // CURF_SRC_DETAIL_COORDINATES_TRANSFORM_HPP_

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "curf/coordinates/transform.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"
#include "coordinates/processing/transform.hpp"
#include "coordinates/processing/wgs84.hpp"
#include "curf/error.hpp"

namespace {
  constexpr double radians = std::numbers::pi / 180.0;

  using curf::detail::checked;

  /** @brief Derive the standard geodetic ENU axes; no inverse geodesy at the poles. */
  curf_ecef_enu_transform make(const curf_geodetic_anchor* anchor, const curf_frame_epoch* epoch) {
    curf_error error = CURF_ERROR_INIT;
    checked(curf_geodetic_anchor_validate(anchor, &error), error);
    if (std::abs(anchor->ellipsoid_height_m) > 100000)
      throw std::invalid_argument("ENU origin height exceeds +/-100 km");
    curf_ecef_enu_transform t{};
    t.frame.frame_type = CURF_COORDINATE_FRAME_ENU;
    t.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
    t.frame.flags = CURF_COORDINATE_FRAME_HAS_ANCHOR;
    t.frame.anchor = *anchor;
    if (epoch) {
      checked(curf_frame_epoch_validate(epoch, &error), error);
      t.frame.flags |= CURF_COORDINATE_FRAME_HAS_EPOCH;
      t.frame.epoch = *epoch;
    }
    const auto lat = anchor->latitude_deg * radians, lon = anchor->longitude_deg * radians;
    const auto sl = std::sin(lat), cl = std::cos(lat), so = std::sin(lon), co = std::cos(lon);
    const std::array<double, 9> rotation{-so, co, 0, -sl * co, -sl * so, cl, cl * co, cl * so, sl};
    std::copy(rotation.begin(), rotation.end(), t.rotation);
    curf::detail::wgs84::geodetic_to_ecef({lat, lon, anchor->ellipsoid_height_m}, t.origin_m);
    return t;
  }

  /** @brief Reject externally modified records before using their cached coefficients. */
  void validate(const curf_ecef_enu_transform* t) {
    if (!t) throw std::invalid_argument("ENU transform is null");
    curf_error error = CURF_ERROR_INIT;
    checked(curf_coordinate_frame_validate(&t->frame, &error), error);
    if (t->frame.frame_type != CURF_COORDINATE_FRAME_ENU ||
        !(t->frame.flags & CURF_COORDINATE_FRAME_HAS_ANCHOR))
      throw std::invalid_argument("Transform requires an anchored WGS84 ENU frame");
    const auto expected = make(&t->frame.anchor, nullptr);
    for (int i = 0; i < 3; ++i)
      if (!std::isfinite(t->origin_m[i]) || std::abs(t->origin_m[i] - expected.origin_m[i]) > 1e-6)
        throw std::invalid_argument("ENU origin and anchor disagree");
    for (int i = 0; i < 9; ++i)
      if (!std::isfinite(t->rotation[i]) || std::abs(t->rotation[i] - expected.rotation[i]) > 2e-14)
        throw std::invalid_argument("ENU rotation and anchor disagree");
  }

  /** @brief Preserve outputs on failure, including overflow in otherwise finite host inputs. */
  void apply(const curf_ecef_enu_transform* t,
             const double* input,
             double* output,
             curf_transform_direction direction,
             bool vector) {
    validate(t);
    if (!input || !output ||
        (direction != CURF_TRANSFORM_ECEF_TO_ENU && direction != CURF_TRANSFORM_ENU_TO_ECEF))
      throw std::invalid_argument("Invalid transform input, output or direction");
    curf::detail::require_disjoint_metadata(curf::detail::metadata_region_for(std::span(output, 3)),
                                            curf::detail::metadata_region_for(std::span(t, 1)));
    std::array<double, 3> result{};
    for (int i = 0; i < 3; ++i)
      if (!std::isfinite(input[i])) throw std::invalid_argument("Transform input is nonfinite");
    curf::detail::transform_triple(*t,
                                   input,
                                   result.data(),
                                   direction == CURF_TRANSFORM_ENU_TO_ECEF,
                                   vector);
    for (double value : result)
      if (!std::isfinite(value)) throw std::invalid_argument("Transform result is nonfinite");
    std::copy(result.begin(), result.end(), output);
  }

  /** @brief Constructors cannot overwrite borrowed metadata while publishing the result. */
  template <typename T>
  void disjoint(curf_ecef_enu_transform* output, const T* source, std::size_t count) {
    if (!output) throw std::invalid_argument("Transform output is null");
    curf::detail::require_disjoint_metadata(
        curf::detail::metadata_region_for(std::span(output, 1)),
        curf::detail::metadata_region_for(std::span(source, source ? count : 0)));
  }
}  // namespace

extern "C" curf_status curf_ecef_enu_from_anchor(curf_ecef_enu_transform* output,
                                                 const curf_geodetic_anchor* anchor,
                                                 const curf_frame_epoch* epoch,
                                                 curf_error* error) {
  return curf::detail::guard_call("curf_ecef_enu_from_anchor", error, [=] {
    disjoint(output, anchor, 1);
    disjoint(output, epoch, 1);
    *output = make(anchor, epoch);
  });
}

extern "C" curf_status curf_ecef_enu_from_ecef(curf_ecef_enu_transform* output,
                                               const double* origin,
                                               const curf_frame_epoch* epoch,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_ecef_enu_from_ecef", error, [=] {
    disjoint(output, origin, 3);
    disjoint(output, epoch, 1);
    if (!origin) throw std::invalid_argument("ECEF origin is null");
    for (int i = 0; i < 3; ++i)
      if (!std::isfinite(origin[i])) throw std::invalid_argument("ECEF origin is nonfinite");
    auto g = curf::detail::wgs84::inverse(origin);
    if (std::abs(g.height) > 100000 && std::abs(g.height) <= 100000 + 1e-6)
      g.height = std::copysign(100000.0, g.height);
    const curf_geodetic_anchor anchor{
        g.latitude / radians,
        (origin[0] == 0 && origin[1] == 0) ? 0 : g.longitude / radians,
        g.height};
    auto t = make(&anchor, epoch);
    std::copy_n(origin, 3, t.origin_m);
    validate(&t);
    *output = t;
  });
}

extern "C" curf_status curf_ecef_enu_transform_validate(const curf_ecef_enu_transform* t,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_ecef_enu_transform_validate", error, [=] { validate(t); });
}

extern "C" curf_status curf_transform_position(const curf_ecef_enu_transform* t,
                                               const double* input,
                                               double* output,
                                               curf_transform_direction direction,
                                               curf_error* error) {
  return curf::detail::guard_call("curf_transform_position", error, [=] {
    apply(t, input, output, direction, false);
  });
}

extern "C" curf_status curf_transform_vector(const curf_ecef_enu_transform* t,
                                             const double* input,
                                             double* output,
                                             curf_transform_direction direction,
                                             curf_error* error) {
  return curf::detail::guard_call("curf_transform_vector", error, [=] {
    apply(t, input, output, direction, true);
  });
}

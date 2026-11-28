// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <iterator>
#include <span>
#include <stdexcept>

#include "common/processing/c_api_guard.hpp"
#include "common/processing/metadata_regions.hpp"
#include "coordinates/processing/transform.hpp"
#include "curf/coordinates/frame.hpp"
#include "curf/coordinates/transform.h"
#include "curf/error.hpp"

namespace {
  constexpr std::array<double, 9> identity{1, 0, 0, 0, 1, 0, 0, 0, 1};

  using curf::detail::checked;

  /** @brief Constructors must not overwrite any borrowed input metadata. */
  template <typename Output, typename Input>
  void disjoint(Output* output, const Input* input, std::size_t count = 1) {
    if (!output) throw std::invalid_argument("Cartesian output is null");
    curf::detail::require_disjoint_metadata(
        curf::detail::metadata_region_for(std::span(output, 1)),
        curf::detail::metadata_region_for(std::span(input, input ? count : 0)));
  }

  /** @brief Copy only active optional metadata, never indeterminate inactive members. */
  curf_cartesian_frame copy(const curf_cartesian_frame& frame) {
    curf_cartesian_frame result{};
    result.frame = curf::coordinates::CoordinateFrame(frame.frame).c_record();
    std::copy_n(frame.origin_m, 3, result.origin_m);
    std::copy_n(frame.rotation, 9, result.rotation);
    return result;
  }

  /** @brief Standard NED is the proper rotation (north, east, minus up) from ENU. */
  curf_cartesian_frame standard(const curf_ecef_enu_transform& enu,
                                curf_coordinate_frame_type family) {
    if (family != CURF_COORDINATE_FRAME_ENU && family != CURF_COORDINATE_FRAME_NED)
      throw std::invalid_argument("Expected ENU or NED family");
    curf_cartesian_frame result{};
    result.frame = enu.frame;
    result.frame.frame_type = family;
    std::copy_n(enu.origin_m, 3, result.origin_m);
    std::copy_n(enu.rotation, 9, result.rotation);
    for (int i = 0; i < 3; ++i) {
      if (family == CURF_COORDINATE_FRAME_NED) {
        result.rotation[i] = enu.rotation[3 + i];
        result.rotation[3 + i] = enu.rotation[i];
        result.rotation[6 + i] = -enu.rotation[6 + i];
      }
    }
    return result;
  }

  /** @brief Require a rigid right-handed basis without silently orthogonalizing it. */
  void validate(const curf_cartesian_frame* f) {
    if (!f) throw std::invalid_argument("Cartesian frame is null");
    curf_error error = CURF_ERROR_INIT;
    checked(curf_coordinate_frame_validate(&f->frame, &error), error);
    for (double value : f->origin_m)
      if (!std::isfinite(value)) throw std::invalid_argument("Cartesian origin is nonfinite");
    for (double value : f->rotation)
      if (!std::isfinite(value)) throw std::invalid_argument("Cartesian basis is nonfinite");
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double dot = 0;
        for (int k = 0; k < 3; ++k) dot += f->rotation[3 * i + k] * f->rotation[3 * j + k];
        if (std::abs(dot - (i == j ? 1.0 : 0.0)) > 1e-12)
          throw std::invalid_argument("Cartesian axes are not orthonormal");
      }
    const auto* r = f->rotation;
    const double determinant = r[0] * (r[4] * r[8] - r[5] * r[7]) -
                               r[1] * (r[3] * r[8] - r[5] * r[6]) +
                               r[2] * (r[3] * r[7] - r[4] * r[6]);
    if (std::abs(determinant - 1) > 1e-12)
      throw std::invalid_argument("Cartesian axes must be right-handed");
    const auto family = f->frame.frame_type;
    if (family == CURF_COORDINATE_FRAME_ENU || family == CURF_COORDINATE_FRAME_NED) {
      if (!(f->frame.flags & CURF_COORDINATE_FRAME_HAS_ANCHOR))
        throw std::invalid_argument("ENU/NED requires an anchor");
      curf_ecef_enu_transform enu{};
      checked(curf_ecef_enu_from_anchor(&enu, &f->frame.anchor, nullptr, &error), error);
      const auto expected = standard(enu, family);
      for (int i = 0; i < 3; ++i)
        if (std::abs(expected.origin_m[i] - f->origin_m[i]) > 1e-6)
          throw std::invalid_argument("Cartesian origin disagrees with anchor");
      for (int i = 0; i < 9; ++i)
        if (std::abs(expected.rotation[i] - r[i]) > 2e-14)
          throw std::invalid_argument("Cartesian axes disagree with anchor");
    } else {
      if (f->frame.flags & CURF_COORDINATE_FRAME_HAS_ANCHOR)
        throw std::invalid_argument("ECEF/explicit scene frame must not carry an inferred anchor");
      if (family == CURF_COORDINATE_FRAME_ECEF) {
        for (double value : f->origin_m)
          if (value != 0) throw std::invalid_argument("ECEF frame origin must be zero");
        if (!std::equal(identity.begin(), identity.end(), r))
          throw std::invalid_argument("ECEF frame axes must be identity");
      }
    }
  }

  /** @brief Compose once around a nearby pivot, avoiding per-point ECEF cancellation. */
  curf_cartesian_transform make(const curf_cartesian_frame* source,
                                const curf_cartesian_frame* destination) {
    validate(source);
    validate(destination);
    curf_cartesian_transform t{};
    t.source = copy(*source);
    t.destination = copy(*destination);
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k)
          t.rotation[3 * i + j] += destination->rotation[3 * i + k] * source->rotation[3 * j + k];
    if (source->frame.frame_type == CURF_COORDINATE_FRAME_ECEF) {
      // Subtract the local origin before rotating Earth-scale inputs.
      std::copy_n(destination->origin_m, 3, t.input_origin_m);
    } else {
      // Origin differences are evaluated once, rather than adding Earth-scale origins per point.
      for (int i = 0; i < 3; ++i)
        for (int k = 0; k < 3; ++k)
          t.output_origin_m[i] +=
              destination->rotation[3 * i + k] * (source->origin_m[k] - destination->origin_m[k]);
    }
    for (double value : t.output_origin_m)
      if (!std::isfinite(value)) throw std::invalid_argument("Cartesian composed origin overflow");
    return t;
  }

  /** @brief Reject edited cached controls before any numerical output is touched. */
  void validate(const curf_cartesian_transform* t) {
    if (!t) throw std::invalid_argument("Cartesian transform is null");
    const auto expected = make(&t->source, &t->destination);
    if (!std::equal(std::begin(t->rotation), std::end(t->rotation), expected.rotation) ||
        !std::equal(std::begin(t->input_origin_m),
                    std::end(t->input_origin_m),
                    expected.input_origin_m) ||
        !std::equal(std::begin(t->output_origin_m),
                    std::end(t->output_origin_m),
                    expected.output_origin_m))
      throw std::invalid_argument("Cartesian cached controls disagree with frame definitions");
  }

  /** @brief Host numerical failures preserve outputs; input and output may alias. */
  void apply(const curf_cartesian_transform* t, const double* input, double* output, bool vector) {
    validate(t);
    if (!input || !output) throw std::invalid_argument("Cartesian point is null");
    curf::detail::require_disjoint_metadata(curf::detail::metadata_region_for(std::span(output, 3)),
                                            curf::detail::metadata_region_for(std::span(t, 1)));
    for (int i = 0; i < 3; ++i)
      if (!std::isfinite(input[i])) throw std::invalid_argument("Cartesian input is nonfinite");
    double result[3]{};
    curf::detail::transform_triple(*t, input, result, false, vector);
    for (double value : result)
      if (!std::isfinite(value)) throw std::invalid_argument("Cartesian result is nonfinite");
    std::copy_n(result, 3, output);
  }
}  // namespace

extern "C" curf_status curf_cartesian_frame_from_anchor(curf_cartesian_frame* output,
                                                        curf_coordinate_frame_type family,
                                                        const curf_geodetic_anchor* anchor,
                                                        const curf_frame_epoch* epoch,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_frame_from_anchor", error, [=] {
    disjoint(output, anchor);
    disjoint(output, epoch);
    curf_cartesian_frame result{};
    if (family == CURF_COORDINATE_FRAME_ECEF) {
      if (anchor) throw std::invalid_argument("ECEF frame requires a null anchor");
      result.frame.frame_type = family;
      result.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
      if (epoch) {
        result.frame.flags = CURF_COORDINATE_FRAME_HAS_EPOCH;
        result.frame.epoch = *epoch;
      }
      std::copy(identity.begin(), identity.end(), result.rotation);
    } else {
      curf_ecef_enu_transform enu{};
      curf_error native = CURF_ERROR_INIT;
      checked(curf_ecef_enu_from_anchor(&enu, anchor, epoch, &native), native);
      result = standard(enu, family);
    }
    validate(&result);
    *output = result;
  });
}

extern "C" curf_status curf_cartesian_frame_from_ecef(curf_cartesian_frame* output,
                                                      curf_coordinate_frame_type family,
                                                      const double* origin,
                                                      const curf_frame_epoch* epoch,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_frame_from_ecef", error, [=] {
    disjoint(output, origin, 3);
    disjoint(output, epoch);
    curf_ecef_enu_transform enu{};
    curf_error native = CURF_ERROR_INIT;
    checked(curf_ecef_enu_from_ecef(&enu, origin, epoch, &native), native);
    *output = standard(enu, family);
  });
}

extern "C" curf_status curf_cartesian_frame_from_axes(curf_cartesian_frame* output,
                                                      const double* origin,
                                                      const double* axes,
                                                      const curf_frame_epoch* epoch,
                                                      curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_frame_from_axes", error, [=] {
    disjoint(output, origin, 3);
    disjoint(output, axes, 9);
    disjoint(output, epoch);
    if (!origin || !axes) throw std::invalid_argument("Scene origin/axes are null");
    curf_cartesian_frame result{};
    result.frame.frame_type = CURF_COORDINATE_FRAME_SCENE_LOCAL;
    result.frame.ellipsoid = CURF_ELLIPSOID_WGS84;
    if (epoch) {
      result.frame.flags = CURF_COORDINATE_FRAME_HAS_EPOCH;
      result.frame.epoch = *epoch;
    }
    std::copy_n(origin, 3, result.origin_m);
    std::copy_n(axes, 9, result.rotation);
    validate(&result);
    *output = result;
  });
}

extern "C" curf_status curf_cartesian_frame_validate(const curf_cartesian_frame* f,
                                                     curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_frame_validate", error, [=] { validate(f); });
}

extern "C" curf_status curf_cartesian_transform_create(curf_cartesian_transform* output,
                                                       const curf_cartesian_frame* source,
                                                       const curf_cartesian_frame* destination,
                                                       curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_create", error, [=] {
    disjoint(output, source);
    disjoint(output, destination);
    *output = make(source, destination);
  });
}

extern "C" curf_status curf_cartesian_transform_validate(const curf_cartesian_transform* t,
                                                         curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_validate", error, [=] { validate(t); });
}

extern "C" curf_status curf_cartesian_transform_inverse(curf_cartesian_transform* output,
                                                        const curf_cartesian_transform* t,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_inverse", error, [=] {
    disjoint(output, t);
    validate(t);
    *output = make(&t->destination, &t->source);
  });
}

extern "C" curf_status curf_cartesian_transform_compose(curf_cartesian_transform* output,
                                                        const curf_cartesian_transform* first,
                                                        const curf_cartesian_transform* second,
                                                        curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_compose", error, [=] {
    disjoint(output, first);
    disjoint(output, second);
    validate(first);
    validate(second);
    const auto& a = first->destination;
    const auto& b = second->source;
    if (a.frame.frame_type != b.frame.frame_type || a.frame.ellipsoid != b.frame.ellipsoid ||
        !std::equal(std::begin(a.origin_m), std::end(a.origin_m), b.origin_m) ||
        !std::equal(std::begin(a.rotation), std::end(a.rotation), b.rotation))
      throw std::invalid_argument("Composition intermediate numerical frames differ");
    *output = make(&first->source, &second->destination);
  });
}

extern "C" curf_status curf_cartesian_transform_position(const curf_cartesian_transform* t,
                                                         const double* input,
                                                         double* output,
                                                         curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_position", error, [=] {
    apply(t, input, output, false);
  });
}

extern "C" curf_status curf_cartesian_transform_vector(const curf_cartesian_transform* t,
                                                       const double* input,
                                                       double* output,
                                                       curf_error* error) {
  return curf::detail::guard_call("curf_cartesian_transform_vector", error, [=] {
    apply(t, input, output, true);
  });
}

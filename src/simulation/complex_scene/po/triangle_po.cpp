// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Host setup for triangle PO: the shadow-ray lift and the material check. The PO
 *        itself runs on the GPU (po/triangle_po_cuda.hpp).
 */
#include "po/triangle_po.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "po/triangle_po_math.hpp"
#include "trace/tracer.hpp"

namespace curf::complex_scene {
  namespace {

    // The shadow ray starts this far above its triangle's centroid so that it cannot hit
    // its own triangle. OptiX intersects in float against a float GAS, so the lift must
    // clear the float rounding of the coordinates (kOffsetFloatUlps ulps of the largest
    // one); otherwise it is a small fraction of the mesh's own extent, which keeps it
    // far below the gaps of cavities wherever the mesh is placed.
    constexpr double kOffsetExtentFraction = 1.0e-5;
    constexpr double kOffsetFloatUlps = 64.0;
  }  // namespace

  double shadow_ray_offset_m(const TriangleMesh& mesh) {
    if (mesh.vertices_m.empty()) return 0.0;
    Vec3 lowest_m = mesh.vertices_m.front();
    Vec3 highest_m = mesh.vertices_m.front();
    for (const Vec3& vertex_m : mesh.vertices_m) {
      for (int axis = 0; axis < 3; ++axis) {
        lowest_m[axis] = std::min(lowest_m[axis], vertex_m[axis]);
        highest_m[axis] = std::max(highest_m[axis], vertex_m[axis]);
      }
    }
    const double mesh_extent_m = norm(difference(highest_m, lowest_m));
    // The Tracer stores float vertices relative to the bounding-box center, so the
    // largest float coordinate there is the largest half-extent.
    const Vec3 center_m = scaled(sum(lowest_m, highest_m), 0.5);
    double largest_coordinate_m = 0.0;
    for (int axis = 0; axis < 3; ++axis) {
      largest_coordinate_m = std::max({largest_coordinate_m,
                                       std::abs(highest_m[axis] - center_m[axis]),
                                       std::abs(lowest_m[axis] - center_m[axis])});
    }
    const auto largest_coordinate_float_m = static_cast<float>(largest_coordinate_m);
    const double float_ulp_m =
        std::nextafter(largest_coordinate_float_m, std::numeric_limits<float>::infinity()) -
        largest_coordinate_float_m;
    return std::max(kOffsetExtentFraction * mesh_extent_m, kOffsetFloatUlps * float_ulp_m);
  }

  Status validate_po_material(const Material& material) {
    if (!po_detail::surface_is_valid(po_detail::po_surface(material, false))) {
      return failure(StatusCode::invalid_argument,
                     "PO material permittivity must be finite with Im eps <= 0 (passive)");
    }
    return success();
  }

}  // namespace curf::complex_scene

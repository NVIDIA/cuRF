// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Test reference: host triangle PO, a mesh sum shadowed with the OptiX tracer.
 */
#include "reference/po_host_reference.hpp"

#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "po/triangle_po_math.hpp"

namespace curf::complex_scene::reference {
  namespace {

    Status validate_request(const PoRequest& request) {
      if (!(request.frequency_hz > 0.0) || !std::isfinite(request.frequency_hz)) {
        return failure(StatusCode::invalid_argument, "PO request frequency must be positive");
      }
      return success();
    }

    Status validate_mesh(const TriangleMesh& mesh, const std::vector<Material>& materials) {
      for (const Material& material : materials) {
        const Status status = validate_po_material(material);
        if (!is_ok(status)) return status;
      }
      if (mesh.material_ids.size() != mesh.triangles.size()) {
        return failure(StatusCode::invalid_argument,
                       "mesh material_ids must have one entry per triangle");
      }
      for (std::size_t triangle = 0; triangle < mesh.triangles.size(); ++triangle) {
        if (mesh.material_ids[triangle] >= materials.size()) {
          return failure(StatusCode::invalid_argument, "mesh material id has no material");
        }
        for (const std::uint32_t vertex : mesh.triangles[triangle]) {
          if (vertex >= mesh.vertices_m.size()) {
            return failure(StatusCode::invalid_argument, "mesh vertex index out of range");
          }
        }
      }
      return success();
    }

  }  // namespace

  std::complex<double> triangle_po_amplitude(const Vec3& a_m,
                                             const Vec3& b_m,
                                             const Vec3& c_m,
                                             const Material& material,
                                             const PoRequest& request) {
    const TrianglePoCase entry = make_triangle_po_case(a_m, b_m, c_m, material, request, false);
    if (!po_detail::surface_is_valid(entry.surface)) {
      const double not_a_number = std::numeric_limits<double>::quiet_NaN();
      return {not_a_number, not_a_number};
    }
    const c128 amplitude = triangle_po_case_amplitude(entry);
    return {amplitude.real(), amplitude.imag()};
  }

  Status mesh_po_amplitude_host(const TriangleMesh& mesh,
                                const std::vector<Material>& materials,
                                const PoRequest& request,
                                std::complex<double>& amplitude) {
    amplitude = {0.0, 0.0};
    Status status = validate_request(request);
    if (!is_ok(status)) return status;
    status = validate_mesh(mesh, materials);
    if (!is_ok(status)) return status;

    Tracer tracer;
    status = tracer.build(mesh);
    if (!is_ok(status)) return status;
    std::vector<std::complex<double>> amplitudes;
    status = mesh_po_amplitudes_host(mesh, materials, {request}, tracer, amplitudes);
    if (!is_ok(status)) return status;
    amplitude = amplitudes.front();
    return success();
  }

  Status mesh_po_amplitudes_host(const TriangleMesh& mesh,
                                 const std::vector<Material>& materials,
                                 const std::vector<PoRequest>& requests,
                                 Tracer& tracer,
                                 std::vector<std::complex<double>>& amplitudes) {
    amplitudes.clear();
    for (const PoRequest& request : requests) {
      const Status status = validate_request(request);
      if (!is_ok(status)) return status;
    }
    Status status = validate_mesh(mesh, materials);
    if (!is_ok(status)) return status;
    if (tracer.triangle_count() != mesh.triangles.size()) {
      return failure(StatusCode::invalid_argument, "tracer was not built from this mesh");
    }

    // Lit triangles of every request and one shadow ray each. The ray runs from just
    // above the centroid to the radar: the same segment as radar-to-centroid, but its
    // float origin stays near the mesh when the radar is far away.
    const double offset_m = shadow_ray_offset_m(mesh);
    std::vector<std::complex<double>> lit_amplitudes;
    std::vector<std::size_t> lit_requests;
    std::vector<Ray> rays;
    for (std::size_t request_index = 0; request_index < requests.size(); ++request_index) {
      const PoRequest& request = requests[request_index];
      for (std::size_t triangle = 0; triangle < mesh.triangles.size(); ++triangle) {
        const std::array<std::uint32_t, 3>& corners = mesh.triangles[triangle];
        const Vec3& a_m = mesh.vertices_m[corners[0]];
        const Vec3& b_m = mesh.vertices_m[corners[1]];
        const Vec3& c_m = mesh.vertices_m[corners[2]];
        const std::complex<double> triangle_amplitude =
            triangle_po_amplitude(a_m, b_m, c_m, materials[mesh.material_ids[triangle]], request);
        // Zero for a triangle that faces away or is degenerate.
        if (triangle_amplitude == std::complex<double>{0.0, 0.0}) continue;

        const Vec3 normal = triangle_normal(mesh, triangle);
        const Vec3 centroid_m = scaled(sum(sum(a_m, b_m), c_m), 1.0 / 3.0);
        const Vec3 origin_m = sum(centroid_m, scaled(normal, offset_m));
        const Vec3 to_radar_m = difference(request.radar_m, origin_m);
        const double distance_m = norm(to_radar_m);
        if (!(distance_m > 0.0)) continue;
        rays.push_back({origin_m, scaled(to_radar_m, 1.0 / distance_m), distance_m});
        lit_amplitudes.push_back(triangle_amplitude);
        lit_requests.push_back(request_index);
      }
    }

    std::vector<std::uint8_t> blocked;
    if (!rays.empty()) {
      status = tracer.occluded(rays, blocked);
      if (!is_ok(status)) return status;
    }

    amplitudes.assign(requests.size(), {0.0, 0.0});
    for (std::size_t index = 0; index < lit_amplitudes.size(); ++index) {
      if (!blocked[index]) amplitudes[lit_requests[index]] += lit_amplitudes[index];
    }
    return success();
  }

}  // namespace curf::complex_scene::reference

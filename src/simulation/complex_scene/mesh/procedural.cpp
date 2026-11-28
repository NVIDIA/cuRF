// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Procedural PEC test meshes. Flat faces are grids spanned by two edge vectors u and
// v, wound so the normal is u x v. Grid points are origin + u s + v t with s and t
// exact fractions i/n, so edges shared by two faces get bitwise-equal vertices and
// the OptiX GAS stays watertight there.

#include "mesh/procedural.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <numbers>
#include <utility>

namespace curf::complex_scene {
  namespace {

    // Sizes must be finite and positive; otherwise a shape is an empty TriangleMesh.
    bool positive(double size_m) { return std::isfinite(size_m) && size_m > 0.0; }

    TriangleMesh empty_pec_mesh() {
      TriangleMesh mesh;
      mesh.material_names = {"pec"};
      return mesh;
    }

    std::uint32_t add_vertex(TriangleMesh& mesh, const Vec3& vertex_m) {
      mesh.vertices_m.push_back(vertex_m);
      return static_cast<std::uint32_t>(mesh.vertices_m.size() - 1);
    }

    void add_triangle(TriangleMesh& mesh, std::uint32_t a, std::uint32_t b, std::uint32_t c) {
      mesh.triangles.push_back({a, b, c});
      mesh.material_ids.push_back(0);
    }

    // A parallelogram from origin_m spanned by edge_u_m and edge_v_m, split into
    // subdivisions x subdivisions cells of two triangles; normal along u x v.
    void add_grid(TriangleMesh& mesh,
                  const Vec3& origin_m,
                  const Vec3& edge_u_m,
                  const Vec3& edge_v_m,
                  int subdivisions) {
      const int cells = std::max(subdivisions, 1);
      const auto first = static_cast<std::uint32_t>(mesh.vertices_m.size());
      for (int j = 0; j <= cells; ++j) {
        const double t = static_cast<double>(j) / cells;
        for (int i = 0; i <= cells; ++i) {
          const double s = static_cast<double>(i) / cells;
          add_vertex(mesh, sum(sum(origin_m, scaled(edge_u_m, s)), scaled(edge_v_m, t)));
        }
      }
      const auto vertex = [&](int i, int j) {
        return first + static_cast<std::uint32_t>(j * (cells + 1) + i);
      };
      for (int j = 0; j < cells; ++j) {
        for (int i = 0; i < cells; ++i) {
          add_triangle(mesh, vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1));
          add_triangle(mesh, vertex(i, j), vertex(i + 1, j + 1), vertex(i, j + 1));
        }
      }
    }

    std::uint32_t sphere_midpoint(
        TriangleMesh& mesh,
        std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t>& cache,
        std::uint32_t a,
        std::uint32_t b,
        double radius_m) {
      const std::pair<std::uint32_t, std::uint32_t> key{std::min(a, b), std::max(a, b)};
      const auto found = cache.find(key);
      if (found != cache.end()) {
        return found->second;
      }
      const Vec3 midpoint = scaled(sum(mesh.vertices_m[a], mesh.vertices_m[b]), 0.5);
      const std::uint32_t index = add_vertex(mesh, scaled(midpoint, radius_m / norm(midpoint)));
      cache.emplace(key, index);
      return index;
    }

  }  // namespace

  TriangleMesh make_plate(double width_m, double height_m, int subdivisions) {
    if (!positive(width_m) || !positive(height_m)) {
      return {};
    }
    TriangleMesh mesh = empty_pec_mesh();
    add_grid(mesh,
             {-0.5 * width_m, -0.5 * height_m, 0.0},
             {width_m, 0.0, 0.0},
             {0.0, height_m, 0.0},
             subdivisions);
    return mesh;
  }

  TriangleMesh make_box(double size_x_m, double size_y_m, double size_z_m) {
    if (!positive(size_x_m) || !positive(size_y_m) || !positive(size_z_m)) {
      return {};
    }
    TriangleMesh mesh = empty_pec_mesh();
    // Corner (ix, iy, iz) in {0, 1}^3 has index ix + 2 iy + 4 iz.
    for (int corner = 0; corner < 8; ++corner) {
      add_vertex(mesh,
                 {((corner & 1) != 0 ? 0.5 : -0.5) * size_x_m,
                  ((corner & 2) != 0 ? 0.5 : -0.5) * size_y_m,
                  ((corner & 4) != 0 ? 0.5 : -0.5) * size_z_m});
    }
    // Each face as (o, o + u, o + u + v, o + v) with u x v outward.
    constexpr std::array<std::array<std::uint32_t, 4>, 6> kFaces{{
        {1, 3, 7, 5},  // +x: u = +y, v = +z
        {0, 4, 6, 2},  // -x: u = +z, v = +y
        {2, 6, 7, 3},  // +y: u = +z, v = +x
        {0, 1, 5, 4},  // -y: u = +x, v = +z
        {4, 5, 7, 6},  // +z: u = +x, v = +y
        {0, 2, 3, 1},  // -z: u = +y, v = +x
    }};
    for (const std::array<std::uint32_t, 4>& face : kFaces) {
      add_triangle(mesh, face[0], face[1], face[2]);
      add_triangle(mesh, face[0], face[2], face[3]);
    }
    return mesh;
  }

  TriangleMesh make_dihedral(double fold_length_m, double plate_width_m, int subdivisions) {
    if (!positive(fold_length_m) || !positive(plate_width_m)) {
      return {};
    }
    TriangleMesh mesh = empty_pec_mesh();
    const Vec3 fold_start_m{-0.5 * fold_length_m, 0.0, 0.0};
    const Vec3 fold_m{fold_length_m, 0.0, 0.0};
    // Plate on z = 0 spanning +y (normal x cross y = +z), then plate on y = 0 spanning +z
    // (normal z cross x = +y).
    add_grid(mesh, fold_start_m, fold_m, {0.0, plate_width_m, 0.0}, subdivisions);
    add_grid(mesh, fold_start_m, {0.0, 0.0, plate_width_m}, fold_m, subdivisions);
    return mesh;
  }

  TriangleMesh make_trihedral(double edge_m, int subdivisions) {
    if (!positive(edge_m)) {
      return {};
    }
    TriangleMesh mesh = empty_pec_mesh();
    const Vec3 corner_m{0.0, 0.0, 0.0};
    const Vec3 along_x_m{edge_m, 0.0, 0.0};
    const Vec3 along_y_m{0.0, edge_m, 0.0};
    const Vec3 along_z_m{0.0, 0.0, edge_m};
    add_grid(mesh, corner_m, along_x_m, along_y_m, subdivisions);  // xy plane, normal +z
    add_grid(mesh, corner_m, along_y_m, along_z_m, subdivisions);  // yz plane, normal +x
    add_grid(mesh, corner_m, along_z_m, along_x_m, subdivisions);  // zx plane, normal +y
    return mesh;
  }

  TriangleMesh make_sphere(double radius_m, int refinement) {
    if (!positive(radius_m) || refinement > kMaxSphereRefinement) {
      return {};
    }
    TriangleMesh mesh = empty_pec_mesh();

    // Icosahedron: the cyclic permutations of (0, +-1, +-phi), projected onto the sphere.
    const double phi = std::numbers::phi;
    const std::array<Vec3, 12> icosahedron{{{-1, phi, 0},
                                            {1, phi, 0},
                                            {-1, -phi, 0},
                                            {1, -phi, 0},
                                            {0, -1, phi},
                                            {0, 1, phi},
                                            {0, -1, -phi},
                                            {0, 1, -phi},
                                            {phi, 0, -1},
                                            {phi, 0, 1},
                                            {-phi, 0, -1},
                                            {-phi, 0, 1}}};
    for (const Vec3& vertex : icosahedron) {
      add_vertex(mesh, scaled(vertex, radius_m / norm(vertex)));
    }
    constexpr std::array<std::array<std::uint32_t, 3>, 20> kFaces{
        {{0, 11, 5},  {0, 5, 1},  {0, 1, 7},  {0, 7, 10}, {0, 10, 11}, {1, 5, 9}, {5, 11, 4},
         {11, 10, 2}, {10, 7, 6}, {7, 1, 8},  {3, 9, 4},  {3, 4, 2},   {3, 2, 6}, {3, 6, 8},
         {3, 8, 9},   {4, 9, 5},  {2, 4, 11}, {6, 2, 10}, {8, 6, 7},   {9, 8, 1}}};
    // Orient each face outward (normal along its centroid); subdivision keeps the winding.
    std::vector<std::array<std::uint32_t, 3>> faces;
    for (const std::array<std::uint32_t, 3>& face : kFaces) {
      const Vec3& a = mesh.vertices_m[face[0]];
      const Vec3& b = mesh.vertices_m[face[1]];
      const Vec3& c = mesh.vertices_m[face[2]];
      const Vec3 normal = cross(difference(b, a), difference(c, a));
      const bool outward = dot(normal, sum(sum(a, b), c)) > 0.0;
      faces.push_back(outward ? face : std::array<std::uint32_t, 3>{face[0], face[2], face[1]});
    }

    // Each level splits a triangle into four at its edge midpoints, pushed onto the sphere.
    for (int level = 0; level < refinement; ++level) {
      std::map<std::pair<std::uint32_t, std::uint32_t>, std::uint32_t> midpoints;
      std::vector<std::array<std::uint32_t, 3>> refined;
      refined.reserve(4 * faces.size());
      for (const std::array<std::uint32_t, 3>& face : faces) {
        const std::uint32_t ab = sphere_midpoint(mesh, midpoints, face[0], face[1], radius_m);
        const std::uint32_t bc = sphere_midpoint(mesh, midpoints, face[1], face[2], radius_m);
        const std::uint32_t ca = sphere_midpoint(mesh, midpoints, face[2], face[0], radius_m);
        refined.push_back({face[0], ab, ca});
        refined.push_back({face[1], bc, ab});
        refined.push_back({face[2], ca, bc});
        refined.push_back({ab, bc, ca});
      }
      faces = std::move(refined);
    }

    for (const std::array<std::uint32_t, 3>& face : faces) {
      add_triangle(mesh, face[0], face[1], face[2]);
    }
    return mesh;
  }

}  // namespace curf::complex_scene

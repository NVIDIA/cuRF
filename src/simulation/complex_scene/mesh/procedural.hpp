// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Procedural test meshes with closed-form scattering: plate, box, dihedral,
 *        trihedral and sphere.
 */
#pragma once

#include "mesh/mesh.hpp"

namespace curf::complex_scene {

  // Every shape is PEC (material 0, named "pec") and wound for outward normals. Flat
  // faces are split into subdivisions x subdivisions cells of two triangles; a count
  // below 1 is treated as 1. Precondition: every size is finite and > 0, and a sphere
  // refinement is at most kMaxSphereRefinement; otherwise the result is an empty
  // TriangleMesh (no vertices, triangles or materials).
  inline constexpr int kMaxSphereRefinement = 10;  // 20 971 520 triangles

  // In the z = 0 plane, centered on the origin, normal +z; width along x, height along y.
  TriangleMesh make_plate(double width_m, double height_m, int subdivisions);

  // Closed box centered on the origin, one quad (two triangles) per face.
  TriangleMesh make_box(double size_x_m, double size_y_m, double size_z_m);

  // Right dihedral with its fold along x, from -fold_length_m/2 to +fold_length_m/2.
  // One plate lies in y = 0 spanning z in [0, plate_width_m] (normal +y), the other
  // in z = 0 spanning y in [0, plate_width_m] (normal +z); the bisector is (0, 1, 1)/sqrt 2.
  TriangleMesh make_dihedral(double fold_length_m, double plate_width_m, int subdivisions);

  // Square trihedral with its corner at the origin: squares of side edge_m on the
  // xy, yz and zx planes, normals +z, +x and +y (into the first octant).
  TriangleMesh make_trihedral(double edge_m, int subdivisions);

  // Icosphere centered on the origin with 20 * 4^refinement triangles; every vertex
  // lies on the sphere. A refinement below 0 is treated as 0.
  TriangleMesh make_sphere(double radius_m, int refinement);

}  // namespace curf::complex_scene

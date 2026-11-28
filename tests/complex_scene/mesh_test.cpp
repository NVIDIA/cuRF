// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of mesh ingest: OBJ round trips and a hand-written OBJ, the ITU-R P.2040
// material table, and the closed-form geometry of the procedural meshes. The first
// argument names the check; ctest registers each as complex_scene.mesh.<check>.

#include "mesh/mesh.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <utility>
#include <vector>

#include "mesh/materials.hpp"
#include "mesh/procedural.hpp"
#include "test_support.hpp"

namespace {

  namespace cs = curf::complex_scene;
  using complex_scene_test::CheckLog;
  using complex_scene_test::Triangle;
  using complex_scene_test::Vec3;
  namespace support = complex_scene_test;

  constexpr double kGeometryRelativeTolerance = 1e-12;

  std::string scratch_path(const std::string& name) {
    return (std::filesystem::current_path() / ("complex_scene_" + name)).string();
  }

  bool same_mesh(CheckLog& log,
                 const std::string& label,
                 const cs::TriangleMesh& loaded,
                 const cs::TriangleMesh& expected) {
    bool ok = log.equal(label + " vertex count",
                        static_cast<std::int64_t>(loaded.vertices_m.size()),
                        static_cast<std::int64_t>(expected.vertices_m.size()));
    ok = log.equal(label + " triangle count",
                   static_cast<std::int64_t>(loaded.triangles.size()),
                   static_cast<std::int64_t>(expected.triangles.size())) &&
         ok;
    ok = log.equal(label + " material id count",
                   static_cast<std::int64_t>(loaded.material_ids.size()),
                   static_cast<std::int64_t>(expected.material_ids.size())) &&
         ok;
    if (!ok) {
      return false;
    }

    std::int64_t vertex_mismatches = 0;
    for (std::size_t index = 0; index < expected.vertices_m.size(); ++index) {
      vertex_mismatches += loaded.vertices_m[index] != expected.vertices_m[index] ? 1 : 0;
    }
    std::int64_t triangle_mismatches = 0;
    std::int64_t material_mismatches = 0;
    for (std::size_t index = 0; index < expected.triangles.size(); ++index) {
      triangle_mismatches += loaded.triangles[index] != expected.triangles[index] ? 1 : 0;
      material_mismatches += loaded.material_ids[index] != expected.material_ids[index] ? 1 : 0;
    }
    ok = log.equal(label + " vertices differing (bitwise)", vertex_mismatches, 0) && ok;
    ok = log.equal(label + " triangles differing", triangle_mismatches, 0) && ok;
    ok = log.equal(label + " material ids differing", material_mismatches, 0) && ok;
    ok = log.is_true(label + " material names equal",
                     loaded.material_names == expected.material_names) &&
         ok;
    return ok;
  }

  struct NamedMesh {
    std::string name;
    cs::TriangleMesh mesh;
  };

  std::vector<NamedMesh> procedural_meshes() {
    return {
        {"plate", cs::make_plate(0.5, 0.3, 4)},
        {"box", cs::make_box(1.0, 0.6, 0.4)},
        {"dihedral", cs::make_dihedral(1.0, 0.5, 4)},
        {"trihedral", cs::make_trihedral(0.5, 4)},
        {"sphere", cs::make_sphere(0.1, 3)},
    };
  }

  int obj_round_trip() {
    CheckLog log("complex_scene.mesh.obj_round_trip");
    for (const NamedMesh& entry : procedural_meshes()) {
      const std::string path = scratch_path(entry.name + "_round_trip.obj");
      if (!log.status_ok(entry.name + " write_obj", cs::write_obj(entry.mesh, path))) {
        continue;
      }
      cs::TriangleMesh loaded;
      if (!log.status_ok(entry.name + " load_obj", cs::load_obj(path, loaded))) {
        continue;
      }
      same_mesh(log, entry.name, loaded, entry.mesh);
      std::remove(path.c_str());
    }
    return log.finish();
  }

  // v/vt/vn, v//vn, v/vt and bare index forms, a quad fan-split from its first
  // vertex, two usemtl groups (ids in first-use order, a group may recur), o/g lines.
  int obj_hand_written() {
    CheckLog log("complex_scene.mesh.obj_hand_written");
    const std::string path = scratch_path("hand_written.obj");
    {
      std::ofstream file(path);
      file << "# hand-written test mesh\n"
              "o body\n"
              "v 0 0 0\n"
              "v 1.5 0 0\n"
              "v 1.5 2.25 0\n"
              "v 0 2.25 0\n"
              "v 0.125 -0.5 3e-1\n"
              "vt 0 0\n"
              "vt 1 0\n"
              "vt 1 1\n"
              "vn 0 0 1\n"
              "\n"
              "g top\n"
              "usemtl steel\n"
              "f 1/1/1 2/2/1 3/3/1 4/1/1\n"
              "g side\n"
              "usemtl glass\n"
              "f 1//1 2//1 5//1\n"
              "f 1/1 5/2 4/3\n"
              "usemtl steel\n"
              "f 2 3 5\n";
    }

    cs::TriangleMesh expected;
    expected.vertices_m = {{0.0, 0.0, 0.0},
                           {1.5, 0.0, 0.0},
                           {1.5, 2.25, 0.0},
                           {0.0, 2.25, 0.0},
                           {0.125, -0.5, 0.3}};
    expected.triangles = {{0, 1, 2}, {0, 2, 3}, {0, 1, 4}, {0, 4, 3}, {1, 2, 4}};
    expected.material_ids = {0, 0, 1, 1, 0};
    expected.material_names = {"steel", "glass"};

    cs::TriangleMesh loaded;
    if (log.status_ok("load_obj", cs::load_obj(path, loaded))) {
      same_mesh(log, "hand-written", loaded, expected);
    }
    std::remove(path.c_str());
    return log.finish();
  }

  const cs::Material* find_material(const std::vector<cs::Material>& materials,
                                    const std::string& name) {
    for (const cs::Material& material : materials) {
      if (material.name == name) {
        return &material;
      }
    }
    return nullptr;
  }

  // ITU-R P.2040: eps' = a f^b, sigma = c f^d (S/m), eps'' = 17.98 sigma / f, f in GHz.
  // With the exp(+j omega t) time convention a lossy medium has eps = eps' - j eps''.
  void check_itu_material(CheckLog& log,
                          const std::vector<cs::Material>& materials,
                          const std::string& name,
                          double a,
                          double b,
                          double c,
                          double d,
                          double frequency_hz) {
    const cs::Material* material = find_material(materials, name);
    if (!log.is_true(name + " present", material != nullptr)) {
      return;
    }
    const double frequency_ghz = frequency_hz / 1e9;
    const double real_part = a * std::pow(frequency_ghz, b);
    const double conductivity_s_per_m = c * std::pow(frequency_ghz, d);
    const double loss_part = 17.98 * conductivity_s_per_m / frequency_ghz;
    const std::string at = " at " + std::to_string(frequency_ghz) + " GHz";
    log.near_rel(name + " eps'" + at,
                 material->relative_permittivity.real(),
                 real_part,
                 kGeometryRelativeTolerance);
    log.near_rel(name + " Im(eps) = -eps''" + at,
                 material->relative_permittivity.imag(),
                 -loss_part,
                 kGeometryRelativeTolerance);
    log.is_true(name + " not a perfect conductor", !material->perfect_conductor);
  }

  int materials_itu_p2040(const std::string& materials_path) {
    CheckLog log("complex_scene.mesh.materials_itu_p2040");
    for (const double frequency_hz : {10e9, 3e9}) {
      std::vector<cs::Material> materials;
      if (!log.status_ok("load_materials " + materials_path,
                         cs::load_materials(materials_path, frequency_hz, materials))) {
        continue;
      }
      check_itu_material(log, materials, "concrete", 5.24, 0.0, 0.0462, 0.7822, frequency_hz);
      check_itu_material(log, materials, "wet_ground", 30.0, -0.4, 0.15, 1.3, frequency_hz);
      const cs::Material* metal = find_material(materials, "metal");
      log.is_true("metal is a perfect conductor", metal != nullptr && metal->perfect_conductor);
    }
    return log.finish();
  }

  struct Extent {
    Vec3 minimum{1e300, 1e300, 1e300};
    Vec3 maximum{-1e300, -1e300, -1e300};
  };

  Extent vertex_extent(const cs::TriangleMesh& mesh) {
    Extent extent;
    for (const Vec3& vertex : mesh.vertices_m) {
      for (int axis = 0; axis < 3; ++axis) {
        extent.minimum[axis] = std::min(extent.minimum[axis], vertex[axis]);
        extent.maximum[axis] = std::max(extent.maximum[axis], vertex[axis]);
      }
    }
    return extent;
  }

  void check_extent(CheckLog& log,
                    const std::string& label,
                    const cs::TriangleMesh& mesh,
                    const Vec3& minimum,
                    const Vec3& maximum) {
    const Extent extent = vertex_extent(mesh);
    const char* axes = "xyz";
    for (int axis = 0; axis < 3; ++axis) {
      log.near_abs(label + " min " + axes[axis], extent.minimum[axis], minimum[axis], 1e-12);
      log.near_abs(label + " max " + axes[axis], extent.maximum[axis], maximum[axis], 1e-12);
    }
  }

  // Each triangle: the plug-in's normal and area agree with the winding, and every
  // triangle is PEC material 0 named "pec".
  void check_triangle_basics(CheckLog& log,
                             const std::string& label,
                             const cs::TriangleMesh& mesh) {
    double worst_normal_error = 0.0;
    double worst_area_error = 0.0;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      const Triangle vertices = support::mesh_triangle(mesh, index);
      const Vec3 normal = cs::triangle_normal(mesh, index);
      const Vec3 normal_difference = support::subtract(normal, support::winding_normal(vertices));
      worst_normal_error = std::max(worst_normal_error, support::length(normal_difference));
      const double area = support::winding_area_m2(vertices);
      worst_area_error =
          std::max(worst_area_error, std::abs(cs::triangle_area_m2(mesh, index) - area) / area);
    }
    log.at_most(label + " triangle_normal vs winding, max |difference|", worst_normal_error, 1e-12);
    log.at_most(label + " triangle_area_m2 vs winding, max relative difference",
                worst_area_error,
                kGeometryRelativeTolerance);
    bool all_pec = mesh.material_ids.size() == mesh.triangles.size();
    for (const std::uint32_t id : mesh.material_ids) {
      all_pec = all_pec && id == 0;
    }
    log.is_true(label + " every triangle has material 0", all_pec);
    log.is_true(label + " material 0 is \"pec\"",
                !mesh.material_names.empty() && mesh.material_names[0] == "pec");
  }

  // Sums the area of triangles whose winding normal equals the given axis normal.
  double area_with_normal(const cs::TriangleMesh& mesh, const Vec3& normal) {
    double area = 0.0;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      const Triangle vertices = support::mesh_triangle(mesh, index);
      if (support::length(support::subtract(support::winding_normal(vertices), normal)) <= 1e-12) {
        area += support::winding_area_m2(vertices);
      }
    }
    return area;
  }

  double total_area(const cs::TriangleMesh& mesh) {
    double area = 0.0;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      area += support::winding_area_m2(support::mesh_triangle(mesh, index));
    }
    return area;
  }

  // Divergence theorem: (1/3) sum (centroid . n) A equals the enclosed volume of a
  // closed surface with outward normals, and its negative for inward normals.
  double enclosed_volume(const cs::TriangleMesh& mesh) {
    double volume = 0.0;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      const Triangle vertices = support::mesh_triangle(mesh, index);
      const Vec3 normal = support::winding_normal(vertices);
      volume += support::dot(support::triangle_centroid(vertices), normal) *
                support::winding_area_m2(vertices) / 3.0;
    }
    return volume;
  }

  int procedural_plate() {
    CheckLog log("complex_scene.mesh.procedural_plate");
    const double width_m = 0.5;
    const double height_m = 0.3;
    for (const int subdivisions : {1, 4}) {
      const cs::TriangleMesh mesh = cs::make_plate(width_m, height_m, subdivisions);
      const std::string label = "subdivisions " + std::to_string(subdivisions);
      log.note(label + ": " + std::to_string(mesh.triangles.size()) + " triangles");
      check_triangle_basics(log, label, mesh);
      log.near_rel(label + " total area", total_area(mesh), width_m * height_m, 1e-12);
      log.near_rel(label + " area with normal +z",
                   area_with_normal(mesh, {0.0, 0.0, 1.0}),
                   width_m * height_m,
                   1e-12);
      check_extent(log,
                   label,
                   mesh,
                   {-width_m / 2, -height_m / 2, 0.0},
                   {width_m / 2, height_m / 2, 0.0});
    }
    return log.finish();
  }

  int procedural_box() {
    CheckLog log("complex_scene.mesh.procedural_box");
    const Vec3 size_m{1.0, 0.6, 0.4};
    const cs::TriangleMesh mesh = cs::make_box(size_m[0], size_m[1], size_m[2]);
    check_triangle_basics(log, "box", mesh);
    log.near_rel("total area",
                 total_area(mesh),
                 2.0 * (size_m[0] * size_m[1] + size_m[1] * size_m[2] + size_m[2] * size_m[0]),
                 1e-12);
    const char* axes = "xyz";
    for (int axis = 0; axis < 3; ++axis) {
      const double face_area = size_m[(axis + 1) % 3] * size_m[(axis + 2) % 3];
      for (const double sign : {1.0, -1.0}) {
        Vec3 normal{0.0, 0.0, 0.0};
        normal[axis] = sign;
        log.near_rel(std::string("area with normal ") + (sign > 0 ? "+" : "-") + axes[axis],
                     area_with_normal(mesh, normal),
                     face_area,
                     1e-12);
      }
    }
    log.near_rel("enclosed volume (outward normals)",
                 enclosed_volume(mesh),
                 size_m[0] * size_m[1] * size_m[2],
                 1e-12);
    check_extent(log, "box", mesh, support::scale(size_m, -0.5), support::scale(size_m, 0.5));
    return log.finish();
  }

  int procedural_dihedral() {
    CheckLog log("complex_scene.mesh.procedural_dihedral");
    const double fold_length_m = 1.0;
    const double plate_width_m = 0.5;
    const cs::TriangleMesh mesh = cs::make_dihedral(fold_length_m, plate_width_m, 4);
    check_triangle_basics(log, "dihedral", mesh);
    const double plate_area = fold_length_m * plate_width_m;
    log.near_rel("total area", total_area(mesh), 2.0 * plate_area, 1e-12);
    log.near_rel("area with normal +y (plate on y=0)",
                 area_with_normal(mesh, {0.0, 1.0, 0.0}),
                 plate_area,
                 1e-12);
    log.near_rel("area with normal +z (plate on z=0)",
                 area_with_normal(mesh, {0.0, 0.0, 1.0}),
                 plate_area,
                 1e-12);

    const Extent extent = vertex_extent(mesh);
    log.near_abs("fold extent along x",
                 extent.maximum[0] - extent.minimum[0],
                 fold_length_m,
                 1e-12);
    log.is_true("fold line passes through the origin",
                extent.minimum[0] <= 0.0 && extent.maximum[0] >= 0.0);
    log.near_abs("min y", extent.minimum[1], 0.0, 1e-12);
    log.near_abs("max y", extent.maximum[1], plate_width_m, 1e-12);
    log.near_abs("min z", extent.minimum[2], 0.0, 1e-12);
    log.near_abs("max z", extent.maximum[2], plate_width_m, 1e-12);

    bool on_planes = true;
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      const Triangle vertices = support::mesh_triangle(mesh, index);
      const Vec3 normal = support::winding_normal(vertices);
      const int axis = std::abs(normal[1]) > 0.5 ? 1 : 2;
      for (const Vec3& vertex : vertices) {
        on_planes = on_planes && std::abs(vertex[axis]) <= 1e-12;
      }
    }
    log.is_true("each plate lies in its plane (y=0 or z=0)", on_planes);
    return log.finish();
  }

  int procedural_trihedral() {
    CheckLog log("complex_scene.mesh.procedural_trihedral");
    const double edge_m = 0.5;
    const cs::TriangleMesh mesh = cs::make_trihedral(edge_m, 4);
    check_triangle_basics(log, "trihedral", mesh);
    log.near_rel("total area", total_area(mesh), 3.0 * edge_m * edge_m, 1e-12);
    const char* axes = "xyz";
    for (int axis = 0; axis < 3; ++axis) {
      Vec3 normal{0.0, 0.0, 0.0};
      normal[axis] = 1.0;
      log.near_rel(std::string("area with normal +") + axes[axis],
                   area_with_normal(mesh, normal),
                   edge_m * edge_m,
                   1e-12);
    }
    check_extent(log, "trihedral", mesh, {0.0, 0.0, 0.0}, {edge_m, edge_m, edge_m});
    return log.finish();
  }

  int procedural_sphere() {
    CheckLog log("complex_scene.mesh.procedural_sphere");
    const double radius_m = 0.25;
    for (const int refinement : {0, 2, 4}) {
      const cs::TriangleMesh mesh = cs::make_sphere(radius_m, refinement);
      const std::string label = "refinement " + std::to_string(refinement);
      check_triangle_basics(log, label, mesh);
      log.equal(label + " triangle count",
                static_cast<std::int64_t>(mesh.triangles.size()),
                20 * (std::int64_t{1} << (2 * refinement)));
      double worst_radius_error = 0.0;
      for (const Vec3& vertex : mesh.vertices_m) {
        worst_radius_error =
            std::max(worst_radius_error, std::abs(support::length(vertex) - radius_m) / radius_m);
      }
      log.at_most(label + " vertices on the sphere, max relative radius error",
                  worst_radius_error,
                  kGeometryRelativeTolerance);
      std::int64_t inward = 0;
      for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
        const Triangle vertices = support::mesh_triangle(mesh, index);
        const double outward =
            support::dot(support::winding_normal(vertices), support::triangle_centroid(vertices));
        inward += outward <= 0.0 ? 1 : 0;
      }
      log.equal(label + " triangles with inward normal", inward, 0);
    }
    return log.finish();
  }

  // An inscribed icosphere's area is below 4 pi a^2 and its deficit falls as the
  // squared edge length, so by about 4x per refinement level (second order).
  int sphere_area_convergence() {
    CheckLog log("complex_scene.mesh.sphere_area_convergence");
    const double radius_m = 0.25;
    const double sphere_area = 4.0 * support::kPi * radius_m * radius_m;
    std::vector<double> deficits;
    for (int refinement = 0; refinement <= 6; ++refinement) {
      const double area = total_area(cs::make_sphere(radius_m, refinement));
      const double deficit = 1.0 - area / sphere_area;
      deficits.push_back(deficit);
      log.is_true("refinement " + std::to_string(refinement) + " area below 4 pi a^2",
                  deficit > 0.0,
                  "relative deficit " + std::to_string(deficit));
    }
    for (std::size_t level = 2; level + 1 < deficits.size(); ++level) {
      const double ratio = deficits[level] / deficits[level + 1];
      log.is_true("deficit ratio level " + std::to_string(level) + "/" + std::to_string(level + 1) +
                      " in [3, 5]",
                  ratio >= 3.0 && ratio <= 5.0,
                  std::to_string(ratio));
    }
    log.at_most("refinement 6 relative area deficit", deficits.back(), 1e-4);
    return log.finish();
  }

  // ---- OBJ edge cases ----

  // Writes text verbatim (binary, so CRLF survives), loads it, removes the file.
  curf::Status load_obj_text(const std::string& name,
                             const std::string& text,
                             cs::TriangleMesh& mesh) {
    const std::string path = scratch_path(name + ".obj");
    {
      std::ofstream file(path, std::ios::binary);
      file << text;
    }
    const curf::Status status = cs::load_obj(path, mesh);
    std::remove(path.c_str());
    return status;
  }

  int obj_check(const std::string& check,
                const std::string& text,
                const cs::TriangleMesh& expected) {
    CheckLog log("complex_scene.mesh." + check);
    cs::TriangleMesh loaded;
    if (log.status_ok("load_obj", load_obj_text(check, text, loaded))) {
      same_mesh(log, check, loaded, expected);
    }
    return log.finish();
  }

  const std::vector<Vec3> kSquareVertices{{0.0, 0.0, 0.0},
                                          {1.0, 0.0, 0.0},
                                          {1.0, 1.0, 0.0},
                                          {0.0, 1.0, 0.0}};

  // A negative index counts back from the last vertex read so far (-1 = latest).
  int obj_negative_indices() {
    cs::TriangleMesh expected;
    expected.vertices_m = kSquareVertices;
    expected.triangles = {{0, 1, 2}, {0, 2, 3}, {3, 0, 1}};
    expected.material_ids = {0, 0, 0};
    expected.material_names = {"steel"};
    return obj_check("obj_negative_indices",
                     "usemtl steel\n"
                     "v 0 0 0\n"
                     "v 1 0 0\n"
                     "v 1 1 0\n"
                     "f -3 -2 -1\n"
                     "v 0 1 0\n"
                     "f -4/1/1 -2//1 -1/2\n"
                     "f -1 1 -3\n",
                     expected);
  }

  int obj_crlf() {
    cs::TriangleMesh expected;
    expected.vertices_m = kSquareVertices;
    expected.triangles = {{0, 1, 2}, {0, 2, 3}};
    expected.material_ids = {0, 0};
    expected.material_names = {"steel"};
    return obj_check("obj_crlf",
                     "# CRLF file\r\n"
                     "v 0 0 0\r\n"
                     "v 1 0 0\r\n"
                     "v 1 1 0\r\n"
                     "v 0 1 0\r\n"
                     "\r\n"
                     "usemtl steel\r\n"
                     "f 1 2 3 4\r\n",
                     expected);
  }

  // '#' starts a comment anywhere on a line, including after face data and after a
  // usemtl name, whose name then ends before the comment.
  int obj_inline_comments() {
    cs::TriangleMesh expected;
    expected.vertices_m = kSquareVertices;
    expected.triangles = {{0, 1, 2}, {0, 2, 3}};
    expected.material_ids = {0, 0};
    expected.material_names = {"glass"};
    return obj_check("obj_inline_comments",
                     "v 0 0 0 # origin\n"
                     "v 1 0 0\n"
                     "v 1 1 0\n"
                     "v 0 1 0\n"
                     "usemtl glass # translucent\n"
                     "f 1 2 3 # first face\n"
                     "f 1 3 4 # second face\n",
                     expected);
  }

  // Faces before any usemtl get the material "default" (mesh.hpp), with the next id.
  int obj_default_material() {
    cs::TriangleMesh expected;
    expected.vertices_m = kSquareVertices;
    expected.triangles = {{0, 1, 2}, {0, 2, 3}, {0, 1, 3}};
    expected.material_ids = {0, 1, 0};
    expected.material_names = {"default", "steel"};
    return obj_check("obj_default_material",
                     "v 0 0 0\n"
                     "v 1 0 0\n"
                     "v 1 1 0\n"
                     "v 0 1 0\n"
                     "f 1 2 3\n"
                     "usemtl steel\n"
                     "f 1 3 4\n"
                     "usemtl default\n"
                     "f 1 2 4\n",
                     expected);
  }

  int obj_out_of_range() {
    CheckLog log("complex_scene.mesh.obj_out_of_range");
    const std::string vertices = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n";
    const std::vector<std::pair<std::string, std::string>> faces{
        {"index past the last vertex", "f 1 2 5\n"},
        {"index 0", "f 0 1 2\n"},
        {"negative index before the first vertex", "f -5 1 2\n"},
        {"non-numeric index", "f 1 2 x\n"},
    };
    for (const auto& [name, face] : faces) {
      cs::TriangleMesh loaded;
      const curf::Status status = load_obj_text("out_of_range", vertices + face, loaded);
      log.is_true(name + ": invalid_argument",
                  status.code == curf::StatusCode::invalid_argument,
                  "status " + std::to_string(static_cast<int>(status.code)));
    }
    return log.finish();
  }

  // A degenerate face is kept; its area is 0 and its normal is the zero vector (not NaN).
  int obj_degenerate_face() {
    CheckLog log("complex_scene.mesh.obj_degenerate_face");
    cs::TriangleMesh loaded;
    if (!log.status_ok("load_obj",
                       load_obj_text("degenerate",
                                     "v 0 0 0\nv 1 0 0\nv 2 0 0\nv 0 1 0\n"
                                     "f 1 2 3\nf 1 1 4\nf 1 2 4\n",
                                     loaded)) ||
        !log.equal("triangle count", std::ssize(loaded.triangles), 3)) {
      return log.finish();
    }
    for (const std::size_t index : {std::size_t{0}, std::size_t{1}}) {
      const std::string label = "degenerate face " + std::to_string(index);
      log.near_abs(label + " area", cs::triangle_area_m2(loaded, index), 0.0, 0.0);
      const Vec3 normal = cs::triangle_normal(loaded, index);
      log.is_true(label + " normal is (0, 0, 0)",
                  normal[0] == 0.0 && normal[1] == 0.0 && normal[2] == 0.0,
                  std::to_string(normal[0]) + ", " + std::to_string(normal[1]) + ", " +
                      std::to_string(normal[2]));
    }
    log.near_abs("regular face area", cs::triangle_area_m2(loaded, 2), 0.5, 1e-15);
    return log.finish();
  }

  // The open-edge count by ordered maps: the reference for cs::open_edge_count. Vertices
  // weld when their coordinates compare equal (-0 equals +0).
  std::int64_t reference_open_edges(const cs::TriangleMesh& mesh) {
    std::map<std::array<double, 3>, std::uint32_t> first_index;
    std::vector<std::uint32_t> welded(mesh.vertices_m.size());
    for (std::size_t vertex = 0; vertex < mesh.vertices_m.size(); ++vertex)
      welded[vertex] =
          first_index.emplace(mesh.vertices_m[vertex], static_cast<std::uint32_t>(vertex))
              .first->second;
    std::map<std::pair<std::uint32_t, std::uint32_t>, std::int64_t> uses;
    for (const std::array<std::uint32_t, 3>& triangle : mesh.triangles) {
      const std::uint32_t corners[3] = {welded[triangle[0]],
                                        welded[triangle[1]],
                                        welded[triangle[2]]};
      if (corners[0] == corners[1] || corners[1] == corners[2] || corners[2] == corners[0])
        continue;
      for (int corner = 0; corner < 3; ++corner) {
        const std::uint32_t first = corners[corner];
        const std::uint32_t second = corners[(corner + 1) % 3];
        ++uses[{std::min(first, second), std::max(first, second)}];
      }
    }
    std::int64_t open = 0;
    for (const auto& [edge, count] : uses) open += count == 1 ? 1 : 0;
    return open;
  }

  // Unshared corners: every triangle gets its own three vertices, so only welding closes it.
  cs::TriangleMesh unshared(const cs::TriangleMesh& mesh) {
    cs::TriangleMesh soup;
    for (const std::array<std::uint32_t, 3>& triangle : mesh.triangles) {
      const std::uint32_t first = static_cast<std::uint32_t>(soup.vertices_m.size());
      for (const std::uint32_t corner : triangle)
        soup.vertices_m.push_back(mesh.vertices_m[corner]);
      soup.triangles.push_back({first, first + 1, first + 2});
    }
    return soup;
  }

  // Closed and open meshes, welding (with -0 against +0), degenerate faces, edges of three
  // faces, and a random soup on a small lattice, each against the ordered-map reference.
  int open_edge_count() {
    CheckLog log("complex_scene.mesh.open_edge_count");
    const auto check =
        [&](const std::string& label, const cs::TriangleMesh& mesh, std::int64_t expected) {
          const std::int64_t measured = static_cast<std::int64_t>(cs::open_edge_count(mesh));
          log.equal(label + " against the reference", measured, reference_open_edges(mesh));
          if (expected >= 0) log.equal(label, measured, expected);
        };
    const cs::TriangleMesh box = cs::make_box(2.0, 3.0, 4.0);
    check("box", box, 0);
    check("unshared box", unshared(box), 0);
    check("sphere", unshared(cs::make_sphere(1.0, 3)), 0);
    const cs::TriangleMesh plate = cs::make_plate(1.0, 1.0, 4);
    check("plate", plate, -1);
    log.is_true("plate is open", cs::open_edge_count(plate) > 0);

    cs::TriangleMesh open_box = unshared(box);
    open_box.triangles.pop_back();
    check("box without a face", open_box, 3);

    // A box centered on the origin has zero coordinates only through its faces' centers, so
    // a box from 0 to 1, with -0 written on half of the corners that are 0.
    cs::TriangleMesh signed_zero = unshared(cs::make_box(1.0, 1.0, 1.0));
    for (cs::Vec3& vertex : signed_zero.vertices_m)
      for (double& coordinate : vertex) coordinate += 0.5;
    for (std::size_t vertex = 0; vertex < signed_zero.vertices_m.size(); vertex += 2)
      for (double& coordinate : signed_zero.vertices_m[vertex])
        if (coordinate == 0.0) coordinate = -0.0;
    check("box with -0 and +0 corners", signed_zero, 0);

    cs::TriangleMesh degenerate = box;
    degenerate.triangles.push_back({0, 0, 1});
    degenerate.triangles.push_back({0, 1, 2});
    check("box with a degenerate and a stray face", degenerate, -1);

    cs::TriangleMesh fan;
    fan.vertices_m = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}, {0, -1, 0}, {0, 0, 1}};
    fan.triangles = {{0, 1, 2}, {0, 1, 3}, {0, 1, 4}};
    check("three faces on one edge", fan, 6);
    check("empty", cs::TriangleMesh{}, 0);

    cs::TriangleMesh soup;
    std::uint64_t state = 0x2545f4914f6cdd1dULL;
    const auto next = [&] {
      state ^= state << 13;
      state ^= state >> 7;
      state ^= state << 17;
      return state;
    };
    for (int vertex = 0; vertex < 3000; ++vertex) {
      cs::Vec3 position{};
      for (double& coordinate : position)
        coordinate = static_cast<double>(static_cast<int>(next() % 5)) - 2.0;
      soup.vertices_m.push_back(position);
    }
    for (int triangle = 0; triangle < 4000; ++triangle)
      soup.triangles.push_back({static_cast<std::uint32_t>(next() % 3000),
                                static_cast<std::uint32_t>(next() % 3000),
                                static_cast<std::uint32_t>(next() % 3000)});
    check("random soup", soup, -1);
    return log.finish();
  }

  std::string write_scratch(const std::string& name, const std::string& text) {
    const std::string path = scratch_path(name);
    std::ofstream(path) << text;
    return path;
  }

  bool is_invalid(const curf::Status& status) {
    return status.code == curf::StatusCode::invalid_argument;
  }

  // The catalog's diffuse fields, their defaults, and the refusals.
  int materials_diffuse_fields(const std::string& materials_path) {
    CheckLog log("complex_scene.mesh.materials_diffuse_fields");
    std::vector<cs::Material> materials;
    if (!log.status_ok("load_materials " + materials_path,
                       cs::load_materials(materials_path, 10e9, materials))) {
      return log.finish();
    }
    // The example catalog: every material has S = 0 except car_metal (0.99).
    for (const cs::Material& material : materials) {
      const double expected = material.name == "car_metal" ? 0.99 : 0.0;
      log.near_abs(material.name + " scattering_coeff",
                   material.diffuse.scattering_coefficient,
                   expected,
                   0.0);
      log.is_true(material.name + " pattern lambertian (no scattering_pattern field)",
                  material.diffuse.pattern == cs::ScatteringPattern::lambertian);
    }
    if (const cs::Material* water = find_material(materials, "fresh_water")) {
      log.equal("fresh_water exponent_alpha_r", water->diffuse.alpha_r, 40);
      log.equal("fresh_water exponent_alpha_i", water->diffuse.alpha_i, 40);
      log.near_abs("fresh_water lambda_r", water->diffuse.lambda_r, 1.0, 0.0);
    }
    if (const cs::Material* glass =
            find_material(materials, "fiberglass_dielectric_nasa_cr_192180_xband")) {
      log.near_abs("fiberglass default S", glass->diffuse.scattering_coefficient, 0.0, 0.0);
      log.equal("fiberglass default alpha_r", glass->diffuse.alpha_r, 1);
    }

    const std::string parsed =
        write_scratch("diffuse_catalog.json",
                      R"({"steel": {"permittivity_model": "pec", "scattering_coeff": {"value": 0.5},
              "scattering_pattern": "backscattering", "exponent_alpha_r": 4,
              "exponent_alpha_i": {"value": 10}, "lambda_r": 0.2,
              "diffuse_law": {"value": "effective_roughness"}},
            "wall": {"a": 5.24, "b": 0, "c": 0.0462, "d": 0.7822,
              "scattering_coeff": 0.3, "scattering_pattern": {"value": "directive"},
              "exponent_alpha_r": 6}})");
    if (log.status_ok("load diffuse catalog", cs::load_materials(parsed, 10e9, materials))) {
      const cs::Material* steel = find_material(materials, "steel");
      const cs::Material* wall = find_material(materials, "wall");
      if (log.is_true("steel and wall present", steel && wall)) {
        log.near_abs("steel S", steel->diffuse.scattering_coefficient, 0.5, 0.0);
        log.is_true("steel backscattering",
                    steel->diffuse.pattern == cs::ScatteringPattern::backscattering);
        log.equal("steel alpha_r", steel->diffuse.alpha_r, 4);
        log.equal("steel alpha_i", steel->diffuse.alpha_i, 10);
        log.near_abs("steel lambda_r", steel->diffuse.lambda_r, 0.2, 0.0);
        log.is_true("steel stays PEC", steel->perfect_conductor);
        log.near_abs("wall S", wall->diffuse.scattering_coefficient, 0.3, 0.0);
        log.is_true("wall directive", wall->diffuse.pattern == cs::ScatteringPattern::directive);
        log.equal("wall alpha_r", wall->diffuse.alpha_r, 6);
        log.equal("wall alpha_i default", wall->diffuse.alpha_i, 1);
      }
    }

    const std::pair<const char*, const char*> refused[] = {
        {"S above 1", R"({"m": {"permittivity_model": "pec", "scattering_coeff": 1.5}})"},
        {"S below 0", R"({"m": {"permittivity_model": "pec", "scattering_coeff": -0.1}})"},
        {"fractional alpha", R"({"m": {"permittivity_model": "pec", "exponent_alpha_r": 2.5}})"},
        {"zero alpha", R"({"m": {"permittivity_model": "pec", "exponent_alpha_i": 0}})"},
        {"lambda_r above 1", R"({"m": {"permittivity_model": "pec", "lambda_r": 1.2}})"},
        {"unknown pattern", R"({"m": {"permittivity_model": "pec", "scattering_pattern": "x"}})"},
        {"pattern not a string",
         R"({"m": {"permittivity_model": "pec", "scattering_pattern": 3}})"},
        {"unknown law", R"({"m": {"permittivity_model": "pec", "diffuse_law": "tabulated"}})"},
        {"S not a number", R"({"m": {"permittivity_model": "pec", "scattering_coeff": "0.2"}})"}};
    for (const auto& [what, text] : refused) {
      std::vector<cs::Material> ignored;
      log.is_true(
          std::string("refuses ") + what,
          is_invalid(
              cs::load_materials(write_scratch("diffuse_refused.json", text), 10e9, ignored)));
    }
    return log.finish();
  }

  // A material map's per-label "diffuse" object replaces exactly the given fields.
  int material_map_diffuse_override() {
    CheckLog log("complex_scene.mesh.material_map_diffuse_override");
    const std::string map_path = write_scratch("diffuse_map.json",
                                               R"({"material_map": {
              "deck": {"catalog_material": "metal",
                       "diffuse": {"scattering_coeff": 0.5,
                                   "scattering_pattern": "backscattering",
                                   "exponent_alpha_i": 10}},
              "hull": {"catalog_material": "metal"},
              "keel": {"catalog_material": null}}})");
    std::vector<cs::MaterialMapEntry> entries;
    if (!log.status_ok("load_material_map", cs::load_material_map(map_path, entries)) ||
        !log.equal("entry count", std::ssize(entries), 3)) {
      return log.finish();
    }
    log.is_true("deck has an override", entries[0].diffuse.has_value());
    log.is_true("hull has none", !entries[1].diffuse.has_value());
    log.is_true("keel omitted", entries[2].omitted && !entries[2].diffuse.has_value());

    // Over a catalog material with its own diffuse values.
    cs::DiffuseParameters catalog;
    catalog.scattering_coefficient = 0.1;
    catalog.pattern = cs::ScatteringPattern::directive;
    catalog.alpha_r = 7;
    catalog.alpha_i = 3;
    catalog.lambda_r = 0.4;
    cs::DiffuseParameters merged = catalog;
    if (log.status_ok("apply override", cs::apply_diffuse_override(*entries[0].diffuse, merged))) {
      log.near_abs("S replaced", merged.scattering_coefficient, 0.5, 0.0);
      log.is_true("pattern replaced", merged.pattern == cs::ScatteringPattern::backscattering);
      log.equal("alpha_i replaced", merged.alpha_i, 10);
      log.equal("alpha_r from the catalog", merged.alpha_r, 7);
      log.near_abs("lambda_r from the catalog", merged.lambda_r, 0.4, 0.0);
    }

    const std::pair<const char*, const char*> refused[] = {
        {"diffuse on an omitted label",
         R"({"material_map": {"k": {"catalog_material": null, "diffuse": {"scattering_coeff": 0.1}}}})"},
        {"diffuse not an object",
         R"({"material_map": {"k": {"catalog_material": "metal", "diffuse": 0.2}}})"},
        {"unknown diffuse field",
         R"({"material_map": {"k": {"catalog_material": "metal", "diffuse": {"roughness": 1}}}})"},
        {"S out of range",
         R"({"material_map": {"k": {"catalog_material": "metal", "diffuse": {"scattering_coeff": 2}}}})"},
        {"bad pattern",
         R"({"material_map": {"k": {"catalog_material": "metal", "diffuse": {"scattering_pattern": "spot"}}}})"}};
    for (const auto& [what, text] : refused) {
      std::vector<cs::MaterialMapEntry> ignored;
      log.is_true(std::string("refuses ") + what,
                  is_invalid(cs::load_material_map(write_scratch("diffuse_map_refused.json", text),
                                                   ignored)));
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::string materials_path = argc > 2 ? argv[2] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"obj_round_trip", obj_round_trip},
      {"obj_hand_written", obj_hand_written},
      {"materials_itu_p2040", [&] { return materials_itu_p2040(materials_path); }},
      {"procedural_plate", procedural_plate},
      {"procedural_box", procedural_box},
      {"procedural_dihedral", procedural_dihedral},
      {"procedural_trihedral", procedural_trihedral},
      {"procedural_sphere", procedural_sphere},
      {"sphere_area_convergence", sphere_area_convergence},
      {"obj_negative_indices", obj_negative_indices},
      {"obj_crlf", obj_crlf},
      {"obj_inline_comments", obj_inline_comments},
      {"obj_default_material", obj_default_material},
      {"obj_out_of_range", obj_out_of_range},
      {"obj_degenerate_face", obj_degenerate_face},
      {"open_edge_count", open_edge_count},
      {"materials_diffuse_fields", [&] { return materials_diffuse_fields(materials_path); }},
      {"material_map_diffuse_override", material_map_diffuse_override},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_mesh_test <check> [materials.json]\n";
    return 2;
  }
  return found->second();
}

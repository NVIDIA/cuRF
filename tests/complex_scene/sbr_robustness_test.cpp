// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR robustness: tessellation, rotation, occlusion, the wedge and the H/V axes.
 *
 * - tessellation_invariance, rotation_invariance: sigma does not depend on the tessellation or
 *   on a joint rotation of the mesh and the radar.
 * - partial_occlusion: a PEC plate occludes part of the dihedral.
 * - wedge_triple_paths: the triple paths of a 60 deg wedge.
 * - up_direction_sign, row_up_directions: SbrGeometry::up_direction sets the H/V axes per row.
 */

#include "sbr_checks.hpp"

namespace sbr_checks {

  namespace {

    // Robustness checks: tessellation and rigid-rotation invariance, and
    // partial occlusion with the shadow edge on triangle edges.
    constexpr double kInvarianceToleranceDb = 0.05;
    constexpr double kOcclusionToleranceDb = 0.05;

    // coherent_sum restricted to the paths that `include` accepts.
    Complex coherent_sum_if(const std::vector<cs::SbrPath>& paths,
                            int bounce_order,
                            double wave_number,
                            double reference_length_m,
                            const std::function<bool(const cs::SbrPath&)>& include,
                            std::int64_t& count) {
      Complex sum{0.0, 0.0};
      count = 0;
      for (const cs::SbrPath& path : paths) {
        if (path.bounce_order != bounce_order || !include(path)) {
          continue;
        }
        ++count;
        sum += path.amplitude *
               std::exp(Complex{0.0, -wave_number * (path.path_length_m - reference_length_m)});
      }
      return sum;
    }

    // ---- Robustness meshes ----

    // Uniform grid lines 0, 1/s, ..., 1.
    std::vector<double> uniform_breaks(int cells) {
      std::vector<double> breaks;
      for (int index = 0; index <= cells; ++index) {
        breaks.push_back(static_cast<double>(index) / cells);
      }
      return breaks;
    }

    // Non-uniform grid lines: each interior line moved by up to 0.45 / s, so neighboring
    // cells differ in width by up to 19x and the triangles include slivers.
    std::vector<double> random_breaks(int cells, support::SeededGenerator& generator) {
      std::vector<double> breaks = uniform_breaks(cells);
      for (int index = 1; index < cells; ++index) {
        breaks[index] += generator.uniform(-0.45, 0.45) / cells;
      }
      return breaks;
    }

    // A planar face origin + u edge_u + v edge_v over the grid breaks_u x breaks_v, two
    // counter-clockwise triangles per cell (normal along edge_u x edge_v). With a
    // generator, interior vertices move in the face plane by up to 0.15 of their smaller
    // neighboring cell in each direction and each cell picks its diagonal at random. That
    // bound keeps every triangle's orientation: in cell units the worst triangle has
    // cross product >= 0.7 * 0.7 - 0.3 * 1.3 = 0.1 > 0.
    void append_face(std::vector<Triangle>& triangles,
                     const Vec3& origin_m,
                     const Vec3& edge_u_m,
                     const Vec3& edge_v_m,
                     const std::vector<double>& breaks_u,
                     const std::vector<double>& breaks_v,
                     support::SeededGenerator* generator) {
      const std::size_t count_u = breaks_u.size();
      const std::size_t count_v = breaks_v.size();
      std::vector<Vec3> grid(count_u * count_v);
      for (std::size_t i = 0; i < count_u; ++i) {
        for (std::size_t j = 0; j < count_v; ++j) {
          double u = breaks_u[i];
          double v = breaks_v[j];
          const bool interior = i > 0 && j > 0 && i + 1 < count_u && j + 1 < count_v;
          if (generator != nullptr && interior) {
            const double room_u = 0.15 * std::min(u - breaks_u[i - 1], breaks_u[i + 1] - u);
            const double room_v = 0.15 * std::min(v - breaks_v[j - 1], breaks_v[j + 1] - v);
            u += generator->uniform(-room_u, room_u);
            v += generator->uniform(-room_v, room_v);
          }
          grid[i * count_v + j] =
              support::add(origin_m,
                           support::add(support::scale(edge_u_m, u), support::scale(edge_v_m, v)));
        }
      }
      for (std::size_t i = 0; i + 1 < count_u; ++i) {
        for (std::size_t j = 0; j + 1 < count_v; ++j) {
          const Vec3& a = grid[i * count_v + j];
          const Vec3& b = grid[(i + 1) * count_v + j];
          const Vec3& c = grid[(i + 1) * count_v + j + 1];
          const Vec3& d = grid[i * count_v + j + 1];
          if (generator != nullptr && generator->uniform() < 0.5) {
            triangles.push_back({a, b, d});
            triangles.push_back({b, c, d});
          } else {
            triangles.push_back({a, b, c});
            triangles.push_back({a, c, d});
          }
        }
      }
    }

    // Every triangle has positive area and the winding normal of its face.
    bool faces_well_formed(const std::vector<Triangle>& triangles,
                           const std::vector<Vec3>& normals) {
      for (std::size_t index = 0; index < triangles.size(); ++index) {
        const Vec3 doubled =
            support::cross(support::subtract(triangles[index][1], triangles[index][0]),
                           support::subtract(triangles[index][2], triangles[index][0]));
        if (!(support::length(doubled) > 0.0) ||
            support::dot(support::unit(doubled), normals[index]) < 1.0 - 1e-12) {
          return false;
        }
      }
      return true;
    }

    // The jittered, non-uniform triangulation of the dihedral (fold centered on x = 0) or
    // the trihedral: the same faces as make_dihedral / make_trihedral.
    Scene jittered_scene(CheckLog& log, bool dihedral) {
      support::SeededGenerator generator(dihedral ? 20261031 : 20261032);
      constexpr int kCells = 7;
      std::vector<Triangle> triangles;
      std::vector<Vec3> normals;
      auto face = [&](const Vec3& origin_m, const Vec3& edge_u_m, const Vec3& edge_v_m) {
        const std::size_t before = triangles.size();
        append_face(triangles,
                    origin_m,
                    edge_u_m,
                    edge_v_m,
                    random_breaks(kCells, generator),
                    random_breaks(kCells, generator),
                    &generator);
        normals.resize(triangles.size(), support::unit(support::cross(edge_u_m, edge_v_m)));
        return triangles.size() - before;
      };
      if (dihedral) {
        const Vec3 fold_start{-0.5 * kFoldLengthM, 0.0, 0.0};
        face(fold_start, {kFoldLengthM, 0.0, 0.0}, {0.0, kPlateWidthM, 0.0});  // normal +z
        face(fold_start, {0.0, 0.0, kPlateWidthM}, {kFoldLengthM, 0.0, 0.0});  // normal +y
      } else {
        const double edge_m = kTrihedralEdgeM;
        face({0.0, 0.0, 0.0}, {edge_m, 0.0, 0.0}, {0.0, edge_m, 0.0});  // normal +z
        face({0.0, 0.0, 0.0}, {0.0, edge_m, 0.0}, {0.0, 0.0, edge_m});  // normal +x
        face({0.0, 0.0, 0.0}, {0.0, 0.0, edge_m}, {edge_m, 0.0, 0.0});  // normal +y
      }
      log.is_true(std::string(dihedral ? "jittered dihedral" : "jittered trihedral") +
                      " triangles have positive area and their face's normal",
                  faces_well_formed(triangles, normals));
      return pec_scene(
          mesh_from_triangles(triangles, std::vector<std::uint32_t>(triangles.size(), 0), {"pec"}));
    }

    // Rodrigues rotation by angle_rad about axis.
    std::array<Vec3, 3> rotation_rows(const Vec3& axis, double angle_rad) {
      const Vec3 k = support::unit(axis);
      const double c = std::cos(angle_rad);
      const double s = std::sin(angle_rad);
      const double t = 1.0 - c;
      return {Vec3{c + t * k[0] * k[0], t * k[0] * k[1] - s * k[2], t * k[0] * k[2] + s * k[1]},
              Vec3{t * k[1] * k[0] + s * k[2], c + t * k[1] * k[1], t * k[1] * k[2] - s * k[0]},
              Vec3{t * k[2] * k[0] - s * k[1], t * k[2] * k[1] + s * k[0], c + t * k[2] * k[2]}};
    }

    Vec3 rotate(const std::array<Vec3, 3>& rows, const Vec3& vector) {
      return {support::dot(rows[0], vector),
              support::dot(rows[1], vector),
              support::dot(rows[2], vector)};
    }

    std::array<Vec3, 3> transpose(const std::array<Vec3, 3>& rows) {
      return {Vec3{rows[0][0], rows[1][0], rows[2][0]},
              Vec3{rows[0][1], rows[1][1], rows[2][1]},
              Vec3{rows[0][2], rows[1][2], rows[2][2]}};
    }

    Scene rotated_scene(const Scene& scene, const std::array<Vec3, 3>& rows) {
      Scene rotated = scene;
      for (Vec3& vertex : rotated.mesh.vertices_m) {
        vertex = rotate(rows, vertex);
      }
      return rotated;
    }

    // sigma of the coherent sum of the given orders, relative to reference_length_m.
    double order_rcs_m2(const std::vector<cs::SbrPath>& paths,
                        const std::vector<int>& orders,
                        double wave_number,
                        double reference_length_m) {
      Complex sum{0.0, 0.0};
      for (const int order : orders) {
        std::int64_t count = 0;
        sum += coherent_sum(paths, order, wave_number, reference_length_m, count);
      }
      return std::norm(sum);
    }

    struct TracedRcs {
      bool ok = false;
      double order_two_m2 = 0.0;
      double order_three_m2 = 0.0;
      double total_m2 = 0.0;  // orders 2 and 3, coherently
    };

    TracedRcs traced_rcs(CheckLog& log,
                         const std::string& label,
                         const Scene& scene,
                         const Vec3& radar_m,
                         double reference_length_m,
                         int max_bounces,
                         const cs::SbrDiscoveryControls* discovery = nullptr) {
      TracedRcs result;
      cs::Tracer tracer;
      std::vector<cs::SbrPath> paths;
      if (!build_tracer(log, label, scene, tracer) || !trace_paths(log,
                                                                   label,
                                                                   scene,
                                                                   tracer,
                                                                   radar_m,
                                                                   kFrequencyHz,
                                                                   cs::Polarization::hh,
                                                                   max_bounces,
                                                                   paths,
                                                                   discovery)) {
        return result;
      }
      const double wave_number = support::wave_number(kFrequencyHz);
      result.ok = true;
      result.order_two_m2 = order_rcs_m2(paths, {2}, wave_number, reference_length_m);
      result.order_three_m2 = order_rcs_m2(paths, {3}, wave_number, reference_length_m);
      result.total_m2 = order_rcs_m2(paths, {2, 3}, wave_number, reference_length_m);
      log.note(label + ": " + std::to_string(paths.size()) + " paths; order 2 " +
               number(support::to_db(result.order_two_m2)) + " dBsm, order 3 " +
               number(support::to_db(result.order_three_m2)) + " dBsm");
      return result;
    }

    void check_same_rcs(CheckLog& log,
                        const std::string& label,
                        double measured_m2,
                        double reference_m2) {
      if (!(reference_m2 > 0.0)) {
        log.is_true(label + " reference sigma is positive", false);
        return;
      }
      log.near_abs(label + " in dB",
                   support::to_db(measured_m2 / reference_m2),
                   0.0,
                   kInvarianceToleranceDb);
    }

  }  // namespace

  // ---- Checks: robustness ----

  // The same faces at subdivisions 2 and 12 and as a jittered non-uniform triangulation:
  // in GO/PO the lit aperture is the union of the per-pair exit regions and its phase is
  // uniform, so sigma does not depend on the tessellation.
  int tessellation_invariance() {
    CheckLog log("complex_scene.sbr.tessellation_invariance");
    struct Variant {
      std::string name;
      Scene scene;
    };
    for (const bool dihedral : {true, false}) {
      const std::string shape = dihedral ? "dihedral" : "trihedral";
      std::vector<Variant> variants;
      for (const int subdivisions : {2, 12}) {
        variants.push_back(
            {shape + " s=" + std::to_string(subdivisions),
             pec_scene(dihedral ? cs::make_dihedral(kFoldLengthM, kPlateWidthM, subdivisions)
                                : cs::make_trihedral(kTrihedralEdgeM, subdivisions))});
      }
      variants.push_back({shape + " jittered", jittered_scene(log, dihedral)});

      struct View {
        std::string name;
        double alpha_deg;       // dihedral
        Vec3 direction;         // trihedral
        double closed_form_m2;  // 0: no closed form, compare between tessellations only
      };
      std::vector<View> views;
      if (dihedral) {
        views = {{"alpha 0 deg", 0.0, {}, dihedral_rcs_m2(0.0, kFrequencyHz)},
                 {"alpha 10 deg", 10.0, {}, dihedral_rcs_m2(10.0, kFrequencyHz)}};
      } else {
        views = {{"boresight", 0.0, {1.0, 1.0, 1.0}, trihedral_rcs_m2(kFrequencyHz)},
                 {"(1, 1.3, 0.8)", 0.0, {1.0, 1.3, 0.8}, 0.0}};
      }
      for (const View& view : views) {
        std::vector<TracedRcs> results;
        for (const Variant& variant : variants) {
          const Vec3 radar_m =
              dihedral
                  ? dihedral_radar(fold_midpoint(variant.scene.mesh), view.alpha_deg, kFarRangeM)
                  : support::scale(support::unit(view.direction), kFarRangeM);
          results.push_back(traced_rcs(log,
                                       variant.name + " " + view.name,
                                       variant.scene,
                                       radar_m,
                                       2.0 * kFarRangeM,
                                       dihedral ? 2 : 3));
        }
        const int order = dihedral ? 2 : 3;
        for (std::size_t index = 0; index < variants.size(); ++index) {
          if (!results[index].ok) {
            continue;
          }
          const double measured_m2 =
              dihedral ? results[index].order_two_m2 : results[index].order_three_m2;
          const std::string label = variants[index].name + " " + view.name;
          if (view.closed_form_m2 > 0.0) {
            log.near_abs(label + " order-" + std::to_string(order) + " sigma / closed form in dB",
                         support::to_db(measured_m2 / view.closed_form_m2),
                         0.0,
                         kRcsToleranceDb);
          }
          if (index == 0 || !results[0].ok) {
            continue;
          }
          const double reference_m2 =
              dihedral ? results[0].order_two_m2 : results[0].order_three_m2;
          check_same_rcs(log,
                         label + " order-" + std::to_string(order) + " sigma / " + variants[0].name,
                         measured_m2,
                         reference_m2);
          if (!dihedral) {
            check_same_rcs(log,
                           label + " order 2+3 sigma / " + variants[0].name,
                           results[index].total_m2,
                           results[0].total_m2);
          }
        }
      }
    }

    // A small corner well away from boresight. The geometric aperture of the
    // six valid reflection orders gives 31.7394 dB relative to lambda squared.
    const double wavelength_m = support::wavelength_m(kFrequencyHz);
    const double theta = degrees_to_rad(66.0);
    const double phi = degrees_to_rad(75.0);
    constexpr double range_m = 3000.0;
    const Vec3 radar_m = support::scale(
        {std::sin(theta) * std::cos(phi), std::sin(theta) * std::sin(phi), std::cos(theta)},
        range_m);
    cs::SbrDiscoveryControls discovery;
    discovery.max_bounces = 3;
    discovery.facet_seed_rays = 4;
    discovery.refinement_levels = 3;
    for (const int subdivisions : {8, 24}) {
      const std::string label =
          "off-boresight five-wavelength trihedral s=" + std::to_string(subdivisions);
      const TracedRcs rcs =
          traced_rcs(log,
                     label,
                     pec_scene(cs::make_trihedral(5 * wavelength_m, subdivisions)),
                     radar_m,
                     2 * range_m,
                     3,
                     &discovery);
      if (rcs.ok)
        log.near_abs(label + " geometric order-three aperture in dB",
                     support::to_db(rcs.order_three_m2 / (wavelength_m * wavelength_m)),
                     31.7394,
                     0.20);
    }
    return log.finish();
  }

  // Rotating the trihedral and the radar together leaves sigma unchanged. At boresight
  // every triple path returns +E (-M3 M2 M1 = I), so the result does not depend on the
  // H/V axes either, which do not rotate with a tilted axis. A rotation about z keeps the
  // axes, so rotating only the mesh equals rotating only the radar the other way.
  int rotation_invariance() {
    CheckLog log("complex_scene.sbr.rotation_invariance");
    const Scene base = pec_scene(cs::make_trihedral(kTrihedralEdgeM, kSubdivisions));
    const Vec3 boresight_m = support::scale(support::unit({1.0, 1.0, 1.0}), kFarRangeM);
    const double reference_length_m = 2.0 * kFarRangeM;
    const TracedRcs unrotated =
        traced_rcs(log, "unrotated boresight", base, boresight_m, reference_length_m, 3);

    struct Rotation {
      std::string name;
      Vec3 axis;
      double angle_deg;
    };
    for (const Rotation& rotation :
         {Rotation{"about z by 37 deg", {0.0, 0.0, 1.0}, 37.0},
          Rotation{"about (1, -2, 0.5) by 50 deg", {1.0, -2.0, 0.5}, 50.0}}) {
      const std::array<Vec3, 3> rows =
          rotation_rows(rotation.axis, degrees_to_rad(rotation.angle_deg));
      const Vec3 radar_m = rotate(rows, boresight_m);
      log.at_most(rotation.name + " |z . s| below 0.99 (H/V axes defined)",
                  std::abs(radar_m[2]) / kFarRangeM,
                  0.99);
      const TracedRcs rotated = traced_rcs(log,
                                           "mesh and radar " + rotation.name,
                                           rotated_scene(base, rows),
                                           radar_m,
                                           reference_length_m,
                                           3);
      if (!rotated.ok || !unrotated.ok) {
        continue;
      }
      log.near_abs(rotation.name + " order-3 sigma / (12 pi a^4 / lambda^2) in dB",
                   support::to_db(rotated.order_three_m2 / trihedral_rcs_m2(kFrequencyHz)),
                   0.0,
                   kRcsToleranceDb);
      check_same_rcs(log,
                     rotation.name + " order-3 sigma / unrotated",
                     rotated.order_three_m2,
                     unrotated.order_three_m2);
    }

    // Mesh-only against radar-only, about z, off boresight (no closed form needed).
    const std::array<Vec3, 3> rows = rotation_rows({0.0, 0.0, 1.0}, degrees_to_rad(37.0));
    const Vec3 oblique_m = support::scale(support::unit({1.0, 1.3, 0.8}), kFarRangeM);
    const TracedRcs mesh_only = traced_rcs(log,
                                           "mesh rotated about z, radar (1, 1.3, 0.8)",
                                           rotated_scene(base, rows),
                                           oblique_m,
                                           reference_length_m,
                                           3);
    const TracedRcs radar_only = traced_rcs(log,
                                            "mesh fixed, radar rotated by -37 deg about z",
                                            base,
                                            rotate(transpose(rows), oblique_m),
                                            reference_length_m,
                                            3);
    if (mesh_only.ok && radar_only.ok) {
      check_same_rcs(log,
                     "mesh-only / radar-only order-3 sigma",
                     mesh_only.order_three_m2,
                     radar_only.order_three_m2);
      check_same_rcs(log,
                     "mesh-only / radar-only order 2+3 sigma",
                     mesh_only.total_m2,
                     radar_only.total_m2);
    }
    return log.finish();
  }

  namespace {

    // A PEC plate normal to s = (0, 1, 1)/sqrt 2, 0.5 m in front of the fold, over the
    // upper half of the fold (x >= midpoint) and one side of the bisector plane
    // (t = position . (0, -1, 1)/sqrt 2 >= 0 over plate B, or <= 0 over plate A). Its
    // normal faces the radar.
    std::vector<Triangle> occluder(const cs::TriangleMesh& dihedral, bool over_plate_b) {
      double minimum_x = std::numeric_limits<double>::infinity();
      double maximum_x = -minimum_x;
      for (const Vec3& vertex : dihedral.vertices_m) {
        minimum_x = std::min(minimum_x, vertex[0]);
        maximum_x = std::max(maximum_x, vertex[0]);
      }
      const Vec3 toward_radar = support::unit({0.0, 1.0, 1.0});
      const Vec3 across = support::unit({0.0, -1.0, 1.0});
      const double extent_t = kPlateWidthM / std::sqrt(2.0) + 0.05;
      const Vec3 corner = support::add({0.5 * (minimum_x + maximum_x), 0.0, 0.0},
                                       support::scale(toward_radar, 0.5));
      const Vec3 edge_t = support::scale(across, over_plate_b ? extent_t : -extent_t);
      const Vec3 edge_x{0.5 * (maximum_x - minimum_x) + 0.05, 0.0, 0.0};
      // across x x_hat = toward_radar, so (edge_t, edge_x) winds toward the radar for
      // t >= 0; for t <= 0 swap the edges.
      std::vector<Triangle> triangles;
      append_face(triangles,
                  corner,
                  over_plate_b ? edge_t : edge_x,
                  over_plate_b ? edge_x : edge_t,
                  uniform_breaks(1),
                  uniform_breaks(1),
                  nullptr);
      return triangles;
    }

  }  // namespace

  // Each order-2 path keeps its x along the fold (the radar is normal to it) and has
  // its entry and exit legs at +t and -t. An occluder over x >= midpoint and t >= 0
  // blocks the return leg of every A-first path (exit on B) and the incident leg of
  // every B-first path in that half: each sequence group keeps half its aperture, so
  // sigma_group = sigma_0 / 16 and the total sigma_0 / 4. The x = midpoint shadow edge
  // is a grid line of make_dihedral(a, b, 4) and t = 0 is the fold, so no triangle (and
  // no phase cell inside one) straddles the boundary and a centroid rule is exact.
  int partial_occlusion() {
    CheckLog log("complex_scene.sbr.partial_occlusion");
    constexpr int kOccludedSubdivisions = 4;
    const double full_m2 = dihedral_rcs_m2(0.0, kFrequencyHz);
    const double wave_number = support::wave_number(kFrequencyHz);
    for (const bool over_plate_b : {true, false}) {
      Scene scene = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kOccludedSubdivisions));
      const std::size_t dihedral_triangles = scene.mesh.triangles.size();
      const Vec3 fold_m = fold_midpoint(scene.mesh);
      const std::vector<Triangle> blocker = occluder(scene.mesh, over_plate_b);
      std::vector<Triangle> all = support::mesh_triangles(scene.mesh);
      all.insert(all.end(), blocker.begin(), blocker.end());
      scene.mesh = mesh_from_triangles(all, std::vector<std::uint32_t>(all.size(), 0), {"pec"});

      const std::string label = over_plate_b ? "occluder over plate B" : "occluder over plate A";
      cs::Tracer tracer;
      std::vector<cs::SbrPath> paths;
      if (!build_tracer(log, label, scene, tracer) ||
          !trace_paths(log,
                       label,
                       scene,
                       tracer,
                       dihedral_radar(fold_m, 0.0, kFarRangeM),
                       kFrequencyHz,
                       cs::Polarization::hh,
                       2,
                       paths)) {
        continue;
      }
      auto on_dihedral = [&](const cs::SbrPath& path) {
        return path.triangles[0] < static_cast<std::int64_t>(dihedral_triangles) &&
               path.triangles[1] < static_cast<std::int64_t>(dihedral_triangles);
      };
      auto first_on_plate_a = [&](const cs::SbrPath& path) {
        return support::winding_normal(
                   support::mesh_triangle(scene.mesh,
                                          static_cast<std::size_t>(path.triangles[0])))[2] > 0.5;
      };
      std::int64_t total_count = 0;
      std::int64_t a_count = 0;
      std::int64_t b_count = 0;
      const Complex total =
          coherent_sum_if(paths, 2, wave_number, 2.0 * kFarRangeM, on_dihedral, total_count);
      const Complex a_first = coherent_sum_if(
          paths,
          2,
          wave_number,
          2.0 * kFarRangeM,
          [&](const cs::SbrPath& path) { return on_dihedral(path) && first_on_plate_a(path); },
          a_count);
      const Complex b_first = coherent_sum_if(
          paths,
          2,
          wave_number,
          2.0 * kFarRangeM,
          [&](const cs::SbrPath& path) { return on_dihedral(path) && !first_on_plate_a(path); },
          b_count);
      log.note(label + ": " + std::to_string(paths.size()) + " paths, " +
               std::to_string(total_count) + " order-2 on the dihedral (" +
               std::to_string(a_count) + " A-first, " + std::to_string(b_count) + " B-first), " +
               std::to_string(paths.size() - static_cast<std::size_t>(total_count)) +
               " others (not summed)");
      log.near_abs(label + " order-2 sigma / (sigma_0 / 4) in dB",
                   support::to_db(std::norm(total) / (full_m2 / 4.0)),
                   0.0,
                   kOcclusionToleranceDb);
      log.near_abs(
          label +
              (over_plate_b ? " A-first (return leg blocked)" : " A-first (incident leg blocked)") +
              " sigma / (sigma_0 / 16) in dB",
          support::to_db(std::norm(a_first) / (full_m2 / 16.0)),
          0.0,
          kOcclusionToleranceDb);
      log.near_abs(
          label +
              (over_plate_b ? " B-first (incident leg blocked)" : " B-first (return leg blocked)") +
              " sigma / (sigma_0 / 16) in dB",
          support::to_db(std::norm(b_first) / (full_m2 / 16.0)),
          0.0,
          kOcclusionToleranceDb);
    }
    return log.finish();
  }

  namespace {

    // A 60 deg PEC wedge: plate A in z = 0 (y in [0, b]) and plate B through the fold at
    // 60 deg, normal (0, sin 60, -cos 60). Seen along its bisector (30 deg) every ray
    // returns after A, B, A or B, A, B, entering and leaving at the same point, with
    // L = 2 R. Each plate is lit at 60 deg incidence, so A_eff = 2 a b cos 60 = a b and
    // sigma = 4 pi (ab)^2 / lambda^2. Three PEC reflections give -M_A M_B M_A E = -E for
    // every transverse E, as a plate: S > 0 for HH and VV.
    Scene wedge_scene() {
      const Vec3 fold_start{-0.5 * kFoldLengthM, 0.0, 0.0};
      const double angle_rad = degrees_to_rad(60.0);
      const Vec3 along_b{0.0,
                         kPlateWidthM * std::cos(angle_rad),
                         kPlateWidthM * std::sin(angle_rad)};
      std::vector<Triangle> triangles;
      append_face(triangles,
                  fold_start,
                  {kFoldLengthM, 0.0, 0.0},
                  {0.0, kPlateWidthM, 0.0},
                  uniform_breaks(kSubdivisions),
                  uniform_breaks(kSubdivisions),
                  nullptr);
      // along_b x x_hat = (0, sin 60, -cos 60) b a, the normal into the wedge.
      append_face(triangles,
                  fold_start,
                  along_b,
                  {kFoldLengthM, 0.0, 0.0},
                  uniform_breaks(kSubdivisions),
                  uniform_breaks(kSubdivisions),
                  nullptr);
      return pec_scene(
          mesh_from_triangles(triangles, std::vector<std::uint32_t>(triangles.size(), 0), {"pec"}));
    }

    Vec3 wedge_radar(double offset_deg, double range_m) {
      const double angle_rad = degrees_to_rad(30.0 + offset_deg);
      return {0.0, range_m * std::cos(angle_rad), range_m * std::sin(angle_rad)};
    }

  }  // namespace

  int wedge_triple_paths() {
    CheckLog log("complex_scene.sbr.wedge_triple_paths");
    const Scene scene = wedge_scene();
    cs::Tracer tracer;
    if (!build_tracer(log, "60 deg wedge", scene, tracer)) {
      return log.finish();
    }
    // Plate of a triangle: A has normal +z.
    auto on_plate_a = [&](std::int64_t triangle) {
      return support::winding_normal(
                 support::mesh_triangle(scene.mesh, static_cast<std::size_t>(triangle)))[2] > 0.5;
    };
    auto alternating = [&](const cs::SbrPath& path) {
      return path.bounce_order == 3 &&
             on_plate_a(path.triangles[0]) == on_plate_a(path.triangles[2]) &&
             on_plate_a(path.triangles[0]) != on_plate_a(path.triangles[1]);
    };

    // Path geometry, near enough that 1e-9 relative is 6e-8 m.
    for (const double offset_deg : {0.0, 4.0}) {
      const std::string label = "wedge 30 m, bisector + " + number(offset_deg) + " deg";
      std::vector<cs::SbrPath> paths;
      if (!trace_paths(log,
                       label,
                       scene,
                       tracer,
                       wedge_radar(offset_deg, kNearRangeM),
                       kFrequencyHz,
                       cs::Polarization::hh,
                       3,
                       paths)) {
        continue;
      }
      GeometryErrors errors;
      std::int64_t triple = 0;
      for (const cs::SbrPath& path : paths) {
        measure_path(scene.mesh, wedge_radar(offset_deg, kNearRangeM), 3, path, errors);
        triple += alternating(path) ? 1 : 0;
      }
      log.at_least(label + " order-3 (A, B, A) or (B, A, B) paths",
                   static_cast<double>(triple),
                   1.0);
      report_geometry(log, label, errors);
    }

    // sigma and sign at 10 km on the bisector.
    const double expected_m2 = 4.0 * support::kPi * std::pow(kFoldLengthM * kPlateWidthM, 2) /
                               std::pow(support::wavelength_m(kFrequencyHz), 2);
    const double wave_number = support::wave_number(kFrequencyHz);
    for (const cs::Polarization polarization : kPolarizations) {
      const std::string label = std::string("wedge 10 km ") + polarization_name(polarization);
      std::vector<cs::SbrPath> paths;
      if (!trace_paths(log,
                       label,
                       scene,
                       tracer,
                       wedge_radar(0.0, kFarRangeM),
                       kFrequencyHz,
                       polarization,
                       3,
                       paths)) {
        continue;
      }
      std::int64_t count = 0;
      const Complex sum =
          coherent_sum_if(paths, 3, wave_number, 2.0 * kFarRangeM, alternating, count);
      log.note(label + ": " + std::to_string(count) + " alternating order-3 paths of " +
               std::to_string(paths.size()));
      log.near_abs(label + " order-3 sigma / (4 pi (ab)^2 / lambda^2) in dB",
                   support::to_db(std::norm(sum) / expected_m2),
                   0.0,
                   kRcsToleranceDb);
      log.near_abs(label + " arg S (rad), expected 0 (same sign as a plate)",
                   support::wrap_phase_rad(std::arg(sum)),
                   0.0,
                   kSignToleranceRad);
    }
    return log.finish();
  }

  // SbrGeometry::up_direction sets the H/V axes. With up along the fold (+x) instead of +z,
  // h = up x s is normal to the fold, so the dihedral signs swap: S_HH > 0 (E normal to
  // the fold, as a plate) and S_VV < 0 (E along the fold).
  int up_direction_sign() {
    CheckLog log("complex_scene.sbr.up_direction_sign");
    const Scene scene = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "dihedral", scene, tracer)) {
      return log.finish();
    }
    const double wave_number = support::wave_number(kFrequencyHz);
    const double expected_m2 = dihedral_rcs_m2(0.0, kFrequencyHz);
    for (const cs::Polarization polarization : kPolarizations) {
      const std::string label = std::string("up +x ") + polarization_name(polarization);
      const Vec3 radar_m = dihedral_radar(fold_midpoint(scene.mesh), 0.0, kFarRangeM);
      const cs::SbrGeometry geometry{radar_m, radar_m, kFrequencyHz, {1.0, 0.0, 0.0}};
      std::vector<cs::SbrPath> paths;
      if (!log.status_ok(label + " sbr_paths",
                         cs::sbr_paths(scene.mesh,
                                       scene.materials,
                                       false,
                                       geometry,
                                       unit_test_discovery(2),
                                       evaluation_controls(polarization),
                                       tracer,
                                       paths))) {
        continue;
      }
      std::int64_t non_finite = 0;
      for (const cs::SbrPath& path : paths) {
        non_finite += std::isfinite(std::abs(path.amplitude)) ? 0 : 1;
      }
      log.equal(label + " paths with a non-finite amplitude", non_finite, 0);
      std::int64_t count = 0;
      const Complex sum = coherent_sum(paths, 2, wave_number, 2.0 * kFarRangeM, count);
      log.near_abs(label + " order-2 sigma / (8 pi (ab)^2 / lambda^2) in dB",
                   support::to_db(std::norm(sum) / expected_m2),
                   0.0,
                   kRcsToleranceDb);
      const double expected_rad = polarization == cs::Polarization::hh ? 0.0 : support::kPi;
      log.near_abs(label + " arg S - expected (0 for HH, pi for VV) (rad)",
                   support::wrap_phase_rad(std::arg(sum) - expected_rad),
                   0.0,
                   kSignToleranceRad);
    }
    return log.finish();
  }

  // A rotating mesh gives every row its own vertical. One evaluation of two rows
  // with verticals +z and +x must equal the two single-row evaluations exactly: each row
  // builds its H/V axes from its own up_direction.
  int row_up_directions() {
    CheckLog log("complex_scene.sbr.row_up_directions");
    const Scene scene = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "dihedral", scene, tracer)) {
      return log.finish();
    }
    const Vec3 radar_m = dihedral_radar(fold_midpoint(scene.mesh), 0.0, kFarRangeM);
    const cs::SbrGeometry up_z{radar_m, radar_m, kFrequencyHz, {0.0, 0.0, 1.0}};
    const cs::SbrGeometry up_x{radar_m, radar_m, kFrequencyHz, {1.0, 0.0, 0.0}};
    for (const cs::Polarization polarization : kPolarizations) {
      const std::string label = polarization_name(polarization);
      cs::SbrSolver solver;
      cs::SbrDiscoveryReport report;
      std::vector<std::vector<cs::SbrPath>> together;
      if (!log.status_ok(label + " start",
                         solver.start(scene.mesh, scene.materials, false, tracer)) ||
          !log.status_ok(label + " discover",
                         solver.discover({up_z}, unit_test_discovery(2), report)) ||
          !log.status_ok(label + " two rows",
                         solver.paths({up_z, up_x}, evaluation_controls(polarization), together))) {
        continue;
      }
      std::vector<std::vector<cs::SbrPath>> alone_z, alone_x;
      if (!log.status_ok(label + " row z",
                         solver.paths({up_z}, evaluation_controls(polarization), alone_z)) ||
          !log.status_ok(label + " row x",
                         solver.paths({up_x}, evaluation_controls(polarization), alone_x))) {
        continue;
      }
      const auto same = [](const std::vector<cs::SbrPath>& a, const std::vector<cs::SbrPath>& b) {
        if (a.size() != b.size()) return false;
        for (std::size_t i = 0; i < a.size(); ++i)
          if (a[i].amplitude != b[i].amplitude) return false;
        return true;
      };
      log.equal(label + " row 0 (up +z) equals its single-row evaluation",
                same(together[0], alone_z[0]) ? 1 : 0,
                1);
      log.equal(label + " row 1 (up +x) equals its single-row evaluation",
                same(together[1], alone_x[0]) ? 1 : 0,
                1);
      log.equal(label + " the two verticals give different paths",
                same(alone_z[0], alone_x[0]) ? 0 : 1,
                1);
    }
    return log.finish();
  }

}  // namespace sbr_checks

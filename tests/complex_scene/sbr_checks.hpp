// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared tolerances, scenes, tracing helpers, closed forms, image-source path
 * geometry and the vector-Fresnel transport of the N-bounce SBR checks
 * (curf_complex_scene_sbr_test), and the declarations of every check that sbr_test.cpp
 * dispatches.
 */

#pragma once

#include <cctype>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>

#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "mesh/procedural.hpp"
#include "po/triangle_po.hpp"
#include "sbr/sbr.hpp"
#include "test_support.hpp"
#include "trace/tracer.hpp"

namespace sbr_checks {

  namespace cs = curf::complex_scene;
  namespace support = complex_scene_test;
  using complex_scene_test::CheckLog;
  using complex_scene_test::Triangle;
  using complex_scene_test::Vec3;
  using Complex = std::complex<double>;
  using ComplexVec3 = std::array<Complex, 3>;

  // Tolerances of the closed-form, path-geometry and Fresnel checks.
  inline constexpr double kRcsToleranceDb = 0.5;
  inline constexpr double kPathLengthRelativeTolerance = 1e-9;

  // Tolerances of the polarization, sign and corner checks.
  inline constexpr double kPolarizationRatioToleranceDb = 0.05;
  inline constexpr double kPolarizationRatioToleranceRad = 0.01;
  inline constexpr double kSignToleranceRad = 0.05;

  // Closed-form cases at 10 GHz (lambda = 29.98 mm): fold a = 12 lambda, plate width
  // b = 10 lambda, trihedral edge 10 lambda, so PO edge terms stay small (ka >= 63).
  inline constexpr double kFrequencyHz = 10e9;
  inline constexpr double kFoldLengthM = 0.36;
  inline constexpr double kPlateWidthM = 0.30;
  inline constexpr double kTrihedralEdgeM = 0.30;
  inline constexpr int kSubdivisions = 2;
  // Far field (2 D^2 / lambda < 20 m) with a residual path spread |x_t|^2 / R below
  // 2.2e-5 m, i.e. 4.6e-3 rad at 10 GHz.
  inline constexpr double kFarRangeM = 1e4;
  // Near enough that 1e-9 relative is 6e-8 m, a strict test of the path geometry.
  inline constexpr double kNearRangeM = 30.0;

  // A dielectric corner: three dielectric planes x = 0, y = 0, z = 0 and a 2 cm exit
  // triangle. The entry faces have 1.2 m legs and the exit triangle sits at (0.2, 0.1, 0), so
  // a lambda/10 launch grid stays small.
  inline constexpr double kCornerFrequencyHz = 9.6e9;
  inline constexpr double kCornerRangeM = 1e4;
  inline const std::array<Complex, 3> kCornerPermittivity{Complex{100.0, -10.0},
                                                          Complex{400.0, -20.0},
                                                          Complex{900.0, -30.0}};

  inline constexpr std::array<cs::Polarization, 2> kPolarizations{cs::Polarization::hh,
                                                                  cs::Polarization::vv};

  inline const char* polarization_name(cs::Polarization polarization) {
    return polarization == cs::Polarization::hh ? "hh" : "vv";
  }

  inline double degrees_to_rad(double angle_deg) { return angle_deg * support::kPi / 180.0; }

  inline std::string number(double value) {
    std::ostringstream text;
    text << std::setprecision(6) << value;
    return text.str();
  }

  inline cs::Material pec_material() {
    cs::Material material;
    material.name = "pec";
    material.perfect_conductor = true;
    return material;
  }

  inline cs::Material dielectric_material(const std::string& name, Complex permittivity) {
    cs::Material material;
    material.name = name;
    material.relative_permittivity = permittivity;
    return material;
  }

  // A mesh from explicit counter-clockwise triangles, one material id each.
  inline cs::TriangleMesh mesh_from_triangles(const std::vector<Triangle>& triangles,
                                              const std::vector<std::uint32_t>& material_ids,
                                              const std::vector<std::string>& material_names) {
    cs::TriangleMesh mesh;
    for (std::size_t index = 0; index < triangles.size(); ++index) {
      const std::uint32_t first = static_cast<std::uint32_t>(mesh.vertices_m.size());
      for (const Vec3& vertex : triangles[index]) {
        mesh.vertices_m.push_back(vertex);
      }
      mesh.triangles.push_back({first, first + 1, first + 2});
      mesh.material_ids.push_back(material_ids[index]);
    }
    mesh.material_names = material_names;
    return mesh;
  }

  // ---- Scenes ----

  struct Scene {
    cs::TriangleMesh mesh;
    std::vector<cs::Material> materials;
  };

  inline Scene pec_scene(cs::TriangleMesh mesh) { return {std::move(mesh), {pec_material()}}; }

  // The dihedral's fold runs along x; its extent may start at the origin or be centered
  // on it, so the fold midpoint is read from the vertices.
  inline Vec3 fold_midpoint(const cs::TriangleMesh& mesh) {
    double minimum = std::numeric_limits<double>::infinity();
    double maximum = -minimum;
    for (const Vec3& vertex : mesh.vertices_m) {
      minimum = std::min(minimum, vertex[0]);
      maximum = std::max(maximum, vertex[0]);
    }
    return {0.5 * (minimum + maximum), 0.0, 0.0};
  }

  // Radar in the plane normal to the fold, at angle theta from +z (the plate on z = 0
  // has normal +z); the bisector (0, 1, 1)/sqrt 2 is theta = 45 deg. Rotating the radar
  // by +alpha is the dihedral rotated by -alpha about its fold.
  inline Vec3 dihedral_radar(const Vec3& fold_m, double alpha_deg, double range_m) {
    const double theta_rad = degrees_to_rad(45.0 + alpha_deg);
    return support::add(fold_m,
                        {0.0, range_m * std::sin(theta_rad), range_m * std::cos(theta_rad)});
  }

  // Faces 0, 1, 2 on x = 0, y = 0, z = 0, each wound so its normal points into the
  // first octant (the field kernel orients normals toward the incident ray, so the winding does
  // not change the physics).
  inline Scene corner_scene() {
    const std::vector<Triangle> triangles{
        Triangle{Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 1.2, 0.0}, Vec3{0.0, 0.0, 1.2}},
        Triangle{Vec3{0.0, 0.0, 0.0}, Vec3{0.0, 0.0, 1.2}, Vec3{1.2, 0.0, 0.0}},
        Triangle{Vec3{0.19, 0.09, 0.0}, Vec3{0.21, 0.09, 0.0}, Vec3{0.19, 0.11, 0.0}}};
    return {mesh_from_triangles(triangles, {0, 1, 2}, {"eps100", "eps400", "eps900"}),
            {dielectric_material("eps100", kCornerPermittivity[0]),
             dielectric_material("eps400", kCornerPermittivity[1]),
             dielectric_material("eps900", kCornerPermittivity[2])}};
  }

  inline Vec3 corner_radar() {
    return support::scale(support::unit({1.0, 2.0, 3.0}), kCornerRangeM);
  }

  // ---- Running the solver ----

  // The discovery at the single test geometry: the launch grid (2^24 nodes, two
  // refinement levels), plus the facet seeds and receiver launches.
  inline cs::SbrDiscoveryControls unit_test_discovery(int max_bounces) {
    cs::SbrDiscoveryControls discovery;
    discovery.max_bounces = max_bounces;
    discovery.launch_nodes = std::size_t{1} << 24;
    discovery.refinement_levels = 2;
    discovery.facet_seed_rays = 1;
    discovery.from_receiver = true;
    return discovery;
  }

  inline cs::SbrEvaluationControls evaluation_controls(cs::Polarization polarization) {
    cs::SbrEvaluationControls evaluation;
    evaluation.polarization = polarization;
    return evaluation;
  }

  inline bool trace_paths(CheckLog& log,
                          const std::string& label,
                          const Scene& scene,
                          cs::Tracer& tracer,
                          const Vec3& radar_m,
                          double frequency_hz,
                          cs::Polarization polarization,
                          int max_bounces,
                          std::vector<cs::SbrPath>& paths,
                          const cs::SbrDiscoveryControls* discovery = nullptr) {
    const cs::SbrGeometry geometry{radar_m, radar_m, frequency_hz};
    paths.clear();
    const bool ok =
        log.status_ok(label + " sbr_paths",
                      cs::sbr_paths(scene.mesh,
                                    scene.materials,
                                    false,
                                    geometry,
                                    discovery ? *discovery : unit_test_discovery(max_bounces),
                                    evaluation_controls(polarization),
                                    tracer,
                                    paths));

    // Every returned path must carry a finite amplitude, length and equivalent point.
    std::int64_t non_finite = 0;
    for (const cs::SbrPath& path : paths) {
      const bool finite = std::isfinite(path.amplitude.real()) &&
                          std::isfinite(path.amplitude.imag()) &&
                          std::isfinite(path.path_length_m) &&
                          std::isfinite(support::length(path.equivalent_point_m));
      non_finite += finite ? 0 : 1;
    }
    log.equal(label + " paths with a non-finite amplitude, length or equivalent point",
              non_finite,
              0);
    return ok && non_finite == 0;
  }

  inline bool build_tracer(CheckLog& log,
                           const std::string& label,
                           const Scene& scene,
                           cs::Tracer& tracer) {
    return log.status_ok(label + " tracer build", tracer.build(scene.mesh));
  }

  // Coherent return of the paths of one order relative to reference_length_m:
  // sum S exp(-j k (L - L_ref)). With L_ref the exact retro path length, the closed
  // forms below are real.
  inline Complex coherent_sum(const std::vector<cs::SbrPath>& paths,
                              int bounce_order,
                              double wave_number,
                              double reference_length_m,
                              std::int64_t& count) {
    Complex sum{0.0, 0.0};
    count = 0;
    for (const cs::SbrPath& path : paths) {
      if (path.bounce_order != bounce_order) {
        continue;
      }
      ++count;
      sum += path.amplitude *
             std::exp(Complex{0.0, -wave_number * (path.path_length_m - reference_length_m)});
    }
    return sum;
  }

  inline bool same_sequence(const cs::SbrPath& path, const std::vector<std::int64_t>& sequence) {
    if (path.bounce_order != static_cast<int>(sequence.size())) {
      return false;
    }
    for (std::size_t index = 0; index < sequence.size(); ++index) {
      if (path.triangles[index] != sequence[index]) {
        return false;
      }
    }
    return true;
  }

  // ---- Closed forms ----

  // Right dihedral, PEC, plates a x b, radar in the plane normal to the fold:
  // A_eff = 2 a b sin(45 deg - |alpha|), sigma = 4 pi A_eff^2 / lambda^2.
  inline double dihedral_rcs_m2(double alpha_deg, double frequency_hz) {
    const double lambda_m = support::wavelength_m(frequency_hz);
    const double aperture_m2 =
        2.0 * kFoldLengthM * kPlateWidthM * std::sin(degrees_to_rad(45.0 - std::abs(alpha_deg)));
    return 4.0 * support::kPi * aperture_m2 * aperture_m2 / (lambda_m * lambda_m);
  }

  // Square trihedral at boresight: A_eff = sqrt(3) a^2, sigma = 12 pi a^4 / lambda^2.
  inline double trihedral_rcs_m2(double frequency_hz) {
    const double lambda_m = support::wavelength_m(frequency_hz);
    const double edge2 = kTrihedralEdgeM * kTrihedralEdgeM;
    return 12.0 * support::kPi * edge2 * edge2 / (lambda_m * lambda_m);
  }

  // ---- Image-source geometry ----

  struct Plane {
    Vec3 point_m;
    Vec3 normal;
  };

  inline Plane triangle_plane(const cs::TriangleMesh& mesh, std::int64_t triangle) {
    const Triangle vertices = support::mesh_triangle(mesh, static_cast<std::size_t>(triangle));
    return {vertices[0], support::winding_normal(vertices)};
  }

  inline Vec3 mirror(const Vec3& point, const Plane& plane) {
    const double signed_distance =
        support::dot(support::subtract(point, plane.point_m), plane.normal);
    return support::subtract(point, support::scale(plane.normal, 2.0 * signed_distance));
  }

  inline Vec3 line_plane_intersection(const Vec3& from, const Vec3& to, const Plane& plane) {
    const Vec3 direction = support::subtract(to, from);
    const double fraction = support::dot(support::subtract(plane.point_m, from), plane.normal) /
                            support::dot(direction, plane.normal);
    return support::add(from, support::scale(direction, fraction));
  }

  // Hit points of the path that is specular at every face but the last and exits at
  // exit_m: images of the radar through the leading planes, then back-substitution.
  inline std::vector<Vec3> image_source_hits(const Vec3& radar_m,
                                             const std::vector<Plane>& planes,
                                             const Vec3& exit_m) {
    const std::size_t order = planes.size();
    std::vector<Vec3> images;
    Vec3 image = radar_m;
    for (std::size_t bounce = 0; bounce + 1 < order; ++bounce) {
      image = mirror(image, planes[bounce]);
      images.push_back(image);
    }
    std::vector<Vec3> hits(order);
    hits[order - 1] = exit_m;
    for (std::size_t bounce = order - 1; bounce-- > 0;) {
      hits[bounce] = line_plane_intersection(images[bounce], hits[bounce + 1], planes[bounce]);
    }
    return hits;
  }

  inline double polyline_length_m(const Vec3& radar_m, const std::vector<Vec3>& hits) {
    double length_m = support::length(support::subtract(hits.front(), radar_m));
    for (std::size_t index = 0; index + 1 < hits.size(); ++index) {
      length_m += support::length(support::subtract(hits[index + 1], hits[index]));
    }
    return length_m + support::length(support::subtract(radar_m, hits.back()));
  }

  // Largest distance of a point outside a triangle's edges, measured in its plane
  // (0 when inside or on the boundary).
  inline double outside_distance_m(const Vec3& point, const Triangle& vertices) {
    const Vec3 normal = support::winding_normal(vertices);
    double outside_m = 0.0;
    for (int edge = 0; edge < 3; ++edge) {
      const Vec3& start = vertices[edge];
      const Vec3& end = vertices[(edge + 1) % 3];
      const Vec3 inward = support::unit(support::cross(normal, support::subtract(end, start)));
      outside_m = std::max(outside_m, -support::dot(support::subtract(point, start), inward));
    }
    return outside_m;
  }

  // ---- Vector Fresnel transport (host reference) ----

  inline Complex dot(const ComplexVec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  }

  inline ComplexVec3 scale(const Vec3& a, Complex factor) {
    return {factor * a[0], factor * a[1], factor * a[2]};
  }

  inline ComplexVec3 add(const ComplexVec3& a, const ComplexVec3& b) {
    return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
  }

  inline ComplexVec3 cross(const Vec3& a, const ComplexVec3& b) {
    return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]};
  }

  // Antenna axes with global +z up: h = z x d / |z x d|, v = d x h, d toward the radar.
  inline Vec3 antenna_axis(const Vec3& toward_radar, cs::Polarization polarization) {
    const Vec3 horizontal = support::unit(support::cross({0.0, 0.0, 1.0}, toward_radar));
    return polarization == cs::Polarization::hh ? horizontal
                                                : support::cross(toward_radar, horizontal);
  }

  // Reflected field: Gamma_h on the component normal to the incidence plane, Gamma_v on
  // the in-plane component carried into the outgoing basis. PEC is the |eps| -> infinity
  // limit, Gamma_h = -1 and Gamma_v = +1.
  inline ComplexVec3 reflect_field(const ComplexVec3& field,
                                   const Vec3& incident,
                                   const Vec3& outgoing,
                                   const Vec3& normal,
                                   const cs::Material& material) {
    const Vec3 perpendicular = support::unit(support::cross(incident, normal));
    const Vec3 incident_plane = support::cross(perpendicular, incident);
    const Vec3 outgoing_plane = support::cross(perpendicular, outgoing);
    const double cosine = std::clamp(-support::dot(incident, normal), 0.0, 1.0);
    Complex gamma_h{-1.0, 0.0};
    Complex gamma_v{1.0, 0.0};
    if (!material.perfect_conductor) {
      const Complex permittivity = material.relative_permittivity;
      const Complex root = std::sqrt(permittivity - (1.0 - cosine * cosine));
      gamma_h = (cosine - root) / (cosine + root);
      gamma_v = (permittivity * cosine - root) / (permittivity * cosine + root);
    }
    return add(scale(perpendicular, gamma_h * dot(field, perpendicular)),
               scale(outgoing_plane, gamma_v * dot(field, incident_plane)));
  }

  // (J_t . rx) of a path with unit transmit field: J = n x (k_in x E_in + k_out x E_out)
  // at the exit face, k_out the specular direction there, projected transverse to the
  // return direction and onto the receive axis. The far-field amplitude is
  // S = k / sqrt(4 pi) * A * (J_t . rx) for an exit area A of uniform phase (plate:
  // J_t . rx = 2 cos theta, S = sqrt(4 pi) A cos theta / lambda). A non-PEC exit face also
  // radiates M = -n x (E_in + E_out), adding k x (n x (E_in + E_out)) with k toward the
  // radar, unless electric_only is set.
  inline Complex transport_factor(const Vec3& radar_m,
                                  const std::vector<Vec3>& hits,
                                  const std::vector<Plane>& planes,
                                  const std::vector<cs::Material>& materials,
                                  cs::Polarization polarization,
                                  bool electric_only = false) {
    Vec3 incident = support::unit(support::subtract(hits[0], radar_m));
    const Vec3 transmit = antenna_axis(support::scale(incident, -1.0), polarization);
    ComplexVec3 field{Complex{transmit[0]}, Complex{transmit[1]}, Complex{transmit[2]}};
    ComplexVec3 current{};
    ComplexVec3 tangential_field{};
    const bool magnetic_current = !electric_only && !materials.back().perfect_conductor;
    for (std::size_t bounce = 0; bounce < hits.size(); ++bounce) {
      Vec3 normal = planes[bounce].normal;
      if (support::dot(normal, incident) > 0.0) {
        normal = support::scale(normal, -1.0);
      }
      const Vec3 outgoing =
          support::subtract(incident, support::scale(normal, 2.0 * support::dot(incident, normal)));
      const ComplexVec3 reflected =
          reflect_field(field, incident, outgoing, normal, materials[bounce]);
      if (bounce + 1 == hits.size()) {
        current = cross(normal, add(cross(incident, field), cross(outgoing, reflected)));
        if (magnetic_current) tangential_field = cross(normal, add(field, reflected));
      } else {
        incident = support::unit(support::subtract(hits[bounce + 1], hits[bounce]));
      }
      field = reflected;
    }
    const Vec3 back = support::unit(support::subtract(radar_m, hits.back()));
    const Complex along = dot(current, back);
    ComplexVec3 transverse = add(current, scale(back, -along));
    if (magnetic_current) transverse = add(transverse, cross(back, tangential_field));
    return dot(transverse, antenna_axis(back, polarization));
  }

  // ---- Checks: path geometry ----

  struct GeometryErrors {
    std::int64_t paths = 0;
    std::int64_t record_errors = 0;  // order, padding, back-tracking, exit point
    double length_vs_image = 0.0;    // |L - L_image(exit)| / L
    double length_vs_hits = 0.0;     // |L - polyline(hits)| / L
    double hits_vs_image = 0.0;      // max |x_k - x_k,image| / L
    double off_plane = 0.0;          // max |n . (x_k - v0)| / L
    double outside = 0.0;            // max distance outside the hit triangle / L
    double equivalent = 0.0;         // |e - (p + L/2 u)| / L
    double below_bound = 0.0;        // max (|p - I_N| - L) / L, Fermat: L >= |p - I_N|
  };

  inline void measure_path(const cs::TriangleMesh& mesh,
                           const Vec3& radar_m,
                           int max_bounces,
                           const cs::SbrPath& path,
                           GeometryErrors& errors) {
    ++errors.paths;
    const int order = path.bounce_order;
    if (order < 2 || order > max_bounces) {
      ++errors.record_errors;
      return;
    }
    std::vector<Plane> planes;
    std::vector<Vec3> hits;
    bool record_ok = true;
    for (int index = 0; index < cs::kMaxBounces; ++index) {
      const std::int64_t triangle = path.triangles[index];
      if (index >= order) {
        record_ok = record_ok && triangle == -1;
        continue;
      }
      if (triangle < 0 || triangle >= static_cast<std::int64_t>(mesh.triangles.size())) {
        ++errors.record_errors;
        return;
      }
      record_ok = record_ok && (index == 0 || triangle != path.triangles[index - 1]);
      planes.push_back(triangle_plane(mesh, triangle));
      hits.push_back(path.hit_points_m[index]);
    }
    const double length_m = path.path_length_m;
    record_ok = record_ok && support::length(support::subtract(path.exit_point_m, hits.back())) <=
                                 1e-12 * length_m;
    errors.record_errors += record_ok ? 0 : 1;

    // L(x_N) = |x_N - I_(N-1)| + |p - x_N|, I_k the radar mirrored through the first k
    // planes. As x_N lies on plane N, |x_N - I_(N-1)| = |x_N - I_N|, so L >= |p - I_N|.
    const std::vector<Vec3> image_hits = image_source_hits(radar_m, planes, path.exit_point_m);
    Vec3 entry_image = radar_m;
    for (std::size_t bounce = 0; bounce + 1 < planes.size(); ++bounce) {
      entry_image = mirror(entry_image, planes[bounce]);
    }
    const Vec3 full_image = mirror(entry_image, planes.back());
    const double image_length_m =
        support::length(support::subtract(path.exit_point_m, entry_image)) +
        support::length(support::subtract(radar_m, path.exit_point_m));
    const double lower_bound_m = support::length(support::subtract(radar_m, full_image));
    errors.length_vs_image =
        std::max(errors.length_vs_image, std::abs(length_m - image_length_m) / length_m);
    errors.length_vs_hits =
        std::max(errors.length_vs_hits,
                 std::abs(length_m - polyline_length_m(radar_m, hits)) / length_m);
    errors.below_bound = std::max(errors.below_bound, (lower_bound_m - length_m) / length_m);
    for (int index = 0; index < order; ++index) {
      const Triangle vertices =
          support::mesh_triangle(mesh, static_cast<std::size_t>(path.triangles[index]));
      errors.hits_vs_image =
          std::max(errors.hits_vs_image,
                   support::length(support::subtract(hits[index], image_hits[index])) / length_m);
      errors.off_plane =
          std::max(errors.off_plane,
                   std::abs(support::dot(support::subtract(hits[index], planes[index].point_m),
                                         planes[index].normal)) /
                       length_m);
      errors.outside =
          std::max(errors.outside, outside_distance_m(hits[index], vertices) / length_m);
    }
    const Vec3 exit_direction = support::unit(support::subtract(path.exit_point_m, radar_m));
    const Vec3 expected_equivalent =
        support::add(radar_m, support::scale(exit_direction, 0.5 * length_m));
    errors.equivalent =
        std::max(errors.equivalent,
                 support::length(support::subtract(path.equivalent_point_m, expected_equivalent)) /
                     length_m);
  }

  inline void report_geometry(CheckLog& log,
                              const std::string& label,
                              const GeometryErrors& errors) {
    log.equal(label + " malformed path records", errors.record_errors, 0);
    log.at_most(label + " max |L - (|x_N - I_N| + |p - x_N|)| / L",
                errors.length_vs_image,
                kPathLengthRelativeTolerance);
    log.at_most(label + " max |L - polyline length of the hits| / L",
                errors.length_vs_hits,
                kPathLengthRelativeTolerance);
    log.at_most(label + " max (|p - I_N| - L) / L (Fermat lower bound)",
                errors.below_bound,
                kPathLengthRelativeTolerance);
    log.at_most(label + " max |x_k - x_k(image source)| / L",
                errors.hits_vs_image,
                kPathLengthRelativeTolerance);
    log.at_most(label + " max distance of a hit from its face plane / L",
                errors.off_plane,
                kPathLengthRelativeTolerance);
    log.at_most(label + " max distance of a hit outside its triangle / L",
                errors.outside,
                kPathLengthRelativeTolerance);
    log.at_most(label + " max |e - (p + L/2 u)| / L",
                errors.equivalent,
                kPathLengthRelativeTolerance);
  }

  // ---- Checks ----

  int dihedral_bisector();
  int dihedral_rotation();
  int dihedral_hh_vv_sign();
  int trihedral_boresight();
  int trihedral_max_bounces();
  int diffuse_specular_scale();
  int corner_path_lengths();
  int corner_fresnel_phase();
  int dielectric_plate_exit_face();
  int oblique_face_matches_po();
  int dielectric_dihedral();
  int tessellation_invariance();
  int rotation_invariance();
  int partial_occlusion();
  int wedge_triple_paths();
  int up_direction_sign();
  int row_up_directions();

}  // namespace sbr_checks

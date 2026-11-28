// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR path geometry and dielectric faces against image sources and vector Fresnel.
 *
 * - corner_path_lengths: image-source path geometry of the corner.
 * - corner_fresnel_phase: the dielectric corner against a vector-Fresnel reference.
 * - dielectric_plate_exit_face, dielectric_dihedral: dielectric exit faces against the Fresnel
 *   coefficients.
 * - oblique_face_matches_po: a single oblique dielectric face against PO in the radar H/V basis.
 */

#include "sbr_checks.hpp"

namespace sbr_checks {

  namespace {

    constexpr double kFresnelPhaseToleranceRad = 1e-3;
    constexpr double kCornerMagnitudeToleranceDb = 0.5;

  }  // namespace

  int corner_path_lengths() {
    CheckLog log("complex_scene.sbr.corner_path_lengths");
    struct GeometryCase {
      std::string label;
      Scene scene;
      Vec3 radar_m;
      double frequency_hz;
      int max_bounces;
      int required_order;
    };
    const Scene trihedral = pec_scene(cs::make_trihedral(kTrihedralEdgeM, kSubdivisions));
    const Scene dihedral = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    std::vector<GeometryCase> cases;
    cases.push_back({"trihedral boresight 30 m",
                     trihedral,
                     support::scale(support::unit({1.0, 1.0, 1.0}), kNearRangeM),
                     kFrequencyHz,
                     3,
                     3});
    cases.push_back({"trihedral (1, 1.4, 0.7) 30 m",
                     trihedral,
                     support::scale(support::unit({1.0, 1.4, 0.7}), kNearRangeM),
                     kFrequencyHz,
                     3,
                     3});
    cases.push_back({"dihedral alpha 5 deg 30 m",
                     dihedral,
                     dihedral_radar(fold_midpoint(dihedral.mesh), 5.0, kNearRangeM),
                     kFrequencyHz,
                     2,
                     2});
    cases.push_back(
        {"dielectric corner", corner_scene(), corner_radar(), kCornerFrequencyHz, 3, 3});

    for (const GeometryCase& geometry : cases) {
      cs::Tracer tracer;
      if (!build_tracer(log, geometry.label, geometry.scene, tracer)) {
        continue;
      }
      std::vector<cs::SbrPath> paths;
      if (!trace_paths(log,
                       geometry.label,
                       geometry.scene,
                       tracer,
                       geometry.radar_m,
                       geometry.frequency_hz,
                       cs::Polarization::hh,
                       geometry.max_bounces,
                       paths)) {
        continue;
      }
      GeometryErrors errors;
      std::int64_t required = 0;
      for (const cs::SbrPath& path : paths) {
        measure_path(geometry.scene.mesh, geometry.radar_m, geometry.max_bounces, path, errors);
        required += path.bounce_order == geometry.required_order;
      }
      log.note(geometry.label + ": " + std::to_string(errors.paths) + " paths, " +
               std::to_string(required) + " of order " + std::to_string(geometry.required_order));
      log.at_least(geometry.label + " paths of order " + std::to_string(geometry.required_order),
                   static_cast<double>(required),
                   1.0);
      report_geometry(log, geometry.label, errors);
    }
    return log.finish();
  }

  // ---- Checks: dielectric corner against vector Fresnel ----

  // The (0, 1, 2) path of the dielectric corner, exiting at the centroid of the 2 cm
  // triangle: the PO phase across it is below 2e-4 rad at 10 km, so arg S equals the
  // phase of the Fresnel transport factor, and |S| = k / sqrt(4 pi) A |J_t . rx|.
  int corner_fresnel_phase() {
    CheckLog log("complex_scene.sbr.corner_fresnel_phase");
    const Scene scene = corner_scene();
    cs::Tracer tracer;
    if (!build_tracer(log, "corner", scene, tracer)) {
      return log.finish();
    }
    const Vec3 radar_m = corner_radar();
    const std::vector<std::int64_t> sequence{0, 1, 2};
    std::vector<Plane> planes;
    std::vector<cs::Material> path_materials;
    for (const std::int64_t triangle : sequence) {
      planes.push_back(triangle_plane(scene.mesh, triangle));
      path_materials.push_back(scene.materials[scene.mesh.material_ids[triangle]]);
    }
    const Triangle exit_triangle = support::mesh_triangle(scene.mesh, 2);
    const std::vector<Vec3> hits =
        image_source_hits(radar_m, planes, support::triangle_centroid(exit_triangle));
    const double area_m2 = support::winding_area_m2(exit_triangle);
    const double wave_number = support::wave_number(kCornerFrequencyHz);

    for (const cs::Polarization polarization : kPolarizations) {
      const std::string label = polarization_name(polarization);
      std::vector<cs::SbrPath> paths;
      if (!trace_paths(log,
                       label,
                       scene,
                       tracer,
                       radar_m,
                       kCornerFrequencyHz,
                       polarization,
                       3,
                       paths)) {
        continue;
      }
      std::vector<const cs::SbrPath*> matches;
      for (const cs::SbrPath& path : paths) {
        if (same_sequence(path, sequence)) {
          matches.push_back(&path);
        }
      }
      if (!log.equal(label + " paths with face sequence (0, 1, 2)",
                     static_cast<std::int64_t>(matches.size()),
                     1)) {
        continue;
      }
      const Complex factor = transport_factor(radar_m, hits, planes, path_materials, polarization);
      const Complex expected = wave_number / std::sqrt(4.0 * support::kPi) * area_m2 * factor;
      const Complex amplitude = matches.front()->amplitude;
      log.note(label + ": vector Fresnel J_t . rx = " + number(factor.real()) + " + " +
               number(factor.imag()) + "j, expected S = " + number(expected.real()) + " + " +
               number(expected.imag()) + "j");
      log.near_abs(label + " arg S - arg(J_t . rx) (rad)",
                   support::wrap_phase_rad(std::arg(amplitude) - std::arg(factor)),
                   0.0,
                   kFresnelPhaseToleranceRad);
      log.near_abs(label + " |S| / (k A |J_t . rx| / sqrt(4 pi)) in dB",
                   support::to_db(std::norm(amplitude) / std::norm(expected)),
                   0.0,
                   kCornerMagnitudeToleranceDb);
    }
    return log.finish();
  }

  namespace {

    // ---- Checks: dielectric exit faces against Fresnel ----

    // Equivalence currents J = n x H and M = -n x E of the total field on a flat dielectric face
    // radiate exactly the reflected field in the specular direction, so the return of a
    // dielectric face is Gamma / Gamma_PEC times that of the same face as PEC. The factors are
    // compared within the PO Fresnel checks' 1e-9.
    constexpr double kDielectricFactorTolerance = 1e-9;
    const std::array<Complex, 3> kExitPermittivity{Complex{4.0, 0.0},
                                                   Complex{1.21, 0.0},
                                                   Complex{4.0, -1.0}};

    std::string permittivity_name(Complex permittivity) {
      std::ostringstream text;
      text << "eps " << permittivity.real() << (permittivity.imag() < 0 ? " - " : " + ")
           << std::abs(permittivity.imag()) << "j";
      return text.str();
    }

    // Fresnel coefficients of a half space at incidence cosine `cosine` (exp(+j omega t),
    // principal root): Gamma_h for E normal to the incidence plane, Gamma_v in it.
    Complex fresnel_h(Complex permittivity, double cosine) {
      const Complex root = std::sqrt(permittivity - (1.0 - cosine * cosine));
      return (cosine - root) / (cosine + root);
    }

    Complex fresnel_v(Complex permittivity, double cosine) {
      const Complex root = std::sqrt(permittivity - (1.0 - cosine * cosine));
      return (permittivity * cosine - root) / (permittivity * cosine + root);
    }

    // The exit-face factor (J_t . rx, with M_t for a non-PEC face) of a flat face through the
    // origin with the given unit normal (default +x, seen along it), seen from +x with the scene
    // vertical z, with the solver's own per-face material.
    Complex plate_exit_factor(const cs::Material& material,
                              cs::Polarization polarization,
                              const curf::Vec3& normal = {1.0, 0.0, 0.0}) {
      namespace math = cs::sbr_math;
      math::SequenceGeometry<2> geometry{};
      geometry.order = 1;
      geometry.planes[0] = {{0.0, 0.0, 0.0}, normal};
      math::PathHits<2> hits{};
      hits.points_m[0] = {0.0, 0.0, 0.0};
      const cs::PoSurface surface = cs::po_detail::po_surface(material, false);
      curf::c128 factor{0.0, 0.0};
      if (!math::transport_factor(geometry,
                                  &surface,
                                  nullptr,
                                  curf::Vec3{kFarRangeM, 0.0, 0.0},
                                  curf::Vec3{0.0, 0.0, 1.0},
                                  hits,
                                  polarization,
                                  support::wave_number(kFrequencyHz),
                                  factor))
        return {std::nan(""), std::nan("")};
      return {factor.real(), factor.imag()};
    }

  }  // namespace

  // A flat dielectric face at normal incidence: S / S_PEC = Gamma / Gamma_PEC = -Gamma =
  // (sqrt(eps) - 1) / (sqrt(eps) + 1), for both polarizations (1/3 at eps 4, 1/21 at 1.21),
  // which is also the PO reflection factor of the same face.
  int dielectric_plate_exit_face() {
    CheckLog log("complex_scene.sbr.dielectric_plate_exit_face");
    for (const cs::Polarization polarization : kPolarizations) {
      const Complex pec = plate_exit_factor(pec_material(), polarization);
      log.note(std::string(polarization_name(polarization)) + " PEC factor " + number(pec.real()) +
               " + " + number(pec.imag()) + "j");
      for (const Complex permittivity : kExitPermittivity) {
        const std::string label =
            permittivity_name(permittivity) + " " + polarization_name(polarization);
        const cs::Material material = dielectric_material("dielectric", permittivity);
        const Complex ratio = plate_exit_factor(material, polarization) / pec;
        const Complex root = std::sqrt(permittivity);
        const Complex expected = (root - 1.0) / (root + 1.0);
        const curf::c128 po =
            cs::po_detail::reflection_factor(cs::po_detail::po_surface(material, false),
                                             polarization,
                                             1.0);
        log.note(label + ": S / S_PEC " + number(ratio.real()) + " + " + number(ratio.imag()) +
                 "j (" + number(support::to_db(std::norm(ratio) / std::norm(expected))) +
                 " dB re -Gamma), -Gamma " + number(expected.real()) + " + " +
                 number(expected.imag()) + "j");
        log.near_abs(label + " |S / S_PEC + Gamma|",
                     std::abs(ratio - expected),
                     0.0,
                     kDielectricFactorTolerance);
        log.near_abs(label + " |S / S_PEC - PO reflection factor|",
                     std::abs(ratio - Complex{po.real(), po.imag()}),
                     0.0,
                     kDielectricFactorTolerance);
      }
    }
    return log.finish();
  }

  // Order 1 of SBR is PO, so a single dielectric face seen obliquely must give the PO factor in
  // the radar H/V basis (po_detail::radar_basis_reflection): the face normal is 50 deg off the
  // line of sight (+x) and rolled about it by psi, so the face's TE axis is psi from H = y.
  int oblique_face_matches_po() {
    CheckLog log("complex_scene.sbr.oblique_face_matches_po");
    const double theta_rad = 50.0 * support::kPi / 180.0;
    const curf::Vec3 toward_radar{1.0, 0.0, 0.0};
    const curf::Vec3 up{0.0, 0.0, 1.0};
    for (const double psi_deg : {0.0, 45.0, 90.0}) {
      const double psi_rad = psi_deg * support::kPi / 180.0;
      const curf::Vec3 normal{std::cos(theta_rad),
                              -std::sin(theta_rad) * std::sin(psi_rad),
                              std::sin(theta_rad) * std::cos(psi_rad)};
      for (const cs::Polarization polarization : kPolarizations) {
        const Complex pec = plate_exit_factor(pec_material(), polarization, normal);
        for (const Complex permittivity : {kExitPermittivity[0], kExitPermittivity[2]}) {
          const std::string label = "psi " + number(psi_deg) + " deg " +
                                    permittivity_name(permittivity) + " " +
                                    polarization_name(polarization);
          const cs::Material material = dielectric_material("dielectric", permittivity);
          const Complex ratio = plate_exit_factor(material, polarization, normal) / pec;
          const curf::c128 po =
              cs::po_detail::radar_basis_reflection(cs::po_detail::po_surface(material, false),
                                                    polarization,
                                                    std::cos(theta_rad),
                                                    normal,
                                                    toward_radar,
                                                    up);
          log.note(label + ": SBR S / S_PEC " + number(ratio.real()) + " + " +
                   number(ratio.imag()) + "j, PO " + number(po.real()) + " + " + number(po.imag()) +
                   "j");
          log.near_abs(label + " |SBR S / S_PEC - PO radar-basis factor|",
                       std::abs(ratio - Complex{po.real(), po.imag()}),
                       0.0,
                       kDielectricFactorTolerance);
        }
      }
    }
    return log.finish();
  }

  // A right dihedral of one dielectric seen in the plane normal to its fold at 45 + alpha deg
  // from the z = 0 plate's normal: every double bounce meets the two plates at incidence
  // angles 45 + alpha and 45 - alpha in the same incidence plane, so with H along the fold
  // S_HH / S_HH,PEC = Gamma_h(45 + alpha) Gamma_h(45 - alpha) (PEC (-1)(-1)) and
  // S_VV / S_VV,PEC = Gamma_v(45 + alpha) Gamma_v(45 - alpha) (PEC (+1)(+1)).
  int dielectric_dihedral() {
    CheckLog log("complex_scene.sbr.dielectric_dihedral");
    const Scene pec = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "dihedral", pec, tracer)) {
      return log.finish();
    }
    const Vec3 fold_m = fold_midpoint(pec.mesh);
    const double wave_number = support::wave_number(kFrequencyHz);
    for (const double alpha_deg : {0.0, 10.0}) {
      const Vec3 radar_m = dihedral_radar(fold_m, alpha_deg, kFarRangeM);
      const double first_cosine = std::cos(degrees_to_rad(45.0 + alpha_deg));
      const double second_cosine = std::cos(degrees_to_rad(45.0 - alpha_deg));
      for (const cs::Polarization polarization : kPolarizations) {
        const std::string look =
            "alpha " + number(alpha_deg) + " deg " + polarization_name(polarization);
        std::vector<cs::SbrPath> paths;
        if (!trace_paths(log,
                         look + " PEC",
                         pec,
                         tracer,
                         radar_m,
                         kFrequencyHz,
                         polarization,
                         2,
                         paths))
          continue;
        std::int64_t pec_count = 0;
        const Complex pec_sum = coherent_sum(paths, 2, wave_number, 2.0 * kFarRangeM, pec_count);
        for (const Complex permittivity : {kExitPermittivity[0], kExitPermittivity[2]}) {
          const std::string label = look + " " + permittivity_name(permittivity);
          Scene dielectric = pec;
          dielectric.materials = {dielectric_material("dielectric", permittivity)};
          dielectric.mesh.material_names = {"dielectric"};
          if (!trace_paths(log,
                           label,
                           dielectric,
                           tracer,
                           radar_m,
                           kFrequencyHz,
                           polarization,
                           2,
                           paths))
            continue;
          std::int64_t count = 0;
          const Complex sum = coherent_sum(paths, 2, wave_number, 2.0 * kFarRangeM, count);
          log.equal(label + " order-2 paths (PEC " + std::to_string(pec_count) + ")",
                    count,
                    pec_count);
          if (!log.at_least(label + " order-2 paths", static_cast<double>(count), 1.0) ||
              std::abs(pec_sum) == 0.0)
            continue;
          const Complex expected =
              polarization == cs::Polarization::hh
                  ? fresnel_h(permittivity, first_cosine) * fresnel_h(permittivity, second_cosine)
                  : fresnel_v(permittivity, first_cosine) * fresnel_v(permittivity, second_cosine);
          const Complex ratio = sum / pec_sum;
          log.note(label + ": S / S_PEC " + number(ratio.real()) + " + " + number(ratio.imag()) +
                   "j, Fresnel product " + number(expected.real()) + " + " +
                   number(expected.imag()) + "j");
          log.near_abs(label + " |S / S_PEC| / |Gamma_1 Gamma_2| in dB",
                       support::to_db(std::norm(ratio) / std::norm(expected)),
                       0.0,
                       kPolarizationRatioToleranceDb);
          log.near_abs(label + " arg(S / S_PEC) - arg(Gamma_1 Gamma_2) (rad)",
                       support::wrap_phase_rad(std::arg(ratio / expected)),
                       0.0,
                       kPolarizationRatioToleranceRad);
        }
      }
    }
    return log.finish();
  }

}  // namespace sbr_checks

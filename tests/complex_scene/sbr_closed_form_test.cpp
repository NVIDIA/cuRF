// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief SBR against the right-dihedral and square-trihedral closed forms.
 *
 * - dihedral_bisector, dihedral_rotation: the right-dihedral closed form.
 * - dihedral_hh_vv_sign: the HH/VV signs of an even bounce count.
 * - trihedral_boresight: the square-trihedral closed form and the signs of an odd bounce count.
 * - trihedral_max_bounces: max_bounces caps the bounce order.
 * - diffuse_specular_scale: diffuse scattering scales the dihedral double bounce.
 */

#include "sbr_checks.hpp"

namespace sbr_checks {

  // ---- Checks: right dihedral ----

  int dihedral_bisector() {
    CheckLog log("complex_scene.sbr.dihedral_bisector");
    const Scene scene = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "dihedral", scene, tracer)) {
      return log.finish();
    }
    const Vec3 fold_m = fold_midpoint(scene.mesh);
    const double wave_number = support::wave_number(kFrequencyHz);
    const double expected_m2 = dihedral_rcs_m2(0.0, kFrequencyHz);
    log.note("8 pi (ab)^2 / lambda^2 = " + number(expected_m2) + " m^2 (" +
             number(support::to_db(expected_m2)) + " dBsm)");
    for (const cs::Polarization polarization : kPolarizations) {
      const std::string label = polarization_name(polarization);
      std::vector<cs::SbrPath> paths;
      const Vec3 radar_m = dihedral_radar(fold_m, 0.0, kFarRangeM);
      if (!trace_paths(log, label, scene, tracer, radar_m, kFrequencyHz, polarization, 2, paths)) {
        continue;
      }
      std::int64_t count = 0;
      const Complex sum = coherent_sum(paths, 2, wave_number, 2.0 * kFarRangeM, count);
      log.note(label + ": " + std::to_string(count) + " order-2 paths of " +
               std::to_string(paths.size()));
      log.at_least(label + " order-2 paths", static_cast<double>(count), 1.0);
      log.equal(label + " paths of another order (max_bounces 2)",
                static_cast<std::int64_t>(paths.size()) - count,
                0);
      log.near_abs(label + " order-2 sigma / (8 pi (ab)^2 / lambda^2) in dB",
                   support::to_db(std::norm(sum) / expected_m2),
                   0.0,
                   kRcsToleranceDb);
    }
    return log.finish();
  }

  int dihedral_rotation() {
    CheckLog log("complex_scene.sbr.dihedral_rotation");
    const Scene scene = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "dihedral", scene, tracer)) {
      return log.finish();
    }
    const Vec3 fold_m = fold_midpoint(scene.mesh);
    const double wave_number = support::wave_number(kFrequencyHz);
    for (const double alpha_deg : {-20.0, -15.0, -10.0, -5.0, 5.0, 10.0, 15.0, 20.0}) {
      const double expected_m2 = dihedral_rcs_m2(alpha_deg, kFrequencyHz);
      for (const cs::Polarization polarization : kPolarizations) {
        const std::string label =
            "alpha " + number(alpha_deg) + " deg " + polarization_name(polarization);
        std::vector<cs::SbrPath> paths;
        const Vec3 radar_m = dihedral_radar(fold_m, alpha_deg, kFarRangeM);
        if (!trace_paths(log,
                         label,
                         scene,
                         tracer,
                         radar_m,
                         kFrequencyHz,
                         polarization,
                         2,
                         paths)) {
          continue;
        }
        std::int64_t count = 0;
        const Complex sum = coherent_sum(paths, 2, wave_number, 2.0 * kFarRangeM, count);
        log.near_abs(label + " order-2 sigma / (16 pi (ab)^2 sin^2(45 deg - |alpha|) / lambda^2)" +
                         " in dB (" + std::to_string(count) + " paths)",
                     support::to_db(std::norm(sum) / expected_m2),
                     0.0,
                     kRcsToleranceDb);
      }
    }
    return log.finish();
  }

  // PEC reflection maps E to -M E (M the mirror of the face). Two perpendicular faces
  // give M2 M1 = diag(+1, -1, -1) in (fold, y, z): E along the fold returns as +E, E
  // normal to it as -E. A plate returns -E and has S > 0 in the PO convention, so
  // S_VV > 0 and S_HH < 0 here (h = z x s is along the fold for this radar).
  int dihedral_hh_vv_sign() {
    CheckLog log("complex_scene.sbr.dihedral_hh_vv_sign");
    const Scene scene = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "dihedral", scene, tracer)) {
      return log.finish();
    }
    const Vec3 fold_m = fold_midpoint(scene.mesh);
    const double wave_number = support::wave_number(kFrequencyHz);
    for (const double alpha_deg : {0.0, 10.0, -15.0}) {
      const std::string label = "alpha " + number(alpha_deg) + " deg";
      const Vec3 radar_m = dihedral_radar(fold_m, alpha_deg, kFarRangeM);
      std::array<Complex, 2> sums;
      bool ok = true;
      for (std::size_t index = 0; index < kPolarizations.size(); ++index) {
        std::vector<cs::SbrPath> paths;
        ok = trace_paths(log,
                         label + " " + polarization_name(kPolarizations[index]),
                         scene,
                         tracer,
                         radar_m,
                         kFrequencyHz,
                         kPolarizations[index],
                         2,
                         paths) &&
             ok;
        std::int64_t count = 0;
        sums[index] = coherent_sum(paths, 2, wave_number, 2.0 * kFarRangeM, count);
      }
      if (!ok || std::abs(sums[1]) == 0.0) {
        log.is_true(label + " nonzero order-2 return", false);
        continue;
      }
      const Complex ratio = sums[0] / sums[1];
      log.near_abs(label + " |S_HH / S_VV| in dB",
                   support::to_db(std::norm(ratio)),
                   0.0,
                   kPolarizationRatioToleranceDb);
      log.near_abs(label + " arg(S_HH / S_VV) - pi (rad)",
                   support::wrap_phase_rad(std::arg(ratio) - support::kPi),
                   0.0,
                   kPolarizationRatioToleranceRad);
      log.near_abs(label + " arg S_VV (rad), expected 0 (same sign as a plate)",
                   support::wrap_phase_rad(std::arg(sums[1])),
                   0.0,
                   kSignToleranceRad);
      log.near_abs(label + " arg S_HH - pi (rad) (opposite sign to a plate)",
                   support::wrap_phase_rad(std::arg(sums[0]) - support::kPi),
                   0.0,
                   kSignToleranceRad);
    }
    return log.finish();
  }

  // ---- Checks: square trihedral ----

  // Three PEC reflections on mutually perpendicular faces give -M3 M2 M1 E = +E for
  // every E: the same as each other (S_HH = S_VV) and opposite to a plate (S < 0).
  int trihedral_boresight() {
    CheckLog log("complex_scene.sbr.trihedral_boresight");
    const Scene scene = pec_scene(cs::make_trihedral(kTrihedralEdgeM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "trihedral", scene, tracer)) {
      return log.finish();
    }
    const double wave_number = support::wave_number(kFrequencyHz);
    const double expected_m2 = trihedral_rcs_m2(kFrequencyHz);
    log.note("12 pi a^4 / lambda^2 = " + number(expected_m2) + " m^2 (" +
             number(support::to_db(expected_m2)) + " dBsm)");
    const Vec3 radar_m = support::scale(support::unit({1.0, 1.0, 1.0}), kFarRangeM);
    std::array<Complex, 2> sums;
    for (std::size_t index = 0; index < kPolarizations.size(); ++index) {
      const std::string label = polarization_name(kPolarizations[index]);
      std::vector<cs::SbrPath> paths;
      if (!trace_paths(log,
                       label,
                       scene,
                       tracer,
                       radar_m,
                       kFrequencyHz,
                       kPolarizations[index],
                       3,
                       paths)) {
        return log.finish();
      }
      std::int64_t triple_count = 0;
      std::int64_t double_count = 0;
      sums[index] = coherent_sum(paths, 3, wave_number, 2.0 * kFarRangeM, triple_count);
      const Complex order_two = coherent_sum(paths, 2, wave_number, 2.0 * kFarRangeM, double_count);
      log.note(label + ": " + std::to_string(triple_count) + " order-3 and " +
               std::to_string(double_count) + " order-2 paths; order-2 sum " +
               number(support::to_db(std::norm(order_two) / expected_m2)) +
               " dB re 12 pi a^4 / lambda^2 (reported, not checked)");
      log.near_abs(label + " order-3 sigma / (12 pi a^4 / lambda^2) in dB",
                   support::to_db(std::norm(sums[index]) / expected_m2),
                   0.0,
                   kRcsToleranceDb);
      log.near_abs(label + " arg S - pi (rad) (opposite sign to a plate)",
                   support::wrap_phase_rad(std::arg(sums[index]) - support::kPi),
                   0.0,
                   kSignToleranceRad);
    }
    if (std::abs(sums[1]) > 0.0) {
      const Complex ratio = sums[0] / sums[1];
      log.near_abs("|S_HH / S_VV| in dB",
                   support::to_db(std::norm(ratio)),
                   0.0,
                   kPolarizationRatioToleranceDb);
      log.near_abs("arg(S_HH / S_VV) (rad)",
                   support::wrap_phase_rad(std::arg(ratio)),
                   0.0,
                   kPolarizationRatioToleranceRad);
    }
    return log.finish();
  }

  // max_bounces caps the order: 2 gives no triple paths, 3 gives them.
  int trihedral_max_bounces() {
    CheckLog log("complex_scene.sbr.trihedral_max_bounces");
    const Scene scene = pec_scene(cs::make_trihedral(kTrihedralEdgeM, kSubdivisions));
    cs::Tracer tracer;
    if (!build_tracer(log, "trihedral", scene, tracer)) {
      return log.finish();
    }
    const Vec3 radar_m = support::scale(support::unit({1.0, 1.0, 1.0}), kFarRangeM);
    for (const int max_bounces : {2, 3}) {
      std::vector<cs::SbrPath> paths;
      const std::string label = "max_bounces " + std::to_string(max_bounces);
      if (!trace_paths(log,
                       label,
                       scene,
                       tracer,
                       radar_m,
                       kFrequencyHz,
                       cs::Polarization::hh,
                       max_bounces,
                       paths)) {
        continue;
      }
      std::int64_t out_of_range = 0;
      std::int64_t triple = 0;
      for (const cs::SbrPath& path : paths) {
        out_of_range += path.bounce_order < 2 || path.bounce_order > max_bounces;
        triple += path.bounce_order == 3;
      }
      log.equal(label + " paths with order outside [2, max_bounces]", out_of_range, 0);
      if (max_bounces == 2) {
        log.equal(label + " order-3 paths", triple, 0);
      } else {
        log.at_least(label + " order-3 paths", static_cast<double>(triple), 1.0);
      }
    }
    return log.finish();
  }

  // With diffuse scattering on, S on both faces scales the dihedral double bounce by
  // (1 - S^2); off, S changes nothing (bit-identical).
  int diffuse_specular_scale() {
    CheckLog log("complex_scene.sbr.diffuse_specular_scale");
    const Scene scene = pec_scene(cs::make_dihedral(kFoldLengthM, kPlateWidthM, kSubdivisions));
    Scene scattering = scene;
    for (cs::Material& material : scattering.materials)
      material.diffuse.scattering_coefficient = 0.6;
    cs::Tracer tracer;
    if (!build_tracer(log, "dihedral", scene, tracer)) return log.finish();
    const Vec3 radar_m = dihedral_radar(fold_midpoint(scene.mesh), 5.0, kFarRangeM);
    const cs::SbrGeometry geometry{radar_m, radar_m, kFrequencyHz};
    for (const cs::Polarization polarization : kPolarizations) {
      const std::string label = polarization_name(polarization);
      std::vector<cs::SbrPath> base, on, off;
      const auto run = [&](const Scene& source, bool diffuse, std::vector<cs::SbrPath>& paths) {
        return log.status_ok(label + " sbr_paths",
                             cs::sbr_paths(source.mesh,
                                           source.materials,
                                           diffuse,
                                           geometry,
                                           unit_test_discovery(2),
                                           evaluation_controls(polarization),
                                           tracer,
                                           paths));
      };
      if (!run(scene, false, base) || !run(scattering, true, on) || !run(scattering, false, off))
        continue;
      if (!log.equal(label + " path counts (on)", std::ssize(on), std::ssize(base)) ||
          !log.equal(label + " path counts (off)", std::ssize(off), std::ssize(base)))
        continue;
      double worst = 0.0;
      std::int64_t off_differs = 0, sequences_differ = 0, compared = 0;
      for (std::size_t i = 0; i < base.size(); ++i) {
        sequences_differ += on[i].triangles != base[i].triangles;
        off_differs += off[i].amplitude != base[i].amplitude;
        if (base[i].bounce_order != 2 || std::abs(base[i].amplitude) == 0.0) continue;
        worst = std::max(
            worst,
            std::abs(on[i].amplitude - 0.64 * base[i].amplitude) / std::abs(base[i].amplitude));
        ++compared;
      }
      log.equal(label + " face sequences differ", sequences_differ, 0);
      log.at_least(label + " double-bounce paths compared", static_cast<double>(compared), 1.0);
      log.at_most(label + " |S(S=0.6) - (1 - S^2) S(0)| / |S(0)|", worst, 1e-12);
      log.equal(label + " diffuse off, S = 0.6 differs from S = 0", off_differs, 0);

      // S on one face only: every double bounce meets each face once, so each path scales
      // by sqrt(1 - S^2) = 0.8 whichever face it leaves from. A factor applied to the wrong
      // face (twice on entry, never on exit) gives 1 or 0.64 instead.
      const std::size_t half = scene.mesh.triangles.size() / 2;
      for (const int face : {0, 1}) {
        Scene one_face = scene;
        cs::Material rough = one_face.materials.front();
        rough.diffuse.scattering_coefficient = 0.6;
        one_face.materials.push_back(rough);
        for (std::size_t t = 0; t < one_face.mesh.triangles.size(); ++t)
          one_face.mesh.material_ids[t] = (t < half) == (face == 0) ? 1u : 0u;
        std::vector<cs::SbrPath> single;
        if (!run(one_face, true, single) ||
            !log.equal(label + " face " + std::to_string(face) + " path count",
                       std::ssize(single),
                       std::ssize(base)))
          continue;
        double single_worst = 0.0;
        std::int64_t single_compared = 0;
        for (std::size_t i = 0; i < base.size(); ++i) {
          if (base[i].bounce_order != 2 || std::abs(base[i].amplitude) == 0.0) continue;
          single_worst = std::max(single_worst,
                                  std::abs(single[i].amplitude - 0.8 * base[i].amplitude) /
                                      std::abs(base[i].amplitude));
          ++single_compared;
        }
        log.at_least(label + " face " + std::to_string(face) + " paths compared",
                     static_cast<double>(single_compared),
                     1.0);
        log.at_most(label + " S on face " + std::to_string(face) + " only: |S - 0.8 S(0)| / |S(0)|",
                    single_worst,
                    1e-12);
      }
    }
    return log.finish();
  }

}  // namespace sbr_checks

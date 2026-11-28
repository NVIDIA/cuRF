// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the FP64 sigma0 reference (sigma0_reference.hpp; terrain.physics_reference.*):
// the reference against published values and identities, its reproduction of the calibration
// study's numbers the calibration was computed from, the frozen grid's interpolation bound, and
// the class means and closed canopy of the reference with the frozen Delta (before the GPU
// checks). No plug-in and no GPU. Argument: the check name.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "host_numerics.hpp"
#include "sigma0_reference.hpp"

namespace {

  using namespace terrain_test;
  using namespace terrain_test::sigma0;

  std::string tag(Band band, Pol pol) { return std::string(band_name(band)) + " " + pol_name(pol); }

  // ======================================================================================
  // dielectric: D85 limits and the Stogryn static permittivity against a published value
  // ======================================================================================

  int dielectric() {
    CheckLog log("terrain.physics_reference.dielectric");
    // The mv -> 0 limit is the closed-form dry soil; eps'' -> 0.
    const Complex dry = dobson_permittivity(1e-12, frequency_hz(Band::x));
    log.near_rel("eps'(mv -> 0) = [1 + (rho_b/rho_s)(eps_s^a - 1)]^(1/a)",
                 dry.real(),
                 dry_soil_permittivity(),
                 1e-6);
    log.at_most("eps''(mv -> 0)", dry.imag(), 1e-6);
    // Malmberg and Maryott (J. Res. NBS 56(1), 1956): eps = 87.740 - 0.40008 t + 9.398e-4 t^2
    // - 1.410e-6 t^3, 80.10 at 20 C. 0.03 detects the 0.4117 misprint of the restating paper
    // (0.06).
    const double t = 20.0;
    const double malmberg = 87.740 - 0.40008 * t + 9.398e-4 * t * t - 1.410e-6 * t * t * t;
    log.near_abs("Stogryn eps_w0(20 C) vs Malmberg-Maryott",
                 stogryn_static_water(t),
                 malmberg,
                 0.03);
    log.note("free-water relaxation frequency at 20 C: " +
             format(1.0 / stogryn_two_pi_relaxation_s(t) / 1e9, 5) + " GHz (reported)");
    for (const Band band : kAllBands) {
      bool positive = true;
      bool increasing = true;
      double previous = 0.0;
      for (int j = 0; j <= 220; ++j) {
        const double mv = kMoistureLow + j * 0.001;
        const Complex eps = soil_permittivity(band, mv);
        positive = positive && eps.imag() > 0.0 && eps.real() > 1.0;
        increasing = increasing && (j == 0 || eps.real() > previous);
        previous = eps.real();
      }
      log.is_true(std::string(band_name(band)) + ": eps' > 1 and eps'' > 0 on the prior", positive);
      log.is_true(std::string(band_name(band)) + ": eps' increases with mv on the prior",
                  increasing);
      for (const double mv : {0.09, 0.20, 0.31}) {
        const Complex eps = soil_permittivity(band, mv);
        log.note(std::string(band_name(band)) + " mv " + format(mv, 3) + ": eps = " +
                 format(eps.real(), 6) + " + j " + format(eps.imag(), 6) + " (reported)");
      }
    }
    return log.finish();
  }

  // ======================================================================================
  // fresnel_o92: Fresnel and O92 identities
  // ======================================================================================

  int fresnel_o92() {
    CheckLog log("terrain.physics_reference.fresnel_o92");
    for (const Band band : kAllBands) {
      for (const double mv : {0.09, 0.2, 0.31}) {
        const Complex eps = soil_permittivity(band, mv);
        const std::string at = std::string(band_name(band)) + " mv " + format(mv, 3);
        log.near_rel(at + ": |R_v(0)|^2 = Gamma0",
                     reflectivity(eps, 0.0, Pol::vv),
                     nadir_reflectivity(eps),
                     1e-13);
        log.near_rel(at + ": |R_h(0)|^2 = Gamma0",
                     reflectivity(eps, 0.0, Pol::hh),
                     nadir_reflectivity(eps),
                     1e-13);
        log.near_abs(at + ": |R_h|^2 -> 1 at grazing",
                     reflectivity(eps, kPi / 2 - 1e-9, Pol::hh),
                     1.0,
                     1e-6);
        log.near_abs(at + ": |R_v|^2 -> 1 at grazing",
                     reflectivity(eps, kPi / 2 - 1e-9, Pol::vv),
                     1.0,
                     1e-6);
        bool ordered = true;
        bool bounded = true;
        bool hh_below_vv = true;
        for (int i = 1; i <= 178; ++i) {
          const double theta = deg_to_rad(0.5 * i);
          const double h = reflectivity(eps, theta, Pol::hh);
          const double v = reflectivity(eps, theta, Pol::vv);
          ordered = ordered && h >= v;
          bounded = bounded && h <= 1.0 && v <= 1.0;
          for (const double rms : {kRmsLow_m, kNominalRms_m, kRmsHigh_m}) {
            const PolPair o = oh1992(eps, wavenumber(band) * rms, theta);
            hh_below_vv = hh_below_vv && o.hh <= o.vv;
          }
        }
        log.is_true(at + ": |R_h|^2 >= |R_v|^2 and both <= 1 on (0, 89] deg", ordered && bounded);
        log.is_true(at + ": O92 sigma_hh <= sigma_vv (p <= 1) on (0, 89] deg", hh_below_vv);
        const PolPair nadir = oh1992(eps, wavenumber(band) * kNominalRms_m, 0.0);
        log.near_rel(at + ": O92 p(0) = 1, sigma_hh = sigma_vv at nadir",
                     nadir.hh,
                     nadir.vv,
                     1e-14);
        const double theta = deg_to_rad(40.0);
        const PolPair rough = oh1992(eps, 50.0, theta);
        const double limit =
            0.7 * std::pow(std::cos(theta), 3) *
            (reflectivity(eps, theta, Pol::vv) + reflectivity(eps, theta, Pol::hh));
        log.near_rel(at + ": O92 ks -> inf limit 0.7 cos^3 (Gamma_v + Gamma_h)",
                     rough.vv,
                     limit,
                     1e-12);
      }
    }
    // Lossless eps = 4: Brewster tan theta_B = 2 gives R_v = 0.
    log.at_most("eps 4: |R_v(theta_B)|^2",
                reflectivity(Complex(4.0, 0.0), std::atan(2.0), Pol::vv),
                1e-28);
    return log.finish();
  }

  // ======================================================================================
  // water_reference: the R6 closed forms, the published XMOD2 curve, the incidence extension
  // ======================================================================================

  int water_reference() {
    CheckLog log("terrain.physics_reference.water_reference");
    namespace pub = sea_clutter_test::published;
    // Published XMOD2 curve (Li and Lehner Fig. 6.3, 10 m/s, reading 0.15 dB).
    for (const auto& point : pub::kXmod2Figure63) {
      const double phi = point.look == 0 ? 0.0 : point.look == 1 ? 90.0 : 180.0;
      log.near_abs("XMOD2 Fig. 6.3 theta " + format(point.incidence_deg) + " look " +
                       std::to_string(point.look),
                   to_db(pub::xmod2(point.wind_mps, phi, point.incidence_deg)),
                   point.sigma0_db,
                   point.reading_db);
    }
    double worst_convergence = 0.0;
    for (const Band band : kAllBands) {
      for (const Pol pol : kAllPols) {
        const DegreeRange valid = water_validity(band, pol);
        const DegreeRange allowed = water_allowed(band, pol);
        for (const double wind : {2.0, 4.0, 6.0, 20.0}) {
          for (double theta = valid.low_deg; theta <= valid.high_deg + 1e-9; theta += 2.5) {
            worst_convergence =
                std::max(worst_convergence,
                         std::abs(to_db(water_closed_form(band, pol, wind, theta, 720)) -
                                  to_db(water_closed_form(band, pol, wind, theta, 1440))));
          }
          const std::string at = tag(band, pol) + " U10 " + format(wind, 3);
          // Continuous value and slope at both edges, linear in dB beyond, NaN beyond 10 deg.
          for (const double edge : {valid.low_deg, valid.high_deg}) {
            const double inside = edge == valid.low_deg ? 1e-7 : -1e-7;
            log.near_abs(at + ": value continuous at " + format(edge) + " deg",
                         to_db(water_sigma0(band, pol, wind, edge - inside)),
                         to_db(water_sigma0(band, pol, wind, edge + inside)),
                         1e-5);
            const double outside = edge == valid.low_deg ? -1.0 : 1.0;
            const double f0 = to_db(water_sigma0(band, pol, wind, edge + outside * 2.0));
            const double f1 = to_db(water_sigma0(band, pol, wind, edge + outside * 5.0));
            const double f2 = to_db(water_sigma0(band, pol, wind, edge + outside * 8.0));
            log.near_abs(at + ": linear in dB beyond " + format(edge) + " deg (second difference)",
                         f2 - 2 * f1 + f0,
                         0.0,
                         1e-9);
            log.near_abs(at + ": slope beyond " + format(edge) + " deg equals the edge slope",
                         (f2 - f0) / (6.0 * outside),
                         water_slope_db_per_deg(band, pol, wind, edge),
                         1e-6);
          }
          log.is_true(at + ": NaN 0.01 deg beyond the allowed range",
                      std::isnan(water_sigma0(band, pol, wind, allowed.low_deg - 0.01)) &&
                          std::isnan(water_sigma0(band, pol, wind, allowed.high_deg + 0.01)));
          log.is_true(at + ": finite on the allowed edges",
                      std::isfinite(water_sigma0(band, pol, wind, allowed.low_deg)) &&
                          std::isfinite(water_sigma0(band, pol, wind, allowed.high_deg)));
        }
        log.note(tag(band, pol) + ": allowed " + format(allowed.low_deg) + "-" +
                 format(allowed.high_deg) + " deg; U10 4 m/s at the edges " +
                 format(to_db(water_sigma0(band, pol, 4.0, allowed.low_deg)), 5) + " / " +
                 format(to_db(water_sigma0(band, pol, 4.0, allowed.high_deg)), 5) +
                 " dB (reported)");
      }
    }
    log.at_most("azimuthal mean, 720 vs 1440 azimuths (dB)", worst_convergence, 1e-9);
    const DegreeRange x = water_allowed(Band::x, Pol::hh);
    const DegreeRange c_vv = water_allowed(Band::c, Pol::vv);
    const DegreeRange c_hh = water_allowed(Band::c, Pol::hh);
    log.is_true("allowed ranges X 10-55, C VV 8-75, C HH 8-53 deg",
                x.low_deg == 10.0 && x.high_deg == 55.0 && c_vv.low_deg == 8.0 &&
                    c_vv.high_deg == 75.0 && c_hh.low_deg == 8.0 && c_hh.high_deg == 53.0);
    return log.finish();
  }

  // ======================================================================================
  // study_reproduction: the reference reproduces the calibration study's numbers
  // (references/calibration_study_sigma0_values.csv). The closed-canopy values were computed at the
  // study's stand-averaged R5 kappa, so they are reproduced with study_canopy_terms, not the
  // in-crown kappa.
  // ======================================================================================

  int study_reproduction() {
    CheckLog log("terrain.physics_reference.study_reproduction");
    const DeltaTable delta;
    const Handbook handbook;
    // 4-decimal rounding (5e-5) and quadrature (converged to < 1e-6): 1e-3 dB.
    constexpr double kTolerance = 1e-3;
    int count = 0;
    for (const StudyValue& v : study_values()) {
      const std::string at = v.quantity + " " + tag(v.band, v.pol) + " " + format(v.theta_deg);
      const double theta = deg_to_rad(v.theta_deg);
      double model = kNaN;
      if (v.quantity == "soil_prior_mean") {
        model = class_mean_db(delta, LandClass::bare_soil, v.band, v.pol, v.theta_deg, false);
      } else if (v.quantity == "ground_nominal") {
        model = surface_db(Surface::ground, v.band, v.pol, theta, kNominalMoisture, kNominalRms_m);
      } else if (v.quantity == "road") {
        model = surface_db(Surface::ground, v.band, v.pol, theta, kRoadMoisture, kRoadRms_m);
      } else if (v.quantity == "wcm_grass" || v.quantity == "wcm_crop" ||
                 v.quantity == "wcm_shrub") {
        const Surface surface = v.quantity == "wcm_grass"  ? Surface::grass
                                : v.quantity == "wcm_crop" ? Surface::crop
                                                           : Surface::shrub;
        model = surface_db(surface, v.band, v.pol, theta, kNominalMoisture, kNominalRms_m);
      } else if (v.quantity == "water_u4" || v.quantity == "water_u6") {
        model =
            water_closed_form_db(v.band, v.pol, v.quantity == "water_u4" ? 4.0 : 6.0, v.theta_deg);
      } else if (v.quantity == "closed_canopy_broadleaf" || v.quantity == "closed_canopy_conifer") {
        const Template t =
            v.quantity == "closed_canopy_broadleaf" ? Template::broadleaf : Template::conifer;
        model = to_db(closed_canopy(study_canopy_terms(handbook, t, v.band, v.pol),
                                    crown_depth_m(t),
                                    theta,
                                    from_db(surface_db(Surface::ground,
                                                       v.band,
                                                       v.pol,
                                                       theta,
                                                       kNominalMoisture,
                                                       kNominalRms_m))));
      } else if (v.quantity == "closed_canopy_broadleaf_max_excess") {
        model = -1e300;
        for (const HandbookPoint& p : handbook.curve("trees", v.pol)) {
          const double th = deg_to_rad(p.theta_deg);
          const double slab =
              to_db(closed_canopy(study_canopy_terms(handbook, Template::broadleaf, v.band, v.pol),
                                  crown_depth_m(Template::broadleaf),
                                  th,
                                  from_db(surface_db(Surface::ground,
                                                     v.band,
                                                     v.pol,
                                                     th,
                                                     kNominalMoisture,
                                                     kNominalRms_m))));
          model = std::max(model, std::abs(slab - p.sigma0_db) - (kToleranceBaseDb + p.error_db));
        }
      } else {
        log.is_true("known quantity " + v.quantity, false);
        continue;
      }
      log.near_abs(at, model, v.value_db, kTolerance);
      ++count;
    }
    log.is_true("values compared: " + std::to_string(count), count == 252);
    return log.finish();
  }

  // ======================================================================================
  // canopy_terms_reference: sigma_v and kappa against their printed values
  // ======================================================================================

  int canopy_terms_reference() {
    CheckLog log("terrain.physics_reference.canopy_terms_reference");
    const Handbook handbook;
    // Values printed to 4 significant digits (relative rounding <= 4.3e-4).
    constexpr double kPrinted = 1e-3;
    log.near_abs("gamma_ref X HH (printed -10.02)",
                 forest_gamma_ref_db(handbook, Band::x, Pol::hh),
                 -10.02,
                 0.005);
    log.near_abs("gamma_ref X VV (printed -10.29)",
                 forest_gamma_ref_db(handbook, Band::x, Pol::vv),
                 -10.29,
                 0.005);
    const auto sv = [&](Template t, Band b, Pol p) {
      return canopy_terms(handbook, t, b, p).sigma_v_m2_per_m3;
    };
    // Broadleaf and conifer: sigma_v = 2 kappa gamma_ref at the in-crown kappa, X 0.857 and
    // C 0.727 dB/m, printed to 4 significant digits.
    for (const Template t : {Template::broadleaf, Template::conifer}) {
      log.near_rel(std::string(template_name(t)) + " X HH sigma_v",
                   sv(t, Band::x, Pol::hh),
                   0.03931,
                   kPrinted);
      log.near_rel(std::string(template_name(t)) + " X VV sigma_v",
                   sv(t, Band::x, Pol::vv),
                   0.03690,
                   kPrinted);
      for (const Pol p : kAllPols)
        log.near_rel(std::string(template_name(t)) + " C sigma_v",
                     sv(t, Band::c, p),
                     0.07547,
                     kPrinted);
    }
    for (const Template t : {Template::shrub, Template::hedgerow}) {
      log.near_rel(std::string(template_name(t)) + " X HH sigma_v",
                   sv(t, Band::x, Pol::hh),
                   0.05906,
                   kPrinted);
      log.near_rel(std::string(template_name(t)) + " X VV sigma_v",
                   sv(t, Band::x, Pol::vv),
                   0.06228,
                   kPrinted);
      for (const Pol p : kAllPols)
        log.near_rel(std::string(template_name(t)) + " C sigma_v",
                     sv(t, Band::c, p),
                     0.02946,
                     kPrinted);
      for (const Band b : kAllBands) {
        log.near_rel(std::string(template_name(t)) + " kappa (printed 0.898 dB/m)",
                     canopy_terms(handbook, t, b, Pol::hh).kappa_np_per_m * kDbPerNeper,
                     0.898,
                     1e-3);
      }
    }
    for (const Template t : {Template::broadleaf, Template::conifer}) {
      log.near_rel(std::string(template_name(t)) + " X kappa 0.857 dB/m",
                   canopy_terms(handbook, t, Band::x, Pol::hh).kappa_np_per_m * kDbPerNeper,
                   0.857,
                   1e-14);
      log.near_rel(std::string(template_name(t)) + " C kappa 0.727 dB/m",
                   canopy_terms(handbook, t, Band::c, Pol::hh).kappa_np_per_m * kDbPerNeper,
                   0.727,
                   1e-14);
    }
    // The rounded values are the Weissberger form 0.45 f_GHz^0.284 at 9.65 and 5.405 GHz.
    log.near_abs("Weissberger X 0.45 x 9.65^0.284", 0.45 * std::pow(9.65, 0.284), 0.857, 5e-4);
    log.near_abs("Weissberger C 0.45 x 5.405^0.284", 0.45 * std::pow(5.405, 0.284), 0.727, 5e-4);
    for (const Pol p : kAllPols) {
      const CanopyTerms b = canopy_terms(handbook, Template::broadleaf, Band::x, p);
      const CanopyTerms c = canopy_terms(handbook, Template::conifer, Band::x, p);
      log.near_rel(std::string("X ") + pol_name(p) + ": forest gamma_v = sigma_v/(2 kappa) shared",
                   b.sigma_v_m2_per_m3 / b.kappa_np_per_m,
                   c.sigma_v_m2_per_m3 / c.kappa_np_per_m,
                   1e-14);
    }
    for (int t = 0; t < kTemplates; ++t) {
      for (const Band b : kAllBands) {
        for (const Pol p : kAllPols) {
          const CanopyTerms terms = canopy_terms(handbook, static_cast<Template>(t), b, p);
          log.note(std::string(template_name(static_cast<Template>(t))) + " " + tag(b, p) +
                   ": sigma_v " + format(terms.sigma_v_m2_per_m3, 10) + " m^2/m^3, kappa " +
                   format(terms.kappa_np_per_m, 10) + " Np/m (reported)");
        }
      }
    }
    return log.finish();
  }

  // ======================================================================================
  // grid_resolution: the frozen grid's interpolation error and its bound (design)
  // ======================================================================================

  int grid_resolution() {
    CheckLog log("terrain.physics_reference.grid_resolution");
    const DeltaTable delta;
    Nodes nodes;
    SplitMix64 random(2026110602);
    // Table accuracy: the bound <= 0.025 dB (1/10 of the smallest R1 reading
    // error) at theta <= 80 deg and for water on its allowed range; the coherent reflectivity's
    // relative bound <= 1 % (0.04 dB). 80-89 deg is reported.
    constexpr double kTargetDb = 0.025;
    constexpr double kTargetThetaDeg = 80.0;
    constexpr double kReflectivityTargetRelative = 0.01;
    constexpr int kPoints = 400;
    for (const LandClass land_class : {LandClass::bare_soil,
                                       LandClass::grass,
                                       LandClass::crop,
                                       LandClass::shrub,
                                       LandClass::broadleaf_forest,
                                       LandClass::road}) {
      for (const Band band : kAllBands) {
        for (const Pol pol : kAllPols) {
          double worst_ratio = 0.0;
          double max_error_80 = 0.0;
          double max_bound_80 = 0.0;
          double max_error_89 = 0.0;
          double max_bound_89 = 0.0;
          for (int n = 0; n < kPoints; ++n) {
            const double theta_deg = n < kPoints / 4
                                         ? kTargetThetaDeg + 9.0 * random.uniform()
                                         : 1.0 + (kTargetThetaDeg - 1.0) * random.uniform();
            const double theta = deg_to_rad(theta_deg);
            const double mv = kMoistureLow + (kMoistureHigh - kMoistureLow) * random.uniform();
            const double rms =
                std::exp(std::log(kRmsLow_m) +
                         (std::log(kRmsHigh_m) - std::log(kRmsLow_m)) * random.uniform());
            const double exact =
                to_db(class_sigma0(delta, land_class, band, pol, theta, mv, rms, 4.0));
            const Expected interpolated =
                interpolated_sigma0_db(nodes, delta, land_class, band, pol, theta, mv, rms, 4.0);
            const double error = std::abs(interpolated.value - exact);
            const double bound = interpolation_bound_db(land_class, band, pol, theta, mv, rms);
            worst_ratio = std::max(worst_ratio, error / std::max(bound, 1e-12));
            if (theta_deg <= kTargetThetaDeg) {
              max_error_80 = std::max(max_error_80, error);
              max_bound_80 = std::max(max_bound_80, bound);
            } else {
              max_error_89 = std::max(max_error_89, error);
              max_bound_89 = std::max(max_bound_89, bound);
            }
          }
          const std::string at = std::string(class_name(land_class)) + " " + tag(band, pol);
          log.at_most(at + ": max |I - f| / bound", worst_ratio, 1.0);
          log.at_most(at + ": max bound at theta <= 80 deg (dB)", max_bound_80, kTargetDb);
          log.note(at + ": max |I - f| " + format(max_error_80, 3) + " dB (theta <= 80), " +
                   format(max_error_89, 3) + " dB, bound " + format(max_bound_89, 3) +
                   " dB (80-89, reported)");
        }
      }
    }
    for (const Band band : kAllBands) {
      for (const Pol pol : kAllPols) {
        const DegreeRange allowed = water_allowed(band, pol);
        for (const double wind : {2.0, 4.0, 20.0}) {
          double worst_ratio = 0.0;
          double max_error = 0.0;
          double max_bound = 0.0;
          for (int n = 0; n < kPoints; ++n) {
            const double theta_deg =
                allowed.low_deg + (allowed.high_deg - allowed.low_deg) * random.uniform();
            const double theta = deg_to_rad(theta_deg);
            const double exact = to_db(water_sigma0(band, pol, wind, theta_deg));
            const Expected interpolated = interpolated_sigma0_db(nodes,
                                                                 delta,
                                                                 LandClass::water,
                                                                 band,
                                                                 pol,
                                                                 theta,
                                                                 0.2,
                                                                 0.01,
                                                                 wind);
            const double error = std::abs(interpolated.value - exact);
            const double bound = water_interpolation_bound_db(band, pol, wind, theta);
            worst_ratio = std::max(worst_ratio, error / std::max(bound, 1e-12));
            max_error = std::max(max_error, error);
            max_bound = std::max(max_bound, bound);
          }
          const std::string at = "water " + tag(band, pol) + " U10 " + format(wind, 3);
          log.at_most(at + ": max |I - f| / bound", worst_ratio, 1.0);
          log.at_most(at + ": max bound (dB)", max_bound, kTargetDb);
          log.note(at + ": max |I - f| " + format(max_error, 3) + " dB (reported)");
        }
      }
    }
    // Coherent reflectivity: only eps is interpolated (in mv); error within the bound, relative
    // bound.
    for (const Band band : kAllBands) {
      for (const Pol pol : kAllPols) {
        double worst_ratio = 0.0;
        double max_error = 0.0;
        double max_bound = 0.0;
        for (int n = 0; n < kPoints; ++n) {
          const double theta = deg_to_rad(1.0 + 88.0 * random.uniform());
          const double mv = kMoistureLow + (kMoistureHigh - kMoistureLow) * random.uniform();
          const double rms = kRmsLow_m;  // the roughness factor is closed form; the smoothest soil
          const double exact = coherent_reflectivity(band, pol, theta, mv, rms);
          const Expected interpolated = interpolated_reflectivity(nodes, band, pol, theta, mv, rms);
          const double error = std::abs(interpolated.value - exact);
          const double bound = reflectivity_interpolation_bound(band, pol, theta, mv, rms);
          worst_ratio = std::max(worst_ratio, error / std::max(bound, 1e-300));
          max_error = std::max(max_error, error / exact);
          max_bound = std::max(max_bound, bound / exact);
        }
        const std::string at = "coherent reflectivity " + tag(band, pol);
        log.at_most(at + ": max |I - f| / bound", worst_ratio, 1.0);
        log.at_most(at + ": max relative bound", max_bound, kReflectivityTargetRelative);
        log.note(at + ": max relative |I - f| " + format(max_error, 3) + " (reported)");
      }
    }
    log.is_true("road state inside the roughness axis", kRoadRms_m >= grid::kRoughnessMin_m);
    return log.finish();
  }

  // ======================================================================================
  // class_means_reference (reference): the frozen Delta against R1 under T
  // ======================================================================================

  int class_means_reference() {
    CheckLog log("terrain.physics_reference.class_means_reference");
    const DeltaTable delta;
    const Handbook handbook;
    for (const Band band : kAllBands) {
      for (const Pol pol : kAllPols) {
        const double change =
            std::abs(class_mean_db(delta, LandClass::bare_soil, band, pol, 40.0, false, 24) -
                     class_mean_db(delta, LandClass::bare_soil, band, pol, 40.0, false, 32));
        log.at_most("bare soil " + tag(band, pol) + " 40 deg: quadrature 24 vs 32 nodes (dB)",
                    change,
                    1e-6);
      }
    }
    for (const LandClass land_class : {LandClass::bare_soil,
                                       LandClass::grass,
                                       LandClass::crop,
                                       LandClass::shrub,
                                       LandClass::road}) {
      for (const Pol pol : kAllPols) {
        const auto& curve = handbook.curve(handbook_class(land_class), pol);
        double corrected = -1e300;
        double uncorrected = -1e300;
        for (const HandbookPoint& p : curve) {
          const double t = kToleranceBaseDb + p.error_db;
          const double with = class_mean_db(delta, land_class, Band::x, pol, p.theta_deg, true);
          const double without = class_mean_db(delta, land_class, Band::x, pol, p.theta_deg, false);
          const std::string at = std::string(class_name(land_class)) + " X " + pol_name(pol) + " " +
                                 format(p.theta_deg);
          log.near_abs(at + ": mean with Delta vs R1 (T)", with, p.sigma0_db, t);
          corrected = std::max(corrected, std::abs(with - p.sigma0_db) - t);
          uncorrected = std::max(uncorrected, std::abs(without - p.sigma0_db) - t);
        }
        const DeltaCoefficients c = delta.coefficients(land_class, Band::x, pol);
        const std::string at = std::string(class_name(land_class)) + " X " + pol_name(pol);
        log.near_abs(at + ": corrected max excess vs the calibration file",
                     corrected,
                     c.corrected_max_excess_db,
                     1e-3);
        log.near_abs(at + ": uncorrected max excess vs the calibration file (reported value)",
                     uncorrected,
                     c.uncorrected_max_excess_db,
                     1e-3);
      }
    }
    // Reported: C band means, HH - VV against R1, short_vegetation bracket.
    for (const LandClass land_class : {LandClass::bare_soil,
                                       LandClass::grass,
                                       LandClass::crop,
                                       LandClass::shrub,
                                       LandClass::road}) {
      std::string c_hh;
      std::string c_vv;
      std::string ratio;
      for (int i = 0; i < 9; ++i) {
        const double theta = 20.0 + 5.0 * i;
        c_hh += " " + format(class_mean_db(delta, land_class, Band::c, Pol::hh, theta), 4);
        c_vv += " " + format(class_mean_db(delta, land_class, Band::c, Pol::vv, theta), 4);
        ratio += " " + format(class_mean_db(delta, land_class, Band::x, Pol::hh, theta) -
                                  class_mean_db(delta, land_class, Band::x, Pol::vv, theta),
                              3);
      }
      log.note(std::string(class_name(land_class)) + " C HH 20..60:" + c_hh + " (reported)");
      log.note(std::string(class_name(land_class)) + " C VV 20..60:" + c_vv + " (reported)");
      log.note(std::string(class_name(land_class)) + " X HH - VV 20..60:" + ratio + " (reported)");
    }
    return log.finish();
  }

  // ======================================================================================
  // closed_canopy_reference (reference): the closed-canopy slab with the reference canopy terms
  // ======================================================================================

  int closed_canopy_reference() {
    CheckLog log("terrain.physics_reference.closed_canopy_reference");
    const Handbook handbook;
    for (const Template t : {Template::broadleaf, Template::conifer}) {
      for (const Band band : kAllBands) {
        for (const Pol pol : kAllPols) {
          const bool gated = !(t == Template::conifer && band == Band::c);
          const CanopyTerms terms = canopy_terms(handbook, t, band, pol);
          double excess = -1e300;
          for (int i = 0; i < 9; ++i) {
            const double theta_deg = 20.0 + 5.0 * i;
            double ref = kNaN;
            double error = 0.0;
            if (band == Band::x) {
              for (const HandbookPoint& p : handbook.curve("trees", pol)) {
                if (p.theta_deg == theta_deg) {
                  ref = p.sigma0_db;
                  error = p.error_db;
                }
              }
            } else {
              ref = kR4GammaDb + to_db(std::cos(deg_to_rad(theta_deg)));
              error = r4_error_db(pol);
            }
            if (std::isnan(ref)) continue;
            const double theta = deg_to_rad(theta_deg);
            const double ground = from_db(
                surface_db(Surface::ground, band, pol, theta, kNominalMoisture, kNominalRms_m));
            const double slab = to_db(closed_canopy(terms, crown_depth_m(t), theta, ground));
            const std::string at =
                std::string(template_name(t)) + " " + tag(band, pol) + " " + format(theta_deg);
            if (gated)
              log.near_abs(at + ": closed canopy vs reference (T)",
                           slab,
                           ref,
                           kToleranceBaseDb + error);
            excess = std::max(excess, std::abs(slab - ref) - (kToleranceBaseDb + error));
          }
          log.note(std::string(template_name(t)) + " " + tag(band, pol) + ": max excess " +
                   format(excess, 4) + " dB" + (gated ? "" : " (reported only)"));
        }
      }
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int()>> checks = {
      {"dielectric", dielectric},
      {"fresnel_o92", fresnel_o92},
      {"water_reference", water_reference},
      {"study_reproduction", study_reproduction},
      {"canopy_terms_reference", canopy_terms_reference},
      {"grid_resolution", grid_resolution},
      {"class_means_reference", class_means_reference},
      {"closed_canopy_reference", closed_canopy_reference},
  };
  if (argc != 2 || checks.count(argv[1]) == 0) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  try {
    return checks.at(argv[1])();
  } catch (const std::exception& error) {
    std::cerr << argv[1] << ": exception: " << error.what() << '\n';
    return 1;
  }
}

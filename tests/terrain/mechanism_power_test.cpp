// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// curf.terrain.clutter carrier power and its statistics: the ground power per class, the
// canopy transmissivity and gain, the closed canopy, the static speckle and the vegetation
// Doppler, against the FP64 sigma0 and mechanism references.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

#include "mechanism_checks.hpp"

namespace terrain_test::mechanism_checks {

  // ---- ground_power ----
  int ground_power() {
    CheckLog log("ground_power");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "ground_power")) return log.finish();
    const double a = 0.30, b = -0.20;
    const CraftedScene flat = plane_scene(-64.0, 0.25, 512, 0.0, 0.0);
    const CraftedScene tilted = plane_scene(-64.0, 0.25, 512, a, b);
    const Vec3 tx = tx_for(deg(40.0), 0.0, 5000.0);
    for (const double carrier : {9.65e9, 5.405e9}) {
      const std::string band = carrier > 8e9 ? "X" : "C";
      Setup setup;
      setup.timeline.carrier_hz = carrier;
      MechanismConfig config = whole_scene(flat);
      config.motion = false;
      Run run_flat, run_tilted;
      Series s_flat, s_tilted;
      const std::vector<Row> rows = static_rows(tx, 1, 1e-3, carrier);
      if (!run_flat.start(log,
                          runtime,
                          plugin,
                          directory("ground_power", band + "_flat"),
                          flat,
                          config,
                          setup) ||
          !run_flat.run(log, rows, 0, 0, s_flat) ||
          !run_tilted.start(log,
                            runtime,
                            plugin,
                            directory("ground_power", band + "_tilted"),
                            tilted,
                            config,
                            setup) ||
          !run_tilted.run(log, rows, 0, 0, s_tilted))
        continue;
      common_gates(log, s_flat, band + " flat");
      common_gates(log, s_tilted, band + " tilted");
      const PatchGrid grid = patch_grid(config, 0.25);
      // Per (scene, class, pol): mean of |S|^2 / (sigma0 A); per carrier: the exact ratios.
      std::array<std::array<std::array<double, 2>, 8>, 2> sum{}, count{};
      double moment1 = 0.0, moment2 = 0.0, n_moment = 0.0;
      double worst_ratio = 0.0, worst_pol = 0.0, worst_phase = 0.0;
      const double area_t = mref::slope_area(0.25, a, b);
      s_tilted.each(kGround, [&](const Carrier& ct) {
        const Carrier* cf = s_flat.find({ct.label.class_id, ct.label.instance_id});
        if (cf == nullptr) return;
        const std::int64_t p = ct.label.instance_id;
        const double x = grid.cx(p), y = grid.cy(p);
        const int land = stripe_class(-64.0, 128.0, y);
        const Vec3 pt{x, y, cell_value(tilted.elevation, tilted, x, y)};
        const Vec3 pf{x, y, 0.0};
        const double theta_t = mref::local_incidence(pt, tx, a, b);
        const double theta_f = mref::local_incidence(pf, tx, 0.0, 0.0);
        for (int pol = 0; pol < 2; ++pol) {
          const double sig_t = class_sigma0(land, carrier, pol, theta_t);
          const double sig_f = class_sigma0(land, carrier, pol, theta_f);
          const double xt = ct.power(0, pol) / (sig_t * area_t);
          const double xf = cf->power(0, pol) / (sig_f * 0.0625);
          sum[0][land][pol] += xf;
          count[0][land][pol] += 1.0;
          sum[1][land][pol] += xt;
          count[1][land][pol] += 1.0;
          if (pol == 0) {
            moment1 += xt;
            moment2 += xt * xt;
            n_moment += 1.0;
          }
          const double ratio =
              (ct.power(0, pol) / cf->power(0, pol)) / (sig_t * area_t / (sig_f * 0.0625));
          worst_ratio = std::max(worst_ratio, std::abs(ratio - 1.0));
        }
        const double pr =
            (ct.power(0, 0) / ct.power(0, 1)) /
            (class_sigma0(land, carrier, 0, theta_t) / class_sigma0(land, carrier, 1, theta_t));
        worst_pol = std::max(worst_pol, std::abs(pr - 1.0));
        worst_phase = std::max(worst_phase,
                               static_cast<double>(std::abs(
                                   std::arg(ct.amplitude[0][0] * std::conj(ct.amplitude[0][1])))));
      });
      log.at_most(band +
                      ": per-patch tilted/flat power against sigma0(theta_l) A / (sigma0(theta) "
                      "Delta^2) (rel)",
                  worst_ratio,
                  2.0 * kTableRel + 2.0 * kPowerFp32Rel);
      log.at_most(band + ": per-carrier HH/VV power against sigma0_hh / sigma0_vv (rel)",
                  worst_pol,
                  2.0 * kTableRel + 2.0 * kPowerFp32Rel);
      log.at_most(band + ": |arg S_hh S_vv*| (rad)", worst_phase, 1e-5);
      for (int scene = 0; scene < 2; ++scene) {
        for (int land = 0; land < 8; ++land) {
          for (int pol = 0; pol < 2; ++pol) {
            const double n = count[scene][land][pol];
            log.near_abs(band + (scene ? " tilted" : " flat") + " class " + std::to_string(land) +
                             (pol ? " VV" : " HH") + ": mean |S|^2 / (sigma0 A)",
                         n > 0 ? sum[scene][land][pol] / n : kNaN,
                         1.0,
                         4.0 / std::sqrt(std::max(n, 1.0)) + kTableRel + 1e-4);
          }
        }
      }
      const double m1 = moment1 / n_moment, m2 = moment2 / n_moment;
      log.near_abs(band + ": speckle second moment E[X^2]/E[X]^2 (exponential: 2)",
                   m2 / (m1 * m1),
                   2.0,
                   8.0 / std::sqrt(n_moment));
    }
    return finish(log, "ground_power");
  }

  // ---- canopy_transmissivity (Beer-Lambert through a uniform slab) ----
  int canopy_transmissivity() {
    CheckLog log("canopy_transmissivity");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "canopy_transmissivity")) return log.finish();
    const CraftedScene scene = slab_scene();
    const Vec3 tx = tx_for(deg(40.0), 0.0, 4000.0, {24.0, 0.0, 0.0});
    MechanismConfig config = whole_scene(scene);
    config.motion = false;
    MechanismConfig off_config = config;
    off_config.shadow = false;
    Run on_run, off_run;
    Series on, off;
    const std::vector<Row> rows = static_rows(tx, 1, 1e-3);
    if (!on_run.start(log,
                      runtime,
                      plugin,
                      directory("canopy_transmissivity", "on"),
                      scene,
                      config) ||
        !on_run.run(log, rows, 0, 0, on) ||
        !off_run.start(log,
                       runtime,
                       plugin,
                       directory("canopy_transmissivity", "off"),
                       scene,
                       off_config) ||
        !off_run.run(log, rows, 0, 0, off))
      return finish(log, "canopy_transmissivity");
    common_gates(log, on, "shadow on");
    const double kappa = kappa_of(kBroadleaf, 9.65e9);
    for (const int component : {kGround, kCanopy}) {
      const ChordStats stats =
          chord_check(on, off, {{scene.crowns(), kappa}}, tx, 20.0, 0.25, 1 << component);
      const std::string name = component == kGround ? "ground" : "canopy";
      log.at_least(name + " carriers checked", static_cast<double>(stats.checked), 1000.0);
      log.at_most(name + ": |-ln(Tr)/2 - kappa L| / (kappa x march bound)", stats.worst, 1.0);
      log.equal(name + ": carriers with no crown on the ray whose power changed",
                stats.clear_not_one,
                0);
      log.equal(name + ": Tr above 1", stats.above_one, 0);
    }
    return finish(log, "canopy_transmissivity");
  }

  // ---- canopy_gain: canopy power sigma_v V g, g at the patch's cell ----
  int canopy_gain() {
    CheckLog log("canopy_gain");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "canopy_gain")) return log.finish();
    const CraftedScene unit = slab_scene();
    // g constant over 1 m blocks (4 x 4 cells): 0.25 x 2^((bx + 3 by) mod 5), 0.25 to 4.
    constexpr double kBlock_m = 1.0;
    const auto block_gain = [&](double x, double y) {
      const int bx = static_cast<int>(std::floor((x - unit.grid.x0) / kBlock_m));
      const int by = static_cast<int>(std::floor((y - unit.grid.y0) / kBlock_m));
      return 0.25 * std::ldexp(1.0, (bx + 3 * by) % 5);
    };
    CraftedScene gained = unit;
    gained.for_cells([&](int, int, std::size_t c, double x, double y) {
      gained.canopy_gain[c] = static_cast<float>(block_gain(x, y));
    });
    const Vec3 tx = tx_for(deg(40.0), 0.0, 4000.0, {24.0, 0.0, 0.0});
    MechanismConfig config = whole_scene(unit);
    config.motion = false;
    Run unit_run, gained_run;
    Series unit_series, gained_series;
    const std::vector<Row> rows = static_rows(tx, 1, 1e-3);
    if (!unit_run.start(log, runtime, plugin, directory("canopy_gain", "unit"), unit, config) ||
        !unit_run.run(log, rows, 0, 0, unit_series) ||
        !gained_run
             .start(log, runtime, plugin, directory("canopy_gain", "gained"), gained, config) ||
        !gained_run.run(log, rows, 0, 0, gained_series))
      return finish(log, "canopy_gain");
    common_gates(log, gained_series, "canopy_gain");
    std::int64_t canopy_checked = 0, others_checked = 0, others_changed = 0, unpaired = 0;
    double worst = 0.0;
    for (const Carrier& c : gained_series.carriers) {
      const Carrier* o = unit_series.find({c.label.class_id, c.label.instance_id});
      if (o == nullptr) {
        ++unpaired;
        continue;
      }
      if (c.label.component() != kCanopy) {
        ++others_checked;
        others_changed +=
            c.power(0, 0) == o->power(0, 0) && c.power(0, 1) == o->power(0, 1) ? 0 : 1;
        continue;
      }
      // The dither keeps a carrier inside its patch cell; skip the block edges.
      const double fx = (c.position.x - unit.grid.x0) / kBlock_m;
      const double fy = (c.position.y - unit.grid.y0) / kBlock_m;
      if (std::abs(fx - std::round(fx)) < 1e-3 || std::abs(fy - std::round(fy)) < 1e-3) continue;
      if (!(o->power(0, 0) > 0.0) || !(o->power(0, 1) > 0.0)) continue;
      const double g = block_gain(c.position.x, c.position.y);
      for (int pol = 0; pol < 2; ++pol)
        worst = std::max(worst, std::abs(c.power(0, pol) / o->power(0, pol) / g - 1.0));
      ++canopy_checked;
    }
    log.equal("carriers without a pair in the g = 1 run", unpaired, 0);
    log.at_least("canopy carriers checked", static_cast<double>(canopy_checked), 1000.0);
    log.at_most("canopy: |power(g) / power(g = 1) / g - 1|", worst, 2.0 * kPowerFp32Rel);
    log.at_least("ground carriers checked", static_cast<double>(others_checked), 1000.0);
    log.equal("ground and trunk carriers whose power changed with canopy_gain", others_changed, 0);
    return finish(log, "canopy_gain");
  }

  // ---- closed_canopy ----
  int closed_canopy() {
    CheckLog log("closed_canopy");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "closed_canopy")) return log.finish();
    struct Forest {
      const char* name;
      std::uint8_t template_id;
      std::uint8_t land_class;
      float base;
      float trunk;
    };
    for (const Forest& f : {Forest{"broadleaf", kBroadleaf, kForestBroadleaf, 8.0F, 0.215F},
                            Forest{"conifer", kConifer, kForestConifer, 6.0F, 0.272F}}) {
      CraftedScene scene(-80.0, -20.0, 0.5, 320, 80);
      scene.set_class(f.land_class, [](double, double) { return true; });
      scene.set_canopy(f.template_id, f.base, 20.0F, [](double, double) { return true; });
      std::uint64_t id = 1;
      for (double x = -77.5; x < 80.0; x += 5.0)
        for (double y = -17.5; y < 20.0; y += 5.0)
          scene.add_tree(id++, x, y, f.template_id, 20.0F, f.base, f.trunk, 2.5F);
      MechanismConfig config;
      config.origin_m = {-40.0, -16.0};
      config.extent_m = {112.0, 32.0};
      // At the in-crown kappa the canopy power sits in the top of the crown, so 0.5 m patches
      // leave SE above the 0.01 power requirement (up to 0.013); 0.25 m patches (L / 2) give
      // 4x the carriers and halve SE.
      constexpr double kPatch_m = 0.25;
      config.patch_spacing_m = kPatch_m;
      config.motion = false;
      const double patch_area = kPatch_m * kPatch_m;
      const double area = 112.0 * 32.0;
      const mref::CrownCells crowns = scene.crowns();
      const double depth = 20.0 - f.base;
      for (const double carrier : {9.65e9, 5.405e9}) {
        const bool x_band = carrier > 8e9;
        const double k = 2.0 * terrain_test::kPi * carrier / kC;
        const double kappa = kappa_of(f.template_id, carrier);
        for (const double theta_deg : {25.0, 40.0, 55.0}) {
          const std::string name =
              std::string(f.name) + (x_band ? "_X_" : "_C_") + std::to_string(int(theta_deg));
          const Vec3 tx = tx_for(deg(theta_deg), 0.0, 10000.0, {16.0, 0.0, 0.0});
          Setup setup;
          setup.timeline.carrier_hz = carrier;
          Run run;
          Series series;
          if (!run.start(log,
                         runtime,
                         plugin,
                         directory("closed_canopy", name),
                         scene,
                         config,
                         setup) ||
              !run.run(log, static_rows(tx, 1, 1e-3, carrier), 0, 0, series))
            continue;
          common_gates(log, series, name);
          for (int pol = 0; pol < 2; ++pol) {
            const s0::CanopyTerms terms = canopy_terms(f.template_id, carrier, pol);
            double measured = 0.0, low = 0.0, high = 0.0, variance = 0.0, trunk_power = 0.0;
            std::int64_t trunks = 0;
            for (const Carrier& c : series.carriers) {
              Vec3 point = c.position;
              double mu = 0.0;
              if (c.label.component() == kGround) {
                mu = class_sigma0(f.land_class, carrier, pol, mref::incidence(c.position, tx)) *
                     patch_area;
              } else if (c.label.component() == kCanopy) {
                mu = terms.sigma_v_m2_per_m3 * patch_area * depth / config.canopy_layers;
              } else {
                const double theta_j = mref::incidence(c.position, tx);
                mu = mref::dihedral_rcs_pec(k, f.trunk / 2.0, f.base, theta_j) *
                     s0::coherent_reflectivity(band_of(carrier),
                                               pol_of(pol),
                                               theta_j,
                                               kNominalMoisture,
                                               kNominalRms);
                point.z += f.base / 2.0;
                ++trunks;
              }
              const mref::Ray ray = mref::ray_to(point, tx);
              const mref::Chord chord = mref::crown_chord(crowns, ray, 20.0);
              const double attenuation = std::exp(-2.0 * kappa * chord.path_m);
              const double bias =
                  std::exp(2.0 * kappa * mref::march_error_bound_m(chord, 0.25, ray.path_factor()));
              measured += c.power(0, pol);
              low += mu * attenuation;
              high += mu * attenuation * bias;
              if (c.label.component() == kTrunk) {
                trunk_power += mu * attenuation;
              } else {
                variance += mu * attenuation * mu * attenuation;
              }
            }
            const std::string what = name + (pol ? " VV" : " HH");
            const double se = std::sqrt(variance) / low;
            const double table = kTableRel + kReflectivityRel * trunk_power / low;
            log.at_most(what + ": power SE (power requirement <= 0.01)", se, 0.01);
            log.within(what + ": sum |S|^2 / sum of exact expectations",
                       measured / low,
                       1.0 - 4.0 * se - table,
                       high / low * (1.0 + 4.0 * se + table));
            // The closed-canopy slab closed form at the region center, against the measured sigma0.
            const double theta_c = mref::incidence({16.0, 0.0, 0.0}, tx);
            const double ground_c = class_sigma0(f.land_class, carrier, pol, theta_c);
            const double tg_density = static_cast<double>(trunks) / area *
                                      mref::dihedral_rcs_pec(k, f.trunk / 2.0, f.base, theta_c) *
                                      s0::coherent_reflectivity(band_of(carrier),
                                                                pol_of(pol),
                                                                theta_c,
                                                                kNominalMoisture,
                                                                kNominalRms);
            const s0::CanopyTerms reference_terms{terms.sigma_v_m2_per_m3, terms.kappa_np_per_m};
            const double slab =
                s0::closed_canopy(reference_terms, depth, theta_c, ground_c, tg_density);
            const double sigma = measured / area;
            const double theta_lo = mref::incidence({-40.0, 0.0, 0.0}, tx),
                         theta_hi = mref::incidence({72.0, 0.0, 0.0}, tx);
            const double spread =
                std::abs(s0::closed_canopy(reference_terms,
                                           depth,
                                           theta_lo,
                                           class_sigma0(f.land_class, carrier, pol, theta_lo),
                                           tg_density) -
                         s0::closed_canopy(reference_terms,
                                           depth,
                                           theta_hi,
                                           class_sigma0(f.land_class, carrier, pol, theta_hi),
                                           tg_density)) /
                slab;
            const double march = std::exp(2.0 * kappa * 0.25 / std::sin(theta_c)) - 1.0;
            // The closed-canopy gate is about the model; the measured value is an estimate, so its
            // 4 SE and the march bias bound are added to T (as sea clutter adds 4 SE to its table
            // tolerance).
            const double estimate_db = s0::to_db(1.0 + 4.0 * se + march);
            log.near_rel(what + ": measured sigma0 against the slab closed form",
                         sigma,
                         slab,
                         4.0 * se + table + march + spread);
            // Gate: against the handbook trees (X) or H99 (C broadleaf).
            if (x_band) {
              for (const s0::HandbookPoint& point : handbook().curve("trees", pol_of(pol))) {
                if (std::abs(point.theta_deg - theta_deg) > 1e-9) continue;
                log.near_abs(what + ": 10 log10 sigma0 against R1 trees (closed-canopy gate)",
                             s0::to_db(sigma),
                             point.sigma0_db,
                             s0::kToleranceBaseDb + point.error_db + estimate_db);
              }
            } else {
              const double reference = s0::kR4GammaDb + s0::to_db(std::cos(deg(theta_deg)));
              if (f.template_id == kBroadleaf) {
                log.near_abs(what + ": 10 log10 sigma0 against R4 (closed-canopy gate)",
                             s0::to_db(sigma),
                             reference,
                             s0::kToleranceBaseDb + s0::r4_error_db(pol_of(pol)) + estimate_db);
              } else {
                log.note(what + ": 10 log10 sigma0 " + format(s0::to_db(sigma)) + " dB, R4 " +
                         format(reference) + " dB (reported)");
              }
            }
          }
        }
      }
    }
    return finish(log, "closed_canopy");
  }

  // ---- static_speckle ----
  int static_speckle() {
    CheckLog log("static_speckle");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "static_speckle")) return log.finish();
    const double a = 0.3, b = -0.2;
    const CraftedScene scene = plane_scene(-16.0, 0.25, 128, a, b);
    const TestPlatform platform(tx_for(deg(40.0), 0.0, 3000.0), {0.0, 120.0, 0.0});
    std::vector<double> times;
    for (int n = 0; n < 32; ++n) times.push_back(0.001 + 0.01 * n);
    const std::vector<Row> rows = track_rows(platform, times, kTransmissionBase);
    MechanismConfig config = whole_scene(scene);
    Run run;
    Series series;
    if (!run.start(log, runtime, plugin, directory("static_speckle", "run"), scene, config) ||
        !run_chunks(log, run, rows, 16, series))
      return finish(log, "static_speckle");
    common_gates(log, series, "moving radar");
    const PatchGrid grid = patch_grid(config, 0.25);
    double worst_phase = 0.0, worst_power = 0.0;
    std::int64_t vegetated = 0, vegetated_moving = 0, checked = 0;
    series.each(kGround, [&](const Carrier& c) {
      const std::int64_t p = c.label.instance_id;
      const double x = grid.cx(p), y = grid.cy(p);
      const int land = stripe_class(-16.0, 32.0, y);
      if (land == kCrop || land == kShrub) {
        ++vegetated;
        double lo = 1e300, hi = 0.0;
        for (std::size_t n = 0; n < rows.size(); ++n) {
          lo = std::min(lo, c.power(n, 0));
          hi = std::max(hi, c.power(n, 0));
        }
        vegetated_moving += hi > 1.01 * lo;
        return;
      }
      ++checked;
      const Vec3 pt{x, y, cell_value(scene.elevation, scene, x, y)};
      for (int pol = 0; pol < 2; ++pol) {
        const double s_first =
            class_sigma0(land, 9.65e9, pol, mref::local_incidence(pt, rows[0].tx, a, b));
        for (std::size_t n = 1; n < rows.size(); ++n) {
          const std::complex<double> ratio =
              std::complex<double>(c.amplitude[n][pol]) / std::complex<double>(c.amplitude[0][pol]);
          worst_phase = std::max(worst_phase, std::abs(std::arg(ratio)));
          const double expected =
              class_sigma0(land, 9.65e9, pol, mref::local_incidence(pt, rows[n].tx, a, b)) /
              s_first;
          worst_power = std::max(worst_power, std::abs(std::norm(ratio) / expected - 1.0));
        }
      }
    });
    log.at_least("static-class carriers checked", static_cast<double>(checked), 1000.0);
    log.at_most("static classes: |arg(S(t_n) / S(t_0))| (rad), speckle fixed per patch",
                worst_phase,
                1e-5);
    log.at_most(
        "static classes: |S(t_n)/S(t_0)|^2 against sigma0(theta_l(t_n)) / sigma0(theta_l(t_0)) "
        "(rel)",
        worst_power,
        2.0 * kTableRel + 2.0 * kPowerFp32Rel);
    log.at_least("crop and shrub carriers whose power varies by > 1 % (motion applied)",
                 static_cast<double>(vegetated_moving),
                 0.9 * static_cast<double>(vegetated));
    return finish(log, "static_speckle");
  }

  // ---- vegetation_doppler ----
  int vegetation_doppler() {
    CheckLog log("vegetation_doppler");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "vegetation_doppler")) return log.finish();
    CraftedScene scene(-32.0, -16.0, 0.5, 128, 64);
    scene.set_class(kCrop, [](double x, double) { return x < 0.0; });
    scene.set_class(kForestBroadleaf, [](double x, double) { return x >= 8.0; });
    scene.set_canopy(kBroadleaf, 8.0F, 20.0F, [](double x, double) { return x >= 8.0; });
    scene.add_shrub(1, 4.0, 0.0);
    const Vec3 tx = tx_for(deg(40.0), 0.0, 3000.0);
    const double pri = 2e-3;
    const int pulses = 256;
    const std::vector<Row> rows = static_rows(tx, pulses, pri, 9.65e9, 0.01);
    Setup setup;
    setup.max_rows = 64;
    MechanismConfig config = whole_scene(scene);
    MechanismConfig off_config = config;
    off_config.motion = false;
    Run run, off_run;
    Series on, off;
    if (!run.start(log,
                   runtime,
                   plugin,
                   directory("vegetation_doppler", "on"),
                   scene,
                   config,
                   setup) ||
        !run_chunks(log, run, rows, 64, on) ||
        !off_run.start(log,
                       runtime,
                       plugin,
                       directory("vegetation_doppler", "off"),
                       scene,
                       off_config,
                       setup) ||
        !run_chunks(log, off_run, rows, 64, off))
      return finish(log, "vegetation_doppler");
    common_gates(log, on, "motion on");
    // Static classes: bitwise constant over every pulse.
    std::int64_t static_count = 0, static_moving = 0, off_moving = 0;
    for (const Carrier& c : on.carriers) {
      const bool vegetated = c.label.component() == kCanopy ||
                             (c.label.component() == kGround &&
                              (c.label.land_class() == kCrop || c.label.land_class() == kShrub));
      if (vegetated) continue;
      ++static_count;
      for (int n = 1; n < pulses; ++n)
        if (std::memcmp(&c.amplitude[n], &c.amplitude[0], sizeof(Pair)) != 0) {
          ++static_moving;
          break;
        }
    }
    for (const Carrier& c : off.carriers) {
      for (int n = 1; n < pulses; ++n)
        if (std::memcmp(&c.amplitude[n], &c.amplitude[0], sizeof(Pair)) != 0) {
          ++off_moving;
          break;
        }
    }
    log.at_least("static carriers (grass and forest ground)",
                 static_cast<double>(static_count),
                 1000.0);
    log.equal("static carriers that change over 256 pulses", static_moving, 0);
    log.equal("carriers that change with motion off", off_moving, 0);
    // Billingsley autocorrelation per group, jackknifed over kGroups = 64 patch groups (patch index
    // mod 64).
    constexpr int kGroups = 64;
    const double wind_mph = 4.0 / mref::kMetersPerSecondPerMph;
    const double beta = mref::billingsley_beta(wind_mph);
    const double ratio = mref::billingsley_ratio(wind_mph, 9.65);
    const double lambda = kC / 9.65e9;
    log.note("Billingsley at 4 m/s, 9.65 GHz: beta " + format(beta) + " (m/s)^-1, r " +
             format(ratio));
    for (const int group : {0, 1}) {
      const std::string name = group == 0 ? "crop ground" : "canopy";
      std::vector<const Carrier*> members;
      for (const Carrier& c : on.carriers) {
        if (group == 0 ? (c.label.component() == kGround && c.label.land_class() == kCrop)
                       : c.label.component() == kCanopy)
          members.push_back(&c);
      }
      log.at_least(name + " carriers", static_cast<double>(members.size()), 1000.0);
      const int lags = 64;
      // Per jackknife group: numerators per lag and the denominator.
      std::vector<std::vector<std::complex<double>>> num(
          kGroups,
          std::vector<std::complex<double>>(lags + 1));
      std::vector<double> den(kGroups, 0.0), den_off(kGroups, 0.0);
      for (std::size_t m = 0; m < members.size(); ++m) {
        const Carrier& c = *members[m];
        const std::size_t g = static_cast<std::size_t>(c.label.instance_id) % kGroups;
        for (int lag = 0; lag <= lags; ++lag) {
          std::complex<double> sum{0.0, 0.0};
          for (int n = 0; n + lag < pulses; ++n)
            sum += std::complex<double>(c.amplitude[n + lag][0]) *
                   std::conj(std::complex<double>(c.amplitude[n][0]));
          num[g][lag] += sum / static_cast<double>(pulses - lag);
        }
        const Carrier* o = off.find({c.label.class_id, c.label.instance_id});
        den_off[g] += o != nullptr ? o->power(0, 0) : 0.0;
      }
      for (int g = 0; g < kGroups; ++g) den[g] = num[g][0].real();
      const auto estimate = [&](int lag, int skip) {
        std::complex<double> n{0.0, 0.0};
        double d = 0.0;
        for (int g = 0; g < kGroups; ++g)
          if (g != skip) {
            n += num[g][lag];
            d += den[g];
          }
        return n / d;
      };
      const auto power_ratio = [&](int skip) {
        double a = 0.0, b = 0.0;
        for (int g = 0; g < kGroups; ++g)
          if (g != skip) {
            a += den[g];
            b += den_off[g];
          }
        return a / b;
      };
      const auto jackknife = [&](const std::function<double(int)>& f) {
        const double full = f(-1);
        double mean = 0.0;
        std::array<double, kGroups> values{};
        for (int g = 0; g < kGroups; ++g) mean += (values[g] = f(g)) / kGroups;
        double s = 0.0;
        for (int g = 0; g < kGroups; ++g) s += sq(values[g] - mean);
        return std::pair<double, double>{full, std::sqrt((kGroups - 1.0) / kGroups * s)};
      };
      const auto [power, power_se] = jackknife(power_ratio);
      log.near_abs(name + ": mean power with motion / without (E|m|^2 = 1)",
                   power,
                   1.0,
                   4.0 * power_se + 1e-3);
      double worst = 0.0, worst_se = 0.0;
      for (int lag = 1; lag <= lags; ++lag) {
        const double model = mref::billingsley_acf(lag * pri, lambda, ratio, beta);
        const auto [re, se_re] = jackknife([&](int skip) { return estimate(lag, skip).real(); });
        const auto [im, se_im] = jackknife([&](int skip) { return estimate(lag, skip).imag(); });
        worst = std::max({worst,
                          std::abs(re - model) / (5.0 * se_re + 0.002),
                          std::abs(im) / (5.0 * se_im + 0.002)});
        worst_se = std::max({worst_se, se_re, se_im});
        if (lag == 1 || lag == 8 || lag == 32 || lag == 64) {
          log.note(name + ": lag " + std::to_string(lag) + " acf " + format(re) + " model " +
                   format(model) + " SE " + format(se_re));
        }
      }
      log.at_most(name + ": largest |acf - Billingsley| / (5 SE + 0.002) over lags 1-64",
                  worst,
                  1.0);
      log.at_most(name + ": largest jackknife SE (power requirement)", worst_se, 0.01);
    }
    return finish(log, "vegetation_doppler");
  }

  // ---- motion_reference ----
  // motion_reference_epoch_gps_ns: absent, the vegetation motion clock starts at the collection
  // epoch, and the same epoch written explicitly gives the same carriers bit for bit; a
  // reference D later, with every transmission D later, gives the carriers of the reference run
  // bit for bit (a static transmitter, so only the motion clock reads the time); the same
  // transmissions D later without it give other vegetated carriers. The row times are exact
  // binary fractions of a second, so each row's whole-ns GPS time moves by exactly D. A
  // reference below 0 is refused when the model is created.
  int motion_reference() {
    CheckLog log("motion_reference");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "motion_reference")) return log.finish();
    CraftedScene scene(-32.0, -16.0, 0.5, 128, 64);
    scene.set_class(kCrop, [](double x, double) { return x < 0.0; });
    scene.set_class(kForestBroadleaf, [](double x, double) { return x >= 8.0; });
    scene.set_canopy(kBroadleaf, 8.0F, 20.0F, [](double x, double) { return x >= 8.0; });
    const Vec3 tx = tx_for(deg(40.0), 0.0, 3000.0);
    constexpr double pri_s = 1.0 / 512.0, shift_s = 0.25;
    constexpr std::int64_t shift_ns = 250000000;
    constexpr int pulses = 64;
    const std::vector<Row> early = static_rows(tx, pulses, pri_s, 9.65e9, 0.0);
    const std::vector<Row> late = static_rows(tx, pulses, pri_s, 9.65e9, shift_s);
    Setup setup;
    setup.max_rows = 64;
    const MechanismConfig absent = whole_scene(scene);
    MechanismConfig at_epoch = absent, shifted = absent;
    at_epoch.extra = "motion_reference_epoch_gps_ns: " + std::to_string(kBlockEpochNs) + "\n";
    shifted.extra =
        "motion_reference_epoch_gps_ns: " + std::to_string(kBlockEpochNs + shift_ns) + "\n";
    struct Case {
      const char* name;
      const MechanismConfig* config;
      const std::vector<Row>* rows;
    };
    const Case cases[] = {{"default", &absent, &early},
                          {"at_epoch", &at_epoch, &early},
                          {"shifted", &shifted, &late},
                          {"late_default", &absent, &late}};
    std::array<Run, 4> runs;
    std::array<Series, 4> series;
    for (std::size_t i = 0; i < 4; ++i)
      if (!runs[i].start(log,
                         runtime,
                         plugin,
                         directory("motion_reference", cases[i].name),
                         scene,
                         *cases[i].config,
                         setup) ||
          !run_chunks(log, runs[i], *cases[i].rows, 64, series[i]))
        return finish(log, "motion_reference");
    // Carriers of `b` whose amplitudes differ from `a`'s in any bit, and those absent from `b`.
    const auto differing = [](const Series& a, const Series& b, bool vegetated_only) {
      std::int64_t count = 0;
      for (const Carrier& c : a.carriers) {
        const bool vegetated = c.label.component() == kCanopy ||
                               (c.label.component() == kGround && c.label.land_class() == kCrop);
        if (vegetated_only && !vegetated) continue;
        const Carrier* other = b.find({c.label.class_id, c.label.instance_id});
        if (other == nullptr || other->amplitude.size() != c.amplitude.size() ||
            std::memcmp(other->amplitude.data(),
                        c.amplitude.data(),
                        c.amplitude.size() * sizeof(Pair)) != 0)
          ++count;
      }
      return count;
    };
    std::int64_t vegetated = 0;
    for (const Carrier& c : series[0].carriers)
      vegetated += c.label.component() == kCanopy ||
                   (c.label.component() == kGround && c.label.land_class() == kCrop);
    log.at_least("vegetated carriers", static_cast<double>(vegetated), 1000.0);
    log.equal("carriers",
              static_cast<std::int64_t>(series[1].carriers.size()),
              static_cast<std::int64_t>(series[0].carriers.size()));
    log.equal("carriers that differ: the collection epoch written against the default",
              differing(series[0], series[1], false),
              0);
    log.equal(
        "carriers that differ: a reference D later with the rows D later against the "
        "default",
        differing(series[0], series[2], false),
        0);
    log.at_least("vegetated carriers that differ: the rows D later without the reference",
                 static_cast<double>(differing(series[0], series[3], true)),
                 0.9 * static_cast<double>(vegetated));
    // A reference below 0 is refused when the model is created: a GPS time is at or above 0, so
    // every row time's difference from such a reference fits int64.
    {
      MechanismConfig negative = absent;
      negative.extra = "motion_reference_epoch_gps_ns: -1\n";
      Run run;
      const bool started = run.start(log,
                                     runtime,
                                     plugin,
                                     directory("motion_reference", "negative"),
                                     scene,
                                     negative,
                                     setup,
                                     true);
      log.is_true(
          "a reference below 0 is refused at create",
          !started && run.stage == "create" && !curf::is_ok(run.status) &&
              run.detail.find("motion_reference_epoch_gps_ns must be >= 0") != std::string::npos,
          run.stage + ": " + run.detail);
    }
    return finish(log, "motion_reference");
  }

}  // namespace terrain_test::mechanism_checks

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// curf.terrain.clutter geometry: tree and ridge shadows, canopy layover, the trunk-ground
// double bounce and the visibility knots, against the FP64 references.

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "mechanism_checks.hpp"

namespace terrain_test::mechanism_checks {

  // ---- tree_shadow ----
  int tree_shadow() {
    CheckLog log("tree_shadow");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "tree_shadow")) return log.finish();
    CraftedScene scene(-12.0, -10.0, 0.25, 224, 160);
    scene.add_cylinder_crown(0.0, 0.0, 3.0, kBroadleaf, 8.0F, 20.0F);
    scene.add_tree(1, 0.0, 0.0, kBroadleaf, 20.0F, 8.0F, 0.3F, 3.0F);
    scene.add_spheroid_crown(0.0, 20.0, 3.0, 14.0, 6.0, kBroadleaf);
    scene.add_tree(2, 0.0, 20.0, kBroadleaf, 20.0F, 8.0F, 0.3F, 3.0F);
    const Vec3 tx = tx_for(deg(40.0), 0.0, 6000.0, {10.0, 10.0, 0.0});
    MechanismConfig config = whole_scene(scene);
    config.motion = false;
    MechanismConfig off_config = config;
    off_config.shadow = false;
    Run on_run, off_run;
    Series on, off;
    const std::vector<Row> rows = static_rows(tx, 1, 1e-3);
    if (!on_run.start(log, runtime, plugin, directory("tree_shadow", "on"), scene, config) ||
        !on_run.run(log, rows, 0, 0, on) ||
        !off_run.start(log, runtime, plugin, directory("tree_shadow", "off"), scene, off_config) ||
        !off_run.run(log, rows, 0, 0, off))
      return finish(log, "tree_shadow");
    common_gates(log, on, "shadow on");
    // The cylinder alone (cells with y < 10) for the exact chord.
    mref::CrownCells cylinder = scene.crowns();
    for (int j = 0; j < scene.grid.ny; ++j)
      for (int i = 0; i < scene.grid.nx; ++i)
        if (scene.cy(j) > 10.0) cylinder.template_id[scene.index(i, j)] = mref::kNoTemplate;
    const double kappa = kappa_of(kBroadleaf, 9.65e9);
    const ChordStats stats =
        chord_check(on,
                    off,
                    {{cylinder, kappa}},
                    tx,
                    20.0,
                    0.25,
                    1 << kGround,
                    [](const Carrier& c) { return std::abs(c.position.y) <= 6.0; });
    log.at_least("ground carriers near the cylinder checked",
                 static_cast<double>(stats.checked),
                 1000.0);
    log.at_most("cylinder: |-ln(Tr)/2 - kappa L| / (kappa x march bound)", stats.worst, 1.0);
    log.equal("cylinder: carriers with no crown on the ray whose power changed",
              stats.clear_not_one,
              0);
    // Far edges along the rows through the stems.
    const auto far_edge = [&](double row_y) {
      double far = -1e9;
      on.each(kGround, [&](const Carrier& c) {
        if (std::abs(c.position.y - row_y) > 0.13 || c.position.x <= 0.0) return;
        const Carrier* o = off.find({c.label.class_id, c.label.instance_id});
        if (o != nullptr && transmissivity(c, *o, 0) < kTrSwitch) far = std::max(far, c.position.x);
      });
      return far;
    };
    const double theta_cyl = mref::incidence({20.0 * std::tan(deg(40.0)) + 3.0, 0.125, 0.0}, tx);
    log.near_abs("cylinder shadow far edge from the stem: h tan(theta) + R (m)",
                 far_edge(0.125),
                 mref::cylinder_shadow_far_edge(20.0, 3.0, theta_cyl),
                 0.125 + 0.25 / std::sqrt(2.0) + 0.125 + 0.05);
    const double theta_sph = mref::incidence({17.6, 20.125, 0.0}, tx);
    log.near_abs("spheroid shadow far edge from the stem: z0 tan + sqrt(R^2 + c^2 tan^2) (m)",
                 far_edge(20.125),
                 mref::spheroid_shadow_far_edge(14.0, 3.0, 6.0, theta_sph),
                 0.25 + 0.5 + 0.25);
    return finish(log, "tree_shadow");
  }

  // ---- ridge_shadow ----
  int ridge_shadow() {
    CheckLog log("ridge_shadow");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "ridge_shadow")) return log.finish();
    mref::Profile profile;
    profile.x = {-40.0, 0.0, 20.0};
    profile.z = {0.0, 30.0, 0.0};
    CraftedScene scene(-48.125, -8.0, 0.25, 512, 64);
    scene.set_elevation([&](double x, double) { return profile.at(x); });
    scene.add_shrub(1, -48.0, -7.9);
    const Vec3 tx = tx_for(deg(60.0), 0.0, 8000.0, {0.0, 0.0, 30.0});
    MechanismConfig config = whole_scene(scene);
    config.motion = false;
    MechanismConfig off_config = config;
    off_config.shadow = false;
    Run on_run, off_run;
    Series on, off;
    const std::vector<Row> rows = static_rows(tx, 1, 1e-3);
    if (!on_run.start(log, runtime, plugin, directory("ridge_shadow", "on"), scene, config) ||
        !on_run.run(log, rows, 0, 0, on) ||
        !off_run.start(log, runtime, plugin, directory("ridge_shadow", "off"), scene, off_config) ||
        !off_run.run(log, rows, 0, 0, off))
      return finish(log, "ridge_shadow");
    common_gates(log, on, "shadow on");
    std::int64_t back_facing = 0, back_wrong = 0, visible = 0, visible_wrong = 0, blocked = 0,
                 blocked_wrong = 0;
    double row_far = -1e9;
    const double x_end = scene.x1(), y0 = scene.grid.y0, y_end = scene.y1();
    on.each(kGround, [&](const Carrier& c) {
      const Carrier* o = off.find({c.label.class_id, c.label.instance_id});
      if (o == nullptr) return;
      if (!(o->power(0, 0) > 0.0)) {
        ++back_facing;
        back_wrong += c.power(0, 0) != 0.0;
        return;
      }
      const mref::Ray ray = mref::ray_to(c.position, tx);
      // The march ends at the scene edge or above the highest surface (30 m).
      double s_end = (30.0 - c.position.z) / ray.m;
      if (ray.ux < 0) s_end = std::min(s_end, (scene.grid.x0 - c.position.x) / ray.ux);
      if (ray.ux > 0) s_end = std::min(s_end, (x_end - c.position.x) / ray.ux);
      if (ray.uy < 0) s_end = std::min(s_end, (y0 - c.position.y) / ray.uy);
      if (ray.uy > 0) s_end = std::min(s_end, (y_end - c.position.y) / ray.uy);
      const double clearance = mref::ridge_clearance(profile, ray, std::max(s_end, 1e-6));
      const double band = kEpsilonMax_m + (1.5 * std::abs(ray.ux) + ray.m) * 0.25 / 4.0 + 1e-3;
      if (clearance > 1e-3) {
        ++visible;
        visible_wrong += c.power(0, 0) != o->power(0, 0);
      } else if (clearance < -band) {
        ++blocked;
        blocked_wrong += c.power(0, 0) != 0.0;
      }
      if (std::abs(c.position.y - 0.125) < 0.13 && c.position.x > 20.0 && c.power(0, 0) == 0.0) {
        row_far = std::max(row_far, c.position.x);
      }
    });
    log.at_least("back-facing carriers (back slope)", static_cast<double>(back_facing), 100.0);
    log.equal("back-facing carriers with power", back_wrong, 0);
    log.at_least("carriers clearly visible", static_cast<double>(visible), 1000.0);
    log.equal("clearly visible carriers whose power changed (Tr != 1)", visible_wrong, 0);
    log.at_least("carriers clearly blocked", static_cast<double>(blocked), 100.0);
    log.equal("clearly blocked carriers with power (Tr != 0)", blocked_wrong, 0);
    const double length = mref::ridge_shadow_length({0.0, 0.125, 30.0}, tx, 0.0);
    const double band = kEpsilonMax_m + (1.5 + 0.6) * 0.0625 + 1e-3;
    log.near_abs("ridge shadow length from the crest: H tan(theta) (m)",
                 row_far,
                 length,
                 0.25 + band * length / 30.0 + 0.01);
    return finish(log, "ridge_shadow");
  }

  // ---- layover (canopy carriers at true heights; the canopy dither) ----
  int layover() {
    CheckLog log("layover");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "layover")) return log.finish();
    const CraftedScene scene = slab_scene();
    const double theta = deg(40.0);
    const Vec3 tx = tx_for(theta, 0.0, 4000.0, {24.0, 0.0, 0.0});
    for (const int layers : {2, 4}) {
      MechanismConfig config = whole_scene(scene);
      config.canopy_layers = layers;
      config.motion = false;
      Run run;
      Series series;
      if (!run.start(log,
                     runtime,
                     plugin,
                     directory("layover", std::to_string(layers)),
                     scene,
                     config) ||
          !run.run(log, static_rows(tx, 1, 1e-3), 0, 0, series))
        continue;
      const PatchGrid grid = patch_grid(config, 0.25);
      const double t = 12.0 / layers;
      std::vector<std::array<double, 4>> quarters_z(layers, {0, 0, 0, 0});
      std::array<double, 4> quarters_x{}, quarters_y{};
      std::vector<double> mean_h(layers, 0.0), n_layer(layers, 0.0);
      double residual = 0.0, variance = 0.0, n = 0.0, exact_mean = 0.0, first_order = 0.0;
      bool in_slab = true;
      series.each(kCanopy, [&](const Carrier& c) {
        const int j = c.label.layer();
        const std::int64_t p = c.label.instance_id;
        const double gx = grid.cx(p), gy = grid.cy(p);
        const double h = c.position.z;
        in_slab = in_slab && j < layers && h >= 8.0 + j * t - 1e-4 &&
                  h <= 8.0 + (j + 1) * t + 1e-4 && std::abs(c.position.x - gx) <= 0.125 + 1e-4 &&
                  std::abs(c.position.y - gy) <= 0.125 + 1e-4;
        if (j >= layers) return;
        const double u = std::clamp((h - 8.0 - j * t) / t, 0.0, 0.999999);
        quarters_z[j][static_cast<int>(u * 4)] += 1.0;
        quarters_x[std::clamp(static_cast<int>((c.position.x - gx + 0.125) / 0.0625), 0, 3)] += 1.0;
        quarters_y[std::clamp(static_cast<int>((c.position.y - gy + 0.125) / 0.0625), 0, 3)] += 1.0;
        mean_h[j] += h;
        n_layer[j] += 1.0;
        // Slant-range offset from the ground point of the same patch, against its expectation
        // over the dither box (3-D Gauss-Legendre).
        const Vec3 g{gx, gy, 0.0};
        const double dr = norm(c.position - tx) - norm(g - tx);
        static constexpr std::array<double, 3> nodes{-0.7745966692414834, 0.0, 0.7745966692414834};
        static constexpr std::array<double, 3> weights{5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0};
        double expect = 0.0, expect2 = 0.0;
        for (int a = 0; a < 3; ++a)
          for (int b = 0; b < 3; ++b)
            for (int d = 0; d < 3; ++d) {
              const Vec3 q{gx + 0.125 * nodes[a],
                           gy + 0.125 * nodes[b],
                           8.0 + (j + 0.5) * t + 0.5 * t * nodes[d]};
              const double w = weights[a] * weights[b] * weights[d] / 8.0;
              const double v = norm(q - tx) - norm(g - tx);
              expect += w * v;
              expect2 += w * v * v;
            }
        residual += dr - expect;
        variance += expect2 - expect * expect;
        exact_mean += expect;
        first_order += -(8.0 + (j + 0.5) * t) * std::cos(mref::incidence(g, tx));
        n += 1.0;
      });
      const std::string tag = std::to_string(layers) + " layers: ";
      log.is_true(tag + "every canopy carrier inside its layer slab and patch cell", in_slab);
      for (int j = 0; j < layers; ++j) {
        for (int q = 0; q < 4; ++q) {
          log.near_abs(tag + "layer " + std::to_string(j) + " height quarter " + std::to_string(q) +
                           " fraction",
                       quarters_z[j][q] / n_layer[j],
                       0.25,
                       4.0 * std::sqrt(0.1875 / n_layer[j]));
        }
        log.near_abs(tag + "layer " + std::to_string(j) + " mean height (m)",
                     mean_h[j] / n_layer[j],
                     8.0 + (j + 0.5) * t,
                     4.0 * t / std::sqrt(12.0 * n_layer[j]) + 1e-5);
      }
      for (int q = 0; q < 4; ++q) {
        log.near_abs(tag + "x quarter " + std::to_string(q) + " fraction",
                     quarters_x[q] / n,
                     0.25,
                     4.0 * std::sqrt(0.1875 / n));
        log.near_abs(tag + "y quarter " + std::to_string(q) + " fraction",
                     quarters_y[q] / n,
                     0.25,
                     4.0 * std::sqrt(0.1875 / n));
      }
      const double se = std::sqrt(variance) / n;
      log.near_abs(tag + "mean slant offset from the cell's ground point minus its expectation (m)",
                   residual / n,
                   0.0,
                   4.0 * se + 1e-5);
      // Layover in ground range: -dr / sin(theta) = h cot(theta) to first order.
      const double measured = -(residual + exact_mean) / n / std::sin(theta);
      const double closed = -first_order / n / std::sin(theta);
      log.near_abs(tag + "layover displacement toward the radar: mean h cot(theta) (m)",
                   measured,
                   closed,
                   (4.0 * se + std::abs(exact_mean - first_order) / n) / std::sin(theta) + 1e-5);
    }
    return finish(log, "layover");
  }

  // ---- trunk_ground ----

  namespace {

    // The surface's slope rule at (x, y): bilinear interpolation of the cell-centered central
    // differences (one-sided on the border), FP64 from the stored f32 elevation.
    std::array<double, 2> surface_slope(const CraftedScene& scene, double x, double y) {
      const LayerGrid& g = scene.grid;
      const auto h = [&](int i, int j) {
        return static_cast<double>(scene.elevation[scene.index(i, j)]);
      };
      const auto gradient = [&](int i, int j, int axis) {
        if (axis == 0) {
          const int il = std::max(i - 1, 0), ih = std::min(i + 1, g.nx - 1);
          return (h(ih, j) - h(il, j)) / (static_cast<double>(ih - il) * g.spacing);
        }
        const int jl = std::max(j - 1, 0), jh = std::min(j + 1, g.ny - 1);
        return (h(i, jh) - h(i, jl)) / (static_cast<double>(jh - jl) * g.spacing);
      };
      const double u = std::clamp((x - g.x0) / g.spacing - 0.5, 0.0, g.nx - 1.0);
      const double v = std::clamp((y - g.y0) / g.spacing - 0.5, 0.0, g.ny - 1.0);
      const int i0 = std::min(static_cast<int>(std::floor(u)), g.nx - 2);
      const int j0 = std::min(static_cast<int>(std::floor(v)), g.ny - 2);
      const double t = u - i0, w = v - j0;
      std::array<double, 2> out{};
      for (int axis = 0; axis < 2; ++axis)
        out[axis] =
            (1 - t) * (1 - w) * gradient(i0, j0, axis) + t * (1 - w) * gradient(i0 + 1, j0, axis) +
            (1 - t) * w * gradient(i0, j0 + 1, axis) + t * w * gradient(i0 + 1, j0 + 1, axis);
      return out;
    }

    // The trunk-ground RCS: 4 k a h_b^2 sqrt(|w|^2 - (u.w)^2) sinc^2(k h_b u.w) Gamma_p(theta_l),
    // with n from the surface slope at the stem, u from the instance lean, w the projection of the
    // direction to the TX on the ground plane. `peak` drops the sinc^2 (the tolerance's scale).
    struct TrunkExpectation {
      double power = 0.0;
      double peak = 0.0;
      double argument = 0.0;  // k h_b u.w
    };
    TrunkExpectation trunk_expectation(const CraftedScene& scene,
                                       const InstanceRow& tree,
                                       const Vec3& tx,
                                       double carrier_hz,
                                       int pol) {
      const double k = 2.0 * terrain_test::kPi * carrier_hz / kC;
      const auto slope = surface_slope(scene, tree.x, tree.y);
      const Vec3 n = mref::ground_normal(slope[0], slope[1]);
      const Vec3 u = mref::stem_axis(tree.lean, tree.lean_azimuth);
      const Vec3 junction{tree.x, tree.y, tree.ground};
      const mref::DihedralGeometry g = mref::dihedral_geometry(junction, tx, n, u);
      const double theta_l = std::acos(std::clamp(g.cos_local, -1.0, 1.0));
      const float mv = static_cast<float>(cell_value(scene.soil_moisture, scene, tree.x, tree.y));
      const float s = static_cast<float>(cell_value(scene.soil_rms, scene, tree.x, tree.y));
      const double gamma =
          s0::coherent_reflectivity(band_of(carrier_hz), pol_of(pol), theta_l, mv, s);
      const double a = tree.trunk / 2.0, length = tree.base;
      TrunkExpectation e;
      e.power = mref::dihedral_rcs_tilted(k, a, length, junction, tx, n, u) * gamma;
      e.peak = 4.0 * k * a * length * length * g.across * gamma;
      e.argument = k * length * g.along;
      return e;
    }

    // Absolute error allowed in u.w from FP32 inputs and products; the sinc^2 slope is <= 1, so
    // the power may differ by k h_b x this x peak in addition to (refl + fp) x expected.
    constexpr double kTiltDotAbs = 2e-6;

  }  // namespace

  int trunk_ground() {
    CheckLog log("trunk_ground");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "trunk_ground")) return log.finish();
    CraftedScene scene(-32.0, -16.0, 0.25, 256, 128);
    scene.for_cells([&](int, int, std::size_t c, double x, double y) {
      scene.soil_moisture[c] = x < -10.0 ? 0.12F : (x < 10.0 ? 0.20F : 0.28F);
      scene.soil_rms[c] = y < 0.0 ? 0.003F : 0.008F;
    });
    std::uint64_t id = 1;
    for (const double x : {-20.0, 0.0, 20.0}) {
      for (const double y : {-8.0, 8.0}) {
        const int k = static_cast<int>(id - 1);
        const std::uint8_t t = k % 2 == 0 ? kBroadleaf : kConifer;
        const float base = 4.0F + k;
        scene.add_cylinder_crown(x, y, 2.0, t, base, base + 8.0F);
        scene.add_tree(id++, x, y, t, base + 8.0F, base, 0.15F + 0.05F * k, 2.0F);
      }
    }
    std::vector<std::pair<mref::CrownCells, double>> crowns_x, crowns_c;
    for (const std::uint8_t t : {kBroadleaf, kConifer}) {
      crowns_x.push_back({scene.crowns({t}), kappa_of(t, 9.65e9)});
      crowns_c.push_back({scene.crowns({t}), kappa_of(t, 5.405e9)});
    }
    for (const double carrier : {9.65e9, 5.405e9}) {
      for (const double theta_deg : {30.0, 50.0}) {
        const std::string name =
            std::string(carrier > 8e9 ? "X_" : "C_") + std::to_string(int(theta_deg));
        const Vec3 tx = tx_for(deg(theta_deg), 0.0, 3000.0);
        Setup setup;
        setup.timeline.carrier_hz = carrier;
        MechanismConfig config = whole_scene(scene);
        MechanismConfig off_config = config;
        off_config.shadow = false;
        Run on_run, off_run;
        Series on, off;
        const std::vector<Row> rows = static_rows(tx, 4, 1e-3, carrier);
        if (!off_run.start(log,
                           runtime,
                           plugin,
                           directory("trunk_ground", name + "_off"),
                           scene,
                           off_config,
                           setup) ||
            !off_run.run(log, rows, 0, 0, off) ||
            !on_run.start(log,
                          runtime,
                          plugin,
                          directory("trunk_ground", name + "_on"),
                          scene,
                          config,
                          setup) ||
            !on_run.run(log, rows, 0, 0, on))
          continue;
        common_gates(log, off, name);
        double worst_power = 0.0, worst_phase = 0.0;
        bool static_rows_equal = true;
        std::int64_t trunks = 0;
        for (const InstanceRow& tree : scene.instances) {
          const Carrier* c =
              off.find({trunk_class_id(tree.template_id), static_cast<std::int64_t>(tree.id)});
          if (c == nullptr) {
            log.is_true(name + ": trunk of tree " + std::to_string(tree.id) + " present", false);
            continue;
          }
          ++trunks;
          // Flat ground and upright stems: u.w = 0 exactly, so the tilted form reduces to
          // 4 k a h_b^2 sin(theta) Gamma_p and the tolerance stays refl + fp.
          for (int pol = 0; pol < 2; ++pol) {
            const TrunkExpectation e = trunk_expectation(scene, tree, tx, carrier, pol);
            worst_power = std::max(worst_power, std::abs(c->power(0, pol) / e.power - 1.0));
          }
          worst_phase = std::max(
              worst_phase,
              std::abs(wrap_angle(std::arg(c->amplitude[0][0] * std::conj(c->amplitude[0][1])) -
                                  terrain_test::kPi)));
          for (std::size_t r = 1; r < 4; ++r)
            static_rows_equal = static_rows_equal &&
                                std::memcmp(&c->amplitude[r], &c->amplitude[0], sizeof(Pair)) == 0;
        }
        log.equal(name + ": trunk carriers", trunks, 6);
        log.at_most(name + ": |S_pp|^2 against 4 k a h_b^2 sin(theta) Gamma_p (rel)",
                    worst_power,
                    kReflectivityRel + kPowerFp32Rel);
        log.at_most(name + ": |arg(S_hh S_vv*) - pi| (rad)", worst_phase, 1e-4);
        log.is_true(
            name + ": trunk amplitudes bitwise equal over 4 pulses (static radar, motion on)",
            static_rows_equal);
        const ChordStats stats =
            chord_check(on,
                        off,
                        carrier > 8e9 ? crowns_x : crowns_c,
                        tx,
                        scene.max_surface(),
                        0.25,
                        1 << kTrunk,
                        nullptr,
                        [&](const Carrier& c) {
                          for (const InstanceRow& tree : scene.instances)
                            if (static_cast<std::int64_t>(tree.id) == c.label.instance_id)
                              return Vec3{tree.x, tree.y, tree.ground + tree.base / 2.0};
                          return c.position;
                        });
        log.equal(name + ": trunks checked against the crown path from mid-trunk",
                  stats.checked,
                  6);
        log.at_most(name + ": trunk |-ln(Tr)/2 - sum kappa L| / march bound", stats.worst, 1.0);
        log.equal(name + ": trunks with no crown on the ray whose power changed",
                  stats.clear_not_one,
                  0);
      }
    }
    // The off-specular length factor on a tilted plane (z = 0.12 x - 0.05 y,
    // facing the radar at -x) with six stems at cell centers, tilted from the ground normal n:
    // upright (vertical, about 7.4 deg from n: deep in the sidelobes), along n (factor 1), 4 deg
    // across the plane of incidence (factor 1), and in the plane at k h_b u.w = pi/2, -1.0 and
    // 2.6. No crowns; shadow off (Tr = 1). The leans are set per band and incidence from the
    // stem's own direction to the TX.
    constexpr double kSlopeX = 0.12, kSlopeY = -0.05;
    for (const double carrier : {9.65e9, 5.405e9}) {
      for (const double theta_deg : {30.0, 50.0}) {
        const std::string name =
            std::string(carrier > 8e9 ? "tilt_X_" : "tilt_C_") + std::to_string(int(theta_deg));
        const Vec3 tx = tx_for(deg(theta_deg), 0.0, 3000.0);
        const double k = 2.0 * terrain_test::kPi * carrier / kC;
        CraftedScene tilted(-16.0, -16.0, 0.25, 128, 128);
        tilted.set_elevation([&](double x, double y) { return kSlopeX * x + kSlopeY * y; });
        tilted.for_cells(
            [&](int, int, std::size_t c, double, double) { tilted.soil_rms[c] = 0.003F; });
        const Vec3 n = mref::ground_normal(kSlopeX, kSlopeY);
        enum Kind { kUpright, kNormal, kAcross, kHalfPi, kMinusOne, kSidelobe };
        const std::array<Kind, 6> kinds{kUpright, kNormal, kAcross, kHalfPi, kMinusOne, kSidelobe};
        std::uint64_t id = 1;
        for (std::size_t m = 0; m < kinds.size(); ++m) {
          const double x = -8.125 + 8.0 * static_cast<double>(m % 3);  // cell centers
          const double y = m < 3 ? -6.125 : 6.125;
          const std::uint8_t t = m % 2 == 0 ? kBroadleaf : kConifer;
          const float base = 6.0F;
          tilted.add_tree(id, x, y, t, base + 8.0F, base, 0.30F, 2.0F);
          InstanceRow& tree = tilted.instances.back();
          const Vec3 junction{x, y, tree.ground};
          const mref::DihedralGeometry g0 = mref::dihedral_geometry(junction, tx, n, n);
          const double sin_local = std::sqrt(std::max(1.0 - g0.cos_local * g0.cos_local, 0.0));
          const auto in_plane = [&](double argument) {
            return mref::tilted_axis(junction,
                                     tx,
                                     n,
                                     std::asin(argument / (k * base * sin_local)),
                                     true);
          };
          Vec3 u{0.0, 0.0, 1.0};
          switch (kinds[m]) {
            case kUpright:
              break;
            case kNormal:
              u = n;
              break;
            case kAcross:
              u = mref::tilted_axis(junction, tx, n, deg(4.0), false);
              break;
            case kHalfPi:
              u = in_plane(0.5 * terrain_test::kPi);
              break;
            case kMinusOne:
              u = in_plane(-1.0);
              break;
            case kSidelobe:
              u = in_plane(2.6);
              break;
          }
          tree.lean = static_cast<float>(std::atan2(std::hypot(u.x, u.y), u.z));
          tree.lean_azimuth = static_cast<float>(std::atan2(u.y, u.x));
          ++id;
        }
        Setup setup;
        setup.timeline.carrier_hz = carrier;
        MechanismConfig config = whole_scene(tilted);
        config.shadow = false;
        Run run;
        Series series;
        if (!run.start(log,
                       runtime,
                       plugin,
                       directory("trunk_ground", name),
                       tilted,
                       config,
                       setup) ||
            !run.run(log, static_rows(tx, 1, 1e-3, carrier), 0, 0, series))
          continue;
        common_gates(log, series, name);
        std::int64_t trunks = 0;
        double worst = 0.0, worst_phase = 0.0;
        std::array<std::array<double, 2>, 6> factor{}, measured_factor{};
        for (std::size_t m = 0; m < tilted.instances.size(); ++m) {
          const InstanceRow& tree = tilted.instances[m];
          const Carrier* c =
              series.find({trunk_class_id(tree.template_id), static_cast<std::int64_t>(tree.id)});
          if (c == nullptr) {
            log.is_true(name + ": trunk of tree " + std::to_string(tree.id) + " present", false);
            continue;
          }
          ++trunks;
          for (int pol = 0; pol < 2; ++pol) {
            const TrunkExpectation e = trunk_expectation(tilted, tree, tx, carrier, pol);
            const double allowed =
                (kReflectivityRel + kPowerFp32Rel) * e.power + kTiltDotAbs * k * tree.base * e.peak;
            worst = std::max(worst, std::abs(c->power(0, pol) - e.power) / allowed);
            factor[m][static_cast<std::size_t>(pol)] = e.power / e.peak;
            measured_factor[m][static_cast<std::size_t>(pol)] = c->power(0, pol) / e.peak;
          }
          worst_phase = std::max(
              worst_phase,
              std::abs(wrap_angle(std::arg(c->amplitude[0][0] * std::conj(c->amplitude[0][1])) -
                                  terrain_test::kPi)));
        }
        log.equal(name + ": trunk carriers", trunks, 6);
        log.at_most(name +
                        ": |S_pp|^2 against 4 k a h_b^2 sqrt(|w|^2 - (u.w)^2) sinc^2(k h_b u.w) "
                        "Gamma_p(theta_l), "
                        "error / ((refl + fp) expected + k h_b 2e-6 peak)",
                    worst,
                    1.0);
        log.at_most(name + ": |arg(S_hh S_vv*) - pi| (rad)", worst_phase, 1e-4);
        // The factor is observable: the reference values span 1 to < 1e-2 (logged per stem).
        for (std::size_t m = 0; m < 6; ++m)
          log.note(name + ": stem " + std::to_string(m + 1) + " factor VV measured " +
                   terrain_test::format(measured_factor[m][1], 5) + ", expected " +
                   terrain_test::format(factor[m][1], 5));
        log.at_most(name + ": upright stem on the slope: expected factor",
                    factor[kUpright][1],
                    1e-2);
        log.at_least(name + ": stem along the normal: expected factor",
                     factor[kNormal][1],
                     1.0 - 1e-6);
        log.at_least(name + ": stem across the plane: expected factor",
                     factor[kAcross][1],
                     1.0 - 1e-6);
        // The stem was placed at x = pi/2 in FP64; the reference uses the stored f32 lean and
        // elevation, which move x by up to k h_b x tilt (frozen term). At pi/2,
        // |d ln sinc^2/dx| = 2 |cot x - 1/x| = 4/pi, so the relative bound is k h_b tilt 4/pi.
        log.near_rel(name + ": x = pi/2 stem: expected factor 4/pi^2 (f32 inputs)",
                     factor[kHalfPi][1],
                     4.0 / (terrain_test::kPi * terrain_test::kPi),
                     k * tilted.instances[kHalfPi].base * kTiltDotAbs * 4.0 / terrain_test::kPi);
      }
    }
    return finish(log, "trunk_ground");
  }

  // ---- visibility_knots ----
  int visibility_knots() {
    CheckLog log("visibility_knots");
    Runtime runtime;
    PluginModels plugin;
    if (!begin(log, runtime, plugin, "visibility_knots")) return log.finish();
    CraftedScene scene(-8.0, -16.0, 0.25, 160, 128);
    std::uint64_t id = 1;
    for (const double y : {-6.0, 0.0, 6.0}) {
      scene.add_cylinder_crown(0.0, y, 2.5, kBroadleaf, 8.0F, 20.0F);
      scene.add_tree(id++, 0.0, y, kBroadleaf, 20.0F, 8.0F, 0.25F, 2.5F);
    }
    MechanismConfig config;
    config.origin_m = {-4.0, -10.0};
    config.extent_m = {28.0, 20.0};
    config.patch_spacing_m = 0.25;
    config.motion = false;
    const Vec3 start{-600.0, -24.0, 600.0}, velocity{0.0, 120.0, 0.0};
    const TestPlatform platform(start, velocity);
    const double pri = 1e-3;
    const int pulses = 400;
    std::vector<double> pulse_times, union_times;
    for (int n = 0; n < pulses; ++n) pulse_times.push_back(0.0003 + pri * n);
    const std::int64_t tau_knot = 20000000;
    std::vector<double> knot_times;
    for (int k = 0; k <= 20; ++k) knot_times.push_back(k * 0.02);
    union_times = pulse_times;
    union_times.insert(union_times.end(), knot_times.begin(), knot_times.end());
    std::sort(union_times.begin(), union_times.end());
    const std::vector<Row> pulse_rows = track_rows(platform, pulse_times, kTransmissionBase);
    const std::vector<Row> union_rows = track_rows(platform, union_times, 7000000);
    std::map<double, std::size_t> union_index;
    for (std::size_t r = 0; r < union_times.size(); ++r) union_index[union_times[r]] = r;

    Setup setup;
    setup.max_rows = 25;
    setup.platform = {start, velocity};
    setup.timeline.planned_windows = pulses;
    setup.timeline.pri_s = pri;
    setup.timeline.first_time_s = 0.0003;
    MechanismConfig exact = config, off_config = config, knot = config, automatic = config;
    exact.visibility_interval_ns = 0;
    off_config.visibility_interval_ns = 0;
    off_config.shadow = false;
    knot.visibility_interval_ns = tau_knot;
    automatic.visibility_interval_ns.reset();
    Run run_exact, run_off, run_knot, run_auto;
    Series s_exact, s_off, s_knot, s_auto;
    if (!run_exact.start(log,
                         runtime,
                         plugin,
                         directory("visibility_knots", "exact"),
                         scene,
                         exact,
                         setup) ||
        !run_chunks(log, run_exact, union_rows, 25, s_exact) ||
        !run_off.start(log,
                       runtime,
                       plugin,
                       directory("visibility_knots", "off"),
                       scene,
                       off_config,
                       setup) ||
        !run_chunks(log, run_off, union_rows, 25, s_off) ||
        !run_knot.start(log,
                        runtime,
                        plugin,
                        directory("visibility_knots", "knot"),
                        scene,
                        knot,
                        setup) ||
        !run_chunks(log, run_knot, pulse_rows, 25, s_knot) ||
        !run_auto.start(log,
                        runtime,
                        plugin,
                        directory("visibility_knots", "auto"),
                        scene,
                        automatic,
                        setup) ||
        !run_chunks(log, run_auto, pulse_rows, 25, s_auto))
      return finish(log, "visibility_knots");
    common_gates(log, s_knot, "knots");
    // Expected auto tau (exact edge speed).
    const double bound = mref::visibility_bound_s(0.25,
                                                  start.z,
                                                  scene.max_surface(),
                                                  scene.min_elevation(),
                                                  120.0,
                                                  650.0,
                                                  0.0);
    const std::int64_t tau_auto = mref::visibility_interval_ns(bound);
    log.note("expected auto tau " + std::to_string(tau_auto) + " ns from the bound " +
             format(bound) + " s");

    const auto tr_of =
        [&](const Series& s, const Carrier& c, std::size_t row, std::size_t off_row) {
          const Carrier* o = s_off.find({c.label.class_id, c.label.instance_id});
          const Carrier* m = s.find({c.label.class_id, c.label.instance_id});
          if (o == nullptr || m == nullptr || !(o->power(off_row, 0) > 0.0)) return kNaN;
          return m->power(row, 0) / o->power(off_row, 0);
        };
    // The exact Tr is sampled on the union rows: every pulse and every knot
    // instant, in time order. "Tr_exact in the knot interval" is every union row of the
    // interval, the knot instant included: at the first and last knots (t = 0 and 0.4 s) the
    // pulses cover only half of the interval, and the held Tr(t_k) lies on the exact trend
    // beyond them. Hold moves every edge crossing to a knot midpoint, at most tau/2 away. So an
    // exact excursion that contains no knot instant (shorter than tau) has both of its crossings
    // moved to the same midpoint and vanishes: its two exact flips need no knot partner. Every
    // other exact flip, and every knot flip, needs a same-direction partner within tau/2 + PRI.
    // The pulse-only measures are logged as notes.
    std::int64_t exact_flips = 0, exact_pulse_flips = 0, knot_flips = 0, unmatched = 0,
                 bound_violations = 0;
    std::int64_t hold_mismatch = 0, carrier_pulses = 0, pulse_only_unmatched = 0,
                 pulse_only_violations = 0;
    std::int64_t vanished =
        0;  // exact flips of an excursion without a knot instant (no partner needed)
    std::map<std::int64_t, std::int64_t>
        knot_only_states;  // knot index -> carriers whose Tr_exact(t_k) is off the pulse range
    const double tau_s = tau_knot * 1e-9;
    std::vector<bool> knot_row(union_times.size(), false);
    for (const double t : knot_times) knot_row[union_index[t]] = true;
    struct Flip {
      double time;      // the later sample
      bool shadowed;    // the state after the flip
      std::size_t row;  // the later sample's index in its series
    };
    using Flips = std::vector<Flip>;
    const auto partnered = [&](const Flip& f, const Flips& to) {
      for (const Flip& g : to)
        if (g.shadowed == f.shadowed && std::abs(f.time - g.time) <= tau_s / 2.0 + pri + 1e-9)
          return true;
      return false;
    };
    const auto matched = [&](const Flips& from, const Flips& to) {
      std::int64_t missing = 0;
      for (const Flip& f : from) missing += !partnered(f, to);
      return missing;
    };
    const auto flips_of = [](const std::vector<double>& times, const std::vector<double>& tr) {
      Flips flips;
      int previous = -1;
      for (std::size_t i = 0; i < tr.size(); ++i) {
        if (!std::isfinite(tr[i])) continue;
        if (previous >= 0 &&
            (tr[static_cast<std::size_t>(previous)] < kTrSwitch) != (tr[i] < kTrSwitch)) {
          flips.push_back({times[i], tr[i] < kTrSwitch, i});
        }
        previous = static_cast<int>(i);
      }
      return flips;
    };
    for (const Carrier& c : s_knot.carriers) {
      if (c.label.component() == kTrunk) continue;
      std::vector<double> tr_exact(pulses), tr_knot(pulses), tr_union(union_times.size());
      bool valid = true;
      for (int n = 0; n < pulses; ++n) {
        const std::size_t u = union_index[pulse_times[n]];
        tr_exact[n] = tr_of(s_exact, c, u, u);
        tr_knot[n] = tr_of(s_knot, c, n, u);
        valid = valid && std::isfinite(tr_exact[n]) && std::isfinite(tr_knot[n]);
      }
      if (!valid) continue;
      for (std::size_t u = 0; u < union_times.size(); ++u) tr_union[u] = tr_of(s_exact, c, u, u);
      const Flips flips_e = flips_of(union_times, tr_union);
      const Flips flips_p = flips_of(pulse_times, tr_exact);
      const Flips flips_k = flips_of(pulse_times, tr_knot);
      exact_flips += static_cast<std::int64_t>(flips_e.size());
      exact_pulse_flips += static_cast<std::int64_t>(flips_p.size());
      knot_flips += static_cast<std::int64_t>(flips_k.size());
      unmatched += matched(flips_k, flips_e);
      // An excursion spans the union rows [flip j, flip j + 1); it vanishes under hold when none
      // of them is a knot instant.
      std::vector<bool> excursion_vanishes(flips_e.size() + 1, false);  // between flip j - 1 and j
      for (std::size_t j = 1; j < flips_e.size(); ++j) {
        bool knot_inside = false;
        for (std::size_t u = flips_e[j - 1].row; u < flips_e[j].row; ++u)
          knot_inside = knot_inside || knot_row[u];
        excursion_vanishes[j] = !knot_inside;
      }
      for (std::size_t j = 0; j < flips_e.size(); ++j) {
        if (partnered(flips_e[j], flips_k)) continue;
        if (excursion_vanishes[j] || excursion_vanishes[j + 1]) {
          ++vanished;
        } else {
          ++unmatched;
        }
      }
      pulse_only_unmatched += matched(flips_k, flips_p) + matched(flips_p, flips_k);
      std::int64_t previous_k = -1;
      for (int n = 0; n < pulses; ++n) {
        ++carrier_pulses;
        const std::int64_t t_ns = std::llround(pulse_times[n] * 1e9);
        const std::int64_t k = mref::knot_index(t_ns, tau_knot);
        const double t_k = static_cast<double>(k) * tau_s;
        double lo = 1e300, hi = -1e300, lo_p = 1e300, hi_p = -1e300;
        for (std::size_t u = 0; u < union_times.size(); ++u) {
          if (std::abs(union_times[u] - t_k) <= tau_s / 2.0 && std::isfinite(tr_union[u])) {
            lo = std::min(lo, tr_union[u]);
            hi = std::max(hi, tr_union[u]);
          }
        }
        for (int m = 0; m < pulses; ++m) {
          if (std::abs(pulse_times[m] - t_k) <= tau_s / 2.0) {
            lo_p = std::min(lo_p, tr_exact[m]);
            hi_p = std::max(hi_p, tr_exact[m]);
          }
        }
        if (lo <= hi) bound_violations += std::abs(tr_knot[n] - tr_exact[n]) > (hi - lo) + 1e-5;
        if (lo_p <= hi_p)
          pulse_only_violations += std::abs(tr_knot[n] - tr_exact[n]) > (hi_p - lo_p) + 1e-5;
        const auto knot_row = union_index.find(
            knot_times[static_cast<std::size_t>(std::clamp<std::int64_t>(k, 0, 20))]);
        const double tr_at_knot = tr_of(s_exact, c, knot_row->second, knot_row->second);
        hold_mismatch += std::isfinite(tr_at_knot) && std::abs(tr_knot[n] - tr_at_knot) > 1e-4;
        if (k != previous_k && std::isfinite(tr_at_knot) && lo_p <= hi_p &&
            (tr_at_knot < lo_p - 1e-5 || tr_at_knot > hi_p + 1e-5)) {
          ++knot_only_states[k];
        }
        previous_k = k;
      }
    }
    log.at_least("exact flips on the union rows (power: the edges move)",
                 static_cast<double>(exact_flips),
                 50.0);
    log.note("exact flips on the pulses only " + std::to_string(exact_pulse_flips) +
             "; knot flips " + std::to_string(knot_flips));
    std::string knot_only =
        "carriers whose Tr_exact at a knot instant lies outside the pulse values of its interval:";
    for (const auto& [k, count] : knot_only_states)
      knot_only += " k" + std::to_string(k) + " " + std::to_string(count);
    log.note(knot_only);
    log.note("pulse-only measures (flips and bounds from the pulse rows alone): unmatched flips " +
             std::to_string(pulse_only_unmatched) + ", bound violations " +
             std::to_string(pulse_only_violations));
    log.note(
        "exact flips of excursions without a knot instant (vanish under hold, no partner needed) " +
        std::to_string(vanished));
    log.equal("flips without a same-direction partner within tau/2 + PRI (exact on the union rows)",
              unmatched,
              0);
    log.equal("|Tr_knot - Tr_exact| above the change of Tr_exact in the knot interval (union rows)",
              bound_violations,
              0);
    log.at_most("Tr_knot != Tr_exact at the knot time (hold), knife-edge allowance",
                static_cast<double>(hold_mismatch),
                std::max(3.0, 1e-4 * static_cast<double>(carrier_pulses)));
    // Changes happen only across knot midpoints: explicit 20 ms and auto (expected tau).
    const auto midpoint_check = [&](const Series& s, std::int64_t tau_ns, const std::string& name) {
      std::int64_t changes = 0, off_midpoint = 0;
      std::set<std::int64_t> midpoints;
      for (const Carrier& c : s.carriers) {
        if (c.label.component() == kTrunk) continue;
        for (int n = 1; n < pulses; ++n) {
          const double a = tr_of(s, c, n - 1, union_index[pulse_times[n - 1]]);
          const double b = tr_of(s, c, n, union_index[pulse_times[n]]);
          if (!std::isfinite(a) || !std::isfinite(b) || std::abs(a - b) <= 1e-6) continue;
          ++changes;
          const std::int64_t k0 = mref::knot_index(std::llround(pulse_times[n - 1] * 1e9), tau_ns);
          const std::int64_t k1 = mref::knot_index(std::llround(pulse_times[n] * 1e9), tau_ns);
          if (k0 == k1) {
            ++off_midpoint;
          } else {
            midpoints.insert(k1);
          }
        }
      }
      log.at_least(name + ": Tr changes between pulses (power)",
                   static_cast<double>(changes),
                   20.0);
      log.at_least(name + ": distinct knot midpoints with changes",
                   static_cast<double>(midpoints.size()),
                   3.0);
      log.at_most(name + ": changes inside a knot interval (knife-edge allowance)",
                  static_cast<double>(off_midpoint),
                  std::max(3.0, 1e-4 * static_cast<double>(carrier_pulses)));
    };
    midpoint_check(s_knot, tau_knot, "tau 20 ms");
    midpoint_check(s_auto, tau_auto, "tau auto (" + std::to_string(tau_auto) + " ns)");
    return finish(log, "visibility_knots");
  }

}  // namespace terrain_test::mechanism_checks

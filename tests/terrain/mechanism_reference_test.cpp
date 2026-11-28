// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the mechanism references (mechanism_reference.hpp): each closed form or exact
// reference the GPU checks use is checked here against an independent numerical evaluation or
// a published or frozen value. No plug-in, no GPU.
// Usage: curf_terrain_mechanism_reference_test <check>.

#include "mechanism_reference.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

#include "check_log.hpp"
#include "host_numerics.hpp"

namespace {

  using terrain_test::CheckLog;
  using terrain_test::SplitMix64;
  namespace mref = terrain_test::mechanism_reference;
  using mref::Vec3;

  constexpr double kPi = terrain_test::kPi;
  double deg(double degrees) { return degrees * kPi / 180.0; }

  // A flat crafted grid with one cylinder crown (cells whose center lies within R of the stem)
  // and one rectangular slab, both with constant base and top.
  mref::CrownCells crafted_crowns(double spacing) {
    mref::CrownCells cells;
    cells.x0 = -20.0;
    cells.y0 = -10.0;
    cells.spacing = spacing;
    cells.nx = static_cast<int>(std::lround(80.0 / spacing));
    cells.ny = static_cast<int>(std::lround(20.0 / spacing));
    cells.ground_z = 2.0;
    const std::size_t count = static_cast<std::size_t>(cells.nx) * cells.ny;
    cells.base.assign(count, 0.0F);
    cells.top.assign(count, 0.0F);
    cells.template_id.assign(count, mref::kNoTemplate);
    for (int j = 0; j < cells.ny; ++j) {
      for (int i = 0; i < cells.nx; ++i) {
        const double x = cells.x0 + (i + 0.5) * spacing;
        const double y = cells.y0 + (j + 0.5) * spacing;
        const std::size_t c = cells.index(i, j);
        if (std::hypot(x, y) < 3.0) {
          cells.base[c] = 8.0F;
          cells.top[c] = 20.0F;
          cells.template_id[c] = 0;
        } else if (x >= 45.0 && x < 58.0) {
          cells.base[c] = 6.0F;
          cells.top[c] = 20.0F;
          cells.template_id[c] = 1;
        }
      }
    }
    return cells;
  }

  // ---- crown_chord: exact DDA chord against a fine midpoint march ----
  int crown_chord() {
    CheckLog log("crown_chord");
    const mref::CrownCells cells = crafted_crowns(0.25);
    SplitMix64 random(31);
    double worst_ratio = 0.0;
    int hits = 0;
    int checked = 0;
    for (int n = 0; n < 4000; ++n) {
      const Vec3 p{-15.0 + 75.0 * random.uniform(),
                   -8.0 + 16.0 * random.uniform(),
                   cells.ground_z + 18.0 * random.uniform() * (n % 3 == 0 ? 1.0 : 0.0)};
      const double theta = deg(20.0 + 40.0 * random.uniform());
      const double azimuth = deg(-10.0 + 20.0 * random.uniform());
      const double slant = 3000.0;
      const Vec3 tx{p.x - slant * std::sin(theta) * std::cos(azimuth),
                    p.y - slant * std::sin(theta) * std::sin(azimuth),
                    p.z + slant * std::cos(theta)};
      const mref::Ray ray = mref::ray_to(p, tx);
      const double z_stop = cells.ground_z + 20.0;
      const mref::Chord chord = mref::crown_chord(cells, ray, z_stop);
      const double step = 1e-4;
      const double marched = mref::crown_chord_by_march(cells, ray, z_stop, step);
      // The midpoint march places each boundary to within one step.
      const double tolerance = (chord.crossings + 2) * step + 1e-9;
      const double error = std::abs(marched - chord.horizontal_m);
      worst_ratio = std::max(worst_ratio, error / tolerance);
      hits += chord.horizontal_m > 0.0;
      ++checked;
      if (error > tolerance) {
        log.near_abs("chord of ray " + std::to_string(n), chord.horizontal_m, marched, tolerance);
      }
    }
    log.at_most("largest chord error / tolerance (DDA against a 1e-4 m march)", worst_ratio, 1.0);
    log.at_least("rays that cross a crown (power: both crowns are exercised)", hits, 0.2 * checked);

    // Far edge of a cylinder crown along the centerline on a fine grid: h tan(theta) + R within
    // the cell quantization (L sqrt(2)) and the profile step.
    const mref::CrownCells fine = crafted_crowns(0.02);
    for (const double theta_deg : {25.0, 40.0, 55.0}) {
      const double theta = deg(theta_deg);
      double far = 0.0;
      for (double d = 0.0; d < 40.0; d += 0.005) {
        const Vec3 p{d, 0.0, fine.ground_z};
        const Vec3 tx{p.x - 1e7 * std::sin(theta), 0.0, p.z + 1e7 * std::cos(theta)};
        if (mref::crown_chord(fine, mref::ray_to(p, tx), fine.ground_z + 20.0).horizontal_m > 0.0)
          far = d;
      }
      log.near_abs("cylinder far edge at " + terrain_test::format(theta_deg) + " deg (m)",
                   far,
                   mref::cylinder_shadow_far_edge(20.0, 3.0, theta),
                   0.02 * std::sqrt(2.0) + 0.01);
    }
    return log.finish();
  }

  // ---- ridge: clearance over a piecewise-linear ridge against a brute-force minimum ----
  int ridge() {
    CheckLog log("ridge");
    mref::Profile profile;
    profile.x = {-100.0, 0.0, 20.0};
    profile.z = {0.0, 30.0, 0.0};
    SplitMix64 random(37);
    double violation = -std::numeric_limits<double>::infinity();
    double gap_ratio = 0.0;
    for (int n = 0; n < 2000; ++n) {
      const Vec3 p{-60.0 + 140.0 * random.uniform(), -5.0 + 10.0 * random.uniform(), 0.0};
      const Vec3 q{p.x, p.y, profile.at(p.x)};
      const double theta = deg(30.0 + 40.0 * random.uniform());
      const Vec3 tx{q.x - 5000.0 * std::sin(theta),
                    q.y + 200.0 * (random.uniform() - 0.5),
                    q.z + 5000.0 * std::cos(theta)};
      const mref::Ray ray = mref::ray_to(q, tx);
      const double s_end = 200.0;
      const double clearance = mref::ridge_clearance(profile, ray, s_end);
      // The clearance starts at 0 on the carrier's own surface; over the first segment it rises
      // for a front-facing carrier (a back-facing one has sigma0 = 0). The reference is the
      // minimum from the first knot ahead (or s_end) on, sampled here with both ends included.
      double s_first = s_end;
      for (const double knot : profile.x) {
        const double s = (knot - ray.origin.x) / ray.ux;
        if (s > 1e-9 && s < s_first) s_first = s;
      }
      const auto clear_at = [&](double s) {
        const Vec3 r = ray.at(s);
        return r.z - profile.at(r.x);
      };
      double brute = std::min(clear_at(s_first), clear_at(s_end));
      for (double s = s_first; s <= s_end; s += 1e-3) brute = std::min(brute, clear_at(s));
      // The exact minimum is never above a sampled one, and a 1e-3 m sampling misses the
      // minimum by at most 1e-3 (|slope| + m).
      violation = std::max(violation, clearance - brute);
      gap_ratio = std::max(gap_ratio,
                           (brute - clearance) / (1e-3 * (profile.max_abs_slope() + ray.m) + 1e-9));
    }
    log.at_most("largest (exact minimum - sampled minimum), m", violation, 1e-9);
    log.at_most("largest (sampled - exact minimum) / sampling bound", gap_ratio, 1.0);
    // The ridge shadow length against H tan(theta) for a distant radar.
    for (const double theta_deg : {45.0, 60.0}) {
      const double theta = deg(theta_deg);
      const Vec3 crest{0.0, 0.0, 30.0};
      const Vec3 tx{-1e7 * std::sin(theta), 0.0, 30.0 + 1e7 * std::cos(theta)};
      log.near_rel("shadow length H tan(theta) at " + terrain_test::format(theta_deg) + " deg",
                   mref::ridge_shadow_length(crest, tx, 0.0),
                   30.0 * std::tan(theta),
                   1e-6);
    }
    return log.finish();
  }

  // ---- dihedral_po: 4 k a L^2 sin(theta) against numerical physical optics ----
  int dihedral_po() {
    CheckLog log("dihedral_po");
    const double k = 2.0 * kPi * 9.65e9 / mref::kSpeedOfLight;
    double previous = 1.0;
    for (const double radius : {0.025, 0.05, 0.1, 0.2}) {
      for (const double theta_deg : {25.0, 40.0, 55.0}) {
        const double theta = deg(theta_deg);
        const double x = k * radius * std::sin(theta);
        const double closed = mref::dihedral_rcs_pec(k, radius, 8.0, theta);
        const double numeric = mref::dihedral_rcs_pec_numeric(k, radius, 8.0, theta, 200000);
        // Stationary phase drops terms of relative order 1/(k a sin theta) in power.
        log.near_rel(
            "ka sin(theta) = " + terrain_test::format(x, 4) + ": numerical PO / closed form",
            numeric,
            closed,
            1.0 / x);
        if (theta_deg == 40.0) {
          const double error = std::abs(numeric / closed - 1.0);
          log.is_true("error decreases with k a (" + terrain_test::format(radius) + " m)",
                      radius == 0.025 || error < previous);
          previous = error;
        }
      }
    }
    // The tilted form against numerical PO from exact path lengths on a
    // sloped plane with a general look direction, X and C.
    struct Band {
      const char* name;
      double carrier_hz;
      double radius_m;
      double length_m;
    };
    for (const Band& band : {Band{"X", 9.65e9, 0.10, 8.0}, Band{"C", 5.405e9, 0.15, 6.0}}) {
      const double kb = 2.0 * kPi * band.carrier_hz / mref::kSpeedOfLight;
      const std::string tag = std::string(band.name) + ": ";
      const mref::Vec3 junction{3.0, -2.0, 1.5};
      const double theta = deg(40.0), azimuth = deg(200.0);  // radar toward -x, slightly -y
      const double far = 1e7;
      const mref::Vec3 tx = junction + mref::Vec3{far * std::sin(theta) * std::cos(azimuth),
                                                  far * std::sin(theta) * std::sin(azimuth),
                                                  far * std::cos(theta)};
      // Flat ground, vertical stem: the upright closed form exactly.
      const mref::Vec3 up{0.0, 0.0, 1.0};
      log.near_rel(
          tag + "flat, vertical: tilted form = 4 k a L^2 sin(theta)",
          mref::dihedral_rcs_tilted(kb, band.radius_m, band.length_m, junction, tx, up, up),
          mref::dihedral_rcs_pec(kb, band.radius_m, band.length_m, mref::incidence(junction, tx)),
          1e-12);
      const mref::Vec3 n = mref::ground_normal(0.15, -0.08);
      const mref::DihedralGeometry g0 = mref::dihedral_geometry(junction, tx, n, n);
      const double peak = 4.0 * kb * band.radius_m * band.length_m * band.length_m * g0.across;
      const double tolerance = 1.0 / (kb * band.radius_m * g0.across) + 2e-3;
      log.near_rel(tag + "stem along the normal: 4 k a L^2 sin(theta_l)",
                   mref::dihedral_rcs_tilted(kb, band.radius_m, band.length_m, junction, tx, n, n),
                   4.0 * kb * band.radius_m * band.length_m * band.length_m *
                       std::sin(std::acos(g0.cos_local)),
                   1e-12);
      const auto numeric = [&](const mref::Vec3& u) {
        return mref::dihedral_rcs_po_numeric(kb,
                                             band.radius_m,
                                             band.length_m,
                                             junction,
                                             tx,
                                             n,
                                             u,
                                             2048,
                                             4096);
      };
      const double numeric_peak = numeric(n);
      log.near_rel(tag + "stem along the normal: numerical PO / closed form",
                   numeric_peak,
                   peak,
                   tolerance);
      // A tilt across the plane of incidence changes nothing (u.w = 0, |q_perp| unchanged).
      const mref::Vec3 across = mref::tilted_axis(junction, tx, n, deg(5.0), false);
      log.near_rel(
          tag + "5 deg across the plane: closed form unchanged",
          mref::dihedral_rcs_tilted(kb, band.radius_m, band.length_m, junction, tx, n, across),
          peak,
          1e-12);
      log.near_rel(tag + "5 deg across the plane: numerical PO / closed form",
                   numeric(across),
                   peak,
                   tolerance);
      // In-plane tilts set to sinc arguments x = k L u.w; x = pi/2 gives 4/pi^2 here, 0 for an
      // argument 2 k L u.w (a null), so the PO integral fixes the factor of the argument.
      for (const double x : {0.6, 0.5 * kPi, -1.2, 2.6, 4.4934}) {
        const double tilt = std::asin(x / (kb * band.length_m * std::sin(std::acos(g0.cos_local))));
        const mref::Vec3 u = mref::tilted_axis(junction, tx, n, tilt, true);
        const mref::DihedralGeometry g = mref::dihedral_geometry(junction, tx, n, u);
        log.near_rel(tag + "x = " + terrain_test::format(x, 4) + ": k L u.w",
                     kb * band.length_m * g.along,
                     x,
                     1e-9);
        const double closed =
            mref::dihedral_rcs_tilted(kb, band.radius_m, band.length_m, junction, tx, n, u);
        const double measured = numeric(u);
        log.near_rel(tag + "x = " + terrain_test::format(x, 4) + " (tilt " +
                         terrain_test::format(tilt * 180.0 / kPi, 3) +
                         " deg): numerical PO / closed form",
                     measured,
                     closed,
                     tolerance);
        // The factor itself: the stationary-phase error is common to the tilted and the
        // upright stem, so the ratio isolates sinc^2(x) sqrt(1 - (u.w)^2/|w|^2).
        log.near_rel(tag + "x = " + terrain_test::format(x, 4) +
                         ": PO ratio to the upright stem against the factor",
                     measured / numeric_peak,
                     closed / peak,
                     3e-3);
      }
      // A vertical stem on the 9.7 deg slope: far down the sidelobes (bounded against the peak).
      const mref::Vec3 vertical{0.0, 0.0, 1.0};
      const double closed =
          mref::dihedral_rcs_tilted(kb, band.radius_m, band.length_m, junction, tx, n, vertical);
      log.at_most(tag + "vertical stem on the slope: closed form / peak", closed / peak, 1e-3);
      log.at_most(tag + "vertical stem on the slope: |numerical PO - closed form| / peak",
                  std::abs(numeric(vertical) - closed) / peak,
                  tolerance * 1e-2);
    }
    return log.finish();
  }

  // ---- billingsley: spot values and the autocorrelation ----
  int billingsley() {
    CheckLog log("billingsley");
    log.near_rel("beta at 1 mph", mref::billingsley_beta(1.0), 23.009368, 1e-6);
    log.near_rel("beta at 10 mph", mref::billingsley_beta(10.0), 6.744882, 1e-6);
    log.near_rel("beta at 60 mph", mref::billingsley_beta(60.0), 4.351405, 1e-6);
    log.near_rel("r at 10 mph, 9.2 GHz", mref::billingsley_ratio(10.0, 9.2), 0.9415329, 1e-6);
    log.near_rel("r at 10 mph, 1.23 GHz", mref::billingsley_ratio(10.0, 1.23), 10.745672, 1e-6);
    const double wind_mph = 4.0 / mref::kMetersPerSecondPerMph;
    const double beta = mref::billingsley_beta(wind_mph);
    const double ratio = mref::billingsley_ratio(wind_mph, 9.65);
    const double lambda = mref::kSpeedOfLight / 9.65e9;
    log.note("4 m/s at 9.65 GHz: beta " + terrain_test::format(beta) + " (m/s)^-1, r " +
             terrain_test::format(ratio));
    log.near_abs("acf(0) = 1", mref::billingsley_acf(0.0, lambda, ratio, beta), 1.0, 1e-15);
    for (const double tau : {0.002, 0.01, 0.03, 0.1, 0.5}) {
      log.near_abs(
          "acf at " + terrain_test::format(tau) + " s against the numerical cosine transform",
          mref::billingsley_acf(tau, lambda, ratio, beta),
          mref::billingsley_acf_numeric(tau, lambda, ratio, beta),
          2e-6);
    }
    log.near_abs("acf at 100 s = r / (1 + r)",
                 mref::billingsley_acf(100.0, lambda, ratio, beta),
                 ratio / (1.0 + ratio),
                 1e-6);
    return log.finish();
  }

  // ---- visibility_interval: the frozen table, the divisor rule and the test geometry ----
  int visibility_interval() {
    CheckLog log("visibility_interval");
    // The frozen table (reduced form, H_r,min = 6000 - (R + canopy max), h_max with the 15 m
    // object): bound to the printed 4 significant digits and the printed default tau.
    struct Row {
      double spacing, relief, height, bound_ms, tau_ms;
    };
    const std::array<Row, 6> rows{{{0.25, 55, 5960, 112.9, 100},
                                   {0.25, 95, 5920, 64.91, 62.5},
                                   {0.25, 150, 5865, 40.73, 40},
                                   {0.5, 55, 5960, 225.8, 200},
                                   {0.5, 95, 5920, 129.8, 125},
                                   {0.5, 150, 5865, 81.46, 62.5}}};
    for (const Row& row : rows) {
      const double bound =
          mref::visibility_bound_reduced_s(row.spacing, row.height, row.relief, 120.0);
      log.near_rel("visibility bound, relief " + terrain_test::format(row.relief) + " m, spacing " +
                       terrain_test::format(row.spacing),
                   bound * 1e3,
                   row.bound_ms,
                   6e-4);
      log.equal("default visibility interval (ns)",
                mref::visibility_interval_ns(bound),
                static_cast<std::int64_t>(row.tau_ms * 1e6));
    }
    // Divisors of 1 s only; a bound of 1 s or more gives 1 s; below 1 ns gives 0.
    log.equal("tau for a 3 s bound", mref::visibility_interval_ns(3.0), 1000000000);
    log.equal("tau for a 0.5 ns bound", mref::visibility_interval_ns(0.5e-9), 0);
    log.equal("tau for an 11.46 ms bound", mref::visibility_interval_ns(0.01146), 10000000);
    // The knots_auto geometry: A = 600 m, z_max = 20 m, e_min = 0, Delta = 0.25 m, 120 m/s level:
    // exact form 30.2 ms -> 25 ms; reduced form 31.25 ms.
    const double exact = mref::visibility_bound_s(0.25, 600.0, 20.0, 0.0, 120.0, 650.0, 0.0);
    log.near_rel("knots_auto exact bound (s)", exact, 0.25 * 580.0 / (2.0 * 20.0 * 120.0), 1e-15);
    log.equal("knots_auto exact-form tau (ns)", mref::visibility_interval_ns(exact), 25000000);
    log.equal(
        "knots_auto reduced-form tau (ns), which knots_auto must not see",
        mref::visibility_interval_ns(mref::visibility_bound_reduced_s(0.25, 600.0, 20.0, 120.0)),
        31250000);
    // The vertical-speed term.
    log.near_rel("bound with v_z",
                 mref::visibility_bound_s(0.25, 5000.0, 100.0, 0.0, 7600.0, 2e5, 20.0),
                 0.25 * 4900.0 / (2.0 * 100.0 * (7600.0 + 2e5 / 4900.0 * 20.0)),
                 1e-15);
    // Knot rounding: ties to the later knot.
    log.equal("knot of 12.5 ms at tau 25 ms", mref::knot_index(12500000, 25000000), 1);
    log.equal("knot of 12.499999 ms", mref::knot_index(12499999, 25000000), 0);
    log.equal("knot of -12.6 ms", mref::knot_index(-12600000, 25000000), -1);
    return log.finish();
  }

  // ---- patch_spacing: the frozen table ----
  int patch_spacing() {
    CheckLog log("patch_spacing");
    const double lambda = mref::kSpeedOfLight / 9.65e9;
    const auto square = [&](double bandwidth) {  // the aperture of square pixels
      return lambda / (2.0 * (mref::kSpeedOfLight / (2.0 * bandwidth)));
    };
    struct Row {
      double bandwidth, layer, expected;
    };
    const std::array<Row, 9> rows{{{500e6, 0.25, 0.25},
                                   {500e6, 0.5, 0.25},
                                   {500e6, 1.0, 0.25},
                                   {150e6, 0.5, 0.5},
                                   {150e6, 1.0, 0.5},
                                   {149.896229e6, 1.0, 1.0},
                                   {149.896229e6, 0.5, 0.5},
                                   {149.896229e6, 0.25, 0.25},
                                   {20e6, 0.5, 0.5}}};
    for (const Row& row : rows) {
      const double limit = mref::spacing_limit_m(row.bandwidth, lambda, square(row.bandwidth));
      log.near_abs("Delta at " + terrain_test::format(row.bandwidth / 1e6) +
                       " MHz, L = " + terrain_test::format(row.layer),
                   mref::patch_spacing_m(row.layer, limit),
                   row.expected,
                   1e-12);
    }
    // An azimuth-limited case (terrain.mechanism.patch_spacing): 1 m range resolution, 0.3 m
    // azimuth.
    const double aperture = lambda / (2.0 * 0.3);
    log.near_abs("azimuth-limited Delta, L = 0.5",
                 mref::patch_spacing_m(0.5, mref::spacing_limit_m(149.896229e6, lambda, aperture)),
                 0.25,
                 1e-12);
    return log.finish();
  }

  // ---- slab_expectation: layered dithered canopy = uniform slab; march bias bounds ----
  int slab_expectation() {
    CheckLog log("slab_expectation");
    // Broadleaf X HH at the in-crown kappa: 0.857 dB/m, sigma_v 0.03931 m^2/m^3, 12 m.
    for (const int layers : {1, 2, 3, 4, 6}) {
      for (const double theta_deg : {20.0, 40.0, 60.0}) {
        const double theta = deg(theta_deg);
        const double kappa = 0.857 / (10.0 / std::log(10.0));
        log.near_rel(
            "layers " + std::to_string(layers) + ", " + terrain_test::format(theta_deg) + " deg",
            mref::layered_volume_expectation(0.03931, kappa, 12.0, theta, layers),
            mref::slab_volume(0.03931, kappa, 12.0, theta),
            1e-12);
      }
    }
    SplitMix64 random(41);
    bool bounded = true;
    for (int n = 0; n < 100000; ++n) {
      const double x = 30.0 * random.uniform();
      const double delta_s = 0.125;
      const double marched = mref::march_slab_horizontal(x, delta_s);
      bounded = bounded && marched <= x && marched > x - delta_s;
    }
    log.is_true("march path in (x - delta_s, x] for 1e5 exits", bounded);
    return log.finish();
  }

  struct NamedCheck {
    const char* name;
    int (*run)();
  };

}  // namespace

int main(int argc, char** argv) {
  const std::array<NamedCheck, 7> checks{{{"crown_chord", crown_chord},
                                          {"ridge", ridge},
                                          {"dihedral_po", dihedral_po},
                                          {"billingsley", billingsley},
                                          {"visibility_interval", visibility_interval},
                                          {"patch_spacing", patch_spacing},
                                          {"slab_expectation", slab_expectation}}};
  if (argc < 2) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  for (const NamedCheck& check : checks) {
    if (std::string(argv[1]) == check.name) return check.run();
  }
  std::cerr << "unknown check " << argv[1] << '\n';
  return 2;
}

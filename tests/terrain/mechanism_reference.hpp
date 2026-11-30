// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FP64 host references of the terrain clutter mechanism checks
// (docs/explanation/simulation/physics/terrain.md). Written from closed forms and the mechanism's
// documented rules; nothing here calls the plug-in and no value comes from C++ output.
//
// - Look geometry of a carrier toward the radar (per-carrier ray, not a plane wave).
// - The exact crown chord of a ray through crowns that are unions of layer cells with constant
//   base and top (the surface's sampling rule makes a crafted crown exactly that union), and
//   the number of crown-boundary crossings that bounds the horizon march error.
// - The clearance of a ray over a piecewise-linear ridge (terrain shadow).
// - The cylinder-plane dihedral (trunk-ground) closed form and a numerical physical-optics
//   integral that checks it.
// - Billingsley internal motion: beta, the DC/AC ratio and the autocorrelation of the motion.
// - The visibility interval (exact edge speed) and its divisor rule.
// - The patch-spacing rule.
// - The layered, dithered canopy expectation against the uniform-slab volume term.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "host_numerics.hpp"

namespace terrain_test::mechanism_reference {

  using terrain_test::kNaN;
  using terrain_test::kPi;

  inline constexpr double kSpeedOfLight = 299792458.0;
  inline constexpr std::uint8_t kNoTemplate = 255;

  // ---- Vectors ----

  struct Vec3 {
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
  };

  inline Vec3 operator-(const Vec3& a, const Vec3& b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
  inline Vec3 operator+(const Vec3& a, const Vec3& b) { return {a.x + b.x, a.y + b.y, a.z + b.z}; }
  inline Vec3 operator*(double s, const Vec3& a) { return {s * a.x, s * a.y, s * a.z}; }
  inline double dot(const Vec3& a, const Vec3& b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
  inline double norm(const Vec3& a) { return std::sqrt(dot(a, a)); }

  // ---- Look geometry ----

  // The ray from a carrier at P toward the radar at TX: horizontal unit vector u, rise per
  // horizontal meter m, horizontal range.
  struct Ray {
    Vec3 origin;
    double ux = 0.0;
    double uy = 0.0;
    double m = 0.0;
    double horizontal_m = 0.0;

    double path_factor() const { return std::sqrt(1.0 + m * m); }  // 3-D length per horizontal m
    Vec3 at(double s) const { return {origin.x + s * ux, origin.y + s * uy, origin.z + s * m}; }
  };

  inline Ray ray_to(const Vec3& p, const Vec3& tx) {
    Ray r;
    r.origin = p;
    const double dx = tx.x - p.x;
    const double dy = tx.y - p.y;
    r.horizontal_m = std::hypot(dx, dy);
    r.ux = dx / r.horizontal_m;
    r.uy = dy / r.horizontal_m;
    r.m = (tx.z - p.z) / r.horizontal_m;
    return r;
  }

  // Incidence from the vertical of the line of sight at P (rad).
  inline double incidence(const Vec3& p, const Vec3& tx) {
    const Vec3 d = tx - p;
    return std::acos(d.z / norm(d));
  }

  // Local incidence on a plane z = a x + b y + c: angle between the upward normal and the
  // direction from P to the radar (rad); above pi/2 the facet faces away.
  inline double local_incidence(const Vec3& p, const Vec3& tx, double slope_x, double slope_y) {
    const Vec3 n{-slope_x, -slope_y, 1.0};
    const Vec3 d = tx - p;
    return std::acos(std::clamp(dot(n, d) / (norm(n) * norm(d)), -1.0, 1.0));
  }

  // The patch area on the slope: horizontal Delta^2 times |n| / n_z.
  inline double slope_area(double spacing, double slope_x, double slope_y) {
    return spacing * spacing * std::sqrt(1.0 + slope_x * slope_x + slope_y * slope_y);
  }

  // ---- Crowns as unions of layer cells ----

  // A crafted canopy on flat ground: cells (i, j) with template != 255 are crown between
  // ground_z + base and ground_z + top. Base and top are constant over every 2 x 2 stencil
  // inside a crown, so the sampling rule (bilinear within one template, nearest across templates)
  // makes the sampled crown exactly this union of square columns.
  struct CrownCells {
    double x0 = 0.0;
    double y0 = 0.0;
    double spacing = 1.0;
    int nx = 0;
    int ny = 0;
    double ground_z = 0.0;
    std::vector<float> base;
    std::vector<float> top;
    std::vector<std::uint8_t> template_id;

    bool crown(int i, int j) const {
      if (i < 0 || j < 0 || i >= nx || j >= ny) return false;
      const std::size_t c = static_cast<std::size_t>(j) * nx + i;
      return template_id[c] != kNoTemplate && top[c] > base[c];
    }
    std::size_t index(int i, int j) const { return static_cast<std::size_t>(j) * nx + i; }
  };

  // The ray's horizontal length inside crowns, the number of crown-boundary crossings along it
  // (each entry after s = 0 and each exit counts one), and the 3-D path. The ray stops when it
  // leaves the grid or rises above z_stop (the scene's maximum surface height).
  struct Chord {
    double horizontal_m = 0.0;
    int crossings = 0;
    double path_m = 0.0;
  };

  inline Chord crown_chord(const CrownCells& cells, const Ray& ray, double z_stop) {
    Chord chord;
    if (!(ray.m > 0.0)) return chord;
    const double s_rise = (z_stop - ray.origin.z) / ray.m;
    // DDA over the cells the horizontal ray crosses.
    const double fx = (ray.origin.x - cells.x0) / cells.spacing;
    const double fy = (ray.origin.y - cells.y0) / cells.spacing;
    int i = static_cast<int>(std::floor(fx));
    int j = static_cast<int>(std::floor(fy));
    const int step_i = ray.ux > 0 ? 1 : -1;
    const int step_j = ray.uy > 0 ? 1 : -1;
    const double inf = std::numeric_limits<double>::infinity();
    const double delta_x = ray.ux != 0.0 ? cells.spacing / std::abs(ray.ux) : inf;
    const double delta_y = ray.uy != 0.0 ? cells.spacing / std::abs(ray.uy) : inf;
    double next_x =
        ray.ux != 0.0 ? ((ray.ux > 0 ? (i + 1 - fx) : (fx - i)) * cells.spacing) / std::abs(ray.ux)
                      : inf;
    double next_y =
        ray.uy != 0.0 ? ((ray.uy > 0 ? (j + 1 - fy) : (fy - j)) * cells.spacing) / std::abs(ray.uy)
                      : inf;
    double s = 0.0;
    std::vector<std::pair<double, double>> intervals;
    while (i >= 0 && j >= 0 && i < cells.nx && j < cells.ny && s < s_rise) {
      const double s_next = std::min({next_x, next_y, s_rise});
      if (cells.crown(i, j)) {
        const std::size_t c = cells.index(i, j);
        const double low = (cells.ground_z + cells.base[c] - ray.origin.z) / ray.m;
        const double high = (cells.ground_z + cells.top[c] - ray.origin.z) / ray.m;
        const double a = std::max(s, low);
        const double b = std::min(s_next, high);
        if (b > a) intervals.emplace_back(a, b);
      }
      if (s_next >= s_rise) break;
      if (next_x < next_y) {
        s = next_x;
        next_x += delta_x;
        i += step_i;
      } else {
        s = next_y;
        next_y += delta_y;
        j += step_j;
      }
    }
    // Merge touching intervals (adjacent crown cells) before counting crossings.
    std::vector<std::pair<double, double>> merged;
    for (const auto& interval : intervals) {
      if (!merged.empty() && interval.first <= merged.back().second + 1e-9) {
        merged.back().second = std::max(merged.back().second, interval.second);
      } else {
        merged.push_back(interval);
      }
    }
    for (const auto& interval : merged) {
      chord.horizontal_m += interval.second - interval.first;
      chord.crossings += (interval.first > 1e-9 ? 1 : 0) + 1;
    }
    chord.path_m = chord.horizontal_m * ray.path_factor();
    return chord;
  }

  // The same chord by a fine march (step h, midpoint samples): the host self-check of
  // crown_chord.
  inline double crown_chord_by_march(const CrownCells& cells,
                                     const Ray& ray,
                                     double z_stop,
                                     double h) {
    double length = 0.0;
    for (double s = 0.5 * h;; s += h) {
      const Vec3 p = ray.at(s);
      if (p.z > z_stop) break;
      const int i = static_cast<int>(std::floor((p.x - cells.x0) / cells.spacing));
      const int j = static_cast<int>(std::floor((p.y - cells.y0) / cells.spacing));
      if (i < 0 || j < 0 || i >= cells.nx || j >= cells.ny) break;
      if (cells.crown(i, j)) {
        const std::size_t c = cells.index(i, j);
        if (p.z > cells.ground_z + cells.base[c] && p.z < cells.ground_z + cells.top[c])
          length += h;
      }
    }
    return length;
  }

  // The horizon march (samples s_i = i delta_s, i >= 1) counts delta_s per sample inside a crown,
  // so its horizontal crown length differs from the exact chord by less than delta_s per crossing.
  inline double march_error_bound_m(const Chord& chord, double delta_s, double path_factor) {
    return static_cast<double>(chord.crossings) * delta_s * path_factor;
  }

  // Far edge of the ground shadow of a vertical cylinder crown (radius R, top h above flat
  // ground) along the look direction, from the stem, at incidence theta: h tan(theta) + R.
  inline double cylinder_shadow_far_edge(double top_m, double radius_m, double theta) {
    return top_m * std::tan(theta) + radius_m;
  }

  // Far edge for a spheroid crown (horizontal semi-axis R, vertical semi-axis c, center
  // z0 above flat ground): the ground point whose ray toward the radar is tangent to the crown,
  // z0 tan(theta) + sqrt(R^2 + c^2 tan^2(theta)).
  inline double spheroid_shadow_far_edge(double center_m,
                                         double radius_m,
                                         double half_height_m,
                                         double theta) {
    const double t = std::tan(theta);
    return center_m * t + std::sqrt(radius_m * radius_m + half_height_m * half_height_m * t * t);
  }

  // ---- Terrain shadow over a ridge ----

  // Elevation constant along y and piecewise linear in x through the knots (x_k, z_k), flat
  // beyond the end knots. Knots at cell centers make the bilinear layer exact.
  struct Profile {
    std::vector<double> x;
    std::vector<double> z;

    double at(double xq) const {
      if (xq <= x.front()) return z.front();
      if (xq >= x.back()) return z.back();
      const auto it = std::upper_bound(x.begin(), x.end(), xq);
      const std::size_t k = static_cast<std::size_t>(it - x.begin());
      const double w = (xq - x[k - 1]) / (x[k] - x[k - 1]);
      return z[k - 1] + w * (z[k] - z[k - 1]);
    }
    double max_abs_slope() const {
      double slope = 0.0;
      for (std::size_t k = 1; k < x.size(); ++k) {
        slope = std::max(slope, std::abs((z[k] - z[k - 1]) / (x[k] - x[k - 1])));
      }
      return slope;
    }
  };

  // The smallest clearance (ray height minus terrain) of the ray over the profile for s > 0 up
  // to s_end: the minimum of a piecewise-linear function, at a knot crossing or at s_end. A
  // knot at s = 0 (the carrier on a knot) is excluded. The clearance is 0 at s = 0 and rises over
  // the first segment for a front-facing carrier; a back-facing carrier has sigma0 = 0 and is not
  // classified by it.
  inline double ridge_clearance(const Profile& profile, const Ray& ray, double s_end) {
    double clearance = std::numeric_limits<double>::infinity();
    const auto clear_at = [&](double s) {
      const Vec3 p = ray.at(s);
      return p.z - profile.at(p.x);
    };
    if (ray.ux != 0.0) {
      for (const double knot : profile.x) {
        const double s = (knot - ray.origin.x) / ray.ux;
        if (s > 1e-9 && s <= s_end) clearance = std::min(clearance, clear_at(s));
      }
    }
    clearance = std::min(clearance, clear_at(s_end));
    return clearance;
  }

  // Horizontal distance behind the crest at which a ray toward the radar just grazes the crest
  // top: the central projection of the crest through the radar onto flat ground at z_ground.
  inline double ridge_shadow_length(const Vec3& crest_top, const Vec3& tx, double z_ground) {
    const double rho = std::hypot(tx.x - crest_top.x, tx.y - crest_top.y);
    return (crest_top.z - z_ground) * rho / (tx.z - crest_top.z);
  }

  // ---- Trunk-ground dihedral ----

  // Physical-optics RCS of a perfectly reflecting vertical cylinder (radius a, length L) on a
  // perfectly reflecting plane, double bounce, at incidence theta from the vertical:
  // 4 k a L^2 sin(theta) (two coherent paths of the single-cylinder Keller-cone return k a L^2
  // sin).
  inline double dihedral_rcs_pec(double k, double radius_m, double length_m, double theta) {
    return 4.0 * k * radius_m * length_m * length_m * std::sin(theta);
  }

  // The same single-cylinder return by numerical physical optics: I = L * integral over the lit
  // half of a (-n.k_i) exp(i q.r) dphi with k_i = (sin, 0, cos), k_s = (-sin, 0, cos),
  // sigma = 4 pi |I|^2 / lambda^2; the dihedral is 4 sigma (two equal coherent paths).
  inline double dihedral_rcs_pec_numeric(double k,
                                         double radius_m,
                                         double length_m,
                                         double theta,
                                         int nodes) {
    const double s = std::sin(theta);
    std::complex<double> integral{0.0, 0.0};
    const double low = 0.5 * kPi;
    const double high = 1.5 * kPi;
    const double h = (high - low) / nodes;
    for (int n = 0; n < nodes; ++n) {
      const double phi = low + (n + 0.5) * h;
      const double c = std::cos(phi);
      const double amplitude = -s * c;  // -n.k_i, positive on the lit side
      const double phase = -2.0 * k * s * radius_m * c;
      integral += amplitude * std::exp(std::complex<double>(0.0, phase)) * (radius_m * h);
    }
    integral *= length_m;
    const double lambda = 2.0 * kPi / k;
    return 4.0 * 4.0 * kPi * std::norm(integral) / (lambda * lambda);
  }

  // ---- Tilted stem or ground: the off-specular length factor ----
  //
  // Path radar -> stem -> ground -> radar: the stem is lit from direction -r (r the unit vector
  // from the junction J to the TX) and scatters toward M r, M = I - 2 n n^T the mirror of the
  // ground plane through J; the reverse path has the same length, so the two add in phase.
  // The bistatic vector q = k (k_i - k_s) = -k (r + M r) = -2 k w, w = r - (r.n) n, |w| =
  // sin(theta_l). For a cylinder of axis u, PO gives (|q_perp| a / 2) L^2 sinc^2(q_par L / 2)
  // with q_par = q.u = -2 k (u.w) and |q_perp| = 2 k sqrt(|w|^2 - (u.w)^2). So
  // sigma_tg = 4 k a L^2 sqrt(|w|^2 - (u.w)^2) sinc^2(k L (u.w)) (times Gamma_p(theta_l)).
  // u.w = sin(theta_l) sin(delta_r), delta_r the stem's tilt from n in the plane of incidence;
  // a tilt across that plane leaves u.w = 0 and |q_perp| unchanged (no change in PO).

  inline double sinc(double x) { return std::abs(x) < 1e-6 ? 1.0 - x * x / 6.0 : std::sin(x) / x; }

  // Unit stem axis from the instance columns: horizontal offset per meter of height
  // (tan(lean) cos(azimuth), tan(lean) sin(azimuth)), azimuth from +x toward +y.
  inline Vec3 stem_axis(double lean_rad, double azimuth_rad) {
    const double t = std::tan(lean_rad);
    const Vec3 v{t * std::cos(azimuth_rad), t * std::sin(azimuth_rad), 1.0};
    return (1.0 / norm(v)) * v;
  }

  // Upward unit normal of the ground with slope (z_x, z_y).
  inline Vec3 ground_normal(double slope_x, double slope_y) {
    const Vec3 v{-slope_x, -slope_y, 1.0};
    return (1.0 / norm(v)) * v;
  }

  // The stem axis that makes the angle `tilt_rad` with n, rotated from n toward the in-plane
  // direction w (in_plane true) or toward n x w (across the plane of incidence).
  inline Vec3 tilted_axis(const Vec3& junction,
                          const Vec3& tx,
                          const Vec3& n,
                          double tilt_rad,
                          bool in_plane) {
    const Vec3 d = tx - junction;
    const Vec3 r = (1.0 / norm(d)) * d;
    Vec3 w = r - dot(r, n) * n;
    w = (1.0 / norm(w)) * w;
    const Vec3 across{n.y * w.z - n.z * w.y, n.z * w.x - n.x * w.z, n.x * w.y - n.y * w.x};
    const Vec3 t = in_plane ? w : across;
    return std::cos(tilt_rad) * n + std::sin(tilt_rad) * t;
  }

  struct DihedralGeometry {
    double cos_local = 0.0;  // r.n = cos(theta_l)
    double along = 0.0;      // u.w = sin(theta_l) sin(delta_r)
    double across = 0.0;     // sqrt(|w|^2 - (u.w)^2)
  };

  inline DihedralGeometry dihedral_geometry(const Vec3& junction,
                                            const Vec3& tx,
                                            const Vec3& n,
                                            const Vec3& u) {
    const Vec3 d = tx - junction;
    const Vec3 r = (1.0 / norm(d)) * d;
    DihedralGeometry g;
    g.cos_local = dot(r, n);
    const Vec3 w = r - g.cos_local * n;
    g.along = dot(u, w);
    g.across = std::sqrt(std::max(dot(w, w) - g.along * g.along, 0.0));
    return g;
  }

  // 4 k a L^2 sqrt(|w|^2 - (u.w)^2) sinc^2(k L u.w), without Gamma_p; 0 when back-facing
  // (theta_l > 90 deg). For a vertical stem on flat ground it is dihedral_rcs_pec.
  inline double dihedral_rcs_tilted(double k,
                                    double radius_m,
                                    double length_m,
                                    const Vec3& junction,
                                    const Vec3& tx,
                                    const Vec3& n,
                                    const Vec3& u) {
    const DihedralGeometry g = dihedral_geometry(junction, tx, n, u);
    if (!(g.cos_local > 0.0)) return 0.0;
    const double f = sinc(k * length_m * g.along);
    return 4.0 * k * radius_m * length_m * length_m * g.across * f * f;
  }

  // The same by numerical PO from exact path lengths, written without the closed form: the
  // cylinder (axis u from J, radius a, length L) lit from TX and received at TX', the image of
  // TX in the plane through J with normal n (radar -> cylinder -> plane -> radar); Kirchhoff
  // weight n_s.(k_s - k_i)/2 over the side lit from TX; sigma = 4 pi |I|^2 / lambda^2, and the
  // dihedral is 4 sigma (the reverse path has the same length).
  inline double dihedral_rcs_po_numeric(double k,
                                        double radius_m,
                                        double length_m,
                                        const Vec3& junction,
                                        const Vec3& tx,
                                        const Vec3& n,
                                        const Vec3& u,
                                        int nodes_phi,
                                        int nodes_axis) {
    const Vec3 d = tx - junction;
    const Vec3 d_image = d - (2.0 * dot(d, n)) * n;
    const double range = norm(d);
    const double range_image = norm(d_image);
    // Orthonormal e1, e2 across the axis.
    const Vec3 seed = std::abs(u.z) < 0.9 ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
    Vec3 e1 = seed - dot(seed, u) * u;
    e1 = (1.0 / norm(e1)) * e1;
    const Vec3 e2{u.y * e1.z - u.z * e1.y, u.z * e1.x - u.x * e1.z, u.x * e1.y - u.y * e1.x};
    // Path-length excess over the junction's, without cancellation.
    const auto excess = [](const Vec3& to, double distance, const Vec3& p, double& length) {
      const Vec3 v = to - p;
      length = norm(v);
      return (dot(p, p) - 2.0 * dot(to, p)) / (length + distance);
    };
    const double h_phi = 2.0 * kPi / nodes_phi;
    const double h_axis = length_m / nodes_axis;
    std::complex<double> integral{0.0, 0.0};
    for (int a = 0; a < nodes_phi; ++a) {
      const double phi = (a + 0.5) * h_phi;
      const Vec3 ns = std::cos(phi) * e1 + std::sin(phi) * e2;
      std::complex<double> row{0.0, 0.0};
      for (int b = 0; b < nodes_axis; ++b) {
        const Vec3 p = radius_m * ns + ((b + 0.5) * h_axis) * u;
        double l1 = 0.0, l2 = 0.0;
        const double path = excess(d, range, p, l1) + excess(d_image, range_image, p, l2);
        if (dot(ns, d - p) <= 0.0) continue;  // not lit from the TX
        const Vec3 k_in = (-1.0 / l1) * (d - p);
        const Vec3 k_out = (1.0 / l2) * (d_image - p);
        const double weight = 0.5 * dot(ns, k_out - k_in);
        row += weight * std::exp(std::complex<double>(0.0, -k * path));
      }
      integral += row * (radius_m * h_phi * h_axis);
    }
    const double lambda = 2.0 * kPi / k;
    return 4.0 * 4.0 * kPi * std::norm(integral) / (lambda * lambda);
  }

  // ---- Billingsley internal motion (land_physics;
  // docs/explanation/simulation/physics/land-clutter.md) ----

  inline constexpr double kMetersPerSecondPerMph = 0.44704;

  inline double billingsley_beta(double wind_mph) {
    return 1.0 / (0.1048 * (std::log10(wind_mph) + 0.4147));
  }
  inline double billingsley_ratio(double wind_mph, double carrier_ghz) {
    return 489.8 * std::pow(wind_mph, -1.55) * std::pow(carrier_ghz, -1.21);
  }

  // Normalized autocorrelation of m(t) = dc + ac g(t) at lag tau: r/(1+r) + 1/(1+r) times the
  // characteristic function of the Laplace law at the two-way phase rate 4 pi tau / lambda.
  inline double billingsley_acf(double tau_s, double wavelength_m, double ratio, double beta) {
    const double omega = 4.0 * kPi * tau_s / wavelength_m;
    return ratio / (1.0 + ratio) + (beta * beta / (beta * beta + omega * omega)) / (1.0 + ratio);
  }

  // The same by numerical integration of the Laplace density against cos(omega v).
  inline double billingsley_acf_numeric(double tau_s,
                                        double wavelength_m,
                                        double ratio,
                                        double beta) {
    const double omega = 4.0 * kPi * tau_s / wavelength_m;
    const double v_max = 60.0 / beta;
    const int nodes = 400000;
    const double h = v_max / nodes;
    double sum = 0.0;
    for (int n = 0; n < nodes; ++n) {
      const double v = (n + 0.5) * h;
      sum += 2.0 * 0.5 * beta * std::exp(-beta * v) * std::cos(omega * v) * h;
    }
    return ratio / (1.0 + ratio) + sum / (1.0 + ratio);
  }

  // ---- Visibility interval ----

  // tau_bound = Delta H' / (2 h_max (v_h + (rho_max / H') |v_z|)), H' = A_min - z_max (lowest
  // radar altitude minus the scene's highest surface), h_max = z_max - e_min: the edge speed
  // h/(H - h) v_h at its largest.
  inline double visibility_bound_s(double spacing_m,
                                   double radar_altitude_min_m,
                                   double z_max_m,
                                   double e_min_m,
                                   double horizontal_speed_max_mps,
                                   double rho_max_m,
                                   double vertical_speed_max_mps) {
    const double clearance = radar_altitude_min_m - z_max_m;
    const double relief = z_max_m - e_min_m;
    if (!(relief > 0.0)) return std::numeric_limits<double>::infinity();
    return spacing_m * clearance /
           (2.0 * relief *
            (horizontal_speed_max_mps + rho_max_m / clearance * std::abs(vertical_speed_max_mps)));
  }

  // The reduced form (h/H_r v_h with H_r,min = A_min - z_max), kept to show the test
  // geometry tells the two apart.
  inline double visibility_bound_reduced_s(double spacing_m,
                                           double radar_altitude_min_m,
                                           double relief_m,
                                           double horizontal_speed_mps) {
    return spacing_m * radar_altitude_min_m / (2.0 * relief_m * horizontal_speed_mps);
  }

  // The largest whole number of ns dividing 1 s (2^a 5^b, a, b <= 9) that is <= bound; 0 when
  // the bound is below 1 ns.
  inline std::int64_t visibility_interval_ns(double bound_s) {
    std::int64_t best = 0;
    std::int64_t two = 1;
    for (int a = 0; a <= 9; ++a, two *= 2) {
      std::int64_t value = two;
      for (int b = 0; b <= 9; ++b, value *= 5) {
        if (static_cast<double>(value) <= bound_s * 1e9 * (1.0 + 1e-12))
          best = std::max(best, value);
      }
    }
    return best;
  }

  // The nearest knot of t (GPS ns): k = floor((t + tau/2) / tau), ties to the later knot.
  inline std::int64_t knot_index(std::int64_t t_ns, std::int64_t tau_ns) {
    const std::int64_t shifted = t_ns + tau_ns / 2;
    std::int64_t k = shifted / tau_ns;
    if (shifted % tau_ns != 0 && shifted < 0) --k;
    return k;
  }

  // ---- Patch spacing ----

  inline double spacing_limit_m(double bandwidth_hz,
                                double wavelength_m,
                                double aperture_angle_rad) {
    const double range = kSpeedOfLight / (2.0 * bandwidth_hz);
    if (!(aperture_angle_rad > 0.0)) return range;
    return std::min(range, wavelength_m / (2.0 * aperture_angle_rad));
  }

  // Delta = L / ceil(L / Delta_max).
  inline double patch_spacing_m(double layer_spacing_m, double limit_m) {
    const double ratio = layer_spacing_m / limit_m;
    const double n = std::max(1.0, std::ceil(ratio * (1.0 - 1e-12)));
    return layer_spacing_m / n;
  }

  // ---- Canopy layers and the uniform slab ----

  // Volume term of a uniform slab of depth d: gamma_v cos(1 - exp(-2 kappa d / cos)),
  // gamma_v = sigma_v / (2 kappa); per unit horizontal area.
  inline double slab_volume(double sigma_v, double kappa, double depth_m, double theta) {
    const double c = std::cos(theta);
    return sigma_v / (2.0 * kappa) * c * (1.0 - std::exp(-2.0 * kappa * depth_m / c));
  }

  // The expectation of the layered, dithered canopy (n layers of depth d/n, heights uniform in
  // each layer) for a plane-wave look, by Gauss-Legendre quadrature in each layer. Equal to
  // slab_volume exactly; the host check confirms the identity the GPU check relies on.
  inline double layered_volume_expectation(double sigma_v,
                                           double kappa,
                                           double depth_m,
                                           double theta,
                                           int layers) {
    static constexpr std::array<double, 5> nodes{-0.9061798459386640,
                                                 -0.5384693101056831,
                                                 0.0,
                                                 0.5384693101056831,
                                                 0.9061798459386640};
    static constexpr std::array<double, 5> weights{0.2369268850561891,
                                                   0.4786286704993665,
                                                   0.5688888888888889,
                                                   0.4786286704993665,
                                                   0.2369268850561891};
    const double c = std::cos(theta);
    const double t = depth_m / layers;
    double sum = 0.0;
    for (int j = 0; j < layers; ++j) {
      // Subdivide each layer for accuracy; the integrand is smooth.
      const int pieces = 64;
      const double h = t / pieces;
      for (int p = 0; p < pieces; ++p) {
        const double mid = j * t + (p + 0.5) * h;  // height above the slab base
        for (std::size_t q = 0; q < nodes.size(); ++q) {
          const double z = mid + 0.5 * h * nodes[q];
          sum += 0.5 * h * weights[q] * sigma_v * std::exp(-2.0 * kappa * (depth_m - z) / c);
        }
      }
    }
    return sum;
  }

  // The horizon march's horizontal path inside a slab for a carrier whose ray leaves the slab after
  // a horizontal distance x: delta_s (ceil(x / delta_s) - 1), in (x - delta_s, x].
  inline double march_slab_horizontal(double x_m, double delta_s) {
    if (!(x_m > 0.0)) return 0.0;
    return delta_s * (std::ceil(x_m / delta_s) - 1.0);
  }

}  // namespace terrain_test::mechanism_reference

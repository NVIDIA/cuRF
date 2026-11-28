// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Checks of the diffuse law and the tile points (po/diffuse_math.hpp): pattern
// normalization against hemisphere quadrature, the device law against an independent host
// reference of Sionna RT's formulas, the energy split, and the seeded stratified points.
// The first argument names the check; ctest registers each as complex_scene.diffuse.<check>.

#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <numbers>
#include <string>
#include <vector>

#include "diffuse_cuda_binding.hpp"
#include "mesh/materials.hpp"
#include "po/diffuse_math.hpp"
#include "reference/diffuse_reference.hpp"
#include "test_support.hpp"

namespace {

  namespace cs = curf::complex_scene;
  namespace ref = curf::complex_scene::reference;
  using complex_scene_test::CheckLog;

  constexpr double kNormalizationTolerance = 1e-9;
  constexpr double kReferenceRelativeTolerance = 1e-12;
  constexpr int kThetaNodes = 400;
  constexpr int kPhiNodes = 1440;

  const double kThetaGridDeg[] = {0.0, 30.0, 55.0, 75.0, 89.0};
  const int kAlphaGrid[] = {1, 4, 10, 40};
  const double kLambdaGrid[] = {0.0, 0.2, 1.0};

  double radians(double degrees) { return degrees * std::numbers::pi / 180.0; }

  curf::Vec3 vec(const ref::Direction& d) { return {d[0], d[1], d[2]}; }

  ref::Direction incidence(double theta_rad) {
    return {std::sin(theta_rad), 0.0, -std::cos(theta_rad)};
  }

  struct PatternCase {
    std::string label;
    cs::DiffuseSurface surface;
    ref::ReferenceDiffuse reference;
  };

  // Every pattern over the alpha and lambda grids, with S = 1.
  std::vector<PatternCase> pattern_cases() {
    std::vector<PatternCase> cases;
    const auto add = [&](const std::string& label,
                         cs::ScatteringPattern pattern,
                         ref::ReferencePattern reference_pattern,
                         int alpha_r,
                         int alpha_i,
                         double lambda) {
      cs::DiffuseParameters parameters;
      parameters.scattering_coefficient = 1.0;
      parameters.pattern = pattern;
      parameters.alpha_r = alpha_r;
      parameters.alpha_i = alpha_i;
      parameters.lambda_r = lambda;
      cases.push_back({label,
                       cs::diffuse_surface(parameters),
                       {1.0, reference_pattern, alpha_r, alpha_i, lambda}});
    };
    add("lambertian",
        cs::ScatteringPattern::lambertian,
        ref::ReferencePattern::lambertian,
        1,
        1,
        1);
    for (const int alpha : kAlphaGrid) {
      add("directive a" + std::to_string(alpha),
          cs::ScatteringPattern::directive,
          ref::ReferencePattern::directive,
          alpha,
          1,
          1.0);
      for (const double lambda : kLambdaGrid) {
        add("backscattering a" + std::to_string(alpha) + " L" + std::to_string(lambda),
            cs::ScatteringPattern::backscattering,
            ref::ReferencePattern::backscattering,
            alpha,
            alpha == 1 ? 10 : alpha,
            lambda);
      }
    }
    return cases;
  }

  // The plug-in's pattern integrates to 1 over the outgoing hemisphere.
  int pattern_normalization() {
    CheckLog log("complex_scene.diffuse.pattern_normalization");
    const ref::Direction normal{0.0, 0.0, 1.0};
    for (const PatternCase& entry : pattern_cases()) {
      for (const double theta_deg : kThetaGridDeg) {
        const ref::Direction incident = incidence(radians(theta_deg));
        const double integral = ref::hemisphere_integral(
            [&](const ref::Direction& scattered) {
              return cs::scattering_pattern(entry.surface,
                                            vec(incident),
                                            vec(scattered),
                                            vec(normal));
            },
            kThetaNodes,
            kPhiNodes);
        log.near_abs(entry.label + " theta " + std::to_string(theta_deg),
                     integral,
                     1.0,
                     kNormalizationTolerance);
      }
    }
    return log.finish();
  }

  // The closed-form F_alpha against quadrature of its lobe and against Sionna's formula.
  int lobe_normalization() {
    CheckLog log("complex_scene.diffuse.lobe_normalization");
    for (const int alpha : kAlphaGrid) {
      for (const double theta_deg : kThetaGridDeg) {
        const double theta = radians(theta_deg);
        const ref::Direction incident = incidence(theta);
        const ref::Direction specular{incident[0], incident[1], -incident[2]};
        const double quadrature = ref::hemisphere_integral(
            [&](const ref::Direction& scattered) {
              const double c = specular[0] * scattered[0] + specular[1] * scattered[1] +
                               specular[2] * scattered[2];
              return std::pow(0.5 * (1.0 + c), alpha);
            },
            kThetaNodes,
            kPhiNodes);
        const double closed = cs::diffuse_detail::lobe_normalization(alpha, std::cos(theta));
        const std::string label =
            "alpha " + std::to_string(alpha) + " theta " + std::to_string(theta_deg);
        log.near_rel(label + " vs quadrature", closed, quadrature, kNormalizationTolerance);
        log.near_rel(label + " vs Sionna formula",
                     closed,
                     ref::sionna_lobe_normalization(alpha, theta),
                     kReferenceRelativeTolerance);
      }
    }
    return log.finish();
  }

  // The device sigma0 and f_s against the reference, for PEC and every catalog dielectric,
  // hh and vv; and the closed-form backscatter pattern against the general pattern.
  int device_reference(const std::string& materials_path) {
    CheckLog log("complex_scene.diffuse.device_reference");
    std::vector<cs::Material> materials;
    if (!log.status_ok("load_materials", cs::load_materials(materials_path, 10e9, materials)))
      return log.finish();
    cs::Material pec;
    pec.name = "pec";
    pec.perfect_conductor = true;

    struct Expected {
      std::string label;
      double reflectivity, sigma0, pattern;
    };
    std::vector<cs::DiffuseBackscatterCase> cases;
    std::vector<Expected> expected;
    std::vector<cs::Material> surfaces{pec};
    for (const cs::Material& material : materials)
      if (!material.perfect_conductor) surfaces.push_back(material);
    const ref::Direction normal{0.0, 0.0, 1.0};
    for (const cs::Material& material : surfaces) {
      for (const PatternCase& entry : pattern_cases()) {
        for (const bool horizontal : {true, false}) {
          for (const double theta_deg : kThetaGridDeg) {
            const double theta = radians(theta_deg);
            cs::DiffuseSurface surface = entry.surface;
            surface.scattering_coefficient = 0.5;
            ref::ReferenceDiffuse reference = entry.reference;
            reference.scattering_coefficient = 0.5;
            const double reflectivity = ref::fresnel_reflectivity(material.relative_permittivity,
                                                                  material.perfect_conductor,
                                                                  horizontal,
                                                                  theta);
            cases.push_back(
                {surface,
                 {{material.relative_permittivity.real(), material.relative_permittivity.imag()},
                  material.perfect_conductor},
                 horizontal ? cs::Polarization::hh : cs::Polarization::vv,
                 std::cos(theta)});
            const ref::Direction incident = incidence(theta);
            expected.push_back({material.name + " " + entry.label + (horizontal ? " hh" : " vv") +
                                    " theta " + std::to_string(theta_deg),
                                reflectivity,
                                ref::sionna_backscatter_sigma0(reference, reflectivity, theta),
                                ref::sionna_backscatter_pattern(reference, theta)});
            // Host form: the closed-form backscatter pattern equals the plug-in's general
            // pattern. The general form forms 1 + k_r.k_s = 2 cos^2(theta_i) by cancellation
            // from double vectors, so its own relative error grows as
            // alpha_r * epsilon / cos^2(theta_i); the bound allows 8 times that.
            const double conditioning =
                8.0 * surface.alpha_r * 2.2e-16 / (std::cos(theta) * std::cos(theta));
            const double general =
                cs::scattering_pattern(surface,
                                       vec(incident),
                                       vec({-incident[0], -incident[1], -incident[2]}),
                                       vec(normal));
            log.near_rel(expected.back().label + " closed form vs general",
                         cs::backscatter_pattern(surface, std::cos(theta)),
                         general,
                         std::fmax(kReferenceRelativeTolerance, conditioning));
          }
        }
      }
    }
    std::vector<double> reflectivity, sigma0, pattern;
    if (!log.status_ok("diffuse_backscatter_cuda",
                       cs::diffuse_backscatter_cuda(cases, reflectivity, sigma0, pattern)))
      return log.finish();
    for (std::size_t i = 0; i < cases.size(); ++i) {
      log.near_rel(expected[i].label + " |Gamma|^2",
                   reflectivity[i],
                   expected[i].reflectivity,
                   kReferenceRelativeTolerance);
      log.near_rel(expected[i].label + " sigma0",
                   sigma0[i],
                   expected[i].sigma0,
                   kReferenceRelativeTolerance);
      log.near_rel(expected[i].label + " f_s",
                   pattern[i],
                   expected[i].pattern,
                   kReferenceRelativeTolerance);
    }
    return log.finish();
  }

  // Lambertian sigma0 = 4 S^2 |Gamma|^2 cos^2(theta_i), and its bound 4 cos^2 at S = 1 PEC.
  int lambertian_closed_form() {
    CheckLog log("complex_scene.diffuse.lambertian_closed_form");
    cs::DiffuseParameters parameters;
    for (const double s : {0.2, 0.5, 1.0}) {
      parameters.scattering_coefficient = s;
      const cs::DiffuseSurface surface = cs::diffuse_surface(parameters);
      for (const double theta_deg : kThetaGridDeg) {
        const double c = std::cos(radians(theta_deg));
        for (const double reflectivity : {1.0, 0.37}) {
          log.near_rel("S " + std::to_string(s) + " theta " + std::to_string(theta_deg) +
                           " |Gamma|^2 " + std::to_string(reflectivity),
                       cs::diffuse_sigma0(surface, reflectivity, c),
                       4.0 * s * s * reflectivity * c * c,
                       kReferenceRelativeTolerance);
        }
        if (s == 1.0)
          log.at_most("bound theta " + std::to_string(theta_deg),
                      cs::diffuse_sigma0(surface, 1.0, c) - 4.0 * c * c,
                      4.0 * c * c * 1e-15);
      }
    }
    parameters.scattering_coefficient = 0.0;
    log.near_abs("S = 0 gives sigma0 = 0",
                 cs::diffuse_sigma0(cs::diffuse_surface(parameters), 1.0, 0.5),
                 0.0,
                 0.0);
    log.near_abs("specular scale S = 0 is exactly 1", cs::specular_scale(0.0), 1.0, 0.0);
    log.near_rel("specular scale S = 0.6", cs::specular_scale(0.6), 0.8, 1e-15);
    return log.finish();
  }

  // Every pattern at S = 1 on PEC: sigma0 <= 4 pi cos(theta_i) max f_s, with max f_s over a
  // hemisphere grid (the backscatter direction is one of the samples).
  int energy_bound() {
    CheckLog log("complex_scene.diffuse.energy_bound");
    const ref::Direction normal{0.0, 0.0, 1.0};
    for (const PatternCase& entry : pattern_cases()) {
      for (const double theta_deg : kThetaGridDeg) {
        const double theta = radians(theta_deg);
        const ref::Direction incident = incidence(theta);
        double largest = cs::scattering_pattern(entry.surface,
                                                vec(incident),
                                                vec({-incident[0], -incident[1], -incident[2]}),
                                                vec(normal));
        for (int i = 0; i < 180; ++i) {
          const double polar = (i + 0.5) * std::numbers::pi / 360.0;
          for (int j = 0; j < 360; ++j) {
            const double azimuth = j * std::numbers::pi / 180.0;
            const ref::Direction scattered{std::sin(polar) * std::cos(azimuth),
                                           std::sin(polar) * std::sin(azimuth),
                                           std::cos(polar)};
            largest = std::fmax(
                largest,
                cs::scattering_pattern(entry.surface, vec(incident), vec(scattered), vec(normal)));
          }
        }
        const double bound = 4.0 * std::numbers::pi * std::cos(theta) * largest;
        log.at_most(entry.label + " theta " + std::to_string(theta_deg) + " sigma0 - bound",
                    cs::diffuse_sigma0(entry.surface, 1.0, std::cos(theta)) - bound,
                    bound * 1e-12);
      }
    }
    return log.finish();
  }

  // (1 - S^2)|Gamma|^2 + S^2 |Gamma|^2 * integral f_s = |Gamma|^2 for PEC and the catalog
  // dielectrics, with the plug-in's patterns.
  int energy_split(const std::string& materials_path) {
    CheckLog log("complex_scene.diffuse.energy_split");
    std::vector<cs::Material> materials;
    if (!log.status_ok("load_materials", cs::load_materials(materials_path, 10e9, materials)))
      return log.finish();
    const ref::Direction normal{0.0, 0.0, 1.0};
    const double s = 0.6;
    for (const cs::Material& material : materials) {
      for (const PatternCase& entry : pattern_cases()) {
        if (entry.label.find(" a40") != std::string::npos)
          continue;  // covered by the normalization check
        for (const double theta_deg : {30.0, 75.0}) {
          const double theta = radians(theta_deg);
          const double reflectivity = ref::fresnel_reflectivity(material.relative_permittivity,
                                                                material.perfect_conductor,
                                                                true,
                                                                theta);
          const ref::Direction incident = incidence(theta);
          const double diffuse = ref::hemisphere_integral(
              [&](const ref::Direction& scattered) {
                return cs::scattering_pattern(entry.surface,
                                              vec(incident),
                                              vec(scattered),
                                              vec(normal));
              },
              kThetaNodes,
              kPhiNodes);
          const double specular = cs::specular_scale(s) * cs::specular_scale(s) * reflectivity;
          log.near_abs(material.name + " " + entry.label + " theta " + std::to_string(theta_deg),
                       specular + s * s * reflectivity * diffuse,
                       reflectivity,
                       kNormalizationTolerance);
        }
      }
    }
    return log.finish();
  }

  // Barycentric coordinates of p in the triangle t (on its plane).
  std::array<double, 3> barycentric(const curf::Vec3 (&t)[3], const curf::Vec3& p) {
    const curf::Vec3 e1 = curf::subtract(t[1], t[0]);
    const curf::Vec3 e2 = curf::subtract(t[2], t[0]);
    const curf::Vec3 d = curf::subtract(p, t[0]);
    const double a = curf::dot(e1, e1), b = curf::dot(e1, e2), c = curf::dot(e2, e2);
    const double x = curf::dot(d, e1), y = curf::dot(d, e2);
    const double det = a * c - b * b;
    const double u = (c * x - b * y) / det;
    const double v = (a * y - b * x) / det;
    return {1.0 - u - v, u, v};
  }

  // A deterministic pseudo-random triangle of moderate shape.
  void random_triangle(std::uint64_t seed, curf::Vec3 (&t)[3]) {
    for (int k = 0; k < 3; ++k) {
      t[k] = {cs::diffuse_uniform(seed, k, 0, cs::DiffuseDraw::u) * 4.0 - 2.0,
              cs::diffuse_uniform(seed, k, 1, cs::DiffuseDraw::u) * 4.0 - 2.0,
              cs::diffuse_uniform(seed, k, 2, cs::DiffuseDraw::u) * 1.0};
    }
  }

  // Every point lies in its tile, for 10^4 tiles and levels -1..6.
  int samples_inside() {
    CheckLog log("complex_scene.diffuse.samples_inside");
    double worst = 0.0;
    std::int64_t points = 0;
    for (std::uint64_t tile = 0; tile < 10000; ++tile) {
      curf::Vec3 t[3];
      random_triangle(tile + 77, t);
      const std::int32_t levels = static_cast<std::int32_t>(tile % 8) - 1;
      const std::uint64_t count = levels < 0 ? 1 : (std::uint64_t{1} << levels);
      for (std::uint64_t j = 0; j < count; ++j) {
        const curf::Vec3 p = cs::diffuse_point(t,
                                               levels,
                                               j,
                                               cs::diffuse_uniform(5, tile, j, cs::DiffuseDraw::u),
                                               cs::diffuse_uniform(5, tile, j, cs::DiffuseDraw::v));
        const std::array<double, 3> b = barycentric(t, p);
        worst = std::fmin(worst, std::fmin(b[0], std::fmin(b[1], b[2])));
        ++points;
      }
    }
    log.at_least("smallest barycentric coordinate", worst, -1e-12);
    log.is_true("points evaluated", points > 0);
    return log.finish();
  }

  // The pieces of t after levels halvings by the tiling rule, in index order.
  void halve(const curf::Vec3 (&t)[3], int levels, std::vector<std::array<curf::Vec3, 3>>& out) {
    if (levels == 0) {
      out.push_back({t[0], t[1], t[2]});
      return;
    }
    double length[3];
    for (int e = 0; e < 3; ++e) {
      const curf::Vec3 d = curf::subtract(t[(e + 1) % 3], t[e]);
      length[e] = std::sqrt(d.x * d.x + d.y * d.y + d.z * d.z);
    }
    const int k = length[0] >= length[1] && length[0] >= length[2] ? 0
                  : length[1] >= length[2]                         ? 1
                                                                   : 2;
    const curf::Vec3 a = t[k], b = t[(k + 1) % 3], c = t[(k + 2) % 3];
    const curf::Vec3 m{0.5 * (a.x + b.x), 0.5 * (a.y + b.y), 0.5 * (a.z + b.z)};
    const curf::Vec3 first[3] = {a, m, c};
    const curf::Vec3 second[3] = {m, b, c};
    halve(first, levels - 1, out);
    halve(second, levels - 1, out);
  }

  bool inside(const std::array<curf::Vec3, 3>& piece, const curf::Vec3& p) {
    const curf::Vec3 t[3] = {piece[0], piece[1], piece[2]};
    const std::array<double, 3> b = barycentric(t, p);
    return b[0] >= -1e-12 && b[1] >= -1e-12 && b[2] >= -1e-12;
  }

  // K_t = 16: one point in each halved piece; over 10^4 seeds, uniform over 256 equal-area
  // pieces (chi-square, p > 0.01).
  int stratification() {
    CheckLog log("complex_scene.diffuse.stratification");
    const curf::Vec3 t[3] = {{0.0, 0.0, 0.0}, {3.0, 0.2, 0.0}, {0.7, 2.6, 0.1}};
    std::vector<std::array<curf::Vec3, 3>> pieces16, pieces256;
    halve(t, 4, pieces16);
    halve(t, 8, pieces256);
    std::int64_t misplaced = 0;
    std::vector<double> counts(pieces256.size(), 0.0);
    const int seeds = 10000;
    for (int seed = 1; seed <= seeds; ++seed) {
      std::vector<int> occupied(16, 0);
      for (std::uint64_t j = 0; j < 16; ++j) {
        const curf::Vec3 p = cs::diffuse_point(t,
                                               4,
                                               j,
                                               cs::diffuse_uniform(seed, 3, j, cs::DiffuseDraw::u),
                                               cs::diffuse_uniform(seed, 3, j, cs::DiffuseDraw::v));
        if (!inside(pieces16[j], p)) ++misplaced;
        for (std::size_t q = 0; q < pieces256.size(); ++q)
          if (inside(pieces256[q], p)) {
            counts[q] += 1.0;
            break;
          }
      }
    }
    log.equal("points outside their own piece", misplaced, 0);
    const double expected = 16.0 * seeds / static_cast<double>(pieces256.size());
    double chi_square = 0.0;
    for (const double c : counts) chi_square += (c - expected) * (c - expected) / expected;
    // The 0.99 quantile of chi-square with 255 degrees of freedom (Wilson-Hilferty).
    const double dof = 255.0;
    const double z = 2.3263478740408408;
    const double critical =
        dof * std::pow(1.0 - 2.0 / (9.0 * dof) + z * std::sqrt(2.0 / (9.0 * dof)), 3.0);
    log.at_most("chi-square over 256 equal-area pieces", chi_square, critical);
    return log.finish();
  }

  // The small-tile draw is unbiased, and regular tiles' represented areas sum to the area.
  int tile_counts() {
    CheckLog log("complex_scene.diffuse.tile_counts");
    const double density = 16.0;
    double kept = 0.0, kept_expected = 0.0, kept_variance = 0.0;
    double area = 0.0, area_true = 0.0, area_variance = 0.0;
    for (std::uint64_t tile = 0; tile < 100000; ++tile) {
      const double x = cs::diffuse_uniform(99, tile, 0, cs::DiffuseDraw::phase);  // A rho in (0, 1)
      const double tile_area = x / density;
      std::uint32_t count = 0;
      std::int32_t levels = 0;
      double weight = 0.0;
      cs::diffuse_tile_count(tile_area, density, 7, tile, 30, count, levels, weight);
      kept += count;
      kept_expected += x;
      kept_variance += x * (1.0 - x);
      area += count * weight;
      area_true += tile_area;
      area_variance += x * (1.0 - x) / (density * density);
    }
    log.at_most("kept count within 3 standard errors",
                std::fabs(kept - kept_expected),
                3.0 * std::sqrt(kept_variance));
    log.at_most("represented area within 3 standard errors",
                std::fabs(area - area_true),
                3.0 * std::sqrt(area_variance));

    std::int64_t bad_counts = 0;
    double worst_area = 0.0;
    for (std::uint64_t tile = 0; tile < 10000; ++tile) {
      const double tile_area = 0.0625 + 8.0 * cs::diffuse_uniform(11, tile, 0, cs::DiffuseDraw::v);
      std::uint32_t count = 0;
      std::int32_t levels = 0;
      double weight = 0.0;
      if (!cs::diffuse_tile_count(tile_area, density, 7, tile, 30, count, levels, weight)) {
        ++bad_counts;
        continue;
      }
      const double x = tile_area * density;
      if (count != (1u << levels) || count < x || count >= 2.0 * x) ++bad_counts;
      worst_area = std::fmax(worst_area, std::fabs(count * weight - tile_area) / tile_area);
    }
    log.equal("regular tiles with a wrong power-of-two count", bad_counts, 0);
    log.at_most("regular tiles: represented area against the tile area", worst_area, 1e-12);
    std::uint32_t count = 0;
    std::int32_t levels = 0;
    double weight = 0.0;
    log.is_true("a count beyond max_levels is refused",
                !cs::diffuse_tile_count(1e6, 16.0, 7, 0, 10, count, levels, weight));
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::string materials_path = argc > 2 ? argv[2] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"pattern_normalization", pattern_normalization},
      {"lobe_normalization", lobe_normalization},
      {"device_reference", [&] { return device_reference(materials_path); }},
      {"lambertian_closed_form", lambertian_closed_form},
      {"energy_split", [&] { return energy_split(materials_path); }},
      {"energy_bound", energy_bound},
      {"samples_inside", samples_inside},
      {"stratification", stratification},
      {"tile_counts", tile_counts},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_diffuse_test <check> [materials.json]\n";
    return 2;
  }
  return found->second();
}

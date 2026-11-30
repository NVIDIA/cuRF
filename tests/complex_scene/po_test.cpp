// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Single-bounce PO checks against closed-form physics (flat plate, plate sinc^2
// pattern, sphere), the phase and amplitude convention of
// docs/explanation/simulation/physics/complex-scene-scattering.md, the triangle amplitude against
// the PO integral by quadrature, and the CUDA path against the host reference. The first argument
// names the check; ctest registers each as complex_scene.po.<check>.

#include <cstdlib>
#include <curf/core/constants.hpp>
#include <functional>
#include <iterator>
#include <map>

#include "mesh/materials.hpp"
#include "mesh/mesh.hpp"
#include "mesh/procedural.hpp"
#include "po/triangle_po.hpp"
#include "po/triangle_po_cuda.hpp"
#include "po_cuda_binding.hpp"
#include "reference/po_host_reference.hpp"
#include "test_support.hpp"

namespace {

  namespace cs = curf::complex_scene;
  namespace support = complex_scene_test;
  using complex_scene_test::CheckLog;
  using complex_scene_test::Triangle;
  using complex_scene_test::Vec3;
  using Complex = std::complex<double>;

  // Plate of the pattern checks: width a along x (the scan side), height b along y.
  constexpr double kPlateWidthM = 0.5;
  constexpr double kPlateHeightM = 0.3;
  constexpr int kPlateSubdivisions = 4;
  // Far enough that the plane-wave closed forms hold whether s_hat is taken from r0 or
  // from each triangle: the curvature phase 2k |x|^2 / (2R) is below 1e-7 rad at 16 GHz.
  constexpr double kFarRangeM = 1e9;

  constexpr std::array<cs::Polarization, 2> kPolarizations{cs::Polarization::hh,
                                                           cs::Polarization::vv};

  const char* polarization_name(cs::Polarization polarization) {
    return polarization == cs::Polarization::hh ? "hh" : "vv";
  }

  std::string ghz(double frequency_hz) {
    std::ostringstream text;
    text << frequency_hz / 1e9 << " GHz";
    return text.str();
  }

  std::string degrees(double angle_rad) {
    std::ostringstream text;
    text << std::setprecision(6) << angle_rad * 180.0 / support::kPi << " deg";
    return text.str();
  }

  cs::Material pec() {
    cs::Material material;
    material.name = "pec";
    material.perfect_conductor = true;
    return material;
  }

  cs::PoRequest request_toward(const Vec3& direction,
                               double range_m,
                               const Vec3& reference_m,
                               double frequency_hz,
                               cs::Polarization polarization) {
    cs::PoRequest request;
    request.radar_m = support::add(reference_m, support::scale(support::unit(direction), range_m));
    request.reference_m = reference_m;
    request.frequency_hz = frequency_hz;
    request.polarization = polarization;
    return request;
  }

  Complex triangle_amplitude(const Triangle& vertices,
                             const cs::Material& material,
                             const cs::PoRequest& request) {
    return cs::reference::triangle_po_amplitude(vertices[0],
                                                vertices[1],
                                                vertices[2],
                                                material,
                                                request);
  }

  // Coherent sum over every triangle of a flat, unshadowed mesh.
  Complex summed_amplitude(const cs::TriangleMesh& mesh, const cs::PoRequest& request) {
    const cs::Material material = pec();
    Complex sum{0.0, 0.0};
    for (std::size_t index = 0; index < mesh.triangles.size(); ++index) {
      sum += triangle_amplitude(support::mesh_triangle(mesh, index), material, request);
    }
    return sum;
  }

  double sinc(double x) { return x == 0.0 ? 1.0 : std::sin(x) / x; }

  // Monostatic PO of a flat PEC rectangle, scanned by theta in the plane that contains
  // the side of length a:
  //   sigma = 4 pi (A cos theta)^2 / lambda^2 * sinc^2(k a sin theta).
  double plate_rcs_m2(double side_a_m, double area_m2, double theta_rad, double frequency_hz) {
    const double lambda_m = support::wavelength_m(frequency_hz);
    const double aperture = area_m2 * std::cos(theta_rad);
    const double pattern =
        sinc(support::wave_number(frequency_hz) * side_a_m * std::sin(theta_rad));
    return 4.0 * support::kPi * aperture * aperture / (lambda_m * lambda_m) * pattern * pattern;
  }

  Vec3 xz_direction(double theta_rad) { return {std::sin(theta_rad), 0.0, std::cos(theta_rad)}; }

  double plate_rcs_measured_m2(const cs::TriangleMesh& plate,
                               double theta_rad,
                               double frequency_hz,
                               cs::Polarization polarization) {
    const cs::PoRequest request =
        request_toward(xz_direction(theta_rad), kFarRangeM, {0, 0, 0}, frequency_hz, polarization);
    return std::norm(summed_amplitude(plate, request));
  }

  int plate_normal_incidence() {
    CheckLog log("complex_scene.po.plate_normal_incidence");
    const cs::TriangleMesh plate = cs::make_plate(kPlateWidthM, kPlateHeightM, kPlateSubdivisions);
    log.note(std::to_string(plate.triangles.size()) + " triangles");
    log.at_least("triangles in the plate", static_cast<double>(plate.triangles.size()), 4.0);
    const double area_m2 = kPlateWidthM * kPlateHeightM;
    for (const double frequency_hz : {10e9, 3e9, 8e9, 16e9}) {
      const double lambda_m = support::wavelength_m(frequency_hz);
      const double expected_m2 = 4.0 * support::kPi * area_m2 * area_m2 / (lambda_m * lambda_m);
      for (const cs::Polarization polarization : kPolarizations) {
        const Complex amplitude = summed_amplitude(
            plate,
            request_toward({0, 0, 1}, kFarRangeM, {0, 0, 0}, frequency_hz, polarization));
        const std::string label = ghz(frequency_hz) + " " + polarization_name(polarization);
        log.near_abs(label + " sigma / (4 pi A^2 / lambda^2) in dB",
                     support::to_db(std::norm(amplitude) / expected_m2),
                     0.0,
                     0.01);
        log.near_abs(label + " arg S (real positive)", std::arg(amplitude), 0.0, 1e-6);
      }
    }
    return log.finish();
  }

  // 0.1 dB where the closed form is above -20 dB of the broadside peak at that
  // frequency; both polarizations; HH and VV equal for PEC.
  void check_pattern_point(CheckLog& log,
                           const cs::TriangleMesh& plate,
                           double theta_rad,
                           double frequency_hz,
                           double& worst_db,
                           double& worst_polarization_difference,
                           std::int64_t& compared) {
    const double area_m2 = kPlateWidthM * kPlateHeightM;
    const double expected_m2 = plate_rcs_m2(kPlateWidthM, area_m2, theta_rad, frequency_hz);
    const double peak_m2 = plate_rcs_m2(kPlateWidthM, area_m2, 0.0, frequency_hz);
    std::array<Complex, 2> amplitudes;
    for (std::size_t index = 0; index < kPolarizations.size(); ++index) {
      amplitudes[index] = summed_amplitude(plate,
                                           request_toward(xz_direction(theta_rad),
                                                          kFarRangeM,
                                                          {0, 0, 0},
                                                          frequency_hz,
                                                          kPolarizations[index]));
    }
    const double polarization_difference =
        std::abs(amplitudes[0] - amplitudes[1]) / std::sqrt(peak_m2);
    worst_polarization_difference =
        std::max(worst_polarization_difference, polarization_difference);
    if (expected_m2 < 0.01 * peak_m2) {
      return;
    }
    ++compared;
    for (const Complex& amplitude : amplitudes) {
      const double error_db = std::abs(support::to_db(std::norm(amplitude) / expected_m2));
      if (error_db > worst_db) {
        worst_db = error_db;
        log.note("  largest so far: " + ghz(frequency_hz) + ", theta " + degrees(theta_rad) +
                 ", error " + std::to_string(error_db) + " dB");
      }
    }
  }

  // Nulls of sinc(k a sin theta): sin theta_m = m lambda / (2 a). The search window
  // runs between the neighboring sidelobe peaks, sin theta = (m -+ 1/2) lambda / (2 a),
  // which is wider than the 0.5 deg tolerance, so a misplaced null fails.
  void check_nulls(CheckLog& log, const cs::TriangleMesh& plate, double frequency_hz) {
    const double spacing = support::wavelength_m(frequency_hz) / (2.0 * kPlateWidthM);
    const double limit_rad = 30.0 * support::kPi / 180.0;
    const double step_rad = 0.005 * support::kPi / 180.0;
    for (int order = 1; order * spacing <= std::sin(limit_rad); ++order) {
      const double expected_rad = std::asin(order * spacing);
      const double low_rad = std::asin((order - 0.5) * spacing);
      const double high_rad = std::asin(std::min(1.0, (order + 0.5) * spacing));
      for (const cs::Polarization polarization : kPolarizations) {
        double best_rad = low_rad;
        double best_m2 = std::numeric_limits<double>::infinity();
        for (double theta_rad = low_rad; theta_rad <= high_rad; theta_rad += step_rad) {
          const double rcs_m2 = plate_rcs_measured_m2(plate, theta_rad, frequency_hz, polarization);
          if (rcs_m2 < best_m2) {
            best_m2 = rcs_m2;
            best_rad = theta_rad;
          }
        }
        log.near_abs(ghz(frequency_hz) + " " + polarization_name(polarization) + " null " +
                         std::to_string(order) + " angle (deg)",
                     best_rad * 180.0 / support::kPi,
                     expected_rad * 180.0 / support::kPi,
                     0.5);
      }
    }
  }

  int plate_pattern_angle() {
    CheckLog log("complex_scene.po.plate_pattern_angle");
    const cs::TriangleMesh plate = cs::make_plate(kPlateWidthM, kPlateHeightM, kPlateSubdivisions);
    for (const double frequency_hz : {10e9, 8e9, 12e9}) {
      double worst_db = 0.0;
      double worst_polarization_difference = 0.0;
      std::int64_t compared = 0;
      for (int step = 0; step <= 120; ++step) {
        const double theta_rad = 0.25 * step * support::kPi / 180.0;
        check_pattern_point(log,
                            plate,
                            theta_rad,
                            frequency_hz,
                            worst_db,
                            worst_polarization_difference,
                            compared);
      }
      log.note(ghz(frequency_hz) + ": " + std::to_string(compared) +
               " angles above -20 dB of the peak compared");
      log.at_most(ghz(frequency_hz) + " max |sigma error| above -20 dB (dB)", worst_db, 0.1);
      log.at_most(ghz(frequency_hz) + " max |S_hh - S_vv| / sqrt(sigma_peak)",
                  worst_polarization_difference,
                  1e-9);
      check_nulls(log, plate, frequency_hz);
    }
    return log.finish();
  }

  int plate_pattern_frequency() {
    CheckLog log("complex_scene.po.plate_pattern_frequency");
    const cs::TriangleMesh plate = cs::make_plate(kPlateWidthM, kPlateHeightM, kPlateSubdivisions);
    for (const double theta_deg : {2.0, 5.0, 10.0, 20.0}) {
      const double theta_rad = theta_deg * support::kPi / 180.0;
      double worst_db = 0.0;
      double worst_polarization_difference = 0.0;
      std::int64_t compared = 0;
      for (int step = 0; step <= 200; ++step) {
        const double frequency_hz = 8e9 + 20e6 * step;
        check_pattern_point(log,
                            plate,
                            theta_rad,
                            frequency_hz,
                            worst_db,
                            worst_polarization_difference,
                            compared);
      }
      const std::string label = "theta " + degrees(theta_rad);
      log.note(label + ": " + std::to_string(compared) +
               " frequencies (8-12 GHz) above -20 dB of the peak compared");
      log.at_most(label + " max |sigma error| above -20 dB (dB)", worst_db, 0.1);
      log.at_most(label + " max |S_hh - S_vv| / sqrt(sigma_peak)",
                  worst_polarization_difference,
                  1e-9);
    }
    return log.finish();
  }

  // Counter-clockwise equilateral triangle about the given normal.
  Triangle equilateral(const Vec3& center_m, const Vec3& normal, double side_m) {
    const Vec3 helper = std::abs(normal[0]) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
    const Vec3 first = support::unit(support::cross(normal, helper));
    const Vec3 second = support::cross(normal, first);
    const double radius_m = side_m / std::sqrt(3.0);
    Triangle vertices;
    for (int corner = 0; corner < 3; ++corner) {
      const double angle_rad = support::kPi / 2.0 + corner * 2.0 * support::kPi / 3.0;
      vertices[corner] =
          support::add(center_m,
                       support::add(support::scale(first, radius_m * std::cos(angle_rad)),
                                    support::scale(second, radius_m * std::sin(angle_rad))));
    }
    return vertices;
  }

  // A small triangle displaced by s along s_hat (toward the radar) from r0 has the
  // phase advance 2 k s relative to the same triangle at r0.
  int phase_convention() {
    CheckLog log("complex_scene.po.phase_convention");
    const cs::Material material = pec();
    const Vec3 reference_m{0.2, -0.1, 0.3};
    const Vec3 toward_radar = support::unit({0.3, -0.4, 0.866});
    const Vec3 across = support::unit(support::cross(toward_radar, {0.0, 0.0, 1.0}));
    const double tilt_rad = 30.0 * support::kPi / 180.0;
    const std::array<Vec3, 2> normals{toward_radar,
                                      support::add(support::scale(toward_radar, std::cos(tilt_rad)),
                                                   support::scale(across, std::sin(tilt_rad)))};
    for (const double frequency_hz : {10e9, 3e9}) {
      const double side_m = support::wavelength_m(frequency_hz) / 100.0;
      for (std::size_t facing = 0; facing < normals.size(); ++facing) {
        const Triangle at_reference = equilateral(reference_m, normals[facing], side_m);
        for (const cs::Polarization polarization : kPolarizations) {
          const cs::PoRequest request =
              request_toward(toward_radar, 1000.0, reference_m, frequency_hz, polarization);
          const Complex reference_amplitude = triangle_amplitude(at_reference, material, request);
          for (const double shift_m : {0.0123, -0.0377, 0.5, -1.7}) {
            const Vec3 displacement = support::scale(toward_radar, shift_m);
            const Triangle displaced{support::add(at_reference[0], displacement),
                                     support::add(at_reference[1], displacement),
                                     support::add(at_reference[2], displacement)};
            const Complex amplitude = triangle_amplitude(displaced, material, request);
            const double measured_rad = std::arg(amplitude * std::conj(reference_amplitude));
            const double expected_rad = 2.0 * support::wave_number(frequency_hz) * shift_m;
            const std::string label = ghz(frequency_hz) + (facing == 0 ? " broadside" : " tilted") +
                                      " " + polarization_name(polarization) + " shift " +
                                      std::to_string(shift_m) + " m";
            log.near_abs(label + " wrapped phase error (rad)",
                         support::wrap_phase_rad(measured_rad - expected_rad),
                         0.0,
                         1e-6);
            log.near_rel(label + " |S| unchanged",
                         std::abs(amplitude),
                         std::abs(reference_amplitude),
                         1e-9);
          }
        }
      }
    }
    return log.finish();
  }

  // ---- The PO integral of one triangle by quadrature ----

  // Gauss-Legendre nodes and weights on [0, 1], by Newton iteration on P_n.
  struct GaussRule {
    std::vector<double> nodes;
    std::vector<double> weights;
  };

  GaussRule gauss_legendre(int order) {
    GaussRule rule;
    for (int index = 0; index < order; ++index) {
      double x = std::cos(support::kPi * (index + 0.75) / (order + 0.5));
      double derivative = 0.0;
      for (int iteration = 0; iteration < 100; ++iteration) {
        double previous = 1.0;
        double value = x;
        for (int degree = 2; degree <= order; ++degree) {
          const double next =
              ((2.0 * degree - 1.0) * x * value - (degree - 1.0) * previous) / degree;
          previous = value;
          value = next;
        }
        derivative = order * (x * value - previous) / (x * x - 1.0);
        const double step = value / derivative;
        x -= step;
        if (std::abs(step) < 1e-16) break;
      }
      rule.nodes.push_back(0.5 * (1.0 - x));
      rule.weights.push_back(1.0 / ((1.0 - x * x) * derivative * derivative));
    }
    return rule;
  }

  // The specular PEC amplitude sqrt(4 pi) A (n.s) / lambda of a triangle, s the unit vector
  // from its centroid toward the radar: the largest |S| it can have at that look.
  double specular_scale(const Triangle& vertices, const Vec3& radar_m, double frequency_hz) {
    const Vec3 look =
        support::unit(support::subtract(radar_m, support::triangle_centroid(vertices)));
    return std::sqrt(4.0 * support::kPi) * support::winding_area_m2(vertices) *
           support::dot(support::winding_normal(vertices), look) /
           support::wavelength_m(frequency_hz);
  }

  // S = sqrt(4 pi) / lambda (n.s) int_A exp(+j 2k s.(x - centroid)) dA of a PEC triangle
  // facing the radar, the definition the closed form evaluates
  // (reference/po_host_reference.hpp). The integral uses the map
  // x = a + u (b - a) + u v (c - b) of the unit square, dA = 2 A u du dv, with a composite
  // Gauss-Legendre rule whose panels span at most max_panel_phase_rad of phase along each axis.
  Complex triangle_po_quadrature(const Triangle& vertices,
                                 const Vec3& radar_m,
                                 double frequency_hz,
                                 double max_panel_phase_rad) {
    static const GaussRule rule = gauss_legendre(16);
    const Vec3 centroid = support::triangle_centroid(vertices);
    const Vec3 q = support::scale(support::unit(support::subtract(radar_m, centroid)),
                                  2.0 * support::wave_number(frequency_hz));
    const double phase_a = support::dot(q, support::subtract(vertices[0], centroid));
    const double phase_u = support::dot(q, support::subtract(vertices[1], vertices[0]));
    const double phase_uv = support::dot(q, support::subtract(vertices[2], vertices[1]));
    const auto panels = [&](double span_rad) {
      return std::max(1, static_cast<int>(std::ceil(span_rad / max_panel_phase_rad)));
    };
    const int panels_u = panels(std::abs(phase_u) + std::abs(phase_uv));
    const int panels_v = panels(std::abs(phase_uv));
    Complex integral{0.0, 0.0};
    for (int pu = 0; pu < panels_u; ++pu) {
      for (std::size_t i = 0; i < rule.nodes.size(); ++i) {
        const double u = (pu + rule.nodes[i]) / panels_u;
        const double weight_u = rule.weights[i] / panels_u;
        Complex inner{0.0, 0.0};
        for (int pv = 0; pv < panels_v; ++pv) {
          for (std::size_t j = 0; j < rule.nodes.size(); ++j) {
            const double v = (pv + rule.nodes[j]) / panels_v;
            inner += rule.weights[j] / panels_v *
                     std::exp(Complex{0.0, phase_a + u * phase_u + u * v * phase_uv});
          }
        }
        integral += weight_u * u * inner;
      }
    }
    return specular_scale(vertices, radar_m, frequency_hz) * integral * 2.0;
  }

  struct QuadratureCase {
    Triangle vertices;
    Vec3 radar_m;
    double frequency_hz;
    std::string mode;
  };

  // Counter-clockwise triangle about a random normal, corner radii 2.5 mm to 50 mm, centroid
  // in the unit cube.
  Triangle random_triangle(support::SeededGenerator& generator, Vec3& normal) {
    const Vec3 centroid{generator.uniform(-1.0, 1.0),
                        generator.uniform(-1.0, 1.0),
                        generator.uniform(-1.0, 1.0)};
    normal = generator.unit_vector();
    const Vec3 helper = std::abs(normal[0]) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
    const Vec3 first = support::unit(support::cross(normal, helper));
    const Vec3 second = support::cross(normal, first);
    const double start = generator.uniform(0.0, 2.0 * support::kPi);
    const std::array<double, 3> angles{start,
                                       start + generator.uniform(0.7, 2.3),
                                       start + 2.0 * support::kPi - generator.uniform(0.7, 2.3)};
    Triangle vertices;
    for (std::size_t corner = 0; corner < 3; ++corner) {
      const double radius = generator.uniform(0.0025, 0.05);
      vertices[corner] =
          support::add(centroid,
                       support::add(support::scale(first, radius * std::cos(angles[corner])),
                                    support::scale(second, radius * std::sin(angles[corner]))));
    }
    return vertices;
  }

  // 48 random looks from 1 km to 100 km at 2 GHz to 16 GHz (|n.s| >= 0.1), and six triangles
  // each seen exactly at broadside, 1e-4 rad off it, and obliquely across edge a-b from 2 km:
  // the looks where a closed form switches to its small-argument forms.
  std::vector<QuadratureCase> quadrature_cases() {
    support::SeededGenerator generator(20261030);
    std::vector<QuadratureCase> cases;
    while (cases.size() < 48) {
      Vec3 normal;
      const Triangle vertices = random_triangle(generator, normal);
      Vec3 look = generator.unit_vector();
      const double cosine = support::dot(look, normal);
      if (std::abs(cosine) < 0.1) continue;
      if (cosine < 0.0) look = support::scale(look, -1.0);
      const double range_m = std::pow(10.0, generator.uniform(3.0, 5.0));
      cases.push_back(
          {vertices,
           support::add(support::triangle_centroid(vertices), support::scale(look, range_m)),
           generator.uniform(2e9, 16e9),
           "random"});
    }
    for (int index = 0; index < 6; ++index) {
      Vec3 normal;
      const Triangle vertices = random_triangle(generator, normal);
      const Vec3 centroid = support::triangle_centroid(vertices);
      const double frequency_hz = generator.uniform(2e9, 16e9);
      const Vec3 helper = std::abs(normal[0]) < 0.9 ? Vec3{1.0, 0.0, 0.0} : Vec3{0.0, 1.0, 0.0};
      const Vec3 first = support::unit(support::cross(normal, helper));
      const Vec3 edge = support::unit(support::subtract(vertices[1], vertices[0]));
      const Vec3 across = support::cross(normal, edge);
      const auto radar_along = [&](const Vec3& direction) {
        return support::add(centroid, support::scale(support::unit(direction), 2.0e3));
      };
      cases.push_back({vertices, radar_along(normal), frequency_hz, "broadside"});
      cases.push_back({vertices,
                       radar_along(support::add(normal, support::scale(first, 1e-4))),
                       frequency_hz,
                       "near broadside"});
      cases.push_back({vertices,
                       radar_along(support::add(normal, support::scale(across, 0.4))),
                       frequency_hz,
                       "across an edge"});
    }
    return cases;
  }

  // The closed-form amplitude of single PEC triangles against the PO integral by quadrature,
  // both referenced to the centroid, in units of the triangle's specular amplitude. The
  // quadrature is checked against itself at half the panel phase.
  int triangle_quadrature() {
    CheckLog log("complex_scene.po.triangle_quadrature");
    const cs::Material material = pec();
    double worst_quadrature = 0.0;
    std::map<std::string, double> worst_by_mode;
    const std::vector<QuadratureCase> cases = quadrature_cases();
    for (const QuadratureCase& entry : cases) {
      const double scale = specular_scale(entry.vertices, entry.radar_m, entry.frequency_hz);
      const Complex quadrature =
          triangle_po_quadrature(entry.vertices, entry.radar_m, entry.frequency_hz, 2.0);
      const Complex finer =
          triangle_po_quadrature(entry.vertices, entry.radar_m, entry.frequency_hz, 1.0);
      worst_quadrature = std::max(worst_quadrature, std::abs(quadrature - finer) / scale);
      double& worst = worst_by_mode[entry.mode];
      for (const cs::Polarization polarization : kPolarizations) {
        cs::PoRequest request;
        request.radar_m = entry.radar_m;
        request.reference_m = support::triangle_centroid(entry.vertices);
        request.frequency_hz = entry.frequency_hz;
        request.polarization = polarization;
        const Complex amplitude = triangle_amplitude(entry.vertices, material, request);
        worst = std::max(worst, std::abs(amplitude - quadrature) / scale);
      }
    }
    log.note(std::to_string(cases.size()) + " triangles, both polarizations");
    log.at_most("quadrature at 2 rad against 1 rad panels, of the specular amplitude",
                worst_quadrature,
                1e-12);
    for (const auto& [mode, worst] : worst_by_mode) {
      log.at_most(mode + ": max |S - quadrature|, of the specular amplitude", worst, 1e-11);
    }
    return log.finish();
  }

  // ---- GPU checks: mesh_po_amplitude_host shadows with OptiX ----

  int mesh_plate_normal_incidence() {
    CheckLog log("complex_scene.po.mesh_plate_normal_incidence");
    const cs::TriangleMesh plate = cs::make_plate(kPlateWidthM, kPlateHeightM, kPlateSubdivisions);
    const std::vector<cs::Material> materials{pec()};
    const double area_m2 = kPlateWidthM * kPlateHeightM;
    for (const double frequency_hz : {10e9, 3e9, 8e9, 16e9}) {
      const double lambda_m = support::wavelength_m(frequency_hz);
      const double expected_m2 = 4.0 * support::kPi * area_m2 * area_m2 / (lambda_m * lambda_m);
      for (const cs::Polarization polarization : kPolarizations) {
        Complex amplitude;
        const std::string label = ghz(frequency_hz) + " " + polarization_name(polarization);
        if (!log.status_ok(
                label + " mesh_po_amplitude_host",
                cs::reference::mesh_po_amplitude_host(
                    plate,
                    materials,
                    request_toward({0, 0, 1}, kFarRangeM, {0, 0, 0}, frequency_hz, polarization),
                    amplitude))) {
          continue;
        }
        log.near_abs(label + " sigma / (4 pi A^2 / lambda^2) in dB",
                     support::to_db(std::norm(amplitude) / expected_m2),
                     0.0,
                     0.01);
        log.near_abs(label + " arg S (real positive)", std::arg(amplitude), 0.0, 1e-6);
      }
    }
    return log.finish();
  }

  // Exact PO of a smooth PEC sphere referenced to its center, for the record:
  //   sigma / (pi a^2) = beta^2 |I|^2, I = int_0^1 u e^{j beta u} du, beta = 2 k a.
  double smooth_sphere_po_ratio(double ka) {
    const double beta = 2.0 * ka;
    const Complex phase = std::exp(Complex{0.0, beta});
    const Complex integral = phase / Complex{0.0, beta} + (phase - 1.0) / (beta * beta);
    return beta * beta * std::norm(integral);
  }

  int sphere_convergence() {
    CheckLog log("complex_scene.po.sphere_convergence");
    const double radius_m = 0.1;
    const double frequency_hz = 10e9;
    const double ka = support::wave_number(frequency_hz) * radius_m;
    const double optical_m2 = support::kPi * radius_m * radius_m;
    log.at_least("ka", ka, 20.0);
    log.note("smooth-sphere PO sigma/(pi a^2) = " +
             std::to_string(support::to_db(smooth_sphere_po_ratio(ka))) + " dB (for the record)");
    const std::vector<cs::Material> materials{pec()};
    const Vec3 toward_radar{0.36, -0.48, 0.8};
    std::array<double, 2> finest_db{1e9, 1e9};
    for (int refinement = 2; refinement <= 6; ++refinement) {
      const cs::TriangleMesh sphere = cs::make_sphere(radius_m, refinement);
      for (std::size_t index = 0; index < kPolarizations.size(); ++index) {
        Complex amplitude;
        const std::string label = "refinement " + std::to_string(refinement) + " " +
                                  polarization_name(kPolarizations[index]);
        if (!log.status_ok(
                label + " mesh_po_amplitude_host",
                cs::reference::mesh_po_amplitude_host(sphere,
                                                      materials,
                                                      request_toward(toward_radar,
                                                                     1e4,
                                                                     {0, 0, 0},
                                                                     frequency_hz,
                                                                     kPolarizations[index]),
                                                      amplitude))) {
          continue;
        }
        const double ratio_db = support::to_db(std::norm(amplitude) / optical_m2);
        log.note(label + ": " + std::to_string(sphere.triangles.size()) +
                 " triangles, sigma/(pi a^2) = " + std::to_string(ratio_db) + " dB");
        if (refinement == 6) {
          finest_db[index] = ratio_db;
        }
      }
    }
    for (std::size_t index = 0; index < kPolarizations.size(); ++index) {
      log.near_abs(std::string("refinement 6 ") + polarization_name(kPolarizations[index]) +
                       " sigma/(pi a^2) in dB",
                   finest_db[index],
                   0.0,
                   0.5);
    }
    return log.finish();
  }

  // Random triangles, look angles, references and frequencies; one material per pass.
  std::vector<support::PoTriangleCase> random_cases(std::uint64_t seed, int count) {
    support::SeededGenerator generator(seed);
    std::vector<support::PoTriangleCase> cases;
    while (static_cast<int>(cases.size()) < count) {
      const Vec3 centroid_m = generator.point_in_ball({0, 0, 0}, 2.0);
      const Vec3 normal = generator.unit_vector();
      Vec3 toward_radar = generator.unit_vector();
      if (support::dot(toward_radar, normal) < 0.0) {
        toward_radar = support::scale(toward_radar, -1.0);
      }
      if (support::dot(toward_radar, normal) < 0.05) {
        continue;
      }
      const Vec3 helper = std::abs(normal[0]) < 0.9 ? Vec3{1, 0, 0} : Vec3{0, 1, 0};
      const Vec3 first = support::unit(support::cross(normal, helper));
      const Vec3 second = support::cross(normal, first);
      const double start_rad = generator.uniform(0.0, 2.0 * support::kPi);
      const std::array<double, 3> angles_rad{
          start_rad,
          start_rad + generator.uniform(0.6, 2.4),
          start_rad + 2.0 * support::kPi - generator.uniform(0.6, 2.4)};
      support::PoTriangleCase entry;
      for (int corner = 0; corner < 3; ++corner) {
        const double radius_m = std::pow(10.0, generator.uniform(-3.0, std::log10(0.3)));
        entry.vertices_m[corner] = support::add(
            centroid_m,
            support::add(support::scale(first, radius_m * std::cos(angles_rad[corner])),
                         support::scale(second, radius_m * std::sin(angles_rad[corner]))));
      }
      const Vec3 reference_m = generator.point_in_ball(centroid_m, 1.0);
      const double range_m = std::pow(10.0, generator.uniform(2.0, 5.0));
      entry.request.radar_m = support::add(centroid_m, support::scale(toward_radar, range_m));
      entry.request.reference_m = reference_m;
      entry.request.frequency_hz = std::pow(10.0, generator.uniform(9.0, std::log10(4e10)));
      entry.request.polarization =
          cases.size() % 2 == 0 ? cs::Polarization::hh : cs::Polarization::vv;
      cases.push_back(entry);
    }
    return cases;
  }

  int cuda_matches_host() {
    CheckLog log("complex_scene.po.cuda_matches_host");
    cs::Material dielectric;
    dielectric.name = "dielectric";
    dielectric.relative_permittivity = {5.24, -0.36};
    const std::array<cs::Material, 2> materials{pec(), dielectric};
    for (std::size_t pass = 0; pass < materials.size(); ++pass) {
      const cs::Material& material = materials[pass];
      const std::vector<support::PoTriangleCase> cases = random_cases(7001 + pass, 4096);
      std::vector<Complex> device_amplitudes;
      if (!log.status_ok(material.name + " CUDA evaluation",
                         support::evaluate_triangle_po_cuda(cases, material, device_amplitudes)) ||
          !log.equal(material.name + " amplitude count",
                     static_cast<std::int64_t>(device_amplitudes.size()),
                     static_cast<std::int64_t>(cases.size()))) {
        continue;
      }
      double worst_relative = 0.0;
      double worst_scaled = 0.0;
      std::int64_t near_null = 0;
      for (std::size_t index = 0; index < cases.size(); ++index) {
        const Triangle& vertices = cases[index].vertices_m;
        const Complex host = triangle_amplitude(vertices, material, cases[index].request);
        const Vec3 toward_radar = support::unit(
            support::subtract(cases[index].request.radar_m, support::triangle_centroid(vertices)));
        // Amplitude scale of this triangle: its specular PEC value sqrt(4 pi) A cos / lambda.
        const double scale = std::sqrt(4.0 * support::kPi) * support::winding_area_m2(vertices) *
                             support::dot(support::winding_normal(vertices), toward_radar) /
                             support::wavelength_m(cases[index].request.frequency_hz);
        const double difference = std::abs(device_amplitudes[index] - host);
        worst_scaled = std::max(worst_scaled, difference / scale);
        if (std::abs(host) < 1e-2 * scale) {
          ++near_null;
          continue;
        }
        worst_relative = std::max(worst_relative, difference / std::abs(host));
      }
      log.note(material.name + ": " + std::to_string(cases.size()) + " cases, " +
               std::to_string(near_null) + " within 40 dB of a null use only the scaled metric");
      log.at_most(material.name + " max |S_cuda - S_host| / |S_host|", worst_relative, 1e-6);
      log.at_most(material.name + " max |S_cuda - S_host| / (sqrt(4 pi) A cos / lambda)",
                  worst_scaled,
                  1e-6);
    }
    return log.finish();
  }

  // ---- Dielectric Fresnel, PO shadowing, material lookup, CUDA batch edges and the
  // ---- off-axis reference phase ----

  constexpr Complex kLossyPermittivity{5.24, -0.36};
  constexpr Complex kLosslessPermittivity{4.0, 0.0};

  cs::Material dielectric_material(const std::string& name, Complex permittivity) {
    cs::Material material;
    material.name = name;
    material.relative_permittivity = permittivity;
    return material;
  }

  // Fresnel coefficients of a half space (exp(+j omega t), eps = eps' - j eps'', principal
  // root) at incidence theta, and the PO amplitude factor: HH -Gamma_h, VV +Gamma_v.
  //   root = sqrt(eps - sin^2 theta)
  //   Gamma_h = (cos theta - root) / (cos theta + root)          E normal to the incidence plane
  //   Gamma_v = (eps cos theta - root) / (eps cos theta + root)  E in the incidence plane
  // Both factors tend to +1 as |eps| grows, matching the PEC normalization.
  Complex fresnel_factor(Complex permittivity, double theta_rad, cs::Polarization polarization) {
    const double cosine = std::cos(theta_rad);
    const double sine = std::sin(theta_rad);
    const Complex root = std::sqrt(permittivity - sine * sine);
    if (polarization == cs::Polarization::hh) {
      return -(cosine - root) / (cosine + root);
    }
    return (permittivity * cosine - root) / (permittivity * cosine + root);
  }

  // An equilateral triangle of side lambda/10 at 10 GHz, centered on the origin, normal +z.
  // Electrically small, so its PEC amplitude has no pattern null in the angles used here.
  Triangle small_horizontal_triangle() {
    return equilateral({0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}, support::wavelength_m(10e9) / 10.0);
  }

  // S of one triangle seen from theta in the xz plane, r0 at its centroid (the origin).
  Complex horizontal_amplitude(const Triangle& vertices,
                               const cs::Material& material,
                               double theta_rad,
                               cs::Polarization polarization) {
    return triangle_amplitude(
        vertices,
        material,
        request_toward(xz_direction(theta_rad), 1e4, {0, 0, 0}, 10e9, polarization));
  }

  void check_fresnel_ratio(CheckLog& log,
                           const std::string& label,
                           Complex permittivity,
                           double theta_rad,
                           cs::Polarization polarization) {
    const Triangle vertices = small_horizontal_triangle();
    const Complex ratio = horizontal_amplitude(vertices,
                                               dielectric_material("dielectric", permittivity),
                                               theta_rad,
                                               polarization) /
                          horizontal_amplitude(vertices, pec(), theta_rad, polarization);
    const Complex expected = fresnel_factor(permittivity, theta_rad, polarization);
    log.note(label + ": |S|^2/sigma_PEC " + std::to_string(support::to_db(std::norm(ratio))) +
             " dB (expected " + std::to_string(support::to_db(std::norm(expected))) + "), phase " +
             std::to_string(std::arg(ratio)) + " rad (expected " +
             std::to_string(std::arg(expected)) + ")");
    log.near_abs(label + " |S/S_PEC - factor|", std::abs(ratio - expected), 0.0, 1e-9);
  }

  std::string permittivity_name(Complex permittivity) {
    std::ostringstream text;
    text << "eps " << permittivity.real() << (permittivity.imag() < 0 ? " - " : " + ")
         << std::abs(permittivity.imag()) << "j";
    return text.str();
  }

  int fresnel_oblique() {
    CheckLog log("complex_scene.po.fresnel_oblique");
    const double theta_rad = 40.0 * support::kPi / 180.0;
    for (const Complex permittivity : {kLossyPermittivity, kLosslessPermittivity}) {
      for (const cs::Polarization polarization : kPolarizations) {
        check_fresnel_ratio(
            log,
            permittivity_name(permittivity) + " 40 deg " + polarization_name(polarization),
            permittivity,
            theta_rad,
            polarization);
      }
    }
    return log.finish();
  }

  // At normal incidence -Gamma_h = Gamma_v = (sqrt(eps) - 1) / (sqrt(eps) + 1).
  int fresnel_normal_incidence() {
    CheckLog log("complex_scene.po.fresnel_normal_incidence");
    const Triangle vertices = small_horizontal_triangle();
    for (const Complex permittivity : {kLossyPermittivity, kLosslessPermittivity}) {
      const std::string label = permittivity_name(permittivity);
      const cs::Material material = dielectric_material("dielectric", permittivity);
      const Complex hh = horizontal_amplitude(vertices, material, 0.0, cs::Polarization::hh);
      const Complex vv = horizontal_amplitude(vertices, material, 0.0, cs::Polarization::vv);
      log.at_most(label + " |S_hh - S_vv| / |S_hh|", std::abs(hh - vv) / std::abs(hh), 1e-12);
      for (const cs::Polarization polarization : kPolarizations) {
        check_fresnel_ratio(log,
                            label + " 0 deg " + polarization_name(polarization),
                            permittivity,
                            0.0,
                            polarization);
      }
    }
    return log.finish();
  }

  // Lossless eps = 4: Gamma_v = 0 at tan theta_B = sqrt(eps) (63.435 deg); Gamma_h there
  // is -0.6, and |Gamma_h| >= 0.48 over 50-75 deg (no null).
  int fresnel_brewster() {
    CheckLog log("complex_scene.po.fresnel_brewster");
    const Triangle vertices = small_horizontal_triangle();
    const cs::Material material = dielectric_material("dielectric", kLosslessPermittivity);
    const double brewster_rad = std::atan(std::sqrt(kLosslessPermittivity.real()));
    for (const cs::Polarization polarization : kPolarizations) {
      check_fresnel_ratio(log,
                          std::string("Brewster ") + polarization_name(polarization),
                          kLosslessPermittivity,
                          brewster_rad,
                          polarization);
    }
    const auto ratio_magnitude = [&](double theta_rad, cs::Polarization polarization) {
      return std::abs(horizontal_amplitude(vertices, material, theta_rad, polarization) /
                      horizontal_amplitude(vertices, pec(), theta_rad, polarization));
    };
    log.at_most("VV |S/S_PEC| at Brewster",
                ratio_magnitude(brewster_rad, cs::Polarization::vv),
                1e-9);
    double vv_minimum = 1e300;
    double vv_minimum_rad = 0.0;
    double hh_minimum = 1e300;
    for (int step = 0; step <= 500; ++step) {
      const double theta_rad = (50.0 + 0.05 * step) * support::kPi / 180.0;
      const double vv = ratio_magnitude(theta_rad, cs::Polarization::vv);
      if (vv < vv_minimum) {
        vv_minimum = vv;
        vv_minimum_rad = theta_rad;
      }
      hh_minimum = std::min(hh_minimum, ratio_magnitude(theta_rad, cs::Polarization::hh));
    }
    log.near_abs("VV null angle over 50-75 deg (deg)",
                 vv_minimum_rad * 180.0 / support::kPi,
                 brewster_rad * 180.0 / support::kPi,
                 0.1);
    log.at_least("HH min |S/S_PEC| over 50-75 deg", hh_minimum, 0.4);
    return log.finish();
  }

  // Rectangle of side a along x and b along y in the plane z, centered on (center_x, 0, z),
  // two triangles counter-clockwise about +z, all with the given material id.
  cs::TriangleMesh rectangle(double side_a_m,
                             double side_b_m,
                             double center_x_m,
                             double z_m,
                             std::uint32_t material_id) {
    cs::TriangleMesh mesh;
    const double x0 = center_x_m - side_a_m / 2;
    const double x1 = center_x_m + side_a_m / 2;
    mesh.vertices_m = {{x0, -side_b_m / 2, z_m},
                       {x1, -side_b_m / 2, z_m},
                       {x1, side_b_m / 2, z_m},
                       {x0, side_b_m / 2, z_m}};
    mesh.triangles = {{0, 1, 2}, {0, 2, 3}};
    mesh.material_ids = {material_id, material_id};
    return mesh;
  }

  void append(cs::TriangleMesh& mesh, const cs::TriangleMesh& part) {
    const auto offset = static_cast<std::uint32_t>(mesh.vertices_m.size());
    mesh.vertices_m.insert(mesh.vertices_m.end(), part.vertices_m.begin(), part.vertices_m.end());
    for (const std::array<std::uint32_t, 3>& triangle : part.triangles) {
      mesh.triangles.push_back({triangle[0] + offset, triangle[1] + offset, triangle[2] + offset});
    }
    mesh.material_ids.insert(mesh.material_ids.end(),
                             part.material_ids.begin(),
                             part.material_ids.end());
  }

  // Closed-form PO of a flat rectangle (side a along x, area A) centered on (x_c, 0, z)
  // with factor F, r0 at the origin, scanned in the xz plane:
  //   S = F sqrt(4 pi)/lambda cos(theta) A sinc(k a sin theta) exp(+j 2k (x_c sin + z cos)).
  Complex rectangle_amplitude(double side_a_m,
                              double area_m2,
                              double center_x_m,
                              double z_m,
                              Complex factor,
                              double theta_rad,
                              double frequency_hz) {
    const double k = support::wave_number(frequency_hz);
    const double path_m = center_x_m * std::sin(theta_rad) + z_m * std::cos(theta_rad);
    return factor * std::sqrt(4.0 * support::kPi) / support::wavelength_m(frequency_hz) *
           std::cos(theta_rad) * area_m2 * sinc(k * side_a_m * std::sin(theta_rad)) *
           std::exp(Complex{0.0, 2.0 * k * path_m});
  }

  Complex mesh_amplitude(CheckLog& log,
                         const std::string& label,
                         const cs::TriangleMesh& mesh,
                         const std::vector<cs::Material>& materials,
                         double theta_rad,
                         cs::Polarization polarization) {
    Complex amplitude{0.0, 0.0};
    log.status_ok(
        label + " mesh_po_amplitude_host",
        cs::reference::mesh_po_amplitude_host(
            mesh,
            materials,
            request_toward(xz_direction(theta_rad), kFarRangeM, {0, 0, 0}, 10e9, polarization),
            amplitude));
    return amplitude;
  }

  // Rotate a point by angle_rad about the x axis (the line of sight below).
  Vec3 about_x(const Vec3& point, double angle_rad) {
    const double c = std::cos(angle_rad);
    const double s = std::sin(angle_rad);
    return {point[0], c * point[1] - s * point[2], s * point[1] + c * point[2]};
  }

  // H and V are radar axes, not face axes
  // (docs/explanation/simulation/physics/complex-scene-scattering.md): the radar looks along -x
  // from +x with the scene vertical z, so H = y. A small dielectric triangle whose normal is 50 deg
  // off the line of sight, tilted up in the xz plane (psi = 0), is rolled about the line of sight
  // by psi. Rolling the face is the same as rolling the scene vertical the other way, so both are
  // checked. With a = -Gamma_h and b = Gamma_v of the face,
  //   S_HH / S_PEC = a cos^2 psi + b sin^2 psi,  S_VV / S_PEC = a sin^2 psi + b cos^2 psi:
  // HH and VV swap at 90 deg and are equal at 45 deg. PEC does not depend on psi.
  int polarization_basis_rotation() {
    CheckLog log("complex_scene.po.polarization_basis_rotation");
    const double theta_rad = 50.0 * support::kPi / 180.0;
    const Vec3 normal = {std::cos(theta_rad), 0.0, std::sin(theta_rad)};
    const Triangle face = equilateral({0.0, 0.0, 0.0}, normal, support::wavelength_m(10e9) / 10.0);
    const cs::Material dielectric = dielectric_material("dielectric", kLossyPermittivity);
    const Complex a = fresnel_factor(kLossyPermittivity, theta_rad, cs::Polarization::hh);
    const Complex b = fresnel_factor(kLossyPermittivity, theta_rad, cs::Polarization::vv);
    log.at_least("|a - b| (the face factors differ)", std::abs(a - b), 0.1);

    std::vector<cs::TrianglePoCase> cases;
    std::vector<Complex> expected_ratios;
    for (const double psi_deg : {0.0, 30.0, 45.0, 60.0, 90.0}) {
      const double psi_rad = psi_deg * support::kPi / 180.0;
      const double c2 = std::cos(psi_rad) * std::cos(psi_rad);
      const Triangle rolled = {about_x(face[0], psi_rad),
                               about_x(face[1], psi_rad),
                               about_x(face[2], psi_rad)};
      for (const cs::Polarization polarization : kPolarizations) {
        const std::string label =
            "psi " + std::to_string(psi_deg) + " deg " + polarization_name(polarization);
        const Complex expected = polarization == cs::Polarization::hh ? a * c2 + b * (1.0 - c2)
                                                                      : a * (1.0 - c2) + b * c2;
        cs::PoRequest request = request_toward({1.0, 0.0, 0.0}, 1e4, {0, 0, 0}, 10e9, polarization);
        const Complex pec_face = triangle_amplitude(face, pec(), request);
        const Complex pec_rolled = triangle_amplitude(rolled, pec(), request);
        log.at_most(label + " PEC |S(psi) - S(0)| / |S(0)|",
                    std::abs(pec_rolled - pec_face) / std::abs(pec_face),
                    1e-12);
        const Complex rolled_ratio = triangle_amplitude(rolled, dielectric, request) / pec_rolled;
        log.note(label + ": |S/S_PEC|^2 " +
                 std::to_string(support::to_db(std::norm(rolled_ratio))) + " dB (expected " +
                 std::to_string(support::to_db(std::norm(expected))) + ")");
        log.near_abs(label + " face rolled |S/S_PEC - expected|",
                     std::abs(rolled_ratio - expected),
                     0.0,
                     1e-9);
        // The same geometry seen with the scene vertical rolled by -psi instead.
        request.up_direction = about_x({0.0, 0.0, 1.0}, -psi_rad);
        const Complex up_ratio = triangle_amplitude(face, dielectric, request) /
                                 triangle_amplitude(face, pec(), request);
        log.near_abs(label + " vertical rolled |S/S_PEC - expected|",
                     std::abs(up_ratio - expected),
                     0.0,
                     1e-9);
        cases.push_back(
            cs::make_triangle_po_case(face[0], face[1], face[2], dielectric, request, false));
        cases.push_back(
            cs::make_triangle_po_case(face[0], face[1], face[2], pec(), request, false));
        expected_ratios.push_back(expected);
      }
    }
    // The CUDA path takes the same scene vertical from the case.
    std::vector<Complex> device;
    if (log.status_ok("CUDA", cs::triangle_po_amplitudes_cuda(cases, device))) {
      double worst = 0.0;
      for (std::size_t i = 0; i < expected_ratios.size(); ++i)
        worst = std::max(worst, std::abs(device[2 * i] / device[2 * i + 1] - expected_ratios[i]));
      log.at_most("CUDA vertical rolled max |S/S_PEC - expected|", worst, 1e-9);
    }
    return log.finish();
  }

  // A 0.5 m plate 0.5 m behind a 1 m plate: every back-plate centroid is in the shadow
  // for theta <= 10 deg (its shadow moves 0.5 tan 10 deg = 0.09 m), so the mesh returns
  // the front plate's closed form. The back plate alone returns its own closed form,
  // which shows the check would see a missing shadow.
  int mesh_occlusion() {
    CheckLog log("complex_scene.po.mesh_occlusion");
    cs::TriangleMesh front_and_back = rectangle(1.0, 1.0, 0.0, 0.0, 0);
    const cs::TriangleMesh back = rectangle(0.5, 0.5, 0.0, -0.5, 0);
    append(front_and_back, back);
    front_and_back.material_names = {"pec"};
    cs::TriangleMesh back_only = back;
    back_only.material_names = {"pec"};
    const std::vector<cs::Material> materials{pec()};
    const double scale = std::sqrt(4.0 * support::kPi) * 1.0 / support::wavelength_m(10e9);
    for (const double theta_deg : {0.0, 5.0, 10.0}) {
      const double theta_rad = theta_deg * support::kPi / 180.0;
      for (const cs::Polarization polarization : kPolarizations) {
        const std::string label =
            "theta " + degrees(theta_rad) + " " + polarization_name(polarization);
        const Complex both =
            mesh_amplitude(log, label, front_and_back, materials, theta_rad, polarization);
        const Complex front = rectangle_amplitude(1.0, 1.0, 0.0, 0.0, 1.0, theta_rad, 10e9);
        log.at_most(label + " |S(front + back) - S_front closed form| / (sqrt(4 pi) A / lambda)",
                    std::abs(both - front) / scale,
                    1e-6);
        const Complex alone = mesh_amplitude(log,
                                             label + " back alone",
                                             back_only,
                                             materials,
                                             theta_rad,
                                             polarization);
        const Complex back_expected =
            rectangle_amplitude(0.5, 0.25, 0.0, -0.5, 1.0, theta_rad, 10e9);
        log.note(label + ": unshadowed back plate |S| / scale = " +
                 std::to_string(std::abs(back_expected) / scale));
        log.at_most(label + " back plate alone vs its closed form, / scale",
                    std::abs(alone - back_expected) / scale,
                    1e-6);
      }
    }
    return log.finish();
  }

  // A 0.5 x 0.3 m plate split at x = 0: left half one material, right half the other.
  // Each half is a rectangle of side a/2 centered on x = -+a/4 with its own Fresnel factor.
  int material_lookup() {
    CheckLog log("complex_scene.po.material_lookup");
    const double side_a_m = 0.5;
    const double side_b_m = 0.3;
    const double half_a_m = side_a_m / 2;
    const double theta_rad = 20.0 * support::kPi / 180.0;
    const double scale =
        std::sqrt(4.0 * support::kPi) * side_a_m * side_b_m / support::wavelength_m(10e9);
    const cs::Material dielectric = dielectric_material("dielectric", kLossyPermittivity);
    for (const bool swapped : {false, true}) {
      // Ids 0 and 1 index the materials vector; the left half has id 0.
      const std::vector<cs::Material> materials =
          swapped ? std::vector<cs::Material>{dielectric, pec()}
                  : std::vector<cs::Material>{pec(), dielectric};
      cs::TriangleMesh mesh = rectangle(half_a_m, side_b_m, -half_a_m / 2, 0.0, 0);
      append(mesh, rectangle(half_a_m, side_b_m, half_a_m / 2, 0.0, 1));
      mesh.material_names = {materials[0].name, materials[1].name};
      for (const cs::Polarization polarization : kPolarizations) {
        const Complex dielectric_factor =
            fresnel_factor(kLossyPermittivity, theta_rad, polarization);
        const Complex left_factor = swapped ? dielectric_factor : Complex{1.0, 0.0};
        const Complex right_factor = swapped ? Complex{1.0, 0.0} : dielectric_factor;
        const Complex expected = rectangle_amplitude(half_a_m,
                                                     half_a_m * side_b_m,
                                                     -half_a_m / 2,
                                                     0.0,
                                                     left_factor,
                                                     theta_rad,
                                                     10e9) +
                                 rectangle_amplitude(half_a_m,
                                                     half_a_m * side_b_m,
                                                     half_a_m / 2,
                                                     0.0,
                                                     right_factor,
                                                     theta_rad,
                                                     10e9);
        const std::string label = std::string(swapped ? "dielectric left" : "PEC left") + " " +
                                  polarization_name(polarization);
        const Complex amplitude =
            mesh_amplitude(log, label, mesh, materials, theta_rad, polarization);
        log.at_most(label + " |S - closed form| / (sqrt(4 pi) A / lambda)",
                    std::abs(amplitude - expected) / scale,
                    1e-6);
      }
    }
    return log.finish();
  }

  // The CUDA batch at counts that straddle a 256-thread block (1, 255, 257) and 0, on
  // the default stream and on a caller-created non-blocking stream; same metrics as
  // cuda_matches_host.
  int cuda_batch_edges() {
    CheckLog log("complex_scene.po.cuda_batch_edges");
    cudaStream_t stream = nullptr;
    const cudaError_t created = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    if (!log.is_true("create non-blocking stream",
                     created == cudaSuccess,
                     cudaGetErrorString(created))) {
      return log.finish();
    }
    const std::array<cs::Material, 2> materials{
        pec(),
        dielectric_material("dielectric", kLossyPermittivity)};
    for (const cudaStream_t used : {static_cast<cudaStream_t>(nullptr), stream}) {
      const std::string stream_name = used == nullptr ? "default stream" : "non-blocking stream";
      for (const int count : {1, 255, 257, 0}) {
        for (std::size_t pass = 0; pass < materials.size(); ++pass) {
          const cs::Material& material = materials[pass];
          const std::string label =
              stream_name + " " + material.name + " count " + std::to_string(count);
          const std::vector<support::PoTriangleCase> cases =
              random_cases(8001 + 10 * pass + static_cast<std::uint64_t>(count), count);
          std::vector<Complex> device_amplitudes(3, Complex{7.0, 7.0});  // stale contents
          if (!log.status_ok(
                  label + " CUDA evaluation",
                  support::evaluate_triangle_po_cuda(cases, material, device_amplitudes, used)) ||
              !log.equal(label + " amplitude count", std::ssize(device_amplitudes), count)) {
            continue;
          }
          double worst_relative = 0.0;
          double worst_scaled = 0.0;
          for (std::size_t index = 0; index < cases.size(); ++index) {
            const Triangle& vertices = cases[index].vertices_m;
            const Complex host = triangle_amplitude(vertices, material, cases[index].request);
            const Vec3 toward_radar =
                support::unit(support::subtract(cases[index].request.radar_m,
                                                support::triangle_centroid(vertices)));
            const double scale = std::sqrt(4.0 * support::kPi) *
                                 support::winding_area_m2(vertices) *
                                 support::dot(support::winding_normal(vertices), toward_radar) /
                                 support::wavelength_m(cases[index].request.frequency_hz);
            const double difference = std::abs(device_amplitudes[index] - host);
            worst_scaled = std::max(worst_scaled, difference / scale);
            if (std::abs(host) >= 1e-2 * scale) {
              worst_relative = std::max(worst_relative, difference / std::abs(host));
            }
          }
          if (count > 0) {
            log.at_most(label + " max |S_cuda - S_host| / |S_host|", worst_relative, 1e-6);
            log.at_most(label + " max |S_cuda - S_host| / scale", worst_scaled, 1e-6);
          }
        }
      }
    }
    cudaStreamDestroy(stream);
    return log.finish();
  }

  // A radar at about 300 m, off every line r0 + R s_hat used elsewhere, and a tiny PEC
  // triangle at c = r0 + d facing the radar exactly. Its own integral is then the real
  // area A, so arg S = 2k (|radar - r0| - |radar - c|), the exact reference phase of
  // triangle_po.hpp, here in long double; |S| = sqrt(4 pi) A / lambda.
  int phase_off_axis() {
    CheckLog log("complex_scene.po.phase_off_axis");
    const Vec3 radar_m{120.0, -250.0, 130.0};
    const Vec3 reference_m{0.3, 0.2, -0.1};
    const std::array<Vec3, 3> displacements{Vec3{0.7, -0.4, 0.25},
                                            Vec3{-1.3, 0.9, 0.6},
                                            Vec3{0.05, 0.02, -0.03}};
    const cs::Material material = pec();
    for (const double frequency_hz : {10e9, 35e9}) {
      const double side_m = support::wavelength_m(frequency_hz) / 100.0;
      for (const Vec3& displacement : displacements) {
        const Vec3 center_m = support::add(reference_m, displacement);
        const Vec3 toward_radar = support::unit(support::subtract(radar_m, center_m));
        const Triangle vertices = equilateral(center_m, toward_radar, side_m);

        long double to_reference = 0.0L;
        long double to_center = 0.0L;
        for (int axis = 0; axis < 3; ++axis) {
          const long double reference_offset =
              static_cast<long double>(radar_m[axis]) - reference_m[axis];
          const long double center_offset =
              static_cast<long double>(radar_m[axis]) - support::triangle_centroid(vertices)[axis];
          to_reference += reference_offset * reference_offset;
          to_center += center_offset * center_offset;
        }
        const long double difference_m = std::sqrt(to_reference) - std::sqrt(to_center);
        const long double pi = std::acos(-1.0L);
        const long double phase = 2.0L * pi * static_cast<long double>(frequency_hz) /
                                  static_cast<long double>(curf::kSpeedOfLight) * 2.0L *
                                  difference_m;
        const double expected_rad = static_cast<double>(std::remainder(phase, 2.0L * pi));

        for (const cs::Polarization polarization : kPolarizations) {
          cs::PoRequest request;
          request.radar_m = radar_m;
          request.reference_m = reference_m;
          request.frequency_hz = frequency_hz;
          request.polarization = polarization;
          const Complex amplitude = triangle_amplitude(vertices, material, request);
          std::ostringstream label;
          label << ghz(frequency_hz) << " d = (" << displacement[0] << ", " << displacement[1]
                << ", " << displacement[2] << ") " << polarization_name(polarization);
          log.near_abs(label.str() + " wrapped phase error (rad)",
                       support::wrap_phase_rad(std::arg(amplitude) - expected_rad),
                       0.0,
                       1e-9);
          log.near_rel(label.str() + " |S| = sqrt(4 pi) A / lambda",
                       std::abs(amplitude),
                       std::sqrt(4.0 * support::kPi) * support::winding_area_m2(vertices) /
                           support::wavelength_m(frequency_hz),
                       1e-9);
        }
      }
    }
    return log.finish();
  }

  // With diffuse scattering on, S reduces each tile's amplitude by sqrt(1 - S^2),
  // on the host and the device; off, S changes nothing (bit-identical).
  int diffuse_specular_scale() {
    CheckLog log("complex_scene.po.diffuse_specular_scale");
    cs::Material dielectric;
    dielectric.name = "dielectric";
    dielectric.relative_permittivity = {5.24, -0.36};
    for (const cs::Material& base : {pec(), dielectric}) {
      cs::Material scattering = base;
      scattering.diffuse.scattering_coefficient = 0.6;
      const std::vector<support::PoTriangleCase> cases = random_cases(9101, 2048);
      std::vector<cs::TrianglePoCase> plain, on, off;
      for (const support::PoTriangleCase& entry : cases) {
        const auto pack = [&](const cs::Material& material, bool diffuse) {
          return cs::make_triangle_po_case(entry.vertices_m[0],
                                           entry.vertices_m[1],
                                           entry.vertices_m[2],
                                           material,
                                           entry.request,
                                           diffuse);
        };
        plain.push_back(pack(base, false));
        on.push_back(pack(scattering, true));
        off.push_back(pack(scattering, false));
      }
      double worst_host = 0.0;
      std::int64_t off_differs = 0;
      for (std::size_t i = 0; i < cases.size(); ++i) {
        const auto reference = cs::triangle_po_case_amplitude(plain[i]);
        const auto scaled = cs::triangle_po_case_amplitude(on[i]);
        const auto unchanged = cs::triangle_po_case_amplitude(off[i]);
        if (std::abs(Complex(reference.real(), reference.imag())) > 0.0)
          worst_host = std::max(worst_host,
                                std::abs(Complex(scaled.real(), scaled.imag()) -
                                         0.8 * Complex(reference.real(), reference.imag())) /
                                    std::abs(Complex(reference.real(), reference.imag())));
        off_differs += unchanged.real() != reference.real() || unchanged.imag() != reference.imag();
      }
      log.at_most(base.name + " host: |S(S=0.6) - 0.8 S(0)| / |S(0)|", worst_host, 1e-12);
      log.equal(base.name + " host: diffuse off, S = 0.6 differs from S = 0", off_differs, 0);

      std::vector<Complex> device_plain, device_on, device_off;
      if (!log.status_ok(base.name + " CUDA",
                         cs::triangle_po_amplitudes_cuda(plain, device_plain)) ||
          !log.status_ok(base.name + " CUDA on", cs::triangle_po_amplitudes_cuda(on, device_on)) ||
          !log.status_ok(base.name + " CUDA off", cs::triangle_po_amplitudes_cuda(off, device_off)))
        continue;
      double worst_device = 0.0;
      std::int64_t device_off_differs = 0;
      for (std::size_t i = 0; i < cases.size(); ++i) {
        if (std::abs(device_plain[i]) > 0.0)
          worst_device =
              std::max(worst_device,
                       std::abs(device_on[i] - 0.8 * device_plain[i]) / std::abs(device_plain[i]));
        device_off_differs += device_off[i] != device_plain[i];
      }
      log.at_most(base.name + " CUDA: |S(S=0.6) - 0.8 S(0)| / |S(0)|", worst_device, 1e-12);
      log.equal(base.name + " CUDA: diffuse off, S = 0.6 differs from S = 0",
                device_off_differs,
                0);
    }
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"diffuse_specular_scale", diffuse_specular_scale},
      {"plate_normal_incidence", plate_normal_incidence},
      {"plate_pattern_angle", plate_pattern_angle},
      {"plate_pattern_frequency", plate_pattern_frequency},
      {"phase_convention", phase_convention},
      {"triangle_quadrature", triangle_quadrature},
      {"mesh_plate_normal_incidence", mesh_plate_normal_incidence},
      {"sphere_convergence", sphere_convergence},
      {"cuda_matches_host", cuda_matches_host},
      {"fresnel_oblique", fresnel_oblique},
      {"fresnel_normal_incidence", fresnel_normal_incidence},
      {"fresnel_brewster", fresnel_brewster},
      {"polarization_basis_rotation", polarization_basis_rotation},
      {"mesh_occlusion", mesh_occlusion},
      {"material_lookup", material_lookup},
      {"cuda_batch_edges", cuda_batch_edges},
      {"phase_off_axis", phase_off_axis},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::cerr << "usage: curf_complex_scene_po_test <check>\n";
    return 2;
  }
  return found->second();
}

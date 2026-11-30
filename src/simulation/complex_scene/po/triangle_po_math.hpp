// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The one implementation of triangle PO math, shared by the host and the CUDA
 *        kernel so both evaluate the same operations in double precision.
 *
 * TrianglePoCase is a plain layout of one (triangle, request, surface) evaluation, used
 * unchanged in host and device memory. Vectors here are the SDK's curf::Vec3
 * {x, y, z}, which has host/device helpers; complex_scene::Vec3 is the host
 * std::array form used by meshes and requests.
 */
#pragma once

#include <cmath>
#include <curf/coordinates/math.hpp>
#include <curf/core/constants.hpp>
#include <curf/core/types.hpp>

#include "mesh/geometry.hpp"
#include "mesh/materials.hpp"
#include "po/triangle_po.hpp"

#if defined(__CUDACC__)
#define CURF_COMPLEX_SCENE_HD __host__ __device__
#else
#define CURF_COMPLEX_SCENE_HD
#endif

namespace curf::complex_scene {

  struct PoSurface {
    c128 relative_permittivity;  // eps' - j eps'' (exp(+j omega t)); unused for PEC
    bool perfect_conductor;
    // The factor on the specular amplitude: sqrt(1 - S^2) when diffuse scattering is on,
    // else exactly 1.
    double specular_scale = 1.0;
    // A rough face (a surface, such as the sea) with sub-grid height deviation sigma_h (m)
    // loses coherent reflection by Miller-Brown, or Ament when ament_roughness is set; 0 is
    // smooth. Used by SBR transport (sbr/sequence_math.hpp).
    double roughness_sigma_h_m = 0.0;
    bool ament_roughness = false;
    // As an SBR exit face, radiate the magnetic current M = -n x (E_in + E_out) too, the full
    // equivalence currents of a dielectric half-space, so a specular return is exactly Gamma
    // times the PEC return. Set for every non-PEC face; a PEC face has n x E = 0 and keeps the
    // electric current alone.
    bool magnetic_current = false;
  };

  // The foam on a sea face under a wake, apart from PoSurface so that faces without a wake keep
  // its size: the covered fraction reflects with foam_permittivity, and SBR transport mixes
  // (1 - coverage) Gamma(relative_permittivity) + coverage Gamma(foam_permittivity). The default
  // is no foam.
  struct FaceFoam {
    double coverage = 0.0;
    c128 permittivity{1.0, 0.0};
  };

  // sqrt(1 - S^2): the factor on a face's specular amplitude with diffuse scattering on.
  // Exactly 1 when S = 0.
  CURF_COMPLEX_SCENE_HD inline double specular_scale(double scattering_coefficient) {
    return scattering_coefficient == 0.0
               ? 1.0
               : sqrt(fmax(1.0 - scattering_coefficient * scattering_coefficient, 0.0));
  }

  struct TrianglePoCase {
    curf::Vec3 vertices_m[3];  // counter-clockwise about the lit normal
    curf::Vec3 radar_m;
    curf::Vec3 reference_m;
    double frequency_hz;
    Polarization polarization;
    PoSurface surface;
    curf::Vec3 up_direction;  // unit scene vertical in the mesh frame; defines radar H
  };

  namespace po_detail {

    // Triangles with (b - a) x (c - a) at or below this length are degenerate and
    // contribute nothing; it is the triangle_panel geometry tolerance.
    inline constexpr double kMinimumDoubledAreaM2 = 1.0e-14;

    // Phase limit (rad) of the limiting forms: below it across the whole triangle the
    // area is integrated by quadrature, and below it along one edge that edge's
    // boundary term is integrated by quadrature instead of the closed form, whose
    // denominator vanishes there. At this limit the four-point edge rule is accurate to
    // about 5e-12, but the 4 x 4 Duffy area rule only to about 2e-9 of A, so the two
    // branches differ by up to about 4e-9 A across the threshold.
    inline constexpr double kSmallPhaseRad = 0.5;

    CURF_COMPLEX_SCENE_HD inline curf::Vec3 sum(curf::Vec3 a, curf::Vec3 b) {
      return {a.x + b.x, a.y + b.y, a.z + b.z};
    }

    CURF_COMPLEX_SCENE_HD inline curf::Vec3 scaled(curf::Vec3 a, double factor) {
      return {a.x * factor, a.y * factor, a.z * factor};
    }

    CURF_COMPLEX_SCENE_HD inline double norm(curf::Vec3 a) { return sqrt(curf::dot(a, a)); }

    // (a + b + c) / 3.
    CURF_COMPLEX_SCENE_HD inline curf::Vec3 centroid(const curf::Vec3 vertices_m[3]) {
      return scaled(sum(sum(vertices_m[0], vertices_m[1]), vertices_m[2]), 1.0 / 3.0);
    }

    // exp(+j phase).
    CURF_COMPLEX_SCENE_HD inline c128 unit_phasor(double phase_rad) {
      double sine = 0.0;
      double cosine = 0.0;
      sincos(phase_rad, &sine, &cosine);
      return {cosine, sine};
    }

    // Four-point Gauss-Legendre rule mapped to [0, 1]; the weights sum to 1.
    struct UnitIntervalRule {
      double node[4];
      double weight[4];
    };

    CURF_COMPLEX_SCENE_HD inline UnitIntervalRule gauss_legendre_4() {
      constexpr double kOuterRoot = 0.86113631159405257522;
      constexpr double kInnerRoot = 0.33998104358485626480;
      constexpr double kOuterWeight = 0.34785484513745385737;
      constexpr double kInnerWeight = 0.65214515486254614263;
      return {{0.5 * (1.0 - kOuterRoot),
               0.5 * (1.0 - kInnerRoot),
               0.5 * (1.0 + kInnerRoot),
               0.5 * (1.0 + kOuterRoot)},
              {0.5 * kOuterWeight, 0.5 * kInnerWeight, 0.5 * kInnerWeight, 0.5 * kOuterWeight}};
    }

    // int_A exp(j phase(x)) dA by Duffy quadrature: the square [0, 1]^2 maps onto the
    // triangle with barycentrics ((1 - u)(1 - v), u, (1 - u) v) and Jacobian 2 (1 - u).
    // The phase is linear, so each node's phase is the barycentric mix of the vertex
    // phases.
    CURF_COMPLEX_SCENE_HD inline c128 area_quadrature(const double vertex_phase_rad[3],
                                                      double area_m2) {
      const UnitIntervalRule rule = gauss_legendre_4();
      c128 integral{0.0, 0.0};
      for (int i = 0; i < 4; ++i) {
        const double u = rule.node[i];
        for (int j = 0; j < 4; ++j) {
          const double v = rule.node[j];
          const double weight = 2.0 * rule.weight[i] * rule.weight[j] * (1.0 - u);
          const double phase_rad = (1.0 - u) * (1.0 - v) * vertex_phase_rad[0] +
                                   u * vertex_phase_rad[1] + (1.0 - u) * v * vertex_phase_rad[2];
          integral += weight * unit_phasor(phase_rad);
        }
      }
      return area_m2 * integral;
    }

    // Gordon boundary form of int_A exp(j K.(x - centroid)) dA for an in-plane K:
    // with exp(j K.x) = div(-j K exp(j K.x) / |K|^2), the area integral becomes a sum
    // over edges e = v2 - v1 of -j (K.(e x n)) / |K|^2 * int_0^1 exp(j K.(v1 + t e)) dt,
    // where e x n is the outward conormal times |e|. The edge integral is
    //   (exp(j K.v2) - exp(j K.v1)) / (j K.e)   when |K.e| > kSmallPhaseRad,
    // and four-point quadrature otherwise.
    CURF_COMPLEX_SCENE_HD inline c128 boundary_integral(const curf::Vec3 vertices_m[3],
                                                        const double vertex_phase_rad[3],
                                                        curf::Vec3 normal,
                                                        curf::Vec3 phase_gradient) {
      const UnitIntervalRule rule = gauss_legendre_4();
      const double gradient_squared = curf::dot(phase_gradient, phase_gradient);
      c128 integral{0.0, 0.0};
      for (int first = 0; first < 3; ++first) {
        const int second = (first + 1) % 3;
        const curf::Vec3 edge_m = curf::subtract(vertices_m[second], vertices_m[first]);
        const double edge_phase_rad = curf::dot(phase_gradient, edge_m);
        const double conormal_projection = curf::dot(phase_gradient, curf::cross(edge_m, normal));
        if (fabs(edge_phase_rad) <= kSmallPhaseRad) {
          c128 edge_sum{0.0, 0.0};
          for (int i = 0; i < 4; ++i) {
            edge_sum += rule.weight[i] *
                        unit_phasor(vertex_phase_rad[first] + rule.node[i] * edge_phase_rad);
          }
          integral += c128{0.0, -conormal_projection / gradient_squared} * edge_sum;
        } else {
          const double edge_scale = -conormal_projection / (gradient_squared * edge_phase_rad);
          integral += edge_scale * (unit_phasor(vertex_phase_rad[second]) -
                                    unit_phasor(vertex_phase_rad[first]));
        }
      }
      return integral;
    }

    // Monostatic reflection factor, normalized so that PEC is +1 for both polarizations.
    // With c = cos(theta) and root = sqrt(eps - sin^2 theta), the Fresnel coefficients
    // are Gamma_h = (c - root) / (c + root) and Gamma_v = (eps c - root) / (eps c + root),
    // with PEC limits -1 and +1. As in the SBR transport (sbr/sequence_math.hpp), the
    // reflected parallel field is expressed in the outgoing basis perp x outgoing, which
    // in backscatter is -(perp x incident).
    // Relative to PEC, the co-polarized factors are therefore -Gamma_h and +Gamma_v.
    // They agree at normal incidence.
    CURF_COMPLEX_SCENE_HD inline c128 reflection_factor(const PoSurface& surface,
                                                        Polarization polarization,
                                                        double cosine) {
      if (surface.perfect_conductor) {
        return {1.0, 0.0};
      }
      const double clamped_cosine = fmin(fmax(cosine, 0.0), 1.0);
      const double sine_squared = fmin(fmax(1.0 - clamped_cosine * clamped_cosine, 0.0), 1.0);
      const c128 permittivity = surface.relative_permittivity;
      const c128 root = cuda::std::sqrt(permittivity - sine_squared);
      if (polarization == Polarization::hh) {
        return (root - clamped_cosine) / (root + clamped_cosine);
      }
      return (permittivity * clamped_cosine - root) / (permittivity * clamped_cosine + root);
    }

    // Below this length, |n x d| or |up x d| has no direction: normal incidence (the two
    // facet factors agree) or the radar at the facet's zenith (no horizontal axis).
    inline constexpr double kMinimumBasisLength = 1.0e-9;

    // cos^2 psi, with psi the angle between the radar H axis h = up x d / |up x d| (the SBR
    // antenna_axis) and the facet TE axis e = n x d / |n x d|, for the unit direction d toward
    // the radar, the unit facet normal n and the unit scene vertical up. Both axes are
    // transverse to d, so the facet basis is the radar basis rotated by psi about d.
    // 1 (the facet basis) at normal incidence, where the factors agree, and at zenith, where
    // H is undefined; there only a horizontal facet is lit, and its TE axis is horizontal.
    CURF_COMPLEX_SCENE_HD inline double radar_basis_cosine_squared(curf::Vec3 normal,
                                                                   curf::Vec3 toward_radar,
                                                                   curf::Vec3 up_direction) {
      const curf::Vec3 facet_te = curf::cross(normal, toward_radar);
      const curf::Vec3 radar_h = curf::cross(up_direction, toward_radar);
      const double facet_length = norm(facet_te);
      const double radar_length = norm(radar_h);
      if (!(facet_length > kMinimumBasisLength) || !(radar_length > kMinimumBasisLength)) {
        return 1.0;
      }
      const double cosine = curf::dot(facet_te, radar_h) / (facet_length * radar_length);
      return fmin(cosine * cosine, 1.0);
    }

    // The monostatic co-polarized factor in the radar H/V basis
    // (docs/explanation/simulation/physics/complex-scene-scattering.md). In the facet basis the
    // scattering matrix is diag(a, b), with a = reflection_factor(hh) and b =
    // reflection_factor(vv); rotated into the radar basis, S_HH = a cos^2 psi + b sin^2 psi and
    // S_VV = a sin^2 psi + b cos^2 psi. The cross term (a - b) cos psi sin psi is not modeled
    // (co-polarized carriers).
    CURF_COMPLEX_SCENE_HD inline c128 radar_basis_reflection(const PoSurface& surface,
                                                             Polarization polarization,
                                                             double cosine,
                                                             curf::Vec3 normal,
                                                             curf::Vec3 toward_radar,
                                                             curf::Vec3 up_direction) {
      if (surface.perfect_conductor) return {1.0, 0.0};
      const c128 facet_h = reflection_factor(surface, Polarization::hh, cosine);
      const c128 facet_v = reflection_factor(surface, Polarization::vv, cosine);
      const double aligned = radar_basis_cosine_squared(normal, toward_radar, up_direction);
      const double crossed = 1.0 - aligned;
      return polarization == Polarization::hh ? aligned * facet_h + crossed * facet_v
                                              : crossed * facet_h + aligned * facet_v;
    }

    // A dielectric must have a finite, passive permittivity: Im eps <= 0 under
    // exp(+j omega t); Im eps > 0 would be an active (gain) medium. PEC ignores it.
    CURF_COMPLEX_SCENE_HD inline bool surface_is_valid(const PoSurface& surface) {
      if (surface.perfect_conductor) return true;
      const double real = surface.relative_permittivity.real();
      const double imaginary = surface.relative_permittivity.imag();
      return isfinite(real) && isfinite(imaginary) && imaginary <= 0.0;
    }

    inline curf::Vec3 sdk_vector(const Vec3& value) { return {value[0], value[1], value[2]}; }

    // diffuse: whether the solver scatters diffusely; only then does the material's S
    // reduce the specular amplitude.
    inline PoSurface po_surface(const Material& material, bool diffuse) {
      PoSurface surface{
          {material.relative_permittivity.real(), material.relative_permittivity.imag()},
          material.perfect_conductor,
          diffuse ? specular_scale(material.diffuse.scattering_coefficient) : 1.0};
      surface.magnetic_current = !material.perfect_conductor;
      return surface;
    }

    // 2k (|radar - reference| - |radar - centroid|), written as
    // (|p|^2 - |p - d|^2) / (|p| + |p - d|) with p = radar - reference and
    // d = centroid - reference, so that it keeps full precision at long range.
    CURF_COMPLEX_SCENE_HD inline double reference_phase_rad(curf::Vec3 radar_m,
                                                            curf::Vec3 reference_m,
                                                            curf::Vec3 centroid_m,
                                                            double wave_number_rad_per_m) {
      const curf::Vec3 reference_to_radar_m = curf::subtract(radar_m, reference_m);
      const curf::Vec3 displacement_m = curf::subtract(centroid_m, reference_m);
      const double reference_range_m = norm(reference_to_radar_m);
      const double centroid_range_m = norm(curf::subtract(radar_m, centroid_m));
      const double squared_range_difference_m2 =
          2.0 * curf::dot(reference_to_radar_m, displacement_m) -
          curf::dot(displacement_m, displacement_m);
      return 2.0 * wave_number_rad_per_m * squared_range_difference_m2 /
             (reference_range_m + centroid_range_m);
    }

  }  // namespace po_detail

  // The amplitude of one case (the test reference reference::triangle_po_amplitude).
  CURF_COMPLEX_SCENE_HD inline c128 triangle_po_case_amplitude(const TrianglePoCase& entry) {
    const curf::Vec3* vertices_m = entry.vertices_m;
    const curf::Vec3 doubled_area_normal =
        curf::cross(curf::subtract(vertices_m[1], vertices_m[0]),
                    curf::subtract(vertices_m[2], vertices_m[0]));
    const double doubled_area_m2 = po_detail::norm(doubled_area_normal);
    if (!(doubled_area_m2 > po_detail::kMinimumDoubledAreaM2)) {
      return {0.0, 0.0};
    }
    const curf::Vec3 normal = po_detail::scaled(doubled_area_normal, 1.0 / doubled_area_m2);
    const double area_m2 = 0.5 * doubled_area_m2;
    const curf::Vec3 centroid_m = po_detail::centroid(vertices_m);

    const curf::Vec3 centroid_to_radar_m = curf::subtract(entry.radar_m, centroid_m);
    const double range_m = po_detail::norm(centroid_to_radar_m);
    if (!(range_m > 0.0)) {
      return {0.0, 0.0};
    }
    const curf::Vec3 toward_radar = po_detail::scaled(centroid_to_radar_m, 1.0 / range_m);
    const double cosine = fmin(curf::dot(toward_radar, normal), 1.0);
    if (!(cosine > 0.0)) {
      return {0.0, 0.0};
    }

    // The in-plane gradient of the two-way phase 2k s.(x - centroid).
    const double wave_number_rad_per_m = 2.0 * curf::kPi * entry.frequency_hz / curf::kSpeedOfLight;
    const curf::Vec3 phase_gradient =
        po_detail::scaled(curf::subtract(toward_radar, po_detail::scaled(normal, cosine)),
                          2.0 * wave_number_rad_per_m);
    double vertex_phase_rad[3];
    double largest_vertex_phase_rad = 0.0;
    for (int vertex = 0; vertex < 3; ++vertex) {
      vertex_phase_rad[vertex] =
          curf::dot(phase_gradient, curf::subtract(vertices_m[vertex], centroid_m));
      largest_vertex_phase_rad = fmax(largest_vertex_phase_rad, fabs(vertex_phase_rad[vertex]));
    }
    const c128 aperture_m2 =
        largest_vertex_phase_rad <= po_detail::kSmallPhaseRad
            ? po_detail::area_quadrature(vertex_phase_rad, area_m2)
            : po_detail::boundary_integral(vertices_m, vertex_phase_rad, normal, phase_gradient);

    const double amplitude_scale =
        sqrt(4.0 * curf::kPi) * entry.frequency_hz / curf::kSpeedOfLight * cosine;
    c128 reflection = po_detail::radar_basis_reflection(entry.surface,
                                                        entry.polarization,
                                                        cosine,
                                                        normal,
                                                        toward_radar,
                                                        entry.up_direction);
    if (entry.surface.specular_scale != 1.0) reflection *= entry.surface.specular_scale;
    const c128 to_reference =
        po_detail::unit_phasor(po_detail::reference_phase_rad(entry.radar_m,
                                                              entry.reference_m,
                                                              centroid_m,
                                                              wave_number_rad_per_m));
    return amplitude_scale * reflection * aperture_m2 * to_reference;
  }

  // Host-side packing of one triangle and request into a case; diffuse as for po_surface.
  inline TrianglePoCase make_triangle_po_case(const Vec3& a_m,
                                              const Vec3& b_m,
                                              const Vec3& c_m,
                                              const Material& material,
                                              const PoRequest& request,
                                              bool diffuse) {
    TrianglePoCase entry{};
    entry.vertices_m[0] = po_detail::sdk_vector(a_m);
    entry.vertices_m[1] = po_detail::sdk_vector(b_m);
    entry.vertices_m[2] = po_detail::sdk_vector(c_m);
    entry.radar_m = po_detail::sdk_vector(request.radar_m);
    entry.reference_m = po_detail::sdk_vector(request.reference_m);
    entry.frequency_hz = request.frequency_hz;
    entry.polarization = request.polarization;
    entry.surface = po_detail::po_surface(material, diffuse);
    entry.up_direction = po_detail::sdk_vector(request.up_direction);
    return entry;
  }

}  // namespace curf::complex_scene

#undef CURF_COMPLEX_SCENE_HD

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Harness of the elasticity-axis sea-clutter table checks (wake_film_sigma0_test.cu): sigma0 tables
// built with an elasticity axis (none, adaptive or explicit nodes), device probes of the
// per-patch API (surface_parameters, bragg_damping, bragg_spectrum_ratio, the sigma0 and
// breaking_fraction overloads with a PatchSurface), and the physics composite and contrast the
// checks compare. The sea's moments are the reference quadrature (sigma0_reference.hpp), so
// nothing depends on the sea plug-in.

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#include "physics/sigma0_tables.hpp"
#include "sigma0_reference.hpp"
#include "test_support.hpp"

namespace sea_clutter_test::wake_film {

  namespace sc = curf::sea_clutter;
  namespace ref = sea_clutter_test::reference;

  inline constexpr double kXBandHz = 9.65e9;
  inline constexpr double kCBandHz = 5.405e9;
  inline constexpr double kJoinK = 2.0 * ref::kPi;
  inline constexpr double kSpacing = 1.0;  // cut_k = pi rad/m
  inline constexpr double kDownwind = 0.0;
  inline constexpr double kCrosswind = 0.5 * ref::kPi;
  inline constexpr double kUpwind = ref::kPi;
  inline const std::array<double, 3> kLooks = {kDownwind, kCrosswind, kUpwind};
  inline const std::array<double, 4> kIncidencesDeg = {20.0, 30.0, 45.0, 60.0};
  inline const char* look_name(double phi) {
    return phi == kDownwind ? "downwind" : phi == kCrosswind ? "crosswind" : "upwind";
  }
  inline std::string band_name(double hz) { return hz > 8e9 ? "X" : "C"; }

  inline bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    return error == cudaSuccess || log.is_true(what, false, cudaGetErrorString(error));
  }

  // The table test's sea states by wind (sigma0_tables_test.cu).
  inline ref::SeaState sea_for_wind(double wind_mps) {
    if (wind_mps < 7.5) return {0.35, 3.5, 3.3, 10.0};
    if (wind_mps < 12.5) return {1.75, 6.5, 3.3, 10.0};
    return {5.0, 10.0, 3.3, 10.0};
  }

  struct Case {
    double frequency_hz;
    double wind_mps;
  };
  inline std::string case_name(const Case& c) {
    return band_name(c.frequency_hz) + " " + std::to_string(c.wind_mps).substr(0, 4) + " m/s";
  }

  // The sea's moments over [cut_k, join_k) and [0, cut_k).
  inline std::array<ref::SeaMoments, 2> case_moments(const Case& c) {
    const ref::SeaSpectrum sea(sea_for_wind(c.wind_mps));
    const double cut = ref::kPi / kSpacing;
    return {sea.moments(cut, kJoinK), sea.moments(0.0, cut)};
  }

  // One table build; nodes is used with ElasticityAxis::explicit_nodes.
  struct Build {
    double* moments = nullptr;
    sc::Sigma0Tables tables;
    Build() = default;
    Build(const Build&) = delete;
    Build& operator=(const Build&) = delete;
    ~Build() {
      if (moments != nullptr) cudaFree(moments);
    }
  };

  inline bool build(CheckLog& log,
                    const Case& c,
                    sc::ElasticityAxis axis,
                    const std::vector<double>& nodes,
                    cudaStream_t stream,
                    Build& out,
                    bool expect_ok = true) {
    const std::array<ref::SeaMoments, 2> moments = case_moments(c);
    std::array<double, 12> host{};
    std::copy(moments[0].begin(), moments[0].end(), host.begin());
    std::copy(moments[1].begin(), moments[1].end(), host.begin() + 6);
    if (out.moments == nullptr &&
        !cuda_ok(log,
                 "allocate moments",
                 cudaMalloc(reinterpret_cast<void**>(&out.moments), sizeof(double) * 12)))
      return false;
    if (!cuda_ok(log,
                 "upload moments",
                 cudaMemcpyAsync(out.moments,
                                 host.data(),
                                 sizeof(double) * 12,
                                 cudaMemcpyHostToDevice,
                                 stream)))
      return false;
    sc::Sigma0Inputs inputs;
    inputs.frequency_hz = c.frequency_hz;
    inputs.wind_speed_mps = c.wind_mps;
    inputs.join_k_rad_m = kJoinK;
    inputs.cut_k_rad_m = ref::kPi / kSpacing;
    inputs.intermediate_moments_device = out.moments;
    inputs.resolved_moments_device = out.moments + 6;
    inputs.elasticity_axis = axis;
    inputs.elasticity_nodes_n_m = nodes.empty() ? nullptr : nodes.data();
    inputs.elasticity_node_count = static_cast<int>(nodes.size());
    const curf::Status status = out.tables.create(inputs, stream);
    if (!expect_ok) return curf::is_ok(status);
    return log.status_ok("create " + case_name(c), status) &&
           cuda_ok(log, "synchronize the build", cudaStreamSynchronize(stream));
  }

  // ---- Device probes ----

  struct Probe {
    float theta;  // local incidence = nominal incidence (flat patch)
    float phi;    // look azimuth from the wind
    sc::PatchSurface surface;
  };

  struct ProbeOut {
    float sigma[2][4];              // [pol: hh, vv][component] with the surface
    float clean[2][4];              // the unchanged sigma0(view, ...) overload
    float breaking_fraction;        // breaking_fraction(view, surface)
    float clean_breaking_fraction;  // breaking_fraction(view)
    double tilt_up;                 // surface_parameters(view, E)
    double tilt_cross;
    double q;
    double mean_cos;
    double rho[2][2];          // bragg_damping(view, theta, phi, pol, direction, E)
    double spectrum_ratio[2];  // bragg_spectrum_ratio(view, 2 k_r sin theta, phi_d, E)
    float table_bragg[2][2];   // table_detail::bragg at the look, before (1 - q)
    float specular_e;          // table_detail::specular(P(E), theta, phi)
    float breaker_e;           // table_detail::breaker(P(E), theta, phi)
    float breaker_foam;        // table_detail::breaker with <cos>_eff = q_a <cos> / q_p
  };

  __global__ void probe_kernel(sc::TableView view, const Probe* probes, int count, ProbeOut* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const Probe& p = probes[index];
    ProbeOut& o = out[index];
    const sc::Pol pols[2] = {sc::Pol::hh, sc::Pol::vv};
    const sc::Component components[4] = {sc::Component::bragg_toward,
                                         sc::Component::bragg_away,
                                         sc::Component::specular,
                                         sc::Component::breaking};
    for (int pol = 0; pol < 2; ++pol) {
      for (int c = 0; c < 4; ++c) {
        o.sigma[pol][c] = sc::sigma0(view, p.theta, p.phi, pols[pol], components[c], p.surface);
        o.clean[pol][c] = sc::sigma0(view, p.theta, p.phi, pols[pol], components[c]);
      }
      for (int d = 0; d < 2; ++d) {
        o.rho[pol][d] = sc::bragg_damping(view,
                                          p.theta,
                                          p.phi,
                                          pols[pol],
                                          components[d],
                                          p.surface.elasticity_n_m);
        o.table_bragg[pol][d] =
            sc::table_detail::bragg(view,
                                    sc::table_detail::table_incidence_rad(p.theta),
                                    p.phi,
                                    pols[pol],
                                    d);
      }
    }
    o.breaking_fraction = sc::breaking_fraction(view, p.surface);
    o.clean_breaking_fraction = sc::breaking_fraction(view);
    const sc::SurfaceParameters surface = sc::surface_parameters(view, p.surface.elasticity_n_m);
    o.tilt_up = surface.tilt_up_slope_variance;
    o.tilt_cross = surface.tilt_cross_slope_variance;
    o.q = surface.breaking_fraction;
    o.mean_cos = surface.breaker_mean_cos;
    const double k_bragg = 2.0 * view.radar_wavenumber_rad_m * sin(static_cast<double>(p.theta));
    o.spectrum_ratio[0] =
        sc::bragg_spectrum_ratio(view, k_bragg, p.phi + ref::kPi, p.surface.elasticity_n_m);
    o.spectrum_ratio[1] = sc::bragg_spectrum_ratio(view, k_bragg, p.phi, p.surface.elasticity_n_m);
    const float incidence = sc::table_detail::table_incidence_rad(p.theta);
    o.specular_e = sc::table_detail::specular(surface, incidence, p.phi);
    o.breaker_e = sc::table_detail::breaker(surface, incidence, p.phi);
    sc::SurfaceParameters foam = surface;
    const double f = p.surface.foam_coverage;
    const double q_p = 1.0 - (1.0 - surface.breaking_fraction) * (1.0 - f);
    foam.breaker_mean_cos =
        q_p > 0.0 ? surface.breaking_fraction * surface.breaker_mean_cos / q_p : 0.0;
    o.breaker_foam = sc::table_detail::breaker(foam, incidence, p.phi);
  }

  inline bool run_probes(CheckLog& log,
                         const Build& tables,
                         const std::vector<Probe>& probes,
                         cudaStream_t stream,
                         std::vector<ProbeOut>& out) {
    const int count = static_cast<int>(probes.size());
    Probe* d_probes = nullptr;
    ProbeOut* d_out = nullptr;
    bool ok =
        cuda_ok(
            log,
            "allocate probes",
            cudaMalloc(reinterpret_cast<void**>(&d_probes), sizeof(Probe) * std::max(count, 1))) &&
        cuda_ok(
            log,
            "allocate outputs",
            cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(ProbeOut) * std::max(count, 1))) &&
        cuda_ok(log,
                "upload probes",
                cudaMemcpyAsync(d_probes,
                                probes.data(),
                                sizeof(Probe) * count,
                                cudaMemcpyHostToDevice,
                                stream));
    if (ok && count > 0) {
      probe_kernel<<<(count + 63) / 64, 64, 0, stream>>>(tables.tables.device_view(),
                                                         d_probes,
                                                         count,
                                                         d_out);
      out.resize(probes.size());
      ok = cuda_ok(log, "probe kernel", cudaGetLastError()) &&
           cuda_ok(log,
                   "download probes",
                   cudaMemcpyAsync(out.data(),
                                   d_out,
                                   sizeof(ProbeOut) * count,
                                   cudaMemcpyDeviceToHost,
                                   stream)) &&
           cuda_ok(log, "synchronize probes", cudaStreamSynchronize(stream));
    }
    cudaFree(d_probes);
    cudaFree(d_out);
    return ok;
  }

  // The physics composite of one polarization (the total the 0.05 dB bound applies to).
  inline double total(const ProbeOut& o, int pol) {
    return static_cast<double>(o.sigma[pol][0]) + o.sigma[pol][1] + o.sigma[pol][2] +
           o.sigma[pol][3];
  }
  inline double clean_total(const ProbeOut& o, int pol) {
    return static_cast<double>(o.clean[pol][0]) + o.clean[pol][1] + o.clean[pol][2] +
           o.clean[pol][3];
  }
  inline double clean_bragg_share(const ProbeOut& o, int pol) {
    return (static_cast<double>(o.clean[pol][0]) + o.clean[pol][1]) / clean_total(o, pol);
  }

  // The contrast grid: {0} and 32 log nodes from E_lo to E_hi; each node rounded to
  // float, so a patch's f32 elasticity hits it exactly.
  inline std::vector<double> contrast_nodes() {
    std::vector<double> nodes = {0.0};
    const double low = std::log(sc::kElasticityAxisLow_n_m);
    const double high = std::log(curf::sea_surface::film_modulus_cap_n_m());
    for (int i = 0; i < 32; ++i) {
      nodes.push_back(
          static_cast<double>(static_cast<float>(std::exp(low + (high - low) * i / 31.0))));
    }
    return nodes;
  }

  inline double contrast_db(double damped, double clean) {
    return 10.0 * std::log10(damped / clean);
  }

}  // namespace sea_clutter_test::wake_film

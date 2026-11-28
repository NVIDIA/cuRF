// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// complex_scene.sea_face.<check>: scene_sbr's sea faces under the wake, through the header-only
// surface/sea_film.hpp and the per-face FaceFoam of the SBR reflection.
//   roughness_ratio  r(k; E) = sum_phi B_E / sum_phi B_0 on 64 midpoint nodes against the FP64
//                    damped reference with the same nodes; r(k; 0) = 1 exactly
//   sigma_h_design   the adaptive sigma_h(E) table of build_sea_film_table, evaluated by
//                    film_sigma_h_ratio on the device, converges within the cap; its nodes match
//                    the core host evaluation, and every final interval's midpoint and quarter
//                    points interpolate within 0.5 % (floor 0.01 of the clean sigma_h) of it
//   interpolation    film_sigma_h_m: node values exact; linear in E on the first interval and in
//                    ln E after it; held above the last node
//   face_surface     sea_face_surface: no film is the clean PoSurface member by member; beta gives
//                    the core bubbly permittivity; E gives film_sigma_h_m; sea_face_foam carries f
//                    and the foam permittivity; inputs are clamped
//   foam_reflection  reflected_field with a FaceFoam mixes (1 - f) Gamma(eps) + f Gamma(eps_foam);
//                    f = 0 is the PoSurface-only reflection bitwise; the pure cases are Fresnel
// One GPU (logical device 0), selected by the caller's CUDA_VISIBLE_DEVICES.

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <curf/simulation/environment/sea_surface/effective_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/sea_water_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "../sea_clutter/test_support.hpp"
#include "../wake/shared_physics_reference.hpp"
#include "po/triangle_po_math.hpp"
#include "sbr/sequence_math.hpp"
#include "surface/sea_film.hpp"

namespace {

  namespace cs = curf::complex_scene;
  namespace ss = curf::sea_surface;
  namespace wake_ref = wake_shared_physics;
  namespace scr = sea_clutter_test::reference;
  using curf::c128;
  using sea_clutter_test::CheckLog;

  bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    return error == cudaSuccess || log.is_true(what, false, cudaGetErrorString(error));
  }

  struct HostTable {
    std::vector<double> cumulative, density;
    HostTable()
        : cumulative(ss::kKhccTransitionPanels + 1), density(ss::kKhccTransitionPanels + 1) {
      ss::build_khcc_transition_table(cumulative.data(), density.data());
    }
  };

  // The clean wind's breaking source J, by the core host builder, on the host and a device
  // copy (scene_sbr builds it on the host at prepare).
  struct SourceTable {
    std::vector<double> integral = std::vector<double>(ss::kKhccSourceNodeCount);
    double* device = nullptr;
    SourceTable(const HostTable& transition, double wind_mps) {
      ss::build_khcc_breaking_source_table(
          ss::khcc_wind(wind_mps),
          {transition.cumulative.data(), transition.density.data()},
          integral.data());
      if (cudaMalloc(reinterpret_cast<void**>(&device), sizeof(double) * integral.size()) ==
          cudaSuccess)
        cudaMemcpy(device,
                   integral.data(),
                   sizeof(double) * integral.size(),
                   cudaMemcpyHostToDevice);
    }
    SourceTable(const SourceTable&) = delete;
    SourceTable& operator=(const SourceTable&) = delete;
    ~SourceTable() {
      if (device != nullptr) cudaFree(device);
    }
    ss::KhccBreakingSourceTable host_view() const { return {integral.data()}; }
    ss::KhccBreakingSourceTable device_view() const { return {device}; }
  };

  // ---- roughness_ratio ----

  struct RatioInput {
    double wind;
    double k;
    double modulus;
    int wind_index;
  };

  __global__ void ratio_kernel(const RatioInput* in,
                               int n,
                               ss::KhccTransitionTable table,
                               const ss::KhccBreakingSourceTable* sources,
                               double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
      out[i] = cs::roughness_ratio(ss::khcc_wind(in[i].wind),
                                   table,
                                   sources[in[i].wind_index],
                                   in[i].k,
                                   in[i].modulus);
  }

  int roughness_ratio() {
    CheckLog log("complex_scene.sea_face.roughness_ratio");
    const HostTable host;
    double* d_table = nullptr;
    const std::size_t entries = host.cumulative.size();
    if (!cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_table), 2 * entries * sizeof(double))) ||
        !cuda_ok(log,
                 "upload",
                 cudaMemcpy(d_table,
                            host.cumulative.data(),
                            entries * sizeof(double),
                            cudaMemcpyHostToDevice)) ||
        !cuda_ok(log,
                 "upload",
                 cudaMemcpy(d_table + entries,
                            host.density.data(),
                            entries * sizeof(double),
                            cudaMemcpyHostToDevice)))
      return log.finish();
    const std::vector<double> winds = {3.0, 7.0, 12.0};
    std::vector<std::unique_ptr<SourceTable>> sources;
    std::vector<ss::KhccBreakingSourceTable> source_views;
    for (const double wind : winds) {
      sources.push_back(std::make_unique<SourceTable>(host, wind));
      source_views.push_back(sources.back()->device_view());
    }
    ss::KhccBreakingSourceTable* d_sources = nullptr;
    if (!cuda_ok(log,
                 "allocate J views",
                 cudaMalloc(reinterpret_cast<void**>(&d_sources),
                            sizeof(ss::KhccBreakingSourceTable) * winds.size())) ||
        !cuda_ok(log,
                 "upload J views",
                 cudaMemcpy(d_sources,
                            source_views.data(),
                            sizeof(ss::KhccBreakingSourceTable) * winds.size(),
                            cudaMemcpyHostToDevice)))
      return log.finish();
    std::vector<RatioInput> inputs;
    for (std::size_t w = 0; w < winds.size(); ++w)
      for (int i = 0; i <= 40; ++i)
        for (const double e : {0.0, 1e-4, 1e-3, 1e-2, 0.1, 1.0})
          inputs.push_back({winds[w],
                            std::pow(10.0, 0.5 + 3.0 * i / 40.0),
                            e,
                            static_cast<int>(w)});  // 3 to 3000 rad/m
    const int n = static_cast<int>(inputs.size());
    RatioInput* d_in = nullptr;
    double* d_out = nullptr;
    std::vector<double> device(inputs.size());
    if (!cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_in), sizeof(RatioInput) * n)) ||
        !cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(double) * n)) ||
        !cuda_ok(log,
                 "upload",
                 cudaMemcpy(d_in, inputs.data(), sizeof(RatioInput) * n, cudaMemcpyHostToDevice)))
      return log.finish();
    ratio_kernel<<<(n + 127) / 128, 128>>>(d_in, n, {d_table, d_table + entries}, d_sources, d_out);
    if (!cuda_ok(log, "kernel", cudaDeviceSynchronize()) ||
        !cuda_ok(log,
                 "download",
                 cudaMemcpy(device.data(), d_out, sizeof(double) * n, cudaMemcpyDeviceToHost)))
      return log.finish();
    cudaFree(d_in);
    cudaFree(d_out);
    cudaFree(d_table);
    cudaFree(d_sources);
    double worst = 0.0, worst_nodes = 0.0;
    bool exact = true;
    for (int i = 0; i < n; ++i) {
      const RatioInput& in = inputs[i];
      const double expected =
          wake_ref::roughness_ratio(in.wind, in.k, in.modulus, cs::kSeaFilmAngleNodes);
      worst = std::max(worst, std::abs(device[i] - expected) - 1e-6 * expected - 1e-9);
      worst_nodes =
          std::max(worst_nodes,
                   std::abs(expected - wake_ref::roughness_ratio(in.wind, in.k, in.modulus)));
      if (in.modulus == 0.0) exact = exact && device[i] == 1.0;
    }
    log.at_most(
        "r(k; E) on the device against the FP64 reference, 64 nodes (beyond 1e-6 rel + 1e-9)",
        worst,
        0.0);
    log.is_true("r(k; 0) = 1 exactly", exact);
    log.note("report: |r(64 nodes) - r(256 nodes)| worst " + std::to_string(worst_nodes));
    return log.finish();
  }

  // ---- sigma_h_design: the adaptive sigma_h(E) table ----

  // The bands of [k_max, 1000 k_max), 32 per decade: geometric centers and elevation moments.
  std::vector<cs::SeaFilmBand> bands(const scr::SeaSpectrum& sea, double k_max) {
    std::vector<cs::SeaFilmBand> b;
    for (int j = 0; j < 3 * cs::kSeaFilmBandsPerDecade; ++j) {
      const double low =
          k_max * std::pow(10.0, static_cast<double>(j) / cs::kSeaFilmBandsPerDecade);
      const double high =
          k_max * std::pow(10.0, static_cast<double>(j + 1) / cs::kSeaFilmBandsPerDecade);
      b.push_back({std::sqrt(low * high), sea.moments(low, high)[5]});
    }
    return b;
  }

  __global__ void film_ratio_kernel(ss::KhccWind wind,
                                    ss::KhccTransitionTable transition,
                                    ss::KhccBreakingSourceTable source,
                                    const cs::SeaFilmBand* bands,
                                    int band_count,
                                    const double* moduli,
                                    int n,
                                    double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
      out[i] = cs::film_sigma_h_ratio(wind, transition, source, bands, band_count, moduli[i]);
  }

  // The batch evaluator the test hands to build_sea_film_table: film_sigma_h_ratio on the device.
  struct DeviceRatio {
    ss::KhccWind wind;
    ss::KhccTransitionTable transition;
    ss::KhccBreakingSourceTable source;
    const cs::SeaFilmBand* bands;
    int band_count;
    curf::Status operator()(const std::vector<double>& moduli, std::vector<double>& ratios) const {
      const int n = static_cast<int>(moduli.size());
      ratios.assign(moduli.size(), 0.0);
      if (n == 0) return curf::success();
      double* d_moduli = nullptr;
      double* d_out = nullptr;
      cudaError_t error = cudaMalloc(reinterpret_cast<void**>(&d_moduli), sizeof(double) * n);
      if (error == cudaSuccess)
        error = cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(double) * n);
      if (error == cudaSuccess)
        error = cudaMemcpy(d_moduli, moduli.data(), sizeof(double) * n, cudaMemcpyHostToDevice);
      if (error == cudaSuccess) {
        film_ratio_kernel<<<(n + 63) / 64, 64>>>(wind,
                                                 transition,
                                                 source,
                                                 bands,
                                                 band_count,
                                                 d_moduli,
                                                 n,
                                                 d_out);
        error = cudaDeviceSynchronize();
      }
      if (error == cudaSuccess)
        error = cudaMemcpy(ratios.data(), d_out, sizeof(double) * n, cudaMemcpyDeviceToHost);
      cudaFree(d_moduli);
      cudaFree(d_out);
      return error == cudaSuccess
                 ? curf::success()
                 : curf::failure(curf::StatusCode::cuda_error, cudaGetErrorString(error));
    }
  };

  int sigma_h_design() {
    CheckLog log("complex_scene.sea_face.sigma_h_design");
    const auto start = std::chrono::steady_clock::now();
    const HostTable host;
    double* d_table = nullptr;
    const std::size_t entries = host.cumulative.size();
    if (!cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_table), 2 * entries * sizeof(double))) ||
        !cuda_ok(log,
                 "upload",
                 cudaMemcpy(d_table,
                            host.cumulative.data(),
                            entries * sizeof(double),
                            cudaMemcpyHostToDevice)) ||
        !cuda_ok(log,
                 "upload",
                 cudaMemcpy(d_table + entries,
                            host.density.data(),
                            entries * sizeof(double),
                            cudaMemcpyHostToDevice)))
      return log.finish();
    const ss::KhccTransitionTable device_table{d_table, d_table + entries};
    // U10 3 and 7 m/s are where B's run found the growth root crossing the dominant bands.
    const std::vector<std::pair<double, double>> cases = {{3.0, 0.5},
                                                          {3.0, 0.25},
                                                          {7.0, 0.5},
                                                          {7.0, 0.25},
                                                          {12.0, 0.5}};
    for (const auto& [wind, spacing] : cases) {
      const std::string name = "U10 " + std::to_string(wind).substr(0, 4) + " m/s, spacing " +
                               std::to_string(spacing).substr(0, 4) + " m";
      const scr::SeaSpectrum sea({wind < 7.5 ? 0.35 : 1.75, wind < 7.5 ? 3.5 : 6.5, 3.3, 10.0});
      const std::vector<cs::SeaFilmBand> b = bands(sea, wake_ref::kPi / spacing);
      cs::SeaFilmBand* d_bands = nullptr;
      if (!cuda_ok(
              log,
              "allocate bands",
              cudaMalloc(reinterpret_cast<void**>(&d_bands), sizeof(cs::SeaFilmBand) * b.size())) ||
          !cuda_ok(log,
                   "upload bands",
                   cudaMemcpy(d_bands,
                              b.data(),
                              sizeof(cs::SeaFilmBand) * b.size(),
                              cudaMemcpyHostToDevice)))
        break;
      const SourceTable source(host, wind);
      const DeviceRatio evaluate{ss::khcc_wind(wind),
                                 device_table,
                                 source.device_view(),
                                 d_bands,
                                 static_cast<int>(b.size())};
      std::vector<double> nodes, ratios;
      bool converged = false;
      const curf::Status status = cs::build_sea_film_table(evaluate, nodes, ratios, converged);
      cudaFree(d_bands);
      if (!log.status_ok("build_sea_film_table, " + name, status)) continue;
      log.is_true("adaptive table: the table converged, " + name + " (" +
                      std::to_string(nodes.size()) + " nodes)",
                  converged);
      log.at_most("adaptive table: node count <= kSeaFilmTableNodeCap, " + name,
                  static_cast<double>(nodes.size()),
                  cs::kSeaFilmTableNodeCap);
      bool shape = nodes.size() == ratios.size() && nodes.size() >= 3 && nodes[0] == 0.0 &&
                   ratios[0] == 1.0 && nodes.back() == ss::film_modulus_cap_n_m();
      for (std::size_t i = 1; i < nodes.size(); ++i) shape = shape && nodes[i] > nodes[i - 1];
      // The 128 start nodes are kept exactly.
      const double low = std::log(cs::kSeaFilmElasticityLow_n_m),
                   high = std::log(ss::film_modulus_cap_n_m());
      for (int i = 0; i < cs::kSeaFilmElasticityNodes && shape; ++i) {
        const double start_node =
            i == 0 ? cs::kSeaFilmElasticityLow_n_m
            : i == cs::kSeaFilmElasticityNodes - 1
                ? ss::film_modulus_cap_n_m()
                : std::exp(low + (high - low) * i / (cs::kSeaFilmElasticityNodes - 1));
        shape = std::find(nodes.begin(), nodes.end(), start_node) != nodes.end();
      }
      log.is_true(
          "adaptive table: node 0 = 0 with ratio 1, ascending, the 128 start nodes kept, last "
          "E_cap, " +
              name,
          shape);
      if (!shape) continue;
      // "exact" is the core film_sigma_h_ratio evaluated on the host; the core spectrum's
      // agreement with the FP64 reference is checked by wake.shared_physics.core.khcc.
      const ss::KhccWind host_wind = ss::khcc_wind(wind);
      const ss::KhccTransitionTable host_table{host.cumulative.data(), host.density.data()};
      const auto exact = [&](double modulus) {
        return cs::film_sigma_h_ratio(host_wind,
                                      host_table,
                                      source.host_view(),
                                      b.data(),
                                      static_cast<int>(b.size()),
                                      modulus);
      };
      double worst_node = 0.0;
      for (std::size_t i = 1; i < nodes.size(); ++i) {
        const double expected = exact(nodes[i]);
        worst_node =
            std::max(worst_node, std::abs(ratios[i] - expected) - 1e-12 * expected - 1e-15);
      }
      log.at_most(
          "node ratios (device) against the core host evaluation (beyond 1e-12 rel + 1e-15), " +
              name,
          worst_node,
          0.0);
      cs::SeaFilmView view{};
      view.sigma_h_m = 1.0;  // the table in units of sigma_h(0)
      view.elasticity_count = static_cast<std::int32_t>(nodes.size());
      view.elasticity_nodes_n_m = nodes.data();
      view.sigma_h_nodes_m = ratios.data();
      double worst = 0.0;
      std::string where;
      for (std::size_t i = 0; i + 1 < nodes.size(); ++i) {
        for (const double u : {0.25, 0.5, 0.75}) {
          const double e = i == 0 ? u * nodes[1]
                                  : std::exp(std::log(nodes[i]) +
                                             u * (std::log(nodes[i + 1]) - std::log(nodes[i])));
          const double reference = exact(e);
          const double error = std::abs(cs::film_sigma_h_m(view, e) - reference) /
                               std::max(reference, cs::kSeaFilmTableFloor);
          if (!(error <= worst)) {
            worst = std::isnan(error) ? std::numeric_limits<double>::infinity() : error;
            where = "E " + std::to_string(e);
          }
        }
      }
      log.at_most(
          "adaptive table: sigma_h at every final midpoint and quarter point, |interp - exact| / "
          "max(exact, 0.01), " +
              name + " (worst at " + where + ")",
          worst,
          cs::kSeaFilmTableBound);
    }
    cudaFree(d_table);
    log.note("wall time " +
             std::to_string(
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()) +
             " s");
    return log.finish();
  }

  // ---- interpolation ----

  int interpolation() {
    CheckLog log("complex_scene.sea_face.interpolation");
    const std::vector<double> nodes = {0.0, 1e-5, 1e-3, 0.1, 1.9693};
    const std::vector<double> sigma = {0.10, 0.099, 0.08, 0.05, 0.07};
    cs::SeaFilmView view{};
    view.sigma_h_m = 0.10;
    view.elasticity_count = static_cast<std::int32_t>(nodes.size());
    view.elasticity_nodes_n_m = nodes.data();
    view.sigma_h_nodes_m = sigma.data();
    bool at_nodes = true;
    for (std::size_t i = 0; i < nodes.size(); ++i)
      at_nodes = at_nodes && cs::film_sigma_h_m(view, nodes[i]) == sigma[i];
    log.is_true("node values are returned exactly", at_nodes);
    log.near_rel("first interval: linear in E",
                 cs::film_sigma_h_m(view, 0.25e-5),
                 0.75 * 0.10 + 0.25 * 0.099,
                 1e-14);
    const double w = (std::log(0.01) - std::log(1e-3)) / (std::log(0.1) - std::log(1e-3));
    log.near_rel("log interval: linear in ln E",
                 cs::film_sigma_h_m(view, 0.01),
                 (1.0 - w) * 0.08 + w * 0.05,
                 1e-14);
    log.is_true("held at the last node above it", cs::film_sigma_h_m(view, 5.0) == 0.07);
    log.is_true("E = 0 is sigma_h_m exactly", cs::film_sigma_h_m(view, 0.0) == view.sigma_h_m);
    return log.finish();
  }

  // ---- face_surface ----

  struct FaceCase {
    cs::SeaFaceFilm film;
  };

  __global__ void face_kernel(cs::PoSurface clean,
                              cs::SeaFilmView view,
                              const FaceCase* cases,
                              int n,
                              cs::PoSurface* out,
                              cs::FaceFoam* foam,
                              c128* bubbly,
                              double* sigma) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = cs::sea_face_surface(clean, view, cases[i].film);
    foam[i] = cs::sea_face_foam(view, cases[i].film);
    const double beta = fmin(fmax(cases[i].film.bubble_fraction, 0.0), ss::kBubbleVoidFractionMax);
    bubbly[i] = ss::bubbly_water_permittivity(view.water_permittivity, beta);
    sigma[i] = cs::film_sigma_h_m(view, fmax(cases[i].film.elasticity_n_m, 0.0));
  }

  int face_surface() {
    CheckLog log("complex_scene.sea_face.face_surface");
    const std::complex<double> water = ss::sea_water_permittivity(9.65e9, 15.0, 35.0);
    cs::PoSurface clean{};
    clean.relative_permittivity = {water.real(), water.imag()};
    clean.perfect_conductor = false;
    clean.specular_scale = 1.0;
    clean.roughness_sigma_h_m = 0.12;
    clean.ament_roughness = false;
    clean.magnetic_current = true;
    const std::vector<double> nodes = {0.0, 1e-5, 1e-3, 0.1, 1.9693};
    const std::vector<double> sigma_nodes = {0.12, 0.119, 0.09, 0.05, 0.06};
    double* d_nodes = nullptr;
    cudaMalloc(reinterpret_cast<void**>(&d_nodes), sizeof(double) * 10);
    cudaMemcpy(d_nodes, nodes.data(), sizeof(double) * 5, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nodes + 5, sigma_nodes.data(), sizeof(double) * 5, cudaMemcpyHostToDevice);
    cs::SeaFilmView view{};
    view.water_permittivity = clean.relative_permittivity;
    view.foam_permittivity = ss::foam_permittivity(clean.relative_permittivity, 0.95);
    view.sigma_h_m = 0.12;
    view.elasticity_count = 5;
    view.elasticity_nodes_n_m = d_nodes;
    view.sigma_h_nodes_m = d_nodes + 5;
    const std::vector<FaceCase> cases = {{{0.0, 0.0, 0.0}},
                                         {{0.01, 0.0, 0.0}},
                                         {{0.0, 0.1, 0.0}},
                                         {{0.0, 0.0, 0.4}},
                                         {{0.3, 0.2, 0.6}},
                                         {{-1.0, -0.1, -0.2}},
                                         {{3.0, 0.9, 1.7}}};
    const int n = static_cast<int>(cases.size());
    FaceCase* d_cases = nullptr;
    cs::PoSurface* d_out = nullptr;
    cs::FaceFoam* d_foam = nullptr;
    c128* d_bubbly = nullptr;
    double* d_sigma = nullptr;
    std::vector<cs::PoSurface> out(cases.size());
    std::vector<cs::FaceFoam> foams(cases.size());
    std::vector<c128> bubbly(cases.size());
    std::vector<double> sigma(cases.size());
    if (!cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_cases), sizeof(FaceCase) * n)) ||
        !cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(cs::PoSurface) * n)) ||
        !cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_foam), sizeof(cs::FaceFoam) * n)) ||
        !cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_bubbly), sizeof(c128) * n)) ||
        !cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_sigma), sizeof(double) * n)) ||
        !cuda_ok(log,
                 "upload",
                 cudaMemcpy(d_cases, cases.data(), sizeof(FaceCase) * n, cudaMemcpyHostToDevice)))
      return log.finish();
    face_kernel<<<1, 32>>>(clean, view, d_cases, n, d_out, d_foam, d_bubbly, d_sigma);
    if (!cuda_ok(log, "kernel", cudaDeviceSynchronize()) ||
        !cuda_ok(
            log,
            "download",
            cudaMemcpy(out.data(), d_out, sizeof(cs::PoSurface) * n, cudaMemcpyDeviceToHost)) ||
        !cuda_ok(
            log,
            "download",
            cudaMemcpy(foams.data(), d_foam, sizeof(cs::FaceFoam) * n, cudaMemcpyDeviceToHost)) ||
        !cuda_ok(log,
                 "download",
                 cudaMemcpy(bubbly.data(), d_bubbly, sizeof(c128) * n, cudaMemcpyDeviceToHost)) ||
        !cuda_ok(log,
                 "download",
                 cudaMemcpy(sigma.data(), d_sigma, sizeof(double) * n, cudaMemcpyDeviceToHost)))
      return log.finish();
    // Member by member (the struct's padding bytes are indeterminate).
    const auto same = [](const cs::PoSurface& a, const cs::PoSurface& b) {
      return std::memcmp(&a.relative_permittivity, &b.relative_permittivity, sizeof(c128)) == 0 &&
             a.perfect_conductor == b.perfect_conductor && a.ament_roughness == b.ament_roughness &&
             a.magnetic_current == b.magnetic_current &&
             std::memcmp(&a.specular_scale, &b.specular_scale, sizeof(double)) == 0 &&
             std::memcmp(&a.roughness_sigma_h_m, &b.roughness_sigma_h_m, sizeof(double)) == 0;
    };
    log.is_true("no film: every PoSurface member is the clean one bitwise", same(out[0], clean));
    log.is_true("no film: no foam (coverage +0, permittivity 1)",
                foams[0].coverage == 0.0 && !std::signbit(foams[0].coverage) &&
                    foams[0].permittivity == c128{1.0, 0.0});
    for (int i = 1; i < n; ++i) {
      const cs::SeaFaceFilm& f = cases[i].film;
      const std::string at = " (E " + std::to_string(f.elasticity_n_m) + ", beta " +
                             std::to_string(f.bubble_fraction) + ", f " +
                             std::to_string(f.foam_coverage) + ")";
      const double foam = std::min(std::max(f.foam_coverage, 0.0), 1.0);
      log.is_true("permittivity = bubbly_water_permittivity(eps_MW, clamped beta)" + at,
                  out[i].relative_permittivity == bubbly[i]);
      log.is_true("sigma_h = film_sigma_h_m(clamped E)" + at,
                  out[i].roughness_sigma_h_m == sigma[i]);
      log.is_true("sea_face_foam coverage = clamped f" + at, foams[i].coverage == foam);
      log.is_true("sea_face_foam permittivity: the view's, or 1 without foam" + at,
                  foams[i].permittivity == (foam == 0.0 ? c128{1.0, 0.0} : view.foam_permittivity));
      log.is_true("the other fields unchanged" + at,
                  out[i].perfect_conductor == clean.perfect_conductor &&
                      out[i].specular_scale == clean.specular_scale &&
                      out[i].ament_roughness == clean.ament_roughness &&
                      out[i].magnetic_current == clean.magnetic_current);
    }
    cudaFree(d_cases);
    cudaFree(d_out);
    cudaFree(d_foam);
    cudaFree(d_bubbly);
    cudaFree(d_sigma);
    cudaFree(d_nodes);
    return log.finish();
  }

  // ---- foam_reflection ----

  int foam_reflection() {
    CheckLog log("complex_scene.sea_face.foam_reflection");
    namespace sm = cs::sbr_math;
    const std::complex<double> water = ss::sea_water_permittivity(5.405e9, 15.0, 35.0);
    const c128 eps{water.real(), water.imag()};
    const c128 eps_foam = ss::foam_permittivity(eps, 0.95);
    const curf::Vec3 normal{0.0, 0.0, 1.0};
    double worst_mix = 0.0, worst_fresnel = 0.0;
    bool old_bitwise = true;
    for (const double grazing_deg : {1.0, 5.0, 20.0, 45.0, 80.0}) {
      const double psi = grazing_deg * wake_ref::kPi / 180.0;
      const curf::Vec3 incident{std::cos(psi), 0.0, -std::sin(psi)};
      const curf::Vec3 outgoing{std::cos(psi), 0.0, std::sin(psi)};
      for (int pol = 0; pol < 2; ++pol) {
        // H: the field along y (normal to the incidence plane); V: in the plane, normal to the ray.
        const sm::FieldVector field =
            pol == 0 ? sm::FieldVector{c128{0.0, 0.0}, c128{1.0, 0.0}, c128{0.0, 0.0}}
                     : sm::FieldVector{c128{std::sin(psi), 0.0},
                                       c128{0.0, 0.0},
                                       c128{std::cos(psi), 0.0}};
        const auto reflect = [&](c128 permittivity, double foam_coverage) {
          cs::PoSurface s{};
          s.relative_permittivity = permittivity;
          s.perfect_conductor = false;
          s.specular_scale = 1.0;
          return sm::reflected_field(field,
                                     incident,
                                     outgoing,
                                     normal,
                                     s,
                                     cs::FaceFoam{foam_coverage, eps_foam});
        };
        cs::PoSurface old{};
        old.relative_permittivity = eps;
        old.perfect_conductor = false;
        old.specular_scale = 1.0;
        const sm::FieldVector before = sm::reflected_field(field, incident, outgoing, normal, old);
        const sm::FieldVector zero = reflect(eps, 0.0);
        old_bitwise = old_bitwise && std::memcmp(&before, &zero, sizeof(before)) == 0;
        const sm::FieldVector pure_water = reflect(eps, 0.0);
        const sm::FieldVector pure_foam = reflect(eps_foam, 0.0);
        for (const double f : {0.3, 1.0}) {
          const sm::FieldVector mixed = reflect(eps, f);
          const c128 m[3] = {mixed.x, mixed.y, mixed.z};
          const c128 a[3] = {pure_water.x, pure_water.y, pure_water.z};
          const c128 b[3] = {pure_foam.x, pure_foam.y, pure_foam.z};
          for (int k = 0; k < 3; ++k)
            worst_mix = std::max(worst_mix, cuda::std::abs(m[k] - ((1.0 - f) * a[k] + f * b[k])));
        }
        const auto gamma = wake_ref::fresnel(std::complex<double>(eps.real(), eps.imag()), psi);
        const double magnitude =
            std::sqrt(cuda::std::norm(pure_water.x) + cuda::std::norm(pure_water.y) +
                      cuda::std::norm(pure_water.z));
        worst_fresnel = std::max(worst_fresnel, std::abs(magnitude - std::abs(gamma[pol])));
      }
    }
    log.is_true("a FaceFoam with f = 0 gives the PoSurface-only reflection bitwise", old_bitwise);
    log.at_most(
        "(1 - f) Gamma(eps) + f Gamma(eps_foam), per field component (absolute, unit incident "
        "field)",
        worst_mix,
        1e-14);
    log.at_most("|reflected| of the pure water face = |Gamma_p| (Fresnel, grazing form)",
                worst_fresnel,
                1e-12);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: curf_complex_scene_sea_face_test <check>\n";
    return 2;
  }
  const std::string check = argv[1];
  if (check == "roughness_ratio") return roughness_ratio();
  if (check == "sigma_h_design") return sigma_h_design();
  if (check == "interpolation") return interpolation();
  if (check == "face_surface") return face_surface();
  if (check == "foam_reflection") return foam_reflection();
  std::cerr << "unknown check " << check << '\n';
  return 2;
}

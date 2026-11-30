// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU checks of curf::sea_clutter::Sigma0Tables
// (docs/explanation/simulation/physics/sea-clutter.md, "Tables and lookup"):
//   match_reference   lookups at off-grid points against the FP64 reference: the physics
//                     components per polarization, the calibrated sigma0 per polarization (the
//                     factors P and breaking applied to the physics), the breaking level K and
//                     q = K q_T, the relaxation coefficients and the complex MTF they give, and
//                     the calibrated mean against CMOD5.N/XMOD2 and the band's polarization ratio
//                     in the validity box; and one case built again on a second stream gives
//                     bitwise-identical lookups (determinism);
//   azimuth_wrap      azimuth +- 2 pi, the polarizations' common physics breaking term, and the
//                     breaking factor 1 without fallback;
//   error_paths       invalid inputs give invalid_argument;
//   download_layout   the HostTables layout, the node grid against the derived resolution and the
//                     kinks of the factors, node values and fallback flags against the reference
//                     and against device lookups at the nodes, the fallback count, finite nodes and
//                     the nadir node.
// The sea's moments are the reference quadrature, uploaded to the device, so these checks do not
// depend on the sea plug-in. Arguments: the check name; ctest registers
// sea_clutter.sigma0_tables.<check>. One GPU (the caller's CUDA_VISIBLE_DEVICES).

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "physics/sigma0_tables.hpp"
#include "published_references.hpp"
#include "sigma0_reference.hpp"
#include "test_support.hpp"

namespace {

  namespace sc = curf::sea_clutter;
  namespace ref = sea_clutter_test::reference;
  namespace pub = sea_clutter_test::published;
  using sea_clutter_test::CheckLog;

  // The table budget: 0.015 dB of the total, 1/10 of the tightest sigma0 tolerance against the
  // KHCC curves (the 0.15 dB reading error of KHCC Fig. 14). Each physics component's lookup error
  // is measured against the physics total; the calibrated sigma0 of each polarization against
  // itself.
  const double kTableRelative = std::pow(10.0, 0.0015) - 1.0;
  // q enters sigma0 linearly; 1e-3 relative is 0.004 dB. The relaxation coefficients: 1% of
  // the case's largest value, so the modulation b (|b| <= 0.5) is off by at most 0.005, 0.02 dB.
  // The MTF built from them: 2% of the case's largest |M| (the two 1% errors added).
  constexpr double kFractionRelative = 1e-3;
  constexpr double kCoefficientRelative = 1e-2;
  constexpr double kMtfRelative = 2e-2;
  // Node values leave 90% of the table budget to interpolation; a lookup at a node returns the
  // node up to float rounding of the coordinates.
  const double kNodeRelative = 0.1 * kTableRelative;
  constexpr double kAtNodeRelative = 1e-5;
  // The derived maximum spacings.
  constexpr double kMaxIncidenceStepDeg = 0.10;
  constexpr double kMaxAzimuthStepDeg = 3.0;

  constexpr int kComponents = 4;
  constexpr int kPols = 2;
  constexpr int kDirections = 2;
  // Per point: [pol][component] sigma0, [direction] (rate, forcing), [pol] (P polarized,
  // breaking factor).
  constexpr int kCalibrationAt = kPols * kComponents + 2 * kDirections;
  constexpr int kPerPoint = kCalibrationAt + 2 * kPols;
  inline int polarized_at(int pol) { return kCalibrationAt + 2 * pol; }
  inline int breaking_at(int pol) { return kCalibrationAt + 2 * pol + 1; }
  const ref::Pol kRefPol[kPols] = {ref::Pol::hh, ref::Pol::vv};
  const ref::BraggDirection kRefDirection[kDirections] = {ref::BraggDirection::toward,
                                                          ref::BraggDirection::away};

  bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    if (error == cudaSuccess) return true;
    return log.is_true(what, false, cudaGetErrorString(error));
  }

  // Per point: [pol][component] sigma0, [direction] (rate, forcing), [pol] (P, breaking factor);
  // q once at the end.
  __global__ void lookup_kernel(sc::TableView view,
                                const float* theta,
                                const float* phi,
                                int count,
                                float* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const sc::Pol pols[kPols] = {sc::Pol::hh, sc::Pol::vv};
    const sc::Component components[kComponents] = {sc::Component::bragg_toward,
                                                   sc::Component::bragg_away,
                                                   sc::Component::specular,
                                                   sc::Component::breaking};
    float* row = out + static_cast<long long>(index) * kPerPoint;
    for (int pol = 0; pol < kPols; ++pol) {
      for (int component = 0; component < kComponents; ++component) {
        row[pol * kComponents + component] =
            sc::sigma0(view, theta[index], phi[index], pols[pol], components[component]);
      }
      const sc::CalibrationFactors factors =
          sc::calibration(view, theta[index], phi[index], pols[pol]);
      row[kCalibrationAt + 2 * pol] = factors.polarized;
      row[kCalibrationAt + 2 * pol + 1] = factors.breaking;
    }
    for (int direction = 0; direction < kDirections; ++direction) {
      const sc::ModulationCoefficients c =
          sc::modulation(view, theta[index], phi[index], components[direction]);
      row[kPols * kComponents + 2 * direction] = c.rate_per_s;
      row[kPols * kComponents + 2 * direction + 1] = c.forcing;
    }
    if (index == 0) out[static_cast<long long>(count) * kPerPoint] = sc::breaking_fraction(view);
  }

  struct Case {
    double frequency_hz;
    double wind_mps;
    double spacing_m;  // cut_k = pi / spacing
  };

  ref::SeaState sea_for_wind(double wind_mps) {
    if (wind_mps < 7.5) return {0.35, 3.5, 3.3, 10.0};
    if (wind_mps < 12.5) return {1.75, 6.5, 3.3, 10.0};
    return {5.0, 10.0, 3.3, 10.0};
  }

  constexpr double kJoinK = 2.0 * ref::kPi;

  // The sea's moments the tables take: the intermediate band [cut_k, join_k) and the resolved
  // band [0, cut_k).
  struct CaseMoments {
    ref::SeaMoments intermediate;
    ref::SeaMoments resolved;
    ref::SeaMoments full;  // [0, join_k): the reference calibration's input
  };

  CaseMoments case_moments(const Case& c) {
    const ref::SeaSpectrum sea(sea_for_wind(c.wind_mps));
    const double cut = ref::kPi / c.spacing_m;
    return {sea.moments(cut, kJoinK), sea.moments(0.0, cut), sea.moments(0.0, kJoinK)};
  }

  struct Build {
    double* moments = nullptr;  // [intermediate 6][resolved 6]
    sc::Sigma0Tables tables;
    ~Build() {
      if (moments != nullptr) cudaFree(moments);
    }
  };

  bool build(CheckLog& log,
             const Case& c,
             const CaseMoments& moments,
             cudaStream_t stream,
             Build& out) {
    std::array<double, 12> host{};
    std::copy(moments.intermediate.begin(), moments.intermediate.end(), host.begin());
    std::copy(moments.resolved.begin(), moments.resolved.end(), host.begin() + 6);
    if (!cuda_ok(log,
                 "allocate moments",
                 cudaMalloc(reinterpret_cast<void**>(&out.moments), sizeof(double) * 12)) ||
        !cuda_ok(log,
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
    inputs.cut_k_rad_m = ref::kPi / c.spacing_m;
    inputs.intermediate_moments_device = out.moments;
    inputs.resolved_moments_device = out.moments + 6;
    return log.status_ok("create", out.tables.create(inputs, stream)) &&
           cuda_ok(log, "synchronize the build", cudaStreamSynchronize(stream));
  }

  bool lookup(CheckLog& log,
              const Build& tables,
              const std::vector<float>& theta,
              const std::vector<float>& phi,
              cudaStream_t stream,
              std::vector<float>& host) {
    const int count = static_cast<int>(theta.size());
    const std::size_t outputs = static_cast<std::size_t>(count) * kPerPoint + 1;
    float* d_theta = nullptr;
    float* d_phi = nullptr;
    float* d_out = nullptr;
    bool ok = cuda_ok(log,
                      "allocate",
                      cudaMalloc(reinterpret_cast<void**>(&d_theta), sizeof(float) * count)) &&
              cuda_ok(log,
                      "allocate",
                      cudaMalloc(reinterpret_cast<void**>(&d_phi), sizeof(float) * count)) &&
              cuda_ok(log,
                      "allocate",
                      cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(float) * outputs)) &&
              cuda_ok(log,
                      "upload",
                      cudaMemcpyAsync(d_theta,
                                      theta.data(),
                                      sizeof(float) * count,
                                      cudaMemcpyHostToDevice,
                                      stream)) &&
              cuda_ok(log,
                      "upload",
                      cudaMemcpyAsync(d_phi,
                                      phi.data(),
                                      sizeof(float) * count,
                                      cudaMemcpyHostToDevice,
                                      stream));
    if (ok) {
      lookup_kernel<<<(count + 127) / 128, 128, 0, stream>>>(tables.tables.device_view(),
                                                             d_theta,
                                                             d_phi,
                                                             count,
                                                             d_out);
      host.assign(outputs, 0.0F);
      ok = cuda_ok(log, "lookup kernel", cudaGetLastError()) &&
           cuda_ok(log,
                   "download",
                   cudaMemcpyAsync(host.data(),
                                   d_out,
                                   sizeof(float) * outputs,
                                   cudaMemcpyDeviceToHost,
                                   stream)) &&
           cuda_ok(log, "synchronize", cudaStreamSynchronize(stream));
    }
    cudaFree(d_theta);
    cudaFree(d_phi);
    cudaFree(d_out);
    return ok;
  }

  // Off-grid points: incidence (0.37 + 1.31 i) deg below 89 deg, azimuth (3.1 + 32.7 j) deg.
  void query_points(std::vector<float>& theta, std::vector<float>& phi) {
    for (double degrees = 0.37; degrees < 89.0; degrees += 1.31) {
      for (double azimuth = 3.1; azimuth < 360.0; azimuth += 32.7) {
        theta.push_back(static_cast<float>(degrees * ref::kPi / 180.0));
        phi.push_back(static_cast<float>(azimuth * ref::kPi / 180.0));
      }
    }
  }

  // The worst |measured - expected| / scale, where NaN counts as infinitely bad.
  void worsen(double& worst, double error) {
    worst = std::isnan(error) ? std::numeric_limits<double>::infinity() : std::max(worst, error);
  }

  // The scale of a relative sigma0 error. The physics sigma0 is legitimately 0 where nothing
  // scatters: at U10 = 1.5 m/s beta_nu <= 0 at every k, so B_K = 0 (no Bragg, q = 0) and only
  // the specular term of the sea's tilts remains, exp(-tan^2 s_yy / (2 det)), which falls below
  // 1e-38 beyond 16 deg and to exactly 0 in FP64 beyond about 40 deg. The tables and the lookups
  // are float32 (API), which cannot hold a sigma0 below the smallest normal float, FLT_MIN =
  // 1.2e-38, with relative precision (subnormal, then 0). So a sigma0 error is relative to
  // max(reference, FLT_MIN): unchanged wherever the reference is at least FLT_MIN, and an
  // absolute bound of the table budget's 0.00346 x 1.2e-38 below it.
  double sigma0_scale(double reference) {
    return std::max(reference, static_cast<double>(std::numeric_limits<float>::min()));
  }

  // q: relative 1e-3; where the reference q is exactly 0 (B_K = 0 at every k, so the
  // breaking-crest length vanishes identically) the table's q must be exactly 0.
  void check_fraction(CheckLog& log, const std::string& what, double measured, double expected) {
    if (expected == 0.0) {
      log.near_abs(what + " (reference q = 0: B_K = 0 at every k)", measured, expected, 0.0);
    } else {
      log.near_rel(what, measured, expected, kFractionRelative);
    }
  }

  // Inside the (incidence, wind) validity box of the empirical sigma0 of this polarization.
  bool in_validity(ref::Band band, ref::Pol pol, double wind_mps, double theta) {
    const pub::Validity v = ref::validity(band, pol);
    const double degrees = ref::degrees(theta);
    return wind_mps >= v.wind_low_mps && wind_mps <= v.wind_high_mps &&
           degrees >= v.incidence_low_deg && degrees <= v.incidence_high_deg;
  }

  // X and C, 5/10/15 m/s inside the validity, 22 m/s (X: above XMOD2's and T_PR's 20 m/s), 3 m/s
  // (C: HH below Mouche's 4 m/s) and 1.5 m/s (C: VV below CMOD5.N's 2 m/s) outside it;
  // spacings 0.5-4 m.
  const std::vector<Case> kCases = {{9.65e9, 5.0, 0.5},
                                    {9.65e9, 10.0, 2.0},
                                    {9.65e9, 15.0, 1.0},
                                    {9.65e9, 22.0, 1.0},
                                    {5.405e9, 5.0, 2.0},
                                    {5.405e9, 10.0, 0.5},
                                    {5.405e9, 15.0, 4.0},
                                    {5.405e9, 3.0, 1.0},
                                    {5.405e9, 1.5, 1.0}};

  // The case match_reference builds a second time, on a second stream, for the determinism check.
  constexpr std::size_t kRebuiltCase = 5;

  int match_reference() {
    CheckLog log("match_reference");
    cudaStream_t stream = nullptr;
    cudaStream_t second = nullptr;
    if (!cuda_ok(log, "create stream", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)) ||
        !cuda_ok(log, "create stream", cudaStreamCreateWithFlags(&second, cudaStreamNonBlocking)))
      return log.finish();
    std::vector<float> theta;
    std::vector<float> phi;
    query_points(theta, phi);
    const int count = static_cast<int>(theta.size());
    for (std::size_t case_index = 0; case_index < kCases.size(); ++case_index) {
      const Case& c = kCases[case_index];
      const std::string name = std::to_string(c.frequency_hz / 1e9) + " GHz, " +
                               std::to_string(c.wind_mps) + " m/s, spacing " +
                               std::to_string(c.spacing_m) + " m";
      const CaseMoments moments = case_moments(c);
      Build tables;
      std::vector<float> host;
      if (!build(log, c, moments, stream, tables) || !lookup(log, tables, theta, phi, stream, host))
        continue;
      if (case_index == kRebuiltCase) {
        Build again;
        std::vector<float> again_host;
        if (build(log, c, moments, second, again) &&
            lookup(log, again, theta, phi, second, again_host))
          log.is_true(
              "determinism: a second build on a second stream gives bitwise-identical "
              "lookups (physics, C, q, coefficients), " +
                  name,
              again_host.size() == host.size() &&
                  std::memcmp(again_host.data(), host.data(), sizeof(float) * host.size()) == 0);
      }
      const ref::Calibration calibration(c.frequency_hz, c.wind_mps, kJoinK, moments.full);
      const ref::Sigma0Model model(c.frequency_hz,
                                   c.wind_mps,
                                   kJoinK,
                                   moments.intermediate,
                                   calibration.breaking_scale());
      // The breaking level K the device forms on its own table nodes, against the reference's
      // Gauss-Legendre panels (the two quadratures of the box means differ by less than 1e-4),
      // within the relative q bound; with it, q = K q_T below.
      sc::HostTables downloaded;
      if (log.status_ok("download", tables.tables.download(downloaded)))
        log.near_rel("K against the reference, " + name,
                     downloaded.breaking_scale,
                     calibration.breaking_scale(),
                     kFractionRelative);
      check_fraction(log,
                     "q = K q_T, " + name,
                     host[static_cast<std::size_t>(count) * kPerPoint],
                     model.breaking().fraction);
      double worst = 0.0;
      double worst_calibrated[kPols] = {0.0, 0.0};  // the calibrated sigma0 per polarization
      double worst_c = 0.0;                         // reported: each factor against its reference
      double worst_breaking_factor = 0.0;
      double worst_mean = 0.0;
      double worst_ratio = 0.0;
      int in_box = 0;
      int fallbacks = 0;
      double worst_rate = 0.0, worst_forcing = 0.0, worst_mtf = 0.0;
      double largest_rate = 0.0, largest_forcing = 0.0, largest_mtf = 0.0;
      for (int index = 0; index < count; ++index) {
        const float* row = host.data() + static_cast<std::size_t>(index) * kPerPoint;
        double calibrated[kPols] = {0.0, 0.0};
        for (int pol = 0; pol < kPols; ++pol) {
          const ref::Sigma0 expected = model.evaluate(theta[index], phi[index], kRefPol[pol]);
          const double values[kComponents] = {expected.bragg_toward,
                                              expected.bragg_away,
                                              expected.specular,
                                              expected.breaking};
          double measured_total = 0.0;
          const double total_scale = sigma0_scale(expected.total());
          for (int component = 0; component < kComponents; ++component) {
            const double measured = row[pol * kComponents + component];
            measured_total += measured;
            worsen(worst, std::abs(measured - values[component]) / total_scale);
          }
          worsen(worst, std::abs(measured_total - expected.total()) / total_scale);
          // The calibrated sigma0 the patches see, P (bragg_toward + bragg_away + specular) +
          // (breaking factor) breaking, from the device factors and physics against the reference
          // factors and physics; each factor's own error is reported. Then the calibrated
          // full-band mean P (M - W) + (breaking factor) W against the empirical model.
          const ref::CalibrationFactors c_ref =
              calibration.factors(theta[index], phi[index], kRefPol[pol]);
          fallbacks += c_ref.fallback ? 1 : 0;
          {
            const float* physics = row + pol * kComponents;
            const double measured_calibrated =
                row[polarized_at(pol)] *
                    (static_cast<double>(physics[0]) + physics[1] + physics[2]) +
                row[breaking_at(pol)] * static_cast<double>(physics[3]);
            const double expected_calibrated =
                c_ref.polarized * (expected.bragg() + expected.specular) +
                c_ref.breaking * expected.breaking;
            worsen(worst_calibrated[pol],
                   std::abs(measured_calibrated - expected_calibrated) /
                       sigma0_scale(expected_calibrated));
          }
          worsen(worst_c, std::abs(row[polarized_at(pol)] - c_ref.polarized) / c_ref.polarized);
          worsen(worst_breaking_factor,
                 std::abs(row[breaking_at(pol)] - c_ref.breaking) / c_ref.breaking);
          // X HH is a prediction: the empirical-model check applies to the calibrated
          // polarizations, C HH and VV and X VV.
          const bool calibrated_pol =
              !(calibration.band() == ref::Band::x && kRefPol[pol] == ref::Pol::hh);
          if (calibrated_pol &&
              in_validity(calibration.band(), kRefPol[pol], c.wind_mps, theta[index])) {
            const ref::Sigma0 mean = calibration.mean_model(kRefPol[pol])
                                         .evaluate(theta[index], phi[index], kRefPol[pol]);
            const double empirical = ref::empirical_sigma0(calibration.band(),
                                                           kRefPol[pol],
                                                           c.wind_mps,
                                                           theta[index],
                                                           phi[index]);
            calibrated[pol] = row[polarized_at(pol)] * (mean.bragg() + mean.specular) +
                              row[breaking_at(pol)] * mean.breaking;
            worsen(worst_mean, std::abs(calibrated[pol] - empirical) / empirical);
          }
        }
        if (calibrated[0] > 0.0 && calibrated[1] > 0.0) {  // C band only (X HH is not calibrated)
          ++in_box;
          const double pr = ref::polarization_ratio(calibration.band(), theta[index], phi[index]);
          worsen(worst_ratio, std::abs(calibrated[1] / calibrated[0] / pr - 1.0));
        }
        for (int direction = 0; direction < kDirections; ++direction) {
          const ref::ModulationCoefficients expected =
              model.modulation(theta[index], phi[index], kRefDirection[direction]);
          const ref::ModulationCoefficients measured{row[kPols * kComponents + 2 * direction],
                                                     row[kPols * kComponents + 2 * direction + 1]};
          largest_rate = std::max(largest_rate, std::abs(expected.rate_per_s));
          largest_forcing = std::max(largest_forcing, std::abs(expected.forcing));
          worsen(worst_rate, std::abs(measured.rate_per_s - expected.rate_per_s));
          worsen(worst_forcing, std::abs(measured.forcing - expected.forcing));
          for (const double omega_long : {0.3, 1.0, 3.0}) {
            const std::complex<double> reference = ref::khcc_mtf(expected, omega_long);
            largest_mtf = std::max(largest_mtf, std::abs(reference));
            worsen(worst_mtf, std::abs(ref::relaxation_response(measured, omega_long) - reference));
          }
        }
      }
      log.at_most("worst physics component/total error relative to the total, " + name,
                  worst,
                  kTableRelative);
      log.note("reference fallback at " + std::to_string(fallbacks) + " of " +
               std::to_string(kPols * count) + " query points, " + name);
      for (int pol = 0; pol < kPols; ++pol) {
        log.at_most(std::string("worst calibrated sigma0 error relative to the reference, ") +
                        (kRefPol[pol] == ref::Pol::hh ? "HH, " : "VV, ") + name,
                    worst_calibrated[pol],
                    kTableRelative);
      }
      log.note("(reported) worst factor errors relative to the reference factor: P " +
               std::to_string(worst_c) + ", breaking " + std::to_string(worst_breaking_factor) +
               " (they jump at the fallback contour), " + name);
      log.at_most(
          "worst calibrated mean P (M - W) + b W against CMOD5.N/XMOD2 (VV) and VV/PR (C HH) in "
          "the validity box, " +
              name,
          worst_mean,
          kTableRelative);
      if (in_box > 0) {
        log.at_most(std::string("worst calibrated VV/HH against the ") +
                        (c.frequency_hz < 8e9 ? "Mouche (2005)" : "TS-X T_PR") +
                        " ratio in the validity box (" + std::to_string(in_box) + " points), " +
                        name,
                    worst_ratio,
                    2.0 * kTableRelative);
      }
      log.at_most("worst relaxation rate error (1/s), " + name,
                  worst_rate,
                  kCoefficientRelative * largest_rate);
      log.at_most("worst forcing error, " + name,
                  worst_forcing,
                  kCoefficientRelative * largest_forcing);
      log.at_most(
          "worst MTF error, steady state of the table's coefficients against KHCC eq. (38), " +
              name,
          worst_mtf,
          kMtfRelative * largest_mtf);
    }
    cudaStreamDestroy(stream);
    cudaStreamDestroy(second);
    return log.finish();
  }

  int azimuth_wrap() {
    CheckLog log("azimuth_wrap");
    cudaStream_t stream = nullptr;
    if (!cuda_ok(log, "create stream", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)))
      return log.finish();
    const Case c = kCases[1];
    Build tables;
    std::vector<float> theta;
    std::vector<float> phi;
    query_points(theta, phi);
    const int count = static_cast<int>(theta.size());
    std::vector<float> shifted_up = phi;
    std::vector<float> shifted_down = phi;
    for (std::size_t index = 0; index < phi.size(); ++index) {
      shifted_up[index] = static_cast<float>(phi[index] + 2.0 * ref::kPi);
      shifted_down[index] = static_cast<float>(phi[index] - 2.0 * ref::kPi);
    }
    std::vector<float> base;
    std::vector<float> up;
    std::vector<float> down;
    if (build(log, c, case_moments(c), stream, tables) &&
        lookup(log, tables, theta, phi, stream, base) &&
        lookup(log, tables, theta, shifted_up, stream, up) &&
        lookup(log, tables, theta, shifted_down, stream, down)) {
      // The fallback flags are joint for HH and VV (calibration_fallback_report counts them).
      // The decomposed split is checked at the lookups whose (up to) four enclosing nodes are all
      // unflagged, from the downloaded flags.
      sc::HostTables host;
      if (!log.status_ok("download", tables.tables.download(host))) {
        cudaStreamDestroy(stream);
        return log.finish();
      }
      const int n_theta = host.incidence_count;
      const int n_phi = host.azimuth_count;
      const auto preserved_cell = [&](int pol, float theta_rad, float phi_rad) {
        if (n_theta < 2 || n_phi < 1 ||
            host.calibration_fallback.size() != static_cast<std::size_t>(kPols) * n_theta * n_phi)
          return false;
        const double x = ref::degrees(theta_rad) / (89.0 / (n_theta - 1));
        const double y = ref::wrap_angle(phi_rad) / (ref::kTwoPi / n_phi);
        const int i0 = std::clamp(static_cast<int>(std::floor(x)), 0, n_theta - 1);
        const int i1 = std::min(i0 + 1, n_theta - 1);
        const int j0 = ((static_cast<int>(std::floor(y)) % n_phi) + n_phi) % n_phi;
        const int j1 = (j0 + 1) % n_phi;
        for (const int i : {i0, i1}) {
          for (const int j : {j0, j1}) {
            if (host.calibration_fallback[(static_cast<std::size_t>(pol) * n_phi + j) * n_theta +
                                          i] != 0)
              return false;
          }
        }
        return true;
      };
      double worst = 0.0;
      double worst_c = 0.0;
      double breaking_mismatch = 0.0;
      bool calibrated_breaking_equal = true;
      int preserved_lookups[kPols] = {0, 0};
      int preserved_both = 0;
      for (int index = 0; index < count; ++index) {
        const std::size_t row = static_cast<std::size_t>(index) * kPerPoint;
        double total = 0.0;
        for (int k = 0; k < kComponents; ++k) total += base[row + kComponents + k];  // VV
        for (int k = 0; k < kPols * kComponents; ++k) {
          worsen(worst, std::abs(up[row + k] - base[row + k]) / total);
          worsen(worst, std::abs(down[row + k] - base[row + k]) / total);
        }
        for (int at = kCalibrationAt; at < kPerPoint;
             ++at) {  // P and the breaking factor, both pols
          worsen(worst_c, std::abs(up[row + at] - base[row + at]) / base[row + at]);
          worsen(worst_c, std::abs(down[row + at] - base[row + at]) / base[row + at]);
        }
        breaking_mismatch = std::max<double>(breaking_mismatch,
                                             std::abs(base[row + 3] - base[row + kComponents + 3]));
        // Where the node is decomposed (four unflagged nodes) both polarizations' calibrated
        // breaking is NP: b_HH W = b_VV W at the case's common edge wind, within the table budget
        // (the lookup interpolates x_HH, x_VV and r separately, so W_HH = W_VV holds at nodes
        // only).
        bool both = true;
        for (int pol = 0; pol < kPols; ++pol) {
          const bool preserved = preserved_cell(pol, theta[index], phi[index]);
          both = both && preserved;
          if (preserved) ++preserved_lookups[pol];
        }
        if (both) {
          ++preserved_both;
          const double hh = base[row + breaking_at(0)] * base[row + 3];
          const double vv = base[row + breaking_at(1)] * base[row + kComponents + 3];
          calibrated_breaking_equal =
              calibrated_breaking_equal && std::abs(hh - vv) <= kTableRelative * std::abs(vv);
        }
      }
      log.at_most("azimuth +- 2 pi changes a physics lookup by at most the table budget",
                  worst,
                  kTableRelative);
      log.at_most("azimuth +- 2 pi changes P and the breaking factor by at most the table budget",
                  worst_c,
                  kTableRelative);
      log.near_abs("the physics breaking term is the same for HH and VV",
                   breaking_mismatch,
                   0.0,
                   0.0);
      // Not vacuous: the flags are joint; at X 10 m/s 272 of 276 nodes (4 x 30 deg grid) are
      // decomposed in independent numerics, so at least a quarter of the lookups have four.
      log.equal("lookups with four unflagged nodes are the same for HH and VV",
                preserved_lookups[0],
                preserved_lookups[1]);
      log.at_least("lookups with four unflagged nodes (at least a quarter)",
                   preserved_both,
                   count / 4);
      log.is_true(
          "the calibrated breaking term is the same for HH and VV where unflagged, within the "
          "table budget (" +
              std::to_string(preserved_both) + " lookups)",
          calibrated_breaking_equal);
    }
    cudaStreamDestroy(stream);
    return log.finish();
  }

  int error_paths() {
    CheckLog log("error_paths");
    cudaStream_t stream = nullptr;
    if (!cuda_ok(log, "create stream", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)))
      return log.finish();
    double* moments = nullptr;
    const Case c{9.65e9, 10.0, 1.0};
    const CaseMoments host = case_moments(c);
    std::array<double, 12> packed{};
    std::copy(host.intermediate.begin(), host.intermediate.end(), packed.begin());
    std::copy(host.resolved.begin(), host.resolved.end(), packed.begin() + 6);
    if (!cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&moments), sizeof(double) * 12)) ||
        !cuda_ok(log,
                 "upload",
                 cudaMemcpyAsync(moments,
                                 packed.data(),
                                 sizeof(double) * 12,
                                 cudaMemcpyHostToDevice,
                                 stream)))
      return log.finish();
    const auto valid = [moments]() {
      sc::Sigma0Inputs inputs;
      inputs.frequency_hz = 9.65e9;
      inputs.wind_speed_mps = 10.0;
      inputs.join_k_rad_m = kJoinK;
      inputs.cut_k_rad_m = ref::kPi;
      inputs.intermediate_moments_device = moments;
      inputs.resolved_moments_device = moments + 6;
      return inputs;
    };
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const std::vector<std::pair<std::string, std::function<void(sc::Sigma0Inputs&)>>> bad = {
        {"frequency 0", [](sc::Sigma0Inputs& in) { in.frequency_hz = 0.0; }},
        {"frequency NaN", [nan](sc::Sigma0Inputs& in) { in.frequency_hz = nan; }},
        {"frequency 1.27 GHz (L band: no empirical model)",
         [](sc::Sigma0Inputs& in) { in.frequency_hz = 1.27e9; }},
        {"frequency 13.5 GHz (Ku band: no empirical model)",
         [](sc::Sigma0Inputs& in) { in.frequency_hz = 13.5e9; }},
        {"wind speed 0", [](sc::Sigma0Inputs& in) { in.wind_speed_mps = 0.0; }},
        {"wind speed NaN", [nan](sc::Sigma0Inputs& in) { in.wind_speed_mps = nan; }},
        {"cut k 0", [](sc::Sigma0Inputs& in) { in.cut_k_rad_m = 0.0; }},
        {"cut k > join k", [](sc::Sigma0Inputs& in) { in.cut_k_rad_m = 2.0 * kJoinK; }},
        {"join k > k_r/4", [](sc::Sigma0Inputs& in) { in.join_k_rad_m = 60.0; }},
        {"join k NaN", [nan](sc::Sigma0Inputs& in) { in.join_k_rad_m = nan; }},
        {"null intermediate moments",
         [](sc::Sigma0Inputs& in) { in.intermediate_moments_device = nullptr; }},
        {"null resolved moments",
         [](sc::Sigma0Inputs& in) { in.resolved_moments_device = nullptr; }}};
    for (const auto& [name, change] : bad) {
      sc::Sigma0Inputs inputs = valid();
      change(inputs);
      sc::Sigma0Tables tables;
      log.status_code("invalid input refused: " + name,
                      tables.create(inputs, stream),
                      curf::StatusCode::invalid_argument);
    }
    sc::Sigma0Tables tables;
    log.status_ok("the valid inputs build", tables.create(valid(), stream));
    cuda_ok(log, "synchronize", cudaStreamSynchronize(stream));
    sc::HostTables unbuilt;
    log.status_code("download before create",
                    sc::Sigma0Tables{}.download(unbuilt),
                    curf::StatusCode::invalid_argument);
    cudaFree(moments);
    cudaStreamDestroy(stream);
    return log.finish();
  }

  int download_layout() {
    CheckLog log("download_layout");
    cudaStream_t stream = nullptr;
    if (!cuda_ok(log, "create stream", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)))
      return log.finish();
    // Fallback nodes (calibration_fallback_report, 1 x 4 deg grid): C 5 m/s falls back only in HH
    // (1120 of 8100, none in the box). X 22 m/s (carried from 20 m/s) has no fallback node
    // (independent numerics, 1 x 30 deg grid), so its flags are all 0.
    for (const Case& c : {kCases[4], kCases[3]}) {
      const std::string name =
          std::to_string(c.frequency_hz / 1e9) + " GHz, " + std::to_string(c.wind_mps) + " m/s";
      const CaseMoments moments = case_moments(c);
      Build tables;
      sc::HostTables host;
      if (!build(log, c, moments, stream, tables) ||
          !log.status_ok("download", tables.tables.download(host)))
        continue;
      const int n_theta = host.incidence_count;
      const int n_phi = host.azimuth_count;
      const std::size_t plane = static_cast<std::size_t>(n_theta) * n_phi;
      log.at_least("incidence nodes", n_theta, 2);
      log.at_least("azimuth nodes", n_phi, 1);
      const double step_deg = 89.0 / (n_theta - 1);
      log.at_most("incidence step (deg) <= the derived bound", step_deg, kMaxIncidenceStepDeg);
      log.at_most("azimuth step (deg) <= the derived bound", 360.0 / n_phi, kMaxAzimuthStepDeg);
      // The kinks of the factors (10 deg and each polarization's validity edges) are incidence
      // nodes (calibration_resolution in sigma0_reference_test.cpp).
      ref::Band band = ref::Band::x;
      ref::band_of(c.frequency_hz, band);
      for (const ref::Pol pol : {ref::Pol::hh, ref::Pol::vv}) {
        const pub::Validity v = ref::validity(band, pol);
        for (const double kink :
             {ref::kSpecularBlendDeg, v.incidence_low_deg, v.incidence_high_deg}) {
          const double position = kink / step_deg;
          log.near_abs(
              "the factor kink at " + std::to_string(kink) + " deg is an incidence node, " + name,
              position,
              std::round(position),
              1e-6);
        }
      }
      log.equal("sigma0 size [2][4][azimuth][incidence]",
                static_cast<std::int64_t>(host.sigma0.size()),
                static_cast<std::int64_t>(kPols * kComponents * plane));
      log.equal("calibration (P) size [2][azimuth][incidence]",
                static_cast<std::int64_t>(host.calibration.size()),
                static_cast<std::int64_t>(kPols * plane));
      log.equal("calibration_breaking size [2][azimuth][incidence]",
                static_cast<std::int64_t>(host.calibration_breaking.size()),
                static_cast<std::int64_t>(kPols * plane));
      log.equal("calibration_fallback size [2][azimuth][incidence]",
                static_cast<std::int64_t>(host.calibration_fallback.size()),
                static_cast<std::int64_t>(kPols * plane));
      log.equal("relaxation rate size [2][azimuth][incidence]",
                static_cast<std::int64_t>(host.relaxation_rate_per_s.size()),
                static_cast<std::int64_t>(kDirections * plane));
      log.equal("forcing size [2][azimuth][incidence]",
                static_cast<std::int64_t>(host.forcing.size()),
                static_cast<std::int64_t>(kDirections * plane));
      if (host.sigma0.size() != kPols * kComponents * plane ||
          host.calibration.size() != kPols * plane ||
          host.calibration_breaking.size() != kPols * plane ||
          host.calibration_fallback.size() != kPols * plane ||
          host.relaxation_rate_per_s.size() != kDirections * plane ||
          host.forcing.size() != kDirections * plane || n_theta < 2 || n_phi < 1)
        continue;
      // Every node finite: physics >= 0, both factors > 0; at nadir (i = 0) both factors are 1.
      bool finite = true;
      for (const float value : host.sigma0)
        finite = finite && std::isfinite(value) && value >= 0.0F;
      for (const float value : host.calibration)
        finite = finite && std::isfinite(value) && value > 0.0F;
      for (const float value : host.calibration_breaking)
        finite = finite && std::isfinite(value) && value > 0.0F;
      log.is_true(
          "every sigma0 node finite and >= 0, every P and breaking-factor node finite and > 0, " +
              name,
          finite);
      // The fallback flags are 0 or 1, joint for HH and VV, and their sum is the count; with a
      // flag the breaking-factor node is the P node (uniform scaling).
      std::int64_t flagged = 0;
      bool flags_valid = true;
      bool breaking_rule = true;
      for (std::size_t at = 0; at < host.calibration_fallback.size(); ++at) {
        const std::uint8_t flag = host.calibration_fallback[at];
        flags_valid = flags_valid && (flag == 0 || flag == 1);
        flagged += flag;
        breaking_rule =
            breaking_rule && (flag == 0 || host.calibration_breaking[at] == host.calibration[at]);
        breaking_rule =
            breaking_rule && flag == host.calibration_fallback[(at + plane) % (kPols * plane)];
      }
      log.is_true("every fallback flag is 0 or 1, " + name, flags_valid);
      log.equal("calibration_fallback_count = the number of flagged nodes, " + name,
                host.calibration_fallback_count,
                flagged);
      log.is_true(
          "flags joint for HH and VV; breaking-factor node = the P node with a flag, " + name,
          breaking_rule);
      double worst_nadir_c = 0.0;
      bool nadir_finite = true;
      for (int pol = 0; pol < kPols; ++pol) {
        for (int j = 0; j < n_phi; ++j) {
          const std::size_t at = (static_cast<std::size_t>(pol) * n_phi + j) * n_theta;
          worsen(worst_nadir_c, std::abs(host.calibration[at] - 1.0));
          worsen(worst_nadir_c, std::abs(host.calibration_breaking[at] - 1.0));
          double total = 0.0;
          for (int component = 0; component < kComponents; ++component) {
            total +=
                host.sigma0[((static_cast<std::size_t>(pol) * kComponents + component) * n_phi +
                             j) *
                            n_theta];
          }
          nadir_finite = nadir_finite && std::isfinite(total) && total > 0.0;
        }
      }
      log.is_true("the nadir node is finite and positive for HH and VV, " + name, nadir_finite);
      log.at_most("P and the breaking factor = 1 at the nadir node, " + name, worst_nadir_c, 1e-6);
      // A subset of nodes: about 18 incidences x 12 azimuths.
      const ref::Calibration calibration(c.frequency_hz, c.wind_mps, kJoinK, moments.full);
      const ref::Sigma0Model model(c.frequency_hz,
                                   c.wind_mps,
                                   kJoinK,
                                   moments.intermediate,
                                   calibration.breaking_scale());
      std::vector<float> theta;
      std::vector<float> phi;
      std::vector<std::pair<int, int>> nodes;
      for (int i = 0; i < n_theta; i += std::max(1, n_theta / 18)) {
        for (int j = 0; j < n_phi; j += std::max(1, n_phi / 12)) {
          nodes.push_back({i, j});
          theta.push_back(static_cast<float>(i * step_deg * ref::kPi / 180.0));
          phi.push_back(static_cast<float>(j * ref::kTwoPi / n_phi));
        }
      }
      std::vector<float> looked_up;
      if (!lookup(log, tables, theta, phi, stream, looked_up)) continue;
      double worst_node = 0.0;
      double worst_at_node = 0.0;
      // Factor checks: each factor's relative error over max(1, kappa_f/10), kappa_f its
      // condition number from the reference; the frozen bounds are unchanged where kappa_f <= 10.
      // Raw errors and the largest kappa are reported.
      double worst_c_node = 0.0;
      double worst_c_at_node = 0.0;
      double raw_c_node = 0.0, raw_c_at_node = 0.0, largest_kappa = 0.0;
      int flag_mismatches = 0;
      int reference_fallbacks = 0;
      for (std::size_t point = 0; point < nodes.size(); ++point) {
        const auto [i, j] = nodes[point];
        const double node_theta = i * step_deg * ref::kPi / 180.0;
        const double node_phi = j * ref::kTwoPi / n_phi;
        for (int pol = 0; pol < kPols; ++pol) {
          const ref::Sigma0 expected = model.evaluate(node_theta, node_phi, kRefPol[pol]);
          const double values[kComponents] = {expected.bragg_toward,
                                              expected.bragg_away,
                                              expected.specular,
                                              expected.breaking};
          for (int component = 0; component < kComponents; ++component) {
            const std::size_t at =
                ((static_cast<std::size_t>(pol) * kComponents + component) * n_phi + j) * n_theta +
                i;
            worsen(worst_node,
                   std::abs(host.sigma0[at] - values[component]) / sigma0_scale(expected.total()));
            worsen(worst_at_node,
                   std::abs(looked_up[point * kPerPoint + pol * kComponents + component] -
                            host.sigma0[at]) /
                       sigma0_scale(expected.total()));
          }
          const std::size_t at = (static_cast<std::size_t>(pol) * n_phi + j) * n_theta + i;
          const ref::CalibrationFactors c_ref =
              calibration.factors(node_theta, node_phi, kRefPol[pol]);
          reference_fallbacks += c_ref.fallback ? 1 : 0;
          flag_mismatches += (host.calibration_fallback[at] == 1) != c_ref.fallback ? 1 : 0;
          const ref::FactorCondition kappa =
              ref::factor_condition(calibration, node_theta, node_phi, kRefPol[pol]);
          const double scale_p = std::max(1.0, kappa.polarized / ref::kWellConditioned);
          const double scale_b = std::max(1.0, kappa.breaking / ref::kWellConditioned);
          largest_kappa = std::max({largest_kappa, kappa.polarized, kappa.breaking});
          const double e_p = std::abs(host.calibration[at] - c_ref.polarized) / c_ref.polarized;
          const double e_b =
              std::abs(host.calibration_breaking[at] - c_ref.breaking) / c_ref.breaking;
          const double a_p =
              std::abs(looked_up[point * kPerPoint + polarized_at(pol)] - host.calibration[at]) /
              c_ref.polarized;
          const double a_b = std::abs(looked_up[point * kPerPoint + breaking_at(pol)] -
                                      host.calibration_breaking[at]) /
                             c_ref.breaking;
          worsen(raw_c_node, std::max(e_p, e_b));
          worsen(raw_c_at_node, std::max(a_p, a_b));
          worsen(worst_c_node, std::max(e_p / scale_p, e_b / scale_b));
          worsen(worst_c_at_node, std::max(a_p / scale_p, a_b / scale_b));
        }
      }
      log.note("reference fallback at " + std::to_string(reference_fallbacks) + " of " +
               std::to_string(kPols * nodes.size()) + " sampled nodes, " + name);
      log.equal("fallback flags at the sampled nodes against the reference (mismatches), " + name,
                flag_mismatches,
                0);
      log.at_most("node values against the reference, relative to the total, " + name,
                  worst_node,
                  kNodeRelative);
      log.at_most("device lookup at a node returns the node, relative to the total, " + name,
                  worst_at_node,
                  kAtNodeRelative);
      log.note("(reported) raw worst relative factor errors: nodes " + std::to_string(raw_c_node) +
               ", lookups at nodes " + std::to_string(raw_c_at_node) +
               "; largest condition number " + std::to_string(largest_kappa) + ", " + name);
      log.at_most(
          "P and breaking-factor node values against the reference, relative / max(1, kappa/10), " +
              name,
          worst_c_node,
          kNodeRelative);
      log.at_most(
          "device P and breaking-factor lookups at a node return the node, relative / max(1, "
          "kappa/10), " +
              name,
          worst_c_at_node,
          kAtNodeRelative);
      log.near_rel("q equals the device accessor, " + name,
                   host.breaking_fraction,
                   looked_up[nodes.size() * kPerPoint],
                   1e-7);
    }
    cudaStreamDestroy(stream);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int()>> checks = {
      {"match_reference", match_reference},
      {"azimuth_wrap", azimuth_wrap},
      {"error_paths", error_paths},
      {"download_layout", download_layout},
  };
  if (argc != 2 || checks.find(argv[1]) == checks.end()) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  return checks.at(argv[1])();
}

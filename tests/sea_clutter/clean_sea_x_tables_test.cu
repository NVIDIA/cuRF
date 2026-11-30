// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// GPU checks of X-band breaking calibrated at C band
// (docs/explanation/simulation/physics/sea-clutter.md, "Calibration to the empirical mean"):
//   x_nodes           the X tables against the FP64 reference (Calibration::carried_node):
//                     K = C's K (reference and the device's own C build), node factors and flags,
//                     one factor pair per node for HH and VV (the Bragg ratio), the carried
//                     factor's kinks at C's box edges as nodes, the edge holds, X VV = XMOD2 at the
//                     nodes with the device factors, and the TerraSAR-X HH - VV through device
//                     lookups.
// Arguments: the check name; ctest registers sea_clutter.clean_sea_x.<check>. One GPU (the
// caller's CUDA_VISIBLE_DEVICES); RESOURCE_LOCK curf_gpu.

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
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

  constexpr double kXBandHz = 9.65e9;
  constexpr double kCBandHz = 5.405e9;
  constexpr double kJoinK = 2.0 * ref::kPi;
  constexpr double kSpacing = 1.0;
  // The table budget, the node budget (a tenth of it) and the lookup-at-node budget, as in
  // sigma0_tables_test.cu.
  const double kTableRelative = std::pow(10.0, 0.0015) - 1.0;
  const double kNodeRelative = 0.1 * kTableRelative;
  constexpr double kFloatRelative = 1e-6;            // two float roundings of one double value
  constexpr double kFractionRelative = 1e-3;         // q and K, as in sigma0_tables_test.cu
  const pub::Validity kCBox{18.0, 43.0, 4.0, 16.0};  // C's HH box (CMOD5.N x Mouche)

  bool cuda_ok(CheckLog& log, const std::string& what, cudaError_t error) {
    return error == cudaSuccess || log.is_true(what, false, cudaGetErrorString(error));
  }

  // The test sea of each wind: Hs (m), Tp (s), the JONSWAP gamma and the spreading s_max.
  ref::SeaState sea_for_wind(double wind_mps) {
    if (wind_mps < 7.5) return {0.35, 3.5, 3.3, 10.0};
    if (wind_mps < 12.5) return {1.75, 6.5, 3.3, 10.0};
    return {5.0, 10.0, 3.3, 10.0};
  }

  struct Build {
    double* moments = nullptr;
    sc::Sigma0Tables tables;
    sc::HostTables host;
    ~Build() {
      if (moments != nullptr) cudaFree(moments);
    }
  };

  bool build(CheckLog& log, double frequency_hz, double wind_mps, cudaStream_t stream, Build& out) {
    const ref::SeaSpectrum sea(sea_for_wind(wind_mps));
    const double cut = ref::kPi / kSpacing;
    const ref::SeaMoments intermediate = sea.moments(cut, kJoinK), resolved = sea.moments(0.0, cut);
    std::array<double, 12> host{};
    std::copy(intermediate.begin(), intermediate.end(), host.begin());
    std::copy(resolved.begin(), resolved.end(), host.begin() + 6);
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
    inputs.frequency_hz = frequency_hz;
    inputs.wind_speed_mps = wind_mps;
    inputs.join_k_rad_m = kJoinK;
    inputs.cut_k_rad_m = cut;
    inputs.intermediate_moments_device = out.moments;
    inputs.resolved_moments_device = out.moments + 6;
    return log.status_ok("create", out.tables.create(inputs, stream)) &&
           cuda_ok(log, "synchronize the build", cudaStreamSynchronize(stream)) &&
           log.status_ok("download", out.tables.download(out.host));
  }

  __global__ void factor_kernel(sc::TableView view,
                                const float* theta,
                                const float* phi,
                                int count,
                                float* out) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= count) return;
    const sc::CalibrationFactors hh = sc::calibration(view, theta[index], phi[index], sc::Pol::hh);
    const sc::CalibrationFactors vv = sc::calibration(view, theta[index], phi[index], sc::Pol::vv);
    out[4 * index + 0] = hh.polarized;
    out[4 * index + 1] = hh.breaking;
    out[4 * index + 2] = vv.polarized;
    out[4 * index + 3] = vv.breaking;
  }

  // Device factors [P_HH, b_HH, P_VV, b_VV] at (theta, phi).
  bool lookup_factors(CheckLog& log,
                      const Build& b,
                      const std::vector<float>& theta,
                      const std::vector<float>& phi,
                      cudaStream_t stream,
                      std::vector<float>& out) {
    const int count = static_cast<int>(theta.size());
    float *d_theta = nullptr, *d_phi = nullptr, *d_out = nullptr;
    bool ok = cuda_ok(log,
                      "allocate",
                      cudaMalloc(reinterpret_cast<void**>(&d_theta), sizeof(float) * count)) &&
              cuda_ok(log,
                      "allocate",
                      cudaMalloc(reinterpret_cast<void**>(&d_phi), sizeof(float) * count)) &&
              cuda_ok(log,
                      "allocate",
                      cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(float) * 4 * count)) &&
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
      factor_kernel<<<(count + 127) / 128, 128, 0, stream>>>(b.tables.device_view(),
                                                             d_theta,
                                                             d_phi,
                                                             count,
                                                             d_out);
      out.assign(4 * static_cast<std::size_t>(count), 0.0f);
      ok = cuda_ok(log, "factor kernel", cudaGetLastError()) &&
           cuda_ok(log,
                   "download",
                   cudaMemcpyAsync(out.data(),
                                   d_out,
                                   sizeof(float) * 4 * count,
                                   cudaMemcpyDeviceToHost,
                                   stream)) &&
           cuda_ok(log, "synchronize", cudaStreamSynchronize(stream));
    }
    cudaFree(d_theta);
    cudaFree(d_phi);
    cudaFree(d_out);
    return ok;
  }

  void worsen(double& worst, double error) {
    worst = std::isnan(error) ? std::numeric_limits<double>::infinity() : std::max(worst, error);
  }

  int x_nodes() {
    CheckLog log("x_nodes");
    cudaStream_t stream = nullptr;
    if (!cuda_ok(log, "create stream", cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)))
      return log.finish();
    std::map<double, std::vector<float>> planes_p, planes_b;  // X 20 and 22 m/s for the wind hold
    std::map<double, std::vector<std::uint8_t>> planes_flag;
    for (const double wind : {3.0, 5.223, 7.333, 10.0, 20.0, 22.0}) {
      const std::string name = "X " + std::to_string(wind).substr(0, 5) + " m/s";
      Build x;
      if (!build(log, kXBandHz, wind, stream, x)) continue;
      const sc::HostTables& h = x.host;
      const int n_theta = h.incidence_count, n_phi = h.azimuth_count;
      const std::size_t plane = static_cast<std::size_t>(n_theta) * n_phi;
      if (n_theta < 2 || n_phi < 1 || h.calibration.size() != 2 * plane ||
          h.calibration_breaking.size() != 2 * plane ||
          h.calibration_fallback.size() != 2 * plane) {
        log.is_true("table layout, " + name, false);
        continue;
      }
      const double step_deg = 89.0 / (n_theta - 1);
      const ref::Calibration cal(kXBandHz,
                                 wind,
                                 kJoinK,
                                 ref::SeaSpectrum(sea_for_wind(wind)).moments(0.0, kJoinK));
      // K is C's: against the reference (the K bound of sigma0_tables_test.cu) and the device's own
      // C build at U_C.
      log.near_rel("K = K_C against the reference, " + name,
                   h.breaking_scale,
                   cal.breaking_scale(),
                   kFractionRelative);
      if (wind == 3.0 || wind == 10.0 || wind == 22.0) {
        const double u_c = std::clamp(wind, kCBox.wind_low_mps, kCBox.wind_high_mps);
        Build c;
        if (build(log, kCBandHz, u_c, stream, c)) {
          log.near_rel("K of the X build = K of the device's C build at U_C = " +
                           std::to_string(u_c).substr(0, 4) + " m/s, " + name,
                       h.breaking_scale,
                       c.host.breaking_scale,
                       1e-12);
        }
      }
      const ref::Sigma0Model patch(
          kXBandHz,
          wind,
          kJoinK,
          ref::SeaSpectrum(sea_for_wind(wind)).moments(ref::kPi / kSpacing, kJoinK),
          cal.breaking_scale());
      log.near_rel("q = K_C q_T,X of the patch tables against the reference, " + name,
                   h.breaking_fraction,
                   patch.breaking().fraction,
                   kFractionRelative);
      // The carried factor's kinks (C's box edges, 18 and 43 deg) are incidence nodes.
      for (const double kink : {kCBox.incidence_low_deg, kCBox.incidence_high_deg}) {
        const double position = kink / step_deg;
        log.near_abs("C's box edge " + std::to_string(kink).substr(0, 4) +
                         " deg is an incidence node, " + name,
                     position,
                     std::round(position),
                     1e-6);
      }
      // One factor pair and one flag per node for HH and VV (the Bragg ratio kept), at every node.
      double worst_pair = 0.0;
      bool flags_joint = true;
      for (std::size_t at = 0; at < plane; ++at) {
        worsen(worst_pair,
               std::abs(h.calibration[at] - h.calibration[at + plane]) / h.calibration[plane + at]);
        worsen(worst_pair,
               std::abs(h.calibration_breaking[at] - h.calibration_breaking[at + plane]) /
                   h.calibration_breaking[plane + at]);
        flags_joint =
            flags_joint && h.calibration_fallback[at] == h.calibration_fallback[at + plane];
      }
      log.at_most("P_HH = P_VV and b_HH = b_VV at every node (relative), " + name,
                  worst_pair,
                  kFloatRelative);
      log.is_true("fallback flags joint for HH and VV, " + name, flags_joint);
      // Incidence hold: above 43 deg the decomposed nodes' breaking factor is the 43 deg node's.
      {
        const int i43 = static_cast<int>(std::lround(kCBox.incidence_high_deg / step_deg));
        double worst = 0.0;
        int compared = 0;
        for (int j = 0; j < n_phi; ++j) {
          const std::size_t base =
              static_cast<std::size_t>(plane) + static_cast<std::size_t>(j) * n_theta;  // VV plane
          if (h.calibration_fallback[base + i43] != 0) continue;
          for (int i = i43 + 1; i < n_theta; ++i) {
            if (h.calibration_fallback[base + i] != 0) continue;
            ++compared;
            worsen(worst,
                   std::abs(h.calibration_breaking[base + i] / h.calibration_breaking[base + i43] -
                            1.0));
          }
        }
        log.at_most("breaking factor above 43 deg = its 43 deg node (" + std::to_string(compared) +
                        " decomposed nodes), " + name,
                    worst,
                    kFloatRelative);
      }
      if (wind == 20.0 || wind == 22.0) {
        planes_p[wind] = h.calibration;
        planes_b[wind] = h.calibration_breaking;
        planes_flag[wind] = h.calibration_fallback;
      }
      // Node factors and X VV = XMOD2 at about 18 x 24 sampled nodes (C's box edges and XMOD2's
      // among the incidences).
      std::vector<int> incidences;
      for (int i = 0; i < n_theta; i += std::max(1, n_theta / 18)) incidences.push_back(i);
      for (const double d : {18.0, 20.0, 32.5, 37.0, 43.0, 45.0})
        incidences.push_back(static_cast<int>(std::lround(d / step_deg)));
      // Each factor's relative error over max(1, kappa_f/10), kappa_f its condition
      // number from the reference (ref::factor_condition); the raw relative error and the largest
      // kappa are reported.
      double worst_factor = 0.0, worst_raw = 0.0, worst_vv = 0.0, largest_kappa = 0.0;
      int mismatches = 0, flagged = 0, sampled = 0, in_box = 0, contour_flips = 0;
      for (const int i : incidences) {
        for (int j = 0; j < n_phi; j += std::max(1, n_phi / 24)) {
          const double theta = i * step_deg * ref::kPi / 180.0, phi_h = j * ref::kTwoPi / n_phi;
          const ref::NodeSplit node = cal.node(theta, phi_h);
          ++sampled;
          // The reference's distance from the share conditions (X_VV/M_VV and (T_VV - NP)/T_VV
          // against 0.1). The device's physics differ from the reference by up to the node budget
          // in X, W and M, which moves either share by at most about 2 x that budget, so within 4 x
          // the budget of a condition a flag may legitimately differ (counted and reported, not
          // failed).
          double margin = 1.0;
          if (node.formed) {
            const ref::Sigma0 m = cal.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
            const double t = cal.total_ratio(theta, phi_h, ref::Pol::vv) * m.total();
            margin = std::min(std::abs((m.bragg() + m.specular) / m.total() - 0.1),
                              std::abs((t - node.non_polarized) / t - 0.1));
          }
          bool flipped = false;
          for (int pol = 0; pol < 2; ++pol) {
            const std::size_t at = (static_cast<std::size_t>(pol) * n_phi + j) * n_theta + i;
            flipped = flipped || (h.calibration_fallback[at] == 1) != node.factors[pol].fallback;
          }
          if (flipped && margin <= 4.0 * kNodeRelative) {
            ++contour_flips;
            continue;
          }
          for (int pol = 0; pol < 2; ++pol) {
            const std::size_t at = (static_cast<std::size_t>(pol) * n_phi + j) * n_theta + i;
            const ref::CalibrationFactors& f = node.factors[pol];
            mismatches += (h.calibration_fallback[at] == 1) != f.fallback ? 1 : 0;
            const ref::FactorCondition kappa =
                ref::factor_condition(cal, theta, phi_h, pol == 0 ? ref::Pol::hh : ref::Pol::vv);
            const double e_p = std::abs(h.calibration[at] - f.polarized) / f.polarized;
            const double e_b = std::abs(h.calibration_breaking[at] - f.breaking) / f.breaking;
            worsen(worst_raw, std::max(e_p, e_b));
            worsen(worst_factor,
                   e_p * kNodeRelative / ref::conditioned_bound(kNodeRelative, kappa.polarized));
            worsen(worst_factor,
                   e_b * kNodeRelative / ref::conditioned_bound(kNodeRelative, kappa.breaking));
            largest_kappa = std::max({largest_kappa, kappa.polarized, kappa.breaking});
          }
          flagged += node.factors[1].fallback ? 1 : 0;
          const double degrees = i * step_deg;
          if (degrees >= pub::kXmod2Validity.incidence_low_deg - 1e-9 &&
              degrees <= pub::kXmod2Validity.incidence_high_deg + 1e-9 &&
              wind >= pub::kXmod2Validity.wind_low_mps &&
              wind <= pub::kXmod2Validity.wind_high_mps) {
            const std::size_t at = (static_cast<std::size_t>(1) * n_phi + j) * n_theta + i;
            const ref::Sigma0 m = cal.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
            const double vv = h.calibration[at] * (m.bragg() + m.specular) +
                              h.calibration_breaking[at] * m.breaking;
            const double e = ref::empirical_sigma0(ref::Band::x, ref::Pol::vv, wind, theta, phi_h);
            worsen(worst_vv, std::abs(vv / e - 1.0));
            ++in_box;
          }
        }
      }
      log.note("reference fallback at " + std::to_string(flagged) + " of " +
               std::to_string(sampled) +
               " sampled nodes; flags differing within 4 x the node budget of a share condition " +
               std::to_string(contour_flips) + " (not compared), " + name);
      log.equal("fallback flags at the sampled nodes against the reference (mismatches), " + name,
                mismatches,
                0);
      log.note("(reported) raw worst relative factor error " + std::to_string(worst_raw) +
               ", largest condition number " + std::to_string(largest_kappa) + ", " + name);
      log.at_most(
          "P and breaking-factor nodes against the reference, relative / max(1, kappa/10), " + name,
          worst_factor,
          kNodeRelative);
      if (in_box > 0) {
        log.at_most("X VV with the device factors = XMOD2 at the box nodes (" +
                        std::to_string(in_box) + "), " + name,
                    worst_vv,
                    kNodeRelative);
      }
      // The TerraSAR-X looks through device lookups: HH - VV against the reference.
      for (const pub::TsxCleanCase& t : pub::kErmakovTsxClean) {
        if (t.wind_mps != wind) continue;
        const double theta = t.incidence_deg * ref::kPi / 180.0,
                     phi_h = t.look_to_wind_deg * ref::kPi / 180.0;
        std::vector<float> f;
        if (!lookup_factors(log,
                            x,
                            {static_cast<float>(theta)},
                            {static_cast<float>(phi_h)},
                            stream,
                            f))
          continue;
        const ref::Sigma0 mh = cal.mean_model(ref::Pol::hh).evaluate(theta, phi_h, ref::Pol::hh);
        const ref::Sigma0 mv = cal.mean_model(ref::Pol::vv).evaluate(theta, phi_h, ref::Pol::vv);
        const double hh = f[0] * (mh.bragg() + mh.specular) + f[1] * mh.breaking;
        const double vv = f[2] * (mv.bragg() + mv.specular) + f[3] * mv.breaking;
        const double expected = ref::to_db(cal.calibrated_mean(theta, phi_h, ref::Pol::hh) /
                                           cal.calibrated_mean(theta, phi_h, ref::Pol::vv));
        log.near_abs(
            std::string("X HH - VV (dB) through device lookups against the reference, TS-X ") +
                t.date,
            ref::to_db(hh / vv),
            expected,
            ref::to_db(1.0 + 2.0 * kTableRelative));
      }
    }
    // Wind hold: above XMOD2's 20 m/s the X factors are the 20 m/s ones (the same X mean model
    // and the same carried C calibration at 16 m/s).
    if (planes_p.count(20.0) && planes_p.count(22.0)) {
      double worst = 0.0;
      for (std::size_t at = 0; at < planes_p[20.0].size(); ++at) {
        worsen(worst, std::abs(planes_p[22.0][at] / planes_p[20.0][at] - 1.0));
        worsen(worst, std::abs(planes_b[22.0][at] / planes_b[20.0][at] - 1.0));
      }
      log.at_most("X 22 m/s factor nodes = X 20 m/s factor nodes (relative)",
                  worst,
                  kFloatRelative);
      log.is_true("X 22 m/s flags = X 20 m/s flags", planes_flag[20.0] == planes_flag[22.0]);
    }
    cudaStreamDestroy(stream);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::map<std::string, std::function<int()>> checks = {
      {"x_nodes", x_nodes},
  };
  if (argc != 2 || checks.find(argv[1]) == checks.end()) {
    std::cerr << "usage: " << argv[0] << " <check>\n";
    return 2;
  }
  const auto start = std::chrono::steady_clock::now();
  const int result = checks.at(argv[1])();
  std::cout << argv[1] << ": elapsed "
            << std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()
            << " s\n";
  return result;
}

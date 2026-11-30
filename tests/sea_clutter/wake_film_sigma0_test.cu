// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// sea_clutter.wake_film.<check> (docs/explanation/simulation/physics/wake.md): the film elasticity
// axis of the sigma0 tables and the per-patch film, bubble and foam physics.
//   identity           no axis, or E = beta = f = 0, is bitwise the clean tables and lookups
//   axis               the adaptive axis converges within 64 nodes, and the interpolated total is
//                      within 0.05 dB of the exact total at every final interval's midpoint and
//                      quarter points (exact from explicit-node builds)
//   damped_statistics  the per-node slope variances, q and <cos> against the FP64 damped
//                      reference
//   bragg_closed_form  B_E/B_0 and the two-point Bragg damping against the FP64 reference; the
//                      Bragg components carry them
//   bubbles            Bragg x |G_p(eps_eff)|^2/|G_p(eps_MW)|^2, specular and breaking x the
//                      |R(0)|^2 ratio; exactly 1 at beta = 0; non-increasing in beta
//   foam               q_p = 1 - (1 - q(E))(1 - f); the components scale accordingly
//   band_order            X-band damping >= C-band damping (hard where defined); counts reported
//   same_spectrum      the tables' spectrum is the core spectrum the wake's T_D uses
//   determinism        two adaptive builds on two streams are bitwise identical
//   error_paths        invalid explicit nodes are refused (invalid_argument)
//   published_contrasts          published X/C slick contrasts, report only
// Arguments: the check, and for published_contrasts the study reference directory. One GPU (logical
// device 0).

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <curf/simulation/environment/sea_surface/effective_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/marangoni_damping.hpp>
#include <curf/simulation/environment/sea_surface/sea_reflectivity.hpp>
#include <curf/simulation/environment/sea_surface/sea_water_permittivity.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "../wake/shared_physics_reference.hpp"
#include "wake_film_support.hpp"

namespace {

  using namespace sea_clutter_test::wake_film;
  using sea_clutter_test::CheckLog;
  namespace ss = curf::sea_surface;
  namespace wake_ref = wake_shared_physics;

  // A float lookup of FP64 quantities: a few float roundings (kAtNodeRelative of
  // sigma0_tables_test.cu).
  constexpr double kFloatRelative = 1e-5;
  // 0.05 dB on the total above -40 dB.
  constexpr double kAxisBoundDb = 0.05;
  constexpr double kAxisFloorDb = -40.0;

  struct Stream {
    cudaStream_t stream = nullptr;
    Stream() { cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking); }
    ~Stream() {
      if (stream != nullptr) cudaStreamDestroy(stream);
    }
  };

  double seconds_since(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  }

  void report_budget(CheckLog& log, std::chrono::steady_clock::time_point start) {
    const double elapsed = seconds_since(start);
    const char* budget = std::getenv("CURF_SHARED_PHYSICS_BUDGET_S");
    log.note("wall time " + std::to_string(elapsed) + " s (budget " + (budget ? budget : "unset") +
             " s)");
  }

  double relative(double measured, double expected) {
    if (measured == expected) return 0.0;
    return std::abs(measured - expected) /
           std::max(std::abs(expected), static_cast<double>(std::numeric_limits<float>::min()));
  }

  bool same_bits(const void* a, const void* b, std::size_t bytes) {
    return std::memcmp(a, b, bytes) == 0;
  }

  // Probes over kIncidencesDeg and kLooks (and off-grid ones) at one surface.
  std::vector<Probe> look_probes(const sc::PatchSurface& surface, bool off_grid = false) {
    std::vector<Probe> probes;
    std::vector<double> degrees(kIncidencesDeg.begin(), kIncidencesDeg.end());
    std::vector<double> looks(kLooks.begin(), kLooks.end());
    if (off_grid) {
      degrees = {12.3, 25.7, 38.1, 52.9, 71.3};
      looks = {0.31, 1.7, 2.9, 4.4};
    }
    for (const double d : degrees)
      for (const double phi : looks)
        probes.push_back(
            {static_cast<float>(d * ref::kPi / 180.0), static_cast<float>(phi), surface});
    return probes;
  }

  // ---- identity ----

  int identity() {
    CheckLog log("sea_clutter.wake_film.identity");
    const auto start = std::chrono::steady_clock::now();
    Stream s;
    for (const Case c : {Case{kXBandHz, 7.0}, Case{kCBandHz, 10.0}}) {
      Build none, adaptive;
      if (!build(log, c, sc::ElasticityAxis::none, {}, s.stream, none) ||
          !build(log, c, sc::ElasticityAxis::adaptive, {}, s.stream, adaptive))
        continue;
      sc::HostTables a, b;
      if (!log.status_ok("download (no axis)", none.tables.download(a)) ||
          !log.status_ok("download (adaptive)", adaptive.tables.download(b)))
        continue;
      log.is_true(
          "the clean node tables are bitwise the same with an axis, " + case_name(c),
          a.sigma0.size() == b.sigma0.size() &&
              same_bits(a.sigma0.data(), b.sigma0.data(), a.sigma0.size() * 4) &&
              same_bits(a.calibration.data(), b.calibration.data(), a.calibration.size() * 4) &&
              same_bits(a.calibration_breaking.data(),
                        b.calibration_breaking.data(),
                        a.calibration_breaking.size() * 4) &&
              same_bits(a.relaxation_rate_per_s.data(),
                        b.relaxation_rate_per_s.data(),
                        a.relaxation_rate_per_s.size() * 4) &&
              same_bits(a.forcing.data(), b.forcing.data(), a.forcing.size() * 4) &&
              a.breaking_fraction == b.breaking_fraction);
      const sc::TableView v = none.tables.device_view();
      log.equal("no axis: one elasticity node, " + case_name(c), v.elasticity_count, 1);
      std::vector<double> clean_nodes, adaptive_nodes;
      std::vector<sc::SurfaceParameters> clean, parameters;
      if (log.status_ok("download_elasticity (none)",
                        none.tables.download_elasticity(clean_nodes, clean)) &&
          log.status_ok("download_elasticity (adaptive)",
                        adaptive.tables.download_elasticity(adaptive_nodes, parameters))) {
        log.is_true("no axis: the one node is E = 0",
                    clean_nodes.size() == 1 && clean_nodes[0] == 0.0);
        log.is_true("adaptive: node 0 is E = 0 exactly",
                    !adaptive_nodes.empty() && adaptive_nodes[0] == 0.0);
        log.is_true("node 0's surface parameters are bitwise the clean ones",
                    !clean.empty() && !parameters.empty() &&
                        same_bits(&clean[0], &parameters[0], sizeof(sc::SurfaceParameters)));
      }
      // Every lookup at E = beta = f = 0 is the clean overload bitwise, with and without an axis.
      for (Build* tables : {&none, &adaptive}) {
        std::vector<ProbeOut> out;
        std::vector<Probe> probes = look_probes({0.0f, 0.0f, 0.0f}, true);
        const std::vector<Probe> on_grid = look_probes({0.0f, 0.0f, 0.0f});
        probes.insert(probes.end(), on_grid.begin(), on_grid.end());
        if (!run_probes(log, *tables, probes, s.stream, out)) continue;
        bool identical = true;
        for (const ProbeOut& o : out) {
          identical = identical && same_bits(o.sigma, o.clean, sizeof(o.sigma)) &&
                      o.breaking_fraction == o.clean_breaking_fraction;
          for (int pol = 0; pol < 2; ++pol)
            for (int d = 0; d < 2; ++d) identical = identical && o.rho[pol][d] == 1.0;
          identical = identical && o.spectrum_ratio[0] == 1.0 && o.spectrum_ratio[1] == 1.0;
        }
        log.is_true(std::string("E = beta = f = 0 gives the clean lookups bitwise (") +
                        (tables == &none ? "no axis" : "adaptive axis") + "), " + case_name(c),
                    identical);
      }
    }
    report_budget(log, start);
    return log.finish();
  }

  // ---- axis ----

  struct AxisProbe {
    float modulus;
    const char* where;  // midpoint, quarter or eighth
  };

  // The probes of one final interval [a, b]: linear in E on the first (from 0), in ln E elsewhere.
  void interval_probes(double a, double b, std::vector<AxisProbe>& out) {
    const auto at = [&](double u) {
      return a == 0.0 ? u * b : std::exp(std::log(a) + u * (std::log(b) - std::log(a)));
    };
    out.push_back({static_cast<float>(at(0.5)), "midpoint"});
    out.push_back({static_cast<float>(at(0.25)), "quarter"});
    out.push_back({static_cast<float>(at(0.75)), "quarter"});
    out.push_back({static_cast<float>(at(0.125)), "eighth (report)"});
    out.push_back({static_cast<float>(at(0.875)), "eighth (report)"});
  }

  int axis() {
    CheckLog log("sea_clutter.wake_film.axis");
    const auto start = std::chrono::steady_clock::now();
    Stream s;
    // Node counts and convergence at five winds; the independent probe check at the winds that
    // need the most nodes (5, 7 m/s) and at 10 m/s.
    for (const double wind : {3.0, 5.0, 7.0, 10.0, 15.0}) {
      for (const double hz : {kXBandHz, kCBandHz}) {
        const Case c{hz, wind};
        Build adaptive;
        if (!build(log, c, sc::ElasticityAxis::adaptive, {}, s.stream, adaptive)) continue;
        sc::ElasticityAxisReport report{};
        std::vector<double> nodes;
        std::vector<sc::SurfaceParameters> parameters;
        if (!log.status_ok("elasticity_axis report", adaptive.tables.elasticity_axis(report)) ||
            !log.status_ok("download_elasticity",
                           adaptive.tables.download_elasticity(nodes, parameters)))
          continue;
        log.is_true("the adaptive axis converged, " + case_name(c) + " (" +
                        std::to_string(report.node_count) + " nodes, worst probe " +
                        std::to_string(report.worst_probe_db) + " dB)",
                    report.converged);
        log.at_most("node count <= 64, " + case_name(c), report.node_count, sc::kElasticityNodeCap);
        log.equal("report node count = downloaded nodes, " + case_name(c),
                  report.node_count,
                  static_cast<std::int64_t>(nodes.size()));
        bool shape = nodes.size() >= 2 && nodes[0] == 0.0 &&
                     nodes[1] == sc::kElasticityAxisLow_n_m &&
                     nodes.back() == ss::film_modulus_cap_n_m();
        for (std::size_t i = 1; i < nodes.size(); ++i) shape = shape && nodes[i] > nodes[i - 1];
        log.is_true("axis nodes: 0, E_lo, ascending, last E_hi = E(x = 0.99), " + case_name(c),
                    shape);
        if (!(wind == 5.0 || wind == 7.0 || wind == 10.0) || !shape) continue;

        // Exact totals at every probe, from explicit-node builds of at most 64 nodes.
        std::vector<AxisProbe> probes;
        for (std::size_t i = 0; i + 1 < nodes.size(); ++i)
          interval_probes(nodes[i], nodes[i + 1], probes);
        std::vector<double> exact_total(probes.size() * 2 * kIncidencesDeg.size() * kLooks.size(),
                                        0.0);
        const std::size_t per_probe = 2 * kIncidencesDeg.size() * kLooks.size();
        for (std::size_t first = 0; first < probes.size(); first += sc::kElasticityNodeCap - 1) {
          const std::size_t last = std::min(probes.size(), first + sc::kElasticityNodeCap - 1);
          std::vector<double> explicit_nodes = {0.0};
          std::vector<std::pair<double, std::size_t>> order;
          for (std::size_t p = first; p < last; ++p) order.push_back({probes[p].modulus, p});
          std::sort(order.begin(), order.end());
          for (const auto& [modulus, index] : order) {
            if (modulus > explicit_nodes.back()) explicit_nodes.push_back(modulus);
          }
          Build exact;
          if (!build(log, c, sc::ElasticityAxis::explicit_nodes, explicit_nodes, s.stream, exact))
            break;
          std::vector<Probe> look;
          for (std::size_t p = first; p < last; ++p) {
            const std::vector<Probe> at = look_probes({probes[p].modulus, 0.0f, 0.0f});
            look.insert(look.end(), at.begin(), at.end());
          }
          std::vector<ProbeOut> out;
          if (!run_probes(log, exact, look, s.stream, out)) break;
          for (std::size_t p = first; p < last; ++p) {
            for (std::size_t l = 0; l < kIncidencesDeg.size() * kLooks.size(); ++l) {
              const ProbeOut& o = out[(p - first) * kIncidencesDeg.size() * kLooks.size() + l];
              for (int pol = 0; pol < 2; ++pol)
                exact_total[p * per_probe + 2 * l + pol] = total(o, pol);
            }
          }
        }
        std::vector<Probe> look;
        for (const AxisProbe& p : probes) {
          const std::vector<Probe> at = look_probes({p.modulus, 0.0f, 0.0f});
          look.insert(look.end(), at.begin(), at.end());
        }
        std::vector<ProbeOut> interpolated;
        if (!run_probes(log, adaptive, look, s.stream, interpolated)) continue;
        double worst_hard = 0.0, worst_eighth = 0.0;
        std::string where;
        int counted = 0;
        for (std::size_t p = 0; p < probes.size(); ++p) {
          for (std::size_t l = 0; l < kIncidencesDeg.size() * kLooks.size(); ++l) {
            for (int pol = 0; pol < 2; ++pol) {
              const double exact = exact_total[p * per_probe + 2 * l + pol];
              if (!(exact > 0.0) || 10.0 * std::log10(exact) < kAxisFloorDb) continue;
              const double error = std::abs(contrast_db(
                  total(interpolated[p * kIncidencesDeg.size() * kLooks.size() + l], pol),
                  exact));
              const bool hard = std::string(probes[p].where).find("report") == std::string::npos;
              if (hard) {
                ++counted;
                if (!(error <= worst_hard)) {
                  worst_hard = std::isnan(error) ? std::numeric_limits<double>::infinity() : error;
                  where = std::string(probes[p].where) + " E " + std::to_string(probes[p].modulus) +
                          " " + (pol == 0 ? "HH" : "VV") + " " +
                          std::to_string(kIncidencesDeg[l / kLooks.size()]) + " deg " +
                          look_name(kLooks[l % kLooks.size()]);
                }
              } else {
                worst_eighth = std::max(worst_eighth, error);
              }
            }
          }
        }
        log.at_least("probes counted (total >= -40 dB), " + case_name(c), counted, 1);
        log.at_most("|interpolated - exact| total (dB) at midpoints and quarter points, " +
                        case_name(c) + " (worst at " + where + ")",
                    worst_hard,
                    kAxisBoundDb);
        log.note("report: worst eighth-point error " + std::to_string(worst_eighth) + " dB, " +
                 case_name(c));
      }
    }
    report_budget(log, start);
    return log.finish();
  }

  // ---- damped statistics ----

  int damped_statistics() {
    CheckLog log("sea_clutter.wake_film.damped_statistics");
    const auto start = std::chrono::steady_clock::now();
    Stream s;
    const std::vector<double> nodes = {0.0, 1e-4, 1e-3, 1e-2, 0.035, 0.1, 0.5, 1.0};
    for (const Case c : {Case{kXBandHz, 7.0}, Case{kCBandHz, 5.0}}) {
      Build tables;
      std::vector<double> downloaded;
      std::vector<sc::SurfaceParameters> parameters;
      if (!build(log, c, sc::ElasticityAxis::explicit_nodes, nodes, s.stream, tables) ||
          !log.status_ok("download_elasticity",
                         tables.tables.download_elasticity(downloaded, parameters)))
        continue;
      log.is_true("explicit nodes are kept exactly", downloaded == nodes);
      const ref::SeaMoments sea = case_moments(c)[0];
      const double k_radar = ref::radar_wavenumber(c.frequency_hz);
      // q = K q_T, K the clean sea state's breaking level from the reference Calibration over the
      // full band [0, join_k); the film does not change K.
      const ref::SeaSpectrum sea_spectrum(sea_for_wind(c.wind_mps));
      const ref::Calibration calibration(c.frequency_hz,
                                         c.wind_mps,
                                         kJoinK,
                                         sea_spectrum.moments(0.0, kJoinK));
      const double level = calibration.breaking_scale();
      log.note("breaking level K " + std::to_string(level) + ", " + case_name(c));
      for (std::size_t i = 0; i < nodes.size() && i < parameters.size(); ++i) {
        const wake_ref::DampedSpectrum spectrum(c.wind_mps, nodes[i]);
        const ref::SlopeMoments tilt =
            wake_ref::slope_moments(spectrum, kJoinK, ref::kTiltDividing * k_radar);
        const ref::BreakingStatistics breaking =
            wake_ref::breaking_statistics(spectrum, ref::breaking_limit(k_radar));
        const std::string at = ", E " + std::to_string(nodes[i]) + ", " + case_name(c);
        log.near_rel("tilt up slope variance" + at,
                     parameters[i].tilt_up_slope_variance,
                     sea[0] + tilt.up,
                     1e-4);
        log.near_rel("tilt cross slope variance" + at,
                     parameters[i].tilt_cross_slope_variance,
                     sea[1] + tilt.cross,
                     1e-4);
        if (breaking.fraction == 0.0) {
          log.near_abs("q (reference 0)" + at, parameters[i].breaking_fraction, 0.0, 0.0);
        } else {
          log.near_rel("q = K q_T on the damped spectrum (the clean-sea q bound, 1e-3)" + at,
                       parameters[i].breaking_fraction,
                       level * breaking.fraction,
                       1e-3);
          log.near_abs("<cos> of the damped breaking length" + at,
                       parameters[i].breaker_mean_cos,
                       breaking.mean_cos,
                       1e-4);
        }
        if (i > 0) {
          log.at_most("damping does not raise q" + at,
                      parameters[i].breaking_fraction,
                      parameters[0].breaking_fraction);
        }
      }
    }
    report_budget(log, start);
    return log.finish();
  }

  // ---- Bragg in closed form per patch ----

  int bragg_closed_form() {
    CheckLog log("sea_clutter.wake_film.bragg_closed_form");
    const auto start = std::chrono::steady_clock::now();
    Stream s;
    const std::vector<double> nodes = {0.0, 1e-3, 1e-2, 0.035, 0.1, 1.0};
    for (const Case c : {Case{kXBandHz, 7.0}, Case{kCBandHz, 7.0}}) {
      Build tables;
      if (!build(log, c, sc::ElasticityAxis::explicit_nodes, nodes, s.stream, tables)) continue;
      const double k_radar = ref::radar_wavenumber(c.frequency_hz);
      const wake_ref::DampedSpectrum clean(c.wind_mps, 0.0);
      double worst_ratio = 0.0, worst_rho = 0.0, worst_component = 0.0, worst_grazing = 0.0;
      bool grazing_finite = true, grazing_clean_one = true;
      for (const double e : {1e-3, 0.0035, 0.02, 0.1, 0.7}) {
        std::vector<Probe> probes = look_probes({static_cast<float>(e), 0.0f, 0.0f}, true);
        const std::vector<Probe> on_grid = look_probes({static_cast<float>(e), 0.0f, 0.0f});
        probes.insert(probes.end(), on_grid.begin(), on_grid.end());
        // Grazing looks, where theta_l + s passes 90 deg (the back-facing facet).
        const std::size_t first_grazing = probes.size();
        for (const double degrees : {80.0, 85.0, 89.0})
          for (const double phi : kLooks)
            probes.push_back({static_cast<float>(degrees * ref::kPi / 180.0),
                              static_cast<float>(phi),
                              {static_cast<float>(e), 0.0f, 0.0f}});
        std::vector<ProbeOut> out;
        if (!run_probes(log, tables, probes, s.stream, out)) continue;
        const wake_ref::DampedSpectrum damped(c.wind_mps, static_cast<float>(e));
        std::vector<ProbeOut> clean_out;
        std::vector<Probe> zero = probes;
        for (Probe& p : zero) p.surface = {0.0f, 0.0f, 0.0f};
        if (!run_probes(log, tables, zero, s.stream, clean_out)) continue;
        for (std::size_t i = 0; i < probes.size(); ++i) {
          const Probe& p = probes[i];
          const ProbeOut& o = out[i];
          const double theta = p.theta;
          const double phi = p.phi;
          const double k_bragg = 2.0 * k_radar * std::sin(theta);
          for (int d = 0; d < 2; ++d) {
            const double phi_d = d == 0 ? phi + ref::kPi : phi;
            const double b0 = clean.saturation(k_bragg, phi_d);
            const double expected_ratio = b0 > 0.0 ? damped.saturation(k_bragg, phi_d) / b0 : 0.0;
            worst_ratio = std::max(
                worst_ratio,
                std::abs(o.spectrum_ratio[d] - expected_ratio) - 1e-7 * expected_ratio - 1e-9);
            // The in-plane slope deviations of the device's own interpolated states
            // (damped_statistics checks them).
            const double c2 = std::cos(phi) * std::cos(phi), s2 = std::sin(phi) * std::sin(phi);
            const double slope_e = std::sqrt(o.tilt_up * c2 + o.tilt_cross * s2);
            const double slope_0 =
                std::sqrt(clean_out[i].tilt_up * c2 + clean_out[i].tilt_cross * s2);
            for (int pol = 0; pol < 2; ++pol) {
              const double expected = wake_ref::bragg_damping(clean,
                                                              damped,
                                                              k_radar,
                                                              theta,
                                                              phi_d,
                                                              pol == 1,
                                                              slope_0,
                                                              slope_e);
              worst_rho =
                  std::max(worst_rho, std::abs(o.rho[pol][d] - expected) - 1e-6 * expected - 1e-9);
              if (i >= first_grazing) {
                // B_E <= B_0 at every k (y >= 1), so rho_d is at most the clean spectrum's
                // two-point sum at the damped tilt over that at the clean tilt (a derived bound).
                const double clean_sum =
                    wake_ref::bragg_point(clean, k_radar, theta + slope_0, phi_d, pol == 1) +
                    wake_ref::bragg_point(clean, k_radar, theta - slope_0, phi_d, pol == 1);
                const double tilt_only =
                    clean_sum > 0.0
                        ? (wake_ref::bragg_point(clean, k_radar, theta + slope_e, phi_d, pol == 1) +
                           wake_ref::bragg_point(clean,
                                                 k_radar,
                                                 theta - slope_e,
                                                 phi_d,
                                                 pol == 1)) /
                              clean_sum
                        : 0.0;
                grazing_finite = grazing_finite && std::isfinite(o.rho[pol][d]) &&
                                 std::isfinite(o.sigma[pol][d]);
                worst_grazing =
                    std::max(worst_grazing, o.rho[pol][d] - tilt_only * (1.0 + 1e-6) - 1e-9);
                grazing_clean_one = grazing_clean_one && clean_out[i].rho[pol][d] == 1.0;
              }
              // The Bragg component: (1 - q_p) x the clean table x rho (beta = f = 0, so q_p =
              // q(E)).
              const double component = (1.0 - static_cast<double>(o.breaking_fraction)) *
                                       o.table_bragg[pol][d] * o.rho[pol][d];
              worst_component = std::max(worst_component, relative(o.sigma[pol][d], component));
            }
          }
        }
      }
      log.at_most("B_E/B_0 at k_B against the FP64 damped reference (beyond 1e-7 rel + 1e-9), " +
                      case_name(c),
                  worst_ratio,
                  0.0);
      log.at_most(
          "two-point Bragg damping rho against the FP64 reference (beyond 1e-6 rel + 1e-9), " +
              case_name(c),
          worst_rho,
          0.0);
      log.at_most("Bragg component = (1 - q_p) table rho (relative), " + case_name(c),
                  worst_component,
                  kFloatRelative);
      log.is_true("rho and the Bragg components are finite at 80/85/89 deg, " + case_name(c),
                  grazing_finite);
      log.at_most(
          "rho_d <= the clean two-point tilt ratio at 80/85/89 deg (beyond 1e-6 rel + 1e-9), " +
              case_name(c),
          worst_grazing,
          0.0);
      log.is_true("rho_d = 1 exactly at E = 0 at 80/85/89 deg, " + case_name(c), grazing_clean_one);
    }
    report_budget(log, start);
    return log.finish();
  }

  // ---- bubbles ----

  int bubbles() {
    CheckLog log("sea_clutter.wake_film.bubbles");
    const auto start = std::chrono::steady_clock::now();
    Stream s;
    for (const Case c : {Case{kXBandHz, 7.0}, Case{kCBandHz, 3.0}, Case{kCBandHz, 12.0}}) {
      Build tables;
      if (!build(log, c, sc::ElasticityAxis::none, {}, s.stream, tables)) continue;
      const sc::TableView view = tables.tables.device_view();
      const std::complex<double> water = wake_ref::sea_water_permittivity(c.frequency_hz);
      log.near_rel(
          "view water permittivity (real) = Meissner-Wentz at 15 C, 35 psu, " + case_name(c),
          view.water_permittivity[0],
          water.real(),
          1e-13);
      log.near_rel("view water permittivity (imag), " + case_name(c),
                   view.water_permittivity[1],
                   water.imag(),
                   1e-13);
      double worst = 0.0;
      bool monotone = true, exact_zero = true;
      std::vector<std::array<double, 8>> previous;
      for (const double beta : {0.0, 1e-6, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.64}) {
        const std::vector<Probe> probes = look_probes({0.0f, static_cast<float>(beta), 0.0f});
        std::vector<ProbeOut> out;
        if (!run_probes(log, tables, probes, s.stream, out)) break;
        std::vector<std::array<double, 8>> current;
        for (std::size_t i = 0; i < probes.size(); ++i) {
          const ProbeOut& o = out[i];
          std::array<double, 8> values{};
          for (int pol = 0; pol < 2; ++pol) {
            const double bragg = wake_ref::bubble_bragg_factor(probes[i].theta,
                                                               water,
                                                               static_cast<float>(beta),
                                                               pol == 1);
            const double reflect =
                wake_ref::bubble_reflectivity_factor(water, static_cast<float>(beta));
            const double expected[4] = {o.clean[pol][0] * bragg,
                                        o.clean[pol][1] * bragg,
                                        o.clean[pol][2] * reflect,
                                        o.clean[pol][3] * reflect};
            for (int k = 0; k < 4; ++k) {
              worst = std::max(worst, relative(o.sigma[pol][k], expected[k]));
              values[4 * pol + k] = o.sigma[pol][k];
            }
          }
          if (beta == 0.0) exact_zero = exact_zero && same_bits(o.sigma, o.clean, sizeof(o.sigma));
          current.push_back(values);
        }
        if (!previous.empty())
          for (std::size_t i = 0; i < current.size(); ++i)
            for (int k = 0; k < 8; ++k) monotone = monotone && current[i][k] <= previous[i][k];
        previous = current;
      }
      log.at_most("components x the exact SPM ratio (Bragg) and the |R(0)|^2 ratio (relative), " +
                      case_name(c),
                  worst,
                  kFloatRelative);
      log.is_true("beta = 0 is the clean lookup bitwise, " + case_name(c), exact_zero);
      log.is_true("every component non-increasing in beta, " + case_name(c), monotone);
    }
    report_budget(log, start);
    return log.finish();
  }

  // ---- foam ----

  int foam() {
    CheckLog log("sea_clutter.wake_film.foam");
    const auto start = std::chrono::steady_clock::now();
    Stream s;
    const Case c{kXBandHz, 7.0};
    Build tables;
    if (!build(log,
               c,
               sc::ElasticityAxis::explicit_nodes,
               {0.0, 1e-3, 0.02, 0.3},
               s.stream,
               tables))
      return log.finish();
    double worst_q = 0.0, worst_components = 0.0;
    bool unit = true, zero_foam = true;
    for (const double e : {0.0, 1e-3, 0.02, 0.3}) {
      std::vector<ProbeOut> base;
      if (!run_probes(log,
                      tables,
                      look_probes({static_cast<float>(e), 0.0f, 0.0f}),
                      s.stream,
                      base))
        break;
      for (const double f : {0.0, 0.01, 0.3, 0.9, 1.0}) {
        std::vector<ProbeOut> out;
        if (!run_probes(log,
                        tables,
                        look_probes({static_cast<float>(e), 0.0f, static_cast<float>(f)}),
                        s.stream,
                        out))
          break;
        for (std::size_t i = 0; i < out.size(); ++i) {
          const ProbeOut& o = out[i];
          const double q_a = o.q;
          const double q_p = 1.0 - (1.0 - q_a) * (1.0 - static_cast<float>(f));
          worst_q = std::max(worst_q, relative(o.breaking_fraction, q_p));
          if (f == 1.0) unit = unit && o.breaking_fraction == 1.0f;
          if (f == 0.0) zero_foam = zero_foam && o.breaking_fraction == static_cast<float>(q_a);
          for (int pol = 0; pol < 2; ++pol) {
            // Bragg and specular scale by (1 - q_p); breaking is q_p sigma_wb(<cos>_eff).
            for (int k = 0; k < 3; ++k) {
              const double expected = base[i].sigma[pol][k] * (1.0 - q_p) / (1.0 - q_a);
              if (q_a < 1.0)
                worst_components = std::max(worst_components, relative(o.sigma[pol][k], expected));
            }
            worst_components =
                std::max(worst_components, relative(o.sigma[pol][3], q_p * o.breaker_foam));
          }
        }
      }
    }
    log.at_most("q_p = 1 - (1 - q(E))(1 - f) (relative)", worst_q, kFloatRelative);
    log.is_true("f = 1 gives q_p = 1 exactly", unit);
    log.is_true("f = 0 gives q_p = (float) q(E) exactly", zero_foam);
    log.at_most("Bragg and specular x (1 - q_p), breaking = q_p sigma_wb(<cos>_eff) (relative)",
                worst_components,
                kFloatRelative);
    report_budget(log, start);
    return log.finish();
  }

  // ---- band_order: spectral, from the core spectrum on the device ----

  struct SpectralCase {
    double wind;
    double modulus;
    double k_x;
    double k_c;
    int wind_index;
  };
  struct SpectralOut {
    double x_clean, x_damped, c_clean, c_damped;
    double x_growth, c_growth;  // the damped growth rate along the wind at each band's k_B
  };

  __global__ void spectral_kernel(const SpectralCase* in,
                                  int n,
                                  ss::KhccTransitionTable table,
                                  const ss::KhccBreakingSourceTable* sources,
                                  SpectralOut* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const ss::KhccWind wind = ss::khcc_wind(in[i].wind);
    // The clean wind's J for both spectra.
    const ss::KhccSpectrum clean{wind, table, 0.0, sources[in[i].wind_index]};
    const ss::KhccSpectrum damped{wind, table, in[i].modulus, sources[in[i].wind_index]};
    out[i] = {clean.saturation(in[i].k_x, 0.0),
              damped.saturation(in[i].k_x, 0.0),
              clean.saturation(in[i].k_c, 0.0),
              damped.saturation(in[i].k_c, 0.0),
              damped.growth(in[i].k_x),
              damped.growth(in[i].k_c)};
  }

  int band_order() {
    CheckLog log("sea_clutter.wake_film.band_order");
    const auto start = std::chrono::steady_clock::now();
    std::vector<double> cumulative(ss::kKhccTransitionPanels + 1),
        density(ss::kKhccTransitionPanels + 1);
    ss::build_khcc_transition_table(cumulative.data(), density.data());
    double* d_table = nullptr;
    const std::size_t entries = cumulative.size();
    if (!cuda_ok(log,
                 "allocate table",
                 cudaMalloc(reinterpret_cast<void**>(&d_table), 2 * entries * sizeof(double))) ||
        !cuda_ok(log,
                 "upload table",
                 cudaMemcpy(d_table,
                            cumulative.data(),
                            entries * sizeof(double),
                            cudaMemcpyHostToDevice)) ||
        !cuda_ok(log,
                 "upload table",
                 cudaMemcpy(d_table + entries,
                            density.data(),
                            entries * sizeof(double),
                            cudaMemcpyHostToDevice)))
      return log.finish();
    const std::vector<double> nodes = contrast_nodes();
    const std::vector<double> winds = {3.0, 5.0, 7.0, 10.0, 12.0, 15.0};
    // Each wind's J by the core host builder, uploaded.
    std::vector<double*> d_sources(winds.size(), nullptr);
    std::vector<ss::KhccBreakingSourceTable> tables_by_wind;
    for (std::size_t w = 0; w < winds.size(); ++w) {
      std::vector<double> source(ss::kKhccSourceNodeCount);
      ss::build_khcc_breaking_source_table(ss::khcc_wind(winds[w]),
                                           {cumulative.data(), density.data()},
                                           source.data());
      if (!cuda_ok(log,
                   "allocate J",
                   cudaMalloc(reinterpret_cast<void**>(&d_sources[w]),
                              sizeof(double) * source.size())) ||
          !cuda_ok(log,
                   "upload J",
                   cudaMemcpy(d_sources[w],
                              source.data(),
                              sizeof(double) * source.size(),
                              cudaMemcpyHostToDevice)))
        return log.finish();
      tables_by_wind.push_back({d_sources[w]});
    }
    ss::KhccBreakingSourceTable* d_source_tables = nullptr;
    if (!cuda_ok(log,
                 "allocate tables",
                 cudaMalloc(reinterpret_cast<void**>(&d_source_tables),
                            sizeof(ss::KhccBreakingSourceTable) * winds.size())) ||
        !cuda_ok(log,
                 "upload tables",
                 cudaMemcpy(d_source_tables,
                            tables_by_wind.data(),
                            sizeof(ss::KhccBreakingSourceTable) * winds.size(),
                            cudaMemcpyHostToDevice)))
      return log.finish();
    std::vector<SpectralCase> cases;
    std::vector<double> incidence;
    for (std::size_t w = 0; w < winds.size(); ++w) {
      const double wind = winds[w];
      for (std::size_t n = 1; n < nodes.size(); ++n) {
        for (const double degrees : kIncidencesDeg) {
          const double theta = degrees * ref::kPi / 180.0;
          cases.push_back({wind,
                           nodes[n],
                           wake_ref::bragg_wavenumber(kXBandHz, theta),
                           wake_ref::bragg_wavenumber(kCBandHz, theta),
                           static_cast<int>(w)});
          incidence.push_back(degrees);
        }
      }
    }
    SpectralCase* d_cases = nullptr;
    SpectralOut* d_out = nullptr;
    std::vector<SpectralOut> out(cases.size());
    const int n = static_cast<int>(cases.size());
    if (!cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_cases), sizeof(SpectralCase) * n)) ||
        !cuda_ok(log,
                 "allocate",
                 cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(SpectralOut) * n)) ||
        !cuda_ok(
            log,
            "upload",
            cudaMemcpy(d_cases, cases.data(), sizeof(SpectralCase) * n, cudaMemcpyHostToDevice)))
      return log.finish();
    spectral_kernel<<<(n + 127) / 128, 128>>>(d_cases,
                                              n,
                                              {d_table, d_table + entries},
                                              d_source_tables,
                                              d_out);
    if (!cuda_ok(log, "kernel", cudaDeviceSynchronize()) ||
        !cuda_ok(log,
                 "download",
                 cudaMemcpy(out.data(), d_out, sizeof(SpectralOut) * n, cudaMemcpyDeviceToHost)))
      return log.finish();
    cudaFree(d_cases);
    cudaFree(d_out);
    cudaFree(d_table);
    cudaFree(d_source_tables);
    for (double* source : d_sources) cudaFree(source);
    int applicable = 0, hard = 0, failures = 0, window = 0, window_failures = 0, x_zero = 0,
        c_zero = 0, both_zero = 0;
    int sourced = 0, sourced_failures = 0, sourced_x = 0, sourced_c = 0;
    double tightest = std::numeric_limits<double>::infinity();
    double sourced_tightest = std::numeric_limits<double>::infinity();
    for (int i = 0; i < n; ++i) {
      const SpectralOut& o = out[i];
      if (!(o.x_clean > 0.0) || !(o.c_clean > 0.0))
        continue;  // clean cutoff: no Bragg wave to damp
      const double x_db = o.x_damped > 0.0 ? 10.0 * std::log10(o.x_clean / o.x_damped)
                                           : std::numeric_limits<double>::infinity();
      if (!(x_db >= 0.5)) continue;  // only where the X value is >= 0.5 dB
      ++applicable;
      if (o.x_damped == 0.0 || o.c_damped == 0.0) {
        (o.x_damped == 0.0 && o.c_damped == 0.0 ? both_zero
         : o.x_damped == 0.0                    ? x_zero
                                                : c_zero) += 1;
        continue;  // reported
      }
      const double c_db = 10.0 * std::log10(o.c_clean / o.c_damped);
      const double resonance = wake_ref::resonance_modulus(cases[i].k_c);
      if (std::abs(std::log(cases[i].modulus / resonance)) < std::log(2.0)) {  // reported
        ++window;
        if (x_db < c_db) ++window_failures;
        continue;
      }
      // Hard only where both Bragg waves are wind-driven (damped growth > 0 at both k_B); a wave
      // sustained by the breaking source alone is KHCC's cutoff: reported.
      if (!(o.x_growth > 0.0) || !(o.c_growth > 0.0)) {
        ++sourced;
        if (!(o.x_growth > 0.0)) ++sourced_x;
        if (!(o.c_growth > 0.0)) ++sourced_c;
        sourced_tightest = std::min(sourced_tightest, x_db - c_db);
        if (x_db < c_db) ++sourced_failures;
        continue;
      }
      ++hard;
      tightest = std::min(tightest, x_db - c_db);
      if (!(x_db >= c_db)) ++failures;
    }
    log.at_least("hard cases (wind-driven at both k_B, outside the C-band resonance window)",
                 hard,
                 1);
    log.equal("X-band damping >= C-band damping, failures (tightest margin " +
                  std::to_string(tightest) + " dB)",
              failures,
              0);
    log.note("report: applicable " + std::to_string(applicable) + "; inside the resonance window " +
             std::to_string(window) + " (X < C in " + std::to_string(window_failures) +
             "); zero damped spectrum: X only " + std::to_string(x_zero) + ", C only " +
             std::to_string(c_zero) + ", both " + std::to_string(both_zero) +
             "; source-sustained (damped growth <= 0 at X " + std::to_string(sourced_x) +
             ", at C " + std::to_string(sourced_c) + ") " + std::to_string(sourced) +
             " with X < C in " + std::to_string(sourced_failures) + ", tightest " +
             std::to_string(sourced_tightest) + " dB");
    report_budget(log, start);
    return log.finish();
  }

  // ---- same spectrum ----

  struct SpectrumPoint {
    double k;
    double phi;
    double modulus;
  };

  __global__ void table_spectrum_kernel(sc::TableView view,
                                        double friction,
                                        double roughness,
                                        const SpectrumPoint* in,
                                        int n,
                                        double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const ss::KhccSpectrum spectrum{{friction, roughness},
                                    view.transition,
                                    in[i].modulus,
                                    view.breaking_source};
    out[i] = spectrum.saturation(in[i].k, in[i].phi);
  }

  int same_spectrum() {
    CheckLog log("sea_clutter.wake_film.same_spectrum");
    const auto start = std::chrono::steady_clock::now();
    Stream s;
    // J (the breaking source) of the sea-clutter device march against the core host
    // builder that scene_sbr and fade_horizon use, at five winds.
    for (const double wind_mps : {3.0, 5.0, 7.0, 10.0, 15.0}) {
      const Case c{kXBandHz, wind_mps};
      Build tables;
      if (!build(log, c, sc::ElasticityAxis::none, {}, s.stream, tables)) continue;
      const sc::TableView view = tables.tables.device_view();
      std::vector<double> host_cumulative(ss::kKhccTransitionPanels + 1),
          host_density(ss::kKhccTransitionPanels + 1);
      ss::build_khcc_transition_table(host_cumulative.data(), host_density.data());
      std::vector<double> host_source(ss::kKhccSourceNodeCount),
          device_source(ss::kKhccSourceNodeCount);
      ss::build_khcc_breaking_source_table(ss::khcc_wind(wind_mps),
                                           {host_cumulative.data(), host_density.data()},
                                           host_source.data());
      if (!log.is_true("the tables carry a breaking-source table",
                       view.breaking_source.integral != nullptr) ||
          !cuda_ok(log,
                   "download J",
                   cudaMemcpy(device_source.data(),
                              view.breaking_source.integral,
                              sizeof(double) * device_source.size(),
                              cudaMemcpyDeviceToHost)))
        continue;
      // Each integrand is (n+1) powers of a root solved to 1e-15 in ln x (|ln x| <= 12) plus
      // libm rounding, under 1e-13 relative; the cumulative trapezoid of <= 801 terms in another
      // summation order adds <= 801 ulp, 9e-14; 1e-12 relative bounds both with a 5x margin. Near
      // the grid start J is a few small terms, so the floor is 1e-15 of J(k_wb).
      const double total = host_source.back();
      double worst_source = 0.0;
      for (int node = 0; node < ss::kKhccSourceNodeCount; ++node) {
        worst_source = std::max(worst_source,
                                std::abs(device_source[node] - host_source[node]) -
                                    1e-12 * std::abs(host_source[node]) - 1e-15 * total);
      }
      log.at_most(
          "the device J of the tables = the core host builder's J (beyond 1e-12 rel + 1e-15 "
          "J(k_wb)), U10 " +
              std::to_string(wind_mps).substr(0, 4) + " m/s",
          worst_source,
          0.0);
    }
    for (const Case c : {Case{kXBandHz, 3.0}, Case{kCBandHz, 7.0}}) {
      Build tables;
      if (!build(log, c, sc::ElasticityAxis::none, {}, s.stream, tables)) continue;
      const sc::TableView view = tables.tables.device_view();
      std::vector<double> host_cumulative(ss::kKhccTransitionPanels + 1),
          host_density(ss::kKhccTransitionPanels + 1);
      ss::build_khcc_transition_table(host_cumulative.data(), host_density.data());
      std::vector<double> device_cumulative(host_cumulative.size()),
          device_density(host_density.size());
      if (!cuda_ok(log,
                   "download table",
                   cudaMemcpy(device_cumulative.data(),
                              view.transition.cumulative,
                              sizeof(double) * device_cumulative.size(),
                              cudaMemcpyDeviceToHost)) ||
          !cuda_ok(log,
                   "download table",
                   cudaMemcpy(device_density.data(),
                              view.transition.density,
                              sizeof(double) * device_density.size(),
                              cudaMemcpyDeviceToHost)))
        continue;
      // 1e-13 relative above an absolute floor of 1e-15 of the total (the cumulative entries)
      // or 1e-15 (the density, at most 1): below x = 0.12 the density is 1 - erf cancellation,
      // where host and device erf differ by an ulp (1.1e-16) of numbers near 1.
      const double total = host_cumulative.back();
      double worst_table = 0.0;
      for (std::size_t i = 0; i < host_cumulative.size(); ++i) {
        worst_table = std::max({worst_table,
                                std::abs(device_cumulative[i] - host_cumulative[i]) -
                                    1e-13 * std::abs(host_cumulative[i]) - 1e-15 * total,
                                std::abs(device_density[i] - host_density[i]) -
                                    1e-13 * std::abs(host_density[i]) - 1e-15});
      }
      log.at_most(
          "the tables' transition table = the core host build (beyond 1e-13 rel + the absolute "
          "floor)",
          worst_table,
          0.0);
      std::vector<sc::SurfaceParameters> parameters;
      std::vector<double> nodes;
      if (!log.status_ok("download_elasticity",
                         tables.tables.download_elasticity(nodes, parameters)))
        continue;
      const ss::KhccWind wind = ss::khcc_wind(c.wind_mps);
      log.is_true("the tables' u* and z0 are khcc_wind(U10) bitwise",
                  parameters[0].friction_velocity_mps == wind.friction_mps &&
                      parameters[0].roughness_length_m == wind.roughness_m);
      std::vector<SpectrumPoint> points;
      for (int i = 0; i <= 80; ++i)
        for (const double e : {0.0, 1e-3, 0.03, 0.5})
          for (const double phi : {0.0, 1.2, ref::kPi})
            points.push_back({std::pow(10.0, -0.5 + 4.0 * i / 80.0), phi, e});
      SpectrumPoint* d_points = nullptr;
      double* d_out = nullptr;
      const int n = static_cast<int>(points.size());
      std::vector<double> device(points.size());
      if (!cuda_ok(log,
                   "allocate",
                   cudaMalloc(reinterpret_cast<void**>(&d_points), sizeof(SpectrumPoint) * n)) ||
          !cuda_ok(log,
                   "allocate",
                   cudaMalloc(reinterpret_cast<void**>(&d_out), sizeof(double) * n)) ||
          !cuda_ok(log,
                   "upload",
                   cudaMemcpy(d_points,
                              points.data(),
                              sizeof(SpectrumPoint) * n,
                              cudaMemcpyHostToDevice)))
        continue;
      table_spectrum_kernel<<<(n + 127) / 128, 128>>>(view,
                                                      wind.friction_mps,
                                                      wind.roughness_m,
                                                      d_points,
                                                      n,
                                                      d_out);
      const bool ok =
          cuda_ok(log, "kernel", cudaDeviceSynchronize()) &&
          cuda_ok(log,
                  "download",
                  cudaMemcpy(device.data(), d_out, sizeof(double) * n, cudaMemcpyDeviceToHost));
      cudaFree(d_points);
      cudaFree(d_out);
      if (!ok) continue;
      const ss::KhccTransitionTable host_table{host_cumulative.data(), host_density.data()};
      std::vector<double> host_source(ss::kKhccSourceNodeCount);
      ss::build_khcc_breaking_source_table(wind, host_table, host_source.data());
      double worst = 0.0;
      for (int i = 0; i < n; ++i) {
        const ss::KhccSpectrum host{wind, host_table, points[i].modulus, {host_source.data()}};
        const double expected = host.saturation(points[i].k, points[i].phi);
        const double excess = std::abs(device[i] - expected) - 1e-15;
        worst = std::max(worst, excess <= 0.0 ? 0.0 : excess / expected);
      }
      log.at_most(
          "B_K of the sea-clutter tables = the core host spectrum the wake's T_D uses "
          "(relative), " +
              case_name(c),
          worst,
          1e-12);
    }
    report_budget(log, start);
    return log.finish();
  }

  // ---- determinism ----

  int determinism() {
    CheckLog log("sea_clutter.wake_film.determinism");
    const auto start = std::chrono::steady_clock::now();
    Stream first, second;
    const Case c{kXBandHz, 5.0};
    Build a, b;
    if (!build(log, c, sc::ElasticityAxis::adaptive, {}, first.stream, a) ||
        !build(log, c, sc::ElasticityAxis::adaptive, {}, second.stream, b))
      return log.finish();
    std::vector<double> nodes_a, nodes_b;
    std::vector<sc::SurfaceParameters> p_a, p_b;
    if (!log.status_ok("download a", a.tables.download_elasticity(nodes_a, p_a)) ||
        !log.status_ok("download b", b.tables.download_elasticity(nodes_b, p_b)))
      return log.finish();
    log.is_true("the adaptive nodes are bitwise identical", nodes_a == nodes_b);
    log.is_true("the per-node surface parameters are bitwise identical",
                p_a.size() == p_b.size() &&
                    same_bits(p_a.data(), p_b.data(), p_a.size() * sizeof(sc::SurfaceParameters)));
    std::vector<Probe> probes;
    for (const double e : {0.0, 2e-5, 4e-3, 0.07, 1.3})
      for (const double beta : {0.0, 0.02})
        for (const double f : {0.0, 0.4}) {
          const std::vector<Probe> at =
              look_probes({static_cast<float>(e), static_cast<float>(beta), static_cast<float>(f)},
                          true);
          probes.insert(probes.end(), at.begin(), at.end());
        }
    std::vector<ProbeOut> out_a, out_b;
    if (run_probes(log, a, probes, first.stream, out_a) &&
        run_probes(log, b, probes, second.stream, out_b)) {
      log.is_true("every per-patch lookup is bitwise identical across builds",
                  same_bits(out_a.data(), out_b.data(), out_a.size() * sizeof(ProbeOut)));
    }
    report_budget(log, start);
    return log.finish();
  }

  // ---- error paths ----

  int error_paths() {
    CheckLog log("sea_clutter.wake_film.error_paths");
    Stream s;
    const Case c{kXBandHz, 7.0};
    const std::vector<std::pair<std::string, std::vector<double>>> invalid = {
        {"first node not 0", {1e-3, 1e-2}},
        {"not ascending", {0.0, 1e-2, 1e-3}},
        {"repeated node", {0.0, 1e-2, 1e-2}},
        {"negative node", {0.0, -1e-3}},
        {"NaN node", {0.0, std::nan("")}},
        {"infinite node", {0.0, std::numeric_limits<double>::infinity()}},
        {"no nodes", {}},
        {"65 nodes", [] {
           std::vector<double> v = {0.0};
           for (int i = 1; i < 65; ++i) v.push_back(1e-6 * i);
           return v;
         }()}};
    for (const auto& [name, nodes] : invalid) {
      Build probe;
      const bool ok =
          build(log, c, sc::ElasticityAxis::explicit_nodes, nodes, s.stream, probe, false);
      log.is_true("explicit nodes refused: " + name, !ok);
    }
    // The status code: invalid_argument for a representative case.
    {
      Build probe;
      std::array<double, 12> zeros{};
      double* moments = nullptr;
      cudaMalloc(reinterpret_cast<void**>(&moments), sizeof(zeros));
      cudaMemcpyAsync(moments, zeros.data(), sizeof(zeros), cudaMemcpyHostToDevice, s.stream);
      const std::vector<double> nodes = {1e-3};
      sc::Sigma0Inputs inputs;
      inputs.frequency_hz = c.frequency_hz;
      inputs.wind_speed_mps = c.wind_mps;
      inputs.join_k_rad_m = kJoinK;
      inputs.cut_k_rad_m = ref::kPi / kSpacing;
      inputs.intermediate_moments_device = moments;
      inputs.resolved_moments_device = moments + 6;
      inputs.elasticity_axis = sc::ElasticityAxis::explicit_nodes;
      inputs.elasticity_nodes_n_m = nodes.data();
      inputs.elasticity_node_count = 1;
      log.status_code("explicit nodes without 0: invalid_argument",
                      probe.tables.create(inputs, s.stream),
                      curf::StatusCode::invalid_argument);
      inputs.elasticity_nodes_n_m = nullptr;
      log.status_code("explicit_nodes with a null pointer: invalid_argument",
                      probe.tables.create(inputs, s.stream),
                      curf::StatusCode::invalid_argument);
      inputs.elasticity_axis = sc::ElasticityAxis::none;
      inputs.elasticity_nodes_n_m = nodes.data();
      log.status_code("nodes given without explicit_nodes: invalid_argument",
                      probe.tables.create(inputs, s.stream),
                      curf::StatusCode::invalid_argument);
      cudaFree(moments);
    }
    return log.finish();
  }

  // ---- published_contrasts ----

  std::vector<std::map<std::string, std::string>> read_csv(const std::string& path) {
    std::vector<std::map<std::string, std::string>> rows;
    std::ifstream file(path);
    std::string line;
    std::vector<std::string> header;
    while (std::getline(file, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::vector<std::string> fields;
      std::string field;
      bool quoted = false;
      for (const char ch : line) {
        if (ch == '"')
          quoted = !quoted;
        else if (ch == ',' && !quoted)
          fields.push_back(field), field.clear();
        else
          field += ch;
      }
      fields.push_back(field);
      if (header.empty()) {
        header = fields;
        continue;
      }
      std::map<std::string, std::string> row;
      for (std::size_t i = 0; i < header.size() && i < fields.size(); ++i)
        row[header[i]] = fields[i];
      rows.push_back(row);
    }
    return rows;
  }

  double number(const std::map<std::string, std::string>& row, const std::string& key) {
    const auto it = row.find(key);
    if (it == row.end() || it->second.empty()) return std::nan("");
    try {
      return std::stod(it->second);
    } catch (...) {
      return std::nan("");
    }
  }

  // Published X- and C-band rows with a stated wind and incidence: Gade et al. 1998 (via Ermakov
  // 2012), Ermakov 2012 and Ermakov 2018 (the study's reference CSVs). The model contrast at the
  // moduli 15, 25 and 40 mN/m (the range of slick moduli) and the three looks, HH and VV,
  // is printed beside each published value. Nothing is asserted.
  int published_contrasts(const std::string& directory) {
    CheckLog log("sea_clutter.wake_film.published_contrasts");
    const auto start = std::chrono::steady_clock::now();
    struct Row {
      std::string source;
      double hz, wind, incidence, published_db;
    };
    std::vector<Row> rows;
    for (const auto& r : read_csv(directory + "/slick_contrast_gade1998_digitized.csv")) {
      const std::string instrument = r.count("instrument") ? r.at("instrument") : "";
      const char band = instrument.empty() ? ' ' : instrument.back();
      if (band != 'X' && band != 'C') continue;
      rows.push_back({"Gade 1998 " + instrument,
                      band == 'X' ? kXBandHz : kCBandHz,
                      number(r, "U10_m_s"),
                      number(r, "incidence_deg"),
                      number(r, "contrast_dB")});
    }
    for (const auto& r : read_csv(directory + "/slick_contrast_ermakov2012.csv")) {
      const std::string band = r.count("band") ? r.at("band") : "";
      if (band != "X" && band != "C") continue;
      rows.push_back(
          {"Ermakov 2012 " + (r.count("instrument") ? r.at("instrument") : std::string()),
           band == "X" ? kXBandHz : kCBandHz,
           number(r, "U10_m_s"),
           number(r, "incidence_deg"),
           number(r, "contrast_dB")});
    }
    for (const auto& r : read_csv(directory + "/slick_contrast_ermakov2018.csv")) {
      const std::string band = r.count("band") ? r.at("band") : "";
      if (band != "X" && band != "C") continue;
      // U at U_height_m mapped to U10 on KHCC's log profile.
      const double wind = number(r, "U_m_s");
      const double height = number(r, "U_height_m");
      double u10 = wind;
      if (std::isfinite(height) && height > 0.0 && height != 10.0) {
        double friction = 0.035 * wind;
        for (int i = 0; i < 500; ++i)
          friction = ref::kVonKarman * wind / std::log(height / ref::roughness_length(friction));
        u10 = friction / ref::kVonKarman * std::log(10.0 / ref::roughness_length(friction));
      }
      rows.push_back(
          {"Ermakov 2018 " + (r.count("sensor") ? r.at("sensor") : std::string()) + " (VV)",
           band == "X" ? kXBandHz : kCBandHz,
           u10,
           number(r, "incidence_deg"),
           number(r, "K_VV_dB")});
    }
    log.note("report rows (X and C band with wind and incidence): " + std::to_string(rows.size()));
    std::map<std::pair<double, double>, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < rows.size(); ++i) {
      if (std::isfinite(rows[i].wind) && std::isfinite(rows[i].incidence) &&
          std::isfinite(rows[i].published_db) && rows[i].wind > 0.0)
        groups[{rows[i].hz, rows[i].wind}].push_back(i);
    }
    Stream s;
    const std::vector<double> nodes = {0.0, 0.015, 0.025, 0.04};
    double sum_abs = 0.0;
    int counted = 0;
    for (const auto& [key, members] : groups) {
      Build tables;
      if (!build(log,
                 {key.first, key.second},
                 sc::ElasticityAxis::explicit_nodes,
                 nodes,
                 s.stream,
                 tables))
        continue;
      for (const std::size_t index : members) {
        const Row& row = rows[index];
        double low = std::numeric_limits<double>::infinity(), high = -low;
        for (std::size_t n = 1; n < nodes.size(); ++n) {
          std::vector<Probe> probes;
          for (const double phi : kLooks)
            probes.push_back({static_cast<float>(row.incidence * ref::kPi / 180.0),
                              static_cast<float>(phi),
                              {static_cast<float>(nodes[n]), 0.0f, 0.0f}});
          std::vector<ProbeOut> out;
          if (!run_probes(log, tables, probes, s.stream, out)) continue;
          for (const ProbeOut& o : out)
            for (int pol = 0; pol < 2; ++pol) {
              const double dark = -contrast_db(total(o, pol), clean_total(o, pol));
              low = std::min(low, dark);
              high = std::max(high, dark);
            }
        }
        const double mid = 0.5 * (low + high);
        sum_abs += std::abs(mid - row.published_db);
        ++counted;
        std::ostringstream text;
        text << "report: " << row.source << ", " << band_name(row.hz) << ", U10 " << row.wind
             << " m/s, " << row.incidence << " deg: published " << row.published_db << " dB, model "
             << low << " to " << high << " dB (E 15-40 mN/m, three looks, HH and VV)";
        log.note(text.str());
      }
    }
    if (counted > 0)
      log.note("report: mean |mid-range - published| " + std::to_string(sum_abs / counted) +
               " dB over " + std::to_string(counted) + " rows (report only)");
    report_budget(log, start);
    return log.finish();
  }

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) {
    std::cerr << "usage: curf_sea_clutter_wake_film_sigma0_test <check> [reference directory]\n";
    return 2;
  }
  const std::string check = argv[1];
  if (check == "identity") return identity();
  if (check == "axis") return axis();
  if (check == "damped_statistics") return damped_statistics();
  if (check == "bragg_closed_form") return bragg_closed_form();
  if (check == "bubbles") return bubbles();
  if (check == "foam") return foam();
  if (check == "band_order") return band_order();
  if (check == "same_spectrum") return same_spectrum();
  if (check == "determinism") return determinism();
  if (check == "error_paths") return error_paths();
  if (check == "published_contrasts") return published_contrasts(argc > 2 ? argv[2] : ".");
  std::cerr << "unknown check " << check << '\n';
  return 2;
}

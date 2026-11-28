// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Shared geometry, expected per-patch powers, test seas and configurations of the GPU
 * checks of curf.sea_clutter.ocean (curf_sea_clutter_mechanism_test), and the declarations
 * of every check that mechanism_test.cu dispatches.
 */

#pragma once

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <curf/core/constants.hpp>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "mechanism_support.hpp"

namespace mechanism_checks {

  namespace ref = sea_clutter_test::reference;
  namespace mref = sea_clutter_test::mechanism_reference;
  using namespace sea_clutter_test::mechanism;

  inline constexpr double kDeg = mref::kPi / 180.0;
  inline constexpr double kSlant =
      50000.0;  // m: the nominal geometry varies by < 0.05 deg over 128 m
  inline constexpr double kTheta = 35.0 * kDeg;
  inline constexpr double kUpwind = mref::kPi, kDownwind = 0.0, kCrosswind = 0.5 * mref::kPi;
  inline constexpr double kEnvOffset = 1000.0;  // block epoch - sea epoch, s

  inline double wavelength(double f) { return curf::kSpeedOfLight / f; }
  inline double radar_k(double f) { return ref::radar_wavenumber(f); }

  inline std::vector<Row> rows_at(const std::vector<double>& times,
                                  const std::array<double, 3>& tx,
                                  double carrier,
                                  std::int64_t first_id = 1) {
    std::vector<Row> rows;
    for (std::size_t i = 0; i < times.size(); ++i)
      rows.push_back({times[i], tx, first_id + static_cast<std::int64_t>(i), carrier});
    return rows;
  }

  // Calibration factors at three incidences around theta0, linear between them.
  struct Factors {
    double theta0 = 0.0, step = 2e-3;  // covers the nominal spread of a 128 m region at 50 km
    ref::CalibrationFactors f[2][3];
    ref::CalibrationFactors at(int pol, double theta) const {
      const double x = std::clamp((theta - theta0) / step + 1.0, 0.0, 2.0);
      const int i = std::min(static_cast<int>(x), 1);
      const double t = x - i;
      ref::CalibrationFactors out;
      out.polarized = (1 - t) * f[pol][i].polarized + t * f[pol][i + 1].polarized;
      out.breaking = (1 - t) * f[pol][i].breaking + t * f[pol][i + 1].breaking;
      return out;
    }
  };
  inline Factors factors(const ref::Calibration& calibration, double theta0, double phi_h) {
    Factors out;
    out.theta0 = theta0;
    for (int p = 0; p < 2; ++p)
      for (int i = 0; i < 3; ++i)
        out.f[p][i] = calibration.factors(theta0 + (i - 1) * out.step,
                                          phi_h,
                                          p == 0 ? ref::Pol::hh : ref::Pol::vv);
    return out;
  }

  // The decided per-patch powers per Delta^2 J: [pol][toward, away, specular], the breaker power
  // when present (at the nominal look), and the calibrated total (the scale of the table budget).
  struct Expected {
    double power[2][3] = {{0, 0, 0}, {0, 0, 0}};
    double breaker[2] = {0, 0};
    double total[2] = {0, 0};
    double theta_l = 0.0;
  };
  inline Expected expect(const mref::PatchTable& table,
                         const Factors& f,
                         double theta_n,
                         double phi_h,
                         double zx,
                         double zy,
                         double q) {
    Expected e;
    const mref::Facet facet = mref::facet(theta_n, zx, zy);
    if (!facet.visible) return e;
    e.theta_l = facet.theta_l;
    const mref::PatchValues v = table.at(facet.theta_l, phi_h + facet.delta);
    // Breaker sigma0 at the nominal look; the local facet only places breakers.
    const double breaking = table.at(theta_n, phi_h).breaking;
    for (int p = 0; p < 2; ++p) {
      const ref::CalibrationFactors c = f.at(p, theta_n);
      e.power[p][0] = c.polarized * mref::rotated_bragg(v, p, 0, facet.rotation);
      e.power[p][1] = c.polarized * mref::rotated_bragg(v, p, 1, facet.rotation);
      e.power[p][2] = c.polarized * v.specular;
      e.breaker[p] = q > 0.0 ? c.breaking * breaking / q : 0.0;
      e.total[p] = e.power[p][0] + e.power[p][1] + e.power[p][2] + c.breaking * breaking;
    }
    return e;
  }

  inline std::complex<double> phasor(const Carriers& c,
                                     std::int64_t t,
                                     std::int64_t k,
                                     int pol,
                                     const std::array<double, 3>& tx,
                                     double k_r) {
    const double* p = c.p(t, k);
    const double r = std::sqrt(ref::square(p[0] - tx[0]) + ref::square(p[1] - tx[1]) +
                               ref::square(p[2] - tx[2]));
    return std::complex<double>(c.s(t, k, pol)) *
           std::exp(std::complex<double>(0.0, -2.0 * k_r * r));
  }

  inline bool is_zero(std::complex<float> a, std::complex<float> b) {
    return a.real() == 0.0F && a.imag() == 0.0F && b.real() == 0.0F && b.imag() == 0.0F;
  }

  inline const ref::ShortWaveSpectrum& short_waves(double wind) {
    static std::map<double, std::unique_ptr<ref::ShortWaveSpectrum>> cache;
    auto& slot = cache[wind];
    if (!slot) slot = std::make_unique<ref::ShortWaveSpectrum>(ref::wind_from_speed(wind));
    return *slot;
  }

  // ---- The one-wave sea (single-wave checks and breaker_slots) ----
  inline WaveParams one_wave(double choppiness) {
    WaveParams w;
    w.wavenumber = 2.0 * mref::kPi / 32.0;
    w.amplitude_m = 0.05 / w.wavenumber;  // steepness 0.05
    w.choppiness = choppiness;
    w.phase0 = 0.3;
    w.wind_mps = 10.0;
    return w;
  }

  // The calm test sea of layout, calm_sea_power, speckle_decorrelation and breaker_slots: no
  // resolved waves, the SS4 spectrum above k_cut.
  struct CalmCase {
    const ref::SeaSpectrum spectrum{mref::kSeaState4};
    WaveParams wave;
    CalmCase() { wave.wind_mps = 9.0; }
  };

  inline MechanismConfig calm_config(double frequency) {
    MechanismConfig mc;
    mc.origin_m[0] = mc.origin_m[1] = -64.0;
    mc.extent_m[0] = mc.extent_m[1] = 128.0;
    mc.spacing_m = 2.0;
    mc.frequency_hz = frequency;
    return mc;
  }

  // Active breakers of one row: the patch of each nonzero pool entry (nearest grid point within
  // `reach`); -1 for an entry that is not near a patch.
  inline std::vector<std::int64_t> breakers(const Carriers& c,
                                            std::int64_t row,
                                            std::int64_t patches,
                                            const MechanismConfig& mc,
                                            std::int64_t nx,
                                            double reach) {
    std::vector<std::int64_t> out;
    for (std::int64_t k = 3 * patches; k < c.count; ++k) {
      if (is_zero(c.s(row, k, 0), c.s(row, k, 1))) continue;
      const double* b = c.p(row, k);
      const std::int64_t ix =
          static_cast<std::int64_t>(std::floor((b[0] - mc.origin_m[0]) / mc.spacing_m));
      const std::int64_t iy =
          static_cast<std::int64_t>(std::floor((b[1] - mc.origin_m[1]) / mc.spacing_m));
      const auto g = grid_point(mc, nx, iy * nx + ix);
      out.push_back(ix >= 0 && ix < nx && iy >= 0 && iy < patches / nx &&
                            std::hypot(b[0] - g[0], b[1] - g[1]) <= reach
                        ? iy * nx + ix
                        : -1);
    }
    return out;
  }

  // ---- Modal-sea helpers (mean_power to graph_capture) ----

  inline MechanismConfig wide_config(double half) {
    MechanismConfig mc;
    mc.origin_m[0] = mc.origin_m[1] = -half;
    mc.extent_m[0] = mc.extent_m[1] = 2.0 * half;
    mc.spacing_m = 2.0;
    mc.frequency_hz = 5.405e9;
    return mc;
  }

  // Sea state 3 (U10 6.5 m/s, or the wind given), band limited at k_cut = pi/2 (spacing 2 m).
  inline std::unique_ptr<ModalSea> modal_sea(CheckLog& log,
                                             Runtime& runtime,
                                             std::uint64_t seed,
                                             double choppiness,
                                             double wind = 6.5) {
    auto sea =
        std::make_unique<ModalSea>(mref::kSeaState3, wind, mref::kPi / 2.0, seed, choppiness);
    return sea->upload(log, runtime.stream()) ? std::move(sea) : nullptr;
  }

  // ---- Checks ----

  int single_wave_kinematics();
  int single_wave_tilt();
  int single_wave_hydrodynamic();
  int calm_sea_power();
  int uniform_current_phase();
  int speckle_decorrelation();
  int breaker_slots();
  int mean_power();
  int doppler_centroid_cdop();
  int doppler_spectrum();
  int layout();
  int determinism();
  int graph_capture();
  int error_paths();
  int sea_time_step();

}  // namespace mechanism_checks

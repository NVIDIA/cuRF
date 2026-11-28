// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief T_D (fade_horizon.hpp). B_K is the shared core KHCC spectrum
 * (curf/simulation/environment/sea_surface/short_wave_spectrum.hpp) that sea clutter's sigma0
 * tables use, with the wind's breaking source of short waves and D(k; E) on the viscous term, read
 * through host builds of its transition and breaking-source tables.
 */
#include "film/fade_horizon.hpp"

#include <algorithm>
#include <cmath>
#include <curf/core/constants.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <limits>
#include <vector>

namespace curf::wake::film {
  namespace {

    // The radar bands and the 30 degree incidence of the fade rule.
    constexpr double kXBand_hz = 9.65e9;
    constexpr double kCBand_hz = 5.405e9;
    constexpr double kFadeIncidence_rad = curf::kPi / 6.0;

    constexpr int kFadeAgeNodes = 241;
    constexpr int kFadeBisections = 50;

    // The transition table of B_K's f, built once on the host.
    struct HostTransitionTable {
      std::vector<double> cumulative;
      std::vector<double> density;

      HostTransitionTable()
          : cumulative(sea_surface::kKhccTransitionPanels + 1),
            density(sea_surface::kKhccTransitionPanels + 1) {
        sea_surface::build_khcc_transition_table(cumulative.data(), density.data());
      }
    };

    sea_surface::KhccTransitionTable transition_table() {
      static const HostTransitionTable table;
      return {table.cumulative.data(), table.density.data()};
    }

    // k_B = 2 k_r sin(30 deg) of a band.
    double bragg_wavenumber_rad_m(bool x_band) {
      const double frequency_hz = x_band ? kXBand_hz : kCBand_hz;
      const double radar_k = 2.0 * curf::kPi * frequency_hz / curf::kSpeedOfLight;
      return 2.0 * radar_k * std::sin(kFadeIncidence_rad);
    }

    // One wind's spectrum inputs: u*, z0 and the breaking source J of that wind.
    struct WindSpectrum {
      sea_surface::KhccWind wind;
      std::vector<double> source;

      explicit WindSpectrum(double wind_speed_mps)
          : wind(sea_surface::khcc_wind(wind_speed_mps)),
            source(sea_surface::kKhccSourceNodeCount) {
        sea_surface::build_khcc_breaking_source_table(wind, transition_table(), source.data());
      }

      [[nodiscard]] sea_surface::KhccSpectrum spectrum(double modulus_n_m) const {
        return {wind, transition_table(), modulus_n_m, {source.data()}};
      }
    };

    double contrast_db(const WindSpectrum& inputs, double modulus_n_m, bool x_band) {
      const double bragg_k = bragg_wavenumber_rad_m(x_band);
      const double clean = inputs.spectrum(0.0).saturation(bragg_k, 0.0);
      const double damped = inputs.spectrum(modulus_n_m).saturation(bragg_k, 0.0);
      if (clean == damped) return 0.0;
      if (damped == 0.0) return std::numeric_limits<double>::infinity();
      return 10.0 * std::log10(clean / damped);
    }

    // max over X and C of |contrast| at age a.
    double worst_contrast_db(const Width& width,
                             const Contents& contents,
                             const WindSpectrum& inputs,
                             double age_s) {
      const double peak = contents.film(age_s) / (kSqrtTwoPi * width(age_s));
      const double modulus = sea_surface::film_modulus_n_m(peak);
      return std::max(std::fabs(contrast_db(inputs, modulus, true)),
                      std::fabs(contrast_db(inputs, modulus, false)));
    }
  }  // namespace

  double bragg_contrast_db(double wind_speed_mps, double modulus_n_m, bool x_band) {
    if (!(wind_speed_mps > 0.0)) return 0.0;
    return contrast_db(WindSpectrum(wind_speed_mps), modulus_n_m, x_band);
  }

  double fade_age_s(const Width& width,
                    const Contents& contents,
                    double wind_speed_mps,
                    double threshold_db) {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    if (!(threshold_db > 0.0) || !std::isfinite(wind_speed_mps)) return kInfinity;
    if (!(wind_speed_mps > 0.0)) return 0.0;
    const WindSpectrum inputs(wind_speed_mps);
    const auto worst = [&](double age_s) {
      return worst_contrast_db(width, contents, inputs, age_s);
    };
    const auto age_node = [](int index) {
      return std::pow(10.0, 6.0 * index / (kFadeAgeNodes - 1));
    };

    int last_above = -1;
    for (int index = 0; index < kFadeAgeNodes; ++index)
      if (worst(age_node(index)) >= threshold_db) last_above = index;
    if (last_above < 0) return 0.0;
    if (last_above == kFadeAgeNodes - 1) return kInfinity;

    double low = std::log(age_node(last_above));
    double high = std::log(age_node(last_above + 1));
    for (int step = 0; step < kFadeBisections; ++step) {
      const double middle = 0.5 * (low + high);
      if (worst(std::exp(middle)) >= threshold_db)
        low = middle;
      else
        high = middle;
    }
    return std::exp(high);
  }

}  // namespace curf::wake::film

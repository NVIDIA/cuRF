// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// FP64 host reference for the land-clutter physics checks, independent of the plug-in
// library: its own transcription of the tables and laws
// (docs/explanation/simulation/physics/land-clutter.md) and its own evaluation in degrees. Expected
// values never come from the plug-in.

#pragma once

#include <array>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <string>
#include <vector>

namespace land_clutter_test {

  inline constexpr double kPi = std::numbers::pi;

  // [B02] via [RSC09] slide 28, rows 1-12, columns VHF, UHF, L, S, X.
  inline constexpr std::array<std::array<double, 5>, 12> kBillingsleyRows{{
      {-20.9, -16.0, -12.6, -10.1, -10.8},  // 1 urban
      {-7.6, -10.6, -17.5, -21.4, -21.6},   // 2 mountains
      {-10.5, -16.1, -18.2, -23.6, -19.9},  // 3 forest high relief, high
      {-19.5, -16.8, -22.6, -24.6, -25.0},  // 4 forest high relief, low
      {-14.2, -15.7, -20.8, -29.3, -26.5},  // 5 forest low relief, high
      {-26.2, -29.2, -28.6, -32.1, -29.7},  // 6 forest low relief, intermediate
      {-43.6, -44.1, -41.4, -38.9, -35.4},  // 7 forest low relief, low
      {-32.4, -27.3, -26.9, -34.8, -28.8},  // 8 agricultural high relief
      {-27.5, -30.9, -28.1, -32.5, -28.4},  // 9 agricultural moderately low relief
      {-56.0, -41.1, -31.6, -30.9, -31.5},  // 10 agricultural low relief
      {-38.2, -39.4, -39.6, -37.9, -25.6},  // 11 desert/marsh/grassland, high
      {-66.8, -74.0, -68.6, -54.4, -42.0},  // 12 desert/marsh/grassland, low
  }};

  // Billingsley nominal frequencies (Hz), VHF..X.
  inline constexpr std::array<double, 5> kNominalHz{167.0e6, 435.0e6, 1230.0e6, 3240.0e6, 9200.0e6};

  struct ReferencePreset {
    const char* name;
    std::vector<std::pair<double, int>> classes;  // (anchor degrees, row number 1-12), increasing
    double gamma_10ghz_db;
  };

  // The terrain presets, in the library's enum order.
  inline const std::vector<ReferencePreset>& reference_presets() {
    static const std::vector<ReferencePreset> presets{
        {"urban", {{2.0, 1}}, -5.0},
        {"mountains", {{2.0, 2}}, -5.0},
        {"forest_high_relief", {{0.1, 4}, {1.5, 3}}, -10.0},
        {"forest_low_relief", {{0.15, 7}, {0.7, 6}, {1.5, 5}}, -10.0},
        {"agricultural_high_relief", {{2.0, 8}}, -15.0},
        {"agricultural_moderate_relief", {{2.0, 9}}, -15.0},
        {"agricultural_low_relief", {{2.0, 10}}, -15.0},
        {"desert_marsh_grassland", {{0.15, 12}, {1.5, 11}}, -20.0},
    };
    return presets;
  }

  inline double sin_deg(double degrees) { return std::sin(degrees * kPi / 180.0); }

  inline double reference_gamma_db(const ReferencePreset& preset, int band) {
    return preset.gamma_10ghz_db + 5.0 * std::log10(kNominalHz[band] / 10.0e9);
  }

  // Anchors (degrees, dB) of the blended curve before the 2 deg floor: Billingsley to 2 deg,
  // then the dB-linear blend to the constant-gamma value at 5 deg.
  inline std::vector<std::pair<double, double>> blend_anchors(const ReferencePreset& preset,
                                                              int band) {
    std::vector<std::pair<double, double>> anchors;
    for (const auto& [degrees, row] : preset.classes)
      anchors.emplace_back(degrees, kBillingsleyRows[row - 1][band]);
    if (anchors.back().first < 2.0) anchors.emplace_back(2.0, anchors.back().second);
    anchors.emplace_back(5.0, reference_gamma_db(preset, band) + 10.0 * std::log10(sin_deg(5.0)));
    return anchors;
  }

  // Billingsley sigma0 F^4 (dB) at 2 deg: the last class value.
  inline double reference_top_db(const ReferencePreset& preset, int band) {
    return kBillingsleyRows[preset.classes.back().second - 1][band];
  }

  // Breakpoints (degrees, dB) of the final curve: the blend anchors
  // when the 5 deg value is at least the 2 deg value; otherwise the curve is flat at the
  // 2 deg value until gamma sin(psi) reaches it (psi* = asin(10^((top - gamma) / 10))),
  // or to 90 deg when gamma is below it.
  inline std::vector<std::pair<double, double>> reference_anchors(const ReferencePreset& preset,
                                                                  int band) {
    auto anchors = blend_anchors(preset, band);
    const double top = reference_top_db(preset, band);
    if (anchors.back().second >= top) return anchors;
    anchors.pop_back();
    const double ratio = std::pow(10.0, 0.1 * (top - reference_gamma_db(preset, band)));
    anchors.emplace_back(ratio < 1.0 ? std::asin(ratio) * 180.0 / kPi : 90.0, top);
    return anchors;
  }

  // Piecewise linear in dB against degrees; constant below the first node.
  inline double interpolate_db(const std::vector<std::pair<double, double>>& nodes,
                               double degrees) {
    if (degrees <= nodes.front().first) return nodes.front().second;
    if (degrees >= nodes.back().first) return nodes.back().second;
    for (std::size_t k = 0; k + 1 < nodes.size(); ++k) {
      if (degrees <= nodes[k + 1].first) {
        const double t = (degrees - nodes[k].first) / (nodes[k + 1].first - nodes[k].first);
        return nodes[k].second + t * (nodes[k + 1].second - nodes[k].second);
      }
    }
    return nodes.back().second;
  }

  // sigma0 (linear) of a preset curve at a grazing angle in degrees: the blended curve, and
  // above 2 deg max(Billingsley sigma0 at 2 deg, the blended curve).
  inline double reference_preset_sigma0(const ReferencePreset& preset, int band, double degrees) {
    const double curve =
        degrees >= 5.0 ? std::pow(10.0, 0.1 * reference_gamma_db(preset, band)) * sin_deg(degrees)
                       : std::pow(10.0, 0.1 * interpolate_db(blend_anchors(preset, band), degrees));
    if (degrees <= 2.0) return curve;
    return std::fmax(curve, std::pow(10.0, 0.1 * reference_top_db(preset, band)));
  }

  // Internal-motion laws, w in mph, f in GHz.
  inline double reference_beta(double wind_mph) {
    return 1.0 / (0.1048 * (std::log10(wind_mph) + 0.4147));
  }
  inline double reference_ratio(double wind_mph, double carrier_ghz) {
    return 489.8 * std::pow(wind_mph, -1.55) * std::pow(carrier_ghz, -1.21);
  }
  inline double reference_ac_velocity(double beta, double u) {
    return u < 0.5 ? std::log(2.0 * u) / beta : -std::log(2.0 * (1.0 - u)) / beta;
  }
  inline double laplace_cdf(double beta, double v) {
    return v < 0.0 ? 0.5 * std::exp(beta * v) : 1.0 - 0.5 * std::exp(-beta * v);
  }

  inline double relative_error(double measured, double expected) {
    if (expected == 0.0) return std::fabs(measured);
    return std::fabs(measured - expected) / std::fabs(expected);
  }

  // One line per measured-vs-expected comparison; a failure returns 1 from the check.
  struct CheckLog {
    int failures = 0;
    void expect(bool condition, const std::string& what) {
      if (!condition) {
        ++failures;
        std::printf("FAIL %s\n", what.c_str());
      }
    }
    void bound(const std::string& what, double measured, double limit) {
      const bool ok = measured <= limit;
      std::printf("%s %s: %.3e (limit %.1e)\n",
                  ok ? "ok  " : "FAIL",
                  what.c_str(),
                  measured,
                  limit);
      if (!ok) ++failures;
    }
    int result() const {
      std::printf("%s\n", failures ? "FAILED" : "PASSED");
      return failures ? 1 : 0;
    }
  };

}  // namespace land_clutter_test

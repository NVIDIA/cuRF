// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Host checks of the land-clutter physics tables against the FP64 reference
// (reference.hpp). The tables and laws: docs/explanation/simulation/physics/land-clutter.md.

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <curf/core/rng.hpp>
#include <curf/simulation/land/bands.hpp>
#include <curf/simulation/land/internal_motion.hpp>
#include <curf/simulation/land/reflectivity.hpp>
#include <curf/simulation/land/terrain_presets.hpp>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <vector>

#include "reference.hpp"

namespace lc = curf::land_clutter;
using namespace land_clutter_test;

namespace {

  constexpr double kNan = std::numeric_limits<double>::quiet_NaN();
  constexpr double kInf = std::numeric_limits<double>::infinity();

  lc::TerrainPreset preset_at(int index) { return static_cast<lc::TerrainPreset>(index); }
  lc::Band band_at(int index) { return static_cast<lc::Band>(index); }

  lc::ReflectivityTable preset_table_for(int preset, int band) {
    lc::ReflectivitySpec spec;
    spec.kind = lc::ReflectivitySpec::Kind::preset;
    spec.preset = preset_at(preset);
    lc::ReflectivityTable table{};
    if (!curf::is_ok(lc::build_reflectivity_table(spec, kNominalHz[band], table)))
      std::printf("FAIL building preset %d band %d\n", preset, band);
    return table;
  }

  lc::ReflectivitySpec table_spec(std::vector<double> grazing, std::vector<double> db) {
    lc::ReflectivitySpec spec;
    spec.kind = lc::ReflectivitySpec::Kind::table;
    spec.grazing_deg = std::move(grazing);
    spec.sigma0_db = std::move(db);
    return spec;
  }

  double sigma0_deg(const lc::ReflectivityTable& table, double degrees) {
    return lc::sigma0(table, lc::radians_from_degrees(degrees));
  }

  // Unwrap the Status lookups; a refused lookup gives NaN, which fails every comparison.
  const lc::PresetTable& preset_table_of(int preset) {
    static const lc::PresetTable empty{};
    const lc::PresetTable* table = nullptr;
    return curf::is_ok(lc::preset_table(preset_at(preset), table)) ? *table : empty;
  }

  double billingsley_db(int preset, int band, int angle_class) {
    double db = kNan;
    (void)lc::preset_billingsley_db(preset_at(preset), band_at(band), angle_class, db);
    return db;
  }

  double gamma_x_db(int preset) {
    double db = kNan;
    (void)lc::preset_gamma_x_db(preset_at(preset), db);
    return db;
  }

  double gamma_band_db(int preset, int band) {
    double db = kNan;
    (void)lc::preset_gamma_db(preset_at(preset), band_at(band), db);
    return db;
  }

  const char* band_name(lc::Band band) {
    const lc::BandInfo* info = nullptr;
    return curf::is_ok(lc::band_info(band, info)) ? info->name : "?";
  }

  double band_nominal_hz(int band) {
    const lc::BandInfo* info = nullptr;
    return curf::is_ok(lc::band_info(band_at(band), info)) ? info->nominal_hz : kNan;
  }

  std::string preset_name(int preset) {
    const char* name = nullptr;
    return curf::is_ok(lc::terrain_preset_name(preset_at(preset), name)) ? name : "?";
  }

  int billingsley_table() {
    CheckLog log;
    const auto& presets = reference_presets();
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      const lc::PresetTable& table = preset_table_of(p);
      log.expect(table.class_count == static_cast<int>(presets[p].classes.size()),
                 std::string(presets[p].name) + " class count");
      for (int c = 0; c < table.class_count; ++c) {
        log.expect(table.classes[c].anchor_deg == presets[p].classes[c].first,
                   std::string(presets[p].name) + " anchor angle");
        for (int b = 0; b < lc::kBandCount; ++b)
          log.expect(
              billingsley_db(p, b, c) == kBillingsleyRows[presets[p].classes[c].second - 1][b],
              std::string(presets[p].name) + " row value");
      }
    }
    std::printf("checked %d presets against the 12 x 5 transcription\n", lc::kTerrainPresetCount);
    return log.result();
  }

  int gamma_table() {
    CheckLog log;
    const auto& presets = reference_presets();
    double worst = 0.0;
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      log.expect(gamma_x_db(p) == presets[p].gamma_10ghz_db,
                 std::string(presets[p].name) + " gamma at 10 GHz");
      for (int b = 0; b < lc::kBandCount; ++b) {
        log.expect(band_nominal_hz(b) == kNominalHz[b], "nominal frequency");
        worst =
            std::fmax(worst, std::fabs(gamma_band_db(p, b) - reference_gamma_db(presets[p], b)));
      }
    }
    log.bound("gamma band scaling, abs dB", worst, 1e-14);
    return log.result();
  }

  int preset_names() {
    CheckLog log;
    const auto& presets = reference_presets();
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      lc::TerrainPreset parsed{};
      log.expect(
          curf::is_ok(lc::parse_terrain_preset(presets[p].name, parsed)) && parsed == preset_at(p),
          std::string("parse ") + presets[p].name);
      log.expect(preset_name(p) == presets[p].name, std::string("name ") + presets[p].name);
    }
    for (const char* bad : {"rural_low_relief", "", "Urban"}) {
      lc::TerrainPreset parsed{};
      log.expect(lc::parse_terrain_preset(bad, parsed).code == curf::StatusCode::invalid_argument,
                 std::string("refuse '") + bad + "'");
    }
    return log.result();
  }

  // Every preset defaults to K with nu = 1.
  int preset_default_distribution() {
    CheckLog log;
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      lc::DistributionDefault distribution{lc::DistributionFamily::rayleigh, 0.0};
      log.expect(curf::is_ok(lc::preset_default_distribution(preset_at(p), distribution)) &&
                     distribution.family == lc::DistributionFamily::k && distribution.shape == 1.0,
                 preset_name(p) + " defaults to K, nu = 1");
      const lc::PresetTable& table = preset_table_of(p);
      log.expect(table.default_distribution.family == lc::DistributionFamily::k &&
                     table.default_distribution.shape == 1.0,
                 preset_name(p) + " table carries K, nu = 1");
    }
    lc::DistributionDefault untouched{lc::DistributionFamily::weibull, 2.0};
    log.expect(
        lc::preset_default_distribution(preset_at(lc::kTerrainPresetCount), untouched).code ==
                curf::StatusCode::invalid_argument &&
            untouched.family == lc::DistributionFamily::weibull && untouched.shape == 2.0,
        "out-of-range preset refused, output untouched");
    return log.result();
  }

  // Values outside an enum, or an angle class past the preset's classes, are refused
  // with invalid_argument and leave the output untouched.
  int lookup_bounds() {
    CheckLog log;
    const auto refused = [&](curf::Status status, const std::string& what) {
      log.expect(status.code == curf::StatusCode::invalid_argument, "refuse " + what);
    };
    for (const int bad : {-1, lc::kTerrainPresetCount, 1000}) {
      const lc::PresetTable* table = nullptr;
      refused(lc::preset_table(preset_at(bad), table), "preset_table " + std::to_string(bad));
      log.expect(table == nullptr, "preset_table output untouched");
      const char* name = nullptr;
      refused(lc::terrain_preset_name(preset_at(bad), name), "name " + std::to_string(bad));
      double db = 7.0;
      refused(lc::preset_gamma_x_db(preset_at(bad), db), "gamma_x " + std::to_string(bad));
      refused(lc::preset_gamma_db(preset_at(bad), lc::Band::x, db), "gamma " + std::to_string(bad));
      refused(lc::preset_billingsley_db(preset_at(bad), lc::Band::x, 0, db),
              "billingsley preset " + std::to_string(bad));
      log.expect(db == 7.0, "dB output untouched");
      lc::ReflectivitySpec spec;
      spec.kind = lc::ReflectivitySpec::Kind::preset;
      spec.preset = preset_at(bad);
      lc::ReflectivityTable out{};
      refused(lc::build_reflectivity_table(spec, 9.2e9, out),
              "build preset " + std::to_string(bad));
    }
    for (const int bad : {-1, lc::kBandCount, 1000}) {
      const lc::BandInfo* info = nullptr;
      refused(lc::band_info(band_at(bad), info), "band_info " + std::to_string(bad));
      log.expect(info == nullptr, "band_info output untouched");
      double db = 0.0;
      refused(lc::preset_gamma_db(lc::TerrainPreset::urban, band_at(bad), db),
              "gamma band " + std::to_string(bad));
      refused(lc::preset_billingsley_db(lc::TerrainPreset::urban, band_at(bad), 0, db),
              "billingsley band " + std::to_string(bad));
    }
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      double db = 0.0;
      const int classes = preset_table_of(p).class_count;
      refused(lc::preset_billingsley_db(preset_at(p), lc::Band::l, classes, db),
              preset_name(p) + " class " + std::to_string(classes));
      refused(lc::preset_billingsley_db(preset_at(p), lc::Band::l, -1, db),
              preset_name(p) + " class -1");
    }
    return log.result();
  }

  int band_selection() {
    CheckLog log;
    const std::vector<std::pair<double, lc::Band>> cases{
        {30.0e6, lc::Band::vhf},
        {299.999999e6, lc::Band::vhf},
        {300.0e6, lc::Band::uhf},
        {999.0e6, lc::Band::uhf},
        {1.0e9, lc::Band::l},
        {2.0e9, lc::Band::s},
        {4.0e9, lc::Band::s},
        {5.6568e9, lc::Band::s},
        {5.6569e9, lc::Band::x},
        {8.0e9, lc::Band::x},
        {12.0e9, lc::Band::x},
    };
    for (const auto& [carrier, expected] : cases) {
      lc::Band band{};
      const bool ok = curf::is_ok(lc::select_band(carrier, band)) && band == expected;
      std::printf("%s %.9g Hz -> %s\n", ok ? "ok  " : "FAIL", carrier, band_name(band));
      log.expect(ok, "band selection");
    }
    return log.result();
  }

  int band_refusals() {
    CheckLog log;
    lc::ReflectivitySpec preset;
    preset.kind = lc::ReflectivitySpec::Kind::preset;
    preset.preset = lc::TerrainPreset::forest_low_relief;
    lc::ReflectivitySpec gamma;
    gamma.kind = lc::ReflectivitySpec::Kind::gamma;
    gamma.gamma_db = -12.0;
    const lc::ReflectivitySpec table = table_spec({1.0, 10.0}, {-30.0, -20.0});
    for (const double carrier : {29.999e6, 12.000001e9, 0.0, -1.0, kNan, kInf}) {
      lc::Band band{};
      log.expect(lc::select_band(carrier, band).code == curf::StatusCode::not_supported,
                 "select_band refuses " + std::to_string(carrier));
      lc::ReflectivityTable out{};
      log.expect(lc::build_reflectivity_table(preset, carrier, out).code ==
                     curf::StatusCode::not_supported,
                 "preset refused at " + std::to_string(carrier));
      log.expect(curf::is_ok(lc::build_reflectivity_table(gamma, carrier, out)),
                 "gamma accepted at " + std::to_string(carrier));
      log.expect(curf::is_ok(lc::build_reflectivity_table(table, carrier, out)),
                 "table accepted at " + std::to_string(carrier));
    }
    return log.result();
  }

  int preset_curves() {
    CheckLog log;
    const auto& presets = reference_presets();
    double worst = 0.0;
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      for (int b = 0; b < lc::kBandCount; ++b) {
        const lc::ReflectivityTable table = preset_table_for(p, b);
        std::vector<double> sweep;
        for (int i = 0; i <= 2000; ++i) sweep.push_back(90.0 * i / 2000.0);
        for (const auto& anchor : reference_anchors(presets[p], b)) sweep.push_back(anchor.first);
        for (const double degrees : sweep)
          worst = std::fmax(worst,
                            relative_error(sigma0_deg(table, degrees),
                                           reference_preset_sigma0(presets[p], b, degrees)));
      }
    }
    log.bound("host sigma0 vs reference, every preset x band, relative", worst, 1e-12);
    return log.result();
  }

  int transition_continuity() {
    CheckLog log;
    const auto& presets = reference_presets();
    // Left and right limits at each breakpoint, one ulp of grazing either side, against
    // the reference anchor value. One ulp (about 3e-18 rad) times the steepest slope
    // (about 1.8e3 dB/rad) is below 1e-15 relative, so the bound is a value bound that
    // any real step of 1e-12 or more would fail, whatever the slope.
    double limits = 0.0;
    double top = 0.0;
    double gamma_start = 0.0;
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      for (int b = 0; b < lc::kBandCount; ++b) {
        const lc::ReflectivityTable table = preset_table_for(p, b);
        const auto anchors = reference_anchors(presets[p], b);
        log.expect(table.anchor_count == static_cast<int>(anchors.size()),
                   preset_name(p) + " anchor count");
        for (int k = 0; k < table.anchor_count && k < static_cast<int>(anchors.size()); ++k) {
          const double psi = table.grazing_rad[k];
          const double expected = std::pow(10.0, 0.1 * anchors[k].second);
          for (const double side : {std::nextafter(psi, 0.0), psi, std::nextafter(psi, 1.0)})
            limits = std::fmax(limits, relative_error(lc::sigma0(table, side), expected));
        }
        const double billingsley_top = kBillingsleyRows[presets[p].classes.back().second - 1][b];
        top = std::fmax(
            top,
            relative_error(sigma0_deg(table, 2.0), std::pow(10.0, 0.1 * billingsley_top)));
        // At 5 deg, max(Billingsley at 2 deg, gamma sin 5 deg).
        gamma_start = std::fmax(
            gamma_start,
            relative_error(
                sigma0_deg(table, 5.0),
                std::fmax(std::pow(10.0, 0.1 * reference_gamma_db(presets[p], b)) * sin_deg(5.0),
                          std::pow(10.0, 0.1 * billingsley_top))));
      }
    }
    log.bound("left/right limits at every breakpoint vs anchor value, relative", limits, 1e-12);
    log.bound("sigma0(2 deg) vs last Billingsley value, relative", top, 1e-12);
    log.bound("sigma0(5 deg) vs max(sigma0(2 deg), gamma sin 5 deg), relative", gamma_start, 1e-12);
    return log.result();
  }

  // Every preset curve is non-decreasing over [0, 90] deg, on a
  // 90,001-point sweep plus every breakpoint and one ulp either side of it.
  int monotone_curves() {
    CheckLog log;
    const auto& presets = reference_presets();
    double worst_drop = 0.0;
    int floored = 0;
    for (int p = 0; p < lc::kTerrainPresetCount; ++p) {
      for (int b = 0; b < lc::kBandCount; ++b) {
        const lc::ReflectivityTable table = preset_table_for(p, b);
        std::vector<double> sweep;
        for (int i = 0; i <= 90000; ++i)
          sweep.push_back(lc::radians_from_degrees(90.0 * i / 90000.0));
        for (int k = 0; k < table.anchor_count; ++k)
          for (const double psi : {std::nextafter(table.grazing_rad[k], 0.0),
                                   table.grazing_rad[k],
                                   std::nextafter(table.grazing_rad[k], 2.0)})
            sweep.push_back(std::fmin(psi, lc::kHalfPi));
        std::sort(sweep.begin(), sweep.end());
        double previous = 0.0;
        for (const double psi : sweep) {
          const double value = lc::sigma0(table, psi);
          if (value < previous) worst_drop = std::fmax(worst_drop, (previous - value) / previous);
          previous = std::fmax(previous, value);
        }
        floored += reference_anchors(presets[p], b).back().first != 5.0;
      }
    }
    std::printf("%d of 40 preset x band curves hold the 2 deg value above 2 deg\n", floored);
    log.bound("largest relative drop of sigma0 with increasing grazing", worst_drop, 1e-14);
    return log.result();
  }

  int worked_example() {
    CheckLog log;
    const int preset = static_cast<int>(lc::TerrainPreset::agricultural_low_relief);
    const int band = static_cast<int>(lc::Band::x);
    const lc::ReflectivityTable table = preset_table_for(preset, band);
    const double gamma_db = -15.0 + 5.0 * std::log10(0.92);
    const double g5_db = gamma_db + 10.0 * std::log10(sin_deg(5.0));
    log.bound("gamma(X) vs -15.181061 dB, abs", std::fabs(gamma_db + 15.181061), 1e-6);
    log.bound("G(5 deg) vs -25.778101 dB, abs", std::fabs(g5_db + 25.778101), 1e-6);
    const std::vector<std::pair<double, double>> expected{
        {1.0, std::pow(10.0, -3.15)},
        {2.0, std::pow(10.0, -3.15)},
        {3.5, std::pow(10.0, 0.1 * (0.5 * (-31.5 + g5_db)))},
        {5.0, std::pow(10.0, 0.1 * gamma_db) * sin_deg(5.0)},
        {30.0, std::pow(10.0, 0.1 * gamma_db) * 0.5},
    };
    double worst = 0.0;
    for (const auto& [degrees, value] : expected)
      worst = std::fmax(worst, relative_error(sigma0_deg(table, degrees), value));
    log.bound("agricultural_low_relief X at 1, 2, 3.5, 5, 30 deg, relative", worst, 1e-12);
    return log.result();
  }

  int constant_gamma() {
    CheckLog log;
    lc::ReflectivitySpec spec;
    spec.kind = lc::ReflectivitySpec::Kind::gamma;
    spec.gamma_db = -12.0;
    lc::ReflectivityTable table{};
    log.expect(curf::is_ok(lc::build_reflectivity_table(spec, 9.2e9, table)), "build gamma");
    double worst = 0.0;
    for (const double degrees : {0.1, 1.0, 10.0, 45.0, 90.0})
      worst = std::fmax(
          worst,
          relative_error(sigma0_deg(table, degrees), std::pow(10.0, -1.2) * sin_deg(degrees)));
    log.bound("gamma sin(psi), relative", worst, 1e-14);
    log.expect(lc::sigma0(table, 0.0) == 0.0, "sigma0(0) == 0");
    spec.gamma_db = kNan;
    log.expect(
        lc::build_reflectivity_table(spec, 9.2e9, table).code == curf::StatusCode::invalid_argument,
        "NaN gamma refused");
    return log.result();
  }

  int user_table() {
    CheckLog log;
    lc::ReflectivityTable table{};
    log.expect(curf::is_ok(
                   lc::build_reflectivity_table(table_spec({1.0, 5.0, 20.0}, {-30.0, -20.0, -15.0}),
                                                1.0e9,
                                                table)),
               "build user table");
    const std::vector<std::pair<double, double>> expected_db{{1.0, -30.0},
                                                             {5.0, -20.0},
                                                             {20.0, -15.0},
                                                             {3.0, -25.0},
                                                             {12.5, -17.5},
                                                             {0.5, -30.0},
                                                             {40.0, -15.0}};
    double worst = 0.0;
    for (const auto& [degrees, db] : expected_db)
      worst =
          std::fmax(worst, relative_error(sigma0_deg(table, degrees), std::pow(10.0, 0.1 * db)));
    log.bound("nodes, dB midpoints and held ends, relative", worst, 1e-14);

    std::vector<double> many_grazing(65);
    std::vector<double> many_db(65, -20.0);
    for (int i = 0; i < 65; ++i) many_grazing[i] = 1.0 * i;
    const std::vector<std::pair<std::string, lc::ReflectivitySpec>> refused{
        {"one point", table_spec({1.0}, {-20.0})},
        {"65 points", table_spec(many_grazing, many_db)},
        {"unequal lengths", table_spec({1.0, 2.0}, {-20.0})},
        {"duplicate grazing", table_spec({1.0, 1.0}, {-20.0, -19.0})},
        {"decreasing grazing", table_spec({2.0, 1.0}, {-20.0, -19.0})},
        {"grazing < 0", table_spec({-0.5, 1.0}, {-20.0, -19.0})},
        {"grazing > 90", table_spec({1.0, 90.5}, {-20.0, -19.0})},
        {"NaN grazing", table_spec({kNan, 1.0}, {-20.0, -19.0})},
        {"NaN sigma0", table_spec({0.5, 1.0}, {-20.0, kNan})},
    };
    for (const auto& [what, spec] : refused) {
      lc::ReflectivityTable out{};
      log.expect(
          lc::build_reflectivity_table(spec, 1.0e9, out).code == curf::StatusCode::invalid_argument,
          "refuse " + what);
    }
    many_grazing.pop_back();
    many_db.pop_back();
    lc::ReflectivityTable full{};
    log.expect(
        curf::is_ok(lc::build_reflectivity_table(table_spec(many_grazing, many_db), 1.0e9, full)),
        "64 points accepted");
    return log.result();
  }

  int grazing_span() {
    CheckLog log;
    lc::ReflectivityTable table{};
    log.expect(
        curf::is_ok(
            lc::build_reflectivity_table(table_spec({1.0, 20.0}, {-30.0, -15.0}), 1.0e9, table)),
        "build");
    const auto span = [&](const lc::ReflectivityTable& t, double low, double high) {
      return lc::check_grazing_span(t,
                                    lc::radians_from_degrees(low),
                                    lc::radians_from_degrees(high));
    };
    log.expect(curf::is_ok(span(table, 1.0, 20.0)), "[1, 20] accepted");
    log.expect(span(table, 0.99, 5.0).code == curf::StatusCode::invalid_argument,
               "[0.99, 5] refused");
    log.expect(span(table, 2.0, 20.01).code == curf::StatusCode::invalid_argument,
               "[2, 20.01] refused");
    lc::ReflectivitySpec gamma;
    gamma.kind = lc::ReflectivitySpec::Kind::gamma;
    gamma.gamma_db = -10.0;
    lc::ReflectivityTable gamma_table{};
    log.expect(curf::is_ok(lc::build_reflectivity_table(gamma, 1.0e9, gamma_table)), "build gamma");
    log.expect(curf::is_ok(span(gamma_table, 0.0, 90.0)), "gamma accepts [0, 90]");
    for (int p = 0; p < lc::kTerrainPresetCount; ++p)
      log.expect(curf::is_ok(span(preset_table_for(p, 2), 0.0, 90.0)), "preset accepts [0, 90]");
    return log.result();
  }

  int internal_motion_formulas() {
    CheckLog log;
    double worst = 0.0;
    for (const double w : {1.0, 7.0, 10.0, 15.0, 30.0, 60.0})
      worst = std::fmax(worst, relative_error(lc::billingsley_beta(w), reference_beta(w)));
    for (const auto& [w, f] : std::vector<std::pair<double, double>>{{10.0, 0.167},
                                                                     {10.0, 1.23},
                                                                     {10.0, 9.2},
                                                                     {10.0, 0.17}})
      worst =
          std::fmax(worst,
                    relative_error(lc::billingsley_dc_to_ac_ratio(w, f), reference_ratio(w, f)));
    log.bound("beta and r vs reference at the spot points, relative", worst, 1e-14);
    // Published spot values, to their printed digits.
    log.bound("beta(10 mph) vs 6.744882", std::fabs(reference_beta(10.0) - 6.744882), 5e-7);
    log.bound("r(10 mph, 1.23 GHz) vs 10.745672",
              std::fabs(reference_ratio(10.0, 1.23) - 10.745672),
              5e-7);
    log.bound("mph per m/s vs 2.2369362920544",
              std::fabs(1.0 / lc::kMetersPerSecondPerMph - 2.2369362920544),
              1e-12);

    lc::InternalMotion motion{};
    log.expect(curf::is_ok(lc::billingsley_internal_motion(10.0 * 0.44704, 1.23e9, motion)),
               "build");
    const double r = reference_ratio(10.0, 1.23);
    double motion_error = std::fmax(relative_error(motion.dc_to_ac_ratio, r),
                                    relative_error(motion.beta_s_per_m, reference_beta(10.0)));
    motion_error =
        std::fmax(motion_error, relative_error(motion.dc_amplitude, std::sqrt(r / (1.0 + r))));
    motion_error =
        std::fmax(motion_error, relative_error(motion.ac_amplitude, std::sqrt(1.0 / (1.0 + r))));
    log.bound("InternalMotion at 4.4704 m/s, 1.23 GHz, relative", motion_error, 1e-14);
    log.bound("dc^2 + ac^2 - 1, abs",
              std::fabs(motion.dc_amplitude * motion.dc_amplitude +
                        motion.ac_amplitude * motion.ac_amplitude - 1.0),
              1e-15);
    log.expect(motion.enabled == 1, "enabled");
    return log.result();
  }

  int internal_motion_published() {
    CheckLog log;
    struct WindClass {
      const char* name;
      double low_mph, high_mph, typical;
    };
    // [S12] Table 2 (from [B02]): typical beta, (m/s)^-1.
    const WindClass classes[] = {{"light air", 1.0, 7.0, 12.0},
                                 {"breezy", 7.0, 15.0, 8.0},
                                 {"windy", 15.0, 30.0, 5.7},
                                 {"gale", 30.0, 60.0, 4.3}};
    for (const WindClass& c : classes) {
      const double low = lc::billingsley_beta(c.high_mph);
      const double high = lc::billingsley_beta(c.low_mph);
      const double margin =
          std::fmax(0.0, std::fmax((low - c.typical) / c.typical, (c.typical - high) / c.typical));
      std::printf("%-9s eq.(27) spans [%.4f, %.4f], typical %.1f\n", c.name, low, high, c.typical);
      log.bound(std::string(c.name) + " margin outside the formula's range", margin, 0.06);
    }
    log.bound("r(10 mph, 0.17 GHz) vs 118, relative",
              relative_error(lc::billingsley_dc_to_ac_ratio(10.0, 0.17), 118.0),
              0.005);
    return log.result();
  }

  int internal_motion_refusals() {
    CheckLog log;
    for (const double carrier : {1.0e9, 50.0e9, kNan}) {
      lc::InternalMotion motion{};
      log.expect(curf::is_ok(lc::billingsley_internal_motion(0.0, carrier, motion)) &&
                     motion.enabled == 0 && motion.dc_amplitude == 1.0 &&
                     motion.ac_amplitude == 0.0,
                 "wind 0 turns motion off at " + std::to_string(carrier));
    }
    for (const double wind : {0.44, 26.83, -1.0, kNan, kInf}) {
      lc::InternalMotion motion{};
      log.expect(lc::billingsley_internal_motion(wind, 1.0e9, motion).code ==
                     curf::StatusCode::invalid_argument,
                 "wind refused: " + std::to_string(wind));
    }
    for (const double carrier : {29.0e6, 13.0e9}) {
      lc::InternalMotion motion{};
      log.expect(lc::billingsley_internal_motion(5.0, carrier, motion).code ==
                     curf::StatusCode::not_supported,
                 "carrier refused: " + std::to_string(carrier));
    }
    for (const double wind : {0.44704, 26.8224}) {
      lc::InternalMotion motion{};
      log.expect(curf::is_ok(lc::billingsley_internal_motion(wind, 1.0e9, motion)),
                 "span end accepted: " + std::to_string(wind));
    }
    return log.result();
  }

  int ac_velocity_host() {
    CheckLog log;
    double cdf = 0.0;
    double symmetry = 0.0;
    for (const double beta : {4.35, 6.74, 23.0}) {
      for (int k = 1; k <= 999; ++k) {
        const double u = k / 1000.0;
        const double v = lc::billingsley_ac_velocity(beta, u);
        cdf = std::fmax(cdf, std::fabs(laplace_cdf(beta, v) - u));
        symmetry = std::fmax(symmetry, std::fabs(lc::billingsley_ac_velocity(beta, 1.0 - u) + v));
      }
      log.expect(lc::billingsley_ac_velocity(beta, 0.5) == 0.0, "v(1/2) == 0");
    }
    log.bound("Laplace CDF(v(u)) - u, abs", cdf, 1e-12);
    log.bound("v(1 - u) + v(u), abs", symmetry, 1e-12);
    return log.result();
  }

  // The guard and the open-uniform range of billingsley_ac_velocity (internal_motion.hpp).
  int ac_velocity_guards() {
    CheckLog log;
    for (const double beta : {0.0, -1.0, kNan})
      for (const double u : {0.25, 0.5, 0.75})
        log.expect(lc::billingsley_ac_velocity(beta, u) == 0.0,
                   "beta " + std::to_string(beta) + " gives 0");
    lc::InternalMotion off{};
    log.expect(curf::is_ok(lc::billingsley_internal_motion(0.0, 1.0e9, off)), "wind off");
    log.expect(lc::billingsley_ac_velocity(off.beta_s_per_m, 0.3) == 0.0,
               "disabled motion gives 0");
    // Extremes of curf::rng::open_uniform_from_word: 2^-24 and 1 - 2^-24.
    const double lowest = curf::rng::open_uniform_from_word(0u);
    const double highest = curf::rng::open_uniform_from_word(0xffffffffu);
    log.expect(lowest == 0x1p-24 && highest == 1.0 - 0x1p-24, "open-uniform extremes");
    for (const double beta : {4.35, 23.0}) {
      const double bound = 23.0 * std::log(2.0) / beta;
      log.bound("v(2^-24) + ln(2^23)/beta, abs",
                std::fabs(lc::billingsley_ac_velocity(beta, lowest) + bound),
                1e-12);
      log.bound("v(1 - 2^-24) - ln(2^23)/beta, abs",
                std::fabs(lc::billingsley_ac_velocity(beta, highest) - bound),
                1e-12);
    }
    return log.result();
  }

  // A NaN grazing angle gives NaN; a negative one clamps to grazing 0.
  int nan_grazing() {
    CheckLog log;
    lc::ReflectivitySpec gamma;
    gamma.kind = lc::ReflectivitySpec::Kind::gamma;
    gamma.gamma_db = -12.0;
    lc::ReflectivityTable gamma_table{};
    log.expect(curf::is_ok(lc::build_reflectivity_table(gamma, 1.0e9, gamma_table)), "gamma");
    lc::ReflectivityTable user{};
    log.expect(curf::is_ok(
                   lc::build_reflectivity_table(table_spec({1.0, 5.0, 20.0}, {-30.0, -20.0, -15.0}),
                                                1.0e9,
                                                user)),
               "user table");
    std::vector<std::pair<std::string, lc::ReflectivityTable>> tables{{"gamma", gamma_table},
                                                                      {"user", user}};
    for (int p = 0; p < lc::kTerrainPresetCount; ++p)
      tables.emplace_back(preset_name(p), preset_table_for(p, 2));
    for (const auto& [name, table] : tables) {
      log.expect(std::isnan(lc::sigma0(table, kNan)), name + ": NaN grazing gives NaN");
      log.expect(lc::sigma0(table, -0.1) == lc::sigma0(table, 0.0),
                 name + ": -0.1 rad clamps to 0");
      log.expect(lc::sigma0(table, -kInf) == lc::sigma0(table, 0.0), name + ": -inf clamps to 0");
    }
    return log.result();
  }

}  // namespace

int main(int argc, char** argv) {
  const std::string check = argc > 1 ? argv[1] : "";
  const std::map<std::string, std::function<int()>> checks{
      {"billingsley_table", billingsley_table},
      {"gamma_table", gamma_table},
      {"preset_names", preset_names},
      {"band_selection", band_selection},
      {"band_refusals", band_refusals},
      {"preset_curves", preset_curves},
      {"transition_continuity", transition_continuity},
      {"monotone_curves", monotone_curves},
      {"worked_example", worked_example},
      {"constant_gamma", constant_gamma},
      {"user_table", user_table},
      {"grazing_span", grazing_span},
      {"internal_motion_formulas", internal_motion_formulas},
      {"internal_motion_published", internal_motion_published},
      {"internal_motion_refusals", internal_motion_refusals},
      {"ac_velocity_host", ac_velocity_host},
      {"ac_velocity_guards", ac_velocity_guards},
      {"nan_grazing", nan_grazing},
      {"lookup_bounds", lookup_bounds},
      {"preset_default_distribution", preset_default_distribution},
  };
  const auto found = checks.find(check);
  if (found == checks.end()) {
    std::fprintf(stderr, "usage: curf_land_clutter_physics_test <check>\n");
    return 2;
  }
  return found->second();
}

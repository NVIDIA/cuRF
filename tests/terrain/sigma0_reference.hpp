// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The FP64 host reference of the terrain sigma0 physics
// (docs/explanation/simulation/physics/terrain.md). Written from the published models and the
// frozen parameter values, not from the study scripts or the plug-in. Nothing here calls the
// plug-in.
//
// - Soil permittivity: Dobson et al. 1985 (D85) semi-empirical mixing model, loam (sand 0.40, clay
//   0.20, bulk density 1.4 g/cm^3, specific density 2.66 g/cm^3), 20 C, free water by the Stogryn
//   Debye forms.
// - Bare soil: Oh, Sarabandi, Ulaby 1992 (O92) with Fresnel reflectivities of the D85 soil.
// - Grass, crop, shrub: the water-cloud model (Attema and Ulaby 1978) over the O92 soil.
// - Water: the azimuthal mean of XMOD2 (X) and CMOD5.N (C) VV, HH through the TS-X or Mouche ratio
//   (tests/sea_clutter/published_references.hpp), extended up to 10 deg beyond each edge of
//   the validity box.
// - Road: O92 at the fitted smooth state.
// - Canopy terms per template, band and polarization; the closed-canopy slab.
// - The coherent reflectivity of the ground leg of the trunk-ground bounce.
// - The frozen calibration correction Delta from references/x_band_calibration_delta.csv.
// - The frozen table grid and an FP64 emulation of the frozen interpolation, with the error
//   bounds the GPU checks use.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <complex>
#include <cstdint>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "host_numerics.hpp"
#include "sea_clutter/published_references.hpp"

#ifndef CURF_TERRAIN_REFERENCES_DIR
#error "CURF_TERRAIN_REFERENCES_DIR must name tests/terrain/references"
#endif

namespace terrain_test::sigma0 {

  using terrain_test::Complex;
  using terrain_test::kNaN;
  using terrain_test::kPi;

  // ---- Enumerations ----

  enum class Band : int { x = 0, c = 1 };
  enum class Pol : int { hh = 0, vv = 1 };
  inline constexpr int kBands = 2;
  inline constexpr int kPols = 2;
  inline constexpr std::array<Band, 2> kAllBands{Band::x, Band::c};
  inline constexpr std::array<Pol, 2> kAllPols{Pol::hh, Pol::vv};

  enum class LandClass : int {
    bare_soil = 0,
    grass = 1,
    crop = 2,
    shrub = 3,
    broadleaf_forest = 4,
    conifer_forest = 5,
    water = 6,
    road = 7,
  };
  inline constexpr int kClasses = 8;

  enum class Template : int { broadleaf = 0, conifer = 1, shrub = 2, hedgerow = 3 };
  inline constexpr int kTemplates = 4;

  inline const char* band_name(Band band) { return band == Band::x ? "X" : "C"; }
  inline const char* pol_name(Pol pol) { return pol == Pol::hh ? "HH" : "VV"; }
  inline const char* class_name(LandClass land_class) {
    static constexpr const char* kNames[kClasses] = {"bare soil",
                                                     "grass",
                                                     "crop",
                                                     "shrub",
                                                     "broadleaf forest",
                                                     "conifer forest",
                                                     "water",
                                                     "road"};
    return kNames[static_cast<int>(land_class)];
  }
  inline const char* template_name(Template t) {
    static constexpr const char* kNames[kTemplates] = {"broadleaf", "conifer", "shrub", "hedgerow"};
    return kNames[static_cast<int>(t)];
  }

  // ---- Constants ----

  inline constexpr double kSpeedOfLight = 299792458.0;
  inline constexpr double kVacuumPermittivity = 8.8541878128e-12;  // F/m, CODATA 2018
  inline const double kDbPerNeper = 10.0 / std::log(10.0);         // power: 4.3429 dB per Np

  inline double deg_to_rad(double degrees) { return degrees * kPi / 180.0; }
  inline double rad_to_deg(double radians) { return radians * 180.0 / kPi; }
  inline double to_db(double linear) { return 10.0 * std::log10(linear); }
  inline double from_db(double db) { return std::pow(10.0, db / 10.0); }

  // X 9.65 GHz, C 5.405 GHz: the band reference frequencies of the calibration.
  inline double frequency_hz(Band band) { return band == Band::x ? 9.65e9 : 5.405e9; }
  inline double wavenumber(Band band) { return 2.0 * kPi * frequency_hz(band) / kSpeedOfLight; }

  // ---- Soil states (the soil prior) ----

  inline constexpr double kMoistureLow = 0.09;  // m^3/m^3
  inline constexpr double kMoistureHigh = 0.31;
  inline constexpr double kRmsLow_m = 0.0025;
  inline constexpr double kRmsHigh_m = 0.029;
  // Nominal soil under vegetation and in the closed canopy: the prior center.
  inline constexpr double kNominalRms_m = 0.01575;
  inline constexpr double kNominalMoisture = 0.20;
  // Road: the O92 state fitted to R1 roads, at full precision
  // (s_cm 0.15108466342717866, mv 0.16240506329113924).
  inline constexpr double kRoadRms_m = 0.0015108466342717866;
  inline constexpr double kRoadMoisture = 0.16240506329113924;

  // ---- D85 soil permittivity ----
  // eps'^a = 1 + (rho_b/rho_s)(eps_s^a - 1) + mv^b1 eps'_fw^a - mv, eps'' = mv^(b2/a) eps''_fw,
  // a = 0.65, eps_s = (1.01 + 0.44 rho_s)^2 - 0.062, b1 = 1.2748 - 0.519 S - 0.152 C,
  // b2 = 1.33797 - 0.603 S - 0.166 C, sigma_eff = -1.645 + 1.939 rho_b - 2.25622 S + 1.594 C;
  // free water eps'_fw = eps_inf + (eps_w0 - eps_inf)/(1 + (2 pi f tau)^2),
  // eps''_fw = 2 pi f tau (eps_w0 - eps_inf)/(1 + (2 pi f tau)^2) + sigma_eff (rho_s - rho_b) /
  // (2 pi eps0 f rho_s mv); eps_inf = 4.9; Stogryn eps_w0(T), 2 pi tau(T)
  // (D85 restated in ISPRS XLIII-B3-2022 p. 250 and UL14 eq. 4.68).

  struct SoilTexture {
    double sand = 0.40;
    double clay = 0.20;
    double bulk_density = 1.4;       // g/cm^3
    double specific_density = 2.66;  // g/cm^3
    double temperature_c = 20.0;
  };

  inline constexpr double kDobsonAlpha = 0.65;
  inline constexpr double kWaterHighFrequencyPermittivity = 4.9;

  inline double stogryn_static_water(double temperature_c) {
    const double t = temperature_c;
    return 88.045 - 0.4147 * t + 6.295e-4 * t * t + 1.075e-5 * t * t * t;
  }

  // 2 pi tau_w in s.
  inline double stogryn_two_pi_relaxation_s(double temperature_c) {
    const double t = temperature_c;
    return 1.1109e-10 - 3.824e-12 * t + 6.938e-14 * t * t - 5.096e-16 * t * t * t;
  }

  inline double solid_soil_permittivity(const SoilTexture& soil = {}) {
    return std::pow(1.01 + 0.44 * soil.specific_density, 2) - 0.062;
  }

  // The mv -> 0 limit of eps' (dry soil): [1 + (rho_b/rho_s)(eps_s^a - 1)]^(1/a).
  inline double dry_soil_permittivity(const SoilTexture& soil = {}) {
    const double ratio = soil.bulk_density / soil.specific_density;
    return std::pow(1.0 + ratio * (std::pow(solid_soil_permittivity(soil), kDobsonAlpha) - 1.0),
                    1.0 / kDobsonAlpha);
  }

  // eps' + j eps'' (positive imaginary part).
  inline Complex dobson_permittivity(double moisture,
                                     double frequency,
                                     const SoilTexture& soil = {}) {
    const double a = kDobsonAlpha;
    const double beta_real = 1.2748 - 0.519 * soil.sand - 0.152 * soil.clay;
    const double beta_imag = 1.33797 - 0.603 * soil.sand - 0.166 * soil.clay;
    const double conductivity =
        -1.645 + 1.939 * soil.bulk_density - 2.25622 * soil.sand + 1.594 * soil.clay;  // S/m
    const double eps_static = stogryn_static_water(soil.temperature_c);
    const double eps_inf = kWaterHighFrequencyPermittivity;
    const double x = frequency * stogryn_two_pi_relaxation_s(soil.temperature_c);  // 2 pi f tau
    const double water_real = eps_inf + (eps_static - eps_inf) / (1.0 + x * x);
    const double water_imag = x * (eps_static - eps_inf) / (1.0 + x * x) +
                              conductivity / (2.0 * kPi * kVacuumPermittivity * frequency) *
                                  (soil.specific_density - soil.bulk_density) /
                                  (soil.specific_density * moisture);
    const double ratio = soil.bulk_density / soil.specific_density;
    const double real_a = 1.0 + ratio * (std::pow(solid_soil_permittivity(soil), a) - 1.0) +
                          std::pow(moisture, beta_real) * std::pow(water_real, a) - moisture;
    const double real = std::pow(real_a, 1.0 / a);
    const double imag = std::pow(moisture, beta_imag / a) * water_imag;
    return {real, imag};
  }

  inline Complex soil_permittivity(Band band, double moisture) {
    return dobson_permittivity(moisture, frequency_hz(band));
  }

  // ---- Fresnel reflection of a half space (mu_r = 1) ----

  struct Reflection {
    Complex v;
    Complex h;
  };

  inline Reflection fresnel(Complex eps, double theta) {
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const Complex root = std::sqrt(eps - s * s);
    return {(eps * c - root) / (eps * c + root), (c - root) / (c + root)};
  }

  inline double reflectivity(Complex eps, double theta, Pol pol) {
    const Reflection r = fresnel(eps, theta);
    return std::norm(pol == Pol::hh ? r.h : r.v);
  }

  // Gamma0 = |(1 - sqrt eps)/(1 + sqrt eps)|^2.
  inline double nadir_reflectivity(Complex eps) {
    const Complex root = std::sqrt(eps);
    return std::norm((1.0 - root) / (1.0 + root));
  }

  // ---- O92 ----
  // p = [1 - (2 theta/pi)^(1/(3 Gamma0)) e^(-ks)]^2,
  // sigma_vv = 0.7 [1 - e^(-0.65 (ks)^1.8)] cos^3(theta) (Gamma_v + Gamma_h)/sqrt(p), sigma_hh = p
  // sigma_vv.

  struct PolPair {
    double hh = 0.0;
    double vv = 0.0;
    double operator[](Pol pol) const { return pol == Pol::hh ? hh : vv; }
  };

  inline PolPair oh1992(Complex eps, double ks, double theta) {
    const double gamma0 = nadir_reflectivity(eps);
    const Reflection r = fresnel(eps, theta);
    const double ratio = 1.0 - std::pow(2.0 * theta / kPi, 1.0 / (3.0 * gamma0)) * std::exp(-ks);
    const double p = ratio * ratio;
    const double c = std::cos(theta);
    const double vv = 0.7 * (1.0 - std::exp(-0.65 * std::pow(ks, 1.8))) * c * c * c *
                      (std::norm(r.v) + std::norm(r.h)) / std::sqrt(p);
    return {p * vv, vv};
  }

  // The bare ground (O92 with the D85 soil), linear sigma0.
  inline double ground_sigma0(Band band, Pol pol, double theta, Complex eps, double rms_m) {
    return oh1992(eps, wavenumber(band) * rms_m, theta)[pol];
  }

  inline double ground_sigma0(Band band, Pol pol, double theta, double moisture, double rms_m) {
    return ground_sigma0(band, pol, theta, soil_permittivity(band, moisture), rms_m);
  }

  // ---- Water-cloud model ----
  // sigma0 = A V cos(theta)(1 - tau^2) + tau^2 sigma0_soil, tau^2 = exp(-2 B V / cos theta),
  // V = the class's nominal NDVI (grass 0.65, crop and shrub 0.75). B = 0.5513 at both bands
  // (Baghdadi 2017 at C; the flagged placeholder B_X = B_C at X). A at X: the frozen fits
  // (B multiplier 1); at C: Baghdadi's 0.0950 for both polarizations (VV parameters reused for
  // HH, flagged).

  struct WaterCloud {
    double a = 0.0;
    double b = 0.0;
    double v = 0.0;
  };

  inline constexpr double kWaterCloudB = 0.5513;
  inline constexpr double kWaterCloudA_C = 0.0950;
  inline constexpr double kGrassNdvi = 0.65;
  inline constexpr double kCropNdvi = 0.75;  // also shrub (crop analogue)
  inline constexpr double kGrassA_X_HH = 0.08774069747944917;
  inline constexpr double kGrassA_X_VV = 0.03029646161208866;
  inline constexpr double kCropA_X_HH = 0.19045103785287962;
  inline constexpr double kCropA_X_VV = 0.20083315545646419;

  inline bool is_water_cloud(LandClass land_class) {
    return land_class == LandClass::grass || land_class == LandClass::crop ||
           land_class == LandClass::shrub;
  }

  inline WaterCloud water_cloud(LandClass land_class, Band band, Pol pol) {
    const bool grass = land_class == LandClass::grass;
    const double v = grass ? kGrassNdvi : kCropNdvi;
    double a = kWaterCloudA_C;
    if (band == Band::x) {
      a = grass ? (pol == Pol::hh ? kGrassA_X_HH : kGrassA_X_VV)
                : (pol == Pol::hh ? kCropA_X_HH : kCropA_X_VV);
    }
    return {a, kWaterCloudB, v};
  }

  inline double water_cloud_sigma0(const WaterCloud& w, double theta, double soil_sigma0) {
    const double c = std::cos(theta);
    const double tau2 = std::exp(-2.0 * w.b * w.v / c);
    return w.a * w.v * c * (1.0 - tau2) + tau2 * soil_sigma0;
  }

  // ---- Water (R6) ----

  struct DegreeRange {
    double low_deg = 0.0;
    double high_deg = 0.0;
  };

  // The validity box of the closed forms used (published_references.hpp): X HH and VV, XMOD2 and
  // the TS-X ratio, 20-45 deg; C VV, CMOD5.N, 18-65 deg; C HH, CMOD5.N with the Mouche ratio, 18-43
  // deg.
  inline DegreeRange water_validity(Band band, Pol pol) {
    namespace pub = sea_clutter_test::published;
    if (band == Band::x)
      return {pub::kXmod2Validity.incidence_low_deg, pub::kXmod2Validity.incidence_high_deg};
    if (pol == Pol::vv)
      return {pub::kCmod5nValidity.incidence_low_deg, pub::kCmod5nValidity.incidence_high_deg};
    return {pub::kCmod5nValidity.incidence_low_deg, pub::kMoucheValidity.incidence_high_deg};
  }

  // Allowed up to 10 deg beyond each edge of the validity box, refused beyond.
  inline constexpr double kWaterExtrapolationDeg = 10.0;
  inline DegreeRange water_allowed(Band band, Pol pol) {
    const DegreeRange v = water_validity(band, pol);
    return {v.low_deg - kWaterExtrapolationDeg, v.high_deg + kWaterExtrapolationDeg};
  }

  // Wind below 2 m/s or above 20 m/s (the top of XMOD2's box) is refused.
  inline constexpr double kWaterWindLow_mps = 2.0;
  inline constexpr double kWaterWindHigh_mps = 20.0;
  inline constexpr double kWaterWindDefault_mps = 4.0;

  inline constexpr int kWaterAzimuths = 720;  // uniform; the periodic mean converges geometrically

  // The azimuthal mean of linear sigma0 (HH = VV/PR(phi) before averaging),
  // evaluated at any incidence (no range rule).
  inline double water_closed_form(Band band,
                                  Pol pol,
                                  double wind_mps,
                                  double theta_deg,
                                  int azimuths = kWaterAzimuths) {
    namespace pub = sea_clutter_test::published;
    CompensatedSum sum;
    for (int n = 0; n < azimuths; ++n) {
      const double phi = 360.0 * n / azimuths;
      double value;
      if (band == Band::x) {
        value = pub::xmod2(wind_mps, phi, theta_deg);
        if (pol == Pol::hh) value /= pub::tsx_thompson_ratio(theta_deg);
      } else {
        value = pub::cmod5n(wind_mps, phi, theta_deg);
        if (pol == Pol::hh) value /= pub::mouche_ratio(phi, theta_deg);
      }
      sum.add(value);
    }
    return sum.value() / azimuths;
  }

  inline double water_closed_form_db(Band band, Pol pol, double wind_mps, double theta_deg) {
    return to_db(water_closed_form(band, pol, wind_mps, theta_deg));
  }

  // d sigma0_dB / d theta (dB per degree) of the closed form at theta: the five-point central
  // difference with step 0.01 deg (truncation ~ h^4 f^(5)/30, far below 1e-6 dB/deg for these
  // forms).
  inline double water_slope_db_per_deg(Band band, Pol pol, double wind_mps, double theta_deg) {
    const double h = 0.01;
    const auto f = [&](double t) { return water_closed_form_db(band, pol, wind_mps, t); };
    return (-f(theta_deg + 2 * h) + 8 * f(theta_deg + h) - 8 * f(theta_deg - h) +
            f(theta_deg - 2 * h)) /
           (12 * h);
  }

  // The closed form inside the validity box; outside it, the edge value plus the edge slope
  // times the distance, up to 10 deg; NaN beyond. Linear sigma0.
  inline double water_sigma0(Band band, Pol pol, double wind_mps, double theta_deg) {
    const DegreeRange valid = water_validity(band, pol);
    const DegreeRange allowed = water_allowed(band, pol);
    if (!(theta_deg >= allowed.low_deg && theta_deg <= allowed.high_deg)) return kNaN;
    if (theta_deg < valid.low_deg) {
      const double edge = valid.low_deg;
      return from_db(water_closed_form_db(band, pol, wind_mps, edge) +
                     water_slope_db_per_deg(band, pol, wind_mps, edge) * (theta_deg - edge));
    }
    if (theta_deg > valid.high_deg) {
      const double edge = valid.high_deg;
      return from_db(water_closed_form_db(band, pol, wind_mps, edge) +
                     water_slope_db_per_deg(band, pol, wind_mps, edge) * (theta_deg - edge));
    }
    return water_closed_form(band, pol, wind_mps, theta_deg);
  }

  // ---- Reference files ----

  inline std::string reference_path(const std::string& name) {
    return std::string(CURF_TERRAIN_REFERENCES_DIR) + "/" + name;
  }

  // Rows of a reference CSV (lines starting with '#' skipped, the first remaining line is the
  // header), as maps from column name to text. Fields hold no commas in the files read here.
  inline std::vector<std::map<std::string, std::string>> read_csv(const std::string& name) {
    std::ifstream file(reference_path(name));
    if (!file) throw std::runtime_error("cannot open " + reference_path(name));
    std::vector<std::string> header;
    std::vector<std::map<std::string, std::string>> rows;
    std::string line;
    const auto split = [](const std::string& text) {
      std::vector<std::string> fields;
      std::string field;
      std::istringstream stream(text);
      while (std::getline(stream, field, ',')) fields.push_back(field);
      if (!text.empty() && text.back() == ',') fields.emplace_back();
      return fields;
    };
    while (std::getline(file, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      if (line.empty() || line[0] == '#') continue;
      if (header.empty()) {
        header = split(line);
        continue;
      }
      const std::vector<std::string> fields = split(line);
      std::map<std::string, std::string> row;
      for (std::size_t i = 0; i < header.size() && i < fields.size(); ++i)
        row[header[i]] = fields[i];
      rows.push_back(std::move(row));
    }
    return rows;
  }

  inline Pol parse_pol(const std::string& text) {
    if (text == "HH") return Pol::hh;
    if (text == "VV") return Pol::vv;
    throw std::runtime_error("unknown polarization " + text);
  }

  inline Band parse_band(const std::string& text) {
    if (text == "X") return Band::x;
    if (text == "C") return Band::c;
    throw std::runtime_error("unknown band " + text);
  }

  // R1: handbook X-band mean sigma0 (dB), digitized from Salie (2016).
  struct HandbookPoint {
    double theta_deg = 0.0;
    double sigma0_db = 0.0;
    double error_db = 0.0;
  };

  class Handbook {
   public:
    Handbook() {
      for (const auto& row : read_csv("ulaby_dobson_x_band_salie2016.csv")) {
        curves_[{row.at("handbook_class"), static_cast<int>(parse_pol(row.at("polarization")))}]
            .push_back({std::stod(row.at("incidence_deg")),
                        std::stod(row.at("sigma0_db")),
                        std::stod(row.at("error_db"))});
      }
      for (auto& [key, points] : curves_) {
        std::sort(points.begin(), points.end(), [](const HandbookPoint& a, const HandbookPoint& b) {
          return a.theta_deg < b.theta_deg;
        });
      }
    }

    // Empty when the class has no curve for the polarization.
    const std::vector<HandbookPoint>& curve(const std::string& handbook_class, Pol pol) const {
      static const std::vector<HandbookPoint> kEmpty;
      const auto found = curves_.find({handbook_class, static_cast<int>(pol)});
      return found == curves_.end() ? kEmpty : found->second;
    }

   private:
    std::map<std::pair<std::string, int>, std::vector<HandbookPoint>> curves_;
  };

  // The handbook class of each land class ("" for water).
  inline std::string handbook_class(LandClass land_class) {
    switch (land_class) {
      case LandClass::bare_soil:
        return "soil_rock";
      case LandClass::grass:
        return "grasses";
      case LandClass::crop:
      case LandClass::shrub:
        return "shrubs";
      case LandClass::broadleaf_forest:
      case LandClass::conifer_forest:
        return "trees";
      case LandClass::road:
        return "roads";
      default:
        return "";
    }
  }

  // R4: H99 Amazon gamma, C band, flat in theta; VV reuses HH with e_ref 0.2 dB.
  inline constexpr double kR4GammaDb = -6.47;
  inline double r4_error_db(Pol pol) { return pol == Pol::hh ? 0.0 : 0.2; }

  // The tolerance: T = 1.5 dB + e_ref.
  inline constexpr double kToleranceBaseDb = 1.5;

  // ---- Frozen calibration correction Delta (references/x_band_calibration_delta.csv) ----

  struct DeltaCoefficients {
    double a0 = 0.0;
    double a1 = 0.0;
    double a2 = 0.0;
    double uncorrected_max_excess_db = kNaN;
    double corrected_max_excess_db = kNaN;
  };

  inline constexpr double kDeltaLowDeg = 20.0;  // evaluation clamp
  inline constexpr double kDeltaHighDeg = 60.0;

  class DeltaTable {
   public:
    DeltaTable() {
      for (const auto& row : read_csv("x_band_calibration_delta.csv")) {
        const int land_class = std::stoi(row.at("class_id"));
        const Band band = parse_band(row.at("band"));
        const Pol pol = parse_pol(row.at("pol"));
        DeltaCoefficients c;
        if (row.at("applied") == "1") {
          c.a0 = std::stod(row.at("a0_db"));
          c.a1 = std::stod(row.at("a1_db"));
          c.a2 = std::stod(row.at("a2_db"));
        }
        c.uncorrected_max_excess_db = std::stod(row.at("uncorrected_max_excess_db"));
        c.corrected_max_excess_db = std::stod(row.at("corrected_max_excess_db"));
        table_[key(static_cast<LandClass>(land_class), band, pol)] = c;
      }
    }

    DeltaCoefficients coefficients(LandClass land_class, Band band, Pol pol) const {
      const auto found = table_.find(key(land_class, band, pol));
      return found == table_.end() ? DeltaCoefficients{} : found->second;
    }

    bool applied(LandClass land_class, Band band, Pol pol) const {
      const DeltaCoefficients c = coefficients(land_class, band, pol);
      return c.a0 != 0.0 || c.a1 != 0.0 || c.a2 != 0.0;
    }

    // Delta in dB at theta (deg), clamped to [20, 60] deg.
    double db(LandClass land_class, Band band, Pol pol, double theta_deg) const {
      const DeltaCoefficients c = coefficients(land_class, band, pol);
      const double x = (std::clamp(theta_deg, kDeltaLowDeg, kDeltaHighDeg) - 40.0) / 20.0;
      return c.a0 + c.a1 * x + c.a2 * x * x;
    }

   private:
    static int key(LandClass land_class, Band band, Pol pol) {
      return (static_cast<int>(land_class) * kBands + static_cast<int>(band)) * kPols +
             static_cast<int>(pol);
    }
    std::map<int, DeltaCoefficients> table_;
  };

  // ---- Class sigma0 (the lookup semantics), exact FP64 ----

  inline constexpr double kHoldDeg = 89.0;  // (89, 90] deg held at the 89 deg value

  inline bool soil_class(LandClass land_class) { return static_cast<int>(land_class) <= 5; }

  // The soil box of the lookups (the soil prior); roads ignore the soil inputs. The
  // test is inclusive and made in FP32 against the FP32 edges, as the device lookup makes it.
  inline bool in_soil_box(double moisture, double rms_m) {
    const float mv = static_cast<float>(moisture);
    const float s = static_cast<float>(rms_m);
    return mv >= static_cast<float>(kMoistureLow) && mv <= static_cast<float>(kMoistureHigh) &&
           s >= static_cast<float>(kRmsLow_m) && s <= static_cast<float>(kRmsHigh_m);
  }

  // The effective incidence: |theta|, held at 89 deg on (89, 90] deg. Returns false when the patch
  // faces away (|theta| > 90 deg) or theta is NaN.
  inline bool effective_incidence(double theta_rad, double& theta_eff) {
    const double magnitude = std::abs(theta_rad);
    if (!(magnitude <= kPi / 2.0)) return false;
    theta_eff = std::min(magnitude, deg_to_rad(kHoldDeg));
    return true;
  }

  // Surfaces on the soil grid: the ground (O92), and the water-cloud classes over it.
  enum class Surface : int { ground = 0, grass = 1, crop = 2, shrub = 3 };
  inline constexpr int kSurfaces = 4;

  inline Surface surface_of(LandClass land_class) {
    switch (land_class) {
      case LandClass::grass:
        return Surface::grass;
      case LandClass::crop:
        return Surface::crop;
      case LandClass::shrub:
        return Surface::shrub;
      default:
        return Surface::ground;  // bare soil, both forests' ground, road
    }
  }

  inline LandClass water_cloud_class(Surface surface) {
    return surface == Surface::grass  ? LandClass::grass
           : surface == Surface::crop ? LandClass::crop
                                      : LandClass::shrub;
  }

  inline double surface_sigma0(Surface surface,
                               Band band,
                               Pol pol,
                               double theta,
                               Complex eps,
                               double rms_m) {
    const double ground = ground_sigma0(band, pol, theta, eps, rms_m);
    if (surface == Surface::ground) return ground;
    return water_cloud_sigma0(water_cloud(water_cloud_class(surface), band, pol), theta, ground);
  }

  inline double surface_db(Surface surface,
                           Band band,
                           Pol pol,
                           double theta,
                           double moisture,
                           double rms_m) {
    return to_db(
        surface_sigma0(surface, band, pol, theta, soil_permittivity(band, moisture), rms_m));
  }

  // The class sigma0 (linear) with the lookup rules: NaN for a NaN incidence, a soil class outside
  // the soil box, or water outside its allowed range; 0 when |theta| > 90 deg (non-water); Delta
  // applied.
  inline double class_sigma0(const DeltaTable& delta,
                             LandClass land_class,
                             Band band,
                             Pol pol,
                             double theta_rad,
                             double moisture,
                             double rms_m,
                             double wind_mps) {
    if (std::isnan(theta_rad)) return kNaN;
    if (land_class == LandClass::water) {
      const double magnitude_deg = rad_to_deg(std::abs(theta_rad));
      return water_sigma0(band, pol, wind_mps, magnitude_deg);
    }
    if (soil_class(land_class) && !in_soil_box(moisture, rms_m)) return kNaN;
    double theta = 0.0;
    if (!effective_incidence(theta_rad, theta)) return 0.0;
    if (land_class == LandClass::road) {
      moisture = kRoadMoisture;
      rms_m = kRoadRms_m;
    }
    const double db = surface_db(surface_of(land_class), band, pol, theta, moisture, rms_m) +
                      delta.db(land_class, band, pol, rad_to_deg(theta));
    return from_db(db);
  }

  // ---- Coherent reflectivity of the ground leg ----
  // Gamma_p = |R_p(theta, eps(mv))|^2 exp(-4 k^2 s^2 cos^2 theta), with the lookup rules of the
  // soil classes (NaN outside the soil box, 0 when |theta| > 90 deg, held at 89 deg).

  inline double roughness_factor(Band band, double rms_m, double theta) {
    const double kz = wavenumber(band) * rms_m * std::cos(theta);
    return std::exp(-4.0 * kz * kz);
  }

  inline double coherent_reflectivity(Band band,
                                      Pol pol,
                                      double theta_rad,
                                      double moisture,
                                      double rms_m) {
    if (std::isnan(theta_rad)) return kNaN;
    if (!in_soil_box(moisture, rms_m)) return kNaN;
    double theta = 0.0;
    if (!effective_incidence(theta_rad, theta)) return 0.0;
    return reflectivity(soil_permittivity(band, moisture), theta, pol) *
           roughness_factor(band, rms_m, theta);
  }

  // ---- Canopy terms ----

  // One-way in-crown kappa in dB/m: the Weissberger (1982) foliage form for depths < 14 m,
  // 0.45 f_GHz^0.284, at the example carriers X 9.65 GHz (0.857) and C 5.405 GHz (0.727), for
  // broadleaf and conifer alike.
  inline double forest_kappa_db_per_m(Template /*t*/, Band band) {
    return band == Band::c ? 0.727 : 0.857;
  }

  // The stand-averaged R5 kappa the calibration study evaluated, in dB/m: X broadleaf 0.21;
  // X conifer 0.2675, the median of the six used R5 entries (0.08, 0.9, 1.6, 0.4, 0.1, 0.135);
  // C both 0.36, the median of the eight used C-band entries (0.08, 0.42, 0.40, 0.43, 0.39,
  // 0.33, 0.32, 0.215). Only the reproduction of the frozen study numbers uses it; the model
  // uses the in-crown kappa.
  inline double study_r5_kappa_db_per_m(Template t, Band band) {
    if (band == Band::c) return 0.36;
    return t == Template::broadleaf ? 0.21 : 0.2675;
  }

  // Crown depths at the nominal height 20 m: broadleaf 0.6 x 20, conifer 0.7 x 20; the shrub
  // depth (nominal height 2 m, crown ratio 1) sets the shrub and hedgerow kappa.
  inline double crown_depth_m(Template t) {
    switch (t) {
      case Template::broadleaf:
        return 12.0;
      case Template::conifer:
        return 14.0;
      default:
        return 2.0;
    }
  }

  struct CanopyTerms {
    double sigma_v_m2_per_m3 = 0.0;
    double kappa_np_per_m = 0.0;
  };

  // gamma_ref: mean over the R1 "trees" grid of sigma0_ref,dB - 10 log10 cos theta (X), R4 (C).
  inline double forest_gamma_ref_db(const Handbook& handbook, Band band, Pol pol) {
    if (band == Band::c) return kR4GammaDb;
    const auto& curve = handbook.curve("trees", pol);
    double sum = 0.0;
    for (const auto& p : curve) sum += p.sigma0_db - to_db(std::cos(deg_to_rad(p.theta_deg)));
    return sum / static_cast<double>(curve.size());
  }

  // Forests: sigma_v = 2 kappa gamma_ref. Shrub and hedgerow: kappa d = B V with the crop B and V,
  // d = 2 m; sigma_v = 2 kappa A V with the crop A (water-cloud slab identity).
  inline CanopyTerms canopy_terms(const Handbook& handbook, Template t, Band band, Pol pol) {
    if (t == Template::broadleaf || t == Template::conifer) {
      const double kappa = forest_kappa_db_per_m(t, band) / kDbPerNeper;
      return {2.0 * kappa * from_db(forest_gamma_ref_db(handbook, band, pol)), kappa};
    }
    const WaterCloud crop = water_cloud(LandClass::crop, band, pol);
    const double kappa = crop.b * crop.v / crown_depth_m(Template::shrub);
    return {2.0 * kappa * crop.a * crop.v, kappa};
  }

  // The forest canopy terms the calibration study evaluated (study_r5_kappa_db_per_m), for
  // reproducing its frozen numbers; the shrub and hedgerow terms are canopy_terms'.
  inline CanopyTerms study_canopy_terms(const Handbook& handbook, Template t, Band band, Pol pol) {
    if (t == Template::broadleaf || t == Template::conifer) {
      const double kappa = study_r5_kappa_db_per_m(t, band) / kDbPerNeper;
      return {2.0 * kappa * from_db(forest_gamma_ref_db(handbook, band, pol)), kappa};
    }
    const WaterCloud crop = water_cloud(LandClass::crop, band, pol);
    const double kappa = crop.b * crop.v / crown_depth_m(Template::shrub);
    return {2.0 * kappa * crop.a * crop.v, kappa};
  }

  // The closed-canopy slab:
  // gamma_v cos(1 - e^(-2 kappa d/cos)) + e^(-2 kappa d/cos)(sigma_g + sigma_tg).
  inline double closed_canopy(const CanopyTerms& terms,
                              double depth_m,
                              double theta,
                              double ground,
                              double trunk_ground = 0.0) {
    const double gamma_v = terms.sigma_v_m2_per_m3 / (2.0 * terms.kappa_np_per_m);
    const double c = std::cos(theta);
    const double attenuation = std::exp(-2.0 * terms.kappa_np_per_m * depth_m / c);
    return gamma_v * c * (1.0 - attenuation) + attenuation * (ground + trunk_ground);
  }

  // ---- Gauss-Legendre quadrature on [a, b] ----

  struct Quadrature {
    std::vector<double> nodes;
    std::vector<double> weights;
  };

  inline Quadrature gauss_legendre(int n, double a, double b) {
    Quadrature q;
    q.nodes.resize(static_cast<std::size_t>(n));
    q.weights.resize(static_cast<std::size_t>(n));
    for (int i = 0; i < n; ++i) {
      double x = std::cos(kPi * (i + 0.75) / (n + 0.5));
      double derivative = 0.0;
      for (int iteration = 0; iteration < 100; ++iteration) {
        double p0 = 1.0;
        double p1 = x;
        for (int k = 2; k <= n; ++k) {
          const double p2 = ((2.0 * k - 1.0) * x * p1 - (k - 1.0) * p0) / k;
          p0 = p1;
          p1 = p2;
        }
        derivative = n * (x * p1 - p0) / (x * x - 1.0);
        const double step = p1 / derivative;
        x -= step;
        if (std::abs(step) < 1e-16) break;
      }
      q.nodes[static_cast<std::size_t>(i)] = 0.5 * (b - a) * x + 0.5 * (b + a);
      q.weights[static_cast<std::size_t>(i)] = (b - a) / ((1.0 - x * x) * derivative * derivative);
    }
    return q;
  }

  // ---- The frozen table grid ----

  namespace grid {
    inline constexpr int kIncidenceCount = 179;  // 0, 0.5, ..., 89 deg
    inline const double kIncidenceStepRad = deg_to_rad(0.5);
    inline constexpr int kMoistureCount = 23;  // 0.09, 0.10, ..., 0.31
    inline constexpr double kMoistureStep = 0.01;
    inline constexpr int kRoughnessCount = 64;  // log-spaced, 0.15 cm (reaches the road) to 2.9 cm
    inline constexpr double kRoughnessMin_m = 0.0015;
    inline constexpr double kRoughnessMax_m = 0.029;
    inline const double kLogRoughnessStep =
        (std::log(kRoughnessMax_m) - std::log(kRoughnessMin_m)) / (kRoughnessCount - 1);

    inline double incidence_node(int i) { return i * kIncidenceStepRad; }
    inline double moisture_node(int j) { return kMoistureLow + j * kMoistureStep; }
    inline double log_roughness_node(int k) {
      return std::log(kRoughnessMin_m) + k * kLogRoughnessStep;
    }
    inline double roughness_node(int k) { return std::exp(log_roughness_node(k)); }
  }  // namespace grid

  // One axis of a linear stencil: the interval's first node, its weight on the second node, the
  // position in node units and the node spacing.
  struct Axis {
    int first = 0;
    double weight = 0.0;
    double position = 0.0;
    double step = 0.0;
  };

  inline Axis axis_at(double position, int count, double step) {
    int first = static_cast<int>(std::floor(position));
    first = std::clamp(first, 0, count - 2);
    return {first, position - first, position, step};
  }

  // ---- Node caches: the reference at the frozen nodes ----

  class Nodes {
   public:
    // Soil-grid surface in dB, [roughness][moisture][incidence].
    const std::vector<double>& surface(Surface surface, Band band, Pol pol) {
      const int key = (static_cast<int>(surface) * kBands + static_cast<int>(band)) * kPols +
                      static_cast<int>(pol);
      auto& slot = surfaces_[key];
      if (!slot.empty()) return slot;
      slot.resize(static_cast<std::size_t>(grid::kRoughnessCount) * grid::kMoistureCount *
                  grid::kIncidenceCount);
      for (int j = 0; j < grid::kMoistureCount; ++j) {
        const Complex eps = soil_permittivity(band, grid::moisture_node(j));
        for (int k = 0; k < grid::kRoughnessCount; ++k) {
          const double rms = grid::roughness_node(k);
          for (int i = 0; i < grid::kIncidenceCount; ++i) {
            slot[index(k, j, i)] =
                to_db(surface_sigma0(surface, band, pol, grid::incidence_node(i), eps, rms));
          }
        }
      }
      return slot;
    }

    // Water in dB per incidence node; NaN outside the allowed range.
    const std::vector<double>& water(Band band, Pol pol, double wind_mps) {
      auto& slot = water_[{static_cast<int>(band) * kPols + static_cast<int>(pol), wind_mps}];
      if (!slot.empty()) return slot;
      slot.resize(grid::kIncidenceCount);
      for (int i = 0; i < grid::kIncidenceCount; ++i) {
        slot[static_cast<std::size_t>(i)] = to_db(water_sigma0(band, pol, wind_mps, 0.5 * i));
      }
      return slot;
    }

    // D85 permittivity per moisture node.
    const std::vector<Complex>& permittivity(Band band) {
      auto& slot = permittivity_[static_cast<int>(band)];
      if (!slot.empty()) return slot;
      for (int j = 0; j < grid::kMoistureCount; ++j)
        slot.push_back(soil_permittivity(band, grid::moisture_node(j)));
      return slot;
    }

    static std::size_t index(int k, int j, int i) {
      return (static_cast<std::size_t>(k) * grid::kMoistureCount + j) * grid::kIncidenceCount + i;
    }

   private:
    std::map<int, std::vector<double>> surfaces_;
    std::map<std::pair<int, double>, std::vector<double>> water_;
    std::map<int, std::vector<Complex>> permittivity_;
  };

  // ---- FP64 emulation of the frozen interpolation, with the FP32 tolerance of a GPU lookup ----
  // FP32 terms: node build 1e-4 dB; storage and weighted sum 2^-20 max|v|;
  // position rounding sum_a D_a 2^-20 (p_a + 1), D_a the largest node difference along axis a in
  // the stencil; the dB -> linear conversion 1e-5 dB; Delta in FP32 2^-17 dB.

  inline constexpr double kNodeBuildDb = 1e-4;
  inline const double kTwoPowMinus20 = std::ldexp(1.0, -20);

  struct Expected {
    double value = kNaN;          // dB for sigma0; linear for reflectivity
    double fp32_tolerance = 0.0;  // same unit as value
    bool zero = false;            // the lookup must return exactly 0 (back-facing)
    bool nan = false;             // the lookup must return NaN (refused)
  };

  // Trilinear interpolation of nodes [k][j][i] at three axes, with the FP32 terms.
  inline Expected trilinear(const std::vector<double>& nodes,
                            const Axis& t,
                            const Axis& m,
                            const Axis& s) {
    double value = 0.0;
    double largest = 0.0;
    double d_t = 0.0;
    double d_m = 0.0;
    double d_s = 0.0;
    for (int dk = 0; dk < 2; ++dk) {
      for (int dj = 0; dj < 2; ++dj) {
        for (int di = 0; di < 2; ++di) {
          const double v = nodes[Nodes::index(s.first + dk, m.first + dj, t.first + di)];
          const double w = (di ? t.weight : 1.0 - t.weight) * (dj ? m.weight : 1.0 - m.weight) *
                           (dk ? s.weight : 1.0 - s.weight);
          value += w * v;
          largest = std::max(largest, std::abs(v));
        }
        d_t = std::max(d_t,
                       std::abs(nodes[Nodes::index(s.first + dk, m.first + dj, t.first + 1)] -
                                nodes[Nodes::index(s.first + dk, m.first + dj, t.first)]));
      }
      for (int di = 0; di < 2; ++di) {
        d_m = std::max(d_m,
                       std::abs(nodes[Nodes::index(s.first + dk, m.first + 1, t.first + di)] -
                                nodes[Nodes::index(s.first + dk, m.first, t.first + di)]));
      }
    }
    for (int dj = 0; dj < 2; ++dj) {
      for (int di = 0; di < 2; ++di) {
        d_s = std::max(d_s,
                       std::abs(nodes[Nodes::index(s.first + 1, m.first + dj, t.first + di)] -
                                nodes[Nodes::index(s.first, m.first + dj, t.first + di)]));
      }
    }
    const double tolerance = kNodeBuildDb + kTwoPowMinus20 * largest +
                             kTwoPowMinus20 * (d_t * (t.position + 1.0) + d_m * (m.position + 1.0) +
                                               d_s * (s.position + 1.0)) +
                             1e-5;
    return {value, tolerance};
  }

  inline Axis incidence_axis(double theta) {
    return axis_at(theta / grid::kIncidenceStepRad, grid::kIncidenceCount, grid::kIncidenceStepRad);
  }
  inline Axis moisture_axis(double moisture) {
    return axis_at((moisture - kMoistureLow) / grid::kMoistureStep,
                   grid::kMoistureCount,
                   grid::kMoistureStep);
  }
  inline Axis roughness_axis(double rms_m) {
    return axis_at((std::log(rms_m) - std::log(grid::kRoughnessMin_m)) / grid::kLogRoughnessStep,
                   grid::kRoughnessCount,
                   grid::kLogRoughnessStep);
  }

  // The GPU lookup sigma0(class, band, pol, theta, mv, s) as the frozen interpolation gives it, in
  // dB.
  inline Expected interpolated_sigma0_db(Nodes& nodes,
                                         const DeltaTable& delta,
                                         LandClass land_class,
                                         Band band,
                                         Pol pol,
                                         double theta_rad,
                                         double moisture,
                                         double rms_m,
                                         double wind_mps) {
    if (std::isnan(theta_rad)) return {kNaN, 0.0, false, true};
    if (land_class == LandClass::water) {
      const double magnitude_deg = rad_to_deg(std::abs(theta_rad));
      const DegreeRange allowed = water_allowed(band, pol);
      if (!(magnitude_deg >= allowed.low_deg && magnitude_deg <= allowed.high_deg))
        return {kNaN, 0.0, false, true};
      const std::vector<double>& line = nodes.water(band, pol, wind_mps);
      // The stencil stays inside the allowed nodes (the range edges are nodes).
      const int low = static_cast<int>(std::lround(allowed.low_deg / 0.5));
      const int high = static_cast<int>(std::lround(allowed.high_deg / 0.5));
      const double position = std::abs(theta_rad) / grid::kIncidenceStepRad;
      const int first = std::clamp(static_cast<int>(std::floor(position)), low, high - 1);
      const double weight = position - first;
      const double v0 = line[static_cast<std::size_t>(first)];
      const double v1 = line[static_cast<std::size_t>(first + 1)];
      const double value = (1.0 - weight) * v0 + weight * v1;
      const double tolerance = kNodeBuildDb +
                               kTwoPowMinus20 * std::max(std::abs(v0), std::abs(v1)) +
                               kTwoPowMinus20 * std::abs(v1 - v0) * (position + 1.0) + 1e-5;
      return {value, tolerance};
    }
    if (soil_class(land_class) && !in_soil_box(moisture, rms_m)) return {kNaN, 0.0, false, true};
    double theta = 0.0;
    if (!effective_incidence(theta_rad, theta)) return {0.0, 0.0, true, false};
    if (land_class == LandClass::road) {
      moisture = kRoadMoisture;
      rms_m = kRoadRms_m;
    }
    Expected e = trilinear(nodes.surface(surface_of(land_class), band, pol),
                           incidence_axis(theta),
                           moisture_axis(moisture),
                           roughness_axis(rms_m));
    if (delta.applied(land_class, band, pol)) {
      e.value += delta.db(land_class, band, pol, rad_to_deg(theta));
      e.fp32_tolerance += std::ldexp(1.0, -17);
    }
    return e;
  }

  // The permittivity as the frozen interpolation gives it: eps' and eps'' linear in mv between the
  // moisture nodes.
  inline Complex interpolated_permittivity(Nodes& nodes, Band band, double moisture) {
    const std::vector<Complex>& table = nodes.permittivity(band);
    const Axis m = moisture_axis(moisture);
    return (1.0 - m.weight) * table[static_cast<std::size_t>(m.first)] +
           m.weight * table[static_cast<std::size_t>(m.first + 1)];
  }

  // The coherent reflectivity as the frozen evaluation gives it: |R_p(theta, eps)|^2 in closed form
  // with eps interpolated in mv, times the closed-form roughness factor; linear. FP32 terms: the
  // Fresnel quotient loses relative accuracy as (|a| + |b|)/|a - b| for R = (a - b)/(a + b) (the
  // cancellation near the Brewster angle), budgeted as 2^-16 (1 + that ratio) relative on |R|^2;
  // theta rounding (|R|^2 at theta (1 +- 2^-21)); the roughness factor's argument X (relative
  // X 2^-21 + 2^-20).
  inline Expected interpolated_reflectivity(Nodes& nodes,
                                            Band band,
                                            Pol pol,
                                            double theta_rad,
                                            double moisture,
                                            double rms_m) {
    if (std::isnan(theta_rad)) return {kNaN, 0.0, false, true};
    if (!in_soil_box(moisture, rms_m)) return {kNaN, 0.0, false, true};
    double theta = 0.0;
    if (!effective_incidence(theta_rad, theta)) return {0.0, 0.0, true, false};
    const Complex eps = interpolated_permittivity(nodes, band, moisture);
    const double r2 = reflectivity(eps, theta, pol);
    const double c = std::cos(theta);
    const double s = std::sin(theta);
    const Complex root = std::sqrt(eps - s * s);
    const Complex a = pol == Pol::hh ? Complex(c, 0.0) : eps * c;
    const double cancellation = (std::abs(a) + std::abs(root)) / std::abs(a - root);
    const double theta_shift =
        std::abs(reflectivity(eps, theta * (1.0 + std::ldexp(1.0, -21)), pol) -
                 reflectivity(eps, theta * (1.0 - std::ldexp(1.0, -21)), pol)) /
        2.0;
    const double kz = wavenumber(band) * rms_m * c;
    const double argument = 4.0 * kz * kz;
    const double factor = std::exp(-argument);
    const double tolerance =
        factor * (r2 * std::ldexp(1.0, -16) * (1.0 + cancellation) + theta_shift +
                  r2 * (argument * std::ldexp(1.0, -21) + kTwoPowMinus20));
    return {r2 * factor, tolerance};
  }

  // ---- Interpolation error bound from the grid spacing and the second derivative ----
  // For tensor-product linear interpolation |f - I f| <= sum_a h_a^2/8 max_cell |d^2 f/d x_a^2|.
  // The maximum is estimated by second differences (step h/8) at four positions in the query's
  // cell along each axis (the other coordinates at the query), times a safety factor 1.5. f is
  // sigma0 in dB; the axes are theta (rad), mv and ln s. Valid for theta >= 1 deg.

  inline constexpr double kSecondDerivativeSafety = 1.5;

  template <typename Function>
  double axis_bound(const Function& f, double cell_start, double step) {
    const double delta = step / 8.0;
    double largest = 0.0;
    for (const double fraction : {0.125, 0.375, 0.625, 0.875}) {
      const double x = cell_start + fraction * step;
      const double second = (f(x + delta) - 2.0 * f(x) + f(x - delta)) / (delta * delta);
      largest = std::max(largest, std::abs(second));
    }
    return kSecondDerivativeSafety * step * step / 8.0 * largest;
  }

  // Interpolation bound (dB) of a non-water class at a query inside the soil box, theta in [1, 89]
  // deg.
  inline double interpolation_bound_db(LandClass land_class,
                                       Band band,
                                       Pol pol,
                                       double theta,
                                       double moisture,
                                       double rms_m) {
    if (land_class == LandClass::road) {
      moisture = kRoadMoisture;
      rms_m = kRoadRms_m;
    }
    const Surface surface = surface_of(land_class);
    const Axis t = incidence_axis(theta);
    const Axis m = moisture_axis(moisture);
    const Axis s = roughness_axis(rms_m);
    const Complex eps = soil_permittivity(band, moisture);
    const double bound_t = axis_bound(
        [&](double x) { return to_db(surface_sigma0(surface, band, pol, x, eps, rms_m)); },
        grid::incidence_node(t.first),
        grid::kIncidenceStepRad);
    const double bound_m =
        axis_bound([&](double x) { return surface_db(surface, band, pol, theta, x, rms_m); },
                   grid::moisture_node(m.first),
                   grid::kMoistureStep);
    const double bound_s = axis_bound(
        [&](double x) {
          return to_db(surface_sigma0(surface, band, pol, theta, eps, std::exp(x)));
        },
        grid::log_roughness_node(s.first),
        grid::kLogRoughnessStep);
    return bound_t + bound_m + bound_s;
  }

  // Interpolation bound (dB) of water at theta (rad) inside the allowed range.
  inline double water_interpolation_bound_db(Band band, Pol pol, double wind_mps, double theta) {
    const Axis t = incidence_axis(theta);
    return axis_bound(
        [&](double x) { return to_db(water_sigma0(band, pol, wind_mps, rad_to_deg(x))); },
        grid::incidence_node(t.first),
        grid::kIncidenceStepRad);
  }

  // Interpolation bound (linear) of the coherent reflectivity. Only eps is interpolated (linear in
  // mv); |R|^2 is smooth in eps, so the error is bounded through eps: |dR2/d eps'| |e'| +
  // |dR2/d eps''| |e''|, with e the eps interpolation bound per part (h^2/8 max |eps''(mv)|, by the
  // same second-difference estimate), times the roughness factor.
  inline double reflectivity_interpolation_bound(Band band,
                                                 Pol pol,
                                                 double theta,
                                                 double moisture,
                                                 double rms_m) {
    const Axis m = moisture_axis(moisture);
    const double bound_real =
        axis_bound([&](double x) { return soil_permittivity(band, x).real(); },
                   grid::moisture_node(m.first),
                   grid::kMoistureStep);
    const double bound_imag =
        axis_bound([&](double x) { return soil_permittivity(band, x).imag(); },
                   grid::moisture_node(m.first),
                   grid::kMoistureStep);
    const Complex eps = soil_permittivity(band, moisture);
    const double h = 1e-4;
    const double d_real = (reflectivity(eps + Complex(h, 0.0), theta, pol) -
                           reflectivity(eps - Complex(h, 0.0), theta, pol)) /
                          (2 * h);
    const double d_imag = (reflectivity(eps + Complex(0.0, h), theta, pol) -
                           reflectivity(eps - Complex(0.0, h), theta, pol)) /
                          (2 * h);
    return kSecondDerivativeSafety *
           (std::abs(d_real) * bound_real + std::abs(d_imag) * bound_imag) *
           roughness_factor(band, rms_m, theta);
  }

  // ---- Class means (means of dB over the class state distribution) ----

  inline constexpr int kPriorQuadratureNodes = 24;

  // The state distribution: bare soil, the uniform prior over (s, mv) by 24 x 24 Gauss-Legendre
  // (l does not enter O92); grass, crop, shrub, both forests' ground: the nominal state; road: its
  // fixed state (the lookup ignores the soil inputs). Weights sum to 1.
  struct SoilState {
    double moisture = 0.0;
    double rms_m = 0.0;
    double weight = 0.0;
  };

  inline std::vector<SoilState> class_states(LandClass land_class,
                                             int nodes_per_axis = kPriorQuadratureNodes) {
    if (land_class != LandClass::bare_soil) return {{kNominalMoisture, kNominalRms_m, 1.0}};
    const Quadrature s = gauss_legendre(nodes_per_axis, kRmsLow_m, kRmsHigh_m);
    const Quadrature m = gauss_legendre(nodes_per_axis, kMoistureLow, kMoistureHigh);
    const double area = (kRmsHigh_m - kRmsLow_m) * (kMoistureHigh - kMoistureLow);
    std::vector<SoilState> states;
    for (std::size_t a = 0; a < s.nodes.size(); ++a) {
      for (std::size_t b = 0; b < m.nodes.size(); ++b) {
        states.push_back({m.nodes[b], s.nodes[a], s.weights[a] * m.weights[b] / area});
      }
    }
    return states;
  }

  // The exact class mean in dB at theta (deg), with or without Delta.
  inline double class_mean_db(const DeltaTable& delta,
                              LandClass land_class,
                              Band band,
                              Pol pol,
                              double theta_deg,
                              bool with_delta = true,
                              int nodes_per_axis = kPriorQuadratureNodes) {
    double mean = 0.0;
    const double theta = deg_to_rad(theta_deg);
    for (const SoilState& state : class_states(land_class, nodes_per_axis)) {
      double moisture = state.moisture;
      double rms = state.rms_m;
      if (land_class == LandClass::road) {
        moisture = kRoadMoisture;
        rms = kRoadRms_m;
      }
      mean += state.weight * surface_db(surface_of(land_class), band, pol, theta, moisture, rms);
    }
    return mean + (with_delta ? delta.db(land_class, band, pol, theta_deg) : 0.0);
  }

  // ---- The calibration study's values (references/calibration_study_sigma0_values.csv) ----

  struct StudyValue {
    std::string quantity;
    Band band = Band::x;
    Pol pol = Pol::hh;
    double theta_deg = kNaN;
    double value_db = kNaN;
  };

  inline std::vector<StudyValue> study_values() {
    std::vector<StudyValue> values;
    for (const auto& row : read_csv("calibration_study_sigma0_values.csv")) {
      StudyValue v;
      v.quantity = row.at("quantity");
      v.band = parse_band(row.at("band"));
      v.pol = parse_pol(row.at("pol"));
      const std::string theta = row.count("theta_deg") ? row.at("theta_deg") : "";
      v.theta_deg = theta.empty() ? kNaN : std::stod(theta);
      v.value_db = std::stod(row.at("value_db"));
      values.push_back(v);
    }
    return values;
  }

}  // namespace terrain_test::sigma0

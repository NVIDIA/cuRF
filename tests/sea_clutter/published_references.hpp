// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Published reference values for the sigma0 checks: the empirical mean (the CMOD5.N and XMOD2
// closed forms, the Mouche (2005) C-band and the XMOD2 paper's TerraSAR-X polarization ratios, and
// the models' validity ranges), the digitized XMOD2 curves that check the XMOD2 transcription,
// and the digitized KHCC (2003) model curves, which are reported only. Each table names its
// source, the digitization method and the reading error.

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <numbers>

namespace sea_clutter_test::published {

  inline constexpr double kPi = std::numbers::pi;

  // ---- KHCC (2003) digitized model curves (reported only) ----
  // Archimer scan 10182/9580 rendered with Ghostscript at 600 dpi (Figs. 3, 4, 12, 14) or 300 dpi
  // (Fig. 2); axes calibrated on the printed ticks, page rotation removed for Figs. 3-4; the value
  // is the stroke center at the abscissa. Reading errors are stated per table.

  struct WindValue {
    double wind_mps;
    double value;
  };

  // Fig. 2 left, total mss of the model spectrum (reading error 0.0005).
  inline constexpr std::array<WindValue, 3> kFigure2Mss{
      {{5.0, 0.0285}, {10.0, 0.0599}, {15.0, 0.0886}}};
  inline constexpr double kFigure2MssTolerance = 0.003;
  // Fig. 2 right, model mss cross/up (reported only; reading error 0.01).
  inline constexpr std::array<WindValue, 3> kFigure2CrossUp{
      {{5.0, 0.85}, {10.0, 0.77}, {15.0, 0.735}}};

  // [65], q = 3% at 10 m/s and 18% at 20 m/s, printed to whole percent.
  inline constexpr std::array<WindValue, 2> kBreakingFraction{{{10.0, 0.03}, {20.0, 0.18}}};
  inline constexpr double kBreakingFractionTolerance = 0.005;

  // [65], sigma_0wb(45 deg) = -8.8 dB (0.1 dB print + the form's 0.11 dB offset).
  inline constexpr double kBreakerZone45Db = -8.8;
  inline constexpr double kBreakerZoneToleranceDb = 0.15;

  // Omnidirectional B(k) of the model at 10 and 15 m/s (Fig. 4 right; Fig. 3 at u* = 0.63 m/s for
  // k = 393). Log axes, reading error about 0.02 decade. Reported only (diagnosis of the Fig. 2
  // mss).
  struct SpectrumValue {
    double wind_mps;
    double k_rad_m;
    double omnidirectional;
  };
  inline constexpr std::array<SpectrumValue, 4> kCapillarySpectrum{{{10.0, 300.0, 0.0071},
                                                                    {15.0, 300.0, 0.0136},
                                                                    {15.0, 393.0, 0.0128},
                                                                    {15.0, 1000.0, 0.0116}}};

  // Fig. 12, C band (5.3 GHz), incidence 45 deg, A0 (azimuthal mean of linear sigma0) in dB,
  // the model's solid line. Reading error 0.2 dB (stroke 0.1 dB plus axis calibration 0.1 dB).
  struct A0Value {
    double wind_mps;
    double vv_db;
    double hh_db;
  };
  inline constexpr std::array<A0Value, 3> kFigure12A0{
      {{5.0, -22.5, -28.2}, {10.0, -16.6, -21.7}, {15.0, -13.4, -18.2}}};
  inline constexpr double kFigure12ReadingDb = 0.2;

  // Fig. 14, C band, 10 m/s, polarization ratio VV/HH in dB of the pure Bragg (dotted, a
  // calibration of the reading against the closed form), composite Bragg (dashed) and full model
  // (solid). Reading error 0.15 dB (stroke 0.1 dB at 72.8 px/dB plus calibration).
  struct RatioValue {
    double incidence_deg;
    double pure_db;
    double bragg_db;
    double full_db;
  };
  inline constexpr std::array<RatioValue, 4> kFigure14Ratio{{{20.0, 1.87, 0.70, 0.70},
                                                             {30.0, 3.96, 2.35, 1.73},
                                                             {40.0, 6.61, 5.10, 3.38},
                                                             {50.0, 10.18, 7.94, 6.99}}};
  inline constexpr double kFigure14ReadingDb = 0.15;

  // ---- CMOD5.N (C-band VV, neutral winds; Hersbach 2008, ECMWF Tech. Memo. 554) ----
  // Coefficients of TM 554 Table 1 (p. 8; checked entry by entry), as distributed by
  // KNMI and in the NERSC openwind cmod5n.py. phi_deg is the angle between the wind direction and
  // the look: 0 when the radar looks upwind.
  inline double cmod5n(double wind_mps, double phi_deg, double incidence_deg) {
    constexpr double c[29] = {0.0,    -0.6878, -0.7957, 0.3380,  -0.1728, 0.0000,  0.0040,  0.1103,
                              0.0159, 6.7329,  2.7713,  -2.2885, 0.4971,  -0.7250, 0.0450,  0.0066,
                              0.3222, 0.0120,  22.7000, 2.0813,  3.0000,  8.3659,  -3.3428, 1.3236,
                              6.2437, 2.3893,  0.3249,  4.1590,  1.6930};
    constexpr double kThetaMean = 40.0;
    constexpr double kThetaScale = 25.0;
    constexpr double kPower = 1.6;
    const double y0 = c[19];
    const double pn = c[20];
    const double a = c[19] - (c[19] - 1.0) / c[20];
    const double b = 1.0 / (c[20] * std::pow(c[19] - 1.0, pn - 1.0));
    const double phi = phi_deg * kPi / 180.0;
    const double cos_phi = std::cos(phi);
    const double cos_2phi = 2.0 * cos_phi * cos_phi - 1.0;
    const double x = (incidence_deg - kThetaMean) / kThetaScale;
    const double xx = x * x;
    const double a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx;
    const double a1 = c[5] + c[6] * x;
    const double a2 = c[7] + c[8] * x;
    const double gamma = c[9] + c[10] * x + c[11] * xx;
    const double s0 = c[12] + c[13] * x;
    const double s = a2 * wind_mps;
    double a3 = 1.0 / (1.0 + std::exp(-std::max(s, s0)));
    if (s < s0) a3 *= std::pow(s / s0, s0 * (1.0 - a3));
    const double b0 = std::pow(a3, gamma) * std::pow(10.0, a0 + a1 * wind_mps);
    double b1 = c[15] * wind_mps * (0.5 + x - std::tanh(4.0 * (x + c[16] + c[17] * wind_mps)));
    b1 = (c[14] * (1.0 + x) - b1) / (std::exp(0.34 * (wind_mps - c[18])) + 1.0);
    const double v0 = c[21] + c[22] * x + c[23] * xx;
    const double d1 = c[24] + c[25] * x + c[26] * xx;
    const double d2 = c[27] + c[28] * x;
    double v2 = wind_mps / v0 + 1.0;
    if (v2 < y0) v2 = a + b * std::pow(v2 - 1.0, pn);
    const double b2 = (-d1 + d2 * v2) * std::exp(-v2);
    return b0 * std::pow(1.0 + b1 * cos_phi + b2 * cos_2phi, kPower);
  }

  // ---- XMOD2 (Li and Lehner 2014, IEEE TGRS 52(5) 2928-2939, doi 10.1109/TGRS.2013.2267780) ----
  // TerraSAR-X/TanDEM-X VV. Transcribed from the accepted manuscript "IEEE TGRS-2012-00997"
  // (DLR elib 86135, file TGRS-2012-00997-proof-reading.pdf), Appendix eqs. (A1)-(A13) on p. 11
  // and Table A on pp. 11-12 (32 coefficients), rendered at 300 dpi:
  //   z = B0^p (1 + B1 cos phi + B2 cos 2 phi), p = 0.625, x = (theta - 36)/17           (A1, A2)
  //   B0 = 10^(a0 + a1 v) f(a2 v, s0)^gamma, f = g(s) for s >= s0, else (s/s0)^alpha g(s0),
  //   g(s) = 1/(1 + exp(-s)), alpha = s0 (1 - g(s0))                                       (A3-A6)
  //   a0 = c1 + c2 x + c3 x^2 + c4 x^3, a1 = c5 + c6 x, a2 = c7 + c8 x,
  //   gamma = c9 + c10 x + c11 x^2, s0 = c12 + c13 x                                        (A7)
  //   B1 = (c14 + c15 x + c16 x^2) + (c17 + c18 x + c19 x^2) v + (c20 + c21 x + c22 x^2) v^2  (A8)
  //   B2 = (-d1 + d2 v2) exp(-v2); v2 = a + b (y - 1)^n for y < y0, else y; y = (v + v0)/v0;
  //   a = y0 - (y0 - 1)/n, b = 1/(n (y0 - 1)^(n - 1)); y0 = c23, n = c24 (A9-A12) v0 = c25 + c26 x
  //   + c27 x^2, d1 = c28 + c29 x + c30 x^2, d2 = c31 + c32 x               (A13)
  // z is the CMOD "z-space" value sigma0^p (Stoffelen and Anderson 1997): (A1) is CMOD5's
  // sigma0 = B0 (1 + B1 cos phi + B2 cos 2 phi)^1.6 with 1.6 = 1/p, so sigma0 = z^(1/p). The
  // printed (A4) reads "(s0)^alpha g(s0)" for s < s0; that branch is unreachable with these
  // coefficients (s0 = c12 + c13 x < -4 at every incidence, s = a2 v >= 0), so the misprint has no
  // effect. phi is 0 when the radar looks upwind (wind "from" direction minus look "to" direction).
  // The typeset paper is not open; the manuscript's Table A is the frozen XMOD2, checked
  // against the authors' Fig. 6.3 (kXmod2Figure63 below) by
  // sea_clutter.sigma0_reference.xmod2_transcription.
  inline double xmod2(double wind_mps, double phi_deg, double incidence_deg) {
    constexpr double c[33] = {0.0,     -1.3434, -0.7179, 0.2562, -0.2612, 0.0312,   0.0094,
                              0.2527,  0.0515,  4.3308,  0.2745, -2.0974, -5.0261,  -0.4141,
                              -0.0004, 0.0417,  -0.0197, 0.0184, 0.0085,  -0.0145,  -0.0009,
                              -0.0004, 0.0011,  7.4878,  0.8279, 19.6282, -14.6501, 14.4326,
                              -0.0314, 0.1610,  0.1393,  0.6362, -0.0291};
    constexpr double kP = 0.625;
    const double v = wind_mps;
    const double x = (incidence_deg - 36.0) / 17.0;
    const double xx = x * x;
    const double a0 = c[1] + c[2] * x + c[3] * xx + c[4] * x * xx;
    const double a1 = c[5] + c[6] * x;
    const double a2 = c[7] + c[8] * x;
    const double gamma = c[9] + c[10] * x + c[11] * xx;
    const double s0 = c[12] + c[13] * x;
    const auto g = [](double s) { return 1.0 / (1.0 + std::exp(-s)); };
    const double s = a2 * v;
    const double f = s >= s0 ? g(s) : std::pow(s / s0, s0 * (1.0 - g(s0))) * g(s0);
    const double b0 = std::pow(10.0, a0 + a1 * v) * std::pow(f, gamma);
    const double b1 = (c[14] + c[15] * x + c[16] * xx) + (c[17] + c[18] * x + c[19] * xx) * v +
                      (c[20] + c[21] * x + c[22] * xx) * v * v;
    const double v0 = c[25] + c[26] * x + c[27] * xx;
    const double d1 = c[28] + c[29] * x + c[30] * xx;
    const double d2 = c[31] + c[32] * x;
    const double y0 = c[23];
    const double n = c[24];
    const double a = y0 - (y0 - 1.0) / n;
    const double b = 1.0 / (n * std::pow(y0 - 1.0, n - 1.0));
    const double y = (v + v0) / v0;
    const double v2 = y < y0 ? a + b * std::pow(y - 1.0, n) : y;
    const double b2 = (-d1 + d2 * v2) * std::exp(-v2);
    const double phi = phi_deg * kPi / 180.0;
    const double z = std::pow(b0, kP) * (1.0 + b1 * std::cos(phi) + b2 * std::cos(2.0 * phi));
    return std::pow(z, 1.0 / kP);
  }

  // ---- Mouche et al. (2005) C-band polarization ratio (linear VV/HH; C band only) ----
  // NWP SAF report NWPSAF-KN-VS-009 (2012), eqs. (4)-(6) and Table 1 (pp. 7-8):
  //   PR(theta, phi) = C0 + C1 cos phi + C2 cos 2 phi, C0 = [P(0) + P(180) + 2 P(90)]/4,
  //   C1 = [P(0) - P(180)]/2, C2 = [P(0) + P(180) - 2 P(90)]/4, P(phi) = A exp(B theta_deg) + C,
  // phi = 0 upwind. Azimuth-dependent, wind-independent ("weakly dependent on wind speed").
  inline double mouche_ratio(double phi_deg, double incidence_deg) {
    const auto p = [incidence_deg](double a, double b, double c) {
      return a * std::exp(b * incidence_deg) + c;
    };
    const double up = p(6.50704e-3, 1.28983e-1, 9.92839e-1);
    const double cross = p(7.82194e-3, 1.21405e-1, 9.92839e-1);
    const double down = p(5.98416e-3, 1.40952e-1, 9.92885e-1);
    const double c0 = (up + down + 2.0 * cross) / 4.0;
    const double c1 = (up - down) / 2.0;
    const double c2 = (up + down - 2.0 * cross) / 4.0;
    const double phi = phi_deg * kPi / 180.0;
    return c0 + c1 * std::cos(phi) + c2 * std::cos(2.0 * phi);
  }

  // ---- TerraSAR-X polarization ratio of the XMOD2 paper (linear VV/HH; X band) ----
  // The accepted manuscript "IEEE TGRS-2012-00997" (DLR elib 86135), p. 8, Section V, eq. (8):
  // the Thompson et al. (1998) form, tuned to TS-X/TD-X dual-polarization data (their ref. [20]),
  //   T_PR = sigma0_VV / sigma0_HH = (1 + 2 tan^2 theta)^2 / (1 + alpha tan^2 theta)^2,
  // with alpha = 1.65 (p. 8, Table I, "T-PR model"). The PR models "only consider the effect of
  // incidence angle on PR" (p. 10): azimuth- and wind-independent. 1 at nadir.
  inline constexpr double kTsxRatioAlpha = 1.65;
  inline double tsx_thompson_ratio(double incidence_deg) {
    const double t2 = std::pow(std::tan(incidence_deg * kPi / 180.0), 2);
    return std::pow((1.0 + 2.0 * t2) / (1.0 + kTsxRatioAlpha * t2), 2);
  }

  // ---- Validity of the empirical models ----
  struct Validity {
    double incidence_low_deg;
    double incidence_high_deg;
    double wind_low_mps;
    double wind_high_mps;
  };
  // CMOD5.N: incidence 18-65 deg, the union of the ERS-2 (18-57) and ASCAT (25-65) ranges its
  // coefficients were fitted on (TM 554 p. 9, Fig. 4 caption; fit domain 17-66 deg); wind up to
  // 35 m/s (TM 554 p. 7: "extends the dynamical range ... from 24 to 35 m/s"). TM 554 states no
  // lower wind limit (fit domain from 1 m/s); 2 m/s is the limit chosen here.
  inline constexpr Validity kCmod5nValidity{18.0, 65.0, 2.0, 35.0};
  // XMOD2: "incidence angle between 20 and 45 deg ... wind speed in the range of 2 m/s to 20 m/s"
  // (manuscript p. 11, Summary).
  inline constexpr Validity kXmod2Validity{20.0, 45.0, 2.0, 20.0};
  // Mouche (2005) ratio: "valid for incidence angles from 10 to 43 degrees and low to moderate
  // winds (4 to 16 m/s)" (NWPSAF-KN-VS-009 p. 8).
  inline constexpr Validity kMoucheValidity{10.0, 43.0, 4.0, 16.0};
  // TS-X T_PR: the manuscript states no separate range for its PR models; its summary (p. 11)
  // states XMOD2 "is applicable to X-band TS-X/TD-X data at co-polarisation (VV and HH) for
  // incidence angle between 20 and 45 deg ... in the range of 2 m/s to 20 m/s", so the HH box at
  // X band is XMOD2's box.
  inline constexpr Validity kTsxRatioValidity{20.0, 45.0, 2.0, 20.0};

  // ---- XMOD2 curves (Li and Lehner 2014), digitized ----
  // Li and Lehner (2017, Springer chapter, DLR elib 116688), rendered at 400 dpi. In Fig. 6.4 the
  // legend marks the red curves XMOD2 and the caption calls them CMOD5; the red curves were read.
  struct XmodValue {
    double incidence_deg;
    double wind_mps;
    int look;  // 0 upwind, 1 crosswind, 2 downwind
    double sigma0_db;
    double reading_db;
  };
  // Fig. 6.3 (hard), 10 m/s, sigma0 against the relative direction, reading error 0.15 dB.
  inline constexpr std::array<XmodValue, 9> kXmod2Figure63{{{20.0, 10.0, 0, -0.62, 0.15},
                                                            {30.0, 10.0, 0, -7.52, 0.15},
                                                            {40.0, 10.0, 0, -10.97, 0.15},
                                                            {20.0, 10.0, 1, -2.07, 0.15},
                                                            {30.0, 10.0, 1, -11.03, 0.15},
                                                            {40.0, 10.0, 1, -14.69, 0.15},
                                                            {20.0, 10.0, 2, -0.17, 0.15},
                                                            {30.0, 10.0, 2, -8.21, 0.15},
                                                            {40.0, 10.0, 2, -12.31, 0.15}}};
  // Reported only: Fig. 6.4, upwind and crosswind against wind speed, reading error 0.4 dB.
  inline constexpr std::array<XmodValue, 12> kXmod2Figure64{{{20.0, 5.0, 0, -3.5, 0.4},
                                                             {30.0, 5.0, 0, -12.6, 0.4},
                                                             {40.0, 5.0, 0, -16.5, 0.4},
                                                             {20.0, 15.0, 0, 1.75, 0.4},
                                                             {30.0, 15.0, 0, -5.3, 0.4},
                                                             {40.0, 15.0, 0, -7.9, 0.4},
                                                             {20.0, 5.0, 1, -4.1, 0.4},
                                                             {30.0, 5.0, 1, -14.5, 0.4},
                                                             {40.0, 5.0, 1, -18.6, 0.4},
                                                             {20.0, 15.0, 1, -0.7, 0.4},
                                                             {30.0, 15.0, 1, -8.4, 0.4},
                                                             {40.0, 15.0, 1, -12.5, 0.4}}};

  // ---- Clean sea: polarization and low-wind data ----

  // Hansen, Kudryavtsev, Chapron, Brekke and Johannessen (2016), IEEE JSTARS 9(11) 4929, Table I as
  // printed (accepted manuscript, Archimer 00363/47460): Radarsat-2 C band
  // (5.405 GHz) clean-sea measured PR = sigma_HH/sigma_VV and H16's two-scale Bragg p_B. dphi: wind
  // direction relative to the look, 0 = upwind look (as printed), so phi_h = pi + dphi. Printed to
  // two decimals: reading error 0.005 in PR and p_B.
  struct H16Case {
    int id;
    double incidence_deg;
    double wind_mps;
    double dphi_deg;
    double pr_measured;
    double pr_bragg;
  };
  inline constexpr std::array<H16Case, 7> kHansen2016TableI{{{1, 30.0, 5.1, 320.0, 0.73, 0.47},
                                                             {2, 30.0, 6.4, 199.0, 0.71, 0.48},
                                                             {3, 47.0, 6.3, 225.0, 0.23, 0.16},
                                                             {4, 35.0, 4.5, 15.0, 0.59, 0.35},
                                                             {5, 31.0, 4.3, 89.0, 0.66, 0.44},
                                                             {6, 49.0, 8.0, 325.0, 0.31, 0.14},
                                                             {7, 29.0, 6.8, 126.0, 0.70, 0.51}}};
  inline constexpr double kHansen2016PrintedError = 0.005;

  // Ermakov et al. (2016, Proc. SPIE 9999 99990A; 2018, Remote Sens. 10 1097): TerraSAR-X
  // (9.65 GHz) clean-sea VV and HH read by eye from the published NRCS transects, +-1 dB per
  // reading; U10 from E18 Table 1's 6-m wind by the log profile there. kV: look relative to the
  // wind, 180 = upwind look (E18 Table 1), so phi_h = kV.
  struct TsxCleanCase {
    const char* date;
    double incidence_deg;
    double wind_mps;
    double look_to_wind_deg;
    double vv_db;
    double hh_db;
  };
  inline constexpr std::array<TsxCleanCase, 2> kErmakovTsxClean{
      {{"2014-08-31", 37.0, 7.333, 40.0, -17.5, -19.5},
       {"2015-08-03", 32.5, 5.223, 180.0, -14.5, -16.0}}};
  inline constexpr double kErmakovTsxReadingDb = 1.0;
  // The TerraSAR-X noise-equivalent sigma0 in the same campaigns, about -24 dB (E18 Figs. 4a, 6a).
  inline constexpr double kTsxNoiseFloorDb = -24.0;

  // Ermakov, da Silva, Kapustin and Sergievskaya (2012), SEASAR 2012 (ESA), slide 11, digitized
  // (wind 0.07 m/s, log10 contrast 0.015 at 1 sigma): oleic-acid slick contrasts at low wind. A
  // slick can only darken Bragg waves the clean sea has.
  struct LowWindSlick {
    const char* instrument;
    double frequency_hz;
    double incidence_deg;
    double wind_mps;
    double contrast_db;
  };
  inline constexpr std::array<LowWindSlick, 6> kErmakov2012LowWind{
      {{"TerraSAR-X", 9.65e9, 32.0, 2.50, 7.8},
       {"TerraSAR-X", 9.65e9, 36.0, 3.01, 5.6},
       {"X scatterometer", 9.65e9, 60.0, 2.60, 12.6},
       {"X scatterometer", 9.65e9, 60.0, 2.60, 8.2},
       {"X scatterometer", 9.65e9, 60.0, 3.10, 10.0},
       {"X scatterometer", 9.65e9, 60.0, 3.10, 8.5}}};

  // Hansen et al. (2016) Fig. 2b, the omnidirectional B of the authors' short-wave model at 5 m/s,
  // clean surface with and without the breaking source S_wb; read by eye on the log axes from a
  // 300-dpi render (+-15 % per reading). Reported beside the engine's source effect.
  struct SourceEffect {
    double k_rad_m;
    double with_source;
    double without_source;
  };
  inline constexpr std::array<SourceEffect, 3> kHansen2016Figure2b{
      {{100.0, 1.6e-3, 1.25e-3}, {300.0, 1.35e-3, 8.5e-4}, {1000.0, 9.0e-4, 0.0}}};

}  // namespace sea_clutter_test::published

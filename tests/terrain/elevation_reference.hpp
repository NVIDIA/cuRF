// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Reference values of the elevation checks: the style presets and the host Monte Carlo
// reference of the slope statistics and style metrics.
//
// Source: examples/synthetic-aperture-radar/rural-scene-sar/study/terrain_spectra.py (FP64
//   numpy, M_MC = 128 seeds per style, SeedSequence([0x7e44a1, style, seed]), 2000 x 2000 at
//   L = 1 m).
// Values are copied at full precision from that script's output; nothing here comes from
// the C++ model. tol_m16 = 3 s_MC (1/16 + 1/128)^(1/2).

#pragma once

#include <array>

namespace terrain_test {

  struct StylePreset {
    const char* style;         // terrain.style
    const char* scene_preset;  // the scene preset that uses the style
    double beta;
    double rolloff_length_m;
    double range_m;
    const char* allowed_classes;  // R7 classes allowed for the median (reported)
  };

  inline constexpr std::array<StylePreset, 3> kStylePresets{{
      {"flat", "flat_farmland", 4.0, 1000.0, 10.0, "flat plains"},
      {"rolling", "rolling_mixed", 5.0, 1000.0, 45.0, "smooth plains, irregular plains"},
      {"hilly", "hilly_forest", 4.5, 500.0, 100.0, "hills, breaks/foothills"},
  }};

  struct ElevationReference {
    const char* statistic;
    double mean;
    double s_mc;
    int m_mc;
    double tol_m16;
  };

  // Per style: rms_slope, slope_p50_deg, slope_p90_deg, sigma_h_m (slope statistics),
  // relief_1km_m, gentle_fraction_30m (style metrics), in that order.
  inline constexpr std::array<std::array<ElevationReference, 6>, 3> kElevationReference{{
      {{
          {"rms_slope", 0.03325461430036569, 0.0035231625818874413, 128, 0.002802658671984729},
          {"slope_p50_deg", 1.586116751367098, 0.16849670572709924, 128, 0.13403830863062932},
          {"slope_p90_deg", 2.888759283558792, 0.30534274072995443, 128, 0.24289866287576614},
          {"sigma_h_m", 1.5931490944239013, 0.11478859093592016, 128, 0.09131376493534253},
          {"relief_1km_m", 7.675968437100327, 0.5324709711858497, 128, 0.4235780638243137},
          {"gentle_fraction_30m", 1.0, 0.0, 128, 0.0},  // identity (s_MC = 0)
      }},
      {{
          {"rms_slope", 0.0769970153961711, 0.008175590927103531, 128, 0.006503642757857385},
          {"slope_p50_deg", 3.680068276394382, 0.40019186462630035, 128, 0.31835067890956403},
          {"slope_p90_deg", 6.65904961568738, 0.6970056220316984, 128, 0.5544645770967317},
          {"sigma_h_m", 8.02565686308981, 0.5649966360058217, 128, 0.449452071750717},
          {"relief_1km_m", 34.90716119733999, 2.570558317227819, 128, 2.0448666197406795},
          {"gentle_fraction_30m",
           0.7567615071166209,
           0.06889612583473308,
           128,
           0.05480653249712412},
      }},
      {{
          {"rms_slope", 0.3521504615814516, 0.027867445449726132, 128, 0.022168417108328488},
          {"slope_p50_deg", 16.334160862167227, 1.2233833062199935, 128, 0.9731954607958979},
          {"slope_p90_deg", 28.081819218692857, 1.8891414538492415, 128, 1.5028028242170883},
          {"sigma_h_m", 14.713168999640057, 1.0426310580736817, 128, 0.829407927869556},
          {"relief_1km_m", 79.09736128660857, 3.944631484385394, 128, 3.1379351308772274},
          {"gentle_fraction_30m",
           0.12089287764003673,
           0.018468382690986627,
           128,
           0.014691508468138015},
      }},
  }};

  // The elevation test grid: the 2 km scene at L = 1 m.
  inline constexpr int kElevationGridN = 2000;
  inline constexpr double kElevationGridSpacing_m = 1.0;

}  // namespace terrain_test

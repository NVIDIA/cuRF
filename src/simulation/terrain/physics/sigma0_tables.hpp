// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The terrain's sigma0 per land class, band and polarization as GPU tables, with the
 * inline device lookups the clutter kernels call per patch. Sigma0Tables::create builds the tables
 * in FP64 on a stream and stores them in FP32: the surfaces (bare ground by Oh et al. 1992 over the
 * Dobson et al. 1985 soil, and the water-cloud classes over it) in dB over (incidence, moisture,
 * ln rms height), water in dB over incidence, the soil permittivity over moisture and the canopy
 * volume terms. sigma0(), coherent_reflectivity() and canopy_terms() read them without host work.
 * The models and their parameters are in docs/explanation/simulation/physics/terrain.md.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <curf/core/constants.hpp>
#include <curf/core/status.hpp>
#include <vector>

#include "physics/terrain_ids.hpp"

namespace curf::terrain {
  enum class Band : std::int32_t { x = 0, c = 1 };
  enum class Pol : std::int32_t { hh = 0, vv = 1 };

  inline constexpr int kBandCount = 2, kPolCount = 2;
  inline constexpr int kSurfaceCount = 4;  // ground, grass, crop, shrub
  inline constexpr int kIncidenceCount = 179, kMoistureCount = 23, kRoughnessCount = 64;

  // The table axes: incidence 0, 0.5, ..., 89 deg; volumetric soil moisture 0.09, 0.10, ...,
  // 0.31; rms height uniform in ln s from 0.15 cm (below the road state) to 2.9 cm.
  inline constexpr double kIncidenceStep_rad = 0.5 * kPi / 180.0;
  inline constexpr double kMoistureLow = 0.09;
  inline constexpr double kMoistureHigh = 0.31;
  inline constexpr double kMoistureStep = 0.01;
  inline constexpr double kRoughnessMin_m = 0.0015;
  inline constexpr double kRoughnessMax_m = 0.029;

  // The soil prior the soil classes accept (inclusive, compared in FP32).
  inline constexpr double kRmsLow_m = 0.0025;
  inline constexpr double kRmsHigh_m = 0.029;

  // The road surface: the O92 state fitted to the handbook's roads; the soil layers are ignored.
  inline constexpr double kRoadStateRms_m = 0.0015108466342717866;
  inline constexpr double kRoadStateMoisture = 0.16240506329113924;

  // The tables are built at the band reference frequencies and serve any radar in the band.
  inline constexpr double kXBandFrequency_hz = 9.65e9;
  inline constexpr double kCBandFrequency_hz = 5.405e9;

  CURF_TERRAIN_HOST_DEVICE constexpr double band_frequency_hz(Band band) {
    return band == Band::x ? kXBandFrequency_hz : kCBandFrequency_hz;
  }

  // k = 2 pi f / c at the band reference frequency.
  CURF_TERRAIN_HOST_DEVICE constexpr double band_wavenumber_rad_m(Band band) {
    return 2.0 * kPi * band_frequency_hz(band) / kSpeedOfLight;
  }

  // Water wind U10 accepted at create: refused below 2 m/s and above XMOD2's 20 m/s.
  inline constexpr double kWaterWindLow_mps = 2.0;
  inline constexpr double kWaterWindHigh_mps = 20.0;

  struct TableSpec {
    double water_wind_mps = 4.0;  // U10 of the scene's inland water
  };

  // sigma_v per unit volume and the one-way power extinction kappa of a crown.
  struct CanopyTerms {
    float sigma_v_m2_per_m3;
    float kappa_np_per_m;
  };

  // Device pointers into a Sigma0Tables; valid while it lives and is not rebuilt.
  struct TableView {
    const float* surface_db = nullptr;  // [surface][band][pol][roughness][moisture][incidence]
    const float* water_db = nullptr;    // [band][pol][incidence]
    const float* soil_permittivity = nullptr;  // [band][moisture][2]: eps', eps''
    const CanopyTerms* canopy = nullptr;       // [template][band][pol]
    float log_roughness_min = 0.0f;            // ln(kRoughnessMin_m)
    float log_roughness_step = 0.0f;           // ln-s node spacing
  };

  // Inspection: the tables at their nodes on the host (Sigma0Tables::download).
  struct HostTables {
    double water_wind_mps = 0.0;
    std::int32_t incidence_count = 0, moisture_count = 0, roughness_count = 0;
    std::vector<float> surface_db;         // [surface][band][pol][roughness][moisture][incidence]
    std::vector<float> water_db;           // [band][pol][incidence]; NaN outside the allowed range
    std::vector<float> soil_permittivity;  // [band][moisture][2]: eps', eps''
    std::vector<CanopyTerms> canopy;       // [template][band][pol]
  };

  // Owns the device tables of one scene (one water wind).
  class Sigma0Tables {
   public:
    Sigma0Tables() = default;
    ~Sigma0Tables();
    Sigma0Tables(const Sigma0Tables&) = delete;
    Sigma0Tables& operator=(const Sigma0Tables&) = delete;
    Sigma0Tables(Sigma0Tables&& other) noexcept;
    Sigma0Tables& operator=(Sigma0Tables&& other) noexcept;

    // Builds every table on the stream. invalid_argument for a non-finite water wind or one
    // outside [2, 20] m/s. A rebuild first waits for the previous build, then replaces it.
    Status create(const TableSpec& spec, cudaStream_t stream) noexcept;

    // Orders `stream` after the build (cudaStreamWaitEvent on the build event): work enqueued
    // on it afterwards reads complete tables. A consumer on another stream than the build's
    // calls it before its first lookup. invalid_argument before a successful create.
    Status wait(cudaStream_t stream) const noexcept;

    // Valid for kernels ordered after the build (wait, or the build stream itself).
    TableView device_view() const noexcept { return view_; }

    // Waits for the build and copies the node tables; invalid_argument before a successful
    // create.
    Status download(HostTables& tables) const noexcept;

   private:
    // Waits for the build, then frees the tables. Consumers on other streams must be done:
    // the owner releases the tables only after the work that reads them.
    void release() noexcept;

    void* storage_ = nullptr;
    cudaEvent_t built_ = nullptr;
    double water_wind_mps_ = 0.0;
    TableView view_{};
  };

  struct IncidenceRange {
    double low_rad;
    double high_rad;
  };

  // The incidences where water has a value: 10 deg beyond each edge of the empirical models'
  // validity box (X 10-55 deg, C VV 8-75 deg, C HH 8-53 deg).
  IncidenceRange water_incidence_range(Band band, Pol pol) noexcept;

  // X band [8, 12) GHz, C band [4, 8) GHz; invalid_argument otherwise.
  Status band_of(double frequency_hz, Band& band) noexcept;

  namespace table_detail {
    // The validity box of the water models (deg): XMOD2 with the TS-X ratio at X (Li and Lehner
    // 2014), CMOD5.N at C VV (Hersbach 2008) and CMOD5.N with the Mouche (2005) ratio at C HH.
    struct DegreeRange {
      double low_deg;
      double high_deg;
    };

    inline constexpr double kWaterExtrapolation_deg = 10.0;

    CURF_TERRAIN_HOST_DEVICE constexpr DegreeRange water_validity(int band, int pol) {
      if (band == static_cast<int>(Band::x)) return {20.0, 45.0};
      if (pol == static_cast<int>(Pol::vv)) return {18.0, 65.0};
      return {18.0, 43.0};
    }

    CURF_TERRAIN_HOST_DEVICE constexpr DegreeRange water_allowed(int band, int pol) {
      const DegreeRange valid = water_validity(band, pol);
      return {valid.low_deg - kWaterExtrapolation_deg, valid.high_deg + kWaterExtrapolation_deg};
    }

    CURF_TERRAIN_HOST_DEVICE constexpr double radians(double degrees) {
      return degrees * kPi / 180.0;
    }

    CURF_TERRAIN_HOST_DEVICE inline float not_a_number() { return nanf(""); }

    CURF_TERRAIN_HOST_DEVICE inline bool valid_band_pol(int band, int pol) {
      return band >= 0 && band < kBandCount && pol >= 0 && pol < kPolCount;
    }

    // The largest float not above pi / 2: a patch faces the radar while |theta| <= pi / 2.
    inline constexpr float kHalfPiFloor_rad = 0x1.921fb4p+0f;

    // (89 deg, 90 deg] is held at the last node.
    inline constexpr double kHold_rad = 89.0 * kPi / 180.0;

    // The soil prior, inclusive in FP32; a NaN input fails it.
    CURF_TERRAIN_HOST_DEVICE inline bool in_soil_box(float moisture, float rms_m) {
      return moisture >= static_cast<float>(kMoistureLow) &&
             moisture <= static_cast<float>(kMoistureHigh) &&
             rms_m >= static_cast<float>(kRmsLow_m) && rms_m <= static_cast<float>(kRmsHigh_m);
    }

    CURF_TERRAIN_HOST_DEVICE inline float linear_from_db(float db) {
      return expf(db * static_cast<float>(0.23025850929940458));  // 10^(dB/10)
    }

    CURF_TERRAIN_HOST_DEVICE inline float lerp(float first, float second, float weight) {
      return first + weight * (second - first);
    }

    // A linear stencil at position p in node units: interval i = clamp(floor(p), low, high - 1)
    // and weight p - i, with low and high the first and last usable nodes.
    struct Interval {
      int first;
      float weight;
    };

    CURF_TERRAIN_HOST_DEVICE inline Interval interval_at(float position, int low, int high) {
      int first = static_cast<int>(floorf(position));
      first = first < low ? low : (first > high - 1 ? high - 1 : first);
      return {first, position - static_cast<float>(first)};
    }

    CURF_TERRAIN_HOST_DEVICE inline int surface_of(LandClass land_class) {
      switch (land_class) {
        case LandClass::grass:
          return 1;
        case LandClass::crop:
          return 2;
        case LandClass::shrub:
          return 3;
        default:
          return 0;  // bare soil, the ground under both forests, road
      }
    }

    // Trilinear interpolation of a surface's dB table: incidence (rad), moisture and ln s.
    CURF_TERRAIN_HOST_DEVICE inline float surface_db(const TableView& view,
                                                     int surface,
                                                     int band,
                                                     int pol,
                                                     float incidence_rad,
                                                     float moisture,
                                                     float rms_m) {
      const Interval incidence = interval_at(incidence_rad / static_cast<float>(kIncidenceStep_rad),
                                             0,
                                             kIncidenceCount - 1);
      const Interval wetness = interval_at(
          (moisture - static_cast<float>(kMoistureLow)) / static_cast<float>(kMoistureStep),
          0,
          kMoistureCount - 1);
      const Interval roughness =
          interval_at((logf(rms_m) - view.log_roughness_min) / view.log_roughness_step,
                      0,
                      kRoughnessCount - 1);
      const std::int64_t plane =
          static_cast<std::int64_t>(kRoughnessCount) * kMoistureCount * kIncidenceCount;
      const float* table =
          view.surface_db + ((surface * kBandCount + band) * kPolCount + pol) * plane;
      float along_roughness[2];
      for (int dk = 0; dk < 2; ++dk) {
        float along_moisture[2];
        for (int dj = 0; dj < 2; ++dj) {
          const float* row = table +
                             (static_cast<std::int64_t>(roughness.first + dk) * kMoistureCount +
                              wetness.first + dj) *
                                 kIncidenceCount +
                             incidence.first;
          along_moisture[dj] = lerp(row[0], row[1], incidence.weight);
        }
        along_roughness[dk] = lerp(along_moisture[0], along_moisture[1], wetness.weight);
      }
      return lerp(along_roughness[0], along_roughness[1], roughness.weight);
    }

    // The X-band calibration correction: Delta(theta) = a0 + a1 x + a2 x^2 dB with
    // x = (clamp(theta, 20, 60 deg) - 40 deg) / 20 deg, for bare soil HH and VV and grass VV
    // (tests/terrain/references/x_band_calibration_delta.csv); 0 elsewhere.
    struct CalibrationDelta {
      bool applied;
      float a0_db;
      float a1_db;
      float a2_db;
    };

    CURF_TERRAIN_HOST_DEVICE inline CalibrationDelta calibration_delta(LandClass land_class,
                                                                       int band,
                                                                       int pol) {
      if (band != static_cast<int>(Band::x)) return {false, 0.0f, 0.0f, 0.0f};
      const bool horizontal = pol == static_cast<int>(Pol::hh);
      if (land_class == LandClass::bare_soil && horizontal)
        return {true, -1.4294966897689056f, -1.8133639075862353f, 2.4144983832847875f};
      if (land_class == LandClass::bare_soil)
        return {true, -2.018501286829503f, 1.2075026264977038f, 1.3356375989106803f};
      if (land_class == LandClass::grass && !horizontal)
        return {true, -2.4386144826833025f, 1.2389020106842703f, 3.9103832664547635f};
      return {false, 0.0f, 0.0f, 0.0f};
    }

    CURF_TERRAIN_HOST_DEVICE inline float delta_db(const CalibrationDelta& delta,
                                                   float incidence_rad) {
      float degrees = incidence_rad * static_cast<float>(180.0 / kPi);
      degrees = degrees < 20.0f ? 20.0f : (degrees > 60.0f ? 60.0f : degrees);
      const float x = (degrees - 40.0f) / 20.0f;
      return delta.a0_db + delta.a1_db * x + delta.a2_db * x * x;
    }

    // Water: linear in incidence over the nodes of the allowed range (its edges are nodes); NaN
    // outside the range, compared in FP32 on the radian edges.
    CURF_TERRAIN_HOST_DEVICE inline float water_sigma0(const TableView& view,
                                                       int band,
                                                       int pol,
                                                       float magnitude_rad) {
      const DegreeRange allowed = water_allowed(band, pol);
      if (!(magnitude_rad >= static_cast<float>(radians(allowed.low_deg)) &&
            magnitude_rad <= static_cast<float>(radians(allowed.high_deg))))
        return not_a_number();
      const int low_node = static_cast<int>(allowed.low_deg * 2.0);
      const int high_node = static_cast<int>(allowed.high_deg * 2.0);
      const Interval incidence =
          interval_at(magnitude_rad / static_cast<float>(kIncidenceStep_rad), low_node, high_node);
      const float* line = view.water_db + (band * kPolCount + pol) * kIncidenceCount;
      return linear_from_db(
          lerp(line[incidence.first], line[incidence.first + 1], incidence.weight));
    }

    // sqrt(re + j im), principal branch, for im >= 0 or re > 0.
    CURF_TERRAIN_HOST_DEVICE inline void complex_sqrt(float re,
                                                      float im,
                                                      float& root_re,
                                                      float& root_im) {
      const float modulus = hypotf(re, im);
      if (re >= 0.0f) {
        const float half = sqrtf(0.5f * (modulus + re));
        root_re = half;
        root_im = im / (2.0f * half);
      } else {
        const float half = sqrtf(0.5f * (modulus - re));
        root_re = fabsf(im) / (2.0f * half);
        root_im = copysignf(half, im);
      }
    }
  }  // namespace table_detail

  // Linear sigma0 per unit area of the local surface at local incidence theta (rad), volumetric
  // soil moisture and rms height (m). In order: NaN for a NaN incidence, an invalid id, band or
  // polarization; water ignores the soil inputs and is NaN outside water_incidence_range; the
  // soil classes (0-5) are NaN outside the soil prior (mv 0.09-0.31, s 0.25-2.9 cm), roads ignore
  // the soil inputs; exactly 0 for |theta| > pi / 2; |theta| held at 89 deg above it.
  CURF_TERRAIN_HOST_DEVICE inline float sigma0(const TableView& view,
                                               LandClass land_class,
                                               Band band,
                                               Pol pol,
                                               float local_incidence_rad,
                                               float soil_moisture,
                                               float soil_rms_height_m) {
    const int band_index = static_cast<int>(band);
    const int pol_index = static_cast<int>(pol);
    if (local_incidence_rad != local_incidence_rad ||
        static_cast<int>(land_class) >= kLandClassCount ||
        !table_detail::valid_band_pol(band_index, pol_index))
      return table_detail::not_a_number();

    const float magnitude = fabsf(local_incidence_rad);
    if (land_class == LandClass::water)
      return table_detail::water_sigma0(view, band_index, pol_index, magnitude);
    const bool road = land_class == LandClass::road;
    if (!road && !table_detail::in_soil_box(soil_moisture, soil_rms_height_m))
      return table_detail::not_a_number();
    if (!(magnitude <= table_detail::kHalfPiFloor_rad)) return 0.0f;

    const float incidence = fminf(magnitude, static_cast<float>(table_detail::kHold_rad));
    const float moisture = road ? static_cast<float>(kRoadStateMoisture) : soil_moisture;
    const float rms_m = road ? static_cast<float>(kRoadStateRms_m) : soil_rms_height_m;
    float db = table_detail::surface_db(view,
                                        table_detail::surface_of(land_class),
                                        band_index,
                                        pol_index,
                                        incidence,
                                        moisture,
                                        rms_m);
    const table_detail::CalibrationDelta delta =
        table_detail::calibration_delta(land_class, band_index, pol_index);
    if (delta.applied) db += table_detail::delta_db(delta, incidence);
    return table_detail::linear_from_db(db);
  }

  // Gamma_p = |R_p(theta, eps(mv))|^2 exp(-4 k^2 s^2 cos^2 theta), the coherent reflectivity of
  // the ground leg of the trunk-ground bounce: R_p is the half-space Fresnel coefficient (mu_r =
  // 1; p = h for HH, v for VV), eps is interpolated linearly in moisture and the rest is closed
  // form. The soil-class rules of sigma0() apply (NaN outside the soil prior, 0 back-facing, the
  // 89 deg hold).
  CURF_TERRAIN_HOST_DEVICE inline float coherent_reflectivity(const TableView& view,
                                                              Band band,
                                                              Pol pol,
                                                              float local_incidence_rad,
                                                              float soil_moisture,
                                                              float soil_rms_height_m) {
    const int band_index = static_cast<int>(band);
    const int pol_index = static_cast<int>(pol);
    if (local_incidence_rad != local_incidence_rad ||
        !table_detail::valid_band_pol(band_index, pol_index) ||
        !table_detail::in_soil_box(soil_moisture, soil_rms_height_m))
      return table_detail::not_a_number();
    const float magnitude = fabsf(local_incidence_rad);
    if (!(magnitude <= table_detail::kHalfPiFloor_rad)) return 0.0f;

    const float incidence = fminf(magnitude, static_cast<float>(table_detail::kHold_rad));
    const table_detail::Interval wetness = table_detail::interval_at(
        (soil_moisture - static_cast<float>(kMoistureLow)) / static_cast<float>(kMoistureStep),
        0,
        kMoistureCount - 1);
    const float* nodes = view.soil_permittivity + (band_index * kMoistureCount + wetness.first) * 2;
    const float eps_real = table_detail::lerp(nodes[0], nodes[2], wetness.weight);
    const float eps_imag = table_detail::lerp(nodes[1], nodes[3], wetness.weight);

    // R = (a - root) / (a + root), root = sqrt(eps - sin^2), a = cos (h) or eps cos (v).
    const float cosine = cosf(incidence);
    const float sine = sinf(incidence);
    float root_re = 0.0f;
    float root_im = 0.0f;
    table_detail::complex_sqrt(eps_real - sine * sine, eps_imag, root_re, root_im);
    const bool horizontal = pol == Pol::hh;
    const float a_re = horizontal ? cosine : eps_real * cosine;
    const float a_im = horizontal ? 0.0f : eps_imag * cosine;
    const float difference_re = a_re - root_re;
    const float difference_im = a_im - root_im;
    const float sum_re = a_re + root_re;
    const float sum_im = a_im + root_im;
    const float reflectivity = (difference_re * difference_re + difference_im * difference_im) /
                               (sum_re * sum_re + sum_im * sum_im);

    constexpr auto kXWavenumber_rad_m = static_cast<float>(band_wavenumber_rad_m(Band::x));
    constexpr auto kCWavenumber_rad_m = static_cast<float>(band_wavenumber_rad_m(Band::c));
    const float wavenumber_rad_m = band == Band::x ? kXWavenumber_rad_m : kCWavenumber_rad_m;
    const float vertical_phase = wavenumber_rad_m * soil_rms_height_m * cosine;
    return reflectivity * expf(-4.0f * vertical_phase * vertical_phase);
  }

  // sigma_v and kappa of a crown template; NaN for an invalid template, band or polarization.
  CURF_TERRAIN_HOST_DEVICE inline CanopyTerms canopy_terms(const TableView& view,
                                                           VegetationTemplate crown,
                                                           Band band,
                                                           Pol pol) {
    const int template_index = static_cast<int>(crown);
    const int band_index = static_cast<int>(band);
    const int pol_index = static_cast<int>(pol);
    if (template_index >= kTemplateCount || !table_detail::valid_band_pol(band_index, pol_index)) {
      const float nan = table_detail::not_a_number();
      return {nan, nan};
    }
    return view.canopy[(template_index * kBandCount + band_index) * kPolCount + pol_index];
  }
}  // namespace curf::terrain

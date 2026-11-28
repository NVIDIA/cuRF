// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sea's normalized radar cross section sigma0 as GPU tables over incidence and azimuth
 * from the wind. The physics engine (Kudryavtsev et al. 2003, 2005: two-scale Bragg toward and
 * away in the full local frame, quasi-specular and breaking, with the Bragg components'
 * relaxation coefficients for hydrodynamic modulation) gives each component; the breaking level
 * and the calibration to the empirical mean give the breaking fraction and two factors per
 * polarization at the nominal look. At C band both come from the dual co-polarized decomposition
 * of CMOD5.N VV and HH = VV / PR (Mouche 2005). Breaking is calibrated at C band only: an X-band
 * build takes C band's breaking level and per-node breaking factor at the same wind and look, and
 * one polarized factor calibrates XMOD2 VV, so X HH is a prediction. Sigma0Tables::create builds
 * all of it with kernels on a stream; sigma0(), calibration(), breaking_fraction() and
 * modulation() read the tables on the device.
 *
 * Per patch: sigma0_p = P [(s_toward + s_away)(1 + b) + s_specular] + B s_breaking, with
 * {P, B} = calibration(nominal look, p), s_c = sigma0(local look, p, c) and b the Bragg
 * component's modulation state.
 *
 * Azimuth phi_h is the radar-to-cell horizontal direction from the direction the wind blows
 * toward: 0 looks downwind, pi upwind. "Toward" is the Bragg wave traveling toward the radar,
 * B(k_B, phi_h + pi); "away" is B(k_B, phi_h). Each component is its share of the physics
 * sigma0 = (sigma_br,toward + sigma_br,away + sigma_sp)(1 - q) + sigma_wb q, linear.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstdint>
#include <curf/core/host_device.hpp>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>
#include <curf/simulation/environment/sea_surface/film_equation_of_state.hpp>
#include <curf/simulation/environment/sea_surface/sea_reflectivity.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <vector>

#include "physics/constants.hpp"

namespace curf::sea_clutter {
  enum class Pol { hh, vv };

  enum class Component { bragg_toward, bragg_away, specular, breaking };

  inline constexpr int kPolCount = 2;
  inline constexpr int kComponentCount = 4;
  inline constexpr int kBraggDirectionCount = 2;

  // The film elasticity axis E of the tables: none (one node, E = 0: the clean
  // tables alone), adaptive (nodes chosen at create for the 0.05 dB bound) or explicit_nodes.
  enum class ElasticityAxis { none, adaptive, explicit_nodes };

  inline constexpr int kElasticityNodeCap = 64;     // the most nodes an axis holds
  inline constexpr int kElasticityStartNodes = 32;  // log nodes E_lo..E_hi before bisection
  // E_lo: the smallest modulus whose damping ratio departs from 1 by 1e-3 anywhere in the
  // Bragg and tilt bands.
  inline constexpr double kElasticityAxisLow_n_m = 8.588e-6;
  // The interpolation bound on the total sigma0 (dB), applied where the exact total is at least
  // the floor (dB).
  inline constexpr double kElasticityAxisBound_db = 0.05;
  inline constexpr double kElasticityAxisFloor_db = -40.0;

  struct Sigma0Inputs {
    // C band [4, 8) GHz (CMOD5.N) or X band [8, 12) GHz (XMOD2).
    double frequency_hz = 0.0;
    // U10 of the sea.
    double wind_speed_mps = 0.0;
    // The sea owns k < join_k; the short-wave spectrum B_K owns k >= join_k.
    double join_k_rad_m = kTwoPi;
    // The resolved band's edge, pi / patch spacing: the patch tables' tilt band starts here.
    double cut_k_rad_m = 0.0;
    // Device f64[6] each: the sea's spectral_moments over [cut_k, join_k) (the patch tables'
    // tilt band) and over [0, cut_k) (the resolved band, which the calibration adds), slopes
    // along and across the wind first. Read only by the build kernels.
    const double* intermediate_moments_device = nullptr;
    const double* resolved_moments_device = nullptr;
    // The elasticity axis. With explicit_nodes, elasticity_nodes_n_m (host, read during create)
    // holds elasticity_node_count nodes in N/m: 0 first, finite and strictly ascending, at most
    // kElasticityNodeCap. Nodes given with another mode are refused.
    ElasticityAxis elasticity_axis = ElasticityAxis::none;
    const double* elasticity_nodes_n_m = nullptr;
    int elasticity_node_count = 0;
  };

  // A patch's wake fields: film elasticity |E| (N/m), bubble void fraction beta and foam
  // coverage f. The lookups clamp them to E >= 0, beta in [0, 0.64] and f in [0, 1]; NaN counts
  // as 0.
  struct PatchSurface {
    float elasticity_n_m = 0.0f;
    float bubble_fraction = 0.0f;
    float foam_coverage = 0.0f;
  };

  // db/dt = -rate_per_s b + forcing D for one Bragg component, with sigma_br -> sigma_br (1 + b)
  // and D the long waves' velocity divergence.
  struct ModulationCoefficients {
    float rate_per_s;
    float forcing;
  };

  // The calibration of one polarization at a nominal look.
  struct CalibrationFactors {
    float polarized;  // P: multiplies bragg_toward, bragg_away and specular
    float breaking;   // multiplies breaking: NP / W where decomposed, = polarized in a fallback
  };

  // The most sign changes of beta_nu(k) along the wind that the build resolves.
  inline constexpr int kMaxGrowthCrossings = 4;

  // Scalars of the patch tables' physics, written on the device. Per elasticity node only the
  // tilt variances, q and <cos> differ; the other members are node 0's.
  struct SurfaceParameters {
    double tilt_up_slope_variance;     // s_up^2 of the tilt band [cut_k, k_r / 4)
    double tilt_cross_slope_variance;  // s_cr^2
    double breaking_fraction;          // q = K q_T
    double breaker_mean_cos;           // <cos phi> of the breaking-crest length Lambda
    double friction_velocity_mps;      // u*
    double roughness_length_m;         // z0
    // Where beta_nu of the Bragg wave k_B = 2 k_r sin(theta_l) changes sign inside the Bragg band
    // (1/8 < sin(theta_l) < 1), as ascending sin(theta_l); the sign does not depend on direction
    // (eq. 20). With the breaking source B_K is smooth there; without it (J(k_m) = 0 at the
    // lowest winds) B ~ distance^(1/n) vanishes on one side, so the tilt average splits there.
    std::int32_t growth_crossing_count;
    std::int32_t unused;  // fills the padding, so equal parameters are equal bytes
    double growth_crossing_sine[kMaxGrowthCrossings];
  };

  // Device pointers into a Sigma0Tables; valid while it lives and is not rebuilt. Planes are
  // [azimuth][incidence].
  struct TableView {
    const float* bragg = nullptr;                  // [direction][pol] planes, before (1 - q)
    const float* relaxation_rate_per_s = nullptr;  // [direction] planes
    const float* forcing = nullptr;                // [direction] planes
    // The calibration (calibration() below): per polarization the uniform ratio G = T / M of the
    // calibrated to the physics mean (G_VV in both planes at X band) and the polarized share
    // x = X / M of the physics mean, and the ratio r = M_HH / M_VV of the two physics means.
    const float* uniform_ratio = nullptr;    // [pol] planes
    const float* polarized_share = nullptr;  // [pol] planes
    const float* mean_ratio = nullptr;       // one plane
    // X band only (null at C band): C band's calibration at U_C in the same layout, each node
    // holding C's node at the incidence held to C's HH box, and the low edge of that box. The
    // lookup splits C at the look for its breaking factor, as a C-band lookup does.
    const float* carried_uniform_ratio = nullptr;    // [pol] planes
    const float* carried_polarized_share = nullptr;  // [pol] planes
    const float* carried_mean_ratio = nullptr;       // one plane
    double carried_incidence_low_deg = 0.0;
    // [elasticity_count] parameters, one per elasticity node; node 0 is the clean sea.
    const SurfaceParameters* parameters = nullptr;
    std::int32_t incidence_count = 0;
    std::int32_t azimuth_count = 0;
    std::int32_t elasticity_count = 1;
    const double* elasticity_nodes_n_m = nullptr;         // [elasticity_count], node 0 == 0
    curf::sea_surface::KhccTransitionTable transition{};  // the build's B_K table
    // J of node 0's wind: the breaking source of B_K, clean and damped alike.
    curf::sea_surface::KhccBreakingSourceTable breaking_source{};
    double radar_wavenumber_rad_m = 0.0;
    double water_permittivity[2] = {0.0, 0.0};  // eps_MW (re, im) at frequency_hz, 15 C, 35 psu
  };

  // Inspection: the tables at their nodes on the host (Sigma0Tables::download), theta_i =
  // i * 89 deg / (incidence_count - 1) and phi_j = j * 2 pi / azimuth_count.
  struct HostTables {
    std::int32_t incidence_count = 0;
    std::int32_t azimuth_count = 0;
    double breaking_fraction = 0.0;           // q = K q_T of the patch tables
    double breaking_scale = 0.0;              // K, the breaking level of the sea state (C band's)
    std::vector<float> sigma0;                // [pol: hh, vv][component][azimuth][incidence]
    std::vector<float> calibration;           // [pol][azimuth][incidence]: P
    std::vector<float> calibration_breaking;  // same layout: the breaking factor
    // Same layout: 1 where the node falls back to the uniform ratio, the same for both
    // polarizations.
    std::vector<std::uint8_t> calibration_fallback;
    std::int64_t calibration_fallback_count = 0;  // the number of flagged entries, both planes
    std::vector<float> relaxation_rate_per_s;     // [bragg_toward, bragg_away][azimuth][incidence]
    std::vector<float> forcing;                   // same layout
  };

  // The elasticity axis a build ended with. converged is false only for an adaptive axis that
  // reached kElasticityNodeCap with an interval still above the bound; worst_probe_db is the
  // largest probe error of the final intervals (0 without an adaptive axis).
  struct ElasticityAxisReport {
    int node_count;
    bool converged;
    double worst_probe_db;
  };

  // Owns the device tables of one sea state and radar frequency.
  class Sigma0Tables {
   public:
    Sigma0Tables() = default;
    ~Sigma0Tables();
    Sigma0Tables(const Sigma0Tables&) = delete;
    Sigma0Tables& operator=(const Sigma0Tables&) = delete;
    Sigma0Tables(Sigma0Tables&& other) noexcept;
    Sigma0Tables& operator=(Sigma0Tables&& other) noexcept;

    // Builds the physics tables, the calibration and the elasticity axis on the stream; the host
    // never reads the sea's moments. An adaptive axis synchronizes the stream (prepare-time).
    // invalid_argument for a frequency outside C and X band, a non-positive or non-finite wind
    // or cut_k, cut_k > join_k, join_k above k_r / 4 or non-finite, null moments, or invalid
    // elasticity nodes. A rebuild replaces the previous tables.
    Status create(const Sigma0Inputs& inputs, cudaStream_t stream) noexcept;

    TableView device_view() const noexcept { return view_; }

    // Waits for the build and copies the node tables; invalid_argument before a successful
    // create.
    Status download(HostTables& tables) const noexcept;

    // Waits for the build and reports its elasticity axis; invalid_argument before create.
    Status elasticity_axis(ElasticityAxisReport& out) const noexcept;

    // Waits for the build and copies the elasticity nodes and their parameters.
    Status download_elasticity(std::vector<double>& nodes,
                               std::vector<SurfaceParameters>& parameters) const noexcept;

   private:
    void release() noexcept;

    void* storage_ = nullptr;
    cudaEvent_t built_ = nullptr;
    float* sigma0_nodes_ = nullptr;            // HostTables::sigma0 layout
    float* polarized_factor_nodes_ = nullptr;  // HostTables::calibration layout
    float* breaking_factor_nodes_ = nullptr;   // HostTables::calibration_breaking layout
    std::uint8_t* fallback_nodes_ = nullptr;   // HostTables::calibration_fallback layout
    std::int64_t* fallback_count_ = nullptr;
    double* breaking_scale_ = nullptr;
    ElasticityAxisReport axis_report_{1, true, 0.0};
    TableView view_{};
  };

  // |G_v|^2 and |G_h|^2 for eps = 81 (KHCC eqs. 3-4) from the cosine and squared sine of the
  // incidence.
  CURF_HOST_DEVICE inline double vv_coefficient(double cosine, double sine2) {
    const double ratio = cosine / (cosine + kBraggCoefficientTerm);
    const double ratio2 = ratio * ratio;
    return ratio2 * ratio2 * (1.0 + sine2) * (1.0 + sine2);
  }

  CURF_HOST_DEVICE inline double hh_coefficient(double cosine) {
    const double ratio = cosine / (kBraggCoefficientTerm * cosine + 1.0);
    const double ratio2 = ratio * ratio;
    return ratio2 * ratio2;
  }

  namespace table_detail {
    struct CubicStencil {
      int nodes[4];
      float weights[4];
    };

    struct LinearStencil {
      int nodes[2];
      float weights[2];
    };

    CURF_HOST_DEVICE inline int positive_modulo(int value, int count) {
      const int remainder = value % count;
      return remainder < 0 ? remainder + count : remainder;
    }

    CURF_HOST_DEVICE inline float incidence_step_rad(int incidence_count) {
      return static_cast<float>(kMaxIncidence_rad / (incidence_count - 1));
    }

    // Lagrange weights of the nodes at -1, 0, 1 and 2 at position u.
    CURF_HOST_DEVICE inline void cubic_weights(float u, float (&weights)[4]) {
      weights[0] = -u * (u - 1.0f) * (u - 2.0f) / 6.0f;
      weights[1] = (u + 1.0f) * (u - 1.0f) * (u - 2.0f) / 2.0f;
      weights[2] = -(u + 1.0f) * u * (u - 2.0f) / 2.0f;
      weights[3] = (u + 1.0f) * u * (u - 1.0f) / 6.0f;
    }

    // Cubic in incidence; the first and last intervals use the four nodes at their end.
    CURF_HOST_DEVICE inline CubicStencil incidence_stencil(int count, float incidence_rad) {
      const float position = incidence_rad / incidence_step_rad(count);
      int interval = static_cast<int>(floorf(position));
      interval = interval < 0 ? 0 : (interval > count - 2 ? count - 2 : interval);
      int first = interval - 1;
      if (first < 0) first = 0;
      if (first > count - 4) first = count - 4;
      CubicStencil stencil;
      cubic_weights(position - static_cast<float>(first + 1), stencil.weights);
      for (int node = 0; node < 4; ++node) stencil.nodes[node] = first + node;
      return stencil;
    }

    CURF_HOST_DEVICE inline float wrapped_azimuth_rad(float azimuth_rad) {
      const auto two_pi = static_cast<float>(kTwoPi);
      return azimuth_rad - two_pi * floorf(azimuth_rad / two_pi);
    }

    // Periodic cubic in azimuth. A Bragg direction's spectrum has a kink at one node, where it
    // looks at waves traveling against the wind (dphi = pi). The two intervals next to that node
    // use the four nodes on their own side, so the kink stays at a stencil end.
    CURF_HOST_DEVICE inline CubicStencil azimuth_stencil(int count,
                                                         float azimuth_rad,
                                                         int kink_node) {
      const float position = wrapped_azimuth_rad(azimuth_rad) / static_cast<float>(kTwoPi / count);
      const float whole = floorf(position);
      const float fraction = position - whole;
      const int interval = positive_modulo(static_cast<int>(whole), count);
      int first = interval - 1;
      float u = fraction;
      if (interval == kink_node) {
        first = kink_node;
        u = fraction - 1.0f;
      } else if (positive_modulo(interval + 1, count) == kink_node) {
        first = kink_node - 3;
        u = fraction + 1.0f;
      }
      CubicStencil stencil;
      cubic_weights(u, stencil.weights);
      for (int node = 0; node < 4; ++node)
        stencil.nodes[node] = positive_modulo(first + node, count);
      return stencil;
    }

    // Linear in incidence over the intervals from first_interval on; positions below it
    // extrapolate from that interval.
    CURF_HOST_DEVICE inline LinearStencil linear_incidence_stencil(int count,
                                                                   float incidence_rad,
                                                                   int first_interval) {
      const float position = incidence_rad / incidence_step_rad(count);
      int interval = static_cast<int>(floorf(position));
      interval = interval > count - 2 ? count - 2 : interval;
      interval = interval < first_interval ? first_interval : interval;
      const float fraction = position - static_cast<float>(interval);
      return {{interval, interval + 1}, {1.0f - fraction, fraction}};
    }

    CURF_HOST_DEVICE inline LinearStencil linear_azimuth_stencil(int count, float azimuth_rad) {
      const float position = wrapped_azimuth_rad(azimuth_rad) / static_cast<float>(kTwoPi / count);
      const float whole = floorf(position);
      const float fraction = position - whole;
      const int node = positive_modulo(static_cast<int>(whole), count);
      return {{node, positive_modulo(node + 1, count)}, {1.0f - fraction, fraction}};
    }

    CURF_HOST_DEVICE inline float interpolate(const float* plane,
                                              int incidence_count,
                                              const CubicStencil& incidence,
                                              const CubicStencil& azimuth) {
      float sum = 0.0f;
      for (int a = 0; a < 4; ++a) {
        const float* row = plane + static_cast<long long>(azimuth.nodes[a]) * incidence_count;
        float column = 0.0f;
        for (int i = 0; i < 4; ++i) column += incidence.weights[i] * row[incidence.nodes[i]];
        sum += azimuth.weights[a] * column;
      }
      return sum;
    }

    CURF_HOST_DEVICE inline float interpolate(const float* plane,
                                              int incidence_count,
                                              const LinearStencil& incidence,
                                              const LinearStencil& azimuth) {
      float sum = 0.0f;
      for (int a = 0; a < 2; ++a) {
        const float* row = plane + static_cast<long long>(azimuth.nodes[a]) * incidence_count;
        sum += azimuth.weights[a] * (incidence.weights[0] * row[incidence.nodes[0]] +
                                     incidence.weights[1] * row[incidence.nodes[1]]);
      }
      return sum;
    }

    // The bivariate Gaussian quasi-specular term |R(0)|^2 sec^4(theta) / (2 sqrt(det))
    // exp(-tan^2(theta) s_yy / (2 det)) with the look-frame slope covariance of the tilt band:
    // det = s_up s_cr is rotation invariant and s_yy = s_up sin^2 + s_cr cos^2 is the
    // cross-look variance. On the wind axes it is KHCC eq. (8).
    CURF_HOST_DEVICE inline float specular(const SurfaceParameters& surface,
                                           float incidence_rad,
                                           float azimuth_rad) {
      const auto up = static_cast<float>(surface.tilt_up_slope_variance);
      const auto cross = static_cast<float>(surface.tilt_cross_slope_variance);
      const float determinant = up * cross;
      if (!(determinant > 0.0f)) return 0.0f;
      const float c = cosf(azimuth_rad);
      const float s = sinf(azimuth_rad);
      const float cross_look = up * s * s + cross * c * c;
      const float cosine = cosf(incidence_rad);
      const float tangent = tanf(incidence_rad);
      return static_cast<float>(kSpecularReflectivity) / (cosine * cosine * cosine * cosine) /
             (2.0f * sqrtf(determinant)) *
             expf(-tangent * tangent * cross_look / (2.0f * determinant));
    }

    // sigma_wb = sigma_0wb(theta) (1 + M_wb theta_wb <cos>_Lambda cos phi_h) (KHCC eq. 55), with
    // sigma_0wb = (sec^4 exp(-tan^2 / s_wb^2) + eps_wb) / s_wb^2 (eq. 60) and
    // M_wb = d ln sigma_0wb / d theta.
    CURF_HOST_DEVICE inline float breaker(const SurfaceParameters& surface,
                                          float incidence_rad,
                                          float azimuth_rad) {
      const auto variance = static_cast<float>(kBreakerSlopeVariance);
      const float c = cosf(incidence_rad);
      const float t = tanf(incidence_rad);
      const float sec2 = 1.0f / (c * c);
      const float facets = sec2 * sec2 * expf(-t * t / variance);
      const float zone = (facets + static_cast<float>(kBreakerSideReflection)) / variance;
      const float slope = facets * (4.0f * t - 2.0f * t * sec2 / variance) / variance / zone;
      const auto tilt = static_cast<float>(kBreakerTilt_rad * surface.breaker_mean_cos);
      return zone * (1.0f + slope * tilt * cosf(azimuth_rad));
    }

    // The direction's tilt-averaged Bragg cross section, before the factor (1 - q).
    CURF_HOST_DEVICE inline float bragg(const TableView& view,
                                        float incidence_rad,
                                        float azimuth_rad,
                                        Pol pol,
                                        int direction) {
      const int count = view.incidence_count;
      const std::int64_t plane = static_cast<std::int64_t>(count) * view.azimuth_count;
      const int kink_node = direction == 0 ? 0 : view.azimuth_count / 2;
      const CubicStencil incidence = incidence_stencil(count, incidence_rad);
      const CubicStencil azimuth = azimuth_stencil(view.azimuth_count, azimuth_rad, kink_node);
      const std::int64_t offset = (direction * kPolCount + static_cast<int>(pol)) * plane;
      return interpolate(view.bragg + offset, count, incidence, azimuth);
    }

    // The C-band calibration factors of one node or look, from both polarizations' uniform ratio
    // G_p and the polarized part X_p and breaking term W_p of their physics means M_p = X_p + W_p
    // (index 0 HH, 1 VV). With T_p = G_p M_p, the dual co-polarized decomposition (Kudryavtsev et
    // al. 2013; Hansen et al. 2016 eq. 8) on the calibrated means gives the non-polarized part
    //   NP = T_VV - (T_VV - T_HH) / (1 - p_r),  p_r = X_HH / X_VV.
    // The node is decomposed where p_r < 1, NP >= 0 and, for both polarizations, W_p > 0,
    // X_p >= 0.1 M_p and T_p - NP >= 0.1 T_p: P_p = (T_p - NP) / X_p, the same for HH and VV, and
    // the breaking factor NP / W_p, so the calibrated breaking is NP. Otherwise both
    // polarizations fall back to the uniform ratio, P_p = breaking factor = G_p. Where
    // G_HH = G_VV = 1 both factors are 1. Either way P_p X_p + b_p W_p = T_p.
    struct CalibrationSplit {
      double polarized[kPolCount];
      double breaking[kPolCount];
      bool fallback;
    };

    CURF_HOST_DEVICE inline CalibrationSplit split_calibration(
        const double (&ratio)[kPolCount],
        const double (&polarized)[kPolCount],
        const double (&breaking)[kPolCount]) {
      CalibrationSplit split{{1.0, 1.0}, {1.0, 1.0}, false};
      if (ratio[0] == 1.0 && ratio[1] == 1.0) return split;

      const int hh = static_cast<int>(Pol::hh);
      const int vv = static_cast<int>(Pol::vv);
      double target[kPolCount];
      for (int pol = 0; pol < kPolCount; ++pol)
        target[pol] = ratio[pol] * (polarized[pol] + breaking[pol]);
      const double polarized_ratio = polarized[hh] / polarized[vv];
      const double non_polarized = target[vv] - (target[vv] - target[hh]) / (1.0 - polarized_ratio);
      bool decomposed = polarized_ratio < 1.0 && non_polarized >= 0.0;
      for (int pol = 0; pol < kPolCount; ++pol) {
        const double mean = polarized[pol] + breaking[pol];
        decomposed = decomposed && breaking[pol] > 0.0 &&
                     polarized[pol] >= kPolarizedShare * mean &&
                     target[pol] - non_polarized >= kPolarizedShare * target[pol];
      }

      split.fallback = !decomposed;
      for (int pol = 0; pol < kPolCount; ++pol) {
        split.polarized[pol] =
            decomposed ? (target[pol] - non_polarized) / polarized[pol] : ratio[pol];
        split.breaking[pol] = decomposed ? non_polarized / breaking[pol] : ratio[pol];
      }
      return split;
    }

    // The X-band calibration factors of one node or look, with breaking calibrated at C band.
    // XMOD2 VV calibrates both polarizations: ratio holds G_VV for both. carried is C band's
    // breaking factor at the same wind and look, so the non-polarized part is NP = carried W_VV.
    // The node is decomposed where W_VV > 0, X_VV >= 0.1 M_VV and T_VV - NP >= 0.1 T_VV: one
    // polarized factor P = (T_VV - NP) / X_VV, the same for HH and VV, calibrates VV to XMOD2 and
    // keeps the two-scale Bragg ratio, the breaking factor is carried, and HH is a prediction.
    // Otherwise both polarizations fall back to P = breaking factor = G_VV, so HH / VV is the
    // physics ratio. Where G_VV = 1 (carried = 1 there) both factors are 1.
    CURF_HOST_DEVICE inline CalibrationSplit split_carried_calibration(
        const double (&ratio)[kPolCount],
        const double (&polarized)[kPolCount],
        const double (&breaking)[kPolCount],
        double carried) {
      CalibrationSplit split{{1.0, 1.0}, {1.0, 1.0}, false};
      const int vv = static_cast<int>(Pol::vv);
      if (ratio[vv] == 1.0) return split;

      const double mean = polarized[vv] + breaking[vv];
      const double target = ratio[vv] * mean;
      const double non_polarized = carried * breaking[vv];
      const bool decomposed = breaking[vv] > 0.0 && polarized[vv] >= kPolarizedShare * mean &&
                              target - non_polarized >= kPolarizedShare * target;

      split.fallback = !decomposed;
      const double polarized_factor =
          decomposed ? (target - non_polarized) / polarized[vv] : ratio[vv];
      const double breaking_factor = decomposed ? carried : ratio[vv];
      for (int pol = 0; pol < kPolCount; ++pol) {
        split.polarized[pol] = polarized_factor;
        split.breaking[pol] = breaking_factor;
      }
      return split;
    }

    // The blend weight of the uniform ratio's log at incidence theta (rad) for a box starting at
    // low_deg: w = t^2 (3 - 2 t), t = (theta - 10 deg) / (theta_lo - 10 deg) clamped to [0, 1].
    // The calibration is the physics alone (w = 0) at and below 10 deg.
    CURF_HOST_DEVICE inline double blend_weight(double theta, double low_deg) {
      const double blend_start = kSpecularBlendIncidence_deg * kDegree_rad;
      const double low_rad = low_deg * kDegree_rad;
      const double t = fmin(fmax((theta - blend_start) / (low_rad - blend_start), 0.0), 1.0);
      return t * t * (3.0 - 2.0 * t);
    }

    // b^w, exactly b at w = 1 and 1 at w = 0: a breaking factor blended toward the physics alone.
    CURF_HOST_DEVICE inline double blended_factor(double factor, double weight) {
      if (weight == 0.0) return 1.0;
      return weight == 1.0 ? factor : ::exp(weight * ::log(factor));
    }

    // The split inputs at a look from the calibration planes (uniform ratio and polarized share
    // [pol], mean ratio): G_p, and X_p and W_p with M_VV = 1 and M_HH = r.
    CURF_HOST_DEVICE inline void look_terms(const float* uniform_ratio,
                                            const float* polarized_share,
                                            const float* mean_ratio_plane,
                                            int count,
                                            std::int64_t plane,
                                            const LinearStencil& incidence_stencil,
                                            const LinearStencil& azimuth_stencil,
                                            double (&ratio)[kPolCount],
                                            double (&polarized)[kPolCount],
                                            double (&breaking)[kPolCount]) {
      const double mean_ratio =
          interpolate(mean_ratio_plane, count, incidence_stencil, azimuth_stencil);
      for (int p = 0; p < kPolCount; ++p) {
        const double mean = p == static_cast<int>(Pol::hh) ? mean_ratio : 1.0;
        const double share =
            interpolate(polarized_share + p * plane, count, incidence_stencil, azimuth_stencil);
        ratio[p] =
            interpolate(uniform_ratio + p * plane, count, incidence_stencil, azimuth_stencil);
        polarized[p] = share * mean;
        breaking[p] = (1.0 - share) * mean;
      }
    }

    // |theta| held at the last node; NaN marks a non-finite input.
    CURF_HOST_DEVICE inline float table_incidence_rad(float incidence_rad) {
      const float magnitude = fabsf(incidence_rad);
      const auto last = static_cast<float>(kMaxIncidence_rad);
      return magnitude < last ? magnitude : last;
    }

    CURF_HOST_DEVICE inline float non_finite_marker(float incidence_rad, float azimuth_rad) {
      return (incidence_rad - incidence_rad) + (azimuth_rad - azimuth_rad);  // 0 or NaN
    }
  }  // namespace table_detail

  // The component's share of the physics sigma0 (linear) at local incidence |theta| (held at
  // 89 deg above it) and azimuth phi_h from the wind (any real value). NaN for non-finite input.
  CURF_HOST_DEVICE inline float sigma0(const TableView& view,
                                       float local_incidence_rad,
                                       float azimuth_rad,
                                       Pol pol,
                                       Component component) {
    const float marker = table_detail::non_finite_marker(local_incidence_rad, azimuth_rad);
    if (marker != 0.0f) return marker;

    const SurfaceParameters& surface = *view.parameters;
    const float incidence = table_detail::table_incidence_rad(local_incidence_rad);
    const auto q = static_cast<float>(surface.breaking_fraction);
    switch (component) {
      case Component::specular:
        return (1.0f - q) * table_detail::specular(surface, incidence, azimuth_rad);
      case Component::breaking:
        return q * table_detail::breaker(surface, incidence, azimuth_rad);
      default:
        return (1.0f - q) *
               table_detail::bragg(view, incidence, azimuth_rad, pol, static_cast<int>(component));
    }
  }

  // The calibration factors at the nominal incidence |theta| (held at 89 deg above it) and
  // azimuth phi_h. The factors depend on the physics means only through x_p = X_p / M_p and
  // r = M_HH / M_VV, so G_HH, G_VV, x_HH, x_VV and r are interpolated linearly and split at the
  // look with M_VV = 1, M_HH = r, X_p = x_p M_p and W_p = (1 - x_p) M_p by
  // table_detail::split_calibration. At X band the same is done with C band's carried planes for
  // C's VV breaking factor b_C (so its jump at C's fallback contour falls at the look), and
  // table_detail::split_carried_calibration takes b_C^(w_C), w_C C's blend weight at the look.
  // Where every enclosing node has G_HH = G_VV = 1 both factors are 1. NaN for non-finite input.
  CURF_HOST_DEVICE inline CalibrationFactors calibration(const TableView& view,
                                                         float nominal_incidence_rad,
                                                         float nominal_azimuth_rad,
                                                         Pol pol) {
    const float marker =
        table_detail::non_finite_marker(nominal_incidence_rad, nominal_azimuth_rad);
    if (marker != 0.0f) return {marker, marker};

    const int count = view.incidence_count;
    const std::int64_t plane = static_cast<std::int64_t>(count) * view.azimuth_count;
    const float incidence = table_detail::table_incidence_rad(nominal_incidence_rad);
    const table_detail::LinearStencil incidence_stencil =
        table_detail::linear_incidence_stencil(count, incidence, 0);
    const table_detail::LinearStencil azimuth_stencil =
        table_detail::linear_azimuth_stencil(view.azimuth_count, nominal_azimuth_rad);
    bool unit = true;
    for (int p = 0; p < kPolCount; ++p) {
      for (int a = 0; a < 2; ++a) {
        const float* row = view.uniform_ratio + p * plane +
                           static_cast<std::int64_t>(azimuth_stencil.nodes[a]) * count;
        unit = unit && row[incidence_stencil.nodes[0]] == 1.0f &&
               row[incidence_stencil.nodes[1]] == 1.0f;
      }
    }
    if (unit) return {1.0f, 1.0f};

    double ratio[kPolCount];
    double polarized[kPolCount];
    double breaking[kPolCount];
    table_detail::look_terms(view.uniform_ratio,
                             view.polarized_share,
                             view.mean_ratio,
                             count,
                             plane,
                             incidence_stencil,
                             azimuth_stencil,
                             ratio,
                             polarized,
                             breaking);
    table_detail::CalibrationSplit split{};
    if (view.carried_uniform_ratio == nullptr) {
      split = table_detail::split_calibration(ratio, polarized, breaking);
    } else {
      double factor = 1.0;
      const double weight = table_detail::blend_weight(incidence, view.carried_incidence_low_deg);
      if (weight != 0.0) {
        double carried_ratio[kPolCount];
        double carried_polarized[kPolCount];
        double carried_breaking[kPolCount];
        table_detail::look_terms(view.carried_uniform_ratio,
                                 view.carried_polarized_share,
                                 view.carried_mean_ratio,
                                 count,
                                 plane,
                                 incidence_stencil,
                                 azimuth_stencil,
                                 carried_ratio,
                                 carried_polarized,
                                 carried_breaking);
        const double carried_factor =
            table_detail::split_calibration(carried_ratio, carried_polarized, carried_breaking)
                .breaking[static_cast<int>(Pol::vv)];
        factor = table_detail::blended_factor(carried_factor, weight);
      }
      split = table_detail::split_carried_calibration(ratio, polarized, breaking, factor);
    }
    const int index = static_cast<int>(pol);
    return {static_cast<float>(split.polarized[index]), static_cast<float>(split.breaking[index])};
  }

  // q, the fraction of the surface covered by breaker zones.
  CURF_HOST_DEVICE inline float breaking_fraction(const TableView& view) {
    return static_cast<float>(view.parameters->breaking_fraction);
  }

  namespace table_detail {
    // The patch's wake fields clamped to E >= 0, beta in [0, beta_max], f in [0, 1]; NaN -> 0.
    CURF_HOST_DEVICE inline PatchSurface clamped(const PatchSurface& surface) {
      const auto bubble_cap = static_cast<float>(sea_surface::kBubbleVoidFractionMax);
      PatchSurface out;
      out.elasticity_n_m = surface.elasticity_n_m > 0.0f ? surface.elasticity_n_m : 0.0f;
      out.bubble_fraction =
          surface.bubble_fraction > 0.0f
              ? (surface.bubble_fraction < bubble_cap ? surface.bubble_fraction : bubble_cap)
              : 0.0f;
      out.foam_coverage = surface.foam_coverage > 0.0f
                              ? (surface.foam_coverage < 1.0f ? surface.foam_coverage : 1.0f)
                              : 0.0f;
      return out;
    }

    CURF_HOST_DEVICE inline bool clean(const PatchSurface& clamped_surface) {
      return clamped_surface.elasticity_n_m == 0.0f && clamped_surface.bubble_fraction == 0.0f &&
             clamped_surface.foam_coverage == 0.0f;
    }

    // The interpolation weight of E on the axis interval [low, high]: linear in E on the first
    // interval (low = 0), linear in ln E on the others.
    CURF_HOST_DEVICE inline double elasticity_weight(double low, double high, double modulus) {
      if (low == 0.0) return modulus / high;
      return (::log(modulus) - ::log(low)) / (::log(high) - ::log(low));
    }

    // (1 - w) A + w B of the members the film changes; the others are node 0's (clean).
    CURF_HOST_DEVICE inline SurfaceParameters interpolate_parameters(const SurfaceParameters& clean,
                                                                     const SurfaceParameters& low,
                                                                     const SurfaceParameters& high,
                                                                     double weight) {
      SurfaceParameters out = clean;
      const double keep = 1.0 - weight;
      out.tilt_up_slope_variance =
          keep * low.tilt_up_slope_variance + weight * high.tilt_up_slope_variance;
      out.tilt_cross_slope_variance =
          keep * low.tilt_cross_slope_variance + weight * high.tilt_cross_slope_variance;
      out.breaking_fraction = keep * low.breaking_fraction + weight * high.breaking_fraction;
      out.breaker_mean_cos = keep * low.breaker_mean_cos + weight * high.breaker_mean_cos;
      return out;
    }

    // q_p = 1 - (1 - q_a)(1 - f): ambient breaking and foam cover the surface independently;
    // q_a when f = 0.
    CURF_HOST_DEVICE inline double combined_coverage(double ambient, float foam_coverage) {
      if (foam_coverage == 0.0f) return ambient;
      return 1.0 - (1.0 - ambient) * (1.0 - static_cast<double>(foam_coverage));
    }

    // The breakers' parameters with foam: foam carries no wind-aligned crest tilt, so <cos> is
    // q_a <cos> / q_p (stern foam follows the ship, not the wind); unchanged without foam.
    CURF_HOST_DEVICE inline SurfaceParameters foam_breakers(const SurfaceParameters& surface,
                                                            float foam_coverage) {
      if (foam_coverage == 0.0f) return surface;
      SurfaceParameters out = surface;
      const double coverage = combined_coverage(surface.breaking_fraction, foam_coverage);
      out.breaker_mean_cos =
          coverage > 0.0 ? surface.breaking_fraction * surface.breaker_mean_cos / coverage : 0.0;
      return out;
    }

    CURF_HOST_DEVICE inline sea_surface::KhccSpectrum spectrum(const TableView& view,
                                                               double elasticity_n_m) {
      const SurfaceParameters& clean = view.parameters[0];
      return {{clean.friction_velocity_mps, clean.roughness_length_m},
              view.transition,
              elasticity_n_m,
              view.breaking_source};
    }

    // P(t) = |G_p(t)|^2 B(2 k_r sin t, phi_d) / sin^4 t for sin t >= 1/8 and cos t > 0, else 0,
    // for both polarizations (eps = 81 coefficients). A facet tilted past grazing (cos t <= 0)
    // faces away from the radar and returns nothing, as in the clean table's tilt average.
    CURF_HOST_DEVICE inline void bragg_point(const sea_surface::KhccSpectrum& spectrum,
                                             double radar_wavenumber_rad_m,
                                             double incidence_rad,
                                             double wave_direction_rad,
                                             double (&out)[kPolCount]) {
      const double sine = ::sin(incidence_rad);
      const double cosine = ::cos(incidence_rad);
      if (!(sine >= kBraggCutoffSine) || !(cosine > 0.0)) {
        out[0] = 0.0;
        out[1] = 0.0;
        return;
      }
      const double sine2 = sine * sine;
      const double scale =
          spectrum.saturation(2.0 * radar_wavenumber_rad_m * sine, wave_direction_rad) /
          (sine2 * sine2);
      out[static_cast<int>(Pol::hh)] = hh_coefficient(cosine) * scale;
      out[static_cast<int>(Pol::vv)] = vv_coefficient(cosine, sine2) * scale;
    }

    // The two-point Bragg damping of one direction for both polarizations, the film's B_K in
    // closed form at the tilted Bragg wavenumbers:
    //   rho = [P_E(theta + s_E) + P_E(theta - s_E)] / [P_0(theta + s_0) + P_0(theta - s_0)],
    // s^2 = up cos^2 phi_h + cross sin^2 phi_h of the damped state (s_E) and of node 0 (s_0),
    // phi_d = phi_h + pi toward the radar and phi_h away; 0 where the clean sum is 0. FP64.
    CURF_HOST_DEVICE inline void bragg_damping_ratios(const TableView& view,
                                                      const SurfaceParameters& damped,
                                                      double elasticity_n_m,
                                                      double incidence_rad,
                                                      double azimuth_rad,
                                                      int direction,
                                                      double (&out)[kPolCount]) {
      const SurfaceParameters& clean = view.parameters[0];
      const double c = ::cos(azimuth_rad);
      const double s = ::sin(azimuth_rad);
      const double c2 = c * c;
      const double s2 = s * s;
      const double damped_slope =
          ::sqrt(damped.tilt_up_slope_variance * c2 + damped.tilt_cross_slope_variance * s2);
      const double clean_slope =
          ::sqrt(clean.tilt_up_slope_variance * c2 + clean.tilt_cross_slope_variance * s2);
      const double wave_direction = direction == 0 ? azimuth_rad + curf::kPi : azimuth_rad;
      const sea_surface::KhccSpectrum clean_spectrum = spectrum(view, 0.0);
      const sea_surface::KhccSpectrum damped_spectrum = spectrum(view, elasticity_n_m);
      const double k_radar = view.radar_wavenumber_rad_m;
      double clean_plus[kPolCount], clean_minus[kPolCount];
      double damped_plus[kPolCount], damped_minus[kPolCount];
      bragg_point(clean_spectrum, k_radar, incidence_rad + clean_slope, wave_direction, clean_plus);
      bragg_point(clean_spectrum,
                  k_radar,
                  incidence_rad - clean_slope,
                  wave_direction,
                  clean_minus);
      bragg_point(damped_spectrum,
                  k_radar,
                  incidence_rad + damped_slope,
                  wave_direction,
                  damped_plus);
      bragg_point(damped_spectrum,
                  k_radar,
                  incidence_rad - damped_slope,
                  wave_direction,
                  damped_minus);
      for (int pol = 0; pol < kPolCount; ++pol) {
        const double denominator = clean_plus[pol] + clean_minus[pol];
        out[pol] = denominator > 0.0 ? (damped_plus[pol] + damped_minus[pol]) / denominator : 0.0;
      }
    }

    CURF_HOST_DEVICE inline c128 water_permittivity(const TableView& view) {
      return {view.water_permittivity[0], view.water_permittivity[1]};
    }

    // The breaker section sigma_wb at the look with the patch's film, bubbles and foam:
    // sigma_wb(P') F_r(beta), the per-breaker part of the breaking component.
    CURF_HOST_DEVICE inline float breaker_section(const TableView& view,
                                                  const SurfaceParameters& surface,
                                                  const PatchSurface& clamped_surface,
                                                  float incidence_rad,
                                                  float azimuth_rad) {
      const double reflectivity =
          sea_surface::bubble_reflectivity_factor(water_permittivity(view),
                                                  clamped_surface.bubble_fraction);
      return static_cast<float>(
          static_cast<double>(breaker(foam_breakers(surface, clamped_surface.foam_coverage),
                                      incidence_rad,
                                      azimuth_rad)) *
          reflectivity);
    }

    // Both polarizations of one Bragg direction of the per-patch composite:
    // (1 - q_p) bragg_d(clean table) rho_d F_b(theta_l; beta), at table incidence.
    CURF_HOST_DEVICE inline void patch_bragg(const TableView& view,
                                             const SurfaceParameters& surface,
                                             const PatchSurface& clamped_surface,
                                             float incidence_rad,
                                             float azimuth_rad,
                                             int direction,
                                             float (&out)[kPolCount]) {
      const double coverage =
          combined_coverage(surface.breaking_fraction, clamped_surface.foam_coverage);
      double ratio[kPolCount] = {1.0, 1.0};
      if (clamped_surface.elasticity_n_m > 0.0f)
        bragg_damping_ratios(view,
                             surface,
                             clamped_surface.elasticity_n_m,
                             incidence_rad,
                             azimuth_rad,
                             direction,
                             ratio);
      const c128 water = water_permittivity(view);
      for (int pol = 0; pol < kPolCount; ++pol) {
        const double bubbles = sea_surface::bubble_bragg_factor(incidence_rad,
                                                                water,
                                                                clamped_surface.bubble_fraction,
                                                                pol == static_cast<int>(Pol::vv));
        out[pol] = static_cast<float>(
            (1.0 - coverage) *
            static_cast<double>(
                bragg(view, incidence_rad, azimuth_rad, static_cast<Pol>(pol), direction)) *
            ratio[pol] * bubbles);
      }
    }

    // One component of the per-patch composite with the patch's parameters
    // P = surface_parameters(E), for a clamped surface that is not clean, at table incidence:
    //   Bragg_d  = (1 - q_p) bragg_d(clean table) rho_d F_b(theta_l; beta),
    //   specular = (1 - q_p) specular(P) F_r(beta),
    //   breaking = q_p breaker(P') F_r(beta).
    CURF_HOST_DEVICE inline float patch_component(const TableView& view,
                                                  const SurfaceParameters& surface,
                                                  const PatchSurface& clamped_surface,
                                                  float incidence_rad,
                                                  float azimuth_rad,
                                                  Pol pol,
                                                  Component component) {
      const double coverage =
          combined_coverage(surface.breaking_fraction, clamped_surface.foam_coverage);
      const double beta = clamped_surface.bubble_fraction;
      const c128 water = water_permittivity(view);
      switch (component) {
        case Component::specular:
          return static_cast<float>(
              (1.0 - coverage) *
              static_cast<double>(specular(surface, incidence_rad, azimuth_rad)) *
              sea_surface::bubble_reflectivity_factor(water, beta));
        case Component::breaking:
          return static_cast<float>(
              coverage *
              static_cast<double>(
                  breaker_section(view, surface, clamped_surface, incidence_rad, azimuth_rad)));
        default: {
          float bragg_sections[kPolCount];
          patch_bragg(view,
                      surface,
                      clamped_surface,
                      incidence_rad,
                      azimuth_rad,
                      static_cast<int>(component),
                      bragg_sections);
          return bragg_sections[static_cast<int>(pol)];
        }
      }
    }
  }  // namespace table_detail

  // The patch tables' parameters at film elasticity |E| (N/m): node 0 bitwise for E <= 0, NaN
  // members for NaN, linear in E on [0, n_1], (1 - w) A + w B with w linear in ln E between the
  // later nodes (a node returns its values exactly), held above the last node. Interpolated: the
  // tilt variances, q and <cos>; the rest are node 0's.
  CURF_HOST_DEVICE inline SurfaceParameters surface_parameters(const TableView& view,
                                                               float elasticity_n_m) {
    const SurfaceParameters& clean = view.parameters[0];
    if (elasticity_n_m <= 0.0f) return clean;
    if (elasticity_n_m != elasticity_n_m) {
      SurfaceParameters out = clean;
      const auto nan = static_cast<double>(elasticity_n_m);
      out.tilt_up_slope_variance = nan;
      out.tilt_cross_slope_variance = nan;
      out.breaking_fraction = nan;
      out.breaker_mean_cos = nan;
      return out;
    }
    const int count = view.elasticity_count;
    const double* nodes = view.elasticity_nodes_n_m;
    const double modulus = elasticity_n_m;
    if (count <= 1) return clean;
    if (modulus >= nodes[count - 1]) return view.parameters[count - 1];
    int low = 0;  // nodes[low] <= E < nodes[high]
    int high = count - 1;
    while (high - low > 1) {
      const int middle = (low + high) / 2;
      if (nodes[middle] <= modulus)
        low = middle;
      else
        high = middle;
    }
    return table_detail::interpolate_parameters(
        clean,
        view.parameters[low],
        view.parameters[high],
        table_detail::elasticity_weight(nodes[low], nodes[high], modulus));
  }

  // B_E(k, phi) / B_0(k, phi) of the KHCC spectrum with node 0's wind and the tables' transition
  // table: exactly 1 at E <= 0, 0 where B_0 = 0 and E > 0.
  CURF_HOST_DEVICE inline double bragg_spectrum_ratio(const TableView& view,
                                                      double k_rad_m,
                                                      double phi_rad,
                                                      float elasticity_n_m) {
    if (elasticity_n_m <= 0.0f) return 1.0;
    const double clean = table_detail::spectrum(view, 0.0).saturation(k_rad_m, phi_rad);
    if (!(clean > 0.0)) return 0.0;
    return table_detail::spectrum(view, elasticity_n_m).saturation(k_rad_m, phi_rad) / clean;
  }

  // The two-point Bragg damping rho_d of a Bragg component at local incidence theta_l and
  // azimuth phi_h (table_detail::bragg_damping_ratios); exactly 1 at E <= 0 and for the
  // components that are not Bragg.
  CURF_HOST_DEVICE inline double bragg_damping(const TableView& view,
                                               float local_incidence_rad,
                                               float azimuth_rad,
                                               Pol pol,
                                               Component bragg_direction,
                                               float elasticity_n_m) {
    if (elasticity_n_m <= 0.0f ||
        (bragg_direction != Component::bragg_toward && bragg_direction != Component::bragg_away))
      return 1.0;
    double ratio[kPolCount];
    table_detail::bragg_damping_ratios(view,
                                       surface_parameters(view, elasticity_n_m),
                                       elasticity_n_m,
                                       local_incidence_rad,
                                       azimuth_rad,
                                       static_cast<int>(bragg_direction),
                                       ratio);
    return ratio[static_cast<int>(pol)];
  }

  // The component's share of the physics sigma0 of a patch with film, bubbles and foam.
  // With E = beta = f = 0 (after clamping) it is the clean overload's value bitwise.
  CURF_HOST_DEVICE inline float sigma0(const TableView& view,
                                       float local_incidence_rad,
                                       float azimuth_rad,
                                       Pol pol,
                                       Component component,
                                       const PatchSurface& surface) {
    const PatchSurface patch = table_detail::clamped(surface);
    if (table_detail::clean(patch))
      return sigma0(view, local_incidence_rad, azimuth_rad, pol, component);
    const float marker = table_detail::non_finite_marker(local_incidence_rad, azimuth_rad);
    if (marker != 0.0f) return marker;
    return table_detail::patch_component(view,
                                         surface_parameters(view, patch.elasticity_n_m),
                                         patch,
                                         table_detail::table_incidence_rad(local_incidence_rad),
                                         azimuth_rad,
                                         pol,
                                         component);
  }

  // q_p = 1 - (1 - q(E))(1 - f) of a patch, exactly 1 at f = 1; the clean overload's value
  // bitwise when E = beta = f = 0.
  CURF_HOST_DEVICE inline float breaking_fraction(const TableView& view,
                                                  const PatchSurface& surface) {
    const PatchSurface patch = table_detail::clamped(surface);
    if (table_detail::clean(patch)) return breaking_fraction(view);
    return static_cast<float>(table_detail::combined_coverage(
        surface_parameters(view, patch.elasticity_n_m).breaking_fraction,
        patch.foam_coverage));
  }

  // The relaxation coefficients of a Bragg component at k_B = 2 k_r sin(theta_l), not tilt
  // averaged; {0, 0} for the other components and below the Bragg band (sin theta_l < 1/8).
  // Both are smooth wherever B > 0, which the breaking source keeps through most sign changes of
  // beta_nu; at the lowest winds B can still leave 0 inside the band (a sign change with no source
  // yet, or the source's onset at ten times one), where linear interpolation errs within one cell
  // while the Bragg term itself goes to 0. They are interpolated linearly in incidence and azimuth
  // from the nodes inside the band
  // (extrapolated from its first interval between the cutoff and the first node).
  CURF_HOST_DEVICE inline ModulationCoefficients modulation(const TableView& view,
                                                            float local_incidence_rad,
                                                            float azimuth_rad,
                                                            Component bragg_component) {
    if (bragg_component != Component::bragg_toward && bragg_component != Component::bragg_away)
      return {0.0f, 0.0f};
    const float marker = table_detail::non_finite_marker(local_incidence_rad, azimuth_rad);
    if (marker != 0.0f) return {marker, marker};
    const float incidence = table_detail::table_incidence_rad(local_incidence_rad);
    const float cutoff = asinf(static_cast<float>(kBraggCutoffSine));
    if (incidence < cutoff) return {0.0f, 0.0f};

    const int count = view.incidence_count;
    const float step = table_detail::incidence_step_rad(count);
    const int first = static_cast<int>(ceilf(cutoff / step));
    const table_detail::LinearStencil incidence_stencil =
        table_detail::linear_incidence_stencil(count, incidence, first);
    const table_detail::LinearStencil azimuth_stencil =
        table_detail::linear_azimuth_stencil(view.azimuth_count, azimuth_rad);
    const std::int64_t offset =
        static_cast<int>(bragg_component) * static_cast<std::int64_t>(count) * view.azimuth_count;
    return {table_detail::interpolate(view.relaxation_rate_per_s + offset,
                                      count,
                                      incidence_stencil,
                                      azimuth_stencil),
            table_detail::interpolate(view.forcing + offset,
                                      count,
                                      incidence_stencil,
                                      azimuth_stencil)};
  }
}  // namespace curf::sea_clutter

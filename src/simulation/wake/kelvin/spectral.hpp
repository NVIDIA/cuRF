// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Spectral accumulation of the Kelvin memory integral: each band level
 * of a vessel is a periodic water-frame grid whose wavenumbers |k| lie in the level's band.
 * With b_n(k) = dt_n U_n H(|k|, k.e_n; l_n) exp(-i k.xi_n) for history step n,
 *
 *   P+(k) = sum b_n exp(+i omega tau_n),  P-(k) = sum b_n exp(-i omega tau_n),  Q(k) = sum b_n
 *   A_c = (exp(i omega t) P- + exp(-i omega t) P+) / 2 = sum b_n cos(omega (t - tau_n))
 *   A_s = (exp(i omega t) P- - exp(-i omega t) P+) / 2i = sum b_n sin(omega (t - tau_n))
 *
 * and the memory-integral fields become, per mode and times dk_x dk_y / pi:
 * eta = -A_c; slope = i k eta; phi = (omega / |k|) A_s; (u, v) = i k phi;
 * w = -U H exp(-i k.xi) at t (the Rankine term of the current source) + omega A_s;
 * D = (i k / |k|)(Q - A_c); dD_i/dx_j = i k_j D_i; divergence = -|k| omega A_s.
 * The fields are synthesized on an oversampled grid by an inverse FFT of the deconvolved
 * spectrum and read at the points with the exponential-of-semicircle kernel (a type-2 NUFFT).
 * Each step's sum terms carry sinc((+-omega - k.V) dt / 2) (sinc(k.V dt / 2) for Q), the exact
 * time integral over the step of a source moving uniformly at its water-frame velocity V.
 * P+ and Q of the steps before the run are accumulated once at reservation, in FP64; sample()
 * adds the run's steps up to each time on the device. Phases are reduced in FP64.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <curf/core/types.hpp>

#include "kelvin/kochin.hpp"
#include "model/wake_producer.hpp"

namespace curf::wake::kelvin {

  using ValueSlot = WakeValue;

  // Field pairs synthesized together as one complex FFT (first + i second).
  enum FieldPair : std::int32_t {
    kPairElevationW,
    kPairSlope,
    kPairVelocity,
    kPairDisplacement,
    kPairStrainDiagonal,
    kPairStrainDivergence,
  };
  inline constexpr int kFieldPairs = 6;
  inline constexpr ValueSlot kPairSlots[kFieldPairs][2] = {
      {kValueElevation, kValueVelocityW},
      {kValueSlopeX, kValueSlopeY},
      {kValueVelocityU, kValueVelocityV},
      {kValueDisplacementX, kValueDisplacementY},
      {kValueStrainXX, kValueStrainYY},
      {kValueStrainXY, kValueDivergence}};

  // The exponential-of-semicircle interpolation kernel: width in fine-grid points and shape.
  inline constexpr int kKernelWidth = 8;
  inline constexpr double kKernelBeta = 2.30 * kKernelWidth;
  inline constexpr int kOversampling = 2;

  // One history step of a level: center tau (s after the time origin), the ship origin in the
  // water frame relative to the level's box origin, its water-frame velocity, heading, dt U and
  // the closure length. Each step's emission is integrated exactly for a source moving
  // uniformly through the step: the factor sinc(a dt / 2) for the phase rate a of each sum.
  struct HistoryStep {
    double tau_s;
    double x_m;
    double y_m;
    float cos_heading;
    float sin_heading;
    float weight_speed;  // dt U; 0 when U <= 0
    float closure_m;
    float width_s;  // dt
    float velocity_x_mps;
    float velocity_y_mps;
    float unused = 0.0f;
  };

  // A track node in the scene frame (heading unwrapped), times after the time origin.
  struct PoseNode {
    double time_s;
    double x_m;
    double y_m;
    double velocity_x_mps;
    double velocity_y_mps;
    double heading_rad;
    double heading_rate_rad_s;
    double speed_mps;  // through the water
  };

  struct PoseTableView {
    const PoseNode* nodes = nullptr;
    std::int32_t count = 0;
    double first_s = 0.0;
    double spacing_s = 1.0;
  };

  // The time axis and water frame shared by the levels of one wake.
  struct WakeClock {
    double emission_start_s = 0.0;  // t_s after the time origin
    double emission_end_s = 0.0;    // t_last after the time origin
    double current_mps[2] = {0.0, 0.0};
  };

  // A band level of one vessel: the periodic box, its wavenumber grid and window, the fine
  // synthesis grid with its deconvolution factors, and the history steps.
  struct LevelView {
    std::int32_t modes_x = 0;  // M_x: k_x = i dk_x for |i| <= M_x
    std::int32_t modes_y = 0;
    double dk_x = 0.0;
    double dk_y = 0.0;
    float support_low = 0.0f;  // the window is nonzero on [support_low, support_high)
    float support_high = 0.0f;
    float lower_split = 0.0f;  // transition centers of the window; 0 when absent
    float upper_split = 0.0f;
    std::int32_t fine_x = 0;
    std::int32_t fine_y = 0;
    double spacing_x = 0.0;
    double spacing_y = 0.0;
    double origin_x = 0.0;  // water frame, m
    double origin_y = 0.0;
    const float* deconvolve_x = nullptr;  // [2 M_x + 1]
    const float* deconvolve_y = nullptr;
    const HistoryStep* steps = nullptr;
    std::int32_t step_count = 0;
    std::int32_t accumulated_steps = 0;  // steps [0, accumulated) are in P+ and Q
    double first_edge_s = 0.0;           // start of step 0 after the time origin
    double step_s = 0.0;
  };

  // The modes of a level's wavenumber rectangle, (2 M_x + 1)(2 M_y + 1).
  inline std::int64_t level_modes(std::int32_t modes_x, std::int32_t modes_y) {
    return static_cast<std::int64_t>(2 * modes_x + 1) * (2 * modes_y + 1);
  }

  // The spectrum of one time per mode: A_c, A_s, Q and the current source U H exp(-i k.xi).
  struct TimeSpectrum {
    float2 cosine;
    float2 sine;
    float2 total;
    float2 instant;
  };

  // The device inputs of one sample() call.
  struct PointQuery {
    const float* points_m = nullptr;  // N x 3, relative to the anchor
    const double* anchor_m = nullptr;
    const double* times_s = nullptr;  // M, after the call epoch
    const std::uint32_t* time_index = nullptr;
    std::int64_t point_count = 0;
    std::int32_t time_count = 0;
    double epoch_offset_s = 0.0;  // the call epoch after the time origin
    double region_min_m[2] = {0.0, 0.0};
    double region_max_m[2] = {0.0, 0.0};
  };

  // A frozen vessel's pose at the epoch.
  struct FrozenPose {
    double time_s = 0.0;
    double x_m = 0.0;
    double y_m = 0.0;
    double heading_rad = 0.0;
  };

  // Adds steps [first, last) of the level to P+ and Q (FP64) at reservation.
  Status accumulate_history(const LevelView& level,
                            const KochinTableView& table,
                            std::int32_t first,
                            std::int32_t last,
                            double2* plus,
                            double2* total,
                            cudaStream_t stream) noexcept;

  // The time spectrum at time `time_s` (device, after the time origin): steps from P+ and Q
  // up to min(t, t_last), the partial step, and the source at t. Zero before t_s.
  Status time_spectrum(const LevelView& level,
                       const KochinTableView& table,
                       const PoseTableView& poses,
                       const WakeClock& clock,
                       const double2* plus,
                       const double2* total,
                       const PointQuery& query,
                       std::int32_t time,
                       double fixed_time_s,
                       TimeSpectrum* spectrum,
                       cudaStream_t stream) noexcept;

  // Writes the pair's spectrum, windowed, cut at |k| < k_limit and deconvolved, into the
  // zeroed fine grid [fine_y][fine_x].
  Status scatter_pair(const LevelView& level,
                      const TimeSpectrum* spectrum,
                      FieldPair pair,
                      double k_limit_rad_m,
                      float2* fine,
                      cudaStream_t stream) noexcept;

  // Adds the pair read from the synthesized fine grid to values [N][slots] at the points
  // with time_index == time (per_pulse).
  Status interpolate_pair(const LevelView& level,
                          const WakeClock& clock,
                          const float2* fine,
                          FieldPair pair,
                          const PointQuery& query,
                          std::int32_t time,
                          float* values,
                          std::int32_t slots,
                          cudaStream_t stream) noexcept;

  // The same for a frozen vessel: every point read at its pose-moved position, vectors
  // rotated by the heading change since the epoch.
  Status interpolate_frozen_pair(const LevelView& level,
                                 const WakeClock& clock,
                                 const PoseTableView& poses,
                                 const FrozenPose& epoch_pose,
                                 const float2* fine,
                                 FieldPair pair,
                                 const PointQuery& query,
                                 float* values,
                                 std::int32_t slots,
                                 cudaStream_t stream) noexcept;

  // The deconvolution factor 2 / (w phi_hat(k w h / 2)) of mode k on a grid of spacing h.
  double deconvolution_factor(double k_rad_m, double spacing_m);

}  // namespace curf::wake::kelvin

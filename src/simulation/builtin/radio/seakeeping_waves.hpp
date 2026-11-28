// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The sea under a hull over a time grid, on the GPU, for
 * curf.simulation.platform.seakeeping: the wave-follower forcings, its steady response and the
 * RAO response.
 *
 * Wave j has wave vector k, frequency omega and amplitude c at the sea's wave epoch. At a
 * row with time t, waterplane center x_c, base velocity V and heading psi, its phase factor
 * is e = c exp(i(k.x_c - omega t)) and its encounter frequency w_e = omega - V.k, so the
 * phase contributes Re(-i w_e A e) to the rate of Re(A e). The RAO response adds
 * Re(dA/dt e) as heading and speed change. In body axes k_l = k.(cos psi, sin psi) and
 * k_t = k.(-sin psi, cos psi), a = k_l L/2 and b = k_t B/2. The weights W are the
 * least-squares plane of the waterplane rule applied to exp(i(a u + b v)) on the unit
 * rectangle or disk, times the Smith factors exp(-k T) (heave) and exp(-k T/2) (slopes):
 *   W_heave = mean, W_roll = slope_v / (B/2) (d eta / dy), W_pitch = -slope_u / (L/2).
 * Each block reduces one row over the waves in a fixed order, so results do not depend on
 * the grid.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>

namespace curf::scene::detail {

  // One wave as uploaded: wave vector, |k|, frequency and complex amplitude, FP64.
  struct SeaWave {
    double k_rad_m[2];
    double k_abs_rad_m;
    double omega_rad_s;
    double amplitude_m[2];  // real, imaginary
  };

  // One row of the time grid.
  struct HullRow {
    double time_s;           // seconds since the sea's wave epoch
    double center_m[2];      // waterplane center (the center of gravity), scene x and y
    double velocity_mps[2];  // base velocity, scene x and y
    double heading[2];       // cos and sin of the base heading
    double heading_rate_deg_s;
    double speed_rate_m_s2;  // rate of horizontal base speed
  };

  enum class WaterplaneShape : std::int32_t { rectangle, ellipse };

  // The waterplane rule: Gauss-Legendre nodes on [-1, 1] and their weights divided by
  // their sum, along the length then across the beam (device memory: length nodes, length
  // weights, beam nodes, beam weights). The rectangle is their product. The ellipse maps the
  // beam node v of length node u to sqrt(1 - u^2) v with weight w_u w_v sqrt(1 - u^2), and
  // weight_sum normalizes it. The second moments sum w u^2 / sum w over the rule's own nodes
  // make the slopes the rule's least-squares fit (host values).
  struct WaterplaneRule {
    WaterplaneShape shape;
    std::int32_t length_count, beam_count;
    const double* nodes;
    double half_length_m, half_beam_m, draft_m;
    double weight_sum;            // the ellipse's sum of w_u w_v sqrt(1 - u^2); 1 otherwise
    double length_second_moment;  // u^2 along the length
    double beam_second_moment;    // v^2 across the beam
  };

  // Heave, roll and pitch natural frequencies and damping ratios and the heave added-mass
  // fraction alpha of the steady transfer functions
  //   H_heave = (w^2 - alpha w_e^2 - 2i z w w_e) / (w^2 - w_e^2 - 2i z w w_e),
  //   H_angle = w^2 / (w^2 - w_e^2 - 2i z w w_e).
  struct HullModes {
    double omega_rad_s[3];
    double damping[3];
    double added_mass_fraction;
  };

  // An RAO table in the exp(-i omega t) convention: values [6][speed][heading][frequency]
  // as (real, imaginary), DOFs surge, sway, heave, roll, pitch, yaw. Above the highest
  // frequency the RAO is 0; below the lowest it is held. Frequency and speed are
  // interpolated linearly, speed held at the ends; heading linearly and periodically, with
  // the relative heading wrapped into [heading_deg[0], heading_deg[0] + 360).
  struct RaoTableView {
    const double* frequency_rad_s;
    const double* heading_deg;
    const double* speed_mps;
    const double* values;
    std::int32_t frequency_count, heading_count, speed_count;
  };

  enum class HullResponse : std::int32_t {
    forcing,  // 3 channels: the wave-follower forcings W e
    steady,   // 3 channels: the steady wave-follower response H W e
    rao,      // 6 channels: the RAO response RAO e
  };

  inline constexpr int response_channels(HullResponse response) noexcept {
    return response == HullResponse::rao ? 6 : 3;
  }

  // out [row_count, 2 * channels]: per row, Re(sum A e) of every channel, then the rates
  // Re(sum -i w_e A e), plus the change of A for RAO. Waves whose encounter frequency
  // exceeds nyquist_rad_s (pi / step) are
  // left out. The rule is read for forcing and steady, the modes for steady and the table for
  // rao. With fixed_coefficients (device scratch of 2 * channels doubles per wave) the
  // coefficients A are computed once from rows[0], for a course whose heading and velocity
  // do not change; otherwise at every row. On stream, one block per 8 rows (4 for rao) with
  // fixed coefficients, otherwise one block per row.
  Status launch_hull_response(HullResponse response,
                              const SeaWave* waves,
                              std::int64_t wave_count,
                              const HullRow* rows,
                              std::int64_t row_count,
                              const WaterplaneRule& rule,
                              const HullModes& modes,
                              const RaoTableView& table,
                              double nyquist_rad_s,
                              double* fixed_coefficients,
                              double* out,
                              cudaStream_t stream) noexcept;

}  // namespace curf::scene::detail

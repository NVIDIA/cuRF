// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The block kernels of curf.sea_clutter.ocean (patch_kernels.cu), launched on the
 * caller's stream in this order: block times and breaker slots; then either the sample points
 * and one sea sample() of every row and slot start (exact sampling) or, per group of rows, the
 * missing knots' times, one sample() per missing knot and the interpolation; breaker
 * placement per slot, the patch carriers, then the breaker pool's padding. They read and write
 * only device memory, so a block can be captured in a CUDA graph.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/interfaces.hpp>

#include "physics/sigma0_tables.hpp"

namespace curf::sea_clutter {
  // The sea's columns per sample point, in EnvField bit order; the wind is read once at prepare.
  inline constexpr std::uint32_t kSampleFields = kEnvElevation | kEnvSlope | kEnvOrbitalVelocity |
                                                 kEnvDisplacement | kEnvJacobian |
                                                 kEnvVelocityDivergence;
  // The wake's fields, sampled when the sea provides them; their columns follow the
  // kColumnCount base columns in bit order. A missing field counts as 0.
  inline constexpr std::uint32_t kWakeFields =
      kEnvFilmElasticity | kEnvBubbleFraction | kEnvFoamCoverage;
  // The fields sampled only when the sea provides them: the wake's and the ambient sea's
  // slope, which places the breakers (without it, the slope places them). Their columns
  // follow the base columns in bit order.
  inline constexpr std::uint32_t kOptionalSampleFields = kWakeFields | kEnvAmbientSlope;
  inline constexpr int kColumnElevation = 0;
  inline constexpr int kColumnSlope = 1;         // 2 columns
  inline constexpr int kColumnVelocity = 3;      // 3 columns
  inline constexpr int kColumnDisplacement = 6;  // 2 columns
  inline constexpr int kColumnJacobian = 8;
  inline constexpr int kColumnDivergence = 9;
  inline constexpr int kColumnCount = 10;  // the base columns

  // The columns of one sample point: the base columns and the optional ones, -1 where absent.
  struct SampleColumns {
    std::int32_t count = kColumnCount;
    std::int32_t film = -1;
    std::int32_t bubbles = -1;
    std::int32_t foam = -1;
    std::int32_t ambient_slope = -1;  // the first of 2 columns
  };

  // The columns of the sample fields kSampleFields | (fields & kOptionalSampleFields).
  CURF_HOST_DEVICE inline SampleColumns sample_columns(std::uint32_t fields) {
    SampleColumns columns;
    if (fields & kEnvFilmElasticity) columns.film = columns.count++;
    if (fields & kEnvBubbleFraction) columns.bubbles = columns.count++;
    if (fields & kEnvFoamCoverage) columns.foam = columns.count++;
    if (fields & kEnvAmbientSlope) {
      columns.ambient_slope = columns.count;
      columns.count += 2;
    }
    return columns;
  }

  // The carriers of one patch, then the speckle components (the breaker uses the last).
  inline constexpr int kCarriersPerPatch = 3;
  inline constexpr int kSpeckleComponents = 4;

  inline constexpr double kJacobianFloor = 0.05;               // J_floor
  inline constexpr std::int64_t kBreakerSlot_ns = 1000000000;  // T_b = 1 s

  // A TX time, seconds since the block epoch, in GPS ns rounded to the nearest ns.
  CURF_HOST_DEVICE inline std::int64_t gps_time_ns(std::int64_t epoch_ns, double seconds) {
    return epoch_ns + llround(seconds * 1e9);
  }

  // The GPS breaker slot of a GPS time, rounded toward minus infinity, and its start. The
  // device places breakers by slot, and evaluate counts the block's distinct slots on the host,
  // with the same arithmetic.
  CURF_HOST_DEVICE inline std::int64_t breaker_slot(std::int64_t time_ns) {
    std::int64_t slot = time_ns / kBreakerSlot_ns;
    if (time_ns % kBreakerSlot_ns < 0) --slot;
    return slot;
  }

  CURF_HOST_DEVICE inline std::int64_t breaker_slot_start_ns(std::int64_t slot) {
    return slot * kBreakerSlot_ns;
  }
  // Below this resolved along-wind slope variance the breakers are placed uniformly (p = q).
  inline constexpr double kResolvedSlopeVarianceFloor = 1e-12;

  // Diagnostics counters (OceanMechanism::diagnostics_device).
  inline constexpr int kDroppedBreakers = 0;
  inline constexpr int kFoldedEvaluations = 1;
  inline constexpr int kClampedEvaluations = 2;
  inline constexpr int kEvaluations = 3;
  inline constexpr int kDiagnosticsCount = 4;

  // The per-patch state that persists across blocks, in pulse order.
  struct PatchState {
    float* speckle;                   // [patch][component] complex (re, im): the AR(1) z
    double* bragg_phase_rad;          // [patch][toward, away]
    double* modulation;               // [patch][toward, away]: b of the relaxation equation
    float* divergence;                // [patch]: D at the previous pulse
    std::int64_t* previous_ns;        // [1]: GPS time of the previous pulse
    std::int32_t* has_previous;       // [1]
    unsigned long long* diagnostics;  // [kDiagnosticsCount]
  };

  // The patch grid, relative to the mechanism's anchor.
  struct PatchGrid {
    std::int32_t nx;
    std::int32_t ny;
    std::int64_t patches;
    double spacing_m;
    double first_x_m;  // the center of patch 0
    double first_y_m;
  };

  // One block's workspace views and the block's TX rows (rows) and distinct slots (slots).
  struct BlockScratch {
    std::int32_t rows;
    std::int32_t slots;
    double* times;                // [rows + slots]: the sample's time table, s since the epoch
    std::int64_t* time_ns;        // [rows]: GPS ns of each row
    std::int64_t* row_slot;       // [rows]: GPS slot number of each row
    std::int32_t* first_in_slot;  // [rows]: 1 where no earlier row has the same slot
    std::int32_t* slot_of_row;    // [rows]: the slot's ordinal in the block
    std::int64_t* slot_number;    // [slots]: GPS slot number of each ordinal
    float* points;                // [(rows + slots) patches][3]; exact sampling only
    std::uint32_t* time_index;    // [(rows + slots) patches]; exact sampling only
    float* fields;                // [(rows + slots) patches][columns]
    std::int32_t* pool_index;     // [slots][patches]: breaker pool entry, or -1
    std::int32_t* slot_count;     // [slots]: breakers present per slot (before the pool cap)
    // [rows][patches]: 1 where a hull hides the patch, or null without hulls. A hidden
    // patch's carriers and breaker are written with amplitude 0; nothing else changes.
    const std::uint8_t* hull_hidden;
    std::int32_t columns;  // the fields' columns per point
  };

  // Byte offsets of a BlockScratch in a workspace, each 256-byte aligned. With sample_rows the
  // block samples the sea at its rows and slot starts (exact sampling, sea_time_step_s 0) and
  // holds their points and time indices; otherwise the fields come from the knots and the
  // points and time indices are empty.
  struct ScratchLayout {
    std::size_t times, time_ns, row_slot, first_in_slot, slot_of_row, slot_number, points,
        time_index, fields, pool_index, slot_count, bytes;
  };
  ScratchLayout scratch_layout(std::int64_t rows,
                               std::int64_t slots,
                               std::int64_t patches,
                               std::int32_t columns,
                               bool sample_rows) noexcept;
  BlockScratch carve_scratch(void* workspace,
                             const ScratchLayout& layout,
                             std::int32_t rows,
                             std::int32_t slots,
                             std::int32_t columns) noexcept;

  // Everything the patch kernel reads besides the block and the scratch.
  struct PatchConstants {
    PatchGrid grid;
    TableView tables;
    SampleColumns columns;
    double radar_wavenumber_rad_m;
    double wavelength_m;
    double wind_direction_rad;
    double wind_unit[2];
    double current_mps[2];
    std::int64_t current_epoch_ns;  // the drift's reference for the td carrier phase
    std::int64_t
        delay_epoch_ns;  // the drift's reference for the fd path correction (collection start)
    double anchor_m[3];  // the mechanism's anchor (region center, sea sampling), scene frame
    bool bragg, specular, breaking, modulation, speckle;
    // LOS variance of the unresolved bands is sin^2(theta) (along cos^2 + across sin^2)
    // + cos^2(theta) vertical, per orbital-velocity component.
    double unresolved_velocity_variance[3];
    double breaking_fraction;
    double breaker_speed_mps;        // u_b, along the wind
    double resolved_slope_variance;  // sigma_w^2
    double long_wave_frequency_sq;   // Omega^2 = g^2 (m_0 + m_1) / m_4, resolved band
    std::int32_t pool;
    std::int64_t carriers;  // per TX row
    std::uint64_t seed;
    std::uint64_t speckle_namespace;
    std::uint64_t breaker_namespace;
  };

  // The block's device inputs.
  struct BlockInputs {
    std::int64_t epoch_ns;
    const double* block_anchor;           // [3]
    const double* tx_time;                // [rows]
    const double* tx_position;            // [rows][3], relative to block_anchor
    const std::int64_t* transmission_id;  // [rows]
    const double* carrier_hz;             // [rows]
  };

  // Row times, slots and the sample's time table.
  Status launch_block_times(const BlockInputs& block,
                            const BlockScratch& scratch,
                            cudaStream_t stream) noexcept;

  // The grid points of every row and slot, relative to the anchor (exact sampling).
  Status launch_sample_points(const PatchGrid& grid,
                              const BlockScratch& scratch,
                              cudaStream_t stream) noexcept;

  // ---- Time-decimated sampling ----
  // The sea is sampled on the global knots t_k = k dt_s (GPS ns; dt_s divides 1 s) and each
  // row's columns are the 4-knot Lagrange cubic of the knots k-1..k+2 around its time,
  // t in [t_k, t_k+1), s = (t - t_k) / dt_s:
  //   w_-1 = -s (s-1) (s-2) / 6, w_0 = (s+1) (s-1) (s-2) / 2,
  //   w_1 = -(s+1) s (s-2) / 2,  w_2 = (s+1) s (s-1) / 6,
  // accumulated in FP64 from the f32 knots; at s = 0 the columns are the knot k itself. The knots
  // sit in a device cache of slots of [patches][columns] f32; the host picks the slots and
  // passes them, with s, as kernel arguments, so nothing is read back.
  inline constexpr int kStencilKnots = 4;
  inline constexpr int kKnotLaunchEntries = 64;  // entries per interpolation launch
  inline constexpr int kMaxKnotSlots = 64;       // cache slots at most

  // One interpolation launch: entry e writes fields row destination[e] (a TX row, or rows + the
  // ordinal of a breaker slot start) from the cache slots of its knots k-1..k+2 (all four the
  // slot of k when fraction[e] is 0). The knots and fields have `columns` columns per point.
  struct KnotEntries {
    std::int32_t count;
    std::int32_t columns = kColumnCount;
    std::int32_t destination[kKnotLaunchEntries];
    std::int32_t slot[kKnotLaunchEntries][kStencilKnots];
    double fraction[kKnotLaunchEntries];
  };

  // The times of the knots about to be sampled: table[slot[i]] = time[i] (s since the epoch the
  // sample call names).
  struct KnotTimes {
    std::int32_t count;
    std::int32_t slot[kMaxKnotSlots];
    double time[kMaxKnotSlots];
  };

  // The patch grid as one knot's sample points (relative to the anchor) and their time indices,
  // all 0 (one time per knot sample).
  Status launch_knot_points(const PatchGrid& grid,
                            float* points,
                            std::uint32_t* time_index,
                            cudaStream_t stream) noexcept;

  Status launch_knot_times(const KnotTimes& times, double* table, cudaStream_t stream) noexcept;

  // knots: the cache, [slots][patches][columns] f32; fields: [entries][patches][columns] f32,
  // written at the rows the entries name.
  Status launch_interpolate_knots(const float* knots,
                                  std::int64_t patches,
                                  const KnotEntries& entries,
                                  float* fields,
                                  cudaStream_t stream) noexcept;

  // Which patches hold a breaker in each slot, and their pool entries, weighted by
  // the ambient sea's slope when the sea provides it, else by its slope. With the wake fields,
  // ambient breakers use q(E) and foam adds its coverage: p = 1 - (1 - p_a)(1 - f).
  Status launch_breaker_slots(const PatchConstants& constants,
                              const BlockScratch& scratch,
                              cudaStream_t stream) noexcept;

  // The patch carriers of every row, relative to the block anchor, advancing the per-patch
  // state.
  Status launch_patch_carriers(const PatchConstants& constants,
                               const BlockInputs& block,
                               const BlockScratch& scratch,
                               const PatchState& state,
                               const CarrierArrays& carriers,
                               cudaStream_t stream) noexcept;

  // Zero the unused pool entries, count the dropped breakers, write the labels and the block
  // anchor as the sub-batch anchor, and record the block's last pulse in the state.
  Status launch_pool_padding(const PatchConstants& constants,
                             const double* block_anchor,
                             const BlockScratch& scratch,
                             const PatchState& state,
                             const CarrierArrays& carriers,
                             cudaStream_t stream) noexcept;

  // The B_K statistics of the unresolved bands, FP64 on the device: the breaker speed
  // u_b and the orbital-velocity variances of B_K over [join_k, k_r / 4).
  struct ShortWaveStatistics {
    double breaker_speed_mps;
    double velocity_variance[3];  // along, across, vertical
  };
  Status launch_short_wave_statistics(const Sigma0Tables& tables,
                                      double radar_wavenumber_rad_m,
                                      double join_k_rad_m,
                                      ShortWaveStatistics* out,
                                      cudaStream_t stream) noexcept;
}  // namespace curf::sea_clutter

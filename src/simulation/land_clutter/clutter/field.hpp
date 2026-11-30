// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Device-resident clutter patches and the per-row carrier kernel.
 *
 * ClutterField holds the static per-patch data, built once at prepare: lattice indices,
 * region index and the keyed static statistic s_p, plus the per-region constants and the
 * reflectivity tables. It lives in one caller-owned device allocation of
 * storage_bytes() (the model takes it from the executor's setup pool).
 * launch_rows() writes one scalar carrier per patch and source TX row. The signal model
 * is described in docs/explanation/simulation/physics/land-clutter.md.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <curf/contracts/data.hpp>
#include <curf/core/status.hpp>
#include <curf/simulation/land/internal_motion.hpp>
#include <curf/simulation/land/reflectivity.hpp>
#include <span>
#include <vector>

#include "clutter/regions.hpp"

namespace curf::land_clutter {

  /** Namespaces of the keyed draws: the static statistic and the internal motion. */
  inline constexpr std::uint64_t kStaticNamespace = 0xe0467ae0b7210a41ULL;
  inline constexpr std::uint64_t kMotionNamespace = 0xe95d34066a96e9e9ULL;

  /** Largest Marsaglia-Tsang attempts for a K texture draw. */
  inline constexpr int kGammaAttempts = 64;

  /** Antenna phase-center slack of the receive span, m of two-way path. */
  inline constexpr double kSpanSlackM = 10.0;

  /** One region's prepared constants. */
  struct RegionSetup {
    double spacing_m;
    std::uint64_t seed;
    DistributionDefault distribution;
    InternalMotion motion;
    ReflectivityTable table;
  };

  /** One patch with its region (global carrier order). */
  struct PatchSetup {
    std::int32_t i, j, region;
  };

  /**
   * The delay span before the per-row margin
   * margin = 2 step + (|v_tx| motion_s + 10 m) / c: tau_lo = lower_s - margin, and
   * tau_hi = upper_s + margin, or upper_s - margin when look_back is set (PD history,
   * where synthesis requires every heard echo to end within the look-back). unbounded
   * (receive_span: unbounded) keeps every patch: slower, and used to check that culling
   * changes nothing heard.
   */
  struct ReceiveSpan {
    double lower_s, upper_s, step_s, motion_s;
    std::int32_t look_back, unbounded;
  };

  /**
   * Source rows of one launch, as device views: the block anchor f64 [3], TX positions f64
   * [T, 3] relative to it, TX times f64 [T] (seconds since the block epoch), TX velocities
   * f32 [T, 3] and carriers f64 [T] (Hz; the internal-motion Doppler uses each row's own
   * carrier). epoch_offset_s is (block epoch - collection epoch) in seconds; anchor_m is the
   * scene reference anchor (the block anchor's FP64 value).
   */
  struct SourceRows {
    const double* anchor;
    const double* tx_pos;
    const double* tx_time;
    const float* tx_vel;
    const double* carrier_hz;
    std::int32_t rows;
    double epoch_offset_s;
    double anchor_m[3];
  };

  /** Carrier outputs of one launch: [T, C] per_tx arrays and [C] labels. */
  struct CarrierOutputs {
    double* entry_pos;
    float* velocity;
    c64* amplitude;
    std::int64_t* instance_id;
    std::uint16_t* class_id;
    std::uint8_t* bounce_order;
    double* anchor;  // [3]
  };

  /**
   * The device patches and region constants in caller-owned storage; built once, then read
   * only. It never allocates or frees: the storage must outlive every launch.
   */
  class ClutterField {
   public:
    /** Device bytes of the field for `regions` regions and `patches` patches. */
    static std::size_t storage_bytes(std::size_t regions, std::size_t patches) noexcept;

    /**
     * Upload the regions, tables and patches into `storage` (device memory of at least
     * storage_bytes(), 256-byte aligned), draw every s_p on the device and wait for the
     * stream (prepare only). `phasors` is M.
     */
    Status build(std::span<const RegionSetup> regions,
                 std::span<const PatchSetup> patches,
                 std::int32_t phasors,
                 void* storage,
                 std::size_t storage_size,
                 cudaStream_t stream) noexcept;

    /** Queue the carriers of `rows` on the stream; no host synchronization. */
    Status launch_rows(const SourceRows& rows,
                       const CarrierOutputs& out,
                       const ReceiveSpan& span,
                       cudaStream_t stream) const noexcept;

    std::int64_t patch_count() const noexcept { return patch_count_; }

    /** A region's device constants (defined in field.cu). */
    struct DeviceRegion;

   private:
    void reset() noexcept;

    DeviceRegion* regions_ = nullptr;
    ReflectivityTable* tables_ = nullptr;
    PatchSetup* patches_ = nullptr;
    c64* statistic_ = nullptr;
    float* texture_ = nullptr;
    std::int64_t patch_count_ = 0;
    std::int32_t phasors_ = 0;
  };

}  // namespace curf::land_clutter

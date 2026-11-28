// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/** @file
 * Callable native SAR operations. All pointers borrow caller-owned device storage
 * with the layouts described by the native kernels. The caller validates shapes,
 * grids, capacity and device identity before calling, and retains storage until
 * the explicit stream completes. Calls enqueue work and return launch status;
 * they do not allocate, synchronize, schedule collections or publish products.
 */
#pragma once
#include <curf/coordinates/phase.hpp>
#include <curf/core/status.hpp>
#include <detail/curf_internal/dsp_export.hpp>

#include "block.hpp"

namespace curf::scene::detail {
  using DVec = Vec3;
  // Kernel parameters. Directions are scene-frame unit vectors and scale is
  // the full-collection reciprocal denominator 1/D.
  struct ImageGrid {
    DVec x_direction, y_direction;
    double dx_m, dy_m, first_rf_hz, rf_step_hz, scale;
    int nx, ny, frequency_count, first_pulse, contributing_pulses;
    PhaseClock clock{};
  };

  CURF_DSP_EXPORT Status warm_sar_kernel(cudaStream_t stream) noexcept;
  CURF_DSP_EXPORT Status refocus(unsigned blocks,
                                 cudaStream_t stream,
                                 const c64* history,
                                 const double* tx,
                                 const double* rx,
                                 const double* srp,
                                 const double* frequency_weights,
                                 const double* pulse_weights,
                                 const c64* matched,
                                 ImageGrid grid,
                                 c64* image,
                                 double* state) noexcept;
  namespace backprojection {
    // One block's image parameters. Positions are rebased to pixel (0, 0).
    struct Grid {
      DVec x_direction, y_direction;
      double dx_m, dy_m;
      int nx, ny;
      int frequency_count, fft_length;
      // f_c: stored frequency floor(N/2), the profile's carrier reference.
      double center_rf_hz;
      // Profile samples per second of delay: F df.
      double samples_per_second;
      double scale;
      // This block's rows in the geometry arrays and its profile rows.
      int first_pulse, pulse_count;
    };

    using RangeInverse = Status (*)(void*, c128*) noexcept;
    CURF_DSP_EXPORT Status compress_range_profiles(cudaStream_t stream,
                                                   const c64* history,
                                                   const double* pulse_weights,
                                                   const double* frequency_weights,
                                                   const c64* matched,
                                                   PhaseClock clock,
                                                   double first_rf_hz,
                                                   double rf_step_hz,
                                                   Grid grid,
                                                   int batch,
                                                   c128* spectrum,
                                                   c64* profile,
                                                   void* plan,
                                                   RangeInverse inverse) noexcept;
    CURF_DSP_EXPORT Status backproject_anchored(cudaStream_t stream,
                                                const c64* profile,
                                                const double* tx,
                                                const double* rx,
                                                const double* srp,
                                                Grid grid,
                                                c128* accumulator,
                                                c64* image) noexcept;
  }  // namespace backprojection
}  // namespace curf::scene::detail

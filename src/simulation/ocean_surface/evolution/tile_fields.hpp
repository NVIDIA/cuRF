// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Real fields of one periodic tile at time t from its initial spectrum h0, evaluated
 * on the GPU in FP32 with cuFFT.
 *
 * eta(x) = sum_k h(k, t) e^(+i k.x), the unnormalized inverse DFT, with
 * h(k, t) = h+ + h-, h+ = h0(k) e^(-i Omega(k) t), h- = conj(h0(-k)) e^(+i Omega(-k) t) and
 * Omega(k) = sqrt(g |k|) + k.U. A field is N*N values, [jy][ix], at (ix, jy) * L / N.
 */
#pragma once

#include <cuda_runtime_api.h>
#include <cufft.h>

#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <limits>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "spectrum/sea_inputs.hpp"

namespace curf::ocean_surface {

  // Spectral multipliers, with omega = sqrt(g |k|) the intrinsic frequency:
  enum class TileField : int {
    elevation,        // eta (m), before mean_level_m; 1 on h
    slope_x,          // d eta / dx; i kx on h
    slope_y,          // d eta / dy; i ky on h
    displacement_x,   // Dx (m), before the choppiness factor; +i kx / k on h
    displacement_y,   // Dy (m); +i ky / k on h
    displacement_xx,  // d Dx / dx; -kx^2 / k on h
    displacement_yy,  // d Dy / dy; -ky^2 / k on h
    displacement_xy,  // d Dx / dy (equal to d Dy / dx); -kx ky / k on h
    velocity_u,       // horizontal orbital velocity (m/s); omega kx / k on (h+ - h-), plus U_x
    velocity_v,       // omega ky / k on (h+ - h-), plus U_y
    velocity_w,       // vertical orbital velocity (m/s); -i omega on (h+ - h-)
    elevation_xx,     // d2 eta / dx2 (1/m); -kx^2 on h
    elevation_yy,     // d2 eta / dy2; -ky^2 on h
    elevation_xy,     // d2 eta / dx dy; -kx ky on h
  };
  inline constexpr int kTileFieldCount = 14;

  // The time of a GPU evaluation: *device_t_s when set (seconds since epoch_gps_ns, read by
  // the kernels and never by the host), otherwise t_s.
  struct EvaluationTime {
    const double* device_t_s = nullptr;
    double t_s = 0.0;
  };

  // The band limit k_max that keeps every bin (a bin contributes when |k| < k_max).
  inline constexpr double kUnlimitedBand_rad_m = std::numeric_limits<double>::infinity();

  // The fields on the GPU in FP32 with cuFFT. h0 is treated as zero at k = 0 and on the
  // Nyquist row and column (i or j == -N/2), whatever the caller's h0 holds there. Phases
  // Omega(+-k) t are formed in FP64 and reduced to [-pi, pi] by remainder(Omega t, 2 pi)
  // before the FP32 math. Fields go through the transforms in fixed pairs of similar
  // magnitude (two real fields per complex transform), so a field's values do not depend on
  // which other fields are requested. The pairs share one scratch spectrum, so one evaluator
  // must not run evaluate concurrently on two streams.
  class TileEvaluator {
   public:
    TileEvaluator();
    ~TileEvaluator();
    TileEvaluator(const TileEvaluator&) = delete;
    TileEvaluator& operator=(const TileEvaluator&) = delete;

    // Uploads h0 (zeroed at the excluded bins) and the intrinsic frequencies, allocates the
    // scratch spectrum and the cuFFT work area, and plans the transform on the current
    // device; waits for the uploads on stream. Replaces any earlier state.
    // invalid_argument for a bad tile or h0 of the wrong size.
    Status create(const SeaParameters& parameters,
                  const TileBand& tile,
                  const std::vector<std::complex<double>>& h0,
                  cudaStream_t stream);

    // Writes each field whose bit (1u << int(TileField)) is set in field_mask to
    // device_fields[int(field)]: a device pointer to N*N floats, [jy][ix]. Other entries
    // may be null. Asynchronous on stream, with no allocation; the caller synchronizes.
    // invalid_argument for unknown mask bits, a null requested pointer or a nonfinite t_s;
    // not_supported before create.
    Status evaluate(double t_s,
                    std::uint32_t field_mask,
                    float* const* device_fields,
                    cudaStream_t stream);

    // The same at a time the host may never read, band-limited: bins with |k| >= k_max_rad_m
    // are zero (kUnlimitedBand_rad_m keeps them all). device_divergence, when not null,
    // receives the label-space divergence of the orbital velocity du/dx + dv/dy (1/s),
    // i omega |k| on (h+ - h-), from a transform of its own; it is not a TileField. A
    // nonfinite device time gives nonfinite fields. invalid_argument for unknown mask bits, a
    // null requested pointer, a host time that is nonfinite, or k_max NaN or <= 0;
    // not_supported before create.
    Status evaluate(const EvaluationTime& time,
                    double k_max_rad_m,
                    std::uint32_t field_mask,
                    float* const* device_fields,
                    float* device_divergence,
                    cudaStream_t stream);

    int size() const noexcept;  // N

    // Device memory held: h0, omega, the scratch spectrum and the cuFFT work area.
    std::size_t device_bytes() const noexcept;

   private:
    void release() noexcept;

    int n_ = 0;
    double wavenumber_step_rad_m_ = 0.0;
    double current_mps_[2] = {0.0, 0.0};
    cufftComplex* device_h0_ = nullptr;        // N*N, FFT order
    double* device_omega_rad_s_ = nullptr;     // N*N intrinsic sqrt(g |k|), FFT order
    cufftComplex* device_spectrum_ = nullptr;  // N*N scratch, one field pair at a time
    void* device_work_area_ = nullptr;         // owned here, not by the plan
    std::size_t work_area_bytes_ = 0;
    cufftHandle plan_ = 0;
    bool has_plan_ = false;
  };

}  // namespace curf::ocean_surface

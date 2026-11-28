// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The second-order correction of the choppy surface over every pair of free modes of
 * every tile, from a rank-limited separable expansion of the kernels.
 *
 * The choppy geometry gives each ordered pair the Eulerian kernels c C+- with
 * C+ = (k_m.k_n)(1/|k_m| + 1/|k_n|)/4 and C- = -C+. The exact ones are B+- (bound_kernels.hpp).
 * The correction adds Delta+- = B+- - [c + (1 - c) w] C+-, w the scale-separation weight
 * below: comparable pairs get the exact second order, widely separated ones B - C. With v the
 * expected variance of a polar quadrature node and W = diag(sqrt(v)), the top-R eigenpairs of M = W
 * Delta W by |lambda| and their Nystrom extension psi_r(k) = sum_n Delta(k, k_n) sqrt(v_n) u_rn /
 * lambda_r give Delta(k, k') ~ sum_r lambda_r psi_r(k) psi_r(k'). Then, with A_m = 2 h+(k_m, t),
 *   eta_c(a) = Re sum_r lambda+_r Z_r(a)^2 + sum_r lambda-_r |Y_r(a)|^2,
 *   Z_r = sum over every tile's bins of psi+_r(k) A e^(i k.a), Y_r likewise with psi-_r.
 * Each Z_r or Y_r is one C2C transform per tile into cubic B-spline coefficients; its
 * gradient is the spline derivative of those coefficients. The m = n terms are replaced by
 * their exact contribution on the spline-read surface, the constant mean_offset_m.
 */
#pragma once

#include <cuda_runtime_api.h>
#include <cufft.h>
#include <math.h>

#include <array>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>
#include <limits>
#include <vector>

#include "cascade/cascade_plan.hpp"
#include "evolution/tile_fields.hpp"
#include "spectrum/sea_inputs.hpp"

// Its own host-device marker: evolution/bin_wavenumber.hpp undefines CURF_OCEAN_HD.
#if defined(__CUDACC__)
#define CURF_LOW_RANK_HD __host__ __device__
#else
#define CURF_LOW_RANK_HD
#endif

namespace curf::ocean_surface {

  // The scale-separation weight w(k_m, k_n): with r = max(|k|) / min(|k|), 0 for r <= 2,
  // 1 for r >= 4, and s^2 (3 - 2 s), s = ln(r / 2) / ln 2, between. Symmetric; w(k, k) = 0.
  CURF_LOW_RANK_HD inline double scale_separation_weight(double k_m_rad_m, double k_n_rad_m) {
    const double larger_rad_m = ::fmax(k_m_rad_m, k_n_rad_m);
    const double smaller_rad_m = ::fmin(k_m_rad_m, k_n_rad_m);
    if (larger_rad_m <= 2.0 * smaller_rad_m) return 0.0;
    if (larger_rad_m >= 4.0 * smaller_rad_m) return 1.0;
    const double s = ::log(larger_rad_m / (2.0 * smaller_rad_m)) / ::log(2.0);
    return s * s * (3.0 - 2.0 * s);
  }

  // The expansion's checks and size, filled at create.
  struct LowRankDiagnostics {
    int node_count = 0;
    int rank = 0;
    std::vector<double> sum_eigenvalues;         // lambda+_r, by decreasing |lambda|
    std::vector<double> difference_eigenvalues;  // lambda-_r, by decreasing |lambda|
    double max_residual_ratio = 0.0;             // max |M u - lambda u| / |M|_F over kept pairs
    double max_orthogonality_error = 0.0;        // max |U^T U - I|
    double mean_offset_m = 0.0;                  // o
    std::size_t create_peak_device_bytes = 0;    // planned before allocation: the n^2 FP64
                                                 // matrix and scratch, or the tiles' buffers
  };

  // Terms (Z_r or Y_r) that go through the transforms together: each tile has one batched
  // cuFFT plan of this many transforms, so a time costs ceil(2R / 4) * 4 transforms per tile.
  // Results are fixed for this built constant. Each point adds the terms in one fixed order,
  // so the batching itself adds no order dependence.
  inline constexpr int kLowRankTermBatch = 4;

  // The labels of one evaluate call: positions 0 .. count - 1 of the label array, or, when
  // device_bounds is set, positions device_bounds[0] .. device_bounds[1] - 1 read on the
  // device, with count an upper bound of their number.
  struct LabelRange {
    std::int64_t count = 0;
    const unsigned long long* device_bounds = nullptr;
  };

  class LowRankCorrection {
   public:
    LowRankCorrection();
    ~LowRankCorrection();
    LowRankCorrection(const LowRankCorrection&) = delete;
    LowRankCorrection& operator=(const LowRankCorrection&) = delete;

    // h0_per_tile: each tile's unfiltered h0 (FFT order, N*N). Builds the expansion of rank
    // parameters.second_order.rank on the current device, tabulates psi, uploads each tile's
    // spline-prefiltered h0, plans the term transforms and computes mean_offset_m. Waits on
    // stream. Errors, with nothing held afterwards:
    //  - invalid_argument for a bad plan, h0 or rank, or too few spectral nodes for the rank;
    //  - work_limit, before any buffer is allocated, when the planned create peak
    //    (create_peak_device_bytes) exceeds device_budget_bytes; only the cuFFT plans exist
    //    then, to size their work area;
    //  - internal when the eigen-solver does not reach max_residual_ratio <= 1e-10, or the
    //    kept eigenvectors have max |U^T U - I| > 1e-10.
    Status create(const SeaParameters& parameters,
                  const CascadePlan& plan,
                  const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
                  cudaStream_t stream,
                  std::size_t device_budget_bytes = std::numeric_limits<std::size_t>::max());

    // For each label of range (2 doubles each, device), writes the correction height eta_c
    // (without the mean offset) and its gradient with respect to the label to the same
    // position of device_corrections (3 doubles each, device). Only the modes with
    // |k| < k_max_rad_m enter the terms, so this is the correction of the band-limited sea.
    // A label with a nonfinite coordinate gets zeros. Asynchronous on stream, with no
    // allocation, copy or synchronization; one call at a time. invalid_argument for a
    // nonfinite host time, count < 0, or k_max NaN or <= 0; not_supported before create.
    Status evaluate(const EvaluationTime& time,
                    double k_max_rad_m,
                    const double* device_labels_xy,
                    const LabelRange& range,
                    double* device_corrections,
                    cudaStream_t stream);

    // The mean offset over the modes with |k| < k_max_rad_m, as a device pointer: the
    // offset of every mode (mean_offset_m()) when k_max is at or above the plan's top k_hi,
    // otherwise computed on stream from the spline-prefiltered FP32 h0 into a buffer that the
    // next band-limited call overwrites. No allocation, copy or synchronization.
    // invalid_argument for k_max NaN or <= 0; not_supported before create.
    Status band_mean_offset(double k_max_rad_m,
                            cudaStream_t stream,
                            const double*& device_offset_m);

    // Inspection of the expansion: psi+-_r at host wavevectors k (rad/m), through the FP32
    // table (table = true, as the fields read it) or by direct FP64 Nystrom (table = false).
    // out[kind][r][point], kind 0 = sum (psi+), 1 = difference (psi-). Waits on stream.
    // invalid_argument for a nonfinite wavevector; not_supported before create.
    Status expansion_at(const std::vector<std::array<double, 2>>& k,
                        bool table,
                        std::vector<double>& out,
                        cudaStream_t stream) const;

    const LowRankDiagnostics& diagnostics() const noexcept;
    // Added to every height: the exact m = n terms on the spline-read surface less the
    // expansion's.
    double mean_offset_m() const noexcept;
    // Held after create: the psi table, each tile's prefiltered h0 and term batch, the
    // shared cuFFT work area and the mean offset's buffers.
    std::size_t device_bytes() const noexcept;

   private:
    struct Tile {
      int n = 0;
      double size_m = 0.0;
      double k_lo_rad_m = 0.0;  // every nonzero bin has k_lo <= |k| < k_hi
      double k_hi_rad_m = 0.0;
      float2* h0 = nullptr;           // spline-prefiltered, N*N
      cufftComplex* terms = nullptr;  // kLowRankTermBatch * N*N term coefficients
      cufftHandle plan = 0;
      bool has_plan = false;
    };

    void release() noexcept;

    // create's steps, in order.
    // One batched plan per tile, without its work area; work_area_bytes = the largest need.
    Status plan_tile_transforms(const CascadePlan& plan, std::size_t& work_area_bytes);
    std::size_t planned_create_peak_bytes(const CascadePlan& plan,
                                          int node_count,
                                          int block_columns,
                                          std::size_t work_area_bytes) const;
    // Both kinds' eigenpairs, checks and psi tables, from the nodes held here.
    Status build_expansion(int block_columns, cudaStream_t stream);
    Status upload_tiles(const CascadePlan& plan,
                        const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
                        std::size_t work_area_bytes,
                        cudaStream_t stream);
    Status compute_mean_offset(const CascadePlan& plan,
                               const std::vector<std::vector<std::complex<double>>>& h0_per_tile,
                               cudaStream_t stream);
    std::size_t table_float_count() const noexcept;

    SeaParameters parameters_{};
    std::vector<Tile> tiles_;
    int rank_ = 0;
    double log_k_low_ = 0.0;  // the table's band, ln(rad/m)
    double log_k_high_ = 0.0;
    float* device_table_ = nullptr;     // [kind][r][k][theta], kind 0 sum, 1 difference
    void* device_work_area_ = nullptr;  // shared by every tile's plan
    // The mean offset's buffers: the difference eigenvalues, one partial sum per block of
    // every tile, and the offsets of every mode [0] and of the last band limit [1].
    double* device_offset_eigenvalues_ = nullptr;
    double* device_offset_partials_ = nullptr;
    double* device_offsets_m_ = nullptr;
    int launch_block_cap_ = 1;         // blocks that fill the device, for range launches
    std::vector<double> eigenvalues_;  // [kind][r]
    // The expansion on the host, kept for the direct Nystrom path of expansion_at.
    std::vector<double> node_kx_;  // rad/m
    std::vector<double> node_ky_;
    std::vector<double> node_root_variance_;  // sqrt(v)
    std::vector<double> node_vectors_;        // [kind][node][r], the kept u
    double mean_offset_m_ = 0.0;
    LowRankDiagnostics diagnostics_{};
    std::size_t device_bytes_ = 0;
  };

}  // namespace curf::ocean_surface

#undef CURF_LOW_RANK_HD

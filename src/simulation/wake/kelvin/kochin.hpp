// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The Kochin function H(kappa, q) of a vessel's thin-ship source for a unit speed
 * through water, on the device: exact FP64 sums at listed nodes (wave resistance, f_drop) and
 * the (kappa, q) tables that the history accumulation interpolates bilinearly.
 *
 *   H = sum_r w_r exp(kappa z_r) sum_i exp(-i q x_i) [sinc(u) m_ri - i q g(u) mu_ri]
 *       + (1 / 2 pi) sum_s Z_s(kappa) exp(-i q x_s) C_s(q l)
 *
 * over the depth slices r (Simpson weights w_r) and panels i (strength m, first moment mu),
 * with u = q dx / 2 and g(u) = 3 (sin u - u cos u) / u^3: the exact transform of a slope that
 * varies linearly across the panel. Z_s is the closed-form depth integral of sheet s, and
 * C_s = 1 for a forward-facing sheet or the cos^2 closure of length l behind an aft-facing
 * one, C(a) = (pi^2 / 2)(1 + exp(i a)) / (pi^2 - a^2).
 */
#pragma once

#include <cuda_runtime_api.h>

#include <cstdint>
#include <curf/core/status.hpp>
#include <vector>

#include "kelvin/hull_source.hpp"

namespace curf::wake::kelvin {

  // A unit-speed source in device memory: on each depth slice r (depth and Simpson weight),
  // panel i at x_first + i dx with its strength and first moment [slices][nx]; and the
  // sheets' depth profiles (nodes [node_first[s], node_first[s + 1]) of sheet s, depth
  // ascending).
  struct SourceView {
    std::int32_t nx = 0;
    std::int32_t slices = 0;
    double x_first_m = 0.0;
    double dx_m = 0.0;
    const double* slice_depth_m = nullptr;
    const double* slice_weight_m = nullptr;
    const double* strength = nullptr;
    const double* moment = nullptr;
    std::int32_t sheet_count = 0;
    const double* sheet_x_m = nullptr;
    const std::int32_t* sheet_aft = nullptr;
    const std::int32_t* node_first = nullptr;
    const double* node_depth_m = nullptr;
    const double* node_jump_m = nullptr;
  };

  // Owns a SourceView's device buffers.
  class DeviceSource {
   public:
    DeviceSource() = default;
    DeviceSource(const DeviceSource&) = delete;
    DeviceSource& operator=(const DeviceSource&) = delete;
    ~DeviceSource();

    // Synchronous upload on the current device.
    Status upload(const HullSource& source, cudaStream_t stream) noexcept;

    // speed_mps * H(kappa_n, q_n) with the closure length closure_m, FP64, into values as
    // (re, im) pairs. Synchronous.
    Status evaluate(const std::vector<double>& kappa_rad_m,
                    const std::vector<double>& q_rad_m,
                    double speed_mps,
                    double closure_m,
                    std::vector<double>& values,
                    cudaStream_t stream) const noexcept;

    const SourceView& view() const noexcept { return view_; }

   private:
    void release() noexcept;

    SourceView view_{};
    std::vector<void*> buffers_;
  };

  // H per unit speed on a (kappa, q) grid, phase center removed: the table holds
  // H(kappa, q) exp(i q x_c). `forward` holds the panels and the forward-facing sheets,
  // `aft` the aft-facing sheets without their closure factor (null when there is none).
  struct KochinTableView {
    const float2* forward = nullptr;
    const float2* aft = nullptr;
    std::int32_t kappa_count = 0;
    std::int32_t q_count = 0;
    float kappa_step_rad_m = 0.0f;
    float q_low_rad_m = 0.0f;
    float q_step_rad_m = 0.0f;
    double phase_center_m = 0.0;
  };

  class KochinTable {
   public:
    KochinTable() = default;
    KochinTable(const KochinTable&) = delete;
    KochinTable& operator=(const KochinTable&) = delete;
    ~KochinTable();

    // Builds the table for 0 <= kappa <= k_cap and |q| <= k_cap with spacings that keep
    // the bilinear error near 1e-3 of |H| (0.1 rad of phase over the source's half extent and
    // 0.1 e-folding over the draft). Synchronous on the current device.
    Status build(const DeviceSource& source,
                 const HullSource& host_source,
                 double k_cap_rad_m,
                 cudaStream_t stream) noexcept;
    const KochinTableView& view() const noexcept { return view_; }
    std::size_t bytes() const noexcept { return bytes_; }

   private:
    void release() noexcept;

    KochinTableView view_{};
    float2* forward_ = nullptr;
    float2* aft_ = nullptr;
    std::size_t bytes_ = 0;
  };

}  // namespace curf::wake::kelvin

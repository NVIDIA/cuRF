// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Spectrally filtered Gaussian fields on the periodic layer grid (cuFFT): real white
 * noise keyed by seed, stage and cell, transformed, multiplied by a real isotropic filter and
 * transformed back. The elevation's height field and the smooth noise fields of the
 * land-cover and soil stages use it.
 */
#pragma once

#include <cufft.h>

#include <cstddef>
#include <cstdint>
#include <curf/core/status.hpp>

#include "generator/generator.hpp"
#include "generator/raster_ops.cuh"
#include "layers/layer_views.hpp"

namespace curf::terrain {
  class SpectralField {
   public:
    explicit SpectralField(const GenerationContext& context) noexcept;
    SpectralField(const SpectralField&) = delete;
    SpectralField& operator=(const SpectralField&) = delete;
    ~SpectralField();

    // Plans the in-place transforms of `grid` and allocates the padded field.
    Status create(const LayerGrid& grid) noexcept;

    /**
     * The height spectrum: amplitude sqrt(S(k)), S(k) = [1 + (k/k_c)^2]^(-beta/2), k_c = 2 pi /
     * rolloff_length_m, on 0 < k <= k_N = pi/L (decided in exact integers), zero elsewhere and
     * at the zero mode. Unnormalized: the caller rescales.
     */
    Status synthesize_power_law(RngKey key, double beta, double rolloff_length_m) noexcept;

    /**
     * A smooth field with Gaussian covariance of scale length_m (C(r) ~ exp(-r^2 / (2 l^2)))
     * plus an independent-scale detail component of scale detail_length_m whose standard
     * deviation is detail_ratio times the main one's, standardized over the cells to mean 0 and
     * population standard deviation 1 (fixed-order reduction).
     */
    Status synthesize_smooth(RngKey key,
                             double length_m,
                             double detail_length_m,
                             double detail_ratio) noexcept;

    // The field: value of cell (i, j) at data()[j * stride() + i]; all zero when the grid has
    // fewer than two cells along an axis (no transform is made).
    const float* data() const noexcept { return field_.as<float>(); }
    std::int64_t stride() const noexcept { return stride_; }

    // Writes the field densely as [ny, nx] into `out`.
    Status copy_to(float* out) const noexcept;

   private:
    Status transform(RngKey key, int filter, double a, double b, double c) noexcept;
    void release_plans() noexcept;

    const GenerationContext& context_;
    LayerGrid grid_{};
    raster::DeviceBuffer field_;
    raster::DeviceBuffer work_;
    cufftHandle forward_ = 0;
    cufftHandle inverse_ = 0;
    bool has_forward_ = false;
    bool has_inverse_ = false;
    bool degenerate_ = false;
    std::int64_t stride_ = 0;  // floats per padded row
  };
}  // namespace curf::terrain

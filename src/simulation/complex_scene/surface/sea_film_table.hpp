// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief film_sigma_h_ratio (surface/sea_film.hpp) evaluated on the device for
 * build_sea_film_table: one thread per film modulus over the bands of the sub-grid range.
 */
#pragma once

#include <cuda_runtime_api.h>

#include <curf/core/status.hpp>
#include <curf/simulation/environment/sea_surface/short_wave_spectrum.hpp>
#include <curf_internal/device_buffer.hpp>
#include <vector>

#include "surface/sea_film.hpp"

namespace curf::complex_scene {

  // sigma_h(E) sums the bands of the sub-grid range [k_max, 1000 k_max).
  inline constexpr int kSeaFilmBandCount = 3 * kSeaFilmBandsPerDecade;

  // The evaluate callable of build_sea_film_table: film_sigma_h_ratio at each modulus on the
  // device, for one wind, transition table, breaking source J and set of bands (device memory;
  // u* is formed on the device from U10). Each call
  // copies the moduli in and the ratios out on stream and waits (a prepare-time step).
  class SeaFilmRatios {
   public:
    SeaFilmRatios(double wind_speed_mps,
                  sea_surface::KhccTransitionTable transition,
                  sea_surface::KhccBreakingSourceTable breaking_source,
                  const SeaFilmBand* bands,
                  int band_count,
                  cudaStream_t stream) noexcept;

    Status operator()(const std::vector<double>& elasticities_n_m,
                      std::vector<double>& ratios) noexcept;

   private:
    double wind_speed_mps_;
    sea_surface::KhccTransitionTable transition_;
    sea_surface::KhccBreakingSourceTable breaking_source_;
    const SeaFilmBand* bands_;
    int band_count_;
    cudaStream_t stream_;
    internal::DeviceBuffer moduli_, ratios_;
  };

}  // namespace curf::complex_scene

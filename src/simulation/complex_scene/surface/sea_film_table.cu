// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief The device evaluation of the sea faces' sigma_h(E) table (see sea_film_table.hpp).
 */
#include <cstddef>
#include <new>

#include "surface/sea_film_table.hpp"

namespace curf::complex_scene {
  namespace {
    constexpr unsigned kThreads = 128;

    __global__ void ratio_kernel(double wind_speed_mps,
                                 sea_surface::KhccTransitionTable transition,
                                 sea_surface::KhccBreakingSourceTable breaking_source,
                                 const SeaFilmBand* bands,
                                 int band_count,
                                 const double* elasticities_n_m,
                                 std::size_t count,
                                 double* ratios) {
      const std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
      if (index >= count) return;
      ratios[index] = film_sigma_h_ratio(sea_surface::khcc_wind(wind_speed_mps),
                                         transition,
                                         breaking_source,
                                         bands,
                                         band_count,
                                         elasticities_n_m[index]);
    }
  }  // namespace

  SeaFilmRatios::SeaFilmRatios(double wind_speed_mps,
                               sea_surface::KhccTransitionTable transition,
                               sea_surface::KhccBreakingSourceTable breaking_source,
                               const SeaFilmBand* bands,
                               int band_count,
                               cudaStream_t stream) noexcept
      : wind_speed_mps_(wind_speed_mps),
        transition_(transition),
        breaking_source_(breaking_source),
        bands_(bands),
        band_count_(band_count),
        stream_(stream) {}

  Status SeaFilmRatios::operator()(const std::vector<double>& elasticities_n_m,
                                   std::vector<double>& ratios) noexcept {
    try {
      const std::size_t count = elasticities_n_m.size();
      ratios.assign(count, 0.0);
      if (count == 0) return success();
      Status status = moduli_.reserve(count * sizeof(double));
      if (is_ok(status)) status = ratios_.reserve(count * sizeof(double));
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(moduli_.data(),
                                             elasticities_n_m.data(),
                                             count * sizeof(double),
                                             cudaMemcpyHostToDevice,
                                             stream_));
      if (is_ok(status)) {
        ratio_kernel<<<static_cast<unsigned>((count + kThreads - 1) / kThreads),
                       kThreads,
                       0,
                       stream_>>>(wind_speed_mps_,
                                  transition_,
                                  breaking_source_,
                                  bands_,
                                  band_count_,
                                  static_cast<const double*>(moduli_.data()),
                                  count,
                                  static_cast<double*>(ratios_.data()));
        status = launch_status();
      }
      if (is_ok(status))
        status = cuda_status(cudaMemcpyAsync(ratios.data(),
                                             ratios_.data(),
                                             count * sizeof(double),
                                             cudaMemcpyDeviceToHost,
                                             stream_));
      if (is_ok(status)) status = cuda_status(cudaStreamSynchronize(stream_));
      return status;
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "complex scene sea film ratio allocation failed");
    }
  }

}  // namespace curf::complex_scene

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <mutex>
#include <numbers>
#include <optional>
#include <stdexcept>

#include "common/processing/matx_guard.hpp"
#include "common/processing/resources.hpp"
#include "signal/sar/backprojection/experimental/kernels.cuh"
#include "signal/sar/backprojection/views.cuh"

namespace curf::detail {
  namespace {
    constexpr int pulse_tile = 1024;

    // Materialize one plane at a time from the same grid/point views as the MatX route.
    class GridPlane : public matx::BaseOp<GridPlane> {
     public:
      using value_type = double;
      using matxop = bool;

      GridPlane(const BackprojectionRequest& request, int axis)
          : grid_(request), axis_(axis), rows_(request.image.n0), columns_(request.image.n1) {}

      __host__ __device__ static constexpr int Rank() { return 1; }
      __host__ __device__ matx::index_t Size(int) const { return rows_ * columns_; }

      __host__ __device__ double operator()(matx::index_t pixel) const {
        const auto point = grid_(pixel / columns_, pixel % columns_);
        return axis_ == 0 ? point.x : axis_ == 1 ? point.y : point.z;
      }

      template <typename Cap>
      __host__ __device__ auto operator()(matx::index_t pixel) const {
        return matx::detail::ApplyGeneratorVecFunc<Cap, double>(
            [this](matx::index_t p) { return (*this)(p); },
            pixel);
      }

      std::string str() const { return "planar SAR grid"; }

     private:
      AffineGrid<double> grid_;
      int axis_;
      std::int64_t rows_, columns_;
    };

    template <typename G>
    void validate(const BackprojectionRequest& r, double carrier, bool use_lut) {
      if (!std::isfinite(r.spacing) || r.spacing <= 0 || !std::isfinite(r.origin) ||
          !std::isfinite(r.frequency) || r.frequency <= 0 || !std::isfinite(carrier)) {
        throw std::invalid_argument("Invalid SAR range sampling or carrier phase");
      }
      const double inverse = 1.0 / r.spacing;
      constexpr float max_float = std::numeric_limits<float>::max();
      const double last_range = (r.profiles.n1 - 1) * r.spacing + r.origin;
      if (inverse > max_float || static_cast<float>(inverse) == 0 ||
          !std::isfinite(last_range * carrier) || !std::isfinite(r.origin * carrier) ||
          (use_lut && r.spacing * carrier > max_float)) {
        throw std::invalid_argument("Experimental SAR sampling exceeds finite arithmetic range");
      }
      const auto padded_rows = ((r.image.n0 - 1) / 16 + 1) * 16;
      const auto padded_columns = ((r.image.n1 - 1) / 16 + 1) * 16;
      constexpr auto index_max = std::numeric_limits<int>::max();
      const auto bins = r.profiles.n1;
      const auto pulses = r.profiles.n0;
      if (padded_rows > 16 * 65535 || padded_rows > index_max / padded_columns ||
          r.image.n0 > index_max / 2 / r.image.n1 || pulses > index_max / 3 ||
          pulses > index_max / (2 * bins) ||
          bins > index_max / (2 * std::clamp<std::int64_t>(pulses, 1, pulse_tile))) {
        unsupported("Experimental backprojection integer indexing capacity exceeded");
      }
      if (r.grid) {
        for (int axis = 0; axis < 3; ++axis) {
          for (const auto row : {std::int64_t{0}, r.grid->rows - 1}) {
            for (const auto col : {std::int64_t{0}, r.grid->columns - 1}) {
              const double coordinate = r.grid->origin_m[axis] + row * r.grid->row_step_m[axis] +
                                        col * r.grid->column_step_m[axis];
              if (!std::isfinite(coordinate) ||
                  std::abs(coordinate) > std::numeric_limits<G>::max()) {
                throw std::invalid_argument("Grid expansion exceeds geometry storage precision");
              }
            }
          }
        }
      }
    }
  }  // namespace

  template <typename T, typename G>
  void launch_experimental_backprojection(curf_backprojection_backend backend,
                                          const BackprojectionRequest& r,
                                          cudaStream_t stream) {
    using Sample = cuda::std::complex<T>;
    using Packed = cuda::std::complex<float>;
    const NearestRounding rounding;
    invoke_matx([&] {
      const bool use_lut =
          backend == CURF_BACKPROJECTION_BLOCK_TAYLOR_EXPANDED_FUSED_PHASE_LUT_VECTORIZED;
      // Match the original conversion and retain the physical range origin in the kernel.
      const double carrier = 4.0 * std::numbers::pi * (r.frequency / 299792458.0);
      validate<G>(r, carrier, use_lut);
      const auto executor = matx::cudaExecutor{stream};
      auto output = matrix_view<Sample>(r.image);
      if (r.profiles.n0 == 0 || r.profiles.n1 == 1) {
        (output = Sample{}).run(stream);
        cuda_check(cudaGetLastError());
        return;
      }

      auto& device = resource_cache().device();
      cudaMemPool_t pool;
      {
        std::lock_guard lock(device.mutex);
        device.prepare(false);
        pool = device.pool;
      }
      const auto pulses = r.profiles.n0;
      const auto bins = r.profiles.n1;
      const auto rows = r.image.n0;
      const auto columns = r.image.n1;
      const auto pixels = rows * columns;
      // Keep the planar geometry and double reference ranges used by the archived kernels.
      const auto plane_bytes = static_cast<std::size_t>(pixels) * sizeof(double);
      AsyncMemory planes(3 * plane_bytes, pool, stream);
      auto* xyz = static_cast<double*>(planes.data);
      for (int axis = 0; axis < 3; ++axis) {
        auto plane =
            matx::detail::tensor_impl_t<double, 1>(xyz + axis * pixels,
                                                   cuda::std::array<matx::index_t, 1>{pixels});
        (plane = GridPlane(r, axis)).run(stream);
      }
      AsyncMemory trajectory(3 * pulses * sizeof(double), pool, stream);
      AsyncMemory ranges(pulses * sizeof(double), pool, stream);
      auto antenna =
          matx::detail::tensor_impl_t<double, 2>(static_cast<double*>(trajectory.data),
                                                 cuda::std::array<matx::index_t, 2>{3, pulses});
      auto r0 = matx::detail::tensor_impl_t<double, 1>(static_cast<double*>(ranges.data),
                                                       cuda::std::array<matx::index_t, 1>{pulses});
      matx::copy(antenna,
                 matx::as_type<double>(matx::permute(matrix_view<G>(r.positions), {1, 0})),
                 executor);
      (r0 = ReferenceRanges<G>(r.positions, r.references, 0)).run(stream);
      cuda_check(cudaGetLastError());

      std::optional<AsyncMemory> packed, staging, phase_table;
      const bool pack = !std::is_same_v<T, float> || r.weights.data || r.profiles.s1 != 1 ||
                        r.profiles.s0 != bins;
      const float* profiles = static_cast<const float*>(r.profiles.data);
      if (pack) {
        packed.emplace(pulses * bins * sizeof(Packed), pool, stream);
        auto view = matrix_view<Packed>(TensorView{packed->data, pulses, bins, bins, 1, {}});
        if (r.weights.data) {
          (view = matx::as_type<Packed>(WeightedProfiles<T>(r.profiles, r.weights, 0, pulses)))
              .run(stream);
        } else {
          matx::copy(view, matx::as_type<Packed>(matrix_view<Sample>(r.profiles)), executor);
        }
        profiles = static_cast<const float*>(packed->data);
      }

      const bool direct_image =
          std::is_same_v<T, float> && r.image.s0 == columns && r.image.s1 == 1;
      if (!direct_image) staging.emplace(pixels * sizeof(Packed), pool, stream);
      auto* accumulation = static_cast<float*>(direct_image ? r.image.data : staging->data);
      auto accumulated =
          matrix_view<Packed>(TensorView{accumulation, rows, columns, columns, 1, {}});
      (accumulated = Packed{}).run(stream);
      cuda_check(cudaGetLastError());

      if (use_lut) {
        phase_table.emplace(bins * sizeof(Packed), pool, stream);
        experimental::fill_range_phase_table_kernel<<<(bins - 1) / 256 + 1, 256, 0, stream>>>(
            static_cast<float*>(phase_table->data),
            carrier,
            r.origin,
            r.spacing,
            bins);
        cuda_check(cudaGetLastError());
      }
      const auto inverse = static_cast<float>(1.0 / r.spacing);
      const auto span_phase = static_cast<float>(carrier * r.spacing);
      const dim3 block(16, 16);
      const dim3 grid((columns - 1) / 16 + 1, (rows - 1) / 16 + 1);
      for (std::int64_t first = 0; first < pulses; first += pulse_tile) {
        const int count = std::min<std::int64_t>(pulse_tile, pulses - first);
        const auto* slice = profiles + 2 * first * bins;
        if (use_lut) {
          experimental::
              block_taylor_expanded_fused_phase_lut_vectorized_kernel<<<grid, block, 0, stream>>>(
                  0,
                  columns,
                  rows,
                  count,
                  pulses,
                  r.origin,
                  r.spacing,
                  inverse,
                  span_phase,
                  accumulation,
                  nullptr,
                  xyz,
                  xyz + pixels,
                  xyz + 2 * pixels,
                  antenna.Data() + first,
                  r0.Data() + first,
                  slice,
                  static_cast<const float*>(phase_table->data),
                  bins);
        } else {
          experimental::block_taylor_expanded_fused_kernel<<<grid, block, 0, stream>>>(
              0,
              columns,
              rows,
              count,
              pulses,
              r.origin,
              r.spacing,
              inverse,
              carrier,
              accumulation,
              nullptr,
              xyz,
              xyz + pixels,
              xyz + 2 * pixels,
              antenna.Data() + first,
              r0.Data() + first,
              slice,
              bins);
        }
        cuda_check(cudaGetLastError());
      }
      if (!direct_image) {
        matx::copy(output, matx::as_type<Sample>(accumulated), executor);
        cuda_check(cudaGetLastError());
      }
      if (phase_table) phase_table->release();
      if (staging) staging->release();
      if (packed) packed->release();
      ranges.release();
      trajectory.release();
      planes.release();
    });
  }

  template void launch_experimental_backprojection<float, float>(curf_backprojection_backend,
                                                                 const BackprojectionRequest&,
                                                                 cudaStream_t);
  template void launch_experimental_backprojection<float, double>(curf_backprojection_backend,
                                                                  const BackprojectionRequest&,
                                                                  cudaStream_t);
  template void launch_experimental_backprojection<double, double>(curf_backprojection_backend,
                                                                   const BackprojectionRequest&,
                                                                   cudaStream_t);
}  // namespace curf::detail

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include <matx.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/complex>
#include <limits>
#include <mutex>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/processing/matx_guard.hpp"
#include "common/processing/requirements.hpp"
#include "common/processing/resources.hpp"
#include "signal/sar/backprojection/views.cuh"

namespace curf::detail {
  namespace {
    /// @brief Generate planar grid coordinates without materializing an interleaved geometry copy.
    class HeightMismatch : public matx::BaseOp<HeightMismatch> {
     public:
      using value_type = double;
      using matxop = bool;

      HeightMismatch(const BackprojectionRequest& request, bool zero)
          : grid_(request), zero_(zero), rows_(request.image.n0), columns_(request.image.n1) {}

      __host__ __device__ static constexpr int Rank() { return 1; }

      __host__ __device__ matx::index_t Size(int) const { return rows_ * columns_; }

      __host__ __device__ double operator()(matx::index_t pixel) const {
        const double z = grid_(pixel / columns_, pixel % columns_).z;
        return !::isfinite(z) || z != (zero_ ? 0.0 : grid_(0, 0).z);
      }

      template <typename Cap>
      __host__ __device__ auto operator()(matx::index_t pixel) const {
        return matx::detail::ApplyGeneratorVecFunc<Cap, double>(
            [this](matx::index_t p) { return (*this)(p); },
            pixel);
      }

      std::string str() const { return "SAR pixel height mismatch"; }

     private:
      AffineGrid<double> grid_;
      bool zero_;
      std::int64_t rows_, columns_;
    };

    template <typename Image>
    class InitialImage : public matx::BaseOp<InitialImage<Image>> {
     public:
      using value_type = typename Image::value_type;
      using matxop = bool;

      InitialImage(Image image, bool read) : image_(image), read_(read) {}
      __host__ __device__ static constexpr int Rank() { return 2; }
      __host__ __device__ matx::index_t Size(int axis) const { return image_.Size(axis); }
      __host__ __device__ value_type operator()(matx::index_t row, matx::index_t col) const {
        return read_ ? image_(row, col) : value_type{};
      }

     private:
      Image image_;
      bool read_;
    };

    template <matx::SarBpComputeType Compute, bool UseLut, bool Third, matx::SarBpPixelZMode Height>
    void submit_tile(auto image,
                     auto initial,
                     auto profiles,
                     auto positions,
                     auto pixels,
                     auto ranges,
                     double inverse,
                     double phase,
                     void* table,
                     cudaStream_t stream) {
      using Loose = matx::loose_compute_param_t<Compute>;
      using Inverse = matx::strict_or_ff_compute_param_t<Compute>;
      using Phase = matx::strict_compute_param_t<Compute>;
      const dim3 block(16, 16);
      const dim3 grid((image.Size(1) - 1) / block.x + 1, (image.Size(0) - 1) / block.y + 1);
      const auto submit = [&]<bool UnitStride>() {
        matx::SarBp<Compute,
                    decltype(image),
                    decltype(initial),
                    decltype(profiles),
                    decltype(positions),
                    decltype(pixels),
                    decltype(ranges),
                    UseLut,
                    UnitStride,
                    Third,
                    Height>
            <<<grid, block, 0, stream>>>(image,
                                         initial,
                                         profiles,
                                         positions,
                                         pixels,
                                         ranges,
                                         static_cast<Inverse>(inverse),
                                         static_cast<Phase>(phase),
                                         static_cast<cuda::std::complex<Loose>*>(table));
      };
      if (profiles.Stride(1) == 1 && positions.Stride(1) == 1) {
        submit.template operator()<true>();
      } else {
        submit.template operator()<false>();
      }
      cuda_check(cudaGetLastError());
    }

    template <matx::SarBpComputeType Compute, bool UseLut, bool Third = false>
    void submit_height(curf_midpoint_height_mode height, auto... args) {
      using Height = matx::SarBpPixelZMode;
      if (height == CURF_MIDPOINT_HEIGHT_ZERO) {
        submit_tile<Compute, UseLut, Third, Height::Zero>(args...);
      } else if (height == CURF_MIDPOINT_HEIGHT_FIXED) {
        submit_tile<Compute, UseLut, Third, Height::Fixed>(args...);
      } else {
        submit_tile<Compute, UseLut, Third, Height::Variable>(args...);
      }
    }

    template <matx::SarBpComputeType Compute>
    void submit_mode(const curf_midpoint_options& options, auto... args) {
      if constexpr (Compute == matx::SarBpComputeType::TaylorFast) {
        if (options.taylor_order == CURF_MIDPOINT_TAYLOR_THIRD_ORDER) {
          submit_height<Compute, true, true>(options.height_mode, args...);
        } else {
          submit_height<Compute, true>(options.height_mode, args...);
        }
      } else if constexpr (Compute == matx::SarBpComputeType::FloatFloat) {
        submit_height<Compute, true>(options.height_mode, args...);
      } else if (options.features & CURF_MIDPOINT_PHASE_LUT) {
        submit_height<Compute, true>(options.height_mode, args...);
      } else {
        submit_height<Compute, false>(options.height_mode, args...);
      }
    }

    template <typename G>
    double validate_request(const curf_midpoint_options& options,
                            const BackprojectionRequest& r,
                            cudaStream_t stream) {
      const double inverse = 1.0 / r.spacing;
      const double carrier = 4.0 * std::numbers::pi * (r.frequency / matx::SPEED_OF_LIGHT);
      const double half_span = r.spacing * (0.5 * (r.profiles.n1 - 1));
      const double bias = r.origin + half_span;
      const bool use_lut = options.features & CURF_MIDPOINT_PHASE_LUT;
      const bool double_mode = options.compute_mode == CURF_MIDPOINT_DOUBLE;
      if (!std::isfinite(r.spacing) || r.spacing <= 0 || !std::isfinite(r.frequency) ||
          r.frequency <= 0 || !std::isfinite(inverse) || !std::isfinite(carrier * bias) ||
          (use_lut &&
           (!std::isfinite(r.spacing * carrier) || !std::isfinite(half_span * carrier)))) {
        throw std::invalid_argument("Invalid SAR range sampling or carrier phase");
      }
      const auto mode = options.compute_mode;
      constexpr double float_max = std::numeric_limits<float>::max();
      const bool float_inverse = mode == CURF_MIDPOINT_FLOAT || mode == CURF_MIDPOINT_FLOAT_FLOAT ||
                                 mode == CURF_MIDPOINT_TAYLOR_FAST;
      if ((float_inverse && (inverse > float_max || static_cast<float>(inverse) == 0)) ||
          (use_lut && !double_mode && r.spacing * carrier > float_max) ||
          (mode == CURF_MIDPOINT_FLOAT &&
           ((!use_lut && carrier > float_max) ||
            (use_lut && (r.frequency > float_max || r.spacing > float_max))))) {
        throw std::invalid_argument("MatX float controls exceed finite range");
      }
      if ((!double_mode && r.profiles.n1 > (1 << 24)) || r.image.n0 > 16LL * 65535 ||
          r.image.n1 > std::numeric_limits<std::int32_t>::max()) {
        unsupported("MatX backprojection grid or range-bin capacity exceeded");
      }
      if (r.grid) {
        for (int axis = 0; axis < 3; ++axis) {
          for (int row = 0; row < 2; ++row) {
            for (int col = 0; col < 2; ++col) {
              const double point = r.grid->origin_m[axis] +
                                   row * (r.grid->rows - 1) * r.grid->row_step_m[axis] +
                                   col * (r.grid->columns - 1) * r.grid->column_step_m[axis];
              if (!std::isfinite(point) || std::abs(point) > std::numeric_limits<G>::max()) {
                throw std::invalid_argument("Grid expansion exceeds geometry storage precision");
              }
            }
          }
        }
      }
      if (!r.height_verified)
        validate_midpoint_height(options.height_mode, r.grid, r.points, stream);
      return bias;
    }
  }  // namespace

  void validate_midpoint_height(curf_midpoint_height_mode height,
                                const curf_image_grid* grid,
                                PointView points,
                                cudaStream_t stream) {
    if (height == CURF_MIDPOINT_HEIGHT_VARIABLE) return;
    const bool zero = height == CURF_MIDPOINT_HEIGHT_ZERO;
    if (grid) {
      if ((grid->rows > 1 && grid->row_step_m[2] != 0) ||
          (grid->columns > 1 && grid->column_step_m[2] != 0) || (zero && grid->origin_m[2] != 0)) {
        throw std::invalid_argument("Grid does not satisfy the requested pixel height");
      }
      return;
    }
    if (capture_info(stream).active()) {
      unsupported("Explicit-point height validation requires eager execution");
    }
    invoke_matx([&] {
      BackprojectionRequest request{};
      request.points = points;
      request.image.n0 = points.rows;
      request.image.n1 = points.columns;
      auto invalid = matx::make_tensor<int>({});
      (invalid = matx::any(HeightMismatch(request, zero) != 0.0)).run(stream);
      cuda_check(cudaStreamSynchronize(stream));
      if (invalid() != 0) {
        throw std::invalid_argument("Points do not satisfy the requested pixel height");
      }
    });
  }

  template <typename T, typename G>
  PreparedMidpoint prepare_backprojection_profile(const curf_midpoint_options& options,
                                                  const BackprojectionRequest& request,
                                                  cudaStream_t stream,
                                                  bool weighted) {
    using C = cuda::std::complex<T>;
    const NearestRounding rounding;
    const double bias = validate_request<G>(options, request, stream);
    if (request.profiles.n0 == 0 || request.profiles.n1 == 1) return {bias};
    auto& device = resource_cache().device();
    cudaMemPool_t pool;
    {
      std::lock_guard lock(device.mutex);
      device.prepare(capture_info(stream).active());
      pool = device.pool;
    }
    const auto pulses = request.profiles.n0;
    const auto bins = request.profiles.n1;
    const auto rows = request.image.n0;
    const auto columns = request.image.n1;
    constexpr std::int64_t tile_pulses = 1024;
    const auto range_bytes = checked_span_multiply(pulses, sizeof(double));
    const auto image_bytes =
        bias == 0 ? 0
                  : compact_storage_bytes(std::array<std::int64_t, 2>{rows, columns}, sizeof(C));
    const auto weighted_bytes =
        weighted ? compact_storage_bytes(
                       std::array<std::int64_t, 2>{std::min(pulses, tile_pulses), bins},
                       sizeof(C))
                 : 0;
    const auto mode = options.compute_mode;
    const bool use_lut = options.features & CURF_MIDPOINT_PHASE_LUT;
    const auto lut_bytes = use_lut ? checked_span_multiply(bins,
                                                           mode == CURF_MIDPOINT_DOUBLE
                                                               ? sizeof(cuda::std::complex<double>)
                                                               : sizeof(cuda::std::complex<float>))
                                   : 0;

    return {bias, pool, range_bytes, image_bytes, weighted_bytes, lut_bytes};
  }

  template <typename T, typename G>
  void launch_backprojection_profile(const curf_midpoint_options& options,
                                     const BackprojectionRequest& request,
                                     const PreparedMidpoint& prepared,
                                     cudaStream_t stream) {
    using C = cuda::std::complex<T>;
    using Mode = matx::SarBpComputeType;
    const NearestRounding rounding;
    invoke_matx([&] {
      const auto [bias, pool, range_bytes, image_bytes, weighted_bytes, lut_bytes] = prepared;
      auto output = matrix_view<C>(request.image);
      const auto executor = matx::cudaExecutor{stream};
      if (request.profiles.n0 == 0 || request.profiles.n1 == 1) {
        if (!request.accumulate) matx::copy(output, matx::zeros<C>(output.Shape()), executor);
        cuda_check(cudaGetLastError());
        return;
      }

      const auto pulses = request.profiles.n0;
      const auto bins = request.profiles.n1;
      const auto rows = request.image.n0;
      const auto columns = request.image.n1;
      constexpr std::int64_t tile_pulses = 1024;
      const auto mode = options.compute_mode;
      const bool use_lut = options.features & CURF_MIDPOINT_PHASE_LUT;
      const double inverse = 1.0 / request.spacing;
      const double carrier = 4.0 * std::numbers::pi * (request.frequency / matx::SPEED_OF_LIGHT);
      const double phase = use_lut ? request.spacing * carrier : carrier;
      AsyncMemory range_memory(range_bytes, pool, stream);
      std::optional<AsyncMemory> image_memory, weighted_memory, lut;
      if (image_bytes) image_memory.emplace(image_bytes, pool, stream);
      if (weighted_bytes) weighted_memory.emplace(weighted_bytes, pool, stream);
      if (lut_bytes) lut.emplace(lut_bytes, pool, stream);
      void* table = lut ? lut->data : nullptr;
      auto* ranges = static_cast<double*>(range_memory.data);
      auto r0 = matx::detail::tensor_impl_t<double, 1>(ranges,
                                                       cuda::std::array<matx::index_t, 1>{pulses});
      (r0 = ReferenceRanges<G>(request.positions, request.references, bias)).run(stream);
      cuda_check(cudaGetLastError());

      if (use_lut) {
        const int blocks = (bins - 1) / 128 + 1;
        if (mode == CURF_MIDPOINT_DOUBLE) {
          matx::SarBpFillPhaseLUT<double, double>
              <<<blocks, 128, 0, stream>>>(static_cast<cuda::std::complex<double>*>(table),
                                           request.frequency,
                                           request.spacing,
                                           bins);
        } else if (mode == CURF_MIDPOINT_FLOAT) {
          matx::SarBpFillPhaseLUT<float, float>
              <<<blocks, 128, 0, stream>>>(static_cast<cuda::std::complex<float>*>(table),
                                           static_cast<float>(request.frequency),
                                           static_cast<float>(request.spacing),
                                           bins);
        } else {
          matx::SarBpFillPhaseLUT<double, float>
              <<<blocks, 128, 0, stream>>>(static_cast<cuda::std::complex<float>*>(table),
                                           request.frequency,
                                           request.spacing,
                                           bins);
        }
        cuda_check(cudaGetLastError());
      }

      auto image =
          bias == 0 ? output
                    : matrix_view<C>(TensorView{image_memory->data, rows, columns, columns, 1, {}});
      const AffineGrid<G> pixels(request);
      for (std::int64_t first = 0; first < pulses; first += tile_pulses) {
        const auto count = std::min(tile_pulses, pulses - first);
        auto profiles =
            request.weights.data
                ? matrix_view<C>(TensorView{weighted_memory->data, count, bins, bins, 1, {}})
                : matrix_view<C>(request.profiles, first, count);
        if (request.weights.data) {
          matx::copy(profiles,
                     WeightedProfiles<T>(request.profiles, request.weights, first, count),
                     executor);
          cuda_check(cudaGetLastError());
        }
        const auto positions = matrix_view<G>(request.positions, first, count);
        const auto reference =
            matx::detail::tensor_impl_t<double, 1>(ranges + first,
                                                   cuda::std::array<matx::index_t, 1>{count});
        const InitialImage initial(image, first != 0 || (bias == 0 && request.accumulate));
        const auto submit = [&]<Mode Compute>() {
          submit_mode<Compute>(options,
                               image,
                               initial,
                               profiles,
                               positions,
                               pixels,
                               reference,
                               inverse,
                               phase,
                               table,
                               stream);
        };
        switch (mode) {
          case CURF_MIDPOINT_DOUBLE:
            submit.template operator()<Mode::Double>();
            break;
          case CURF_MIDPOINT_MIXED:
            submit.template operator()<Mode::Mixed>();
            break;
          case CURF_MIDPOINT_FLOAT:
            submit.template operator()<Mode::Float>();
            break;
          case CURF_MIDPOINT_FLOAT_FLOAT:
            submit.template operator()<Mode::FloatFloat>();
            break;
          case CURF_MIDPOINT_TAYLOR_FAST:
            submit.template operator()<Mode::TaylorFast>();
            break;
        }
      }
      if (bias != 0) {
        const double angle = carrier * bias;
        const C correction(static_cast<T>(std::cos(angle)), static_cast<T>(std::sin(angle)));
        if (request.accumulate) {
          (output = output + image * correction).run(stream);
        } else {
          (output = image * correction).run(stream);
        }
        cuda_check(cudaGetLastError());
      }
      if (lut) lut->release();
      if (weighted_memory) weighted_memory->release();
      if (image_memory) image_memory->release();
      range_memory.release();
    });
  }

  template PreparedMidpoint prepare_backprojection_profile<float, float>(
      const curf_midpoint_options&,
      const BackprojectionRequest&,
      cudaStream_t,
      bool);
  template void launch_backprojection_profile<float, float>(const curf_midpoint_options&,
                                                            const BackprojectionRequest&,
                                                            const PreparedMidpoint&,
                                                            cudaStream_t);
  template PreparedMidpoint prepare_backprojection_profile<float, double>(
      const curf_midpoint_options&,
      const BackprojectionRequest&,
      cudaStream_t,
      bool);
  template void launch_backprojection_profile<float, double>(const curf_midpoint_options&,
                                                             const BackprojectionRequest&,
                                                             const PreparedMidpoint&,
                                                             cudaStream_t);
  template PreparedMidpoint prepare_backprojection_profile<double, double>(
      const curf_midpoint_options&,
      const BackprojectionRequest&,
      cudaStream_t,
      bool);
  template void launch_backprojection_profile<double, double>(const curf_midpoint_options&,
                                                              const BackprojectionRequest&,
                                                              const PreparedMidpoint&,
                                                              cudaStream_t);
}  // namespace curf::detail

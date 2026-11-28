// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_SRC_DETAIL_BACKPROJECTION_VIEWS_CUH_
#define CURF_SRC_DETAIL_BACKPROJECTION_VIEWS_CUH_

#include <matx.h>

#include <cfenv>  // NOLINT(build/c++11): standard C++20 rounding-environment control.
#include <cstdint>
#include <cuda/std/array>
#include <cuda/std/complex>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "signal/sar/backprojection/backprojection.hpp"

namespace curf::detail {
  /// @brief Keep host profile conversions independent of the caller's floating rounding mode.
  class NearestRounding {
   public:
    NearestRounding() : previous_(std::fegetround()) {
      if (previous_ == -1 || (previous_ != FE_TONEAREST && std::fesetround(FE_TONEAREST) != 0))
        throw std::runtime_error("Cannot establish nearest-even host rounding");
    }

    ~NearestRounding() {
      if (previous_ != FE_TONEAREST) static_cast<void>(std::fesetround(previous_));
    }

   private:
    int previous_;
  };

  /// @brief Expand the affine lattice with the original operator's double-then-storage
  /// arithmetic.
  template <typename G>
  class AffineGrid : public matx::BaseOp<AffineGrid<G>> {
   public:
    using value_type = std::conditional_t<std::is_same_v<G, double>, double3, float3>;
    using matxop = bool;

    explicit AffineGrid(const BackprojectionRequest& request)
        : rows_(request.image.n0), columns_(request.image.n1), points_(request.points) {
      if (request.grid) {
        // Copy only numerical lattice fields; inactive frame metadata is not a GPU input.
        for (int axis = 0; axis < 3; ++axis) {
          origin_[axis] = request.grid->origin_m[axis];
          row_[axis] = request.grid->row_step_m[axis];
          column_[axis] = request.grid->column_step_m[axis];
        }
      }
    }

    __host__ __device__ static constexpr int Rank() { return 2; }

    __host__ __device__ matx::index_t Size(int axis) const { return axis == 0 ? rows_ : columns_; }

    __host__ __device__ value_type operator()(matx::index_t row, matx::index_t col) const {
      G xyz[3];
      for (int axis = 0; axis < 3; ++axis) {
        if (points_.data) {
          const auto index =
              row * points_.row_stride + col * points_.column_stride + axis * points_.axis_stride;
          xyz[axis] = points_.bits == 32
                          ? static_cast<G>(static_cast<const float*>(points_.data)[index])
                          : static_cast<G>(static_cast<const double*>(points_.data)[index]);
        } else {
          xyz[axis] = static_cast<G>(origin_[axis] + static_cast<double>(row) * row_[axis] +
                                     static_cast<double>(col) * column_[axis]);
        }
      }
      return {xyz[0], xyz[1], xyz[2]};
    }

    std::string str() const { return "affine SAR grid"; }

   private:
    double origin_[3]{}, row_[3]{}, column_[3]{};
    PointView points_;
    std::int64_t rows_, columns_;
  };

  /// @brief Prepare reference slant ranges once per pulse, in double as in the source operator.
  template <typename G>
  class ReferenceRanges : public matx::BaseOp<ReferenceRanges<G>> {
   public:
    using value_type = double;
    using matxop = bool;

    ReferenceRanges(TensorView positions, TensorView references, double bias)
        : positions_(positions), references_(references), bias_(bias) {}

    __host__ __device__ static constexpr int Rank() { return 1; }

    __host__ __device__ matx::index_t Size(int) const { return positions_.n0; }

    __host__ __device__ double operator()(matx::index_t p) const {
      double delta[3];
      for (int axis = 0; axis < 3; ++axis) {
        delta[axis] = static_cast<double>(static_cast<const G*>(
                          positions_.data)[p * positions_.s0 + axis * positions_.s1]) -
                      static_cast<double>(static_cast<const G*>(
                          references_.data)[p * references_.s0 + axis * references_.s1]);
      }
      return ::sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2]) + bias_;
    }

    template <typename CapType>
    __host__ __device__ auto operator()(matx::index_t p) const {
      return matx::detail::ApplyGeneratorVecFunc<CapType, double>(
          [this](matx::index_t i) { return (*this)(i); },
          p);
    }

    std::string str() const { return "reference slant ranges"; }

   private:
    TensorView positions_, references_;
    double bias_;
  };

  /// @brief Apply sample-precision pulse weights before interpolation without materializing
  /// profiles.
  template <typename T>
  class WeightedProfiles : public matx::BaseOp<WeightedProfiles<T>> {
   public:
    using value_type = cuda::std::complex<T>;
    using matxop = bool;

    WeightedProfiles(TensorView profiles, TensorView weights, std::int64_t first, std::int64_t n)
        : profiles_(profiles), weights_(weights), first_(first), n_(n) {}

    __host__ __device__ static constexpr int Rank() { return 2; }

    __host__ __device__ matx::index_t Size(int axis) const { return axis == 0 ? n_ : profiles_.n1; }

    __host__ __device__ value_type operator()(matx::index_t p, matx::index_t bin) const {
      const auto sample = static_cast<const value_type*>(
          profiles_.data)[(first_ + p) * profiles_.s0 + bin * profiles_.s1];
      const T weight = static_cast<const T*>(weights_.data)[(first_ + p) * weights_.s0];
      return {sample.real() * weight, sample.imag() * weight};
    }

    template <typename Cap>
    __host__ __device__ auto operator()(matx::index_t p, matx::index_t bin) const {
      return matx::detail::ApplyGeneratorVecFunc<Cap, value_type>(
          [this, p](matx::index_t k) { return (*this)(p, k); },
          bin);
    }

    std::string str() const { return "weighted SAR profiles"; }

   private:
    TensorView profiles_, weights_;
    std::int64_t first_, n_;
  };

  /// @brief Describe borrowed payload storage without MatX allocation or reference-count
  /// ownership.
  template <typename T>
  auto matrix_view(const TensorView& view, std::int64_t first = 0, std::int64_t n = -1) {
    return matx::detail::tensor_impl_t<T, 2>(
        static_cast<T*>(view.data) + first * view.s0,
        cuda::std::array<matx::index_t, 2>{n < 0 ? view.n0 : n, view.n1},
        cuda::std::array<matx::index_t, 2>{view.s0, view.s1});
  }

}  // namespace curf::detail

#endif  // CURF_SRC_DETAIL_BACKPROJECTION_VIEWS_CUH_

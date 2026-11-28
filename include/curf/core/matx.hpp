// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Non-owning MatX tensor views over SDK tensors and leased storage.
 *
 * Include only from CUDA translation units; the core library does not need
 * MatX. A view holds the lease so the storage outlives the MatX tensor.
 */
#pragma once

#include <matx.h>

#include <array>
#include <cstdint>
#include <curf/core/tensor.hpp>
#include <limits>
#include <memory>
#include <new>
#include <type_traits>

namespace curf {
  template <typename T, int Rank>
  class MatXView;

  /**
   * Wraps a validated public view whose storage `lease` holds; the result
   * keeps a copy of the lease. Errors of validate_dense_view and dense_layout
   * pass through; a device or memory category that differs from the lease, a
   * dtype or rank that differs from T and Rank, or data outside the lease's
   * requested bytes or misaligned for T is invalid_argument. An unsupported
   * element type, empty storage or a span beyond MatX 32-bit indexing is
   * not_supported. `output` is unchanged on failure.
   */
  template <typename T, int Rank>
  Status make_matx_view(const TensorView& view,
                        const AllocationLease& lease,
                        MatXView<T, Rank>& output) noexcept;
  /**
   * Wraps a strided Tensor or view and keeps a copy of its lease. An empty
   * tensor is invalid_argument; otherwise the rules of the TensorView overload
   * apply, without the public dense-view checks.
   */
  template <typename T, int Rank>
  Status make_matx_view(const Tensor& tensor, MatXView<T, Rank>& output) noexcept;

  /**
   * Move-only, non-owning MatX tensor plus the lease that keeps its storage
   * reserved. The MatX tensor must not be used after the view is reset or
   * destroyed; queued work also needs the lease's stream registration.
   */
  template <typename T, int Rank>
  class MatXView {
    static_assert(Rank >= 0 && Rank <= kMaxTensorRank);

   public:
    /** The MatX tensor type this view holds. */
    using Native = matx::tensor_t<T, Rank>;

    MatXView() noexcept = default;
    /// @{
    /** Moves the tensor and its lease; `other` becomes empty. */
    MatXView(MatXView&& other) noexcept = default;
    MatXView& operator=(MatXView&& other) noexcept = default;
    /// @}
    MatXView(const MatXView&) = delete;
    MatXView& operator=(const MatXView&) = delete;
    /** True when the view holds a tensor. */
    bool valid() const noexcept { return static_cast<bool>(tensor_); }
    /** The MatX tensor; requires valid(). */
    Native& tensor() noexcept { return *tensor_; }
    /** The MatX tensor; requires valid(). */
    const Native& tensor() const noexcept { return *tensor_; }
    /** A copy of the storage lease. */
    AllocationLease lease() const noexcept { return lease_; }
    /** Drops the MatX tensor and this view's share of the lease. */
    void reset() noexcept {
      tensor_.reset();
      lease_.reset();
    }

   private:
    // Declared first so it is destroyed last, after the non-owning MatX tensor.
    AllocationLease lease_;
    std::unique_ptr<Native> tensor_;

    template <typename U, int R>
    friend Status make_matx_view(const TensorView& view,
                                 const AllocationLease& lease,
                                 MatXView<U, R>& output) noexcept;
    template <typename U, int R>
    friend Status make_matx_view(const Tensor& tensor, MatXView<U, R>& output) noexcept;
  };

  namespace detail {
    // DType for a MatX element type, or 255 when the type is unsupported.
    template <typename T>
    constexpr DType matx_dtype() noexcept {
      if constexpr (std::is_same_v<T, float>)
        return DType::f32;
      else if constexpr (std::is_same_v<T, double>)
        return DType::f64;
      else if constexpr (std::is_same_v<T, c64>)
        return DType::c64;
      else if constexpr (std::is_same_v<T, c128>)
        return DType::c128;
      else if constexpr (std::is_same_v<T, std::int8_t>)
        return DType::i8;
      else if constexpr (std::is_same_v<T, std::int16_t>)
        return DType::i16;
      else if constexpr (std::is_same_v<T, std::int32_t>)
        return DType::i32;
      else if constexpr (std::is_same_v<T, std::int64_t>)
        return DType::i64;
      else if constexpr (std::is_same_v<T, std::uint8_t>)
        return DType::u8;
      else if constexpr (std::is_same_v<T, std::uint16_t>)
        return DType::u16;
      else if constexpr (std::is_same_v<T, std::uint32_t>)
        return DType::u32;
      else if constexpr (std::is_same_v<T, std::uint64_t>)
        return DType::u64;
      else
        return static_cast<DType>(255);
    }

    // Fills MatX shape and strides from the layout and checks that the whole
    // span fits the native 32-bit admission limit and the lease's requested bytes.
    template <typename T, int Rank>
    Status matx_descriptor(void* data,
                           DType dtype,
                           const TensorLayout& layout,
                           const AllocationLease& lease,
                           cuda::std::array<matx::index_t, Rank>& shape,
                           cuda::std::array<matx::index_t, Rank>& strides) noexcept {
      static_assert(Rank >= 0 && Rank <= kMaxTensorRank);
      if constexpr (matx_dtype<T>() == static_cast<DType>(255))
        return failure(StatusCode::not_supported, "dtype is not a supported MatX arithmetic type");
      if (dtype != matx_dtype<T>() || layout.rank != Rank)
        return failure(StatusCode::invalid_argument,
                       "MatX type or rank differs from tensor metadata");
      if (!data || !lease.valid() || layout.elements == 0)
        return failure(StatusCode::not_supported, "MatX view requires nonempty leased storage");

      constexpr std::size_t max_index =
          static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max());
      if (layout.elements > max_index)
        return failure(StatusCode::not_supported,
                       "MatX tensor element count exceeds 32-bit indexing");

      std::size_t last_element = 0;
      for (int i = 0; i < Rank; ++i) {
        if (layout.shape[i] < 0 || layout.strides[i] < 0 ||
            static_cast<std::size_t>(layout.shape[i]) > max_index ||
            static_cast<std::size_t>(layout.strides[i]) > max_index)
          return failure(StatusCode::not_supported, "MatX shape or stride exceeds 32-bit indexing");
        const std::size_t count = static_cast<std::size_t>(layout.shape[i] - 1);
        const std::size_t stride = static_cast<std::size_t>(layout.strides[i]);
        if (count != 0 && stride > max_index / count)
          return failure(StatusCode::not_supported, "MatX stride product exceeds 32-bit indexing");
        const std::size_t contribution = count * stride;
        if (contribution > max_index - last_element)
          return failure(StatusCode::not_supported, "MatX tensor span exceeds 32-bit indexing");
        last_element += contribution;
        shape[i] = static_cast<matx::index_t>(layout.shape[i]);
        strides[i] = static_cast<matx::index_t>(layout.strides[i]);
      }
      if (last_element == max_index)
        return failure(StatusCode::not_supported,
                       "MatX tensor span extent exceeds 32-bit indexing");

      const std::uintptr_t base = reinterpret_cast<std::uintptr_t>(lease.data());
      const std::uintptr_t pointer = reinterpret_cast<std::uintptr_t>(data);
      if (pointer < base || pointer - base > lease.requested_bytes())
        return failure(StatusCode::invalid_argument,
                       "MatX data pointer is outside its allocation lease");
      const std::size_t available = lease.requested_bytes() - (pointer - base);
      if (pointer % alignof(T) != 0 || last_element + 1 > available / sizeof(T))
        return failure(StatusCode::invalid_argument,
                       "MatX span or alignment does not match allocation lease");
      return success();
    }
  }  // namespace detail

  template <typename T, int Rank>
  Status make_matx_view(const TensorView& view,
                        const AllocationLease& lease,
                        MatXView<T, Rank>& output) noexcept {
    Status status = validate_dense_view(view);
    if (!is_ok(status)) return status;
    if (view.device != lease.device() || view.device_id != lease.device_id())
      return failure(StatusCode::invalid_argument, "MatX view and lease memory categories differ");
    TensorLayout layout;
    status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
    if (!is_ok(status)) return status;
    cuda::std::array<matx::index_t, Rank> shape{}, strides{};
    status = detail::matx_descriptor<T, Rank>(view.data, view.dtype, layout, lease, shape, strides);
    if (!is_ok(status)) return status;

    try {
      MatXView<T, Rank> value;
      value.lease_ = lease;
      auto descriptor = [&]() {
        if constexpr (Rank == 0)
          return matx::DefaultDescriptor<0>{};
        else
          return matx::DefaultDescriptor<Rank>{std::move(shape), std::move(strides)};
      }();
      value.tensor_ = std::make_unique<typename MatXView<T, Rank>::Native>(
          matx::make_tensor<T, decltype(descriptor)>(static_cast<T*>(view.data),
                                                     std::move(descriptor),
                                                     false));
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "MatX wrapper allocation failed");
    } catch (...) {
      return failure(StatusCode::invalid_argument, "MatX descriptor construction failed");
    }
  }

  template <typename T, int Rank>
  Status make_matx_view(const Tensor& tensor, MatXView<T, Rank>& output) noexcept {
    if (!tensor.valid()) return failure(StatusCode::invalid_argument, "empty tensor owner");
    const AllocationLease lease = tensor.lease();
    cuda::std::array<matx::index_t, Rank> shape{}, strides{};
    Status status = detail::matx_descriptor<T, Rank>(tensor.data(),
                                                     tensor.dtype(),
                                                     tensor.layout(),
                                                     lease,
                                                     shape,
                                                     strides);
    if (!is_ok(status)) return status;

    try {
      MatXView<T, Rank> value;
      value.lease_ = lease;
      auto descriptor = [&]() {
        if constexpr (Rank == 0)
          return matx::DefaultDescriptor<0>{};
        else
          return matx::DefaultDescriptor<Rank>{std::move(shape), std::move(strides)};
      }();
      value.tensor_ = std::make_unique<typename MatXView<T, Rank>::Native>(
          matx::make_tensor<T, decltype(descriptor)>(static_cast<T*>(tensor.data()),
                                                     std::move(descriptor),
                                                     false));
      output = std::move(value);
      return success();
    } catch (const std::bad_alloc&) {
      return failure(StatusCode::out_of_memory, "MatX wrapper allocation failed");
    } catch (...) {
      return failure(StatusCode::invalid_argument, "MatX descriptor construction failed");
    }
  }

  template <typename T, int Rank>
  Status Tensor::matx(MatXView<T, Rank>& output) const noexcept {
    return make_matx_view<T, Rank>(*this, output);
  }
}  // namespace curf

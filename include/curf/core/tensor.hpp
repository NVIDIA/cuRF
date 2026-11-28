// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Pool-backed tensors with strided views, and dense layout helpers.
 */
#pragma once

#include <array>
#include <cstddef>
#include <curf/core/allocator.hpp>
#include <span>

namespace curf {
  template <typename T, int Rank>
  class MatXView;

  /** Shape, element strides and sizes of a tensor or tensor view. */
  struct TensorLayout {
    std::uint8_t rank = 0;
    std::array<std::int64_t, kMaxTensorRank> shape{};  ///< The first `rank` entries; the rest 0.
    /** Element strides; zero broadcasts a dimension. */
    std::array<std::int64_t, kMaxTensorRank> strides{};
    std::size_t elements = 0;  ///< Product of the shape; 1 at rank 0.
    std::size_t bytes = 0;     ///< elements times the dtype size, for a strided view as well.
  };

  /** Bytes per element of `dtype`, or 0 for an unknown value. */
  CURF_CORE_EXPORT std::size_t dtype_size(DType dtype) noexcept;
  /**
   * Fills `output` with the dense row-major layout of `shape`. An unknown
   * dtype, a rank above kMaxTensorRank, a negative dimension or an element or
   * byte count beyond int64 range is invalid_argument; `output` is unchanged
   * on failure.
   */
  CURF_CORE_EXPORT Status dense_layout(DType dtype,
                                       std::span<const std::int64_t> shape,
                                       TensorLayout& output) noexcept;
  /**
   * Checks a public view: rank, reserved field, dtype, device ID, nonnull data
   * for nonempty tensors and zero unused dimensions (invalid_argument), and
   * 256-byte alignment of CUDA data (not_supported). An all-zero view is a
   * valid absent tensor. A CUDA view queries the device count, so a CUDA
   * failure is reported as such.
   */
  CURF_CORE_EXPORT Status validate_dense_view(const TensorView& view) noexcept;

  /**
   * Pool-backed tensor or strided view. Shares its storage lease with every
   * copy and view, so the storage stays reserved until the last copy is gone
   * and the streams it recorded have passed (see AllocationLease). Not
   * thread-safe for concurrent mutation of one object.
   */
  class CURF_CORE_EXPORT Tensor {
   public:
    Tensor() noexcept = default;
    /** Shares the lease; both tensors refer to the same storage. */
    Tensor(const Tensor&) = default;
    /** Shares the lease; both tensors refer to the same storage. */
    Tensor& operator=(const Tensor&) = default;
    /** Takes the lease; `other` becomes invalid. */
    Tensor(Tensor&& other) noexcept;
    /** Takes the lease; `other` becomes invalid. */
    Tensor& operator=(Tensor&& other) noexcept;

    /**
     * Allocates a dense row-major tensor of `shape` from `pool` on `stream`
     * (see MemoryPool::acquire for stream and capture rules). Returns
     * dense_layout's and acquire's errors; `output` is unchanged on failure.
     */
    static Status allocate(MemoryPool& pool,
                           DType dtype,
                           std::span<const std::int64_t> shape,
                           const Stream& stream,
                           Tensor& output) noexcept;
    /** allocate() with a default Stream, for host and pinned pools. */
    static Status allocate(MemoryPool& pool,
                           DType dtype,
                           std::span<const std::int64_t> shape,
                           Tensor& output) noexcept;
    /**
     * A strided view that shares this tensor's lease. byte_offset is relative
     * to this tensor's data and must be an element multiple. An empty owner,
     * mismatched shape and stride ranks, an overflow or a view that leaves
     * the requested bytes is invalid_argument; a negative stride is
     * not_supported.
     */
    Status view(std::span<const std::int64_t> shape,
                std::span<const std::int64_t> strides,
                std::size_t byte_offset,
                Tensor& output) const noexcept;
    /**
     * Fills a public view and the lease that keeps its storage alive. An empty
     * owner is invalid_argument; a non-dense layout or CUDA data off a
     * 256-byte boundary is not_supported.
     */
    Status dense_view(TensorView& output, AllocationLease& lease) const noexcept;
    /** Registers a consumer stream on the lease; see AllocationLease::record_use. */
    Status record_use(const Stream& stream) const noexcept { return lease_.record_use(stream); }
    /** Registers a consumer stream on the lease; see AllocationLease::record_use. */
    Status record_use(cudaStream_t stream) const noexcept { return lease_.record_use(stream); }
    /** Makes `stream` wait for the storage; see AllocationLease::wait_ready. */
    Status wait_ready(const Stream& stream) const noexcept { return lease_.wait_ready(stream); }
    /** A copy of the storage lease. */
    AllocationLease lease() const noexcept { return lease_; }
    /** First element, or null without storage. */
    void* data() const noexcept;
    /** Element type. */
    DType dtype() const noexcept { return dtype_; }
    /** Memory kind of the storage. */
    Device device() const noexcept { return device_; }
    /** Logical CUDA device of the storage, or -1 for host and host_pinned. */
    int device_id() const noexcept { return device_id_; }
    /** Rank, shape, element strides, element count and byte size. */
    const TensorLayout& layout() const noexcept { return layout_; }
    /** True for a valid row-major layout; dimensions of extent 0 or 1 may carry any stride. */
    bool dense() const noexcept;
    /** True once allocate or view has filled this object. */
    bool valid() const noexcept { return initialized_; }
    /**
     * Bridges to a typed MatX view; include curf/core/matx.hpp in a CUDA
     * translation unit for the definition.
     */
    template <typename T, int Rank>
    Status matx(MatXView<T, Rank>& output) const noexcept;
    /** Drops this object's share of the lease. */
    void reset() noexcept { *this = Tensor{}; }

   private:
    AllocationLease lease_;
    TensorLayout layout_;
    DType dtype_ = DType::f32;
    Device device_ = Device::host;
    int device_id_ = -1;
    std::size_t byte_offset_ = 0;
    bool initialized_ = false;
  };
}  // namespace curf

// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
/**
 * @file
 * @brief Tensor layouts, strided views over pool leases, and public view validation.
 *
 * Every byte and element count is checked against int64 range before use.
 */
#include <cstdint>
#include <curf/core/tensor.hpp>
#include <limits>
#include <utility>

namespace curf {
  namespace {
    constexpr std::size_t kMaxSize =
        static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max());

    // result = left * right, or false when the product exceeds kMaxSize.
    bool multiply(std::size_t left, std::size_t right, std::size_t& result) noexcept {
      if (right != 0 && left > kMaxSize / right) return false;
      result = left * right;
      return true;
    }

    bool cuda_memory(Device device) noexcept {
      return device == Device::cuda || device == Device::cuda_managed;
    }
  }  // namespace

  std::size_t dtype_size(DType dtype) noexcept {
    switch (dtype) {
      case DType::f32:
        return sizeof(float);
      case DType::f64:
        return sizeof(double);
      case DType::c64:
        return sizeof(c64);
      case DType::c128:
        return sizeof(c128);
      case DType::ci16:
        return sizeof(ci16);
      case DType::i8:
      case DType::u8:
      case DType::boolean:
        return 1;
      case DType::i16:
      case DType::u16:
      case DType::f16:
        return 2;
      case DType::i32:
      case DType::u32:
        return 4;
      case DType::i64:
      case DType::u64:
        return 8;
    }
    return 0;
  }

  Status dense_layout(DType dtype,
                      std::span<const std::int64_t> shape,
                      TensorLayout& output) noexcept {
    const std::size_t element_size = dtype_size(dtype);
    if (element_size == 0) return failure(StatusCode::invalid_argument, "unknown tensor dtype");
    if (shape.size() > kMaxTensorRank)
      return failure(StatusCode::invalid_argument, "tensor rank exceeds five");
    for (std::int64_t dimension : shape)
      if (dimension < 0) return failure(StatusCode::invalid_argument, "negative tensor dimension");

    // Row-major strides, innermost dimension last.
    TensorLayout value;
    value.rank = static_cast<std::uint8_t>(shape.size());
    std::size_t product = 1;
    for (std::size_t i = shape.size(); i > 0; --i) {
      value.shape[i - 1] = shape[i - 1];
      value.strides[i - 1] = static_cast<std::int64_t>(product);
      if (!multiply(product, static_cast<std::size_t>(shape[i - 1]), product))
        return failure(StatusCode::invalid_argument, "tensor shape product overflows");
    }
    value.elements = product;
    if (!multiply(product, element_size, value.bytes))
      return failure(StatusCode::invalid_argument, "tensor byte count overflows");
    output = value;
    return success();
  }

  Status validate_dense_view(const TensorView& view) noexcept {
    // An all-zero host view stands for an absent tensor.
    if (!view.data && view.rank == 0 && view.reserved == 0 && view.device_id == 0 &&
        view.device == Device::host && view.dtype == DType::f32) {
      bool absent = true;
      for (std::int64_t dimension : view.shape) absent = absent && dimension == 0;
      if (absent) return success();
    }

    if (view.rank > kMaxTensorRank || view.reserved != 0)
      return failure(StatusCode::invalid_argument, "invalid public tensor rank or reserved field");
    TensorLayout layout;
    Status status = dense_layout(view.dtype, {view.shape, view.rank}, layout);
    if (!is_ok(status)) return status;

    switch (view.device) {
      case Device::host:
      case Device::host_pinned:
        if (view.device_id != -1)
          return failure(StatusCode::invalid_argument, "host tensor requires device ID -1");
        break;
      case Device::cuda:
      case Device::cuda_managed: {
        int count = 0;
        status = cuda_status(cudaGetDeviceCount(&count));
        if (!is_ok(status)) return status;
        if (view.device_id < 0 || view.device_id >= count)
          return failure(StatusCode::invalid_argument, "public tensor CUDA device out of range");
        if (reinterpret_cast<std::uintptr_t>(view.data) % 256 != 0)
          return failure(StatusCode::not_supported,
                         "public CUDA tensor needs 256-byte aligned data");
        break;
      }
      default:
        return failure(StatusCode::invalid_argument, "unknown public tensor memory category");
    }

    if (layout.bytes != 0 && !view.data)
      return failure(StatusCode::invalid_argument, "nonempty public tensor has null data");
    for (std::size_t i = view.rank; i < kMaxTensorRank; ++i)
      if (view.shape[i] != 0)
        return failure(StatusCode::invalid_argument,
                       "unused public tensor dimensions must be zero");
    return success();
  }

  Status Tensor::allocate(MemoryPool& pool,
                          DType dtype,
                          std::span<const std::int64_t> shape,
                          const Stream& stream,
                          Tensor& output) noexcept {
    Tensor value;
    Status status = dense_layout(dtype, shape, value.layout_);
    if (!is_ok(status)) return status;
    status = pool.acquire(value.layout_.bytes, stream, value.lease_);
    if (!is_ok(status)) return status;
    value.dtype_ = dtype;
    value.device_ = pool.device();
    value.device_id_ = pool.device_id();
    value.initialized_ = true;
    output = std::move(value);
    return success();
  }

  Status Tensor::allocate(MemoryPool& pool,
                          DType dtype,
                          std::span<const std::int64_t> shape,
                          Tensor& output) noexcept {
    return allocate(pool, dtype, shape, Stream{}, output);
  }

  Tensor::Tensor(Tensor&& other) noexcept { *this = std::move(other); }

  Tensor& Tensor::operator=(Tensor&& other) noexcept {
    if (this != &other) {
      lease_ = std::move(other.lease_);
      layout_ = other.layout_;
      dtype_ = other.dtype_;
      device_ = other.device_;
      device_id_ = other.device_id_;
      byte_offset_ = other.byte_offset_;
      initialized_ = other.initialized_;
      other.layout_ = {};
      other.byte_offset_ = 0;
      other.initialized_ = false;
    }
    return *this;
  }

  void* Tensor::data() const noexcept {
    if (!lease_.data()) return nullptr;
    return static_cast<std::byte*>(lease_.data()) + byte_offset_;
  }

  // Dimensions of extent 0 or 1 may carry any stride.
  bool Tensor::dense() const noexcept {
    if (!initialized_) return false;
    if (layout_.elements == 0) return true;
    std::size_t stride = 1;
    for (std::size_t i = layout_.rank; i > 0; --i) {
      const std::int64_t dimension = layout_.shape[i - 1];
      if (dimension > 1 && layout_.strides[i - 1] != static_cast<std::int64_t>(stride))
        return false;
      if (!multiply(stride, static_cast<std::size_t>(dimension), stride)) return false;
    }
    return true;
  }

  Status Tensor::view(std::span<const std::int64_t> shape,
                      std::span<const std::int64_t> strides,
                      std::size_t byte_offset,
                      Tensor& output) const noexcept {
    if (!initialized_) return failure(StatusCode::invalid_argument, "empty tensor owner");
    if (shape.size() != strides.size())
      return failure(StatusCode::invalid_argument, "tensor view shape and stride ranks differ");

    Tensor value;
    Status status = dense_layout(dtype_, shape, value.layout_);
    if (!is_ok(status)) return status;
    const std::size_t element_size = dtype_size(dtype_);
    if (byte_offset % element_size != 0)
      return failure(StatusCode::invalid_argument, "tensor view offset is not an element boundary");
    if (byte_offset > kMaxSize - byte_offset_)
      return failure(StatusCode::invalid_argument, "tensor view byte offset overflows");
    const std::size_t absolute_offset = byte_offset_ + byte_offset;

    // The last reachable element is sum((shape[i] - 1) * strides[i]).
    std::size_t last_element = 0;
    for (std::size_t i = 0; i < strides.size(); ++i) {
      if (strides[i] < 0)
        return failure(StatusCode::not_supported, "negative tensor strides unsupported");
      value.layout_.strides[i] = strides[i];
      if (value.layout_.elements == 0) continue;
      std::size_t contribution = 0;
      if (!multiply(static_cast<std::size_t>(shape[i] - 1),
                    static_cast<std::size_t>(strides[i]),
                    contribution) ||
          contribution > kMaxSize - last_element)
        return failure(StatusCode::invalid_argument, "tensor view stride span overflows");
      last_element += contribution;
    }
    std::size_t span_bytes = 0;
    if (value.layout_.elements != 0 &&
        (last_element == kMaxSize || !multiply(last_element + 1, element_size, span_bytes)))
      return failure(StatusCode::invalid_argument, "tensor view byte span overflows");

    // A view must stay within the requested bytes, never the allocator padding.
    const std::size_t storage_bytes = lease_.requested_bytes();
    if (absolute_offset > storage_bytes || span_bytes > storage_bytes - absolute_offset)
      return failure(StatusCode::invalid_argument,
                     "tensor view extends beyond reserved tensor storage");

    value.lease_ = lease_;
    value.dtype_ = dtype_;
    value.device_ = device_;
    value.device_id_ = device_id_;
    value.byte_offset_ = absolute_offset;
    value.initialized_ = true;
    output = std::move(value);
    return success();
  }

  Status Tensor::dense_view(TensorView& output, AllocationLease& lease) const noexcept {
    if (!initialized_) return failure(StatusCode::invalid_argument, "empty tensor owner");
    if (!dense())
      return failure(StatusCode::not_supported, "public tensor boundaries must be dense row-major");
    if (cuda_memory(device_) && reinterpret_cast<std::uintptr_t>(data()) % 256 != 0)
      return failure(StatusCode::not_supported, "public CUDA tensor view has unaligned offset");

    TensorView value{};
    value.data = data();
    value.dtype = dtype_;
    value.device = device_;
    value.device_id = device_id_;
    value.rank = layout_.rank;
    for (std::size_t i = 0; i < layout_.rank; ++i) value.shape[i] = layout_.shape[i];
    output = value;
    lease = lease_;
    return success();
  }
}  // namespace curf

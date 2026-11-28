// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CURF_INCLUDE_CURF_DETAIL_DESCRIPTOR_METADATA_HPP_
#define CURF_INCLUDE_CURF_DETAIL_DESCRIPTOR_METADATA_HPP_

#include <dlpack/dlpack.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace curf::detail {

  // Internal metadata value, not an initializer or a numerical validator. Clone canonical
  // descriptor metadata; payload storage remains borrowed. Host arrays must be readable.
  class DescriptorMetadata {
   public:
    DescriptorMetadata() noexcept = default;

    // Adopt private arrays already initialized and validated by the C initializer.
    DescriptorMetadata(const DLTensor& descriptor,
                       std::vector<std::int64_t>&& shape,
                       std::vector<std::int64_t>&& strides) noexcept
        : tensor_(descriptor), shape_(std::move(shape)), strides_(std::move(strides)) {
      rebind();
    }

    explicit DescriptorMetadata(const DLTensor& descriptor) : tensor_(descriptor) {
      if (descriptor.ndim < 0 ||
          (descriptor.ndim > 0 && (descriptor.shape == nullptr || descriptor.strides == nullptr))) {
        throw std::invalid_argument("Canonical descriptor metadata requires rank and axis arrays");
      }
      if (descriptor.ndim > 0) {
        const auto count = static_cast<std::size_t>(descriptor.ndim);
        shape_.assign(descriptor.shape, descriptor.shape + count);
        strides_.assign(descriptor.strides, descriptor.strides + count);
      }
      rebind();
    }

    DescriptorMetadata(const DescriptorMetadata& other)
        : tensor_(other.tensor_), shape_(other.shape_), strides_(other.strides_) {
      rebind();
    }

    DescriptorMetadata& operator=(const DescriptorMetadata& other) {
      if (this != &other) {
        DescriptorMetadata staged(other);
        swap(staged);
      }
      return *this;
    }

    DescriptorMetadata(DescriptorMetadata&& other) noexcept
        : tensor_(other.tensor_),
          shape_(std::move(other.shape_)),
          strides_(std::move(other.strides_)) {
      rebind();
      other.clear_moved_metadata();
    }

    DescriptorMetadata& operator=(DescriptorMetadata&& other) noexcept {
      if (this != &other) {
        DescriptorMetadata staged(std::move(other));
        swap(staged);
      }
      return *this;
    }

    const DLTensor& dl_tensor() const noexcept { return tensor_; }

    void swap(DescriptorMetadata& other) noexcept {
      using std::swap;
      swap(tensor_, other.tensor_);
      shape_.swap(other.shape_);
      strides_.swap(other.strides_);
      rebind();
      other.rebind();
    }

   private:
    void rebind() noexcept {
      tensor_.shape = shape_.empty() ? nullptr : shape_.data();
      tensor_.strides = strides_.empty() ? nullptr : strides_.data();
    }

    void clear_moved_metadata() noexcept {
      tensor_ = {};
      shape_.clear();
      strides_.clear();
    }

    DLTensor tensor_{};
    std::vector<std::int64_t> shape_;
    std::vector<std::int64_t> strides_;
  };

}  // namespace curf::detail

#endif  // CURF_INCLUDE_CURF_DETAIL_DESCRIPTOR_METADATA_HPP_
